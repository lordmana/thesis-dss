from __future__ import annotations

import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import pytest
import requests

# Ensure scripts/ is importable
SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import extract_github_events as ege


class FakeResponse:
    def __init__(
        self,
        text: str = "",
        status_code: int = 200,
        headers: Optional[Dict[str, str]] = None,
        chunks: Optional[List[bytes]] = None,
    ) -> None:
        self.text = text
        self.status_code = status_code
        self.headers = headers or {}
        self._chunks = chunks if chunks is not None else [text.encode("utf-8")]

    def iter_content(self, chunk_size: int = 65536):
        for chunk in self._chunks:
            yield chunk

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class FakeSession:
    def __init__(self, responses: List[ object ]) -> None:
        self.responses = list(responses)
        self.calls: List[Dict[str, object]] = []

    def post(self, url: str, data: bytes = b"", timeout: int = 90, stream: bool = False):
        self.calls.append({"url": url, "data": data.decode("utf-8"), "stream": stream})
        nxt = self.responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


# ---------------------------------------------------------------------------
# MVP-1 Unit Tests: Schema, SQL Builder, Token Hygiene, Exception Detection
# ---------------------------------------------------------------------------
def test_no_hardcoded_github_token_in_source():
    source = (SCRIPTS_DIR / "extract_github_events.py").read_text(encoding="utf-8")
    assert "github_pat_" not in source
    assert "ghp_" not in source


def test_github_headers_read_from_env_only(monkeypatch):
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    with pytest.warns(RuntimeWarning, match="GITHUB_TOKEN"):
        hdrs = ege._build_github_headers(include_token=True)
    assert "Authorization" not in hdrs

    monkeypatch.setenv("GITHUB_TOKEN", "test-dummy-token-value")
    hdrs_auth = ege._build_github_headers(include_token=True)
    assert hdrs_auth["Authorization"] == "Bearer test-dummy-token-value"


def test_validate_repo_fullname_rejects_sql_injection():
    ege._validate_repo_fullname("microsoft/vscode")
    ege._validate_repo_fullname("open-mmlab/mmdetection_v2.0")
    with pytest.raises(ValueError, match="Invalid repository name"):
        ege._validate_repo_fullname("microsoft/vscode'; DROP TABLE github_events;--")
    with pytest.raises(ValueError, match="Invalid repository name"):
        ege._validate_repo_fullname("invalid_repo_without_slash")


def test_build_events_chunk_query_uses_parameters_and_explicit_columns():
    since = datetime(2020, 9, 1, tzinfo=timezone.utc)
    until = datetime(2020, 10, 1, tzinfo=timezone.utc)
    sql, params = ege.build_events_chunk_query("microsoft/vscode", since, until)

    # No SELECT *
    assert "SELECT *" not in sql
    # Parameter placeholders used instead of interpolated repo string
    assert "{repo:String}" in sql
    assert "{types:Array(String)}" in sql
    assert "{since:DateTime}" in sql
    assert "{until:DateTime}" in sql
    assert "microsoft/vscode" not in sql

    # Conditional body expression included
    assert ege.BODY_CONDITIONAL_EXPR in sql
    assert "toString(toDate(created_at)) AS date" in sql

    # v3 newly added research columns present
    for col in (
        "commit_id",
        "original_commit_id",
        "head_sha",
        "path",
        "head_ref",
        "base_ref",
        "maintainer_can_modify",
        "requested_teams",
        "locked",
    ):
        assert col in ege.EXPORT_COLUMNS
        assert col in sql

    # Excluded columns absent from projection
    for excluded in ("diff_hunk", "file_time", "mergeable_state", "base_sha"):
        assert excluded not in ege.EXPORT_COLUMNS

    assert params["repo"] == "microsoft/vscode"
    assert params["since"] == "2020-09-01 00:00:00"
    assert params["until"] == "2020-10-01 00:00:00"
    for et in ege.EVENT_TYPE_WHITELIST:
        assert f"'{et}'" in params["types"]


def test_stream_to_file_detects_http_200_embedded_exception(tmp_path):
    corrupted_stream = [
        b'"repo_name","event_type"\n"microsoft/vscode","PushEvent"\n',
        b"\r\n__exception__\r\ntjzeiddubdfmklsz\r\n"
        b"Code: 396. DB::Exception: Limit for result exceeded, max rows: 1.00 million "
        b"(TOO_MANY_ROWS_OR_BYTES)\r\n169 tjzeiddubdfmklsz\r\n__exception__\r\n",
    ]
    session = FakeSession([FakeResponse(status_code=200, chunks=corrupted_stream)])
    client = ege.ClickHouseClient(session=session, min_interval_sec=0, sleep_fn=lambda _: None)

    out_file = tmp_path / "chunk.csv"
    with pytest.raises(ege.ClickHouseError) as exc_info:
        client.stream_to_file("SELECT 1", str(out_file), expected_rows=10)

    assert exc_info.value.too_large is True
    assert exc_info.value.exception_code == "396"
    assert not out_file.exists()


def test_stream_to_file_detects_exception_header(tmp_path):
    session = FakeSession(
        [
            FakeResponse(
                text='"repo_name"\n',
                status_code=200,
                headers={"X-ClickHouse-Exception-Code": "159"},
            )
        ]
    )
    client = ege.ClickHouseClient(session=session, min_interval_sec=0, sleep_fn=lambda _: None)
    out_file = tmp_path / "chunk.csv"

    with pytest.raises(ege.ClickHouseError) as exc_info:
        client.stream_to_file("SELECT 1", str(out_file), expected_rows=0)

    assert exc_info.value.exception_code == "159"
    assert exc_info.value.too_large is True


def test_stream_to_file_detects_row_count_mismatch_and_retries(tmp_path):
    # First attempt returns 1 row instead of 2; second attempt returns 2 rows
    csv_1_row = b'"repo_name","event_type"\n"google/guava","PushEvent"\n'
    csv_2_rows = (
        b'"repo_name","event_type"\n'
        b'"google/guava","PushEvent"\n'
        b'"google/guava","IssuesEvent"\n'
    )
    session = FakeSession(
        [
            FakeResponse(status_code=200, chunks=[csv_1_row]),
            FakeResponse(status_code=200, chunks=[csv_2_rows]),
        ]
    )
    client = ege.ClickHouseClient(
        session=session, max_retries=3, min_interval_sec=0, sleep_fn=lambda _: None
    )
    out_file = tmp_path / "chunk.csv"
    rows = client.stream_to_file("SELECT 1", str(out_file), expected_rows=2)
    assert rows == 2
    assert len(session.calls) == 2
    assert out_file.exists()

# ---------------------------------------------------------------------------
# MVP-2 Unit Tests: Window Planning & Subdivision
# ---------------------------------------------------------------------------
def test_plan_repo_windows_greedy_grouping():
    # Simulate 3 months with 50k rows each; max_chunk_rows = 120k.
    # Month 1 + 2 = 100k <= 120k -> Window 1
    # Month 3 = 50k -> Window 2
    mock_tsv = (
        "2021-01-01\t50000\t10000000\n"
        "2021-02-01\t50000\t10000000\n"
        "2021-03-01\t50000\t10000000\n"
    )
    session = FakeSession([FakeResponse(text=mock_tsv)])
    client = ege.ClickHouseClient(session=session, min_interval_sec=0, sleep_fn=lambda _: None)

    since = datetime(2021, 1, 1, tzinfo=timezone.utc)
    until = datetime(2021, 4, 1, tzinfo=timezone.utc)
    windows = ege.plan_repo_windows(
        client, "owner/repo", since, until, max_chunk_rows=120_000, max_chunk_bytes=100_000_000
    )

    assert len(windows) == 2
    assert windows[0].since_dt == datetime(2021, 1, 1, tzinfo=timezone.utc)
    assert windows[0].until_dt == datetime(2021, 3, 1, tzinfo=timezone.utc)
    assert windows[0].planned_rows == 100_000

    assert windows[1].since_dt == datetime(2021, 3, 1, tzinfo=timezone.utc)
    assert windows[1].until_dt == datetime(2021, 4, 1, tzinfo=timezone.utc)
    assert windows[1].planned_rows == 50_000


def test_plan_repo_windows_subdivides_oversized_month():
    # Month 1 is oversized (250k > 200k max); queries day counts:
    # 2021-01-01 has 150k, 2021-01-02 has 100k
    mock_month_tsv = "2021-01-01\t250000\t50000000\n"
    mock_day_tsv = "2021-01-01\t150000\n2021-01-02\t100000\n"

    session = FakeSession([FakeResponse(text=mock_month_tsv), FakeResponse(text=mock_day_tsv)])
    client = ege.ClickHouseClient(session=session, min_interval_sec=0, sleep_fn=lambda _: None)

    since = datetime(2021, 1, 1, tzinfo=timezone.utc)
    until = datetime(2021, 1, 3, tzinfo=timezone.utc)
    windows = ege.plan_repo_windows(
        client, "owner/repo", since, until, max_chunk_rows=200_000
    )

    assert len(windows) == 2
    assert windows[0].planned_rows == 150_000
    assert windows[1].planned_rows == 100_000


def test_split_window_in_half():
    since = datetime(2021, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    until = datetime(2021, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
    win = ege.TimeWindow(since, until)
    w1, w2 = ege.split_window_in_half(win)

    assert w1.since_dt == since
    assert w1.until_dt == datetime(2021, 1, 1, 6, 0, 0, tzinfo=timezone.utc)
    assert w2.since_dt == datetime(2021, 1, 1, 6, 0, 0, tzinfo=timezone.utc)
    assert w2.until_dt == until


# ---------------------------------------------------------------------------
# MVP-3 Unit Tests: Manifest, Assembly & Pipeline
# ---------------------------------------------------------------------------
def test_manifest_signature_mismatch_resets(tmp_path):
    m_path = str(tmp_path / "_manifest.json")
    m1 = ege.RepoExtractionManifest(m_path, "sig1")
    m1.mark_done("win1", "/tmp/win1.csv", 100)
    assert m1.is_done("win1")

    # Load with different signature
    with pytest.warns(RuntimeWarning, match="Manifest signature mismatch"):
        m2 = ege.RepoExtractionManifest(m_path, "sig2")
    assert not m2.is_done("win1")
    assert len(m2.windows) == 0


def test_assemble_chunks_to_csv_single_header(tmp_path):
    f1 = tmp_path / "c1.csv"
    f2 = tmp_path / "c2.csv"
    f1.write_text('"repo_name","event_type"\n"r1","PushEvent"\n', encoding="utf-8")
    f2.write_text('"repo_name","event_type"\n"r1","IssuesEvent"\n', encoding="utf-8")

    out_file = str(tmp_path / "combined.csv")
    rows = ege.assemble_chunks_to_csv([str(f1), str(f2)], out_file)
    assert rows == 2

    content = Path(out_file).read_text(encoding="utf-8")
    assert content.count('"repo_name"') == 1
    lines = [line for line in content.strip().split("\n") if line]
    assert len(lines) == 3


def test_extract_repo_popularity_daily(tmp_path):
    mock_tsv = '"repo_name","event_type","date","event_count"\n"owner/repo","WatchEvent","2021-01-01",5\n'
    session = FakeSession([FakeResponse(text=mock_tsv)])
    client = ege.ClickHouseClient(session=session, min_interval_sec=0, sleep_fn=lambda _: None)

    out_file = str(tmp_path / "pop.csv")
    since = datetime(2021, 1, 1, tzinfo=timezone.utc)
    until = datetime(2021, 2, 1, tzinfo=timezone.utc)
    rows = ege.extract_repo_popularity_daily(client, "owner/repo", since, until, out_file)
    assert rows == 1
    assert "WatchEvent" in Path(out_file).read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# MVP-4 Unit Tests: Candidate Selection & Archive Coverage Daily
# ---------------------------------------------------------------------------
def test_parse_org_or_user_from_url():
    kind, login = ege.parse_org_or_user_from_url("https://github.com/orgs/microsoft/repositories")
    assert (kind, login) == ("org", "microsoft")

    kind, login = ege.parse_org_or_user_from_url("https://github.com/google?tab=repositories")
    assert (kind, login) == ("user", "google")


def test_filter_and_select_org_repos_activity_threshold():
    candidates = [
        {"full_name": "org/active_repo", "stars": 5000},
        {"full_name": "org/doc_repo", "stars": 4000},
        {"full_name": "org/next_active_repo", "stars": 3000},
    ]
    # ClickHouse returns 300 PRs for active_repo, 10 for doc_repo, 250 for next_active_repo
    mock_tsv = (
        "org/active_repo\t10000\t300\n"
        "org/doc_repo\t500\t10\n"
        "org/next_active_repo\t8000\t250\n"
    )
    session = FakeSession([FakeResponse(text=mock_tsv)])
    client = ege.ClickHouseClient(session=session, min_interval_sec=0, sleep_fn=lambda _: None)

    since = datetime(2021, 1, 1, tzinfo=timezone.utc)
    until = datetime(2023, 1, 1, tzinfo=timezone.utc)
    selected, manifest = ege.filter_and_select_org_repos(
        client, candidates, target_amount=2, since_dt=since, until_dt=until, min_pr_events_last24m=200
    )

    assert len(selected) == 2
    assert selected[0]["full_name"] == "org/active_repo"
    assert selected[1]["full_name"] == "org/next_active_repo"

    assert len(manifest) == 3
    assert manifest[2]["full_name"] == "org/doc_repo"
    assert manifest[2]["selected"] is False
    assert manifest[2]["reason"] == "low_pr_activity"


def test_filter_and_select_org_repos_prioritizes_full_span_coverage(tmp_path):
    # Two active repos (pr_24m >= 200).
    # repo_star_heavy: high stars (50000), but only 2 active years (2024, 2025), span_days=400.
    # repo_long_span: fewer stars (1000), but full span (6 active years 2020-2025), span_days=1800.
    candidates = [
        {"full_name": "org/repo_star_heavy", "stars": 50000},
        {"full_name": "org/repo_long_span", "stars": 1000},
    ]
    mock_tsv = (
        "org/repo_star_heavy\t30000\t500\t2\t400\n"
        "org/repo_long_span\t20000\t250\t6\t1800\n"
    )
    session = FakeSession([FakeResponse(text=mock_tsv)])
    client = ege.ClickHouseClient(session=session, min_interval_sec=0, sleep_fn=lambda _: None)

    since = datetime(2020, 9, 1, tzinfo=timezone.utc)
    until = datetime(2025, 10, 1, tzinfo=timezone.utc)
    selected, manifest = ege.filter_and_select_org_repos(
        client,
        candidates,
        target_amount=1,
        since_dt=since,
        until_dt=until,
        min_pr_events_last24m=200,
    )

    # 1. Full span repo ranked and selected ahead of higher stars repo
    assert len(selected) == 1
    assert selected[0]["full_name"] == "org/repo_long_span"
    assert selected[0]["selected"] is True
    assert selected[0]["reason"] == "selected"

    # 2. Manifest order: selected repos first, then target_amount_reached
    assert len(manifest) == 2
    assert manifest[0]["full_name"] == "org/repo_long_span"
    assert manifest[0]["ch_active_years"] == 6
    assert manifest[0]["ch_span_days"] == 1800
    assert manifest[0]["ch_full_span"] is True

    assert manifest[1]["full_name"] == "org/repo_star_heavy"
    assert manifest[1]["selected"] is False
    assert manifest[1]["reason"] == "target_amount_reached"
    assert manifest[1]["ch_active_years"] == 2
    assert manifest[1]["ch_span_days"] == 400
    assert manifest[1]["ch_full_span"] is False

    # 3. Verify save_selection_manifest writes ch_active_years, ch_span_days, ch_full_span
    manifest_csv = str(tmp_path / "manifest.csv")
    ege.save_selection_manifest(manifest, manifest_csv)
    import csv
    with open(manifest_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        assert fieldnames is not None
        assert "ch_active_years" in fieldnames
        assert "ch_span_days" in fieldnames
        assert "ch_full_span" in fieldnames
        pr_idx = fieldnames.index("ch_pr_events_last24m")
        assert fieldnames[pr_idx + 1 : pr_idx + 4] == ["ch_active_years", "ch_span_days", "ch_full_span"]
        rows = list(reader)
        assert len(rows) == 2
        assert rows[0]["full_name"] == "org/repo_long_span"
        assert rows[0]["ch_full_span"] == "True"
        assert rows[1]["full_name"] == "org/repo_star_heavy"
        assert rows[1]["ch_full_span"] == "False"


def test_generate_archive_coverage_daily(tmp_path):
    mock_tsv = (
        "2021-01-01\t1000\n"
        "2021-01-02\t0\n"
        "2021-01-03\t100\n"
    )
    session = FakeSession([FakeResponse(text=mock_tsv)])
    client = ege.ClickHouseClient(session=session, min_interval_sec=0, sleep_fn=lambda _: None)

    out_file = str(tmp_path / "coverage.csv")
    since = datetime(2021, 1, 1, tzinfo=timezone.utc)
    until = datetime(2021, 1, 4, tzinfo=timezone.utc)
    days = ege.generate_archive_coverage_daily(client, since, until, out_file)
    assert days == 3

    import pandas as pd
    df = pd.read_csv(out_file)
    assert len(df) == 3
    # Check that day 2 is marked as missing
    assert df.loc[df["date"] == "2021-01-02", "is_missing"].iloc[0] == True


# ---------------------------------------------------------------------------
# MVP-5 Unit Tests: CLI Arguments & Entry Point
# ---------------------------------------------------------------------------
def test_parse_args_mutual_exclusion():
    with pytest.raises(SystemExit):
        ege.parse_args([])

    with pytest.raises(SystemExit):
        ege.parse_args(["--repo", "owner/repo", "--repo_list_url", "https://github.com/orgs/org/repositories", "--output_dir", "/tmp"])

    args1 = ege.parse_args(["--repo", "owner/repo", "--output_dir", "/tmp/out"])
    assert args1.repo == "owner/repo"
    assert args1.output_dir == "/tmp/out"
    assert args1.format == "csv"
    assert args1.resume is True

    args2 = ege.parse_args([
        "--repo_list_url", "https://github.com/orgs/microsoft/repositories",
        "--repo_amount", "5",
        "--format", "parquet",
        "--no-resume",
        "--output_dir", "/tmp/out"
    ])
    assert args2.repo_list_url == "https://github.com/orgs/microsoft/repositories"
    assert args2.repo_amount == 5
    assert args2.format == "parquet"
    assert args2.resume is False


# ---------------------------------------------------------------------------
# MVP-6 Unit Tests: Comprehensive Edge Cases, Hierarchical Drill-down & Resume
# ---------------------------------------------------------------------------
def test_subdivide_window_hierarchical_down_to_hour_and_event_type():
    # 2-day window -> Month oversized (300k > 200k) -> Day 1 oversized (250k > 200k), Day 2 ok (50k)
    # -> Day 1 Hour 00 has 220k (oversized -> split by event_type), Hour 01 has 30k (ok)
    mock_month_tsv = "2021-01-01\t300000\t10000000\n"
    mock_day_tsv = "2021-01-01\t250000\n2021-01-02\t50000\n"
    mock_hour_tsv = "2021-01-01 00:00:00\t220000\n2021-01-01 01:00:00\t30000\n"

    session = FakeSession(
        [
            FakeResponse(text=mock_month_tsv),
            FakeResponse(text=mock_day_tsv),
            FakeResponse(text=mock_hour_tsv),
        ]
    )
    client = ege.ClickHouseClient(session=session, min_interval_sec=0, sleep_fn=lambda _: None)

    since = datetime(2021, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    until = datetime(2021, 1, 3, 0, 0, 0, tzinfo=timezone.utc)
    custom_types = ("PushEvent", "PullRequestEvent")

    windows = ege.plan_repo_windows(
        client,
        "owner/repo",
        since,
        until,
        max_chunk_rows=200_000,
        event_types=custom_types,
    )

    # Day 1: Hour 00 split into 2 event_type windows + Hours 01..23 (23 hourly windows) = 25
    # Day 2: 1 daily window (50k) -> 26 windows total
    assert len(windows) == 26
    assert windows[0].event_types == ("PushEvent",)
    assert windows[1].event_types == ("PullRequestEvent",)
    # Distinct window_ids even when single-type windows share identical timestamps
    assert windows[0].window_id != windows[1].window_id
    assert windows[2].planned_rows == 30000
    assert windows[2].event_types == custom_types
    assert windows[-1].planned_rows == 50000


def test_plan_repo_windows_respects_estimated_bytes_limit():
    # Two months with only 1,000 rows each, but 200 MB of text each; max_chunk_bytes = 300 MB.
    # They must not be merged into a single 400 MB window.
    mock_tsv = (
        "2021-01-01\t1000\t200000000\n"
        "2021-02-01\t1000\t200000000\n"
    )
    session = FakeSession([FakeResponse(text=mock_tsv)])
    client = ege.ClickHouseClient(session=session, min_interval_sec=0, sleep_fn=lambda _: None)

    since = datetime(2021, 1, 1, tzinfo=timezone.utc)
    until = datetime(2021, 3, 1, tzinfo=timezone.utc)
    windows = ege.plan_repo_windows(
        client,
        "owner/repo",
        since,
        until,
        max_chunk_rows=200_000,
        max_chunk_bytes=300_000_000,
    )
    assert len(windows) == 2


def test_extract_repo_events_on_the_fly_halving_and_resumability(tmp_path):
    # 1 month window (2021-01-01 to 2021-02-01) with 4 planned rows.
    # First chunk query fails with Code 396 (TOO_MANY_ROWS_OR_BYTES).
    # Pipeline splits the window in half and succeeds on both halves (2 rows each).
    mock_month_tsv = "2021-01-01\t4\t1000\n"
    too_large_resp = FakeResponse(
        text="Code: 396. DB::Exception: Limit for result exceeded (TOO_MANY_ROWS_OR_BYTES)",
        status_code=500,
        headers={"X-ClickHouse-Exception-Code": "396"},
    )
    half1_csv = (
        '"repo_name","event_type","created_at"\n'
        '"owner/repo","PushEvent","2021-01-05 00:00:00"\n'
        '"owner/repo","PushEvent","2021-01-10 00:00:00"\n'
    )
    half2_csv = (
        '"repo_name","event_type","created_at"\n'
        '"owner/repo","IssuesEvent","2021-01-20 00:00:00"\n'
        '"owner/repo","PullRequestEvent","2021-01-25 00:00:00"\n'
    )
    pop_csv = '"repo_name","event_type","date","event_count"\n'

    session1 = FakeSession(
        [
            FakeResponse(text=mock_month_tsv),
            too_large_resp,
            FakeResponse(text=half1_csv),
            FakeResponse(text=half2_csv),
            FakeResponse(text=pop_csv),
        ]
    )
    client1 = ege.ClickHouseClient(session=session1, min_interval_sec=0, sleep_fn=lambda _: None)

    since = datetime(2021, 1, 1, tzinfo=timezone.utc)
    until = datetime(2021, 2, 1, tzinfo=timezone.utc)
    res1 = ege.extract_repo_events(client1, "owner/repo", since, until, str(tmp_path))

    assert res1["status"] == "success"
    assert res1["written_rows"] == 4
    assert Path(res1["output_file"]).exists()

    # Now test resumability: pre-mark the full month window as done in manifest,
    # verify that a second run does NOT re-stream the event chunk.
    work_dir = tmp_path / "._chunks_owner_repo"
    sig = ege.compute_query_signature(
        "owner/repo", since, until, ege.EVENT_TYPE_WHITELIST, ege.EXPORT_COLUMNS
    )
    manifest = ege.RepoExtractionManifest(str(work_dir / "_manifest.json"), sig)
    full_win = ege.TimeWindow(since, until, planned_rows=4)
    full_chunk_path = work_dir / f"{full_win.window_id}.csv"
    full_chunk_path.write_text(
        '"repo_name","event_type","created_at"\n'
        '"owner/repo","PushEvent","2021-01-05 00:00:00"\n'
        '"owner/repo","PushEvent","2021-01-10 00:00:00"\n'
        '"owner/repo","IssuesEvent","2021-01-20 00:00:00"\n'
        '"owner/repo","PullRequestEvent","2021-01-25 00:00:00"\n',
        encoding="utf-8",
    )
    manifest.mark_done(full_win.window_id, str(full_chunk_path), 4)

    # When repo final file and popularity exist with completed manifest,
    # repo-level idempotency skips immediately with 0 network calls.
    session2 = FakeSession([])
    client2 = ege.ClickHouseClient(session=session2, min_interval_sec=0, sleep_fn=lambda _: None)
    res2 = ege.extract_repo_events(client2, "owner/repo", since, until, str(tmp_path), resume=True)

    assert res2["status"] == "success"
    assert res2["written_rows"] == 4
    assert len(session2.calls) == 0

    # If the assembled final file is deleted, it re-plans and assembles chunks with 2 calls (planning + popularity),
    # but does NOT re-download chunks because the chunk manifest is done.
    (tmp_path / "owner_repo.csv").unlink()
    (tmp_path / "owner_repo_popularity_daily.csv").unlink()
    session3 = FakeSession(
        [
            FakeResponse(text=mock_month_tsv),
            FakeResponse(text=pop_csv),
        ]
    )
    client3 = ege.ClickHouseClient(session=session3, min_interval_sec=0, sleep_fn=lambda _: None)
    res3 = ege.extract_repo_events(client3, "owner/repo", since, until, str(tmp_path), resume=True)

    assert res3["status"] == "success"
    assert res3["written_rows"] == 4
    assert len(session3.calls) == 2


def test_assemble_multiline_csv_and_parquet(tmp_path):
    c1 = tmp_path / "c1.csv"
    c2 = tmp_path / "c2.csv"
    c1.write_text(
        '"repo_name","event_type","body"\n'
        '"owner/repo","IssueCommentEvent","line 1\nline 2 with ""quotes"""\n',
        encoding="utf-8",
    )
    c2.write_text(
        '"repo_name","event_type","body"\n'
        '"owner/repo","PushEvent",""\n',
        encoding="utf-8",
    )

    csv_out = str(tmp_path / "out.csv")
    rows_csv = ege.assemble_chunks_to_csv([str(c1), str(c2)], csv_out)
    assert rows_csv == 2
    assert ege._count_csv_data_rows(csv_out) == 2

    pq_out = str(tmp_path / "out.parquet")
    rows_pq = ege.assemble_chunks_to_parquet([str(c1), str(c2)], pq_out)
    assert rows_pq == 2

    import pandas as pd
    df_pq = pd.read_parquet(pq_out, engine="fastparquet")
    assert len(df_pq) == 2
    assert "line 2" in df_pq.loc[0, "body"]


# ---------------------------------------------------------------------------
# Tests: Quota Handling, Fail-Fast, Pre-aggregation Cache & Idempotency
# ---------------------------------------------------------------------------
def test_quota_exceeded_error_classification_and_seconds():
    msg = (
        "Code: 201. DB::Exception: Quota (play) has been exceeded: "
        "queries = 100, max: 100. Interval will end at 2026-10-23 22:45:26. "
        "(QUOTA_EXCEEDED)"
    )
    retryable, too_large, quota_exceeded, retry_after_ts = ege._classify_ch_error(
        msg, status_code=500, exc_code="201"
    )
    assert quota_exceeded is True
    assert retryable is False
    assert retry_after_ts == datetime(2026, 10, 23, 22, 45, 26, tzinfo=timezone.utc)

    # Inspect text also raises ClickHouseError with quota_exceeded=True
    with pytest.raises(ege.ClickHouseError) as exc_info:
        ege.inspect_text_for_ch_exception(msg)
    assert exc_info.value.quota_exceeded is True
    assert exc_info.value.retry_after_ts == datetime(2026, 10, 23, 22, 45, 26, tzinfo=timezone.utc)


def test_main_quota_exceeded_fail_fast_exit_code_42(monkeypatch, capsys, tmp_path):
    quota_err = ege.ClickHouseError(
        "Quota exceeded",
        quota_exceeded=True,
        retry_after_ts=datetime(2026, 10, 26, 16, 0, 0, tzinfo=timezone.utc),
    )

    def mock_query_text(self, sql, params=None):
        raise quota_err

    monkeypatch.setattr(ege.ClickHouseClient, "query_text", mock_query_text)
    cov_file = tmp_path / "_coverage.csv"
    cov_file.write_text("date,total_events\n2021-01-01,100\n", encoding="utf-8")

    argv = [
        "--repo", "owner/repo",
        "--output_dir", str(tmp_path),
        "--coverage_file", str(cov_file),
    ]
    exit_code = ege.main(argv)
    assert exit_code == 42

    captured = capsys.readouterr()
    assert "[QUOTA_EXCEEDED]" in captured.err
    assert "wait_seconds=" in captured.err
    assert "reset_at=2026-10-26T16:00:00+00:00" in captured.err


def test_filter_and_select_org_repos_from_stats_cache():
    candidates = [
        {"full_name": "org/repo_a", "stars": 100},
        {"full_name": "org/repo_b", "stars": 200},
    ]
    stats_cache = {
        "org/repo_a": (5000, 300, 5, 1500),
        "org/repo_b": (100, 10, 1, 30),
    }
    since = datetime(2020, 9, 1, tzinfo=timezone.utc)
    until = datetime(2025, 10, 1, tzinfo=timezone.utc)

    # client is None; should not attempt any ClickHouse queries
    selected, manifest = ege.filter_and_select_org_repos(
        client=None,
        candidates=candidates,
        target_amount=1,
        since_dt=since,
        until_dt=until,
        min_pr_events_last24m=200,
        stats_cache=stats_cache,
    )
    assert len(selected) == 1
    assert selected[0]["full_name"] == "org/repo_a"
    assert len(manifest) == 2
    assert manifest[1]["full_name"] == "org/repo_b"
    assert manifest[1]["reason"] == "low_pr_activity"


def test_filter_and_select_org_repos_cache_miss_fallback_to_clickhouse(tmp_path):
    candidates = [
        {"full_name": "org/repo_cached", "stars": 100},
        {"full_name": "org/repo_missed", "stars": 500},
    ]
    # stats_cache only has repo_cached (which is low activity)
    stats_cache = {
        "org/repo_cached": (10, 5, 1, 10),
    }
    # Mock ClickHouse response for repo_missed
    mock_tsv = "org/repo_missed\t6000\t500\t5\t1500\n"
    session = FakeSession([FakeResponse(text=mock_tsv)])
    client = ege.ClickHouseClient(session=session, min_interval_sec=0, sleep_fn=lambda _: None)

    cache_file = tmp_path / "cache.csv"
    cache_file.write_text("repo_name,total_events,pr_24m,active_years,span_days\norg/repo_cached,10,5,1,10\n", encoding="utf-8")

    since = datetime(2020, 9, 1, tzinfo=timezone.utc)
    until = datetime(2025, 10, 1, tzinfo=timezone.utc)

    selected, manifest = ege.filter_and_select_org_repos(
        client=client,
        candidates=candidates,
        target_amount=1,
        since_dt=since,
        until_dt=until,
        min_pr_events_last24m=200,
        stats_cache=stats_cache,
        stats_cache_file=str(cache_file),
    )

    assert len(selected) == 1
    assert selected[0]["full_name"] == "org/repo_missed"
    assert "org/repo_missed" in stats_cache
    assert stats_cache["org/repo_missed"] == (6000, 500, 5, 1500)

    # Check cache file appended
    content = cache_file.read_text(encoding="utf-8")
    assert "org/repo_missed,6000,500,5,1500" in content


def test_main_selection_manifest_resume_avoids_github_api(monkeypatch, tmp_path):
    org_dir = tmp_path / "testorg"
    org_dir.mkdir(parents=True)
    cov_file = tmp_path / "_coverage.csv"
    cov_file.write_text("date,total_events\n2021-01-01,100\n", encoding="utf-8")

    manifest_csv = org_dir / "testorg_selection_manifest.csv"
    manifest_csv.write_text(
        "full_name,selected,reason\n"
        "testorg/repo1,True,selected\n"
        "testorg/repo2,False,low_pr_activity\n",
        encoding="utf-8",
    )

    def fail_github(*args, **kwargs):
        raise AssertionError("fetch_github_candidate_repos should not be called when manifest exists!")

    monkeypatch.setattr(ege, "fetch_github_candidate_repos", fail_github)

    def mock_extract(client, repo, since, until, output_dir, **kwargs):
        return {
            "repo": repo,
            "planned_rows": 10,
            "written_rows": 10,
            "failed_windows": 0,
            "status": "success",
            "output_file": str(Path(output_dir) / "repo.csv"),
        }

    monkeypatch.setattr(ege, "extract_repo_events", mock_extract)

    argv = [
        "--repo_list_url", "https://github.com/orgs/testorg/repositories",
        "--output_dir", str(org_dir),
        "--coverage_file", str(cov_file),
        "--resume",
    ]
    exit_code = ege.main(argv)
    assert exit_code == 0


def test_main_no_qualifying_repos_returns_zero(monkeypatch, tmp_path):
    cov_file = tmp_path / "_coverage.csv"
    cov_file.write_text("date,total_events\n2021-01-01,100\n", encoding="utf-8")
    org_dir = tmp_path / "emptyorg"
    org_dir.mkdir()

    monkeypatch.setattr(
        ege, "fetch_github_candidate_repos",
        lambda *args, **kwargs: [{"full_name": "emptyorg/inactive", "stars": 1}],
    )
    monkeypatch.setattr(
        ege, "filter_and_select_org_repos",
        lambda *args, **kwargs: ([], [{"full_name": "emptyorg/inactive", "selected": False, "reason": "low_pr_activity"}]),
    )

    argv = [
        "--repo_list_url", "https://github.com/orgs/emptyorg/repositories",
        "--output_dir", str(org_dir),
        "--coverage_file", str(cov_file),
    ]
    exit_code = ege.main(argv)
    assert exit_code == 0
    assert (org_dir / "emptyorg_selection_manifest.csv").exists()


def test_prefetch_repo_stats_and_cache(tmp_path):
    mock_tsv = (
        "org/repo1\t1000\t250\t5\t1200\n"
        "org/repo2\t500\t50\t2\t300\n"
    )
    session = FakeSession([FakeResponse(text=mock_tsv)])
    client = ege.ClickHouseClient(session=session, min_interval_sec=0, sleep_fn=lambda _: None)

    cache_file = tmp_path / "cache.csv"
    since = datetime(2020, 9, 1, tzinfo=timezone.utc)
    until = datetime(2025, 10, 1, tzinfo=timezone.utc)

    n_prefetched = ege.prefetch_repo_stats(client, ["org"], since, until, str(cache_file))
    assert n_prefetched == 2
    assert cache_file.exists()

    loaded = ege.load_stats_cache(str(cache_file))
    assert len(loaded) == 2
    assert loaded["org/repo1"] == (1000, 250, 5, 1200)
    assert loaded["org/repo2"] == (500, 50, 2, 300)


def test_build_multi_repo_queries():
    since = datetime(2020, 9, 1, tzinfo=timezone.utc)
    until = datetime(2025, 10, 1, tzinfo=timezone.utc)
    repos = ["org/repo-a", "org/repo-b"]

    sql_events, params_events = ege.build_multi_repo_events_query(repos, since, until)
    assert "repo_name IN {repos:Array(String)}" in sql_events
    assert "ORDER BY repo_name ASC, created_at ASC, event_type ASC, comment_id ASC" in sql_events
    assert params_events["repos"] == "['org/repo-a','org/repo-b']"
    assert "types" in params_events

    sql_pop, params_pop = ege.build_multi_repo_popularity_query(repos, since, until)
    assert "repo_name IN {repos:Array(String)}" in sql_pop
    assert "event_type IN {types:Array(String)}" in sql_pop
    assert "ORDER BY repo_name ASC, date ASC, event_type ASC" in sql_pop
    assert params_pop["repos"] == "['org/repo-a','org/repo-b']"

    # Validation errors
    with pytest.raises(ValueError, match="empty"):
        ege.build_multi_repo_events_query([], since, until)
    with pytest.raises(ValueError, match="Invalid repository name"):
        ege.build_multi_repo_events_query(["invalid_name"], since, until)
    with pytest.raises(ValueError, match="strictly before"):
        ege.build_multi_repo_events_query(repos, until, since)


def test_plan_multi_repo_batches():
    repos = ["org/r1", "org/r2", "org/r3", "org/r_big", "org/r_unknown"]
    total_events = {
        "org/r1": 100_000,
        "org/r2": 80_000,
        "org/r3": 50_000,
        "org/r_big": 300_000,
    }
    batched, large = ege.plan_multi_repo_batches(repos, total_events, max_chunk_rows=200_000)

    # org/r1 (100k) + org/r2 (80k) = 180k <= 200k -> Batch 1
    # org/r3 (50k) -> Batch 2
    assert batched == [["org/r1", "org/r2"], ["org/r3"]]
    # org/r_big (> 200k) and org/r_unknown (not in cache) -> large repos
    assert large == ["org/r_big", "org/r_unknown"]


def test_stream_multi_repo_events_multiline_and_zero_rows(tmp_path):
    output_dir = tmp_path / "stream_test"
    output_dir.mkdir()
    since = datetime(2020, 9, 1, tzinfo=timezone.utc)
    until = datetime(2025, 10, 1, tzinfo=timezone.utc)

    header = ",".join(f'"{c}"' for c in ege.EXPORT_COLUMNS)

    row1_cells = [f"cell_{i}" for i in range(len(ege.EXPORT_COLUMNS))]
    row1_cells[0] = "org/r1"
    row1_cells[3] = "2021-05-01 12:00:00"
    row1_cells[33] = 'line1\n"line2 with quotes"\nline3'
    row1_line = ",".join('"' + c.replace('"', '""') + '"' for c in row1_cells)

    row2_cells = [f"cell_{i}" for i in range(len(ege.EXPORT_COLUMNS))]
    row2_cells[0] = "org/r2"
    row2_cells[3] = "2021-06-01 12:00:00"
    row2_line = ",".join('"' + c.replace('"', '""') + '"' for c in row2_cells)

    mock_csv_response = f"{header}\n{row1_line}\n{row2_line}\n"

    encoded = mock_csv_response.encode("utf-8")
    chunks = [encoded[:30], encoded[30:100], encoded[100:250], encoded[250:]]

    session = FakeSession([FakeResponse(chunks=chunks)])
    client = ege.ClickHouseClient(session=session, min_interval_sec=0, sleep_fn=lambda _: None)

    batch_repos = ["org/r1", "org/r2", "org/r3"]
    results = ege.stream_multi_repo_events(client, batch_repos, since, until, str(output_dir), fmt="csv")

    assert len(results) == 3
    res_dict = {r["repo"]: r for r in results}

    assert res_dict["org/r1"]["written_rows"] == 1
    assert res_dict["org/r2"]["written_rows"] == 1
    assert res_dict["org/r3"]["written_rows"] == 0

    r1_csv = output_dir / "org_r1.csv"
    assert r1_csv.exists()
    assert ege._count_csv_data_rows(str(r1_csv)) == 1

    import csv
    with open(r1_csv, "r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        hdr = next(reader)
        data_row = next(reader)
        assert data_row[0] == "org/r1"
        assert data_row[33] == 'line1\n"line2 with quotes"\nline3'

    r3_csv = output_dir / "org_r3.csv"
    assert r3_csv.exists()
    assert ege._count_csv_data_rows(str(r3_csv)) == 0

    r3_work = output_dir / "._chunks_org_r3"
    r3_manifest = ege.RepoExtractionManifest(
        str(r3_work / "_manifest.json"),
        ege.compute_query_signature("org/r3", since, until, ege.EVENT_TYPE_WHITELIST, ege.EXPORT_COLUMNS),
    )
    win_id = ege.TimeWindow(since, until).window_id
    assert r3_manifest.is_done(win_id)


def test_stream_multi_repo_cleanup_on_quota_error(tmp_path):
    output_dir = tmp_path / "quota_test"
    output_dir.mkdir()
    since = datetime(2020, 9, 1, tzinfo=timezone.utc)
    until = datetime(2025, 10, 1, tzinfo=timezone.utc)

    err_chunk = (
        b'"header"\n"org/r1","data"\nCode: 201. DB::Exception: Quota for user \'play\' exceeded! '
        b'Interval will end at 2026-10-26 23:45:00\n'
    )
    session = FakeSession([FakeResponse(chunks=[err_chunk])])
    client = ege.ClickHouseClient(session=session, min_interval_sec=0, sleep_fn=lambda _: None)

    batch_repos = ["org/r1", "org/r2"]
    with pytest.raises(ege.ClickHouseError) as exc_info:
        ege.stream_multi_repo_events(client, batch_repos, since, until, str(output_dir))

    assert exc_info.value.quota_exceeded is True

    part_files = list(output_dir.glob("**/*.part"))
    assert len(part_files) == 0

    for r in batch_repos:
        clean = r.replace("/", "_")
        m_file = output_dir / f"._chunks_{clean}" / "_manifest.json"
        if m_file.exists():
            import json
            data = json.loads(m_file.read_text(encoding="utf-8"))
            assert len(data.get("windows", {})) == 0


def test_extract_multi_repo_popularity_daily(tmp_path):
    output_dir = tmp_path / "pop_test"
    output_dir.mkdir()
    since = datetime(2020, 9, 1, tzinfo=timezone.utc)
    until = datetime(2025, 10, 1, tzinfo=timezone.utc)

    mock_tsv = (
        '"repo_name","event_type","date","event_count"\n'
        '"org/p1","WatchEvent","2021-01-01",5\n'
        '"org/p1","ForkEvent","2021-01-02",2\n'
        '"org/p2","WatchEvent","2021-02-01",10\n'
    )
    session = FakeSession([FakeResponse(text=mock_tsv)])
    client = ege.ClickHouseClient(session=session, min_interval_sec=0, sleep_fn=lambda _: None)

    repos = ["org/p1", "org/p2", "org/p3"]
    counts = ege.extract_multi_repo_popularity_daily(client, repos, since, until, str(output_dir))

    assert counts["org/p1"] == 2
    assert counts["org/p2"] == 1
    assert counts["org/p3"] == 0

    assert (output_dir / "org_p1_popularity_daily.csv").exists()
    assert (output_dir / "org_p2_popularity_daily.csv").exists()
    assert (output_dir / "org_p3_popularity_daily.csv").exists()

    assert ege._count_csv_data_rows(str(output_dir / "org_p1_popularity_daily.csv")) == 2
    assert ege._count_csv_data_rows(str(output_dir / "org_p2_popularity_daily.csv")) == 1
    assert ege._count_csv_data_rows(str(output_dir / "org_p3_popularity_daily.csv")) == 0


def test_quota_text_inside_issue_body_does_not_trigger_false_positive(tmp_path):
    """Ensure GitHub issue bodies mentioning 'quota exceeded' or 'QUOTA_EXCEEDED_ERR' do not trigger ClickHouseError."""
    output_dir = tmp_path / "false_positive_test"
    output_dir.mkdir()
    since = datetime(2020, 9, 1, tzinfo=timezone.utc)
    until = datetime(2025, 10, 1, tzinfo=timezone.utc)

    header = ",".join(f'"{c}"' for c in ege.EXPORT_COLUMNS)
    row_cells = [f"val_{i}" for i in range(len(ege.EXPORT_COLUMNS))]
    row_cells[0] = "microsoft/vscode"
    row_cells[3] = "2022-03-03 18:19:45"
    row_cells[32] = "Cache API's cache.put() crashing in pwa-msedge"
    row_cells[33] = (
        "DOMException: Quota exceeded (QUOTA_EXCEEDED_ERR)\n"
        "You have exceeded your quota and cannot store more data."
    )
    row_line = ",".join('"' + c.replace('"', '""') + '"' for c in row_cells)
    mock_csv = f"{header}\n{row_line}\n"

    session = FakeSession([FakeResponse(chunks=[mock_csv.encode("utf-8")])])
    client = ege.ClickHouseClient(session=session, min_interval_sec=0, sleep_fn=lambda _: None)

    results = ege.stream_multi_repo_events(
        client, ["microsoft/vscode"], since, until, str(output_dir), fmt="csv"
    )
    assert len(results) == 1
    assert results[0]["written_rows"] == 1
    assert ege._count_csv_data_rows(results[0]["output_file"]) == 1


def test_multi_window_large_repos_batching(tmp_path):
    """Ensure large repos with known total events are extracted together across multiple time windows."""
    output_dir = tmp_path / "large_batch_test"
    output_dir.mkdir()
    since = datetime(2020, 9, 1, tzinfo=timezone.utc)
    until = datetime(2021, 9, 1, tzinfo=timezone.utc)

    windows = ege.split_time_range_into_windows(since, until, num_windows=3)
    assert len(windows) == 3
    assert windows[0].since_dt == since
    assert windows[-1].until_dt == until

    header = ",".join(f'"{c}"' for c in ege.EXPORT_COLUMNS)
    win_responses = []
    for idx in range(3):
        c1 = [f"v_{i}" for i in range(len(ege.EXPORT_COLUMNS))]
        c1[0] = "microsoft/vscode"
        c1[3] = f"2020-1{idx}-01 00:00:00"
        c2 = [f"v_{i}" for i in range(len(ege.EXPORT_COLUMNS))]
        c2[0] = "microsoft/PowerToys"
        c2[3] = f"2020-1{idx}-02 00:00:00"
        l1 = ",".join('"' + c + '"' for c in c1)
        l2 = ",".join('"' + c + '"' for c in c2)
        win_responses.append(FakeResponse(chunks=[f"{header}\n{l1}\n{l2}\n".encode("utf-8")]))

    pop_csv = '"repo_name","event_type","date","event_count"\n"microsoft/vscode","WatchEvent","2020-10-01",5\n'
    session = FakeSession([FakeResponse(text=pop_csv)] + win_responses)
    client = ege.ClickHouseClient(session=session, min_interval_sec=0, sleep_fn=lambda _: None)

    repos = ["microsoft/vscode", "microsoft/PowerToys"]
    repo_totals = {"microsoft/vscode": 500_000, "microsoft/PowerToys": 350_000}
    results = ege.extract_org_repos_events(
        client,
        repos,
        since,
        until,
        str(output_dir),
        repo_total_events=repo_totals,
        max_chunk_rows=200_000,
        fmt="csv",
    )
    assert len(results) == 2
    by_repo = {r["repo"]: r for r in results}
    assert by_repo["microsoft/vscode"]["written_rows"] == 3
    assert by_repo["microsoft/PowerToys"]["written_rows"] == 3
    # 1 popularity query + 3 multi-repo window queries = 4 requests total
    assert len(session.calls) == 4


