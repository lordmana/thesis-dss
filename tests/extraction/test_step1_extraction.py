from __future__ import annotations

import ast
import csv
import io
import json
import tokenize
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from software_team_performance.extraction import (
    EXPORT_COLUMNS,
    EXTRACTION_END_UTC,
    EXTRACTION_START_UTC,
    MAX_REPOS_PER_ORG,
    PRE_CUTOFF_END_UTC,
    QUOTA_EXIT_CODE,
    STEP1_EVENTS_PARQUET_SCHEMA,
    STEP1_MANIFEST_SCHEMA,
    STEP1_ORG_RANKING_SCHEMA,
    STEP1_POPULARITY_PARQUET_SCHEMA,
    ClickHouseError,
    ClickHouseHttpClient,
    OrgSelectionStage,
    PartitionRole,
    Step1Config,
    aggregate_org_pre_cutoff_stats,
    assert_exact_polars_schema,
    compute_extraction_signature,
    compute_pre_cutoff_repo_stats_from_events,
    consolidate_panel_repositories,
    consolidate_single_repository_parquet,
    discover_local_repo_cache,
    fetch_missing_repositories,
    load_repo_identity_audit,
    normalize_country_and_continent,
    plan_incremental_repo_fetches,
    run_step1_pipeline,
    select_core_and_external_oos_orgs,
    select_repositories_per_org,
    validate_step1_panel_integrity,
    write_step1_manifests,
)
from software_team_performance.extraction.pipeline import main as step1_cli_main


def _make_raw_csv_row(
    repo_name: str,
    event_type: str,
    actor_login: str,
    created_at: str,
    *,
    action: str = "opened",
    number: int = 1,
    comment_id: int = 10,
    merged: int = 0,
    merged_at: str = "1970-01-01 00:00:00",
) -> dict[str, str]:
    base = {col: "" for col in EXPORT_COLUMNS}
    base.update(
        {
            "repo_name": repo_name,
            "event_type": event_type,
            "actor_login": actor_login,
            "created_at": created_at,
            "date": created_at[:10],
            "action": action,
            "number": str(number),
            "comment_id": str(comment_id),
            "creator_user_login": actor_login,
            "author_association": "MEMBER",
            "merged": str(merged),
            "merged_at": merged_at,
            "closed_at": "1970-01-01 00:00:00",
            "commits": "1",
            "additions": "5",
            "deletions": "2",
            "changed_files": "1",
            "review_comments": "0",
            "comments": "0",
            "state": "open",
            "review_state": "approved" if event_type == "PullRequestReviewEvent" else "none",
            "push_size": "1",
            "push_distinct_size": "1",
            "ref_type": "branch",
            "title": "Sample event",
            "body": "Reviewed code",
            "maintainer_can_modify": "1",
            "locked": "0",
        }
    )
    return base


def _write_raw_events_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(EXPORT_COLUMNS), quoting=csv.QUOTE_ALL)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _write_popularity_csv(path: Path, rows: list[tuple[str, str, str, int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, quoting=csv.QUOTE_ALL)
        writer.writerow(["repo_name", "event_type", "date", "event_count"])
        for repo_name, event_type, dt_str, cnt in rows:
            writer.writerow([repo_name, event_type, dt_str, str(cnt)])


class _MockStreamResponse:
    def __init__(
        self,
        text: str,
        status_code: int = 200,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.text = text
        self.status_code = status_code
        self.headers = headers or {}
        self._payload = text.encode("utf-8")

    def iter_content(self, chunk_size: int = 65536):
        for idx in range(0, len(self._payload), chunk_size):
            yield self._payload[idx : idx + chunk_size]

    def __enter__(self) -> _MockStreamResponse:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        return False


class _MockClickHouseSession:
    def __init__(self, handler: Any) -> None:
        self.handler = handler
        self.calls: list[tuple[str, str]] = []

    def post(
        self,
        url: str,
        data: bytes = b"",
        timeout: int = 90,
        stream: bool = False,
    ) -> _MockStreamResponse:
        sql = data.decode("utf-8")
        self.calls.append((url, sql))
        return self.handler(url, sql, stream)


def test_zero_comments_and_zero_docstrings_hygiene() -> None:
    root = Path(__file__).resolve().parents[2]
    target_files = [
        root / "src" / "software_team_performance" / "cli.py",
        root / "src" / "software_team_performance" / "extraction" / "__init__.py",
        root / "src" / "software_team_performance" / "extraction" / "schemas.py",
        root / "src" / "software_team_performance" / "extraction" / "geography.py",
        root / "src" / "software_team_performance" / "extraction" / "identity.py",
        root / "src" / "software_team_performance" / "extraction" / "selection.py",
        root / "src" / "software_team_performance" / "extraction" / "clickhouse.py",
        root / "src" / "software_team_performance" / "extraction" / "consolidation.py",
        root / "src" / "software_team_performance" / "extraction" / "pipeline.py",
        Path(__file__).resolve(),
    ]
    hash_char = chr(35)
    for file_path in target_files:
        source = file_path.read_text(encoding="utf-8")
        assert hash_char not in source, f"Found forbidden hash character in {file_path}"
        tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
        comment_tokens = [tok for tok in tokens if tok.type == tokenize.COMMENT]
        assert not comment_tokens, f"Found comment token in {file_path}"

        tree = ast.parse(source, filename=str(file_path))
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                doc = ast.get_docstring(node, clean=False)
                assert doc is None, f"Found docstring in {file_path}:{getattr(node, 'name', 'module')}"


def test_pre_cutoff_boundary_isolation_blocks_post_2025_leakage() -> None:
    cfg = Step1Config(top_core_orgs_limit=2, max_repos_per_org=2, min_regional_core_orgs=0)

    baseline_events = pl.DataFrame(
        [
            {"repo_name": "org-alpha/repo-1", "event_type": "PushEvent", "actor_login": "u1", "created_at": "2024-12-31T23:59:59Z"},
            {"repo_name": "org-alpha/repo-1", "event_type": "PullRequestEvent", "actor_login": "u2", "created_at": "2022-05-10T12:00:00Z"},
            {"repo_name": "org-alpha/repo-1", "event_type": "IssuesEvent", "actor_login": "u3", "created_at": "2023-01-01T00:00:00Z"},
            {"repo_name": "org-alpha/repo-2", "event_type": "PushEvent", "actor_login": "u1", "created_at": "2021-06-01T00:00:00Z"},
            {"repo_name": "org-alpha/repo-2", "event_type": "PushEvent", "actor_login": "u2", "created_at": "2021-06-02T00:00:00Z"},
            {"repo_name": "org-alpha/repo-3", "event_type": "PushEvent", "actor_login": "u1", "created_at": "2024-01-01T00:00:00Z"},
            {"repo_name": "org-alpha/repo-3", "event_type": "PushEvent", "actor_login": "u4", "created_at": "2024-01-02T00:00:00Z"},
            {"repo_name": "org-beta/repo-a", "event_type": "PushEvent", "actor_login": "b1", "created_at": "2020-09-01T00:00:00Z"},
            {"repo_name": "org-beta/repo-a", "event_type": "PushEvent", "actor_login": "b2", "created_at": "2023-03-01T00:00:00Z"},
            {"repo_name": "org-gamma/repo-x", "event_type": "PushEvent", "actor_login": "g1", "created_at": "2023-03-01T00:00:00Z"},
            {"repo_name": "org-gamma/repo-x", "event_type": "PushEvent", "actor_login": "g2", "created_at": "2023-03-02T00:00:00Z"},
        ]
    )

    future_burst = pl.DataFrame(
        [
            {
                "repo_name": "org-gamma/repo-x" if idx % 2 == 0 else "org-alpha/repo-3",
                "event_type": "PullRequestEvent",
                "actor_login": f"future_actor_{idx}",
                "created_at": "2025-01-01T00:00:00Z" if idx == 0 else f"2025-0{(idx % 9) + 1}-15T10:00:00Z",
            }
            for idx in range(500)
        ]
        + [
            {
                "repo_name": "org-gamma/repo-only-2025",
                "event_type": "PushEvent",
                "actor_login": f"late_{idx}",
                "created_at": "2025-04-01T00:00:00Z",
            }
            for idx in range(100)
        ]
    )

    org_meta = pl.DataFrame(
        [
            {
                "org_name": name,
                "account_type": "Organization",
                "enterprise": name,
                "org_category": "Tech Enterprise",
                "country": "United States",
                "country_iso2": "US",
                "continent": "North America",
                "subregion": "North America",
            }
            for name in ("org-alpha", "org-beta", "org-gamma")
        ]
    )

    repo_stats_base = compute_pre_cutoff_repo_stats_from_events(
        baseline_events,
        start_utc=EXTRACTION_START_UTC,
        cutoff_utc=PRE_CUTOFF_END_UTC,
    )
    repo_stats_perturbed = compute_pre_cutoff_repo_stats_from_events(
        pl.concat([baseline_events, future_burst]),
        start_utc=EXTRACTION_START_UTC,
        cutoff_utc=PRE_CUTOFF_END_UTC,
    )
    assert repo_stats_base.equals(repo_stats_perturbed)

    orgs_base = select_core_and_external_oos_orgs(
        org_meta.join(aggregate_org_pre_cutoff_stats(repo_stats_base), on="org_name", how="left").fill_null(0),
        cfg,
    )
    orgs_perturbed = select_core_and_external_oos_orgs(
        org_meta.join(aggregate_org_pre_cutoff_stats(repo_stats_perturbed), on="org_name", how="left").fill_null(0),
        cfg,
    )
    assert orgs_base.equals(orgs_perturbed)

    repos_base = select_repositories_per_org(repo_stats_base, orgs_base, cfg)
    repos_perturbed = select_repositories_per_org(repo_stats_perturbed, orgs_perturbed, cfg)
    assert repos_base.equals(repos_perturbed)
    assert "org-gamma/repo-only-2025" not in repos_perturbed["repo_name"].to_list()


def test_average_rank_tie_breaking_and_max_five_repos_cap() -> None:
    cfg = Step1Config(top_core_orgs_limit=10, max_repos_per_org=MAX_REPOS_PER_ORG, min_regional_core_orgs=0)

    orgs = pl.DataFrame(
        [
            {
                "org_name": org_name,
                "account_type": "Organization",
                "enterprise": org_name,
                "org_category": "Tech Enterprise",
                "country": "Germany",
                "country_iso2": "DE",
                "continent": "Europe",
                "subregion": "Europe",
                "pre_cutoff_contributors": 500,
                "pre_cutoff_events": 10_000,
            }
            for org_name in ("org-small", "org-exact", "org-giant")
        ]
    )
    org_rankings = select_core_and_external_oos_orgs(orgs, cfg)

    small_repos = [
        {"org_name": "org-small", "repo_name": "org-small/r-tie-b", "pre_cutoff_contributors": 20, "pre_cutoff_events": 100},
        {"org_name": "org-small", "repo_name": "org-small/r-tie-a", "pre_cutoff_contributors": 10, "pre_cutoff_events": 200},
        {"org_name": "org-small", "repo_name": "org-small/r-low", "pre_cutoff_contributors": 5, "pre_cutoff_events": 50},
    ]
    exact_repos = [
        {
            "org_name": "org-exact",
            "repo_name": f"org-exact/repo-{idx}",
            "pre_cutoff_contributors": 10 + idx,
            "pre_cutoff_events": 100 * (idx + 1),
        }
        for idx in range(5)
    ]
    giant_repos = [
        {
            "org_name": "org-giant",
            "repo_name": f"org-giant/repo-{idx:03d}",
            "pre_cutoff_contributors": 2 + (idx % 30),
            "pre_cutoff_events": 50 + idx * 15,
        }
        for idx in range(65)
    ]

    repo_candidates = pl.DataFrame(small_repos + exact_repos + giant_repos)
    selected = select_repositories_per_org(repo_candidates, org_rankings, cfg)

    counts = dict(selected.group_by("org_name").len().iter_rows())
    assert counts["org-small"] == 3
    assert counts["org-exact"] == 5
    assert counts["org-giant"] == 5
    assert int(selected["repo_rank_within_org"].max() or 0) == 5

    small_ordered = selected.filter(pl.col("org_name") == "org-small")["repo_name"].to_list()
    assert small_ordered == ["org-small/r-tie-a", "org-small/r-tie-b", "org-small/r-low"]


def test_core_vs_external_oos_disjointness_and_continental_supplementation() -> None:
    country, iso2, continent = normalize_country_and_continent("Melbourne, Australia")
    assert (country, iso2, continent) == ("Australia", "AU", "Oceania")

    cfg = Step1Config(
        top_core_orgs_limit=3,
        max_repos_per_org=5,
        min_regional_core_orgs=1,
        min_external_oos_sea_sa_repos=20,
        min_external_oos_sea_sa_events=50_000,
    )

    candidates = pl.DataFrame(
        [
            {"org_name": "na-1", "account_type": "Organization", "enterprise": "NA1", "org_category": "Tech", "country": "United States", "country_iso2": "US", "continent": "North America", "subregion": "North America", "pre_cutoff_contributors": 900, "pre_cutoff_events": 90_000},
            {"org_name": "na-2", "account_type": "Organization", "enterprise": "NA2", "org_category": "Tech", "country": "United States", "country_iso2": "US", "continent": "North America", "subregion": "North America", "pre_cutoff_contributors": 800, "pre_cutoff_events": 80_000},
            {"org_name": "eu-1", "account_type": "Organization", "enterprise": "EU1", "org_category": "Tech", "country": "Germany", "country_iso2": "DE", "continent": "Europe", "subregion": "Europe", "pre_cutoff_contributors": 700, "pre_cutoff_events": 70_000},
            {"org_name": "eu-dropped", "account_type": "Organization", "enterprise": "EU2", "org_category": "Tech", "country": "France", "country_iso2": "FR", "continent": "Europe", "subregion": "Europe", "pre_cutoff_contributors": 400, "pre_cutoff_events": 40_000},
            {"org_name": "africa-supp", "account_type": "Organization", "enterprise": "AF1", "org_category": "Civic", "country": "Kenya", "country_iso2": "KE", "continent": "Africa", "subregion": "Africa", "pre_cutoff_contributors": 50, "pre_cutoff_events": 5_000},
            {"org_name": "east-asia-supp", "account_type": "Organization", "enterprise": "EA1", "org_category": "Tech", "country": "Japan", "country_iso2": "JP", "continent": "Asia", "subregion": "East Asia", "pre_cutoff_contributors": 60, "pre_cutoff_events": 6_000},
            {"org_name": "personal-user", "account_type": "User", "enterprise": "Solo", "org_category": "Other", "country": "United States", "country_iso2": "US", "continent": "North America", "subregion": "North America", "pre_cutoff_contributors": 9_999, "pre_cutoff_events": 999_999},
            {"org_name": "sg-oos", "account_type": "Organization", "enterprise": "SG1", "org_category": "Gov", "country": "Singapore", "country_iso2": "SG", "continent": "Asia", "subregion": "Southeast Asia", "pre_cutoff_contributors": 200, "pre_cutoff_events": 12_000},
            {"org_name": "in-oos", "account_type": "Organization", "enterprise": "IN1", "org_category": "Tech", "country": "India", "country_iso2": "IN", "continent": "Asia", "subregion": "South Asia", "pre_cutoff_contributors": 300, "pre_cutoff_events": 15_000},
            {"org_name": "au-oos", "account_type": "Organization", "enterprise": "AU1", "org_category": "Tech", "country": "Australia", "country_iso2": "AU", "continent": "Oceania", "subregion": "Oceania", "pre_cutoff_contributors": 250, "pre_cutoff_events": 20_000},
        ]
    )

    ranked = select_core_and_external_oos_orgs(
        candidates,
        cfg,
        sea_sa_candidate_repo_count=10,
    )
    assert "personal-user" not in ranked["org_name"].to_list()

    stage_by_org = dict(ranked.select(["org_name", "selection_stage"]).iter_rows())
    assert stage_by_org["na-1"] == OrgSelectionStage.CORE_TOP100.value
    assert stage_by_org["na-2"] == OrgSelectionStage.CORE_TOP100.value
    assert stage_by_org["eu-1"] == OrgSelectionStage.CORE_TOP100.value
    assert stage_by_org["eu-dropped"] == OrgSelectionStage.UNSELECTED.value
    assert stage_by_org["africa-supp"] == OrgSelectionStage.CORE_CONTINENTAL_SUPPLEMENT.value
    assert stage_by_org["east-asia-supp"] == OrgSelectionStage.CORE_CONTINENTAL_SUPPLEMENT.value
    assert stage_by_org["sg-oos"] == OrgSelectionStage.EXTERNAL_OOS_PRIMARY.value
    assert stage_by_org["in-oos"] == OrgSelectionStage.EXTERNAL_OOS_PRIMARY.value
    assert stage_by_org["au-oos"] == OrgSelectionStage.EXTERNAL_OOS_OCEANIA_SUPPLEMENT.value

    core_orgs = set(
        ranked.filter(
            pl.col("selected") & (pl.col("partition_role") == PartitionRole.CORE.value)
        )["org_name"].to_list()
    )
    oos_orgs = set(
        ranked.filter(
            pl.col("selected") & (pl.col("partition_role") == PartitionRole.EXTERNAL_OOS.value)
        )["org_name"].to_list()
    )
    assert core_orgs.isdisjoint(oos_orgs)


def test_utc_half_open_boundary_alias_merge_and_polars_parquet_round_trip(tmp_path: Path) -> None:
    cfg = Step1Config(project_root=tmp_path)
    audit_csv = cfg.audit_csv_path
    audit_csv.parent.mkdir(parents=True, exist_ok=True)
    audit_csv.write_text(
        "repo,status,canonical_name,repo_id,gh_created_at,ch_first_ts,ch_first_number,has_gap,window_affected,confirmed_aliases_count,confirmed_aliases_detail,notes\n"
        "neworg/project,ok,neworg/project,101,2018-01-01 00:00:00+00:00,2022-06-01 00:00:00+00:00,55,True,True,1,oldorg/project,transfer\n",
        encoding="utf-8",
    )
    identity = load_repo_identity_audit(audit_csv)
    assert identity.alias_to_canonical == {"oldorg/project": "neworg/project"}
    assert identity.in_window_alias_pairs == (("oldorg/project", "neworg/project"),)

    old_csv = tmp_path / "oldorg" / "oldorg_project.csv"
    new_csv = tmp_path / "neworg" / "neworg_project.csv"

    _write_raw_events_csv(
        old_csv,
        [
            _make_raw_csv_row("oldorg/project", "PushEvent", "alice", "2020-08-31 23:59:59"),
            _make_raw_csv_row("oldorg/project", "PullRequestReviewEvent", "alice", "2020-09-01 00:00:00"),
            _make_raw_csv_row("oldorg/project", "PushEvent", "dependabot[bot]", "2021-05-01 12:00:00", comment_id=99),
        ],
    )
    _write_raw_events_csv(
        new_csv,
        [
            _make_raw_csv_row("oldorg/project", "PushEvent", "dependabot[bot]", "2021-05-01 12:00:00", comment_id=99),
            _make_raw_csv_row("neworg/project", "WatchEvent", "star_user", "2024-12-20 08:00:00", comment_id=101),
            _make_raw_csv_row("neworg/project", "PullRequestEvent", "bob", "2025-09-30 23:59:59", merged=1, merged_at="2025-09-30 23:59:59", comment_id=102),
            _make_raw_csv_row("neworg/project", "PushEvent", "bob", "2025-10-01 00:00:00", comment_id=103),
            _make_raw_csv_row("neworg/project", "PushEvent", "bob", "2025-09-30T23:30:00-02:00", comment_id=104),
        ],
    )

    out_pq = cfg.parquet_output_dir / "core" / "neworg__project.parquet"
    metrics = consolidate_single_repository_parquet(
        canonical_repo_name="neworg/project",
        partition_role=PartitionRole.CORE.value,
        csv_paths=[new_csv, old_csv],
        output_parquet_path=out_pq,
        alias_to_canonical=identity.alias_to_canonical,
        config=cfg,
        reuse_existing_parquet=False,
    )

    assert metrics["total_events"] == 4
    assert metrics["pr_review_events"] == 1
    assert metrics["min_created_at"] == EXTRACTION_START_UTC
    assert metrics["max_created_at"] < EXTRACTION_END_UTC

    round_trip_df = pl.read_parquet(out_pq)
    assert_exact_polars_schema(
        round_trip_df.schema,
        STEP1_EVENTS_PARQUET_SCHEMA,
        context="round_trip",
    )
    assert set(round_trip_df["repo_name"].to_list()) == {"neworg/project"}
    assert set(round_trip_df["org_name"].to_list()) == {"neworg"}
    assert "oldorg/project" in set(round_trip_df["raw_repo_name"].to_list())
    assert "dependabot[bot]" in set(round_trip_df["actor_login"].to_list())
    assert "WatchEvent" in set(round_trip_df["event_type"].cast(pl.String).to_list())


def test_local_cache_reuse_and_incremental_missing_repo_detection(tmp_path: Path) -> None:
    cfg = Step1Config(
        project_root=tmp_path,
        top_core_orgs_limit=2,
        max_repos_per_org=2,
        min_regional_core_orgs=0,
        min_external_oos_sea_sa_repos=1,
        min_external_oos_sea_sa_events=1,
    )

    cached_repo = "google/cached-repo"
    missing_repo = "GovTechSG/missing-oos-repo"

    cached_dir = cfg.raw_events_dir / "North America" / "google"
    cached_csv = cached_dir / "google_cached-repo.csv"
    cached_pop = cached_dir / "google_cached-repo_popularity_daily.csv"
    _write_raw_events_csv(
        cached_csv,
        [
            _make_raw_csv_row(cached_repo, "PullRequestReviewEvent", "dev1", "2021-01-10 10:00:00"),
            _make_raw_csv_row(cached_repo, "PushEvent", "dev2", "2023-06-15 14:00:00", comment_id=11),
        ],
    )
    _write_popularity_csv(cached_pop, [(cached_repo, "WatchEvent", "2021-01-10", 7)])

    sig = compute_extraction_signature(cached_repo, EXTRACTION_START_UTC, EXTRACTION_END_UTC)
    chunk_manifest = cached_dir / "._chunks_google_cached-repo" / "_manifest.json"
    chunk_manifest.parent.mkdir(parents=True, exist_ok=True)
    chunk_manifest.write_text(
        json.dumps(
            {
                "signature": sig,
                "windows": {
                    "20200901000000_20251001000000_all": {
                        "status": "done",
                        "file_path": str(cached_csv),
                        "rows": 2,
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    scripts_dir = tmp_path / "scripts"
    scripts_dir.mkdir(parents=True, exist_ok=True)
    (scripts_dir / "top_100_github_orgs.json").write_text(
        json.dumps([{"org_name": "google"}]),
        encoding="utf-8",
    )
    (scripts_dir / "top_regional_github_orgs.json").write_text(
        json.dumps([{"org_name": "GovTechSG"}]),
        encoding="utf-8",
    )
    (scripts_dir / "atlassian.json").write_text("[]", encoding="utf-8")

    with (cached_dir / "google_selection_manifest.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["full_name", "stars", "fork", "archived", "language"])
        w.writerow([cached_repo, "100", "False", "False", "Python"])

    oos_dir = cfg.raw_events_more_dir / "GovTechSG"
    oos_dir.mkdir(parents=True, exist_ok=True)
    with (oos_dir / "GovTechSG_selection_manifest.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["full_name", "stars", "fork", "archived", "language"])
        w.writerow([missing_repo, "50", "False", "False", "TypeScript"])

    discovered = discover_local_repo_cache([cfg.raw_events_dir, cfg.raw_events_more_dir])
    assert cached_repo in discovered
    assert plan_incremental_repo_fetches([cached_repo, missing_repo], discovered) == [missing_repo]

    streamed_event_queries: list[tuple[str, str]] = []

    def _mock_ch_handler(url: str, sql: str, stream: bool) -> _MockStreamResponse:
        if "GROUP BY org_name" in sql:
            body = "\n".join(
                [
                    json.dumps({"org_name": "google", "pre_cutoff_contributors": 25, "pre_cutoff_events": 400}),
                    json.dumps({"org_name": "GovTechSG", "pre_cutoff_contributors": 12, "pre_cutoff_events": 150}),
                ]
            )
            return _MockStreamResponse(body)
        if "full_horizon_events" in sql:
            body = "\n".join(
                [
                    json.dumps({"repo_name": cached_repo, "pre_cutoff_contributors": 25, "pre_cutoff_events": 400, "full_horizon_events": 500}),
                    json.dumps({"repo_name": missing_repo, "pre_cutoff_contributors": 12, "pre_cutoff_events": 150, "full_horizon_events": 200}),
                ]
            )
            return _MockStreamResponse(body)
        if "toDate(created_at) AS date" in sql and "event_count" in sql:
            assert "cached-repo" not in url
            pop_csv_text = (
                '"repo_name","event_type","date","event_count"\n'
                f'"{missing_repo}","ForkEvent","2025-02-01","3"\n'
            )
            return _MockStreamResponse(pop_csv_text)
        streamed_event_queries.append((url, sql))
        assert "cached-repo" not in url
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(EXPORT_COLUMNS), quoting=csv.QUOTE_ALL)
        writer.writeheader()
        writer.writerow(_make_raw_csv_row(missing_repo, "PushEvent", "sg_dev1", "2024-12-20 09:00:00", comment_id=201))
        writer.writerow(_make_raw_csv_row(missing_repo, "PullRequestEvent", "sg_dev2", "2025-03-10 11:00:00", comment_id=202))
        return _MockStreamResponse(buf.getvalue())

    mock_session = _MockClickHouseSession(_mock_ch_handler)
    mock_client = ClickHouseHttpClient(session=mock_session, min_interval_sec=0.0, sleep_fn=lambda _: None)

    summary = run_step1_pipeline(cfg, client=mock_client, reuse_existing_parquet=False)
    assert summary["reused_local_repos"] == 1
    assert summary["incremental_fetched_items"] == 1
    assert len(streamed_event_queries) == 1

    manifest_df = pl.read_parquet(cfg.manifest_parquet_path)
    assert_exact_polars_schema(manifest_df.schema, STEP1_MANIFEST_SCHEMA, context="e2e_manifest")
    assert_exact_polars_schema(
        pl.read_parquet(cfg.org_rankings_parquet_path).schema,
        STEP1_ORG_RANKING_SCHEMA,
        context="e2e_org_rankings",
    )
    assert_exact_polars_schema(
        pl.read_parquet(cfg.popularity_parquet_path).schema,
        STEP1_POPULARITY_PARQUET_SCHEMA,
        context="e2e_popularity",
    )
    origins = dict(manifest_df.select(["repo_name", "source_origin"]).iter_rows())
    assert origins[cached_repo] == "local_cache"
    assert origins[missing_repo] == "clickhouse_incremental"

    streamed_event_queries.clear()
    second_summary = run_step1_pipeline(cfg, client=mock_client, reuse_existing_parquet=True)
    assert second_summary["reused_local_repos"] == 2
    assert second_summary["incremental_fetched_items"] == 0
    assert len(streamed_event_queries) == 0


def test_quota_exceeded_cli_returns_exit_42(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def _raise_quota(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise ClickHouseError(
            "Code: 201. DB::Exception: Quota for user play exceeded.",
            status_code=403,
            exception_code="201",
            quota_exceeded=True,
            retry_after_ts=datetime(2026, 11, 27, 16, 0, 0, tzinfo=UTC),
        )

    monkeypatch.setattr(
        "software_team_performance.extraction.pipeline.run_step1_pipeline",
        _raise_quota,
    )
    rc = step1_cli_main(["--project-root", str(tmp_path)])
    assert rc == QUOTA_EXIT_CODE
