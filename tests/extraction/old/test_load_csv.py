import logging
from pathlib import Path

import pandas as pd
import pytest

from software_team_performance.extraction.load_csv import (
    EVENT_DTYPES,
    _parse_created_at,
    load_csv,
    select_csv_files,
)


def _write_events(path, timestamps):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "repo_name": ["example/org-repo"] * len(timestamps),
            "created_at": timestamps,
            "event_type": ["PushEvent"] * len(timestamps),
        }
    ).to_csv(path, index=False)


def _write_full_events(path: Path, row_count: int = 1, **column_overrides) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data: dict[str, list] = {}
    for col, dtype in EVENT_DTYPES.items():
        if col in column_overrides:
            val = column_overrides[col]
            if isinstance(val, list):
                data[col] = list(val)
            else:
                data[col] = [val] * row_count
        else:
            if col == "repo_name":
                data[col] = ["example/org-repo"] * row_count
            elif col == "event_type":
                data[col] = ["PushEvent"] * row_count
            elif col == "created_at":
                data[col] = ["2022-01-01T00:00:00Z"] * row_count
            elif col == "date":
                data[col] = ["2022-01-01"] * row_count
            elif dtype == "Int64":
                data[col] = [1] * row_count
            elif dtype == "boolean":
                data[col] = [False] * row_count
            else:
                data[col] = ["val"] * row_count

    lengths = [len(v) for v in data.values() if isinstance(v, list)]
    target_len = max(lengths) if lengths else row_count
    for col, val in list(data.items()):
        if len(val) != target_len:
            if len(val) == 1:
                data[col] = val * target_len
    pd.DataFrame(data).to_csv(path, index=False)


def test_select_csv_files_combines_continent_org_and_repo_filters(tmp_path):
    root = tmp_path / "events"
    repo_csv = root / "Europe" / "example" / "example_org-repo.csv"
    _write_events(repo_csv, ["2022-01-01"])
    _write_events(root / "Europe" / "example" / "example_another-repo.csv", ["2022-01-01"])
    _write_events(root / "Asia" / "example" / "example_org-repo.csv", ["2022-01-01"])
    _write_events(
        root / "Europe" / "example" / "example_org-repo_popularity_daily.csv",
        ["2022-01-01"],
    )
    _write_events(
        root / "Europe" / "example" / "example_selection_manifest.csv",
        ["2022-01-01"],
    )
    _write_events(
        root / "Europe" / "example" / "._chunks_example_org-repo" / "events.csv",
        ["2022-01-01"],
    )

    files = select_csv_files(
        data_dir=root,
        continents="Europe",
        orgs=["example"],
        repos="example/org-repo",
    )

    assert files == [repo_csv]


def test_load_csv_filters_years_and_yields_bounded_chunks(tmp_path):
    root = tmp_path / "events"
    _write_events(
        root / "North America" / "example" / "example_org-repo.csv",
        ["2021-12-31 23:59:59", "2022-01-01 00:00:00", "2023-06-01 12:00:00"],
    )

    chunks = list(
        load_csv(
            data_dir=root,
            year_range=(2022, 2022),
            continents="North America",
            orgs="example",
            repos="org-repo",
            chunksize=1,
        )
    )

    assert [len(chunk) for chunk in chunks] == [1]
    assert chunks[0]["created_at"].tolist() == ["2022-01-01 00:00:00"]


def test_select_csv_files_enforces_combined_size_limit(tmp_path):
    root = tmp_path / "events"
    csv_path = root / "Europe" / "example" / "example_org-repo.csv"
    _write_events(csv_path, ["2022-01-01"])

    with pytest.raises(ValueError, match="exceeding max_total_size_mb"):
        select_csv_files(data_dir=root, max_total_size_mb=0.000001)


def test_load_csv_rejects_invalid_chunk_size(tmp_path):
    with pytest.raises(ValueError, match="chunksize must be a positive integer"):
        list(load_csv(data_dir=tmp_path, chunksize=0))


def test_load_csv_validates_eagerly(tmp_path):
    with pytest.raises(ValueError, match="chunksize must be a positive integer"):
        load_csv(data_dir=tmp_path, chunksize=0)

    with pytest.raises(ValueError, match="year_range must be a pair of years in ascending order"):
        load_csv(data_dir=tmp_path, year_range=(2023, 2022))

    with pytest.raises(FileNotFoundError):
        load_csv(data_dir=tmp_path / "nonexistent")


def test_dtypes_stable_across_chunks(tmp_path):
    root = tmp_path / "events"
    repo_csv = root / "Europe" / "example" / "example_org-repo.csv"
    _write_full_events(repo_csv, row_count=2, number=[None, 5])

    chunks = list(load_csv(data_dir=root, chunksize=1))
    assert len(chunks) == 2
    assert chunks[0].dtypes.equals(chunks[1].dtypes)
    assert chunks[0]["number"].dtype == "Int64"
    assert chunks[1]["number"].dtype == "Int64"
    assert pd.isna(chunks[0]["number"].iloc[0])
    assert chunks[1]["number"].iloc[0] == 5


def test_boolean_columns_parse(tmp_path):
    root = tmp_path / "events"
    repo_csv = root / "Europe" / "example" / "example_org-repo.csv"
    _write_full_events(repo_csv, row_count=3, merged=[True, False, None])

    chunks = list(load_csv(data_dir=root))
    assert len(chunks) == 1
    col = chunks[0]["merged"]
    assert col.dtype == "boolean"
    assert col.tolist()[:2] == [True, False]
    assert col.iloc[2] is pd.NA


def test_invalid_int_value_raises_with_path(tmp_path):
    root = tmp_path / "events"
    repo_csv = root / "Europe" / "example" / "example_org-repo.csv"
    repo_csv.parent.mkdir(parents=True, exist_ok=True)
    with repo_csv.open("w", encoding="utf-8") as f:
        f.write("repo_name,event_type,created_at,additions\n")
        f.write("example/org-repo,PushEvent,2022-01-01,not_an_int\n")

    with pytest.raises(ValueError) as exc_info:
        list(load_csv(data_dir=root))
    assert str(repo_csv) in str(exc_info.value)


def test_usecols_projection(tmp_path):
    root = tmp_path / "events"
    repo_csv = root / "Europe" / "example" / "example_org-repo.csv"
    _write_events(
        repo_csv,
        ["2021-06-01 12:00:00", "2022-06-01 12:00:00", "2023-06-01 12:00:00"],
    )

    chunks = list(
        load_csv(
            data_dir=root,
            year_range=(2022, 2022),
            usecols=["event_type", "repo_name"],
        )
    )
    assert len(chunks) == 1
    assert list(chunks[0].columns) == ["event_type", "repo_name"]
    assert len(chunks[0]) == 1
    assert "created_at" not in chunks[0].columns


@pytest.mark.parametrize("usecols", [None, "omitted"])
def test_load_csv_defaults_to_all_columns(tmp_path, usecols):
    root = tmp_path / "events"
    repo_csv = root / "Europe" / "example" / "example_org-repo.csv"
    repo_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "repo_name": ["example/org-repo"],
            "event_type": ["PushEvent"],
            "created_at": ["2022-01-01"],
            "extra_column": ["extra value"],
        }
    ).to_csv(repo_csv, index=False)

    kwargs = {} if usecols == "omitted" else {"usecols": usecols}
    chunks = list(load_csv(data_dir=root, **kwargs))

    assert len(chunks) == 1
    assert list(chunks[0].columns) == [
        "repo_name",
        "event_type",
        "created_at",
        "extra_column",
    ]
    assert chunks[0]["extra_column"].tolist() == ["extra value"]


def test_usecols_missing_column_raises(tmp_path):
    root = tmp_path / "events"
    repo_csv = root / "Europe" / "example" / "example_org-repo.csv"
    _write_events(repo_csv, ["2022-01-01"])

    with pytest.raises(ValueError) as exc_info:
        list(load_csv(data_dir=root, usecols=["nonexistent_col"]))
    assert "nonexistent_col" in str(exc_info.value)
    assert str(repo_csv) in str(exc_info.value)


def test_mixed_timezone_timestamps(tmp_path):
    root = tmp_path / "events"
    repo_csv = root / "Europe" / "example" / "example_org-repo.csv"
    _write_events(
        repo_csv,
        ["2022-01-01T00:00:00Z", "2022-06-01T10:00:00+02:00", "2023-01-01 00:00:00"],
    )

    chunks = list(load_csv(data_dir=root, year_range=(2022, 2022)))
    total_rows = sum(len(c) for c in chunks)
    assert total_rows == 2
    assert "2023-01-01 00:00:00" not in pd.concat(chunks)["created_at"].tolist()


def test_env_var_overrides_default_dir(tmp_path, monkeypatch):
    root = tmp_path / "events"
    repo_csv = root / "Europe" / "example" / "example_org-repo.csv"
    _write_events(repo_csv, ["2022-01-01"])

    monkeypatch.setenv("STP_GITHUB_EVENTS_DIR", str(root))
    files = select_csv_files()
    assert files == [repo_csv]


def test_skips_csv_without_required_columns(tmp_path, caplog):
    root = tmp_path / "events"
    repo_csv = root / "Europe" / "example" / "example_foo.csv"
    repo_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "repo_name": ["example/foo"],
            "event_type": ["PushEvent"],
        }
    ).to_csv(repo_csv, index=False)

    caplog.set_level(logging.WARNING, logger="software_team_performance.extraction.load_csv")
    files = select_csv_files(data_dir=root)
    assert files == []
    assert any(
        record.levelno == logging.WARNING
        and str(repo_csv) in record.getMessage()
        and "created_at" in record.getMessage()
        for record in caplog.records
    )


def test_validate_repo_name_mismatch_raises(tmp_path):
    root = tmp_path / "events"
    repo_csv = root / "Europe" / "example" / "example_org-repo.csv"
    repo_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "repo_name": ["wrong_org/wrong_repo"],
            "event_type": ["PushEvent"],
            "created_at": ["2022-01-01"],
        }
    ).to_csv(repo_csv, index=False)

    with pytest.raises(ValueError) as exc_info:
        list(load_csv(data_dir=root, validate_repo_name=True))
    assert str(repo_csv) in str(exc_info.value)
    assert "wrong_org/wrong_repo" in str(exc_info.value)


def test_empty_file_skipped_and_header_only_yields_nothing(tmp_path, caplog):
    root = tmp_path / "events"
    empty_csv = root / "Europe" / "example" / "example_empty.csv"
    empty_csv.parent.mkdir(parents=True, exist_ok=True)
    empty_csv.touch()

    header_csv = root / "Europe" / "example" / "example_header.csv"
    _write_events(header_csv, [])

    with caplog.at_level(logging.WARNING):
        files = select_csv_files(data_dir=root)
    assert empty_csv not in files
    assert header_csv in files
    assert any(
        record.levelno == logging.WARNING and "example_empty.csv" in record.message
        for record in caplog.records
    )

    chunks = list(load_csv(data_dir=root))
    assert len(chunks) == 0


def test_accepts_numpy_integers(tmp_path):
    np = pytest.importorskip("numpy")
    root = tmp_path / "events"
    repo_csv = root / "Europe" / "example" / "example_org-repo.csv"
    _write_events(repo_csv, ["2022-01-01", "2022-06-01"])

    chunks = list(
        load_csv(
            data_dir=root,
            chunksize=np.int64(2),
            year_range=(np.int64(2022), np.int64(2022)),
        )
    )
    assert len(chunks) == 1
    assert len(chunks[0]) == 2


@pytest.mark.parametrize(
    "repos",
    ["org-repo", ["org-repo"], "example/org-repo", {"example/org-repo"}],
)
def test_repo_filter_str_vs_list_and_slug_vs_full_name(tmp_path, repos):
    root = tmp_path / "events"
    repo_csv = root / "Europe" / "example" / "example_org-repo.csv"
    _write_events(repo_csv, ["2022-01-01"])
    other_csv = root / "Europe" / "example" / "example_other-repo.csv"
    _write_events(other_csv, ["2022-01-01"])

    files = select_csv_files(data_dir=root, repos=repos)
    assert files == [repo_csv]


def test_real_sample_rows_parse(tmp_path: Path) -> None:
    row1 = (
        "silverstripe/silverstripe-cms,IssueCommentEvent,emteknetnz,2020-09-01 03:31:38,2020-09-01,created,2546,"
        "684175255,emteknetnz,MEMBER,0,1970-01-01 00:00:00,1970-01-01 00:00:00,,0,0,0,0,0,0,open,[],,[],none,[],"
        '0,0,,none,,,FIX Improve placement of \'navigate up\' action for CMSMain list view,"This pull request hasn\'t '
        'had any activity for a while. Are you going to be doing further work on it, or would you prefer to close it now?",'
        ",,,,,,0,[],0"
    )
    row2 = (
        "silverstripe/silverstripe-cms,IssueCommentEvent,unclecheese,2020-09-02 02:20:22,2020-09-02,created,2570,"
        "685244940,unclecheese,CONTRIBUTOR,0,1970-01-01 00:00:00,2020-09-02 02:20:22,,0,0,0,0,0,1,closed,[],,[],"
        "none,[],0,0,,none,,,NEW: Add getPageByLink GraphQL operation,"
        "Superceded by GraphQL 4 compat: https://github.com/silverstripe/silverstripe-cms/pull/2577/commits/43fa0b67db4c2aebf6d0c8423fd2890c92555263"
        ",,,,,,,0,[],0"
    )
    header = ",".join(f'"{col}"' for col in EVENT_DTYPES)
    csv_path = tmp_path / "Europe" / "silverstripe" / "silverstripe_silverstripe-cms.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        f.write("\r\n".join([header, row1, row2]) + "\r\n")

    chunks = list(load_csv(data_dir=tmp_path, validate_repo_name=True))
    assert len(chunks) == 1
    df = chunks[0]
    assert df.shape == (2, 43)
    for col in ("merged", "maintainer_can_modify", "locked"):
        assert df[col].dtype == "boolean"
        assert df[col].tolist() == [False, False]
    assert df["number"].dtype == "Int64"
    assert df["number"].tolist() == [2546, 2570]
    expected_body = (
        "This pull request hasn't had any activity for a while. "
        "Are you going to be doing further work on it, or would you prefer to close it now?"
    )
    assert df["body"].iloc[0] == expected_body


def test_boolean_zero_one_and_empty(tmp_path: Path) -> None:
    root = tmp_path / "events"
    repo_csv = root / "Europe" / "example" / "example_org-repo.csv"
    repo_csv.parent.mkdir(parents=True, exist_ok=True)
    with repo_csv.open("w", encoding="utf-8", newline="") as f:
        f.write("repo_name,event_type,created_at,merged\n")
        f.write("example/org-repo,PushEvent,2022-01-01,1\n")
        f.write("example/org-repo,PushEvent,2022-01-01,0\n")
        f.write("example/org-repo,PushEvent,2022-01-01,\n")

    chunks = list(load_csv(data_dir=root))
    assert len(chunks) == 1
    col = chunks[0]["merged"]
    assert col.dtype == "boolean"
    assert col.tolist()[:2] == [True, False]
    assert col.iloc[2] is pd.NA


def test_invalid_boolean_value_raises_with_path(tmp_path: Path) -> None:
    root = tmp_path / "events"
    repo_csv = root / "Europe" / "example" / "example_org-repo.csv"
    repo_csv.parent.mkdir(parents=True, exist_ok=True)
    with repo_csv.open("w", encoding="utf-8", newline="") as f:
        f.write("repo_name,event_type,created_at,merged\n")
        f.write("example/org-repo,PushEvent,2022-01-01,2\n")

    with pytest.raises(ValueError) as exc_info:
        list(load_csv(data_dir=root))
    assert str(repo_csv) in str(exc_info.value)


def test_unparseable_created_at_raises_with_path(tmp_path: Path) -> None:
    root = tmp_path / "events"
    repo_csv = root / "Europe" / "example" / "example_org-repo.csv"
    _write_events(repo_csv, ["not-a-date"])

    with pytest.raises(ValueError) as exc_info:
        list(load_csv(data_dir=root, year_range=(2022, 2022)))
    assert str(repo_csv) in str(exc_info.value)


def test_date_only_created_at_is_naive_utc(tmp_path: Path) -> None:
    root = tmp_path / "events"
    repo_csv = root / "Europe" / "example" / "example_org-repo.csv"
    _write_events(repo_csv, ["2022-12-31", "2023-01-01"])

    chunks = list(load_csv(data_dir=root, year_range=(2022, 2022)))
    assert len(chunks) == 1
    assert len(chunks[0]) == 1
    assert chunks[0]["created_at"].tolist() == ["2022-12-31"]


def test_naive_before_aware_order(tmp_path: Path) -> None:
    root = tmp_path / "events"
    repo_csv = root / "Europe" / "example" / "example_org-repo.csv"
    _write_events(
        repo_csv,
        ["2023-01-01 00:00:00", "2022-06-01T10:00:00+02:00", "2022-01-01T00:00:00Z"],
    )

    chunks = list(load_csv(data_dir=root, year_range=(2022, 2022)))
    assert sum(len(c) for c in chunks) == 2


def test_empty_result_logs_info(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    root = tmp_path / "events"
    repo_csv = root / "Europe" / "example" / "example_org-repo.csv"
    _write_events(repo_csv, ["2022-01-01"])

    caplog.set_level(logging.INFO, logger="software_team_performance.extraction.load_csv")
    chunks = list(load_csv(data_dir=root, year_range=(1999, 1999)))
    assert chunks == []
    matching = [
        r
        for r in caplog.records
        if r.name == "software_team_performance.extraction.load_csv"
        and r.levelno == logging.INFO
        and "year_range" in r.getMessage()
    ]
    assert len(matching) == 1


def test_validate_repo_name_with_usecols(tmp_path: Path) -> None:
    root = tmp_path / "events"
    repo_csv = root / "Europe" / "example" / "example_org-repo.csv"
    _write_events(repo_csv, ["2022-01-01"])

    chunks = list(
        load_csv(
            data_dir=root,
            usecols=["event_type"],
            validate_repo_name=True,
        )
    )
    assert len(chunks) == 1
    assert list(chunks[0].columns) == ["event_type"]


@pytest.mark.parametrize(
    ("input_str", "expected_utc"),
    [
        ("2022-06-01T10:00:00+0200", "2022-06-01 08:00:00"),
        ("2022-06-01T10:00:00.123+02:00", "2022-06-01 08:00:00.123"),
        ("2022-06-01T10:00:00-05:00", "2022-06-01 15:00:00"),
        ("2022-06-01", "2022-06-01 00:00:00"),
        ("  2022-06-01T10:00:00Z  ", "2022-06-01 10:00:00"),
    ],
)
def test_parse_created_at_edge_cases(input_str: str, expected_utc: str) -> None:
    parsed = _parse_created_at(pd.Series([input_str]))
    assert parsed.iloc[0] == pd.Timestamp(expected_utc, tz="UTC")


def test_select_csv_files_skips_corrupted_header(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    root = tmp_path / "events"
    corrupt_csv = root / "Europe" / "example" / "example_corrupt.csv"
    corrupt_csv.parent.mkdir(parents=True, exist_ok=True)
    corrupt_csv.write_text("   \n\n", encoding="utf-8")

    caplog.set_level(logging.WARNING, logger="software_team_performance.extraction.load_csv")
    files = select_csv_files(data_dir=root)
    assert corrupt_csv not in files
    assert any(
        record.levelno == logging.WARNING
        and str(corrupt_csv) in record.getMessage()
        for record in caplog.records
    )


def test_select_csv_files_raises_on_permission_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "events"
    repo_csv = root / "Europe" / "example" / "example_org-repo.csv"
    _write_events(repo_csv, ["2022-01-01"])

    def mock_read_csv(*args, **kwargs):
        raise PermissionError("Permission denied")

    monkeypatch.setattr(pd, "read_csv", mock_read_csv)

    with pytest.raises(PermissionError):
        select_csv_files(data_dir=root)
