"""Memory-conscious selection and loading of extracted GitHub event CSVs."""

import logging
import math
import numbers
import os
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[3] / "data" / "raw" / "github_events"

EVENT_DTYPES: dict[str, str] = {
    "repo_name": "string",
    "event_type": "string",
    "actor_login": "string",
    "created_at": "string",
    "date": "string",
    "action": "string",
    "number": "Int64",
    "comment_id": "Int64",
    "creator_user_login": "string",
    "author_association": "string",
    "merged": "boolean",
    "merged_at": "string",
    "closed_at": "string",
    "merged_by": "string",
    "commits": "Int64",
    "additions": "Int64",
    "deletions": "Int64",
    "changed_files": "Int64",
    "review_comments": "Int64",
    "comments": "Int64",
    "state": "string",
    "labels": "string",
    "assignee": "string",
    "assignees": "string",
    "review_state": "string",
    "requested_reviewers": "string",
    "push_size": "Int64",
    "push_distinct_size": "Int64",
    "ref": "string",
    "ref_type": "string",
    "release_tag_name": "string",
    "member_login": "string",
    "title": "string",
    "body": "string",
    "commit_id": "string",
    "original_commit_id": "string",
    "head_sha": "string",
    "path": "string",
    "head_ref": "string",
    "base_ref": "string",
    "maintainer_can_modify": "boolean",
    "requested_teams": "string",
    "locked": "boolean",
}


def _as_filter_set(values: str | Iterable[str] | None) -> set[str] | None:
    if values is None:
        return None
    if isinstance(values, str):
        return {values}
    return set(values)


def _repository_name(csv_path: Path, organization: str) -> str | None:
    prefix = f"{organization}_"
    if not csv_path.stem.startswith(prefix):
        return None
    return f"{organization}/{csv_path.stem[len(prefix):]}"


def select_csv_files(
    *,
    data_dir: str | Path | None = None,
    continents: str | Iterable[str] | None = None,
    orgs: str | Iterable[str] | None = None,
    repos: str | Iterable[str] | None = None,
    max_total_size_mb: float | None = None,
) -> list[Path]:
    """Select repository event CSVs using the continent/organization/repository layout.

    ``repos`` accepts either repository slugs (for example ``"silverstripe-cms"``)
    or full names (for example ``"silverstripe/silverstripe-cms"``). Slug matching in
    ``repos`` works across organisations. When set, matching is exact. Only CSVs directly
    inside an organization directory are selected; chunk subdirectories, manifests,
    and popularity files are excluded.

    ``data_dir`` specifies the events root directory. If None, it resolves from the
    ``STP_GITHUB_EVENTS_DIR`` environment variable if set and non-empty, falling back
    to ``DEFAULT_DATA_DIR``.

    ``max_total_size_mb`` optionally limits the combined on-disk size (not memory use)
    of the selected CSVs before any of them are read.

    Candidates whose header can't be read are skipped with a WARNING.
    """
    if data_dir is None:
        env_val = os.environ.get("STP_GITHUB_EVENTS_DIR")
        data_dir = env_val if (env_val is not None and env_val.strip()) else DEFAULT_DATA_DIR

    root = Path(data_dir).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(f"GitHub events directory does not exist: {root}")
    if max_total_size_mb is not None and (
        not math.isfinite(max_total_size_mb) or max_total_size_mb <= 0
    ):
        raise ValueError("max_total_size_mb must be a positive finite number or None")

    continent_filter = _as_filter_set(continents)
    org_filter = _as_filter_set(orgs)
    repo_filter = _as_filter_set(repos)
    selected: list[Path] = []
    required_cols = {"repo_name", "event_type", "created_at"}

    for continent_dir in sorted(root.iterdir()):
        if not continent_dir.is_dir() or continent_dir.name.startswith((".", "_")):
            continue
        if continent_filter is not None and continent_dir.name not in continent_filter:
            continue

        for org_dir in sorted(continent_dir.iterdir()):
            if not org_dir.is_dir() or org_dir.name.startswith((".", "_")):
                continue
            organization = org_dir.name
            if org_filter is not None and organization not in org_filter:
                continue

            for csv_path in sorted(org_dir.glob("*.csv")):
                filename = csv_path.name.lower()
                if "popularity_daily" in filename or filename.endswith("_selection_manifest.csv"):
                    continue
                full_repo_name = _repository_name(csv_path, organization)
                if full_repo_name is None:
                    continue
                repo_slug = full_repo_name.split("/", 1)[1]
                if repo_filter is not None and not (
                    repo_slug in repo_filter or full_repo_name in repo_filter
                ):
                    continue

                if csv_path.stat().st_size == 0:
                    logger.warning("Skipping 0-byte file: %s", csv_path)
                    continue

                try:
                    header_df = pd.read_csv(csv_path, nrows=0)
                except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
                    logger.warning("Skipping unreadable CSV file %s: %s", csv_path, exc)
                    continue

                if not required_cols.issubset(header_df.columns):
                    logger.warning(
                        "Skipping CSV missing required columns in %s: missing %s",
                        csv_path,
                        sorted(required_cols - set(header_df.columns)),
                    )
                    continue

                selected.append(csv_path)

    if max_total_size_mb is not None:
        total_size_mb = sum(path.stat().st_size for path in selected) / (1024**2)
        if total_size_mb > max_total_size_mb:
            raise ValueError(
                f"Selected CSVs total {total_size_mb:.2f} MB, exceeding "
                f"max_total_size_mb={max_total_size_mb:.2f}. Narrow the filters "
                "or increase the size limit."
            )
    return selected


# An offset only counts when it follows a time component, so "2022-01-01" stays naive.
_TZ_SUFFIX_PATTERN = r"(?:[Zz]|\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?[+-]\d{2}(?::?\d{2})?)$"


def _parse_created_at(values: pd.Series) -> pd.Series:
    """Parse ISO 8601 timestamps to UTC; naive values are treated as UTC.

    Offset-aware and naive values are parsed in separate calls because pandas 2.x
    applies the offset of a preceding aware value to later naive values when
    both kinds are mixed in a single ``pd.to_datetime(..., format="ISO8601")`` call.
    """
    text = values.astype("string").str.strip()
    has_offset = text.str.contains(_TZ_SUFFIX_PATTERN, regex=True, na=False).astype(bool)
    result = pd.Series(pd.NaT, index=values.index, dtype="datetime64[ns, UTC]")
    for mask in (has_offset, ~has_offset):
        if mask.any():
            parsed = pd.to_datetime(
                text[mask], format="ISO8601", utc=True, errors="raise"
            )
            result.loc[mask] = parsed.astype("datetime64[ns, UTC]")
    return result


def _iter_chunks(
    *,
    csv_files: list[Path],
    chunksize: int,
    year_range: tuple[int, int] | None = None,
    continents: str | Iterable[str] | None = None,
    orgs: str | Iterable[str] | None = None,
    repos: str | Iterable[str] | None = None,
    data_dir: str | Path | None = None,
    usecols: Sequence[str] | None = None,
    validate_repo_name: bool = False,
) -> Iterator[pd.DataFrame]:
    yielded = False
    for csv_path in csv_files:
        try:
            header_df = pd.read_csv(csv_path, nrows=0)
        except Exception as exc:
            raise ValueError(f"Failed to read CSV header at {csv_path}: {exc}") from exc
        header_cols = list(header_df.columns)

        if usecols is not None:
            missing = [c for c in usecols if c not in header_cols]
            if missing:
                raise ValueError(
                    f"Requested column(s) {missing} not in CSV header: {csv_path}"
                )

        read_usecols = list(usecols) if usecols is not None else header_cols.copy()
        if year_range is not None and "created_at" not in read_usecols:
            read_usecols.append("created_at")
        if validate_repo_name and "repo_name" not in read_usecols:
            read_usecols.append("repo_name")

        file_dtypes = {
            col: EVENT_DTYPES.get(col, "string")
            for col in read_usecols
            if col in header_cols
        }

        try:
            reader = pd.read_csv(
                csv_path,
                chunksize=chunksize,
                dtype=file_dtypes,
                usecols=read_usecols,
            )
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Failed to read CSV at {csv_path}: {exc}") from exc

        while True:
            try:
                raw_chunk = next(reader)
            except StopIteration:
                break
            except (ValueError, TypeError) as exc:
                raise ValueError(f"Failed to read CSV at {csv_path}: {exc}") from exc

            if raw_chunk.empty:
                continue

            chunk = raw_chunk

            if validate_repo_name:
                expected_repo = _repository_name(csv_path, csv_path.parent.name)
                if expected_repo is None:
                    expected_repo = csv_path.stem
                mismatches = (chunk["repo_name"] != expected_repo).fillna(True)
                if mismatches.any():
                    offending_val = chunk.loc[mismatches, "repo_name"].iloc[0]
                    raise ValueError(
                        f"Repository name mismatch in {csv_path}: expected '{expected_repo}', got '{offending_val}'"
                    )

            if year_range is not None:
                if "created_at" not in chunk.columns:
                    raise ValueError(f"CSV has no 'created_at' column: {csv_path}")
                try:
                    created_at_dt = _parse_created_at(chunk["created_at"])
                except Exception as exc:
                    raise ValueError(
                        f"Failed to parse 'created_at' timestamps in {csv_path}: {exc}"
                    ) from exc
                event_years = created_at_dt.dt.year
                chunk = chunk.loc[event_years.between(year_range[0], year_range[1])].copy()
                if chunk.empty:
                    continue

            if usecols is not None:
                chunk = chunk[[c for c in dict.fromkeys(usecols) if c in chunk.columns]]

            yielded = True
            yield chunk

    if not yielded:
        logger.info(
            "load_csv yielded no data with filters: "
            "year_range=%s, continents=%s, orgs=%s, repos=%s, data_dir=%s",
            year_range,
            continents,
            orgs,
            repos,
            data_dir,
        )


def load_csv(
    *,
    year_range: tuple[int, int] | None = None,
    continents: str | Iterable[str] | None = None,
    orgs: str | Iterable[str] | None = None,
    repos: str | Iterable[str] | None = None,
    data_dir: str | Path | None = None,
    chunksize: int = 100_000,
    max_total_size_mb: float | None = None,
    usecols: Sequence[str] | None = None,
    validate_repo_name: bool = False,
) -> Iterator[pd.DataFrame]:
    """Yield filtered event-data chunks instead of concatenating CSVs in memory.

    The year range is inclusive and filters ``created_at`` by calendar year.
    Filters for continent, organization, and repository are combined with AND.
    Slug matching in ``repos`` works across organisations.

    ``data_dir`` specifies the events root directory. If None, it resolves from the
    ``STP_GITHUB_EVENTS_DIR`` environment variable if set and non-empty, falling back
    to ``DEFAULT_DATA_DIR``.

    ``max_total_size_mb`` limits the selected files' combined on-disk size (not memory use);
    ``chunksize`` bounds the number of CSV rows held by each yielded chunk.
    If ``usecols`` is omitted, all CSV columns are loaded. It can optionally
    restrict loaded columns to a specified sequence. When ``usecols`` is given,
    output columns follow the order of ``usecols`` (duplicates removed), not the
    file order. With ``validate_repo_name=True``,
    ``repo_name`` is read internally even if not in ``usecols``, and dropped
    before yielding.
    ``validate_repo_name`` verifies that each chunk's ``repo_name`` matches the
    organization/repository derived from the file path.
    """
    if not isinstance(chunksize, numbers.Integral) or isinstance(chunksize, bool) or chunksize <= 0:
        raise ValueError("chunksize must be a positive integer")
    if year_range is not None:
        try:
            valid_year_range = (
                len(year_range) == 2
                and all(isinstance(year, numbers.Integral) and not isinstance(year, bool) for year in year_range)
                and 1 <= year_range[0] <= year_range[1] <= 9999
            )
        except TypeError:
            valid_year_range = False
        if not valid_year_range:
            raise ValueError("year_range must be a pair of years in ascending order")

    csv_files = select_csv_files(
        data_dir=data_dir,
        continents=continents,
        orgs=orgs,
        repos=repos,
        max_total_size_mb=max_total_size_mb,
    )

    return _iter_chunks(
        csv_files=csv_files,
        chunksize=chunksize,
        year_range=year_range,
        continents=continents,
        orgs=orgs,
        repos=repos,
        data_dir=data_dir,
        usecols=usecols,
        validate_repo_name=validate_repo_name,
    )


__all__ = ["DEFAULT_DATA_DIR", "EVENT_DTYPES", "load_csv", "select_csv_files"]
