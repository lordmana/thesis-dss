from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Final, Sequence, TypedDict

import polars as pl
from pydantic import BaseModel, ConfigDict, Field, model_validator

GLOBAL_RANDOM_SEED: Final[int] = 1984
CLICKHOUSE_PLAY_URL: Final[str] = "https://play.clickhouse.com/"
CLICKHOUSE_DEFAULT_USER: Final[str] = "play"
QUOTA_EXIT_CODE: Final[int] = 42

EXTRACTION_START_UTC: Final[datetime] = datetime(2020, 9, 1, 0, 0, 0, tzinfo=UTC)
PRE_CUTOFF_END_UTC: Final[datetime] = datetime(2025, 1, 1, 0, 0, 0, tzinfo=UTC)
EXTRACTION_END_UTC: Final[datetime] = datetime(2025, 10, 1, 0, 0, 0, tzinfo=UTC)
EXTERNAL_OOS_LOOKBACK_START_UTC: Final[datetime] = datetime(2024, 12, 18, 0, 0, 0, tzinfo=UTC)

TOP_CORE_ORGS_LIMIT: Final[int] = 100
MAX_REPOS_PER_ORG: Final[int] = 5
MIN_PRE_CUTOFF_CONTRIBUTORS: Final[int] = 2
MIN_REGIONAL_CORE_ORGS: Final[int] = 8
MIN_EXTERNAL_OOS_SEA_SA_REPOS: Final[int] = 45
MIN_EXTERNAL_OOS_SEA_SA_EVENTS: Final[int] = 100_000

DEFAULT_MAX_CHUNK_ROWS: Final[int] = 200_000
DEFAULT_MAX_CHUNK_BYTES: Final[int] = 300 * 1024 * 1024

RESTRICTED_PATH_SUBSTRINGS: Final[tuple[str, ...]] = (
    "key",
    "keys",
    ".env",
    "secret",
    "cred",
)

REPO_FULLNAME_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$"
)

ACTIVITY_EVENT_TYPES: Final[tuple[str, ...]] = (
    "PushEvent",
    "PullRequestEvent",
    "PullRequestReviewEvent",
    "PullRequestReviewCommentEvent",
    "IssuesEvent",
    "IssueCommentEvent",
    "CommitCommentEvent",
    "CreateEvent",
    "DeleteEvent",
    "ReleaseEvent",
    "MemberEvent",
)

POPULARITY_EVENT_TYPES: Final[tuple[str, ...]] = (
    "WatchEvent",
    "ForkEvent",
)

ALL_STEP1_EVENT_TYPES: Final[tuple[str, ...]] = (
    *ACTIVITY_EVENT_TYPES,
    *POPULARITY_EVENT_TYPES,
)

BODY_CONDITIONAL_EXPR: Final[str] = (
    "if("
    "event_type IN ('IssueCommentEvent', 'PullRequestReviewCommentEvent', "
    "'CommitCommentEvent', 'PullRequestReviewEvent', 'ReleaseEvent') "
    "OR (event_type IN ('IssuesEvent', 'PullRequestEvent') AND action = 'opened'), "
    "body, ''"
    ")"
)

EXPORT_COLUMN_SPECS: Final[tuple[tuple[str, str], ...]] = (
    ("repo_name", "repo_name"),
    ("event_type", "event_type"),
    ("actor_login", "actor_login"),
    ("created_at", "created_at"),
    ("date", "toString(toDate(created_at)) AS date"),
    ("action", "action"),
    ("number", "number"),
    ("comment_id", "comment_id"),
    ("creator_user_login", "creator_user_login"),
    ("author_association", "author_association"),
    ("merged", "merged"),
    ("merged_at", "merged_at"),
    ("closed_at", "closed_at"),
    ("merged_by", "merged_by"),
    ("commits", "commits"),
    ("additions", "additions"),
    ("deletions", "deletions"),
    ("changed_files", "changed_files"),
    ("review_comments", "review_comments"),
    ("comments", "comments"),
    ("state", "state"),
    ("labels", "labels"),
    ("assignee", "assignee"),
    ("assignees", "assignees"),
    ("review_state", "review_state"),
    ("requested_reviewers", "requested_reviewers"),
    ("push_size", "push_size"),
    ("push_distinct_size", "push_distinct_size"),
    ("ref", "ref"),
    ("ref_type", "ref_type"),
    ("release_tag_name", "release_tag_name"),
    ("member_login", "member_login"),
    ("title", "title"),
    ("body", f"{BODY_CONDITIONAL_EXPR} AS body"),
    ("commit_id", "commit_id"),
    ("original_commit_id", "original_commit_id"),
    ("head_sha", "head_sha"),
    ("path", "path"),
    ("head_ref", "head_ref"),
    ("base_ref", "base_ref"),
    ("maintainer_can_modify", "maintainer_can_modify"),
    ("requested_teams", "requested_teams"),
    ("locked", "locked"),
)

EXPORT_COLUMNS: Final[tuple[str, ...]] = tuple(col for col, _ in EXPORT_COLUMN_SPECS)


class PartitionRole(StrEnum):
    CORE = "core"
    EXTERNAL_OOS = "external_oos"


class GeographicSubregion(StrEnum):
    NORTH_AMERICA = "North America"
    EUROPE = "Europe"
    EAST_ASIA = "East Asia"
    SOUTH_ASIA = "South Asia"
    SOUTHEAST_ASIA = "Southeast Asia"
    OCEANIA = "Oceania"
    AFRICA = "Africa"
    SOUTH_AMERICA = "South America"
    UNKNOWN = "Unknown"


class OrgSelectionStage(StrEnum):
    CORE_TOP100 = "core_top100"
    CORE_CONTINENTAL_SUPPLEMENT = "core_continental_supplement"
    EXTERNAL_OOS_PRIMARY = "external_oos_primary"
    EXTERNAL_OOS_OCEANIA_SUPPLEMENT = "external_oos_oceania_supplement"
    UNSELECTED = "unselected"


STEP1_EVENTS_PARQUET_SCHEMA: Final[dict[str, pl.DataType]] = {
    "org_name": pl.String,
    "repo_name": pl.String,
    "raw_repo_name": pl.String,
    "partition_role": pl.Categorical,
    "event_type": pl.Categorical,
    "actor_login": pl.String,
    "created_at": pl.Datetime("us", "UTC"),
    "date": pl.Date,
    "action": pl.Categorical,
    "number": pl.Int64,
    "comment_id": pl.Int64,
    "creator_user_login": pl.String,
    "author_association": pl.Categorical,
    "merged": pl.Boolean,
    "merged_at": pl.Datetime("us", "UTC"),
    "closed_at": pl.Datetime("us", "UTC"),
    "merged_by": pl.String,
    "commits": pl.Int64,
    "additions": pl.Int64,
    "deletions": pl.Int64,
    "changed_files": pl.Int64,
    "review_comments": pl.Int64,
    "comments": pl.Int64,
    "state": pl.Categorical,
    "labels": pl.String,
    "assignee": pl.String,
    "assignees": pl.String,
    "review_state": pl.Categorical,
    "requested_reviewers": pl.String,
    "push_size": pl.Int64,
    "push_distinct_size": pl.Int64,
    "ref": pl.String,
    "ref_type": pl.Categorical,
    "release_tag_name": pl.String,
    "member_login": pl.String,
    "title": pl.String,
    "body": pl.String,
    "commit_id": pl.String,
    "original_commit_id": pl.String,
    "head_sha": pl.String,
    "path": pl.String,
    "head_ref": pl.String,
    "base_ref": pl.String,
    "maintainer_can_modify": pl.Boolean,
    "requested_teams": pl.String,
    "locked": pl.Boolean,
}

STEP1_POPULARITY_PARQUET_SCHEMA: Final[dict[str, pl.DataType]] = {
    "org_name": pl.String,
    "repo_name": pl.String,
    "partition_role": pl.Categorical,
    "event_type": pl.Categorical,
    "date": pl.Date,
    "event_count": pl.Int64,
}

STEP1_MANIFEST_SCHEMA: Final[dict[str, pl.DataType]] = {
    "org_name": pl.String,
    "repo_name": pl.String,
    "partition_role": pl.Categorical,
    "selection_stage": pl.Categorical,
    "enterprise": pl.String,
    "org_category": pl.String,
    "country": pl.String,
    "country_iso2": pl.String,
    "continent": pl.String,
    "subregion": pl.String,
    "org_pre_cutoff_contributors": pl.Int64,
    "org_pre_cutoff_events": pl.Int64,
    "org_contributor_rank": pl.Float64,
    "org_event_rank": pl.Float64,
    "org_avg_rank": pl.Float64,
    "org_final_rank": pl.Int64,
    "repo_pre_cutoff_contributors": pl.Int64,
    "repo_pre_cutoff_events": pl.Int64,
    "repo_contributor_rank": pl.Float64,
    "repo_event_rank": pl.Float64,
    "repo_avg_rank": pl.Float64,
    "repo_rank_within_org": pl.Int64,
    "aliases_merged": pl.String,
    "source_origin": pl.String,
    "parquet_path": pl.String,
    "parquet_size_bytes": pl.Int64,
    "total_events": pl.Int64,
    "unique_contributors": pl.Int64,
    "pr_review_events": pl.Int64,
    "oos_window_events": pl.Int64,
    "watch_events_total": pl.Int64,
    "fork_events_total": pl.Int64,
    "min_created_at": pl.Datetime("us", "UTC"),
    "max_created_at": pl.Datetime("us", "UTC"),
}

STEP1_ORG_RANKING_SCHEMA: Final[dict[str, pl.DataType]] = {
    "org_name": pl.String,
    "account_type": pl.String,
    "enterprise": pl.String,
    "org_category": pl.String,
    "country": pl.String,
    "country_iso2": pl.String,
    "continent": pl.String,
    "subregion": pl.String,
    "candidate_pool": pl.String,
    "partition_role": pl.String,
    "selection_stage": pl.String,
    "selected": pl.Boolean,
    "pre_cutoff_contributors": pl.Int64,
    "pre_cutoff_events": pl.Int64,
    "contributor_rank": pl.Float64,
    "event_rank": pl.Float64,
    "avg_rank": pl.Float64,
    "pool_rank": pl.Int64,
}


class OrganizationMetadataRecord(TypedDict):
    org_name: str
    account_type: str
    enterprise: str
    org_category: str
    country: str
    country_iso2: str
    continent: str
    subregion: str


class ClickHouseError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        exception_code: str | None = None,
        retryable: bool = False,
        too_large: bool = False,
        quota_exceeded: bool = False,
        retry_after_ts: datetime | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.exception_code = exception_code
        self.retryable = retryable
        self.too_large = too_large
        self.quota_exceeded = quota_exceeded
        self.retry_after_ts = retry_after_ts


@dataclass(frozen=True, slots=True)
class TimeWindow:
    since_dt: datetime
    until_dt: datetime
    planned_rows: int = 0
    estimated_bytes: int = 0
    event_types: tuple[str, ...] = ACTIVITY_EVENT_TYPES

    @property
    def window_id(self) -> str:
        s = self.since_dt.strftime("%Y%m%d%H%M%S")
        u = self.until_dt.strftime("%Y%m%d%H%M%S")
        if set(self.event_types) == set(ACTIVITY_EVENT_TYPES):
            types_sig = "all"
        elif len(self.event_types) == 1:
            types_sig = self.event_types[0]
        else:
            digest = hashlib.sha256(",".join(sorted(self.event_types)).encode("utf-8")).hexdigest()[:6]
            types_sig = f"t{len(self.event_types)}_{digest}"
        return f"{s}_{u}_{types_sig}"


class Step1Config(BaseModel):
    model_config = ConfigDict(frozen=True)

    project_root: Path = Field(default_factory=lambda: Path(__file__).resolve().parents[3])
    extraction_start_utc: datetime = EXTRACTION_START_UTC
    pre_cutoff_end_utc: datetime = PRE_CUTOFF_END_UTC
    extraction_end_utc: datetime = EXTRACTION_END_UTC
    external_oos_lookback_start_utc: datetime = EXTERNAL_OOS_LOOKBACK_START_UTC
    top_core_orgs_limit: int = Field(default=TOP_CORE_ORGS_LIMIT, ge=1)
    max_repos_per_org: int = Field(default=MAX_REPOS_PER_ORG, ge=1, le=5)
    min_pre_cutoff_contributors: int = Field(default=MIN_PRE_CUTOFF_CONTRIBUTORS, ge=1)
    min_regional_core_orgs: int = Field(default=MIN_REGIONAL_CORE_ORGS, ge=0)
    min_external_oos_sea_sa_repos: int = Field(default=MIN_EXTERNAL_OOS_SEA_SA_REPOS, ge=0)
    min_external_oos_sea_sa_events: int = Field(default=MIN_EXTERNAL_OOS_SEA_SA_EVENTS, ge=0)
    seed: int = GLOBAL_RANDOM_SEED

    @model_validator(mode="after")
    def _validate_temporal_bounds(self) -> Step1Config:
        if not (self.extraction_start_utc < self.pre_cutoff_end_utc < self.extraction_end_utc):
            raise ValueError("Expected extraction_start_utc < pre_cutoff_end_utc < extraction_end_utc")
        if not (self.extraction_start_utc <= self.external_oos_lookback_start_utc < self.pre_cutoff_end_utc):
            raise ValueError("Expected extraction_start_utc <= external_oos_lookback_start_utc < pre_cutoff_end_utc")
        return self

    @property
    def raw_events_dir(self) -> Path:
        return self.project_root / "data" / "raw" / "github_events"

    @property
    def raw_events_more_dir(self) -> Path:
        return self.project_root / "data" / "raw" / "github_events_more"

    @property
    def incremental_raw_dir(self) -> Path:
        return self.project_root / "data" / "raw" / "github_events_step1_incremental"

    @property
    def parquet_output_dir(self) -> Path:
        return self.project_root / "data" / "raw" / "step1_parquet"

    @property
    def manifest_parquet_path(self) -> Path:
        return self.project_root / "data" / "raw" / "step1_selection_manifest.parquet"

    @property
    def manifest_csv_path(self) -> Path:
        return self.project_root / "data" / "raw" / "step1_selection_manifest.csv"

    @property
    def org_rankings_parquet_path(self) -> Path:
        return self.project_root / "data" / "raw" / "step1_org_rankings.parquet"

    @property
    def org_rankings_csv_path(self) -> Path:
        return self.project_root / "data" / "raw" / "step1_org_rankings.csv"

    @property
    def popularity_parquet_path(self) -> Path:
        return self.project_root / "data" / "raw" / "step1_popularity_daily.parquet"

    @property
    def audit_csv_path(self) -> Path:
        return self.project_root / "data" / "raw" / "repo_identity_audit_all.csv"

    @property
    def stats_cache_parquet_path(self) -> Path:
        return self.raw_events_dir / "_cache" / "step1_pre_cutoff_stats.parquet"


def is_restricted_path(path_or_name: str | Path) -> bool:
    lowered = str(path_or_name).lower()
    return any(token in lowered for token in RESTRICTED_PATH_SUBSTRINGS)


def validate_repo_fullname(repo_fullname: str) -> None:
    if not isinstance(repo_fullname, str) or not REPO_FULLNAME_PATTERN.match(repo_fullname):
        raise ValueError(f"Invalid repository name: {repo_fullname!r}")
    if is_restricted_path(repo_fullname):
        raise ValueError(f"Restricted repository path rejected: {repo_fullname!r}")


def format_utc_clickhouse(dt: datetime) -> str:
    utc_dt = dt.astimezone(UTC) if dt.tzinfo is not None else dt.replace(tzinfo=UTC)
    return utc_dt.strftime("%Y-%m-%d %H:%M:%S")


def parse_utc_datetime(raw_value: str | None) -> datetime | None:
    if raw_value is None:
        return None
    cleaned = raw_value.strip()
    if not cleaned:
        return None
    if cleaned.endswith("Z"):
        cleaned = f"{cleaned[:-1]}+00:00"
    parsed = datetime.fromisoformat(cleaned)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def compute_extraction_signature(
    repo_fullname: str,
    since_dt: datetime,
    until_dt: datetime,
    event_types: Sequence[str] = ACTIVITY_EVENT_TYPES,
    columns: Sequence[str] = EXPORT_COLUMNS,
) -> str:
    payload = (
        f"{repo_fullname}|{format_utc_clickhouse(since_dt)}|{format_utc_clickhouse(until_dt)}|"
        f"{','.join(sorted(event_types))}|{','.join(columns)}"
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
