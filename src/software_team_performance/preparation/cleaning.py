from __future__ import annotations

import ast
import hashlib
import json
from datetime import datetime
from typing import Collection, Final

import polars as pl

from software_team_performance.extraction.bot_filtering import (
    classify_bot_match_reason_expr,
    filter_bot_events,
    normalize_login_value,
)
from software_team_performance.extraction.consolidation import assert_exact_polars_schema
from software_team_performance.extraction.schemas import POPULARITY_EVENT_TYPES
from software_team_performance.preparation.schemas import STEP2_EVENTS_CLEANED_SCHEMA

SCALAR_LOGIN_COLUMNS: Final[tuple[str, ...]] = (
    "actor_login",
    "creator_user_login",
    "merged_by",
    "assignee",
    "member_login",
)

LIST_LOGIN_COLUMNS: Final[tuple[str, ...]] = (
    "assignees",
    "requested_reviewers",
)

STRING_COLUMNS: Final[tuple[str, ...]] = (
    "org_name",
    "repo_name",
    "raw_repo_name",
    "partition_role",
    "split_role",
    "event_type",
    "actor_login",
    "bi_week_id",
    "action",
    "creator_user_login",
    "author_association",
    "merged_by",
    "state",
    "labels",
    "assignee",
    "assignees",
    "review_state",
    "requested_reviewers",
    "ref",
    "ref_type",
    "release_tag_name",
    "member_login",
    "title",
    "body",
    "commit_id",
    "original_commit_id",
    "head_sha",
    "path",
    "head_ref",
    "base_ref",
    "requested_teams",
)

STRING_SENTINELS_LOWER: Final[tuple[str, ...]] = ("", "none", "null")
LIST_SENTINELS_LOWER: Final[tuple[str, ...]] = ("", "none", "null", "[]")
EPOCH_SENTINEL_STRINGS: Final[tuple[str, ...]] = (
    "",
    "none",
    "null",
    "1970-01-01 00:00:00",
    "1970-01-01T00:00:00Z",
    "0000-00-00 00:00:00",
)


def sha256_hex(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def parse_login_list(raw_value: str | None) -> list[str]:
    if raw_value is None:
        return []
    stripped = raw_value.strip()
    if stripped.lower() in LIST_SENTINELS_LOWER:
        return []
    parsed: object
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        try:
            parsed = ast.literal_eval(stripped)
        except (SyntaxError, ValueError):
            parsed = [item.strip(" '\"") for item in stripped.strip("[]").split(",")]
    if isinstance(parsed, str):
        items: list[object] = [parsed]
    elif isinstance(parsed, (list, tuple)):
        items = list(parsed)
    else:
        return []
    out: list[str] = []
    for item in items:
        if isinstance(item, dict):
            candidate = item.get("login")
        else:
            candidate = str(item) if item is not None else None
        norm = normalize_login_value(candidate)
        if norm is not None:
            out.append(norm)
    return out


def hash_login_list_value(raw_value: str | None) -> str | None:
    logins = parse_login_list(raw_value)
    if not logins:
        return None
    return json.dumps([sha256_hex(login) for login in logins])


def clean_string_sentinel_expr(
    col_name: str,
    *,
    treat_empty_list_as_null: bool = False,
) -> pl.Expr:
    text = pl.col(col_name).cast(pl.String).str.strip_chars()
    lowered = text.str.to_lowercase()
    sentinels = LIST_SENTINELS_LOWER if treat_empty_list_as_null else STRING_SENTINELS_LOWER
    return (
        pl.when(text.is_null() | lowered.is_in(list(sentinels)))
        .then(pl.lit(None, dtype=pl.String))
        .otherwise(text)
        .alias(col_name)
    )


def filter_popularity_events(frame: pl.DataFrame | pl.LazyFrame) -> pl.DataFrame | pl.LazyFrame:
    return frame.filter(~pl.col("event_type").cast(pl.String).is_in(list(POPULARITY_EVENT_TYPES)))


def summarize_bot_matches(
    frame: pl.DataFrame | pl.LazyFrame,
    login_col: str = "actor_login",
    extra_bot_logins: Collection[str] = (),
) -> pl.DataFrame:
    reason_expr = classify_bot_match_reason_expr(login_col, extra_bot_logins=extra_bot_logins)
    lf = frame.lazy() if isinstance(frame, pl.DataFrame) else frame
    return (
        lf.select(
            pl.col(login_col).cast(pl.String).str.strip_chars().str.to_lowercase().alias("bot_login"),
            reason_expr.alias("match_rule"),
        )
        .filter(pl.col("match_rule").is_not_null())
        .group_by(["bot_login", "match_rule"])
        .agg(pl.len().cast(pl.Int64).alias("event_count"))
        .sort("event_count", descending=True)
        .collect()
    )


def remove_bots_and_popularity(
    frame: pl.DataFrame | pl.LazyFrame,
    *,
    extra_bot_logins: Collection[str] = (),
) -> pl.DataFrame | pl.LazyFrame:
    no_pop = filter_popularity_events(frame)
    return filter_bot_events(no_pop, login_col="actor_login", extra_bot_logins=extra_bot_logins)


def enforce_step2_types_and_pit_timestamps(frame: pl.DataFrame | pl.LazyFrame) -> pl.DataFrame | pl.LazyFrame:
    schema = frame.collect_schema() if isinstance(frame, pl.LazyFrame) else frame.schema
    exprs: list[pl.Expr] = []
    if "labels" in schema:
        exprs.append(clean_string_sentinel_expr("labels", treat_empty_list_as_null=True))
    if "requested_teams" in schema:
        exprs.append(clean_string_sentinel_expr("requested_teams", treat_empty_list_as_null=True))
    for col in STRING_COLUMNS:
        if col in schema and col not in ("labels", "requested_teams", *SCALAR_LOGIN_COLUMNS, *LIST_LOGIN_COLUMNS):
            exprs.append(clean_string_sentinel_expr(col, treat_empty_list_as_null=False))
    for col in SCALAR_LOGIN_COLUMNS:
        if col in schema:
            exprs.append(clean_string_sentinel_expr(col, treat_empty_list_as_null=False))
    for col in LIST_LOGIN_COLUMNS:
        if col in schema:
            exprs.append(clean_string_sentinel_expr(col, treat_empty_list_as_null=True))
    if "created_at" in schema:
        exprs.append(pl.col("created_at").cast(pl.Datetime("us", "UTC")).alias("created_at"))
    if "date" in schema:
        exprs.append(pl.col("created_at").dt.date().cast(pl.Date).alias("date"))
    for ts_col in ("merged_at", "closed_at"):
        if ts_col in schema:
            ts_dtype = schema[ts_col]
            if ts_dtype == pl.String:
                cleaned_str = (
                    pl.when(pl.col(ts_col).str.strip_chars().str.to_lowercase().is_in(list(EPOCH_SENTINEL_STRINGS)))
                    .then(None)
                    .otherwise(pl.col(ts_col).str.strip_chars())
                )
                parsed_ts = cleaned_str.str.to_datetime(time_unit="us", time_zone="UTC", strict=False)
            else:
                parsed_ts = pl.col(ts_col).cast(pl.Datetime("us", "UTC"))
            epoch_utc = datetime(1970, 1, 2, 0, 0, 0)
            exprs.append(
                pl.when(
                    parsed_ts.is_null()
                    | (parsed_ts.dt.replace_time_zone(None) < pl.lit(epoch_utc))
                    | (parsed_ts.dt.date() > pl.col("created_at").dt.date())
                )
                .then(pl.lit(None, dtype=pl.Datetime("us", "UTC")))
                .otherwise(parsed_ts)
                .alias(ts_col)
            )
    cleaned = frame.with_columns(exprs) if exprs else frame
    if {"event_type", "action", "merged", "merged_at"}.issubset(schema):
        cleaned = cleaned.with_columns(
            pl.when(
                (pl.col("event_type").cast(pl.String) == "PullRequestEvent")
                & (pl.col("action").cast(pl.String) == "closed")
                & pl.col("merged_at").is_not_null()
            )
            .then(pl.lit(True, dtype=pl.Boolean))
            .otherwise(pl.col("merged").cast(pl.Boolean))
            .alias("merged")
        )
    return cleaned


def _build_scalar_hash_map(df: pl.DataFrame) -> dict[str, str]:
    frames: list[pl.DataFrame] = []
    for col in SCALAR_LOGIN_COLUMNS:
        if col in df.columns:
            frames.append(
                df.select(
                    pl.col(col)
                    .cast(pl.String)
                    .str.strip_chars()
                    .str.to_lowercase()
                    .alias("login")
                )
            )
    if not frames:
        return {}
    unique_logins = (
        pl.concat(frames, how="vertical")
        .filter(pl.col("login").is_not_null() & ~pl.col("login").is_in(list(STRING_SENTINELS_LOWER)))
        .unique()["login"]
        .to_list()
    )
    return {login: sha256_hex(login) for login in unique_logins}


def _build_list_hash_map(df: pl.DataFrame) -> dict[str, str | None]:
    frames: list[pl.DataFrame] = []
    for col in LIST_LOGIN_COLUMNS:
        if col in df.columns:
            frames.append(df.select(pl.col(col).cast(pl.String).alias("raw_list")))
    if not frames:
        return {}
    unique_lists = (
        pl.concat(frames, how="vertical")
        .filter(
            pl.col("raw_list").is_not_null()
            & ~pl.col("raw_list").str.strip_chars().str.to_lowercase().is_in(list(LIST_SENTINELS_LOWER))
        )
        .unique()["raw_list"]
        .to_list()
    )
    mapping: dict[str, str | None] = {}
    for raw_val in unique_lists:
        hashed = hash_login_list_value(raw_val)
        if hashed is not None:
            mapping[raw_val] = hashed
    return mapping


def anonymise_contributor_frame(
    frame: pl.DataFrame | pl.LazyFrame,
    *,
    scalar_hash_map: dict[str, str] | None = None,
    list_hash_map: dict[str, str | None] | None = None,
) -> pl.DataFrame | pl.LazyFrame:
    is_lazy = isinstance(frame, pl.LazyFrame)
    schema = frame.collect_schema() if is_lazy else frame.schema
    if scalar_hash_map is None or list_hash_map is None:
        collected = frame.select(
            [c for c in (*SCALAR_LOGIN_COLUMNS, *LIST_LOGIN_COLUMNS) if c in schema]
        ).collect() if is_lazy else frame
        if scalar_hash_map is None:
            scalar_hash_map = _build_scalar_hash_map(collected)
        if list_hash_map is None:
            list_hash_map = _build_list_hash_map(collected)

    exprs: list[pl.Expr] = []
    for col in SCALAR_LOGIN_COLUMNS:
        if col not in schema:
            continue
        if scalar_hash_map:
            norm = pl.col(col).cast(pl.String).str.strip_chars().str.to_lowercase()
            exprs.append(
                norm.replace_strict(scalar_hash_map, default=None, return_dtype=pl.String).alias(col)
            )
        else:
            exprs.append(pl.lit(None, dtype=pl.String).alias(col))

    for col in LIST_LOGIN_COLUMNS:
        if col not in schema:
            continue
        if list_hash_map:
            exprs.append(
                pl.col(col)
                .cast(pl.String)
                .replace_strict(list_hash_map, default=None, return_dtype=pl.String)
                .alias(col)
            )
        else:
            exprs.append(pl.lit(None, dtype=pl.String).alias(col))

    return frame.with_columns(exprs) if exprs else frame


def align_step2_events_schema(frame: pl.DataFrame | pl.LazyFrame) -> pl.DataFrame | pl.LazyFrame:
    casted = frame.select(
        [
            pl.col(col_name).cast(col_dtype).alias(col_name)
            for col_name, col_dtype in STEP2_EVENTS_CLEANED_SCHEMA.items()
        ]
    )
    sort_cols = ["org_name", "repo_name", "date", "created_at", "event_type", "comment_id"]
    sorted_frame = casted.sort(sort_cols)
    actual_schema = sorted_frame.collect_schema() if isinstance(sorted_frame, pl.LazyFrame) else sorted_frame.schema
    assert_exact_polars_schema(actual_schema, STEP2_EVENTS_CLEANED_SCHEMA, context="step2_events_cleaned")
    return sorted_frame
