"""Step 1 Raw event cleaning, normalization, and canonical schema alignment."""

from __future__ import annotations

from typing import Sequence

import polars as pl

from software_team_performance.target_pipeline.config import (
    SENTINEL_TIMESTAMPS,
    TIMESTAMP_FORMAT,
    PipelineConfig,
)
from software_team_performance.target_pipeline.contracts import (
    CLEANED_EVENTS_SCHEMA,
    RAW_OPTIONAL_COLS,
    RAW_REQUIRED_COLS,
    REPO_ALIAS_SCHEMA,
    PipelineAssertionError,
    PipelineContractError,
    validate_columns,
)
from software_team_performance.target_pipeline.flags import (
    automation_branch_expr,
    automation_template_expr,
    classify_bot_level_expr,
    normalize_login_expr,
    valid_comment_expr,
)


def _clean_str_null(col_name: str) -> pl.Expr:
    """Strip whitespace, lowercase, and map empty and 'none' strings to None."""
    clean = pl.col(col_name).str.strip_chars().str.to_lowercase()
    return (
        pl.when(clean.is_null() | clean.is_in(["", "none"]))
        .then(None)
        .otherwise(clean)
        .alias(col_name)
    )


def clean_raw_events(
    df_raw: pl.DataFrame | pl.LazyFrame,
    df_repo_alias: pl.DataFrame | None = None,
    excluded_repos: Sequence[str] = (),
    cfg: PipelineConfig = PipelineConfig(),
) -> tuple[pl.LazyFrame, dict]:
    """Clean raw event records, apply alias mapping, parse datetimes, and compute heuristic flags.

    Adheres strictly to CLEANED_EVENTS_SCHEMA (REQ-CLN-01..09).

    Parameters
    ----------
    df_raw:
        Raw event DataFrame or LazyFrame conforming to RAW_REQUIRED_COLS.
    df_repo_alias:
        Optional repository alias mapping table conforming to REPO_ALIAS_SCHEMA.
    excluded_repos:
        List or tuple of repository names to exclude (case-insensitive).
    cfg:
        Pipeline configuration.

    Returns
    -------
    tuple[pl.LazyFrame, dict]:
        - LazyFrame conforming exactly to CLEANED_EVENTS_SCHEMA upon collection.
        - Dictionary containing 16 diagnostic counters.

    Raises
    ------
    PipelineContractError:
        If schema validation fails or chained aliases are detected.
    PipelineAssertionError:
        If derived week_start_date or merged_week_start_date contains non-Monday dates.
    """
    # REQ-CLN-01: Contract validation and immediate projection pruning
    validate_columns(df_raw, RAW_REQUIRED_COLS, context="clean_raw_events")
    lf = df_raw.lazy() if isinstance(df_raw, pl.DataFrame) else df_raw

    input_schema = lf.collect_schema()
    optional_present = [c for c in RAW_OPTIONAL_COLS if c in input_schema]
    for c in optional_present:
        expected = RAW_OPTIONAL_COLS[c]
        act = input_schema[c]
        if isinstance(expected, (tuple, list, set, frozenset)):
            if not any(act == dt for dt in expected):
                raise PipelineContractError(
                    f"[clean_raw_events] Column '{c}' has invalid dtype {act}; expected one of {expected}"
                )
        else:
            if act != expected:
                raise PipelineContractError(
                    f"[clean_raw_events] Column '{c}' has invalid dtype {act}; expected {expected}"
                )

    lf = lf.select(list(RAW_REQUIRED_COLS.keys()) + optional_present)
    raw_events_count = int(lf.select(pl.len()).collect().item())

    # REQ-CLN-02: Excluded repos dropping
    excluded_lower = [r.lower() for r in excluded_repos]
    if excluded_lower:
        is_excluded = pl.col("repo_name").str.to_lowercase().is_in(excluded_lower)
        excluded_events_count = int(
            lf.filter(is_excluded).select(pl.len()).collect().item()
        )
        lf = lf.filter(~is_excluded)
    else:
        excluded_events_count = 0

    # REQ-CLN-03: Repository alias mapping and canonical key creation
    if df_repo_alias is not None and df_repo_alias.height > 0:
        validate_columns(
            df_repo_alias,
            REPO_ALIAS_SCHEMA,
            context="clean_raw_events df_repo_alias",
        )
        aliases_lower = df_repo_alias["alias_name"].str.to_lowercase().to_list()
        if len(aliases_lower) != len(set(aliases_lower)):
            raise PipelineContractError("Duplicate alias_name in df_repo_alias")
        canonicals_lower = set(
            df_repo_alias["canonical_name"].str.to_lowercase().to_list()
        )
        chained = set(aliases_lower).intersection(canonicals_lower)
        if chained:
            raise PipelineContractError(
                f"Chained alias mapping detected: {sorted(chained)}"
            )

        alias_map = df_repo_alias.select(
            alias_lower=pl.col("alias_name").str.to_lowercase(),
            canonical_name_target=pl.col("canonical_name"),
        )
        lf = lf.with_columns(
            repo_lower=pl.col("repo_name").str.to_lowercase()
        ).join(
            alias_map.lazy(),
            left_on="repo_lower",
            right_on="alias_lower",
            how="left",
        )
        alias_mapped_events_count = int(
            lf.filter(pl.col("canonical_name_target").is_not_null())
            .select(pl.len())
            .collect()
            .item()
        )
        repo_clean = pl.coalesce(
            [pl.col("canonical_name_target"), pl.col("repo_name")]
        )
        repo_key = repo_clean.str.to_lowercase()

        # Count multi-name merged repos: distinct repo_key with > 1 original repo_name
        merged_multi_name_repos_count = int(
            lf.with_columns(repo_key_temp=repo_key)
            .group_by("repo_key_temp")
            .agg(n_names=pl.col("repo_name").n_unique())
            .filter(pl.col("n_names") > 1)
            .select(pl.len())
            .collect()
            .item()
        )
        lf = lf.with_columns(
            repo_name=repo_clean,
            repo_key=repo_key,
        ).drop(["repo_lower", "canonical_name_target"])
    else:
        lf = lf.with_columns(repo_key=pl.col("repo_name").str.to_lowercase())
        alias_mapped_events_count = 0
        merged_multi_name_repos_count = 0

    # REQ-CLN-04: Sentinel timestamp replacement and datetime parsing
    time_cols = ["created_at", "merged_at", "closed_at"]
    sentinel_exprs = [
        (
            pl.col(c).is_not_null()
            & pl.col(c).is_in(list(SENTINEL_TIMESTAMPS))
        )
        .sum()
        .alias(f"{c}_sentinel")
        for c in time_cols
    ]
    parse_fail_exprs = [
        (
            pl.col(c).is_not_null()
            & ~pl.col(c).is_in(list(SENTINEL_TIMESTAMPS))
            & pl.col(c)
            .str.to_datetime(
                format=TIMESTAMP_FORMAT, time_zone="UTC", strict=False
            )
            .is_null()
        )
        .sum()
        .alias(f"{c}_parse_fail")
        for c in time_cols
    ]
    time_stats = lf.select(sentinel_exprs + parse_fail_exprs).collect()
    created_at_sentinel_count = int(time_stats["created_at_sentinel"][0] or 0)
    merged_at_sentinel_count = int(time_stats["merged_at_sentinel"][0] or 0)
    closed_at_sentinel_count = int(time_stats["closed_at_sentinel"][0] or 0)
    created_at_parse_failed_count = int(
        time_stats["created_at_parse_fail"][0] or 0
    )
    merged_at_parse_failed_count = int(
        time_stats["merged_at_parse_fail"][0] or 0
    )
    closed_at_parse_failed_count = int(
        time_stats["closed_at_parse_fail"][0] or 0
    )

    parsed_time_cols = [
        pl.when(
            pl.col(c).is_not_null()
            & pl.col(c).is_in(list(SENTINEL_TIMESTAMPS))
        )
        .then(None)
        .otherwise(pl.col(c))
        .str.to_datetime(
            format=TIMESTAMP_FORMAT, time_zone="UTC", strict=False
        )
        .alias(c)
        for c in time_cols
    ]
    lf = lf.with_columns(parsed_time_cols)

    # REQ-CLN-05: Null created_at dropping and consistency checks
    dropped_null_created_at_count = int(
        lf.filter(pl.col("created_at").is_null()).select(pl.len()).collect().item()
    )
    lf = lf.filter(pl.col("created_at").is_not_null())

    date_mismatch_count = int(
        lf.filter(pl.col("created_at").dt.date().cast(pl.String) != pl.col("date"))
        .select(pl.len())
        .collect()
        .item()
    )

    has_year = "year" in optional_present
    has_week = "week" in optional_present
    if has_year or has_week:
        mismatch_conditions = []
        if has_year:
            mismatch_conditions.append(
                pl.col("year").cast(pl.Int32)
                != pl.col("created_at").dt.iso_year().cast(pl.Int32)
            )
        if has_week:
            mismatch_conditions.append(
                pl.col("week").cast(pl.Int8)
                != pl.col("created_at").dt.week().cast(pl.Int8)
            )
        combined_mismatch = mismatch_conditions[0]
        for cond in mismatch_conditions[1:]:
            combined_mismatch = combined_mismatch | cond
        year_week_mismatch_count = int(
            lf.filter(combined_mismatch).select(pl.len()).collect().item()
        )
        drop_yw = [c for c in ["year", "week"] if c in optional_present]
        lf = lf.drop(drop_yw)
    else:
        year_week_mismatch_count = 0

    # REQ-CLN-06: Week truncation and Monday assertion
    lf = lf.with_columns(
        week_start_date=pl.col("created_at").dt.truncate("1w").dt.date(),
        merged_week_start_date=pl.col("merged_at").dt.truncate("1w").dt.date(),
    )
    bad_created_weekday = int(
        lf.filter(pl.col("week_start_date").dt.weekday() != 1)
        .select(pl.len())
        .collect()
        .item()
    )
    if bad_created_weekday > 0:
        raise PipelineAssertionError(
            f"Derived week_start_date has {bad_created_weekday} non-Monday values"
        )
    bad_merged_weekday = int(
        lf.filter(
            pl.col("merged_week_start_date").is_not_null()
            & (pl.col("merged_week_start_date").dt.weekday() != 1)
        )
        .select(pl.len())
        .collect()
        .item()
    )
    if bad_merged_weekday > 0:
        raise PipelineAssertionError(
            f"Derived merged_week_start_date has {bad_merged_weekday} non-Monday values"
        )

    # REQ-CLN-07: Categorical action, review_state, author_association
    clean_auth = (
        pl.col("author_association").str.strip_chars().str.to_uppercase()
    )
    author_assoc_expr = (
        pl.when(pl.col("author_association").is_null())
        .then(None)
        .when(clean_auth.is_in(["", "NONE"]))
        .then(pl.lit("NONE"))
        .otherwise(clean_auth)
        .alias("author_association")
    )
    lf = lf.with_columns(
        _clean_str_null("action"),
        _clean_str_null("review_state"),
        author_assoc_expr,
    )

    # REQ-CLN-08: merged tri-type normalization to pl.Int8
    merged_dtype = lf.collect_schema()["merged"]
    if merged_dtype == pl.Boolean:
        merged_null_count = int(
            lf.filter(pl.col("merged").is_null()).select(pl.len()).collect().item()
        )
        merged_invalid_count = 0
        merged_expr = (
            pl.when(pl.col("merged") == True)  # noqa: E712
            .then(pl.lit(1, dtype=pl.Int8))
            .otherwise(pl.lit(0, dtype=pl.Int8))
            .alias("merged")
        )
    elif merged_dtype.is_integer():
        merged_null_count = int(
            lf.filter(pl.col("merged").is_null()).select(pl.len()).collect().item()
        )
        merged_invalid_count = 0
        merged_expr = (
            pl.when(pl.col("merged") == 1)
            .then(pl.lit(1, dtype=pl.Int8))
            .otherwise(pl.lit(0, dtype=pl.Int8))
            .alias("merged")
        )
    elif merged_dtype == pl.String:
        clean_merged = pl.col("merged").str.strip_chars().str.to_lowercase()
        merged_null_count = int(
            lf.filter(pl.col("merged").is_null()).select(pl.len()).collect().item()
        )
        merged_invalid_count = int(
            lf.filter(
                pl.col("merged").is_not_null()
                & ~clean_merged.is_in(["true", "1", "false", "0"])
            )
            .select(pl.len())
            .collect()
            .item()
        )
        merged_expr = (
            pl.when(clean_merged.is_in(["true", "1"]))
            .then(pl.lit(1, dtype=pl.Int8))
            .otherwise(pl.lit(0, dtype=pl.Int8))
            .alias("merged")
        )
    else:
        raise PipelineContractError(f"Unexpected dtype for 'merged': {merged_dtype}")

    lf = lf.with_columns(merged_expr)

    # REQ-CLN-09: Logins normalization, heuristic flags, event_id, schema alignment
    lf = lf.with_columns(
        actor_login=normalize_login_expr("actor_login"),
        creator_user_login=normalize_login_expr("creator_user_login"),
        merged_by=normalize_login_expr("merged_by"),
    )
    lf = lf.with_columns(
        actor_bot_level=classify_bot_level_expr("actor_login", cfg),
        creator_bot_level=classify_bot_level_expr("creator_user_login", cfg),
        automation_branch=automation_branch_expr("ref", "head_ref"),
        automation_template=automation_template_expr("title", "body"),
        is_valid_comment=valid_comment_expr("body"),
    )

    if "event_id" in optional_present:
        lf = lf.with_columns(event_id=pl.col("event_id").cast(pl.String))
    else:
        lf = lf.with_columns(event_id=pl.lit(None, dtype=pl.String))

    # Project strictly to CLEANED_EVENTS_SCHEMA (drops title, body, ref, head_ref, date)
    lf = lf.select(list(CLEANED_EVENTS_SCHEMA.keys()))
    cleaned_events_count = int(lf.select(pl.len()).collect().item())

    cleaning_diag = {
        "raw_events_count": raw_events_count,
        "excluded_events_count": excluded_events_count,
        "alias_mapped_events_count": alias_mapped_events_count,
        "merged_multi_name_repos_count": merged_multi_name_repos_count,
        "created_at_sentinel_count": created_at_sentinel_count,
        "merged_at_sentinel_count": merged_at_sentinel_count,
        "closed_at_sentinel_count": closed_at_sentinel_count,
        "created_at_parse_failed_count": created_at_parse_failed_count,
        "merged_at_parse_failed_count": merged_at_parse_failed_count,
        "closed_at_parse_failed_count": closed_at_parse_failed_count,
        "dropped_null_created_at_count": dropped_null_created_at_count,
        "date_mismatch_count": date_mismatch_count,
        "year_week_mismatch_count": year_week_mismatch_count,
        "merged_null_count": merged_null_count,
        "merged_invalid_count": merged_invalid_count,
        "cleaned_events_count": cleaned_events_count,
    }

    return lf, cleaning_diag
