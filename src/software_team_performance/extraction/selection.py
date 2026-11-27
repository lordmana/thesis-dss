from __future__ import annotations

from datetime import datetime
from typing import Final

import polars as pl

from software_team_performance.extraction.geography import assign_candidate_partition_role
from software_team_performance.extraction.identity import apply_canonical_repo_mapping
from software_team_performance.extraction.schemas import (
    ACTIVITY_EVENT_TYPES,
    EXTRACTION_START_UTC,
    GeographicSubregion,
    OrgSelectionStage,
    PRE_CUTOFF_END_UTC,
    PartitionRole,
    STEP1_ORG_RANKING_SCHEMA,
    Step1Config,
    is_restricted_path,
)

UNDERREPRESENTED_CORE_SUBREGIONS: Final[tuple[str, ...]] = (
    GeographicSubregion.EAST_ASIA.value,
    GeographicSubregion.AFRICA.value,
    GeographicSubregion.SOUTH_AMERICA.value,
)


def _ensure_utc_datetime_expr(col_name: str, schema: pl.Schema) -> pl.Expr:
    dtype = schema[col_name]
    if isinstance(dtype, pl.Datetime):
        if dtype.time_zone == "UTC":
            return pl.col(col_name).dt.cast_time_unit("us")
        if dtype.time_zone is None:
            return pl.col(col_name).dt.replace_time_zone("UTC").dt.cast_time_unit("us")
        return pl.col(col_name).dt.convert_time_zone("UTC").dt.cast_time_unit("us")
    trimmed = pl.col(col_name).cast(pl.String).str.strip_chars()
    has_tz = trimmed.str.contains(r"(?:[Zz]|[+-]\d{2}:?\d{2})$")
    with_tz = pl.when(has_tz).then(trimmed).otherwise(trimmed + pl.lit("Z"))
    return with_tz.str.to_datetime(time_unit="us", time_zone="UTC", strict=False)


def compute_pre_cutoff_repo_stats_from_events(
    events: pl.LazyFrame | pl.DataFrame,
    start_utc: datetime = EXTRACTION_START_UTC,
    cutoff_utc: datetime = PRE_CUTOFF_END_UTC,
    alias_to_canonical: dict[str, str] | None = None,
) -> pl.DataFrame:
    lf = events.lazy() if isinstance(events, pl.DataFrame) else events
    if alias_to_canonical:
        lf = apply_canonical_repo_mapping(lf, alias_to_canonical)
    else:
        lf = lf.with_columns(
            pl.col("repo_name").str.split("/").list.first().alias("org_name")
        )
    schema = lf.collect_schema()
    ts_expr = _ensure_utc_datetime_expr("created_at", schema)
    filtered = (
        lf.with_columns(ts_expr.alias("_created_utc"))
        .filter(
            pl.col("event_type").cast(pl.String).is_in(list(ACTIVITY_EVENT_TYPES))
            & (pl.col("_created_utc") >= pl.lit(start_utc))
            & (pl.col("_created_utc") < pl.lit(cutoff_utc))
        )
    )
    return (
        filtered.group_by(["org_name", "repo_name"])
        .agg(
            pl.col("actor_login")
            .cast(pl.String)
            .str.strip_chars()
            .filter(pl.col("actor_login").is_not_null() & (pl.col("actor_login").cast(pl.String).str.strip_chars() != ""))
            .n_unique()
            .cast(pl.Int64)
            .alias("pre_cutoff_contributors"),
            pl.len().cast(pl.Int64).alias("pre_cutoff_events"),
        )
        .sort(["org_name", "repo_name"])
        .collect()
    )


def aggregate_org_pre_cutoff_stats(repo_stats: pl.DataFrame) -> pl.DataFrame:
    if repo_stats.is_empty():
        return pl.DataFrame(
            schema={
                "org_name": pl.String,
                "pre_cutoff_contributors": pl.Int64,
                "pre_cutoff_events": pl.Int64,
            }
        )
    return (
        repo_stats.group_by("org_name")
        .agg(
            pl.col("pre_cutoff_contributors").sum().cast(pl.Int64).alias("pre_cutoff_contributors"),
            pl.col("pre_cutoff_events").sum().cast(pl.Int64).alias("pre_cutoff_events"),
        )
        .sort("org_name")
    )


def compute_average_rank_columns(
    df: pl.DataFrame,
    *,
    contributor_col: str,
    event_col: str,
    tie_key_col: str,
    rank_prefix: str = "",
    group_col: str | None = None,
) -> pl.DataFrame:
    c_rank_name = f"{rank_prefix}contributor_rank"
    e_rank_name = f"{rank_prefix}event_rank"
    avg_rank_name = f"{rank_prefix}avg_rank"
    ord_rank_name = f"{rank_prefix}ordinal_rank"

    c_expr = pl.col(contributor_col).rank(method="average", descending=True)
    e_expr = pl.col(event_col).rank(method="average", descending=True)
    if group_col is not None:
        c_expr = c_expr.over(group_col)
        e_expr = e_expr.over(group_col)

    ranked = df.with_columns(
        c_expr.cast(pl.Float64).alias(c_rank_name),
        e_expr.cast(pl.Float64).alias(e_rank_name),
    ).with_columns(
        ((pl.col(c_rank_name) + pl.col(e_rank_name)) / 2.0).cast(pl.Float64).alias(avg_rank_name)
    )

    sort_cols = (
        [group_col, avg_rank_name, event_col, contributor_col, tie_key_col]
        if group_col is not None
        else [avg_rank_name, event_col, contributor_col, tie_key_col]
    )
    sort_desc = (
        [False, False, True, True, False]
        if group_col is not None
        else [False, True, True, False]
    )
    sorted_df = ranked.sort(sort_cols, descending=sort_desc)

    ord_expr = pl.int_range(1, pl.len() + 1, dtype=pl.Int64)
    if group_col is not None:
        ord_expr = ord_expr.over(group_col)
    return sorted_df.with_columns(ord_expr.alias(ord_rank_name))


def select_core_and_external_oos_orgs(
    org_candidates: pl.DataFrame,
    config: Step1Config,
    *,
    sea_sa_candidate_repo_count: int | None = None,
) -> pl.DataFrame:
    verified = org_candidates.filter(
        (pl.col("account_type") == "Organization")
        & (~pl.col("org_name").map_elements(is_restricted_path, return_dtype=pl.Boolean))
        & (pl.col("pre_cutoff_events") > 0)
        & (pl.col("pre_cutoff_contributors") >= config.min_pre_cutoff_contributors)
    ).with_columns(
        pl.col("subregion")
        .map_elements(
            lambda s: assign_candidate_partition_role(GeographicSubregion(s)).value,
            return_dtype=pl.String,
        )
        .alias("candidate_pool")
    )

    core_pool = verified.filter(pl.col("candidate_pool") == PartitionRole.CORE.value)
    oos_pool = verified.filter(pl.col("candidate_pool") == PartitionRole.EXTERNAL_OOS.value)

    if core_pool.height > 0:
        ranked_core = compute_average_rank_columns(
            core_pool,
            contributor_col="pre_cutoff_contributors",
            event_col="pre_cutoff_events",
            tie_key_col="org_name",
        ).rename({"ordinal_rank": "pool_rank"})

        top_mask = pl.col("pool_rank") <= config.top_core_orgs_limit
        top100_counts = dict(
            ranked_core.filter(top_mask)
            .group_by("subregion")
            .len()
            .iter_rows()
        )
        underrepresented = {
            sub
            for sub in UNDERREPRESENTED_CORE_SUBREGIONS
            if int(top100_counts.get(sub, 0)) < config.min_regional_core_orgs
        }

        ranked_core = ranked_core.with_columns(
            pl.when(top_mask)
            .then(pl.lit(OrgSelectionStage.CORE_TOP100.value))
            .when(pl.col("subregion").is_in(list(underrepresented)))
            .then(pl.lit(OrgSelectionStage.CORE_CONTINENTAL_SUPPLEMENT.value))
            .otherwise(pl.lit(OrgSelectionStage.UNSELECTED.value))
            .alias("selection_stage"),
            pl.lit(PartitionRole.CORE.value).alias("partition_role"),
        )
    else:
        ranked_core = pl.DataFrame(schema=STEP1_ORG_RANKING_SCHEMA)

    if oos_pool.height > 0:
        ranked_oos = compute_average_rank_columns(
            oos_pool,
            contributor_col="pre_cutoff_contributors",
            event_col="pre_cutoff_events",
            tie_key_col="org_name",
        ).rename({"ordinal_rank": "pool_rank"})

        primary_oos = ranked_oos.filter(
            pl.col("subregion").is_in(
                [
                    GeographicSubregion.SOUTHEAST_ASIA.value,
                    GeographicSubregion.SOUTH_ASIA.value,
                ]
            )
        )
        est_repos = (
            sea_sa_candidate_repo_count
            if sea_sa_candidate_repo_count is not None
            else primary_oos.height * config.max_repos_per_org
        )
        primary_events = int(primary_oos["pre_cutoff_events"].sum() or 0)
        include_oceania = (
            est_repos < config.min_external_oos_sea_sa_repos
            or primary_events < config.min_external_oos_sea_sa_events
        )

        ranked_oos = ranked_oos.with_columns(
            pl.when(
                pl.col("subregion").is_in(
                    [
                        GeographicSubregion.SOUTHEAST_ASIA.value,
                        GeographicSubregion.SOUTH_ASIA.value,
                    ]
                )
            )
            .then(pl.lit(OrgSelectionStage.EXTERNAL_OOS_PRIMARY.value))
            .when(
                pl.lit(include_oceania)
                & (pl.col("subregion") == GeographicSubregion.OCEANIA.value)
            )
            .then(pl.lit(OrgSelectionStage.EXTERNAL_OOS_OCEANIA_SUPPLEMENT.value))
            .otherwise(pl.lit(OrgSelectionStage.UNSELECTED.value))
            .alias("selection_stage"),
            pl.lit(PartitionRole.EXTERNAL_OOS.value).alias("partition_role"),
        )
    else:
        ranked_oos = pl.DataFrame(schema=STEP1_ORG_RANKING_SCHEMA)

    combined_parts = [part for part in (ranked_core, ranked_oos) if part.height > 0]
    if not combined_parts:
        return pl.DataFrame(schema=STEP1_ORG_RANKING_SCHEMA)

    combined = pl.concat(combined_parts, how="diagonal_relaxed").with_columns(
        (pl.col("selection_stage") != OrgSelectionStage.UNSELECTED.value).alias("selected")
    )

    selected_core_orgs = set(
        combined.filter(
            pl.col("selected") & (pl.col("partition_role") == PartitionRole.CORE.value)
        )["org_name"].to_list()
    )
    selected_oos_orgs = set(
        combined.filter(
            pl.col("selected") & (pl.col("partition_role") == PartitionRole.EXTERNAL_OOS.value)
        )["org_name"].to_list()
    )
    if not selected_core_orgs.isdisjoint(selected_oos_orgs):
        overlap = sorted(selected_core_orgs.intersection(selected_oos_orgs))
        raise AssertionError(f"Core and External OOS organisation overlap detected: {overlap}")

    return combined.select(
        [
            pl.col(col_name).cast(col_dtype)
            for col_name, col_dtype in STEP1_ORG_RANKING_SCHEMA.items()
        ]
    ).sort(["partition_role", "pool_rank", "org_name"])


def select_repositories_per_org(
    repo_candidates: pl.DataFrame,
    selected_orgs: pl.DataFrame,
    config: Step1Config,
    *,
    excluded_repos: frozenset[str] = frozenset(),
) -> pl.DataFrame:
    active_orgs = selected_orgs.filter(pl.col("selected"))
    if active_orgs.is_empty() or repo_candidates.is_empty():
        return pl.DataFrame()

    schema_names = set(repo_candidates.columns)
    filtered_repos = repo_candidates
    if "fork" in schema_names:
        filtered_repos = filtered_repos.filter(~pl.col("fork").fill_null(False))
    if "archived" in schema_names:
        filtered_repos = filtered_repos.filter(~pl.col("archived").fill_null(False))

    filtered_repos = filtered_repos.filter(
        (~pl.col("repo_name").is_in(list(excluded_repos)))
        & (~pl.col("repo_name").map_elements(is_restricted_path, return_dtype=pl.Boolean))
        & (pl.col("pre_cutoff_events") > 0)
        & (pl.col("pre_cutoff_contributors") >= config.min_pre_cutoff_contributors)
    )

    joined = filtered_repos.join(
        active_orgs.select(
            [
                "org_name",
                "partition_role",
                "selection_stage",
                "enterprise",
                "org_category",
                "country",
                "country_iso2",
                "continent",
                "subregion",
                pl.col("pre_cutoff_contributors").alias("org_pre_cutoff_contributors"),
                pl.col("pre_cutoff_events").alias("org_pre_cutoff_events"),
                pl.col("contributor_rank").alias("org_contributor_rank"),
                pl.col("event_rank").alias("org_event_rank"),
                pl.col("avg_rank").alias("org_avg_rank"),
                pl.col("pool_rank").alias("org_final_rank"),
            ]
        ),
        on="org_name",
        how="inner",
    )
    if joined.is_empty():
        return pl.DataFrame()

    ranked_repos = compute_average_rank_columns(
        joined,
        contributor_col="pre_cutoff_contributors",
        event_col="pre_cutoff_events",
        tie_key_col="repo_name",
        rank_prefix="repo_",
        group_col="org_name",
    ).rename(
        {
            "pre_cutoff_contributors": "repo_pre_cutoff_contributors",
            "pre_cutoff_events": "repo_pre_cutoff_events",
            "repo_ordinal_rank": "repo_rank_within_org",
        }
    )

    return ranked_repos.filter(
        pl.col("repo_rank_within_org") <= config.max_repos_per_org
    ).sort(["partition_role", "org_final_rank", "org_name", "repo_rank_within_org"])
