"""Step 0 Preflight repository checks."""

from __future__ import annotations

from datetime import date
from typing import Sequence

import polars as pl

from software_team_performance.target_pipeline.config import (
    SENTINEL_TIMESTAMPS,
    TIMESTAMP_FORMAT,
    PipelineConfig,
)
from software_team_performance.target_pipeline.contracts import (
    REPO_ALIAS_SCHEMA,
    PipelineContractError,
    validate_columns,
)


def preflight_repo_checks(
    df_raw: pl.DataFrame | pl.LazyFrame,
    df_repo_alias: pl.DataFrame | None = None,
    excluded_repos: Sequence[str] = (),
    cfg: PipelineConfig = PipelineConfig(),
) -> dict:
    """Validate repository aliases, detect window migrations, and audit excluded repositories.

    Evaluates input lazily, projecting ONLY repo_name and created_at (REQ-PRE-01).

    Parameters
    ----------
    df_raw:
        Raw event DataFrame or LazyFrame. Must contain at least repo_name and created_at.
    df_repo_alias:
        Optional repository alias mapping table conforming to REPO_ALIAS_SCHEMA.
    excluded_repos:
        List or tuple of repository names to exclude (case-insensitive).
    cfg:
        Pipeline configuration containing window_start and window_end.

    Returns
    -------
    dict with keys 'alias_stats', 'excluded_stats', and 'missing_in_window_aliases'.

    Raises
    ------
    PipelineContractError:
        If required columns are missing, chained aliases are detected, duplicate aliases exist,
        or an in-window migrated alias has 0 events in the observation window.
    """
    # REQ-PRE-01: Projection pruning
    validate_columns(
        df_raw,
        {"repo_name": pl.String, "created_at": pl.String},
        context="preflight_repo_checks",
    )
    lf = (
        df_raw.lazy() if isinstance(df_raw, pl.DataFrame) else df_raw
    ).select(["repo_name", "created_at"])

    alias_stats: list[dict] = []
    missing_in_window_aliases: list[str] = []

    # REQ-PRE-02 & REQ-PRE-03: Alias topology validation & in-window activity
    if df_repo_alias is not None:
        validate_columns(
            df_repo_alias,
            REPO_ALIAS_SCHEMA,
            context="preflight_repo_checks df_repo_alias",
        )
        aliases = df_repo_alias["alias_name"].to_list()
        aliases_lower = [a.lower() for a in aliases]
        if len(aliases_lower) != len(set(aliases_lower)):
            raise PipelineContractError("Duplicate alias_name in df_repo_alias")

        canonicals = df_repo_alias["canonical_name"].to_list()
        canonicals_lower = {c.lower() for c in canonicals}
        chained = set(aliases_lower).intersection(canonicals_lower)
        if chained:
            raise PipelineContractError(
                f"Chained alias mapping detected: {sorted(chained)}. Chained aliases are forbidden."
            )

        if aliases_lower:
            aliases_set = list(set(aliases_lower))
            window_agg = (
                lf.with_columns(
                    repo_lower=pl.col("repo_name").str.to_lowercase(),
                    created_dt=pl.col("created_at").str.to_datetime(
                        format=TIMESTAMP_FORMAT, time_zone="UTC", strict=False
                    ),
                )
                .filter(
                    pl.col("repo_lower").is_in(aliases_set)
                    & pl.col("created_dt").is_not_null()
                    & pl.col("created_dt")
                    .dt.truncate("1w")
                    .dt.date()
                    .is_between(cfg.window_start, cfg.window_end)
                )
                .group_by("repo_lower")
                .agg(
                    event_count=pl.len(),
                    first_event_at=pl.col("created_at").min(),
                    last_event_at=pl.col("created_at").max(),
                )
                .collect()
            )
            window_dict = {
                row["repo_lower"]: row for row in window_agg.iter_rows(named=True)
            }
        else:
            window_dict = {}

        for row in df_repo_alias.iter_rows(named=True):
            a_name = row["alias_name"]
            c_name = row["canonical_name"]
            m_at = row["migrated_at"]
            agg = window_dict.get(a_name.lower())
            if agg is not None:
                count = int(agg["event_count"])
                first_at = (
                    str(agg["first_event_at"])
                    if agg["first_event_at"] is not None
                    else None
                )
                last_at = (
                    str(agg["last_event_at"])
                    if agg["last_event_at"] is not None
                    else None
                )
            else:
                count = 0
                first_at = None
                last_at = None

            alias_stats.append(
                {
                    "alias_name": a_name,
                    "canonical_name": c_name,
                    "migrated_at": (
                        m_at.isoformat() if isinstance(m_at, date) else None
                    ),
                    "event_count": count,
                    "first_event_at": first_at,
                    "last_event_at": last_at,
                }
            )
            if count == 0:
                missing_in_window_aliases.append(a_name)
                if m_at is not None and m_at > cfg.window_start:
                    raise PipelineContractError(
                        f"Alias '{a_name}' migrated at {m_at} (> window_start {cfg.window_start}) "
                        f"has 0 events in window. Data must be backfilled from ClickHouse."
                    )

    # REQ-PRE-04: Excluded repos audit
    excluded_stats: list[dict] = []
    if excluded_repos:
        excl_set = list({r.lower() for r in excluded_repos})
        excluded_agg = (
            lf.with_columns(repo_lower=pl.col("repo_name").str.to_lowercase())
            .filter(pl.col("repo_lower").is_in(excl_set))
            .group_by("repo_lower")
            .agg(
                event_count=pl.len(),
                last_event_at=pl.col("created_at")
                .filter(~pl.col("created_at").is_in(list(SENTINEL_TIMESTAMPS)))
                .max(),
            )
            .collect()
        )
        excluded_dict = {
            row["repo_lower"]: row for row in excluded_agg.iter_rows(named=True)
        }
        for r in excluded_repos:
            agg = excluded_dict.get(r.lower())
            if agg is not None:
                count = int(agg["event_count"])
                last_at = (
                    str(agg["last_event_at"])
                    if agg["last_event_at"] is not None
                    else None
                )
            else:
                count = 0
                last_at = None
            excluded_stats.append(
                {
                    "repo_name": r,
                    "event_count": count,
                    "last_event_at": last_at,
                }
            )

    # REQ-PRE-05: Diagnostic output
    return {
        "alias_stats": alias_stats,
        "excluded_stats": excluded_stats,
        "missing_in_window_aliases": missing_in_window_aliases,
    }
