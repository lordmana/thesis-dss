from __future__ import annotations

from collections import ChainMap
from datetime import datetime
from typing import Iterable, Mapping, MutableMapping

import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict

from software_team_performance.extraction.schemas import PRE_CUTOFF_END_UTC
from software_team_performance.features_targets.config import TpsWeights
from software_team_performance.features_targets.schemas import TPS_RAW_SUBMETRICS
from software_team_performance.preparation.eda import enforce_train_only_fence


class TpsBounds(BaseModel):
    model_config = ConfigDict(frozen=True)

    mins: dict[str, float]
    maxs: dict[str, float]


def fit_tps_bounds(
    train_df: pl.DataFrame | pl.LazyFrame,
    *,
    prefix: str = "target_raw_",
    split_col: str | None = "target_split_role",
    date_col: str | None = "target_end_date",
    cutoff_utc: datetime = PRE_CUTOFF_END_UTC,
) -> TpsBounds:
    if split_col is not None:
        df = enforce_train_only_fence(
            train_df,
            split_col=split_col,
            date_col=date_col or "",
            cutoff_utc=cutoff_utc,
        )
    else:
        df = train_df.collect() if isinstance(train_df, pl.LazyFrame) else train_df

    mins: dict[str, float] = {}
    maxs: dict[str, float] = {}
    for metric in TPS_RAW_SUBMETRICS:
        col_name = f"{prefix}{metric}"
        if col_name not in df.columns:
            raise KeyError(f"Missing TPS raw sub-metric column '{col_name}'")
        arr = df[col_name].cast(pl.Float64).drop_nulls().to_numpy()
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            mins[metric] = 0.0
            maxs[metric] = 0.0
        else:
            mins[metric] = float(np.min(arr))
            maxs[metric] = float(np.max(arr))
    return TpsBounds(mins=mins, maxs=maxs)


fit_tps_min_max_bounds = fit_tps_bounds


def compute_tps_from_bounds(
    df: pl.DataFrame | pl.LazyFrame,
    bounds: TpsBounds,
    *,
    prefix: str = "target_raw_",
    weights: TpsWeights = TpsWeights(),
    output_prefix: str = "",
) -> pl.DataFrame:
    frame = df.collect() if isinstance(df, pl.LazyFrame) else df
    scaled_exprs: list[pl.Expr] = []
    scaled_names: dict[str, str] = {}

    for metric in TPS_RAW_SUBMETRICS:
        raw_col = f"{prefix}{metric}"
        if raw_col not in frame.columns:
            raise KeyError(f"Missing TPS raw sub-metric column '{raw_col}'")
        lo = bounds.mins[metric]
        hi = bounds.maxs[metric]
        span = hi - lo
        scaled_col = f"_{output_prefix}scaled_{metric}"
        scaled_names[metric] = scaled_col
        if not np.isfinite(lo) or not np.isfinite(hi) or span <= 0.0:
            scaled_exprs.append(pl.lit(0.0, dtype=pl.Float64).alias(scaled_col))
        else:
            raw_val = pl.col(raw_col).cast(pl.Float64)
            clean_val = (
                pl.when(raw_val.is_null() | raw_val.is_nan() | raw_val.is_infinite())
                .then(pl.lit(lo, dtype=pl.Float64))
                .otherwise(raw_val)
            )
            scaled_exprs.append(
                ((clean_val - pl.lit(lo, dtype=pl.Float64)) / pl.lit(span, dtype=pl.Float64))
                .clip(0.0, 1.0)
                .cast(pl.Float64)
                .alias(scaled_col)
            )

    with_scaled = frame.with_columns(scaled_exprs)

    v_col = f"{output_prefix}tps_v"
    q_col = f"{output_prefix}tps_q"
    r_col = f"{output_prefix}tps_r"
    tps_col = f"{output_prefix}tps"

    v_expr = (
        pl.lit(weights.volume_closed_issues, dtype=pl.Float64)
        * pl.col(scaled_names["closed_issues"])
        + pl.lit(weights.volume_commits, dtype=pl.Float64) * pl.col(scaled_names["commits"])
    ).alias(v_col)
    q_expr = (
        pl.lit(weights.quality_review_coverage, dtype=pl.Float64)
        * pl.col(scaled_names["review_coverage"])
        + pl.lit(weights.quality_review_depth, dtype=pl.Float64)
        * pl.col(scaled_names["review_depth"])
    ).alias(q_col)
    r_expr = (
        pl.lit(weights.rework_review_rejection, dtype=pl.Float64)
        * pl.col(scaled_names["review_rejection"])
        + pl.lit(weights.rework_issue_reopen, dtype=pl.Float64)
        * pl.col(scaled_names["issue_reopen"])
    ).alias(r_col)

    with_pillars = with_scaled.with_columns([v_expr, q_expr, r_expr])
    tps_expr = (
        pl.col(q_col)
        * (pl.lit(1.0, dtype=pl.Float64) - pl.lit(weights.rework_penalty, dtype=pl.Float64) * pl.col(r_col))
        + pl.lit(weights.volume_weight, dtype=pl.Float64) * pl.col(v_col)
    ).alias(tps_col)

    return with_pillars.with_columns(tps_expr).drop(list(scaled_names.values()))


def resolve_causal_review_creator(
    *,
    event_type: str,
    number: int,
    actor_login: str | None,
    creator_user_login: str | None,
    opener_by_number: Mapping[int, str],
    review_creator_by_number: Mapping[int, str],
) -> str | None:
    if number in opener_by_number:
        return opener_by_number[number]
    if event_type == "PullRequestReviewEvent":
        return creator_user_login
    if number in review_creator_by_number:
        return review_creator_by_number[number]
    if creator_user_login is not None and actor_login is not None and creator_user_login != actor_login:
        return creator_user_login
    return None


def compute_window_raw_metrics(
    events: Iterable[tuple[str, str | None, int | None, str | None, str | None, bool | None, str | None, int | None, int | None]],
    *,
    opener_by_number: Mapping[int, str],
    review_creator_by_number: Mapping[int, str],
) -> dict[str, float | int]:
    merged_prs: set[int] = set()
    closed_issues: set[int] = set()
    reopened_issues: set[int] = set()
    active_prs: set[int] = set()
    reviewed_prs: set[int] = set()
    non_author_reviews = 0
    total_pr_reviews = 0
    rejected_pr_reviews = 0
    commits_total = 0

    local_openers: MutableMapping[int, str] = ChainMap({}, opener_by_number)
    local_review_creators: MutableMapping[int, str] = ChainMap({}, review_creator_by_number)

    for (
        event_type,
        action,
        number,
        actor_login,
        creator_user_login,
        merged,
        review_state,
        push_size,
        push_distinct_size,
    ) in events:
        num = int(number) if number is not None else 0
        if event_type == "PullRequestEvent":
            if action == "opened" and num > 0 and actor_login is not None and num not in local_openers:
                local_openers[num] = actor_login
            if action in ("opened", "closed") and num > 0:
                active_prs.add(num)
            if action == "closed" and merged is True and num > 0:
                merged_prs.add(num)
        elif event_type == "IssuesEvent":
            if action == "opened" and num > 0 and actor_login is not None and num not in local_openers:
                local_openers[num] = actor_login
            if action == "closed" and num > 0:
                closed_issues.add(num)
            elif action == "reopened" and num > 0:
                reopened_issues.add(num)
        elif event_type == "PushEvent":
            if push_distinct_size is not None and push_distinct_size > 0:
                commits_total += int(push_distinct_size)
            elif push_size is not None and push_size > 0:
                commits_total += int(push_size)
        elif event_type in ("PullRequestReviewEvent", "PullRequestReviewCommentEvent"):
            if event_type == "PullRequestReviewEvent":
                total_pr_reviews += 1
                if review_state is not None and review_state.lower() == "changes_requested":
                    rejected_pr_reviews += 1
                if num > 0 and creator_user_login is not None and num not in local_review_creators:
                    local_review_creators[num] = creator_user_login
            if num > 0:
                active_prs.add(num)
                resolved_creator = resolve_causal_review_creator(
                    event_type=event_type,
                    number=num,
                    actor_login=actor_login,
                    creator_user_login=creator_user_login,
                    opener_by_number=local_openers,
                    review_creator_by_number=local_review_creators,
                )
                if actor_login is not None and (
                    resolved_creator is None or actor_login != resolved_creator
                ):
                    non_author_reviews += 1
                    reviewed_prs.add(num)

    n_active_prs = len(active_prs)
    n_closed_issues = len(closed_issues)
    n_reopened_issues = len(reopened_issues)
    reopen_denom = n_closed_issues + n_reopened_issues

    return {
        "pr_merged_count": int(len(merged_prs)),
        "closed_issues": float(n_closed_issues),
        "commits": float(commits_total),
        "review_coverage": float(len(reviewed_prs) / n_active_prs) if n_active_prs > 0 else 0.0,
        "review_depth": float(non_author_reviews / n_active_prs) if n_active_prs > 0 else 0.0,
        "review_rejection": float(rejected_pr_reviews / total_pr_reviews) if total_pr_reviews > 0 else 0.0,
        "issue_reopen": float(n_reopened_issues / reopen_denom) if reopen_denom > 0 else 0.0,
    }
