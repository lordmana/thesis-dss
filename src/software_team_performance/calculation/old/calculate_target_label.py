"""
Target Label Engineering for Team Performance Prediction.

Constructs a composite Team Performance Score (TPS) from GitHub event
payload data.  The score is built from three orthogonal dimensions:

    1. Throughput  – volume of completed work (merged PRs, closed issues, commits)
    2. Quality     – review process rigor (review coverage, review depth)
    3. Responsiveness – workflow velocity (same-day close rates)

Each dimension is min-max normalised to [0, 1] before weighted aggregation.

Usage
-----
>>> from software_team_performance.calculation.calculate_target_label import build_team_performance_score
>>> df_target = build_team_performance_score(df_raw)
>>> df_target.head()
"""

from __future__ import annotations

import json
import logging
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd


logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_DEFAULT_THROUGHPUT_WEIGHTS: MappingProxyType[str, float] = MappingProxyType({
    "pr_merged": 0.40,
    "issue_closed": 0.30,
    "commits_pushed": 0.30,
})

_DEFAULT_QUALITY_WEIGHTS: MappingProxyType[str, float] = MappingProxyType({
    "review_coverage": 0.60,
    "review_depth": 0.40,
})

_DEFAULT_RESPONSIVENESS_WEIGHTS: MappingProxyType[str, float] = MappingProxyType({
    "pr_close_rate": 0.60,
    "issue_close_rate": 0.40,
})

_DEFAULT_DIMENSION_WEIGHTS: MappingProxyType[str, float] = MappingProxyType({
    "throughput": 0.40,
    "quality": 0.35,
    "responsiveness": 0.25,
})

_RELEVANT_EVENT_TYPES: frozenset[str] = frozenset({
    "PullRequestEvent",
    "IssuesEvent",
    "PushEvent",
    "PullRequestReviewEvent",
    "PullRequestReviewCommentEvent",
})

# -- v2 parameters ----------------------------------------------------------

_DEFAULT_REWORK_WEIGHTS: MappingProxyType[str, float] = MappingProxyType({
    "review_churn": 0.60,
    "issue_reopen_rate": 0.40,
})

_DEFAULT_BETA: float = 0.4
_DEFAULT_GAMMA: float = 0.2


# ---------------------------------------------------------------------------
# Payload helpers
# ---------------------------------------------------------------------------


def _parse_payload(raw: Any) -> dict:
    """Safely parse a payload value that may be a JSON string or dict."""
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except (json.JSONDecodeError, ValueError):
            return {}
    return {}


# ---------------------------------------------------------------------------
# Step 1: Row-level signal extraction
# ---------------------------------------------------------------------------


def extract_daily_performance_signals(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Parse each event row and extract per-row outcome signals.

    Parameters
    ----------
    df_raw : pd.DataFrame
        Raw event-level data with columns ``type``, ``payload``, ``date``.

    Returns
    -------
    pd.DataFrame
        One row per event with boolean / count outcome columns appended:
        ``pr_merged``, ``pr_opened``, ``pr_closed``,
        ``issue_opened``, ``issue_closed``, ``issue_reopened``,
        ``commits_pushed``,
        ``review_event``, ``review_comment_event``.
    """
    required_cols = {"type", "payload", "date"}
    missing = required_cols - set(df_raw.columns)
    if missing:
        raise ValueError(
            f"df_raw is missing required columns: {missing}. "
            f"Available: {list(df_raw.columns)}"
        )

    df = df_raw[["type", "payload", "date"]].copy()

    # Vectorised defaults
    df["pr_merged"] = 0
    df["pr_opened"] = 0
    df["pr_closed"] = 0
    df["issue_opened"] = 0
    df["issue_closed"] = 0
    df["issue_reopened"] = 0
    df["commits_pushed"] = 0
    df["review_event"] = 0
    df["review_comment_event"] = 0

    # Parse payloads only for event types we actually use
    relevant_mask = df["type"].isin(_RELEVANT_EVENT_TYPES)
    payloads = pd.Series({}, index=df.index, dtype=object)
    payloads[relevant_mask] = df.loc[relevant_mask, "payload"].apply(_parse_payload)

    # --- PullRequestEvent ---------------------------------------------------
    pr_mask = df["type"] == "PullRequestEvent"
    if pr_mask.any():
        pr_payloads = payloads[pr_mask]
        actions = pr_payloads.apply(lambda p: p.get("action", ""))
        merged_flags = pr_payloads.apply(
            lambda p: p.get("pull_request", {}).get("merged", False)
        )
        df.loc[pr_mask, "pr_opened"] = (actions == "opened").astype(int)
        df.loc[pr_mask, "pr_closed"] = (actions == "closed").astype(int)
        df.loc[pr_mask, "pr_merged"] = (
            (actions == "closed") & merged_flags
        ).astype(int)

    # --- IssuesEvent --------------------------------------------------------
    iss_mask = df["type"] == "IssuesEvent"
    if iss_mask.any():
        iss_payloads = payloads[iss_mask]
        iss_actions = iss_payloads.apply(lambda p: p.get("action", ""))
        df.loc[iss_mask, "issue_opened"] = (iss_actions == "opened").astype(int)
        df.loc[iss_mask, "issue_closed"] = (iss_actions == "closed").astype(int)
        df.loc[iss_mask, "issue_reopened"] = (iss_actions == "reopened").astype(int)

    # --- PushEvent ----------------------------------------------------------
    push_mask = df["type"] == "PushEvent"
    if push_mask.any():
        df.loc[push_mask, "commits_pushed"] = payloads[push_mask].apply(
            lambda p: len(p.get("commits", []))
        )

    # --- PullRequestReviewEvent ---------------------------------------------
    rev_mask = df["type"] == "PullRequestReviewEvent"
    if rev_mask.any():
        df.loc[rev_mask, "review_event"] = 1

    # --- PullRequestReviewCommentEvent --------------------------------------
    rcom_mask = df["type"] == "PullRequestReviewCommentEvent"
    if rcom_mask.any():
        df.loc[rcom_mask, "review_comment_event"] = 1

    return df


# ---------------------------------------------------------------------------
# Step 2: Daily aggregation helpers
# ---------------------------------------------------------------------------


def compute_daily_throughput(
    df_signals: pd.DataFrame,
    weights: dict[str, float] | None = None,
) -> pd.Series:
    """Aggregate daily throughput score (un-normalised).

    Formula::

        throughput_raw = w1 * pr_merged + w2 * issue_closed + w3 * commits_pushed

    Parameters
    ----------
    df_signals : pd.DataFrame
        Output of :func:`extract_daily_performance_signals`.
    weights : dict, optional
        Override default throughput weights.

    Returns
    -------
    pd.Series
        Indexed by ``date`` with raw throughput values.
    """
    w = weights or _DEFAULT_THROUGHPUT_WEIGHTS
    daily = df_signals.groupby("date").agg(
        pr_merged=("pr_merged", "sum"),
        issue_closed=("issue_closed", "sum"),
        commits_pushed=("commits_pushed", "sum"),
    )
    return (
        w["pr_merged"] * daily["pr_merged"]
        + w["issue_closed"] * daily["issue_closed"]
        + w["commits_pushed"] * daily["commits_pushed"]
    )


def compute_daily_quality(
    df_signals: pd.DataFrame,
    weights: dict[str, float] | None = None,
) -> pd.Series:
    """Aggregate daily quality score (un-normalised).

    Formula::

        review_coverage = min(review_event_count / max(pr_opened_count, 1), 1.0)
        review_depth    = review_comment_count / max(review_event_count, 1)
        quality_raw     = w4 * review_coverage + w5 * review_depth

    .. note::
        ``review_coverage`` uses same-day ``pr_opened`` as the denominator.
        Reviews often target PRs opened on *previous* days, so the metric is
        a coarse same-day proxy rather than an exact coverage ratio.  For
        asynchronous teams, consider a rolling-window denominator.

    Returns
    -------
    pd.Series
        Indexed by ``date``.
    """
    w = weights or _DEFAULT_QUALITY_WEIGHTS
    daily = df_signals.groupby("date").agg(
        review_events=("review_event", "sum"),
        review_comments=("review_comment_event", "sum"),
        pr_opened=("pr_opened", "sum"),
    )
    review_coverage = np.minimum(
        daily["review_events"] / np.maximum(daily["pr_opened"], 1), 1.0
    )
    review_depth = daily["review_comments"] / np.maximum(daily["review_events"], 1)

    return w["review_coverage"] * review_coverage + w["review_depth"] * review_depth


def compute_daily_responsiveness(
    df_signals: pd.DataFrame,
    weights: dict[str, float] | None = None,
) -> pd.Series:
    """Aggregate daily responsiveness score (un-normalised).

    Uses same-day close rate as a proxy for workflow velocity.

    Formula::

        pr_close_rate    = min(pr_closed / max(pr_opened, 1), 1.0)
        issue_close_rate = min(issue_closed / max(issue_opened, 1), 1.0)
        responsiveness   = w6 * pr_close_rate + w7 * issue_close_rate

    Returns
    -------
    pd.Series
        Indexed by ``date``.
    """
    w = weights or _DEFAULT_RESPONSIVENESS_WEIGHTS
    daily = df_signals.groupby("date").agg(
        pr_opened=("pr_opened", "sum"),
        pr_closed=("pr_closed", "sum"),
        issue_opened=("issue_opened", "sum"),
        issue_closed=("issue_closed", "sum"),
    )
    pr_close_rate = np.minimum(
        daily["pr_closed"] / np.maximum(daily["pr_opened"], 1), 1.0
    )
    issue_close_rate = np.minimum(
        daily["issue_closed"] / np.maximum(daily["issue_opened"], 1), 1.0
    )

    return w["pr_close_rate"] * pr_close_rate + w["issue_close_rate"] * issue_close_rate


# ---------------------------------------------------------------------------
# Weight validation
# ---------------------------------------------------------------------------


def _validate_weights(
    weights: dict[str, float],
    required_keys: set[str],
    label: str,
) -> None:
    """Raise ``ValueError`` if *weights* lacks keys or doesn't sum to 1.0."""
    missing = required_keys - weights.keys()
    if missing:
        raise ValueError(f"{label} missing keys: {missing}")
    weight_sum = sum(weights.values())
    if not np.isclose(weight_sum, 1.0):
        raise ValueError(
            f"{label} must sum to 1.0, got {weight_sum:.4f}"
        )


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------


def _minmax_normalise(series: pd.Series) -> pd.Series:
    """Scale a Series to [0, 1] using min-max normalisation."""
    s_min, s_max = series.min(), series.max()
    if s_max == s_min:
        logger.warning(
            "Constant series detected in normalisation (value=%.4f); "
            "returning neutral midpoint 0.5 for all rows.",
            s_min,
        )
        return pd.Series(0.5, index=series.index)
    return (series - s_min) / (s_max - s_min)


# ---------------------------------------------------------------------------
# Step 3: Orchestrator
# ---------------------------------------------------------------------------


def build_team_performance_score(
    df_raw: pd.DataFrame,
    *,
    throughput_weights: dict[str, float] | None = None,
    quality_weights: dict[str, float] | None = None,
    responsiveness_weights: dict[str, float] | None = None,
    dimension_weights: dict[str, float] | None = None,
    classification_percentile: float = 50.0,
) -> pd.DataFrame:
    """Build the composite Team Performance Score from raw event data.

    Parameters
    ----------
    df_raw : pd.DataFrame
        Raw event-level data with columns ``type``, ``payload``, ``date``.
    throughput_weights, quality_weights, responsiveness_weights : dict, optional
        Override sub-component weights.
    dimension_weights : dict, optional
        Override final aggregation weights (keys: throughput, quality,
        responsiveness).  Values must sum to 1.0.
    classification_percentile : float
        Percentile threshold for the binary ``performance_class`` label.
        Default is 50 (median split).

    Returns
    -------
    pd.DataFrame
        Columns: ``date``, ``throughput``, ``quality``, ``responsiveness``,
        ``team_performance_score``, ``performance_class``.
    """
    dw = dict(dimension_weights or _DEFAULT_DIMENSION_WEIGHTS)
    _validate_weights(dw, {"throughput", "quality", "responsiveness"}, "dimension_weights")

    # 1. Extract row-level signals from payload
    df_signals = extract_daily_performance_signals(df_raw)

    # 2. Compute raw sub-scores
    throughput_raw = compute_daily_throughput(df_signals, throughput_weights)
    quality_raw = compute_daily_quality(df_signals, quality_weights)
    responsiveness_raw = compute_daily_responsiveness(
        df_signals, responsiveness_weights
    )

    # 3. Normalise each dimension to [0, 1]
    throughput_norm = _minmax_normalise(throughput_raw)
    quality_norm = _minmax_normalise(quality_raw)
    responsiveness_norm = _minmax_normalise(responsiveness_raw)

    # 4. Weighted aggregation
    tps = (
        dw["throughput"] * throughput_norm
        + dw["quality"] * quality_norm
        + dw["responsiveness"] * responsiveness_norm
    )

    # 5. Assemble result DataFrame
    result = pd.DataFrame(
        {
            "throughput": throughput_norm.round(4),
            "quality": quality_norm.round(4),
            "responsiveness": responsiveness_norm.round(4),
            "team_performance_score": tps.round(4),
        }
    )
    result.index.name = "date"
    result = result.reset_index()

    # 6. Binary classification label
    threshold = np.percentile(
        result["team_performance_score"], classification_percentile
    )
    result["performance_class"] = (
        result["team_performance_score"] >= threshold
    ).astype(int)

    return result


# ---------------------------------------------------------------------------
# Step 2b: Rework rate (v2-specific)
# ---------------------------------------------------------------------------


def compute_daily_rework_rate(
    df_signals: pd.DataFrame,
    weights: dict[str, float] | None = None,
) -> pd.Series:
    """Aggregate daily rework rate (un-normalised).

    Rework captures repeated or wasted effort.  Two proxy signals:

    - **review_churn**: review comment events per review event.
      High values indicate extensive back-and-forth during code review.
    - **issue_reopen_rate**: reopened issues relative to total issue
      activity.  Indicates premature closures that required rework.

    Formula::

        review_churn      = review_comments / max(review_events, 1)
        issue_reopen_rate = issue_reopened  / max(issue_closed + issue_opened, 1)
        rework_raw        = w1 * review_churn + w2 * issue_reopen_rate

    Parameters
    ----------
    df_signals : pd.DataFrame
        Output of :func:`extract_daily_performance_signals`.
    weights : dict, optional
        Override default rework weights.

    Returns
    -------
    pd.Series
        Indexed by ``date`` with raw rework rate values.
    """
    w = weights or _DEFAULT_REWORK_WEIGHTS
    daily = df_signals.groupby("date").agg(
        review_comments=("review_comment_event", "sum"),
        review_events=("review_event", "sum"),
        issue_reopened=("issue_reopened", "sum"),
        issue_closed=("issue_closed", "sum"),
        issue_opened=("issue_opened", "sum"),
    )
    review_churn = daily["review_comments"] / np.maximum(daily["review_events"], 1)
    issue_reopen_rate = daily["issue_reopened"] / np.maximum(
        daily["issue_closed"] + daily["issue_opened"], 1
    )

    return w["review_churn"] * review_churn + w["issue_reopen_rate"] * issue_reopen_rate


# ---------------------------------------------------------------------------
# Step 3b: Orchestrator v2
# ---------------------------------------------------------------------------


def build_team_performance_score_v2(
    df_raw: pd.DataFrame,
    *,
    quality_weights: dict[str, float] | None = None,
    rework_weights: dict[str, float] | None = None,
    responsiveness_weights: dict[str, float] | None = None,
    beta: float = _DEFAULT_BETA,
    gamma: float = _DEFAULT_GAMMA,
    classification_percentile: float = 50.0,
) -> pd.DataFrame:
    """Build composite Team Performance Score (v2 formula).

    Unlike v1 (simple weighted sum), this version models performance as
    quality penalised by rework and slow responsiveness::

        target = Quality * (1 - beta * Rework_rate)
               - gamma  * (1 - Responsiveness)

    Interpretation
    ^^^^^^^^^^^^^^
    - **Quality** is the base signal (review coverage + depth).
    - **Rework** multiplicatively degrades quality.  beta controls how
      strongly rework erodes the quality score:

      - beta = 0  ->  rework is ignored
      - beta = 1  ->  maximum rework halves quality to zero

    - **Negative responsiveness** ``(1 - Responsiveness)`` is an additive
      penalty.  When responsiveness is low, this term becomes large.
      gamma controls the penalty magnitude:

      - gamma = 0  ->  responsiveness is ignored
      - higher gamma  ->  slow response times hurt more

    Score range: ``[-gamma, 1.0]``.  Negative values indicate days where
    responsiveness penalties dominate any quality gained.

    Parameters
    ----------
    df_raw : pd.DataFrame
        Raw event-level data with columns ``type``, ``payload``, ``date``.
    quality_weights : dict, optional
        Override quality sub-component weights.
    rework_weights : dict, optional
        Override rework sub-component weights.
    responsiveness_weights : dict, optional
        Override responsiveness sub-component weights.
    beta : float
        Rework penalty coefficient.  Must be in ``[0, 1]``.  Default 0.5.
    gamma : float
        Negative-responsiveness penalty coefficient.  Must be ``>= 0``.
        Default 0.3.
    classification_percentile : float
        Percentile threshold for the binary ``performance_class`` label.

    Returns
    -------
    pd.DataFrame
        Columns: ``date``, ``quality``, ``rework_rate``, ``responsiveness``,
        ``negative_responsiveness``, ``team_performance_score``,
        ``performance_class``.
    """
    if not 0 <= beta <= 1:
        raise ValueError(f"beta must be in [0, 1], got {beta}")
    if gamma < 0:
        raise ValueError(f"gamma must be >= 0, got {gamma}")

    # 1. Extract row-level signals from payload
    df_signals = extract_daily_performance_signals(df_raw)

    # 2. Compute raw sub-scores
    quality_raw = compute_daily_quality(df_signals, quality_weights)
    rework_raw = compute_daily_rework_rate(df_signals, rework_weights)
    responsiveness_raw = compute_daily_responsiveness(
        df_signals, responsiveness_weights
    )

    # 3. Normalise each dimension to [0, 1]
    quality_norm = _minmax_normalise(quality_raw)
    rework_norm = _minmax_normalise(rework_raw)
    responsiveness_norm = _minmax_normalise(responsiveness_raw)

    # 4. Negative responsiveness: inverted so low responsiveness -> high penalty
    negative_responsiveness = 1.0 - responsiveness_norm

    # 5. Apply v2 formula:
    #    target = Quality * (1 - beta * Rework_rate) - gamma * (1 - Responsiveness)
    tps = (
        quality_norm * (1.0 - beta * rework_norm)
        - gamma * negative_responsiveness
    )

    # 6. Assemble result DataFrame
    result = pd.DataFrame(
        {
            "quality": quality_norm.round(4),
            "rework_rate": rework_norm.round(4),
            "responsiveness": responsiveness_norm.round(4),
            "negative_responsiveness": negative_responsiveness.round(4),
            "team_performance_score": tps.round(4),
        }
    )
    result.index.name = "date"
    result = result.reset_index()

    # 7. Binary classification label
    threshold = np.percentile(
        result["team_performance_score"], classification_percentile
    )
    result["performance_class"] = (
        result["team_performance_score"] >= threshold
    ).astype(int)

    return result


# ---------------------------------------------------------------------------
# Step 2c: Backlog pressure (v3-specific)
# ---------------------------------------------------------------------------


def compute_daily_backlog_pressure(df_signals: pd.DataFrame) -> pd.Series:
    """Compute daily backlog pressure (un-normalised).

    Backlog pressure captures whether the team is falling behind on
    incoming work.  It is defined as the proportion of newly opened items
    that remain unresolved on the same day::

        backlog_pressure = max(0, items_opened - items_closed)
                         / max(items_opened, 1)

    Key properties:

    - **Zero-activity days produce 0** — no items opened means nothing
      to respond to, so the pressure is neutral.  This avoids the
      cold-start penalty that ``1 - Responsiveness`` introduces.
    - **Range [0, 1]** before normalisation, making downstream min-max
      normalisation more robust.

    Parameters
    ----------
    df_signals : pd.DataFrame
        Output of :func:`extract_daily_performance_signals`.

    Returns
    -------
    pd.Series
        Indexed by ``date`` with raw backlog pressure values in ``[0, 1]``.
    """
    daily = df_signals.groupby("date").agg(
        pr_opened=("pr_opened", "sum"),
        pr_closed=("pr_closed", "sum"),
        issue_opened=("issue_opened", "sum"),
        issue_closed=("issue_closed", "sum"),
    )
    items_opened = daily["pr_opened"] + daily["issue_opened"]
    items_closed = daily["pr_closed"] + daily["issue_closed"]

    numerator = np.maximum(0, items_opened - items_closed)
    denominator = np.maximum(items_opened, 1)

    return numerator / denominator


# ---------------------------------------------------------------------------
# Step 3c: Orchestrator v3
# ---------------------------------------------------------------------------


def build_team_performance_score_v3(
    df_raw: pd.DataFrame,
    *,
    quality_weights: dict[str, float] | None = None,
    rework_weights: dict[str, float] | None = None,
    beta: float = _DEFAULT_BETA,
    gamma: float = _DEFAULT_GAMMA,
    classification_percentile: float = 50.0,
) -> pd.DataFrame:
    """Build composite Team Performance Score (v3 formula).

    Replaces v2's ``negative responsiveness`` with **backlog pressure**,
    which measures whether the team is falling behind on incoming work::

        target = Quality * (1 - beta * Rework_rate)
               - gamma  * Backlog_pressure

    Improvement over v2
    ^^^^^^^^^^^^^^^^^^^^
    ``1 - Responsiveness`` penalises zero-activity days with the full
    ``-gamma`` penalty because same-day close rate is 0 when nothing is
    opened.  Backlog pressure is structurally 0 when no items are opened,
    eliminating the cold-start floor effect.

    Score range: ``[-gamma, 1.0]``.

    Parameters
    ----------
    df_raw : pd.DataFrame
        Raw event-level data with columns ``type``, ``payload``, ``date``.
    quality_weights : dict, optional
        Override quality sub-component weights.
    rework_weights : dict, optional
        Override rework sub-component weights.
    beta : float
        Rework penalty coefficient.  Must be in ``[0, 1]``.  Default 0.5.
    gamma : float
        Backlog-pressure penalty coefficient.  Must be ``>= 0``.
        Default 0.3.
    classification_percentile : float
        Percentile threshold for the binary ``performance_class`` label.

    Returns
    -------
    pd.DataFrame
        Columns: ``date``, ``quality``, ``rework_rate``,
        ``backlog_pressure``, ``team_performance_score``,
        ``performance_class``.
    """
    if not 0 <= beta <= 1:
        raise ValueError(f"beta must be in [0, 1], got {beta}")
    if gamma < 0:
        raise ValueError(f"gamma must be >= 0, got {gamma}")

    # 1. Extract row-level signals from payload
    df_signals = extract_daily_performance_signals(df_raw)

    # 2. Compute raw sub-scores
    quality_raw = compute_daily_quality(df_signals, quality_weights)
    rework_raw = compute_daily_rework_rate(df_signals, rework_weights)
    backlog_raw = compute_daily_backlog_pressure(df_signals)

    # 3. Normalise each dimension to [0, 1]
    quality_norm = _minmax_normalise(quality_raw)
    rework_norm = _minmax_normalise(rework_raw)
    backlog_norm = _minmax_normalise(backlog_raw)

    # 4. Apply v3 formula:
    #    target = Quality * (1 - beta * Rework) - gamma * Backlog_pressure
    tps = (
        quality_norm * (1.0 - beta * rework_norm)
        - gamma * backlog_norm
    )

    # 4b. Rescale composite score to [0, 1] to eliminate negative values
    tps = _minmax_normalise(tps)

    # 5. Assemble result DataFrame
    result = pd.DataFrame(
        {
            "quality": quality_norm.round(4),
            "rework_rate": rework_norm.round(4),
            "backlog_pressure": backlog_norm.round(4),
            "team_performance_score": tps.round(1),
        }
    )
    result.index.name = "date"
    result = result.reset_index()

    # 6. Binary classification label
    threshold = np.percentile(
        result["team_performance_score"], classification_percentile
    )
    result["performance_class"] = (
        result["team_performance_score"] >= threshold
    ).astype(int)

    return result


# ---------------------------------------------------------------------------
# Step 4: Leakage-Free Target Orchestrator
# ---------------------------------------------------------------------------


def _expanding_robust_normalise(
    series: pd.Series,
    *,
    clip_quantile: float = 0.95,
) -> pd.Series:
    """Scale a Series to [0, 1] using expanding quantile clipping.

    Combines two defenses:
    1. **Anti-leakage**: Only historical data up to row T is used.
    2. **Anti-outlier compression**: The upper bound is the expanding
       ``clip_quantile`` (default 95th percentile) instead of the raw
       ``max()``.  This prevents a single extreme day from squashing
       the entire distribution into near-zero values (L-shaped collapse).

    Values above the expanding clip ceiling are capped at 1.0.

    Parameters
    ----------
    series : pd.Series
        Raw, un-normalised metric indexed by date.
    clip_quantile : float
        Upper-bound percentile for the expanding window.  Default 0.95.

    Returns
    -------
    pd.Series
        Normalised values in [0, 1].
    """
    series = series.sort_index()

    s_min = series.expanding(min_periods=1).min()
    s_upper = series.expanding(min_periods=1).quantile(clip_quantile)

    range_s = s_upper - s_min

    # Neutral midpoint fallback for constant-value windows
    result = pd.Series(0.5, index=series.index)

    valid_mask = range_s > 0
    raw_norm = (series.loc[valid_mask] - s_min.loc[valid_mask]) / range_s.loc[valid_mask]

    # Cap at 1.0 so outliers beyond the clip ceiling don't exceed [0, 1]
    result.loc[valid_mask] = raw_norm.clip(upper=1.0)

    return result


def calculate_label_score(
    df_raw: pd.DataFrame,
    *,
    quality_weights: dict[str, float] | None = None,
    rework_weights: dict[str, float] | None = None,
    beta: float = _DEFAULT_BETA,
    gamma: float = _DEFAULT_GAMMA,
    classification_percentile: float = 60.0,
) -> pd.DataFrame:
    """Build composite Team Performance Score safely without future data leakage.

    This function implements the v3 formula but replaces the dangerous global
    min-max normalisation with an expanding window normalisation. This ensures
    that the target label computation at time T is completely blind to data
    at time T+1, strictly maintaining the causal arrow required for MLOps.

    Parameters
    ----------
    df_raw : pd.DataFrame
        Raw event-level data with columns ``type``, ``payload``, ``date``.
    quality_weights, rework_weights : dict, optional
        Override sub-component weights.
    beta : float
        Rework penalty coefficient. Default 0.4.
    gamma : float
        Backlog-pressure penalty coefficient. Default 0.2.
    classification_percentile : float
        Percentile threshold for the binary label. Default 60.0.

    Returns
    -------
    pd.DataFrame
        Chronologically safe performance scores.
    """
    if not 0 <= beta <= 1:
        raise ValueError(f"beta must be in [0, 1], got {beta}")
    if gamma < 0:
        raise ValueError(f"gamma must be >= 0, got {gamma}")

    # 1. Extract row-level signals from payload
    df_signals = extract_daily_performance_signals(df_raw)

    # 2. Compute raw sub-scores
    quality_raw = compute_daily_quality(df_signals, quality_weights)
    rework_raw = compute_daily_rework_rate(df_signals, rework_weights)
    backlog_raw = compute_daily_backlog_pressure(df_signals)

    # 3. Chronological normalisation to strictly prevent data leakage
    quality_norm = _expanding_robust_normalise(quality_raw)
    rework_norm = _expanding_robust_normalise(rework_raw)
    backlog_norm = _expanding_robust_normalise(backlog_raw)

    # 4. Apply v3 formula: target = Quality * (1 - beta * Rework) - gamma * Backlog
    tps = (
        quality_norm * (1.0 - beta * rework_norm)
        - gamma * backlog_norm
    )

    # 4b. Rescale composite score chronologically to [0, 1]
    tps = _expanding_robust_normalise(tps)

    # 5. Assemble result DataFrame
    result = pd.DataFrame(
        {
            "quality": quality_norm.round(4),
            "rework_rate": rework_norm.round(4),
            "backlog_pressure": backlog_norm.round(4),
            "team_performance_score": tps.round(4),
        }
    )
    result.index.name = "date"
    result = result.reset_index()

    # 6. Binary classification label (expanding percentile to prevent leakage)
    # Global percentile thresholding is also leakage! We must use an expanding quantile.
    expanding_threshold = result["team_performance_score"].expanding(min_periods=1).quantile(classification_percentile / 100.0)
    result["performance_class"] = (
        result["team_performance_score"] >= expanding_threshold
    ).astype(int)

    # 7. Add classification metrics (optional, for validation)
    # result["classification_threshold"] = expanding_threshold
    # result["classification_above_threshold"] = (result["team_performance_score"] >= expanding_threshold).astype(int)

    # 8. Re-apply rounding to the composite score to prevent the binary classification from being misleading
    result["team_performance_score"] = result["team_performance_score"].round(2)

    return result


# ---------------------------------------------------------------------------
# Step 5: Tautology Check (Feature-Target Orthogonality)
# ---------------------------------------------------------------------------

# Atomic signals that directly feed into the target label formula.
# Any current-day feature sharing these stems is a tautological leak.
_LABEL_ATOMIC_STEMS: frozenset[str] = frozenset({
    "pr_merged",
    "pr_opened",
    "pr_closed",
    "issue_opened",
    "issue_closed",
    "issue_reopened",
    "commits_pushed",
    "review_event",
    "review_comment_event",
    "review_coverage",
    "review_depth",
    "review_churn",
    "issue_reopen_rate",
    "quality",
    "rework_rate",
    "backlog_pressure",
    "team_performance_score",
    "performance_class",
})

# Suffixes that indicate a temporal lag (safe to use as features).
_SAFE_LAG_SUFFIXES: tuple[str, ...] = (
    "_lag1", "_lag3", "_lag7", "_lag14",
    "_momentum_7d_decay", "_momentum_14d_decay",
    "_rolling_mean", "_rolling_std",
)


def check_feature_target_orthogonality(
    feature_columns: list[str],
    *,
    label_stems: frozenset[str] | None = None,
    safe_suffixes: tuple[str, ...] | None = None,
) -> dict[str, list[str]]:
    """Verify that no current-day label atom leaks into the feature space.

    Scans ``feature_columns`` for any name that exactly matches or contains
    an atomic signal stem used to compute the target label.  Lagged variants
    (identified by ``safe_suffixes``) are explicitly permitted.

    Parameters
    ----------
    feature_columns : list[str]
        Column names of the training feature matrix ``X``.
    label_stems : frozenset[str], optional
        Override the default set of atomic signal stems.
    safe_suffixes : tuple[str, ...], optional
        Override the default lag/rolling suffixes that are allowed.

    Returns
    -------
    dict
        ``"leaked"``: list of tautological feature names (must be dropped).
        ``"safe_lags"``: list of lag features correctly permitted.
        ``"clean"``: list of features with no overlap concern.

    Raises
    ------
    ValueError
        If any leaked features are detected, raises with a detailed message
        listing every violation so the caller cannot silently ignore it.

    Examples
    --------
    >>> cols = ["pr_merged", "bus_factor_w7", "review_churn_lag7"]
    >>> check_feature_target_orthogonality(cols)
    ValueError: Tautological leak detected! ...
    """
    stems = label_stems or _LABEL_ATOMIC_STEMS
    suffixes = safe_suffixes or _SAFE_LAG_SUFFIXES

    leaked: list[str] = []
    safe_lags: list[str] = []
    clean: list[str] = []

    for col in feature_columns:
        col_lower = col.lower()

        # Check if this column has a safe temporal suffix
        has_safe_suffix = any(col_lower.endswith(s) for s in suffixes)

        # Check if any label stem is contained in the column name
        matches_stem = any(stem in col_lower for stem in stems)

        if matches_stem and not has_safe_suffix:
            leaked.append(col)
        elif matches_stem and has_safe_suffix:
            safe_lags.append(col)
        else:
            clean.append(col)

    result = {
        "leaked": leaked,
        "safe_lags": safe_lags,
        "clean": clean,
    }

    if leaked:
        msg = (
            f"Tautological leak detected! {len(leaked)} feature(s) share "
            f"atomic signals with the target label and have NO temporal lag:\n"
            + "\n".join(f"  - {c}" for c in leaked)
            + "\n\nAction required: Drop these columns from X, or replace "
            "them with their lagged variants (e.g., _lag7)."
        )
        logger.error(msg)
        raise ValueError(msg)

    logger.info(
        "Orthogonality check passed: %d clean, %d safe lags, 0 leaked.",
        len(clean),
        len(safe_lags),
    )

    return result


# ---------------------------------------------------------------------------
# Step 5b: Statistical Orthogonality (Second Defense Layer)
# ---------------------------------------------------------------------------


def check_statistical_orthogonality(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    correlation_threshold: float = 0.95,
) -> dict[str, list[str] | pd.Series]:
    """Statistical tautology check via Pearson correlation.

    Computes ``|corr(X_i, Y)|`` for every feature.  Any feature with
    absolute correlation above ``correlation_threshold`` is flagged as
    a potential same-source leak that string matching may have missed
    (e.g., a renamed column that is algebraically identical to Y).

    This is the **second defense layer**, complementing the lexical
    check in :func:`check_feature_target_orthogonality`.

    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix (already preprocessed).
    y : pd.Series
        Target variable (``team_performance_score``).
    correlation_threshold : float
        Absolute correlation ceiling.  Default 0.95.

    Returns
    -------
    dict
        ``"suspicious"``: list of feature names with ``|r| > threshold``.
        ``"correlations"``: full ``pd.Series`` of absolute correlations,
        sorted descending, for manual inspection.

    Raises
    ------
    ValueError
        If any suspicious features are detected, raises with a detailed
        message listing every violation and its correlation coefficient.

    Examples
    --------
    >>> stats = check_statistical_orthogonality(X_train_clean, y_train)
    >>> print(stats["correlations"].head(10))
    """
    correlations = X.corrwith(y).abs().sort_values(ascending=False)

    suspicious = correlations[correlations > correlation_threshold].index.tolist()

    result: dict[str, list[str] | pd.Series] = {
        "suspicious": suspicious,
        "correlations": correlations,
    }

    if suspicious:
        detail = "\n".join(
            f"  - {c}: |r| = {correlations[c]:.4f}" for c in suspicious
        )
        msg = (
            f"Statistical orthogonality violation! {len(suspicious)} feature(s) "
            f"have |corr(X_i, Y)| > {correlation_threshold}:\n{detail}"
            f"\n\nThese features are near-perfect linear proxies of the target "
            f"variable.  They must be dropped to prevent tautological prediction."
        )
        logger.error(msg)
        raise ValueError(msg)

    logger.info(
        "Statistical orthogonality check passed: "
        "max |corr| = %.4f (threshold = %.2f), %d features checked.",
        float(correlations.iloc[0]) if len(correlations) > 0 else 0.0,
        correlation_threshold,
        len(correlations),
    )

    return result

