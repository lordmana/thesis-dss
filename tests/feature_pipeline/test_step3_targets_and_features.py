from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

from software_team_performance.extraction.schemas import PRE_CUTOFF_END_UTC
from software_team_performance.features_targets.cas_features import (
    compute_activity_burstiness,
    compute_comment_gini,
    compute_global_graph_metrics,
    compute_review_reciprocity,
)
from software_team_performance.features_targets.collinearity import (
    run_iteration2_collinearity_audit,
)
from software_team_performance.features_targets.config import (
    FeatureFamily,
    Step3Config,
    TpsWeights,
)
from software_team_performance.features_targets.pipeline import build_step3_panel_in_memory
from software_team_performance.features_targets.schemas import (
    CAS_FEATURES,
    Step3FeatureManifest,
)
from software_team_performance.features_targets.spine import build_biweek_forecast_spine
from software_team_performance.features_targets.targets import (
    TpsBounds,
    compute_tps_from_bounds,
    fit_tps_bounds,
)
from software_team_performance.features_targets.temporal import build_causal_temporal_features
from software_team_performance.preparation.config import SplitRole
from software_team_performance.preparation.eda import run_collinearity_audit
from software_team_performance.preparation.schemas import (
    STEP2_DAILY_METRIC_COLUMNS,
    STEP2_DAILY_PANEL_FULL_SCHEMA,
    STEP2_EVENTS_CLEANED_SCHEMA,
    Step2PrunedSchemaArtifact,
)


def _make_event_row(
    *,
    org_name: str,
    repo_name: str,
    partition_role: str,
    split_role: str,
    event_type: str,
    actor_login: str | None,
    created_at: datetime,
    bi_week_index: int,
    bi_week_id: str,
    action: str | None = None,
    number: int | None = None,
    creator_user_login: str | None = None,
    merged: bool | None = None,
    merged_at: datetime | None = None,
    closed_at: datetime | None = None,
    review_state: str | None = None,
    push_size: int | None = None,
    push_distinct_size: int | None = None,
) -> dict[str, Any]:
    d = created_at.date()
    return {
        "org_name": org_name,
        "repo_name": repo_name,
        "raw_repo_name": repo_name,
        "partition_role": partition_role,
        "split_role": split_role,
        "event_type": event_type,
        "actor_login": actor_login,
        "created_at": created_at,
        "date": d,
        "week_start_date": d - timedelta(days=d.weekday()),
        "week_index": 0,
        "bi_week_index": bi_week_index,
        "bi_week_id": bi_week_id,
        "action": action,
        "number": number,
        "comment_id": None,
        "creator_user_login": creator_user_login,
        "author_association": None,
        "merged": merged,
        "merged_at": merged_at,
        "closed_at": closed_at,
        "merged_by": None,
        "commits": None,
        "additions": None,
        "deletions": None,
        "changed_files": None,
        "review_comments": None,
        "comments": None,
        "state": None,
        "labels": None,
        "assignee": None,
        "assignees": None,
        "review_state": review_state,
        "requested_reviewers": None,
        "push_size": push_size,
        "push_distinct_size": push_distinct_size,
        "ref": None,
        "ref_type": None,
        "release_tag_name": None,
        "member_login": None,
        "title": None,
        "body": None,
        "commit_id": None,
        "original_commit_id": None,
        "head_sha": None,
        "path": None,
        "head_ref": None,
        "base_ref": None,
        "maintainer_can_modify": None,
        "requested_teams": None,
        "locked": None,
    }


def _make_daily_span(
    *,
    org_name: str,
    repo_name: str,
    partition_role: str,
    split_role: str,
    start_date: date,
    n_biweeks: int,
    start_biweek_index: int = 0,
    metric_overrides: dict[date, dict[str, int | float]] | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    overrides = metric_overrides or {}
    for bw_offset in range(n_biweeks):
        bw_start = start_date + timedelta(days=bw_offset * 14)
        bw_idx = -1 if split_role == SplitRole.EXTERNAL_OOS_LOOKBACK.value else start_biweek_index + bw_offset
        bw_id = f"{split_role}:{bw_start.isoformat()}"
        for day_offset in range(14):
            d = bw_start + timedelta(days=day_offset)
            row: dict[str, Any] = {
                "org_name": org_name,
                "repo_name": repo_name,
                "date": d,
                "partition_role": partition_role,
                "split_role": split_role,
                "week_start_date": d - timedelta(days=d.weekday()),
                "week_index": (bw_offset * 2) + (day_offset // 7),
                "bi_week_index": bw_idx,
                "bi_week_id": bw_id,
            }
            day_seed = (bw_offset * 14) + day_offset + 1
            for col in STEP2_DAILY_METRIC_COLUMNS:
                if col in ("avg_body_len", "avg_additions_per_pr", "avg_changed_files_per_pr"):
                    row[col] = float(day_seed)
                else:
                    row[col] = int((day_seed + len(col)) % 17 + 1)
            for k, v in overrides.get(d, {}).items():
                row[k] = v
            rows.append(row)
    return rows


def _make_pruned_schema(base_cols: tuple[str, ...]) -> Step2PrunedSchemaArtifact:
    return Step2PrunedSchemaArtifact(
        train_split_role=SplitRole.CORE_TRAIN_VAL.value,
        max_null_rate=0.95,
        min_nonzero_rate=0.01,
        near_duplicate_abs_rho=0.99,
        key_columns=[
            "org_name",
            "repo_name",
            "date",
            "partition_role",
            "split_role",
            "week_start_date",
            "week_index",
            "bi_week_index",
            "bi_week_id",
        ],
        kept_metric_columns=list(base_cols),
        dropped_metric_columns=[],
        kept_all_columns=[
            "org_name",
            "repo_name",
            "date",
            "partition_role",
            "split_role",
            "week_start_date",
            "week_index",
            "bi_week_index",
            "bi_week_id",
            *base_cols,
        ],
        train_diagnostics=[],
    )


def _build_synthetic_ecosystem(
    *,
    constant_pr_per_day: int = 2,
    future_spike_count: int = 0,
    future_merged_at_override: datetime | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame, Step3Config, Step2PrunedSchemaArtifact]:
    base_cols = ("total_events_cnt", "pr_merged_cnt", "issue_opened_cnt")
    cfg = Step3Config(
        project_root=Path("."),
        temporal_base_columns=base_cols,
        collinearity_abs_rho=0.90,
        max_workers=1,
    )
    pruned = _make_pruned_schema(base_cols)

    daily_rows: list[dict[str, Any]] = []
    daily_rows.extend(
        _make_daily_span(
            org_name="CoreOrg",
            repo_name="CoreOrg/alpha",
            partition_role="core",
            split_role=SplitRole.CORE_TRAIN_VAL.value,
            start_date=date(2024, 11, 20),
            n_biweeks=3,
        )
    )
    daily_rows.extend(
        _make_daily_span(
            org_name="CoreOrg",
            repo_name="CoreOrg/alpha",
            partition_role="core",
            split_role=SplitRole.CORE_INTERNAL_TEST.value,
            start_date=date(2025, 1, 1),
            n_biweeks=2,
        )
    )
    daily_rows.extend(
        _make_daily_span(
            org_name="CoreOrg",
            repo_name="CoreOrg/beta",
            partition_role="core",
            split_role=SplitRole.CORE_TRAIN_VAL.value,
            start_date=date(2024, 11, 13),
            n_biweeks=3,
            metric_overrides={
                d: {"total_events_cnt": 100 + idx, "pr_merged_cnt": 5 + (idx % 3), "issue_opened_cnt": 10 + (idx % 4)}
                for idx, d in enumerate([date(2024, 11, 13) + timedelta(days=i) for i in range(42)])
            },
        )
    )
    daily_rows.extend(
        _make_daily_span(
            org_name="OosOrg",
            repo_name="OosOrg/gamma",
            partition_role="external_oos",
            split_role=SplitRole.EXTERNAL_OOS_LOOKBACK.value,
            start_date=date(2024, 12, 18),
            n_biweeks=1,
        )
    )
    daily_rows.extend(
        _make_daily_span(
            org_name="OosOrg",
            repo_name="OosOrg/gamma",
            partition_role="external_oos",
            split_role=SplitRole.EXTERNAL_OOS_TEST.value,
            start_date=date(2025, 1, 1),
            n_biweeks=2,
        )
    )
    daily_df = pl.DataFrame(daily_rows, schema=STEP2_DAILY_PANEL_FULL_SCHEMA)

    events: list[dict[str, Any]] = []
    pr_num = 1
    for day_offset in range(42):
        d = date(2024, 11, 20) + timedelta(days=day_offset)
        bw_idx = day_offset // 14
        bw_start = date(2024, 11, 20) + timedelta(days=bw_idx * 14)
        bw_id = f"{SplitRole.CORE_TRAIN_VAL.value}:{bw_start.isoformat()}"
        actor = f"dev_{day_offset % 5}"
        for k in range(constant_pr_per_day):
            events.append(
                _make_event_row(
                    org_name="CoreOrg",
                    repo_name="CoreOrg/alpha",
                    partition_role="core",
                    split_role=SplitRole.CORE_TRAIN_VAL.value,
                    event_type="PullRequestEvent",
                    actor_login=actor,
                    created_at=datetime(d.year, d.month, d.day, 10, k, 0, tzinfo=UTC),
                    bi_week_index=bw_idx,
                    bi_week_id=bw_id,
                    action="closed",
                    number=pr_num,
                    creator_user_login=actor,
                    merged=True,
                    merged_at=future_merged_at_override,
                    closed_at=future_merged_at_override,
                )
            )
            pr_num += 1
        events.append(
            _make_event_row(
                org_name="CoreOrg",
                repo_name="CoreOrg/alpha",
                partition_role="core",
                split_role=SplitRole.CORE_TRAIN_VAL.value,
                event_type="PushEvent",
                actor_login=actor,
                created_at=datetime(d.year, d.month, d.day, 12, 0, 0, tzinfo=UTC),
                bi_week_index=bw_idx,
                bi_week_id=bw_id,
                push_size=3 + (day_offset % 3),
                push_distinct_size=2 + (day_offset % 2),
            )
        )
        events.append(
            _make_event_row(
                org_name="CoreOrg",
                repo_name="CoreOrg/alpha",
                partition_role="core",
                split_role=SplitRole.CORE_TRAIN_VAL.value,
                event_type="IssuesEvent",
                actor_login=f"issue_dev_{day_offset % 4}",
                created_at=datetime(d.year, d.month, d.day, 14, 0, 0, tzinfo=UTC),
                bi_week_index=bw_idx,
                bi_week_id=bw_id,
                action="reopened" if day_offset in (1, 15) else ("closed" if day_offset % 2 == 0 else "opened"),
                number=10000 + day_offset,
            )
        )
        events.append(
            _make_event_row(
                org_name="CoreOrg",
                repo_name="CoreOrg/alpha",
                partition_role="core",
                split_role=SplitRole.CORE_TRAIN_VAL.value,
                event_type="PullRequestReviewEvent",
                actor_login=f"rev_{(day_offset + 1) % 5}",
                created_at=datetime(d.year, d.month, d.day, 16, 0, 0, tzinfo=UTC),
                bi_week_index=bw_idx,
                bi_week_id=bw_id,
                action="created",
                number=max(1, pr_num - 1),
                creator_user_login=actor,
                review_state="changes_requested" if day_offset % 5 == 0 else "approved",
            )
        )

    for spike_i in range(future_spike_count):
        events.append(
            _make_event_row(
                org_name="CoreOrg",
                repo_name="CoreOrg/alpha",
                partition_role="core",
                split_role=SplitRole.CORE_TRAIN_VAL.value,
                event_type="PullRequestEvent",
                actor_login=f"future_actor_{spike_i}",
                created_at=datetime(2024, 12, 18, 8, 0, spike_i % 60, tzinfo=UTC),
                bi_week_index=2,
                bi_week_id=f"{SplitRole.CORE_TRAIN_VAL.value}:2024-12-18",
                action="opened",
                number=900000 + spike_i,
                creator_user_login=f"future_actor_{spike_i}",
            )
        )
        events.append(
            _make_event_row(
                org_name="CoreOrg",
                repo_name="CoreOrg/alpha",
                partition_role="core",
                split_role=SplitRole.CORE_TRAIN_VAL.value,
                event_type="IssueCommentEvent",
                actor_login=f"future_commenter_{spike_i % 7}",
                created_at=datetime(2024, 12, 20, 9, 0, spike_i % 60, tzinfo=UTC),
                bi_week_index=2,
                bi_week_id=f"{SplitRole.CORE_TRAIN_VAL.value}:2024-12-18",
                action="created",
                number=900000 + spike_i,
                creator_user_login=f"future_commenter_{spike_i % 7}",
            )
        )

    for day_offset in range(42):
        d = date(2024, 11, 13) + timedelta(days=day_offset)
        bw_idx = day_offset // 14
        bw_start = date(2024, 11, 13) + timedelta(days=bw_idx * 14)
        bw_id = f"{SplitRole.CORE_TRAIN_VAL.value}:{bw_start.isoformat()}"
        events.append(
            _make_event_row(
                org_name="CoreOrg",
                repo_name="CoreOrg/beta",
                partition_role="core",
                split_role=SplitRole.CORE_TRAIN_VAL.value,
                event_type="PullRequestEvent",
                actor_login=f"beta_dev_{day_offset % 6}",
                created_at=datetime(d.year, d.month, d.day, 11, 0, 0, tzinfo=UTC),
                bi_week_index=bw_idx,
                bi_week_id=bw_id,
                action="opened" if day_offset % 2 == 0 else "closed",
                number=5000 + (day_offset // 2),
                merged=(day_offset % 2 == 1),
            )
        )
        events.append(
            _make_event_row(
                org_name="CoreOrg",
                repo_name="CoreOrg/beta",
                partition_role="core",
                split_role=SplitRole.CORE_TRAIN_VAL.value,
                event_type="PullRequestReviewEvent",
                actor_login=f"beta_rev_{(day_offset + 2) % 6}",
                created_at=datetime(d.year, d.month, d.day, 13, 0, 0, tzinfo=UTC),
                bi_week_index=bw_idx,
                bi_week_id=bw_id,
                action="created",
                number=5000 + (day_offset // 2),
                creator_user_login=f"beta_dev_{(day_offset - 1) % 6}",
                review_state="approved",
            )
        )

    for day_offset in range(14):
        d = date(2024, 12, 18) + timedelta(days=day_offset)
        events.append(
            _make_event_row(
                org_name="OosOrg",
                repo_name="OosOrg/gamma",
                partition_role="external_oos",
                split_role=SplitRole.EXTERNAL_OOS_LOOKBACK.value,
                event_type="PullRequestEvent",
                actor_login="oos_author",
                created_at=datetime(d.year, d.month, d.day, 9, 0, 0, tzinfo=UTC),
                bi_week_index=-1,
                bi_week_id=f"{SplitRole.EXTERNAL_OOS_LOOKBACK.value}:2024-12-18",
                action="closed",
                number=700 + day_offset,
                merged=True,
            )
        )
    for day_offset in range(28):
        d = date(2025, 1, 1) + timedelta(days=day_offset)
        bw_idx = day_offset // 14
        bw_start = date(2025, 1, 1) + timedelta(days=bw_idx * 14)
        events.append(
            _make_event_row(
                org_name="OosOrg",
                repo_name="OosOrg/gamma",
                partition_role="external_oos",
                split_role=SplitRole.EXTERNAL_OOS_TEST.value,
                event_type="PullRequestEvent",
                actor_login="oos_author",
                created_at=datetime(d.year, d.month, d.day, 10, 0, 0, tzinfo=UTC),
                bi_week_index=bw_idx,
                bi_week_id=f"{SplitRole.EXTERNAL_OOS_TEST.value}:{bw_start.isoformat()}",
                action="closed",
                number=800 + day_offset,
                merged=True,
            )
        )

    events_df = pl.DataFrame(events, schema=STEP2_EVENTS_CLEANED_SCHEMA)
    return events_df, daily_df, cfg, pruned


def test_biweek_spine_alignment_external_oos_lookback_and_straddle() -> None:
    _, daily_df, _, _ = _build_synthetic_ecosystem()
    spine = build_biweek_forecast_spine(daily_df, cutoff_date=PRE_CUTOFF_END_UTC.date())

    alpha_rows = spine.filter(pl.col("repo_name") == "CoreOrg/alpha").sort("origin_date")
    assert alpha_rows.height == 4
    straddle_row = alpha_rows.filter(pl.col("origin_date") == date(2024, 12, 31))
    assert straddle_row.height == 1
    assert straddle_row["target_start_date"][0] == date(2025, 1, 1)
    assert straddle_row["target_end_date"][0] == date(2025, 1, 14)
    assert straddle_row["origin_split_role"][0] == SplitRole.CORE_TRAIN_VAL.value
    assert straddle_row["target_split_role"][0] == SplitRole.CORE_INTERNAL_TEST.value
    assert straddle_row["straddles_pre_cutoff"][0] is True

    gamma_rows = spine.filter(pl.col("repo_name") == "OosOrg/gamma").sort("origin_date")
    assert gamma_rows.height == 2
    t0 = gamma_rows.row(0, named=True)
    assert t0["origin_split_role"] == SplitRole.EXTERNAL_OOS_LOOKBACK.value
    assert t0["origin_start_date"] == date(2024, 12, 18)
    assert t0["origin_date"] == date(2024, 12, 31)
    assert t0["target_start_date"] == date(2025, 1, 1)
    assert t0["target_end_date"] == date(2025, 1, 14)
    assert t0["target_split_role"] == SplitRole.EXTERNAL_OOS_TEST.value
    assert t0["straddles_pre_cutoff"] is True
    assert gamma_rows.filter(pl.col("target_split_role") == SplitRole.CORE_TRAIN_VAL.value).height == 0

    gapped_daily = daily_df.filter(
        ~(
            (pl.col("repo_name") == "CoreOrg/beta")
            & (pl.col("bi_week_id") == f"{SplitRole.CORE_TRAIN_VAL.value}:2024-11-27")
        )
    )
    gapped_spine = build_biweek_forecast_spine(gapped_daily, cutoff_date=PRE_CUTOFF_END_UTC.date())
    assert gapped_spine.filter(pl.col("repo_name") == "CoreOrg/beta").height == 0


def test_native_target_and_naive_baseline_unit_parity() -> None:
    events_df, daily_df, cfg, pruned = _build_synthetic_ecosystem(constant_pr_per_day=3)
    panel, _, _, _ = build_step3_panel_in_memory(events_df, daily_df, config=cfg, pruned_schema=pruned)

    alpha_train_rows = panel.filter(
        (pl.col("repo_name") == "CoreOrg/alpha")
        & (pl.col("target_split_role") == SplitRole.CORE_TRAIN_VAL.value)
    )
    assert alpha_train_rows.height == 2
    for row in alpha_train_rows.to_dicts():
        assert row["target_pr_merged_next_14d"] == 42
        assert row["past_14d_daily_mean_pr_merged"] == pytest.approx(3.0)
        assert row["naive_pr_merged_14d"] == pytest.approx(42.0)


def test_pr_merged_fallback_from_pit_merged_at_in_step3_targets_and_naive() -> None:
    events_df, daily_df, cfg, pruned = _build_synthetic_ecosystem(constant_pr_per_day=1)
    repaired_events = events_df.with_columns(
        pl.when(
            (pl.col("repo_name") == "CoreOrg/alpha")
            & (pl.col("event_type") == "PullRequestEvent")
            & (pl.col("action") == "closed")
        )
        .then(pl.lit(False))
        .otherwise(pl.col("merged"))
        .alias("merged"),
        pl.when(
            (pl.col("repo_name") == "CoreOrg/alpha")
            & (pl.col("event_type") == "PullRequestEvent")
            & (pl.col("action") == "closed")
            & (pl.col("date") == date(2024, 11, 20))
        )
        .then(pl.lit(datetime(1970, 1, 1, 0, 0, tzinfo=UTC)))
        .when(
            (pl.col("repo_name") == "CoreOrg/alpha")
            & (pl.col("event_type") == "PullRequestEvent")
            & (pl.col("action") == "closed")
            & (pl.col("date") == date(2024, 12, 5))
        )
        .then(pl.lit(datetime(2024, 12, 20, 0, 0, tzinfo=UTC)))
        .when(
            (pl.col("repo_name") == "CoreOrg/alpha")
            & (pl.col("event_type") == "PullRequestEvent")
            & (pl.col("action") == "closed")
        )
        .then(pl.col("created_at"))
        .otherwise(pl.col("merged_at"))
        .alias("merged_at"),
    )
    panel, _, _, _ = build_step3_panel_in_memory(repaired_events, daily_df, config=cfg, pruned_schema=pruned)
    first_alpha = (
        panel.filter(
            (pl.col("repo_name") == "CoreOrg/alpha")
            & (pl.col("target_split_role") == SplitRole.CORE_TRAIN_VAL.value)
        )
        .sort("origin_date")
        .row(0, named=True)
    )
    assert first_alpha["naive_pr_merged_14d"] == pytest.approx(13.0)
    assert first_alpha["target_pr_merged_next_14d"] == 13


def test_tps_formula_bounds_clipping_and_no_global_label_leakage() -> None:
    events_df, daily_df, cfg, pruned = _build_synthetic_ecosystem(constant_pr_per_day=2)
    panel, _, _, _ = build_step3_panel_in_memory(events_df, daily_df, config=cfg, pruned_schema=pruned)

    for forbidden in ("tps", "target_tps", "tps_v", "tps_q", "tps_r"):
        assert forbidden not in panel.columns

    train_df = panel.filter(
        (pl.col("target_split_role") == SplitRole.CORE_TRAIN_VAL.value)
        & (~pl.col("straddles_pre_cutoff"))
    )
    bounds = fit_tps_bounds(train_df)
    scored_train = compute_tps_from_bounds(train_df, bounds, weights=TpsWeights())
    assert (scored_train["tps_r"] >= 0.0).all()
    assert (scored_train["tps_r"] <= 1.0).all()
    discount = 1.0 - 0.4 * scored_train["tps_r"]
    assert (discount >= 0.6 - 1e-12).all()
    assert (discount <= 1.0 + 1e-12).all()

    out_of_range = pl.DataFrame(
        {
            "target_raw_closed_issues": [-10.0, 1e9, 0.0],
            "target_raw_commits": [-5.0, 1e9, 0.0],
            "target_raw_review_coverage": [-0.5, 2.5, 0.0],
            "target_raw_review_depth": [-1.0, 999.0, 0.0],
            "target_raw_review_rejection": [-0.2, 2.0, 0.0],
            "target_raw_issue_reopen": [-0.1, 2.0, 0.0],
        }
    )
    clipped = compute_tps_from_bounds(out_of_range, bounds)
    assert clipped["tps_v"].to_list()[0] == pytest.approx(0.0)
    assert clipped["tps_v"].to_list()[1] == pytest.approx(1.0)
    assert clipped["tps_q"].to_list()[1] == pytest.approx(1.0)
    assert clipped["tps_r"].to_list()[1] == pytest.approx(1.0)
    assert clipped["tps"].to_list()[1] == pytest.approx(0.8)

    zero_var_bounds = TpsBounds(
        mins={k: 5.0 for k in bounds.mins},
        maxs={k: 5.0 for k in bounds.maxs},
    )
    zero_var_scored = compute_tps_from_bounds(out_of_range, zero_var_bounds)
    for col in ("tps_v", "tps_q", "tps_r", "tps"):
        arr = zero_var_scored[col].to_numpy()
        assert np.isfinite(arr).all()
        assert np.all(arr == 0.0)

    with pytest.raises(AssertionError):
        fit_tps_bounds(panel)


def test_cas_graph_array_math_and_causal_temporal_windows() -> None:
    star_nodes = ["hub", "a", "b", "c", "d"]
    star_threads = [("hub", "a"), ("hub", "b"), ("hub", "c"), ("hub", "d")]
    star_density, star_cent, star_betw = compute_global_graph_metrics(star_nodes, star_threads)
    assert star_density == pytest.approx(0.4)
    assert star_cent == pytest.approx(1.0)
    assert star_betw == pytest.approx(1.0)

    k4_nodes = ["u1", "u2", "u3", "u4"]
    k4_threads = [tuple(k4_nodes)]
    k4_density, k4_cent, k4_betw = compute_global_graph_metrics(k4_nodes, k4_threads)
    assert k4_density == pytest.approx(1.0)
    assert k4_cent == pytest.approx(0.0)
    assert k4_betw == pytest.approx(0.0)

    assert compute_comment_gini([4, 4, 4, 4]) == pytest.approx(0.0)
    assert compute_comment_gini([5]) == pytest.approx(0.0)

    periodic_us = [i * 3_600_000_000 for i in range(6)]
    assert compute_activity_burstiness(periodic_us) == pytest.approx(-1.0)
    assert compute_activity_burstiness([0, 10]) == pytest.approx(0.0)

    assert compute_review_reciprocity([("a", "b"), ("b", "a")]) == pytest.approx(1.0)
    assert compute_review_reciprocity([]) == pytest.approx(0.0)

    base_events: list[dict[str, Any]] = []
    start_d = date(2024, 1, 1)
    daily_rows: list[dict[str, Any]] = []
    for bw_idx in range(4):
        bw_start = start_d + timedelta(days=bw_idx * 14)
        bw_id = f"{SplitRole.CORE_TRAIN_VAL.value}:{bw_start.isoformat()}"
        for day_off in range(14):
            d = bw_start + timedelta(days=day_off)
            if bw_idx == 2 and day_off == 0:
                pass
            day_row: dict[str, Any] = {
                "org_name": "OrgA",
                "repo_name": "OrgA/repo",
                "date": d,
                "partition_role": "core",
                "split_role": SplitRole.CORE_TRAIN_VAL.value,
                "week_start_date": d - timedelta(days=d.weekday()),
                "week_index": (bw_idx * 2) + (day_off // 7),
                "bi_week_index": bw_idx,
                "bi_week_id": bw_id,
            }
            for col in STEP2_DAILY_METRIC_COLUMNS:
                day_row[col] = 0.0 if col in ("avg_body_len", "avg_additions_per_pr", "avg_changed_files_per_pr") else (bw_idx * 14 + day_off + 1)
            daily_rows.append(day_row)

    base_events.append(
        _make_event_row(
            org_name="OrgA",
            repo_name="OrgA/repo",
            partition_role="core",
            split_role=SplitRole.CORE_TRAIN_VAL.value,
            event_type="PullRequestEvent",
            actor_login="cohort_dev",
            created_at=datetime(2024, 1, 20, 10, 0, 0, tzinfo=UTC),
            bi_week_index=1,
            bi_week_id=f"{SplitRole.CORE_TRAIN_VAL.value}:2024-01-15",
            action="opened",
            number=101,
            creator_user_login="cohort_dev",
        )
    )
    base_events.append(
        _make_event_row(
            org_name="OrgA",
            repo_name="OrgA/repo",
            partition_role="core",
            split_role=SplitRole.CORE_TRAIN_VAL.value,
            event_type="IssueCommentEvent",
            actor_login="new_dev_1",
            created_at=datetime(2024, 1, 29, 10, 0, 0, tzinfo=UTC),
            bi_week_index=2,
            bi_week_id=f"{SplitRole.CORE_TRAIN_VAL.value}:2024-01-29",
            action="created",
            number=101,
            creator_user_login="new_dev_1",
        )
    )
    base_events.append(
        _make_event_row(
            org_name="OrgA",
            repo_name="OrgA/repo",
            partition_role="core",
            split_role=SplitRole.CORE_TRAIN_VAL.value,
            event_type="PullRequestReviewEvent",
            actor_login="cohort_dev",
            created_at=datetime(2024, 1, 30, 10, 0, 0, tzinfo=UTC),
            bi_week_index=2,
            bi_week_id=f"{SplitRole.CORE_TRAIN_VAL.value}:2024-01-29",
            action="created",
            number=102,
            creator_user_login="new_dev_1",
            review_state="approved",
        )
    )
    base_events.append(
        _make_event_row(
            org_name="OrgA",
            repo_name="OrgA/repo",
            partition_role="core",
            split_role=SplitRole.CORE_TRAIN_VAL.value,
            event_type="PullRequestEvent",
            actor_login="new_dev_1",
            created_at=datetime(2024, 1, 30, 8, 0, 0, tzinfo=UTC),
            bi_week_index=2,
            bi_week_id=f"{SplitRole.CORE_TRAIN_VAL.value}:2024-01-29",
            action="opened",
            number=102,
            creator_user_login="new_dev_1",
        )
    )

    events_df = pl.DataFrame(base_events, schema=STEP2_EVENTS_CLEANED_SCHEMA)
    daily_df = pl.DataFrame(daily_rows, schema=STEP2_DAILY_PANEL_FULL_SCHEMA)
    cfg = Step3Config(temporal_base_columns=("total_events_cnt",), max_workers=1)
    pruned = _make_pruned_schema(("total_events_cnt",))
    _, unpruned, _, _ = build_step3_panel_in_memory(events_df, daily_df, config=cfg, pruned_schema=pruned)

    bw2_row = unpruned.filter(pl.col("origin_date") == date(2024, 2, 11)).row(0, named=True)
    expected_mean_latency = ((9 * 24.0) + 2.0) / 2.0
    assert bw2_row["local_mean_response_latency_hrs"] == pytest.approx(expected_mean_latency)
    assert bw2_row["contextual_newcomer_retention_28d"] == pytest.approx(1.0)
    assert bw2_row["contextual_newcomer_ratio"] == pytest.approx(0.5)
    assert bw2_row["contextual_backlog_pressure"] == pytest.approx(1.0)
    assert bw2_row["temporal_total_events_cnt_lag_3d"] == pytest.approx(39.0)
    assert bw2_row["temporal_total_events_cnt_lag_7d"] == pytest.approx(35.0)
    assert bw2_row["temporal_total_events_cnt_lag_10d"] == pytest.approx(32.0)
    assert bw2_row["temporal_total_events_cnt_roll_mean_7d"] == pytest.approx(39.0)
    assert bw2_row["temporal_total_events_cnt_roll_std_7d"] == pytest.approx(float(np.std(np.arange(36, 43), ddof=1)))
    assert bw2_row["temporal_total_events_cnt_roll_mean_14d"] == pytest.approx(35.5)
    assert bw2_row["temporal_total_events_cnt_roll_std_14d"] == pytest.approx(float(np.std(np.arange(29, 43), ddof=1)))


def test_strict_causal_mutation_invariance_tau_le_t() -> None:
    events_base, daily_df, cfg, pruned = _build_synthetic_ecosystem(
        constant_pr_per_day=2,
        future_spike_count=0,
        future_merged_at_override=None,
    )
    events_mutated, _, _, _ = _build_synthetic_ecosystem(
        constant_pr_per_day=2,
        future_spike_count=50,
        future_merged_at_override=datetime(2025, 2, 1, 0, 0, 0, tzinfo=UTC),
    )

    _, unpruned_base, _, _ = build_step3_panel_in_memory(events_base, daily_df, config=cfg, pruned_schema=pruned)
    _, unpruned_mut, _, _ = build_step3_panel_in_memory(events_mutated, daily_df, config=cfg, pruned_schema=pruned)

    origin_date_t = date(2024, 12, 17)
    row_base = unpruned_base.filter(
        (pl.col("repo_name") == "CoreOrg/alpha") & (pl.col("origin_date") == origin_date_t)
    ).row(0, named=True)
    row_mut = unpruned_mut.filter(
        (pl.col("repo_name") == "CoreOrg/alpha") & (pl.col("origin_date") == origin_date_t)
    ).row(0, named=True)

    check_cols = [
        "naive_pr_merged_14d",
        "past_14d_daily_mean_pr_merged",
        *[c for c in unpruned_base.columns if c.startswith("past_14d_raw_")],
        *CAS_FEATURES,
        *[c for c in unpruned_base.columns if c.startswith("temporal_")],
    ]
    for col in check_cols:
        v_base = row_base[col]
        v_mut = row_mut[col]
        if v_base is None:
            assert v_mut is None
        else:
            assert float(v_mut) == pytest.approx(float(v_base), abs=0.0, rel=0.0)


def test_iteration2_train_only_collinearity_audit_isolation() -> None:
    rng = np.random.default_rng(1984)
    n_train = 80
    n_test = 40
    train_x = rng.normal(0.0, 1.0, size=n_train)
    train_z = rng.normal(0.0, 1.0, size=n_train)

    test_x = rng.normal(0.0, 1.0, size=n_test)
    test_z_clean = rng.normal(0.0, 1.0, size=n_test)
    test_z_collinear = test_x * 2.0

    def _make_df(test_z_vals: np.ndarray) -> pl.DataFrame:
        train_dates = [date(2024, 1, 1) + timedelta(days=i) for i in range(n_train)]
        test_dates = [date(2025, 1, 1) + timedelta(days=i) for i in range(n_test)]
        return pl.DataFrame(
            {
                "target_split_role": [SplitRole.CORE_TRAIN_VAL.value] * n_train
                + [SplitRole.CORE_INTERNAL_TEST.value] * n_test,
                "target_end_date": train_dates + test_dates,
                "straddles_pre_cutoff": [False] * (n_train + n_test),
                "local_signal": np.concatenate([train_x, test_x]),
                "temporal_signal_copy": np.concatenate([train_x * 3.0 + 1.0, test_x * 3.0 + 1.0]),
                "contextual_independent": np.concatenate([train_z, test_z_vals]),
            }
        )

    fams = {
        "local_signal": FeatureFamily.LOCAL,
        "temporal_signal_copy": FeatureFamily.TEMPORAL,
        "contextual_independent": FeatureFamily.CONTEXTUAL,
    }
    cols = list(fams.keys())

    res1, kept1, dropped1, clusters1, n1 = run_iteration2_collinearity_audit(
        _make_df(test_z_clean),
        cols,
        fams,
        cutoff_date=PRE_CUTOFF_END_UTC.date(),
        threshold=0.90,
    )
    res2, kept2, dropped2, clusters2, n2 = run_iteration2_collinearity_audit(
        _make_df(test_z_collinear),
        cols,
        fams,
        cutoff_date=PRE_CUTOFF_END_UTC.date(),
        threshold=0.90,
    )

    assert n1 == n_train
    assert n2 == n_train
    assert kept1 == kept2 == ("local_signal", "contextual_independent")
    assert dropped1 == dropped2 == ("temporal_signal_copy",)
    assert clusters1 == clusters2
    assert np.allclose(res1.correlation_matrix, res2.correlation_matrix)

    events_df, daily_df, cfg, pruned = _build_synthetic_ecosystem()
    _, _, manifest_a, _ = build_step3_panel_in_memory(events_df, daily_df, config=cfg, pruned_schema=pruned)
    mutated_daily = daily_df.with_columns(
        pl.when(pl.col("split_role") != SplitRole.CORE_TRAIN_VAL.value)
        .then(pl.col("total_events_cnt") * 999)
        .otherwise(pl.col("total_events_cnt"))
        .alias("total_events_cnt")
    )
    _, _, manifest_b, _ = build_step3_panel_in_memory(events_df, mutated_daily, config=cfg, pruned_schema=pruned)
    assert isinstance(manifest_a, Step3FeatureManifest)
    assert manifest_a.retained_features == manifest_b.retained_features
    assert manifest_a.dropped_features == manifest_b.dropped_features

    with pytest.raises(AssertionError):
        run_collinearity_audit(
            _make_df(test_z_collinear),
            cols,
            split_col="target_split_role",
            date_col="target_end_date",
        )
