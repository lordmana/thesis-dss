from __future__ import annotations

import ast
import io
import json
import math
import tokenize
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from software_team_performance.extraction.bot_filtering import (
    filter_bot_events,
    is_contributor_bot,
)
from software_team_performance.extraction.consolidation import assert_exact_polars_schema
from software_team_performance.extraction.schemas import (
    STEP1_EVENTS_PARQUET_SCHEMA,
    STEP1_MANIFEST_SCHEMA,
    STEP1_POPULARITY_PARQUET_SCHEMA,
)
from software_team_performance.preparation import (
    RawPruningThresholds,
    STEP2_DAILY_PANEL_FULL_SCHEMA,
    STEP2_EVENTS_CLEANED_SCHEMA,
    SplitRole,
    Step2Config,
    align_step2_events_schema,
    anonymise_contributor_frame,
    apply_pruned_raw_schema,
    assign_split_role,
    audit_and_filter_contributor_overlap,
    build_point_in_time_daily_panel,
    compute_overlap_metrics,
    enforce_step2_types_and_pit_timestamps,
    enforce_train_only_fence,
    filter_popularity_events,
    fit_raw_pruning_schema,
    run_collinearity_audit,
    run_step2_pipeline,
    sha256_hex,
    trim_odd_weeks_and_assign_biweeks,
)


def _make_event_row(
    *,
    org_name: str = "org_a",
    repo_name: str = "org_a/repo_1",
    partition_role: str = "core",
    event_type: str = "PushEvent",
    actor_login: str = "alice",
    created_at: datetime = datetime(2024, 6, 3, 12, 0, 0, tzinfo=UTC),
    action: str = "none",
    number: int = 0,
    comment_id: int = 0,
    creator_user_login: str = "",
    merged: bool = False,
    merged_at: datetime | None = None,
    closed_at: datetime | None = None,
    merged_by: str = "",
    commits: int = 0,
    additions: int = 0,
    deletions: int = 0,
    changed_files: int = 0,
    assignee: str = "",
    assignees: str = "",
    requested_reviewers: str = "",
    member_login: str = "",
    push_size: int = 1,
    push_distinct_size: int = 1,
) -> dict[str, object]:
    return {
        "org_name": org_name,
        "repo_name": repo_name,
        "raw_repo_name": repo_name,
        "partition_role": partition_role,
        "event_type": event_type,
        "actor_login": actor_login,
        "created_at": created_at,
        "date": created_at.date(),
        "action": action,
        "number": number,
        "comment_id": comment_id,
        "creator_user_login": creator_user_login,
        "author_association": "NONE",
        "merged": merged,
        "merged_at": merged_at,
        "closed_at": closed_at,
        "merged_by": merged_by,
        "commits": commits,
        "additions": additions,
        "deletions": deletions,
        "changed_files": changed_files,
        "review_comments": 0,
        "comments": 0,
        "state": "none",
        "labels": "",
        "assignee": assignee,
        "assignees": assignees,
        "review_state": "none",
        "requested_reviewers": requested_reviewers,
        "push_size": push_size,
        "push_distinct_size": push_distinct_size,
        "ref": "refs/heads/main",
        "ref_type": "branch",
        "release_tag_name": "",
        "member_login": member_login,
        "title": "",
        "body": "",
        "commit_id": "",
        "original_commit_id": "",
        "head_sha": "",
        "path": "",
        "head_ref": "",
        "base_ref": "",
        "maintainer_can_modify": False,
        "requested_teams": "",
        "locked": False,
    }


def _build_step1_df(rows: list[dict[str, object]]) -> pl.DataFrame:
    df = pl.DataFrame(rows)
    return df.select([pl.col(c).cast(dt) for c, dt in STEP1_EVENTS_PARQUET_SCHEMA.items()])


def test_sorting_and_odd_week_drop() -> None:
    monday_start = date(2025, 1, 6)
    records: list[dict[str, object]] = []
    specs = [
        ("org_b", "org_b/repo_39w", 39, monday_start),
        ("org_a", "org_a/repo_38w", 38, monday_start),
        ("org_a", "org_a/repo_265w", 265, date(2020, 9, 7)),
        ("org_c", "org_c/repo_264w", 264, date(2020, 9, 7)),
    ]
    for org_name, repo_name, n_weeks, start_d in specs:
        for day_offset in range(n_weeks * 7):
            d = start_d + timedelta(days=day_offset)
            records.append(
                {
                    "org_name": org_name,
                    "repo_name": repo_name,
                    "date": d,
                    "split_role": SplitRole.CORE_TRAIN_VAL.value
                    if n_weeks >= 200
                    else SplitRole.CORE_INTERNAL_TEST.value,
                    "val": 1,
                }
            )
    shuffled = pl.DataFrame(records).sample(fraction=1.0, shuffle=True, seed=1984)
    trimmed, stats = trim_odd_weeks_and_assign_biweeks(shuffled)

    assert stats["odd_week_trimmed_series"] == 2
    assert trimmed["org_name"].to_list() == sorted(trimmed["org_name"].to_list())
    assert (trimmed["week_start_date"].dt.weekday() == 1).all()

    summary = (
        trimmed.group_by("repo_name")
        .agg(
            pl.len().alias("days"),
            (pl.col("week_index").max() + 1).alias("weeks"),
            pl.col("bi_week_index").n_unique().alias("bi_weeks"),
        )
        .sort("repo_name")
        .to_dicts()
    )
    by_repo = {row["repo_name"]: row for row in summary}
    assert by_repo["org_b/repo_39w"]["weeks"] == 38
    assert by_repo["org_b/repo_39w"]["bi_weeks"] == 19
    assert by_repo["org_b/repo_39w"]["days"] == 38 * 7
    assert by_repo["org_a/repo_38w"]["weeks"] == 38
    assert by_repo["org_a/repo_38w"]["bi_weeks"] == 19
    assert by_repo["org_a/repo_265w"]["weeks"] == 264
    assert by_repo["org_a/repo_265w"]["bi_weeks"] == 132
    assert by_repo["org_a/repo_265w"]["days"] == 264 * 7
    assert by_repo["org_c/repo_264w"]["weeks"] == 264
    assert by_repo["org_c/repo_264w"]["bi_weeks"] == 132

    win_records = [
        {
            "org_name": "org_x",
            "repo_name": "org_x/test_span",
            "date": date(2025, 1, 1) + timedelta(days=i),
            "split_role": SplitRole.EXTERNAL_OOS_TEST.value,
        }
        for i in range(273)
    ]
    win_trimmed, _ = trim_odd_weeks_and_assign_biweeks(pl.DataFrame(win_records))
    assert win_trimmed.height == 38 * 7
    assert win_trimmed["bi_week_index"].n_unique() == 19
    assert win_trimmed["date"].max() == date(2025, 9, 23)


def test_external_oos_lookback_and_split_isolation() -> None:
    rows = [
        _make_event_row(
            org_name="core_org",
            repo_name="core_org/r1",
            partition_role="core",
            created_at=datetime(2024, 12, 10, 10, 0, tzinfo=UTC),
        ),
        _make_event_row(
            org_name="core_org",
            repo_name="core_org/r1",
            partition_role="core",
            created_at=datetime(2025, 2, 10, 10, 0, tzinfo=UTC),
        ),
        _make_event_row(
            org_name="oos_org",
            repo_name="oos_org/r2",
            partition_role="external_oos",
            created_at=datetime(2024, 12, 17, 23, 59, 59, tzinfo=UTC),
        ),
        _make_event_row(
            org_name="oos_org",
            repo_name="oos_org/r2",
            partition_role="external_oos",
            created_at=datetime(2024, 12, 18, 0, 0, 0, tzinfo=UTC),
        ),
        _make_event_row(
            org_name="oos_org",
            repo_name="oos_org/r2",
            partition_role="external_oos",
            created_at=datetime(2025, 1, 1, 0, 0, 0, tzinfo=UTC),
        ),
    ]
    split_df = assign_split_role(_build_step1_df(rows), Step2Config())
    assert split_df.height == 4
    oos_rows = split_df.filter(pl.col("partition_role").cast(pl.String) == "external_oos")
    assert oos_rows["split_role"].to_list() == [
        SplitRole.EXTERNAL_OOS_LOOKBACK.value,
        SplitRole.EXTERNAL_OOS_TEST.value,
    ]
    assert oos_rows["date"].min() == date(2024, 12, 18)

    with pytest.raises(AssertionError, match="leakage fence"):
        enforce_train_only_fence(split_df)

    with pytest.raises(AssertionError, match="leakage fence"):
        enforce_train_only_fence(
            split_df.filter(pl.col("split_role") == SplitRole.CORE_INTERNAL_TEST.value)
        )

    with pytest.raises(AssertionError, match="leakage fence"):
        enforce_train_only_fence(
            split_df.filter(pl.col("split_role") == SplitRole.EXTERNAL_OOS_LOOKBACK.value)
        )

    bad_date_df = pl.DataFrame(
        {
            "split_role": [SplitRole.CORE_TRAIN_VAL.value],
            "date": [date(2025, 1, 1)],
        }
    )
    with pytest.raises(AssertionError, match="leakage fence"):
        enforce_train_only_fence(bad_date_df)


def test_jaccard_vs_containment_and_zero_overlap_enforcement() -> None:
    train_set = {f"train_user_{i}" for i in range(10_000)}
    shared_subset = {f"train_user_{i}" for i in range(50)}
    oos_only = {f"oos_user_{i}" for i in range(50)}
    oos_set = shared_subset | oos_only

    metrics = compute_overlap_metrics(train_set, oos_set)
    assert metrics.shared_contributors == 50
    assert math.isclose(metrics.jaccard_similarity, 50 / 10_050, rel_tol=1e-9)
    assert math.isclose(metrics.containment_oos, 0.50, rel_tol=1e-9)

    train_df = pl.DataFrame({"actor_login": sorted(train_set)})
    oos_rows = []
    for idx, actor in enumerate(sorted(oos_set)):
        oos_rows.append(
            {
                "org_name": "oos_org",
                "repo_name": "oos_org/repo_x",
                "split_role": SplitRole.EXTERNAL_OOS_TEST.value,
                "actor_login": actor if idx % 2 == 0 else actor.upper(),
            }
        )
    oos_df = pl.DataFrame(oos_rows)

    filtered_oos, summary, repo_audit_df, org_audit_df = audit_and_filter_contributor_overlap(
        train_df,
        oos_df,
    )
    assert math.isclose(summary["pre_filter"]["jaccard_similarity"], 50 / 10_050, rel_tol=1e-9)
    assert math.isclose(summary["pre_filter"]["containment_oos"], 0.50, rel_tol=1e-9)
    assert summary["post_filter"]["containment_oos"] == 0.0
    assert summary["post_filter"]["jaccard_similarity"] == 0.0
    assert filtered_oos.height == 50
    assert repo_audit_df["post_containment_oos"].to_list() == [0.0]
    assert org_audit_df["post_containment_oos"].to_list() == [0.0]


def test_bot_filter_precision_recall_and_popularity_removal() -> None:
    bots = ["dependabot[bot]", "Renovate-Bot", "ci_bot", "mergify", "bors", "github-actions"]
    humans = ["mcdonald", "talbot", "auton", "robotics", "alice", "cd_dev"]

    for b in bots:
        assert is_contributor_bot(b) is True
    for h in humans:
        assert is_contributor_bot(h) is False

    df = pl.DataFrame(
        {
            "actor_login": bots + humans + ["alice", "bob"],
            "event_type": ["PushEvent"] * (len(bots) + len(humans)) + ["WatchEvent", "ForkEvent"],
        }
    )
    cleaned = filter_bot_events(filter_popularity_events(df))
    assert cleaned["actor_login"].to_list() == humans


def test_sha256_anonymisation_and_sentinel_casting() -> None:
    rows = [
        _make_event_row(
            org_name="org_1",
            repo_name="org_1/repo_a",
            actor_login="Alice ",
            creator_user_login="Bob",
            merged_by="NONE",
            assignee="null",
            assignees="['Alice', 'charlie']",
            requested_reviewers='["Bob", "dave"]',
            member_login="eve",
            created_at=datetime(2024, 5, 1, 10, 0, tzinfo=UTC),
            merged_at=datetime(1970, 1, 1, 0, 0, tzinfo=UTC),
        ),
        _make_event_row(
            org_name="org_2",
            repo_name="org_2/repo_b",
            actor_login="alice",
            creator_user_login="",
            merged_by="Alice",
            assignee="none",
            assignees="[]",
            requested_reviewers="",
            member_login="",
            created_at=datetime(2024, 5, 2, 10, 0, tzinfo=UTC),
        ),
    ]
    df = _build_step1_df(rows).with_columns(pl.lit(SplitRole.CORE_TRAIN_VAL.value).alias("split_role"))
    typed = enforce_step2_types_and_pit_timestamps(df)
    anonymised = anonymise_contributor_frame(typed)
    trimmed, _ = trim_odd_weeks_and_assign_biweeks(
        anonymised,
        span_overrides={
            ("org_1/repo_a", SplitRole.CORE_TRAIN_VAL.value): (date(2024, 4, 29), date(2024, 5, 12)),
            ("org_2/repo_b", SplitRole.CORE_TRAIN_VAL.value): (date(2024, 4, 29), date(2024, 5, 12)),
        },
    )
    aligned = align_step2_events_schema(trimmed)
    assert_exact_polars_schema(aligned.schema, STEP2_EVENTS_CLEANED_SCHEMA, context="test_anon")

    records = aligned.to_dicts()
    expected_alice = sha256_hex("alice")
    expected_bob = sha256_hex("bob")
    assert records[0]["actor_login"] == expected_alice
    assert records[1]["actor_login"] == expected_alice
    assert records[1]["merged_by"] == expected_alice
    assert records[0]["creator_user_login"] == expected_bob
    assert records[0]["merged_by"] is None
    assert records[0]["assignee"] is None
    assert records[0]["merged_at"] is None
    assert json.loads(records[0]["assignees"]) == [expected_alice, sha256_hex("charlie")]
    assert json.loads(records[0]["requested_reviewers"]) == [expected_bob, sha256_hex("dave")]
    assert records[1]["assignees"] is None
    assert records[1]["requested_reviewers"] is None

    login_payload = json.dumps(
        [
            {
                col: row[col]
                for col in (
                    "actor_login",
                    "creator_user_login",
                    "merged_by",
                    "assignee",
                    "member_login",
                    "assignees",
                    "requested_reviewers",
                )
            }
            for row in records
        ]
    ).lower()
    for plain in ("alice", "bob", "charlie", "dave", "eve"):
        assert plain not in login_payload


def test_point_in_time_anti_leakage_on_future_merge() -> None:
    day_t = datetime(2024, 4, 1, 10, 0, tzinfo=UTC)
    day_t5 = datetime(2024, 4, 6, 15, 0, tzinfo=UTC)
    rows = [
        _make_event_row(
            org_name="org_a",
            repo_name="org_a/repo_1",
            event_type="PullRequestEvent",
            action="opened",
            number=42,
            merged=True,
            merged_at=day_t5,
            closed_at=day_t5,
            created_at=day_t,
            commits=3,
        ),
        _make_event_row(
            org_name="org_a",
            repo_name="org_a/repo_1",
            event_type="PullRequestEvent",
            action="closed",
            number=42,
            merged=True,
            merged_at=day_t5,
            closed_at=day_t5,
            created_at=day_t5,
            commits=3,
        ),
    ]
    df = _build_step1_df(rows).with_columns(pl.lit(SplitRole.CORE_TRAIN_VAL.value).alias("split_role"))
    typed = enforce_step2_types_and_pit_timestamps(df)
    anonymised = anonymise_contributor_frame(typed)

    spans_df = pl.DataFrame(
        [
            {
                "org_name": "org_a",
                "repo_name": "org_a/repo_1",
                "partition_role": "core",
                "split_role": SplitRole.CORE_TRAIN_VAL.value,
                "span_start": date(2024, 4, 1),
                "span_end": date(2024, 4, 14),
                "kept_weeks": 2,
                "dropped_odd_weeks": 0,
                "kept_biweeks": 1,
            }
        ]
    )
    panel, _ = build_point_in_time_daily_panel(anonymised, Step2Config(), spans_df=spans_df)
    assert_exact_polars_schema(panel.schema, STEP2_DAILY_PANEL_FULL_SCHEMA, context="pit_panel")

    day_t_row = panel.filter(pl.col("date") == date(2024, 4, 1)).to_dicts()[0]
    day_t5_row = panel.filter(pl.col("date") == date(2024, 4, 6)).to_dicts()[0]
    assert day_t_row["pr_opened_cnt"] == 1
    assert day_t_row["pr_merged_cnt"] == 0
    assert day_t_row["pr_closed_cnt"] == 0
    assert day_t5_row["pr_merged_cnt"] == 1
    assert day_t5_row["pr_closed_cnt"] == 1


def test_pr_merged_fallback_uses_valid_pit_merged_at_and_rejects_sentinel_or_future() -> None:
    day_valid = datetime(2024, 3, 4, 14, 0, tzinfo=UTC)
    day_sentinel = datetime(2024, 3, 5, 14, 0, tzinfo=UTC)
    day_future = datetime(2024, 3, 6, 14, 0, tzinfo=UTC)
    rows = [
        _make_event_row(
            org_name="org_a",
            repo_name="org_a/repo_1",
            event_type="PullRequestEvent",
            action="closed",
            number=101,
            merged=False,
            merged_at=day_valid,
            closed_at=day_valid,
            merged_by="merger_valid",
            created_at=day_valid,
        ),
        _make_event_row(
            org_name="org_a",
            repo_name="org_a/repo_1",
            event_type="PullRequestEvent",
            action="closed",
            number=102,
            merged=False,
            merged_at=datetime(1970, 1, 1, 0, 0, tzinfo=UTC),
            closed_at=day_sentinel,
            merged_by="merger_sentinel",
            created_at=day_sentinel,
        ),
        _make_event_row(
            org_name="org_a",
            repo_name="org_a/repo_1",
            event_type="PullRequestEvent",
            action="closed",
            number=103,
            merged=False,
            merged_at=day_future + timedelta(days=2),
            closed_at=day_future,
            merged_by="merger_future",
            created_at=day_future,
        ),
    ]
    df = _build_step1_df(rows).with_columns(pl.lit(SplitRole.CORE_TRAIN_VAL.value).alias("split_role"))
    typed = enforce_step2_types_and_pit_timestamps(df)
    typed_rows = typed.sort("number").to_dicts()
    assert typed_rows[0]["merged"] is True
    assert typed_rows[1]["merged"] is False
    assert typed_rows[1]["merged_at"] is None
    assert typed_rows[2]["merged"] is False
    assert typed_rows[2]["merged_at"] is None

    anonymised = anonymise_contributor_frame(typed)
    spans_df = pl.DataFrame(
        [
            {
                "org_name": "org_a",
                "repo_name": "org_a/repo_1",
                "partition_role": "core",
                "split_role": SplitRole.CORE_TRAIN_VAL.value,
                "span_start": date(2024, 3, 4),
                "span_end": date(2024, 3, 17),
                "kept_weeks": 2,
                "dropped_odd_weeks": 0,
                "kept_biweeks": 1,
            }
        ]
    )
    panel, _ = build_point_in_time_daily_panel(anonymised, Step2Config(), spans_df=spans_df)
    assert panel.filter(pl.col("date") == date(2024, 3, 4)).to_dicts()[0]["pr_merged_cnt"] == 1
    assert panel.filter(pl.col("date") == date(2024, 3, 4)).to_dicts()[0]["unique_mergers_cnt"] == 1
    assert panel.filter(pl.col("date") == date(2024, 3, 5)).to_dicts()[0]["pr_merged_cnt"] == 0
    assert panel.filter(pl.col("date") == date(2024, 3, 6)).to_dicts()[0]["pr_merged_cnt"] == 0


def test_two_iteration_train_only_eda_is_invariant_to_test_sets() -> None:
    rng = np.random.default_rng(1984)
    n_train = 120
    n_test = 60
    train_dates = [date(2024, 1, 1) + timedelta(days=i) for i in range(n_train)]
    test_dates = [date(2025, 1, 1) + timedelta(days=i) for i in range(n_test)]

    f1_train = rng.normal(10.0, 2.0, size=n_train)
    f2_train = f1_train + rng.normal(0.0, 0.01, size=n_train)
    f3_train = rng.normal(5.0, 1.5, size=n_train)
    sparse_train = np.zeros(n_train)
    null_train = [None] * n_train

    f1_test_a = rng.normal(10.0, 2.0, size=n_test)
    f2_test_a = rng.normal(-20.0, 5.0, size=n_test)
    f3_test_a = f1_test_a * 100.0
    sparse_test_a = np.ones(n_test) * 999.0
    null_test_a = [42.0] * n_test

    f1_test_b = rng.normal(500.0, 1.0, size=n_test)
    f2_test_b = -f1_test_b
    f3_test_b = np.zeros(n_test)
    sparse_test_b = np.arange(n_test, dtype=np.float64)
    null_test_b = [None if i % 2 == 0 else 1.0 for i in range(n_test)]

    def _build_panel(f1_t: np.ndarray, f2_t: np.ndarray, f3_t: np.ndarray, sp_t: np.ndarray, nl_t: list[float | None], split_label: str) -> pl.DataFrame:
        return pl.DataFrame(
            {
                "org_name": ["org_a"] * (n_train + n_test),
                "repo_name": ["org_a/repo_1"] * (n_train + n_test),
                "date": train_dates + test_dates,
                "partition_role": ["core"] * n_train + ["external_oos" if "oos" in split_label else "core"] * n_test,
                "split_role": [SplitRole.CORE_TRAIN_VAL.value] * n_train + [split_label] * n_test,
                "week_start_date": [d - timedelta(days=d.weekday()) for d in (train_dates + test_dates)],
                "week_index": list(range(n_train)) + list(range(n_test)),
                "bi_week_index": [i // 14 for i in range(n_train)] + [i // 14 for i in range(n_test)],
                "bi_week_id": [f"bw_{i // 14}" for i in range(n_train + n_test)],
                "feat_a": np.concatenate([f1_train, f1_t]),
                "feat_b": np.concatenate([f2_train, f2_t]),
                "feat_c": np.concatenate([f3_train, f3_t]),
                "sparse_col": np.concatenate([sparse_train, sp_t]),
                "mostly_null": null_train + nl_t,
            }
        )

    panel_a = _build_panel(f1_test_a, f2_test_a, f3_test_a, sparse_test_a, null_test_a, SplitRole.CORE_INTERNAL_TEST.value)
    panel_b = _build_panel(f1_test_b, f2_test_b, f3_test_b, sparse_test_b, null_test_b, SplitRole.EXTERNAL_OOS_TEST.value)

    candidates = ("feat_a", "feat_b", "feat_c", "sparse_col", "mostly_null")
    thresholds = RawPruningThresholds(max_null_rate=0.90, min_nonzero_rate=0.05, near_duplicate_abs_rho=0.995)

    train_a = panel_a.filter(pl.col("split_role") == SplitRole.CORE_TRAIN_VAL.value)
    train_b = panel_b.filter(pl.col("split_role") == SplitRole.CORE_TRAIN_VAL.value)

    art_a, _, _, _, _ = fit_raw_pruning_schema(train_a, candidates, thresholds=thresholds)
    art_b, _, _, _, _ = fit_raw_pruning_schema(train_b, candidates, thresholds=thresholds)
    assert art_a.kept_metric_columns == art_b.kept_metric_columns
    assert art_a.dropped_metric_columns == art_b.dropped_metric_columns
    assert "sparse_col" not in art_a.kept_metric_columns
    assert "mostly_null" not in art_a.kept_metric_columns

    projected_a = apply_pruned_raw_schema(panel_a, art_a)
    assert set(projected_a.columns) == set(art_a.kept_all_columns)

    coll_a = run_collinearity_audit(train_a, ("feat_a", "feat_b", "feat_c"), threshold=0.90)
    coll_b = run_collinearity_audit(train_b, ("feat_a", "feat_b", "feat_c"), threshold=0.90)
    assert coll_a.kept_features == coll_b.kept_features
    assert coll_a.dropped_features == coll_b.dropped_features
    assert coll_a.clusters == coll_b.clusters
    assert len(coll_a.kept_features) == 2

    with pytest.raises(AssertionError, match="leakage fence"):
        fit_raw_pruning_schema(panel_a, candidates, thresholds=thresholds)
    with pytest.raises(AssertionError, match="leakage fence"):
        run_collinearity_audit(panel_b, ("feat_a", "feat_b", "feat_c"), threshold=0.90)


def test_end_to_end_step2_pipeline_on_synthetic_step1_artifacts(tmp_path: Path) -> None:
    cfg = Step2Config(project_root=tmp_path)
    step1 = cfg.step1
    (step1.parquet_output_dir / "core").mkdir(parents=True, exist_ok=True)
    (step1.parquet_output_dir / "external_oos").mkdir(parents=True, exist_ok=True)

    core_rows = []
    for i in range(60):
        d = datetime(2024, 11, 1, 12, 0, tzinfo=UTC) + timedelta(days=i)
        core_rows.append(
            _make_event_row(
                org_name="core_org",
                repo_name="core_org/app",
                partition_role="core",
                event_type="PullRequestEvent",
                action="opened" if i % 2 == 0 else "closed",
                number=i + 1,
                merged=(i % 2 == 1),
                merged_at=d if i % 2 == 1 else None,
                closed_at=d if i % 2 == 1 else None,
                actor_login="mcdonald" if i % 3 else "talbot",
                creator_user_login="mcdonald",
                commits=2,
                additions=10,
                changed_files=2,
                created_at=d,
            )
        )
    for i in range(28):
        d = datetime(2025, 1, 1, 12, 0, tzinfo=UTC) + timedelta(days=i)
        core_rows.append(
            _make_event_row(
                org_name="core_org",
                repo_name="core_org/app",
                partition_role="core",
                event_type="PushEvent",
                actor_login="auton",
                created_at=d,
            )
        )
    core_rows.append(
        _make_event_row(
            org_name="core_org",
            repo_name="core_org/app",
            partition_role="core",
            event_type="WatchEvent",
            actor_login="watcher",
            created_at=datetime(2024, 12, 1, 12, 0, tzinfo=UTC),
        )
    )
    core_rows.append(
        _make_event_row(
            org_name="core_org",
            repo_name="core_org/app",
            partition_role="core",
            event_type="PushEvent",
            actor_login="dependabot[bot]",
            created_at=datetime(2024, 12, 2, 12, 0, tzinfo=UTC),
        )
    )
    _build_step1_df(core_rows).write_parquet(step1.parquet_output_dir / "core" / "core_org__app.parquet")

    oos_rows = [
        _make_event_row(
            org_name="oos_org",
            repo_name="oos_org/svc",
            partition_role="external_oos",
            event_type="PushEvent",
            actor_login="oos_only_dev",
            created_at=datetime(2024, 11, 10, 12, 0, tzinfo=UTC),
        ),
        _make_event_row(
            org_name="oos_org",
            repo_name="oos_org/svc",
            partition_role="external_oos",
            event_type="PushEvent",
            actor_login="oos_only_dev",
            created_at=datetime(2024, 12, 20, 12, 0, tzinfo=UTC),
        ),
        _make_event_row(
            org_name="oos_org",
            repo_name="oos_org/svc",
            partition_role="external_oos",
            event_type="PushEvent",
            actor_login="mcdonald",
            created_at=datetime(2025, 1, 5, 12, 0, tzinfo=UTC),
        ),
        _make_event_row(
            org_name="oos_org",
            repo_name="oos_org/svc",
            partition_role="external_oos",
            event_type="PullRequestEvent",
            action="closed",
            number=7,
            merged=True,
            merged_at=datetime(2025, 1, 6, 12, 0, tzinfo=UTC),
            closed_at=datetime(2025, 1, 6, 12, 0, tzinfo=UTC),
            actor_login="oos_only_dev",
            creator_user_login="oos_only_dev",
            commits=1,
            created_at=datetime(2025, 1, 6, 12, 0, tzinfo=UTC),
        ),
    ]
    _build_step1_df(oos_rows).write_parquet(step1.parquet_output_dir / "external_oos" / "oos_org__svc.parquet")

    pop_df = pl.DataFrame(
        [
            {
                "org_name": "core_org",
                "repo_name": "core_org/app",
                "partition_role": "core",
                "event_type": "WatchEvent",
                "date": date(2024, 12, 1),
                "event_count": 5,
            }
        ]
    ).select([pl.col(c).cast(dt) for c, dt in STEP1_POPULARITY_PARQUET_SCHEMA.items()])
    pop_df.write_parquet(step1.popularity_parquet_path)

    manifest_rows = [
        {
            "org_name": "core_org",
            "repo_name": "core_org/app",
            "partition_role": "core",
            "selection_stage": "core_top100",
            "enterprise": "Core",
            "org_category": "Tech",
            "country": "USA",
            "country_iso2": "US",
            "continent": "North America",
            "subregion": "North America",
            "org_pre_cutoff_contributors": 3,
            "org_pre_cutoff_events": 60,
            "org_contributor_rank": 1.0,
            "org_event_rank": 1.0,
            "org_avg_rank": 1.0,
            "org_final_rank": 1,
            "repo_pre_cutoff_contributors": 3,
            "repo_pre_cutoff_events": 60,
            "repo_contributor_rank": 1.0,
            "repo_event_rank": 1.0,
            "repo_avg_rank": 1.0,
            "repo_rank_within_org": 1,
            "aliases_merged": "",
            "source_origin": "test",
            "parquet_path": "data/raw/step1_parquet/core/core_org__app.parquet",
            "parquet_size_bytes": 100,
            "total_events": 90,
            "unique_contributors": 4,
            "pr_review_events": 0,
            "oos_window_events": 28,
            "watch_events_total": 5,
            "fork_events_total": 0,
            "min_created_at": datetime(2024, 11, 1, 12, 0, tzinfo=UTC),
            "max_created_at": datetime(2025, 1, 28, 12, 0, tzinfo=UTC),
        }
    ]
    pl.DataFrame(manifest_rows).select(
        [pl.col(c).cast(dt) for c, dt in STEP1_MANIFEST_SCHEMA.items()]
    ).write_parquet(step1.manifest_parquet_path)

    step1.audit_csv_path.write_text(
        "repo,status,canonical_name,repo_id,gh_created_at,ch_first_ts,ch_first_number,has_gap,window_affected,confirmed_aliases_count,confirmed_aliases_detail,notes\n"
        "core_org/app,ok,core_org/app,1,2020-01-01T00:00:00Z,2020-09-01T00:00:00Z,1,False,False,0,,\n",
        encoding="utf-8",
    )

    out = run_step2_pipeline(cfg, write_outputs=True)
    assert cfg.events_path.exists()
    assert cfg.daily_panel_path.exists()
    assert cfg.overlap_json_path.exists()
    assert cfg.overlap_csv_path.exists()
    assert cfg.cleaning_audit_path.exists()
    assert cfg.pruned_schema_path.exists()

    assert out["cleaning_audit"]["overlap_summary"]["post_filter"]["containment_oos"] == 0.0
    assert out["cleaning_audit"]["overlap_summary"]["post_filter"]["jaccard_similarity"] == 0.0
    events_read = pl.read_parquet(cfg.events_path)
    assert_exact_polars_schema(events_read.schema, STEP2_EVENTS_CLEANED_SCHEMA, context="e2e_events")
    assert events_read.filter(pl.col("event_type").is_in(["WatchEvent", "ForkEvent"])).height == 0
    assert events_read.filter(pl.col("actor_login") == sha256_hex("dependabot[bot]")).height == 0
    assert events_read.filter(
        (pl.col("partition_role") == "external_oos") & (pl.col("date") < date(2024, 12, 18))
    ).height == 0


def test_zero_comments_and_zero_docstrings_hygiene() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    target_files = [
        *sorted((repo_root / "src" / "software_team_performance" / "preparation").glob("*.py")),
        repo_root / "src" / "software_team_performance" / "extraction" / "bot_filtering.py",
        repo_root / "src" / "software_team_performance" / "plotting" / "plot_eda.py",
        repo_root / "src" / "software_team_performance" / "cli.py",
        Path(__file__),
    ]
    for py_path in target_files:
        source = py_path.read_text(encoding="utf-8")
        tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
        comments = [tok for tok in tokens if tok.type == tokenize.COMMENT]
        assert not comments, f"Comment found in {py_path}: {comments[0]}"

        tree = ast.parse(source, filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                assert ast.get_docstring(node) is None, f"Docstring found in {py_path}: {node}"
