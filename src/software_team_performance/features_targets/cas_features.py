from __future__ import annotations

from bisect import bisect_left
from concurrent.futures import ProcessPoolExecutor
from datetime import date, datetime, timedelta
import itertools
from typing import Any, Final, Iterable, Sequence

import networkx as nx
import numpy as np
import polars as pl

from software_team_performance.features_targets.schemas import (
    STEP3_REQUIRED_EVENT_COLUMNS,
    TARGET_AND_BASELINE_SCHEMA,
)
from software_team_performance.features_targets.targets import (
    compute_window_raw_metrics,
    resolve_causal_review_creator,
)
from software_team_performance.preparation.config import DAYS_PER_BI_WEEK

EPOCH_DATE: Final[date] = date(1970, 1, 1)
MICROSECONDS_PER_DAY: Final[int] = 86_400_000_000
MICROSECONDS_PER_HOUR: Final[float] = 3_600_000_000.0
REPLY_EVENT_TYPES: Final[frozenset[str]] = frozenset({
    "IssueCommentEvent",
    "PullRequestReviewEvent",
    "PullRequestReviewCommentEvent",
})
REVIEW_EVENT_TYPES: Final[frozenset[str]] = frozenset({
    "PullRequestReviewEvent",
    "PullRequestReviewCommentEvent",
})


def _date_to_day_int(value: date) -> int:
    return (value - EPOCH_DATE).days


def _date_to_epoch_us(value: date) -> int:
    return (value - EPOCH_DATE).days * MICROSECONDS_PER_DAY


def compute_activity_burstiness(timestamps_us: np.ndarray | Sequence[int]) -> float:
    arr = np.asarray(timestamps_us, dtype=np.int64)
    if arr.size < 3:
        return 0.0
    sorted_ts = np.sort(arr)
    diffs = np.diff(sorted_ts).astype(np.float64)
    mu = float(np.mean(diffs))
    sigma = float(np.std(diffs, ddof=0))
    denom = sigma + mu
    if denom == 0.0:
        return 0.0
    return float(np.clip((sigma - mu) / denom, -1.0, 1.0))


def compute_comment_gini(counts: np.ndarray | Sequence[float | int]) -> float:
    arr = np.asarray(counts, dtype=np.float64)
    arr = arr[np.isfinite(arr) & (arr > 0.0)]
    if arr.size < 2:
        return 0.0
    total = float(np.sum(arr))
    if total <= 0.0:
        return 0.0
    sorted_arr = np.sort(arr)
    n = sorted_arr.size
    indices = np.arange(1, n + 1, dtype=np.float64)
    gini = (2.0 * float(np.sum(indices * sorted_arr))) / (n * total) - (n + 1.0) / n
    return float(np.clip(gini, 0.0, 1.0))


def compute_review_reciprocity(directed_edges: Iterable[tuple[str, str]]) -> float:
    graph = nx.DiGraph()
    for src, dst in directed_edges:
        if src and dst and src != dst:
            graph.add_edge(src, dst)
    if graph.number_of_edges() < 1:
        return 0.0
    reciprocity = nx.overall_reciprocity(graph)
    if reciprocity is None or not np.isfinite(reciprocity):
        return 0.0
    return float(np.clip(reciprocity, 0.0, 1.0))


def compute_global_graph_metrics(
    nodes: Iterable[str],
    thread_participants: Iterable[Sequence[str]],
) -> tuple[float, float, float]:
    graph = nx.Graph()
    graph.add_nodes_from(nodes)
    for participants in thread_participants:
        if len(participants) >= 2:
            graph.add_edges_from(itertools.combinations(participants, 2))

    n_nodes = graph.number_of_nodes()
    if n_nodes < 2:
        return 0.0, 0.0, 0.0

    density = float(nx.density(graph))
    if n_nodes < 3:
        return density, 0.0, 0.0

    degrees = [deg for _, deg in graph.degree()]
    max_deg = max(degrees)
    centralization = float(sum(max_deg - deg for deg in degrees) / ((n_nodes - 1) * (n_nodes - 2)))

    if graph.number_of_edges() == 0:
        max_betweenness = 0.0
    else:
        bc_map = nx.betweenness_centrality(graph, normalized=True)
        max_betweenness = float(max(bc_map.values())) if bc_map else 0.0

    return (
        float(np.clip(density, 0.0, 1.0)),
        float(np.clip(centralization, 0.0, 1.0)),
        float(np.clip(max_betweenness, 0.0, 1.0)),
    )


def compute_repo_targets_and_cas_features(
    repo_spine_rows: list[dict[str, Any]],
    repo_events_df: pl.DataFrame,
    *,
    retention_cohort_days: int = 28,
    bi_week_days: int = DAYS_PER_BI_WEEK,
) -> list[dict[str, Any]]:
    ordered_rows = sorted(repo_spine_rows, key=lambda r: r["origin_date"])

    if repo_events_df.is_empty():
        ts_us: list[int] = []
        day_ints: list[int] = []
        event_types: list[str] = []
        actions: list[str | None] = []
        numbers: list[int | None] = []
        actors: list[str | None] = []
        creators: list[str | None] = []
        merged_flags: list[bool | None] = []
        review_states: list[str | None] = []
        push_sizes: list[int | None] = []
        push_distinct_sizes: list[int | None] = []
    else:
        epoch_utc = datetime(1970, 1, 2, 0, 0, 0)
        if "merged_at" in repo_events_df.columns:
            merged_expr = (
                pl.col("merged").cast(pl.Boolean).fill_null(False)
                | (
                    pl.col("merged_at").is_not_null()
                    & (pl.col("merged_at").dt.replace_time_zone(None) >= pl.lit(epoch_utc))
                    & (pl.col("merged_at").dt.date() <= pl.col("date"))
                )
            ).alias("_effective_merged")
        else:
            merged_expr = pl.col("merged").cast(pl.Boolean).fill_null(False).alias("_effective_merged")

        prepared = (
            repo_events_df.select(
                [
                    pl.col("created_at").dt.epoch("us").alias("_ts_us"),
                    pl.col("date").cast(pl.Int32).alias("_day_int"),
                    pl.col("event_type").cast(pl.String),
                    pl.col("action").cast(pl.String),
                    pl.col("number").cast(pl.Int64),
                    pl.col("actor_login").cast(pl.String),
                    pl.col("creator_user_login").cast(pl.String),
                    merged_expr,
                    pl.col("review_state").cast(pl.String),
                    pl.col("push_size").cast(pl.Int64),
                    pl.col("push_distinct_size").cast(pl.Int64),
                ]
            )
            .sort("_ts_us")
        )
        ts_us = prepared["_ts_us"].to_list()
        day_ints = prepared["_day_int"].to_list()
        event_types = prepared["event_type"].to_list()
        actions = prepared["action"].to_list()
        numbers = prepared["number"].to_list()
        actors = prepared["actor_login"].to_list()
        creators = prepared["creator_user_login"].to_list()
        merged_flags = prepared["_effective_merged"].to_list()
        review_states = prepared["review_state"].to_list()
        push_sizes = prepared["push_size"].to_list()
        push_distinct_sizes = prepared["push_distinct_size"].to_list()

    n_events = len(ts_us)
    idx_origin = 0
    first_seen_day: dict[str, int] = {}
    item_opened: dict[int, tuple[int, str]] = {}
    opener_by_number: dict[int, str] = {}
    review_creator_by_number: dict[int, str] = {}
    first_reply_recorded: set[int] = set()

    results: list[dict[str, Any]] = []

    for row in ordered_rows:
        origin_start_date: date = row["origin_start_date"]
        origin_date: date = row["origin_date"]
        target_start_date: date = row["target_start_date"]
        target_end_date: date = row["target_end_date"]

        origin_start_us = _date_to_epoch_us(origin_start_date)
        origin_end_excl_us = _date_to_epoch_us(origin_date + timedelta(days=1))
        target_start_us = _date_to_epoch_us(target_start_date)
        target_end_excl_us = _date_to_epoch_us(target_end_date + timedelta(days=1))

        origin_day_int = _date_to_day_int(origin_date)
        origin_start_day_int = _date_to_day_int(origin_start_date)
        cohort_start_day_int = origin_day_int - (bi_week_days + retention_cohort_days - 1)
        cohort_end_day_int = origin_day_int - bi_week_days

        reply_latencies_hrs: list[float] = []

        while idx_origin < n_events and ts_us[idx_origin] < origin_end_excl_us:
            t_us = ts_us[idx_origin]
            d_int = day_ints[idx_origin]
            ev_type = event_types[idx_origin]
            act = actions[idx_origin]
            num = numbers[idx_origin]
            actor = actors[idx_origin]
            creator = creators[idx_origin]
            num_int = int(num) if num is not None else 0

            if actor is not None and actor not in first_seen_day:
                first_seen_day[actor] = d_int

            if ev_type in ("PullRequestEvent", "IssuesEvent") and act == "opened" and num_int > 0 and actor is not None:
                if num_int not in item_opened:
                    item_opened[num_int] = (t_us, actor)
                    opener_by_number[num_int] = actor

            if ev_type == "PullRequestReviewEvent" and num_int > 0 and creator is not None:
                if num_int not in review_creator_by_number:
                    review_creator_by_number[num_int] = creator

            if ev_type in REPLY_EVENT_TYPES and num_int > 0 and actor is not None:
                if num_int not in first_reply_recorded and num_int in item_opened:
                    opened_ts, opener_login = item_opened[num_int]
                    if t_us >= opened_ts and actor != opener_login:
                        first_reply_recorded.add(num_int)
                        if t_us >= origin_start_us:
                            reply_latencies_hrs.append((t_us - opened_ts) / MICROSECONDS_PER_HOUR)

            idx_origin += 1

        origin_lo = bisect_left(ts_us, origin_start_us, 0, idx_origin)
        origin_window_events = (
            (
                event_types[i],
                actions[i],
                numbers[i],
                actors[i],
                creators[i],
                merged_flags[i],
                review_states[i],
                push_sizes[i],
                push_distinct_sizes[i],
            )
            for i in range(origin_lo, idx_origin)
        )
        past_metrics = compute_window_raw_metrics(
            origin_window_events,
            opener_by_number=opener_by_number,
            review_creator_by_number=review_creator_by_number,
        )

        active_actors: set[str] = set()
        thread_participants: dict[int, set[str]] = {}
        comment_counts: dict[str, int] = {}
        review_edges: list[tuple[str, str]] = []
        pr_opened_14d = 0
        pr_closed_14d = 0
        issue_opened_14d = 0
        issue_closed_14d = 0

        for i in range(origin_lo, idx_origin):
            ev_type = event_types[i]
            act = actions[i]
            num = numbers[i]
            actor = actors[i]
            creator = creators[i]
            num_int = int(num) if num is not None else 0

            if actor is not None:
                active_actors.add(actor)
                if num_int > 0:
                    thread_participants.setdefault(num_int, set()).add(actor)
                if ev_type in REPLY_EVENT_TYPES:
                    comment_counts[actor] = comment_counts.get(actor, 0) + 1

            if ev_type == "PullRequestEvent":
                if act == "opened":
                    pr_opened_14d += 1
                elif act == "closed":
                    pr_closed_14d += 1
            elif ev_type == "IssuesEvent":
                if act == "opened":
                    issue_opened_14d += 1
                elif act == "closed":
                    issue_closed_14d += 1
            elif ev_type in REVIEW_EVENT_TYPES and num_int > 0 and actor is not None:
                resolved_creator = resolve_causal_review_creator(
                    event_type=ev_type,
                    number=num_int,
                    actor_login=actor,
                    creator_user_login=creator,
                    opener_by_number=opener_by_number,
                    review_creator_by_number=review_creator_by_number,
                )
                if resolved_creator is not None and actor != resolved_creator:
                    review_edges.append((actor, resolved_creator))

        mean_response_latency_hrs = (
            float(np.mean(np.asarray(reply_latencies_hrs, dtype=np.float64)))
            if reply_latencies_hrs
            else None
        )
        activity_burstiness = compute_activity_burstiness(ts_us[origin_lo:idx_origin])
        review_reciprocity = compute_review_reciprocity(review_edges)

        density, centralization, max_betweenness = compute_global_graph_metrics(
            active_actors,
            [tuple(sorted(parts)) for parts in thread_participants.values() if len(parts) >= 2],
        )
        comment_gini = compute_comment_gini(list(comment_counts.values()))

        cohort_actors = {
            actor_name
            for actor_name, first_day in first_seen_day.items()
            if cohort_start_day_int <= first_day <= cohort_end_day_int
        }
        newcomer_retention_28d = (
            float(len(cohort_actors & active_actors) / len(cohort_actors))
            if cohort_actors
            else 0.0
        )
        backlog_pressure = float(
            (pr_opened_14d + issue_opened_14d) / (pr_closed_14d + issue_closed_14d + 1.0)
        )
        newcomers_14d = {
            actor_name
            for actor_name in active_actors
            if origin_start_day_int <= first_seen_day[actor_name] <= origin_day_int
        }
        newcomer_ratio = (
            float(len(newcomers_14d) / len(active_actors))
            if active_actors
            else 0.0
        )

        target_lo = bisect_left(ts_us, target_start_us, idx_origin, n_events)
        target_hi = bisect_left(ts_us, target_end_excl_us, target_lo, n_events)
        target_window_events = (
            (
                event_types[i],
                actions[i],
                numbers[i],
                actors[i],
                creators[i],
                merged_flags[i],
                review_states[i],
                push_sizes[i],
                push_distinct_sizes[i],
            )
            for i in range(target_lo, target_hi)
        )
        target_metrics = compute_window_raw_metrics(
            target_window_events,
            opener_by_number=opener_by_number,
            review_creator_by_number=review_creator_by_number,
        )

        past_pr_merged = int(past_metrics["pr_merged_count"])
        out_row = {
            "org_name": row["org_name"],
            "repo_name": row["repo_name"],
            "origin_bi_week_id": row["origin_bi_week_id"],
            "target_pr_merged_next_14d": int(target_metrics["pr_merged_count"]),
            "past_14d_daily_mean_pr_merged": float(past_pr_merged / float(bi_week_days)),
            "naive_pr_merged_14d": float(past_pr_merged),
            "target_raw_closed_issues": float(target_metrics["closed_issues"]),
            "target_raw_commits": float(target_metrics["commits"]),
            "target_raw_review_coverage": float(target_metrics["review_coverage"]),
            "target_raw_review_depth": float(target_metrics["review_depth"]),
            "target_raw_review_rejection": float(target_metrics["review_rejection"]),
            "target_raw_issue_reopen": float(target_metrics["issue_reopen"]),
            "past_14d_raw_closed_issues": float(past_metrics["closed_issues"]),
            "past_14d_raw_commits": float(past_metrics["commits"]),
            "past_14d_raw_review_coverage": float(past_metrics["review_coverage"]),
            "past_14d_raw_review_depth": float(past_metrics["review_depth"]),
            "past_14d_raw_review_rejection": float(past_metrics["review_rejection"]),
            "past_14d_raw_issue_reopen": float(past_metrics["issue_reopen"]),
            "local_mean_response_latency_hrs": mean_response_latency_hrs,
            "local_activity_burstiness": float(activity_burstiness),
            "local_review_reciprocity": float(review_reciprocity),
            "global_collaboration_density": float(density),
            "global_degree_centralization": float(centralization),
            "global_max_betweenness_centrality": float(max_betweenness),
            "global_comment_gini": float(comment_gini),
            "contextual_newcomer_retention_28d": float(newcomer_retention_28d),
            "contextual_backlog_pressure": float(backlog_pressure),
            "contextual_newcomer_ratio": float(newcomer_ratio),
        }
        results.append(out_row)

    return results


def _process_repo_task(args: tuple[list[dict[str, Any]], pl.DataFrame, int, int]) -> list[dict[str, Any]]:
    repo_rows, repo_events_df, retention_cohort_days, bi_week_days = args
    return compute_repo_targets_and_cas_features(
        repo_rows,
        repo_events_df,
        retention_cohort_days=retention_cohort_days,
        bi_week_days=bi_week_days,
    )


def extract_all_repo_targets_and_cas(
    spine_df: pl.DataFrame,
    events_frame: pl.DataFrame | pl.LazyFrame,
    *,
    retention_cohort_days: int = 28,
    bi_week_days: int = DAYS_PER_BI_WEEK,
    max_workers: int = 8,
) -> pl.DataFrame:
    output_schema: dict[str, pl.DataType] = {
        "org_name": pl.String,
        "repo_name": pl.String,
        "origin_bi_week_id": pl.String,
        **TARGET_AND_BASELINE_SCHEMA,
        "local_mean_response_latency_hrs": pl.Float64,
        "local_activity_burstiness": pl.Float64,
        "local_review_reciprocity": pl.Float64,
        "global_collaboration_density": pl.Float64,
        "global_degree_centralization": pl.Float64,
        "global_max_betweenness_centrality": pl.Float64,
        "global_comment_gini": pl.Float64,
        "contextual_newcomer_retention_28d": pl.Float64,
        "contextual_backlog_pressure": pl.Float64,
        "contextual_newcomer_ratio": pl.Float64,
    }
    if spine_df.is_empty():
        return pl.DataFrame(schema=output_schema)

    lf = events_frame.lazy() if isinstance(events_frame, pl.DataFrame) else events_frame
    events_df = lf.select(list(STEP3_REQUIRED_EVENT_COLUMNS)).collect()

    spine_by_repo: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in spine_df.to_dicts():
        spine_by_repo.setdefault((str(row["org_name"]), str(row["repo_name"])), []).append(row)

    events_by_repo: dict[tuple[str, str], pl.DataFrame] = {}
    if not events_df.is_empty():
        for part in events_df.partition_by(["org_name", "repo_name"], maintain_order=False, as_dict=False):
            key = (str(part["org_name"][0]), str(part["repo_name"][0]))
            events_by_repo[key] = part

    empty_events = pl.DataFrame(schema=events_df.schema)
    repo_keys = sorted(
        spine_by_repo.keys(),
        key=lambda k: events_by_repo[k].height if k in events_by_repo else 0,
        reverse=True,
    )
    tasks = [
        (
            spine_by_repo[key],
            events_by_repo.get(key, empty_events),
            retention_cohort_days,
            bi_week_days,
        )
        for key in repo_keys
    ]

    all_rows: list[dict[str, Any]] = []
    if max_workers > 1 and len(tasks) >= 4:
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            for chunk in pool.map(_process_repo_task, tasks):
                all_rows.extend(chunk)
    else:
        for task in tasks:
            all_rows.extend(_process_repo_task(task))

    return pl.DataFrame(all_rows, schema=output_schema).sort(["org_name", "repo_name", "origin_bi_week_id"])
