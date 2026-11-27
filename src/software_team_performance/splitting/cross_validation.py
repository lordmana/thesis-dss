from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any, Iterator, Sequence

import numpy as np
import polars as pl
from sklearn.base import BaseEstimator
from sklearn.model_selection import BaseCrossValidator

from software_team_performance.features_targets.config import TpsWeights
from software_team_performance.features_targets.targets import (
    compute_tps_from_bounds,
    fit_tps_min_max_bounds,
)
from software_team_performance.preparation.config import DAYS_PER_BI_WEEK
from software_team_performance.splitting.config import (
    DEFAULT_CV_END_DATE,
    DEFAULT_CV_START_DATE,
    DEFAULT_N_SPLITS,
    DEFAULT_PURGE_BIWEEKS,
    DEFAULT_SANITY_CHECK_FOLD_IDS,
    DEFAULT_STEP_BIWEEKS,
    DEFAULT_TRAIN_BIWEEKS,
    DEFAULT_VAL_BIWEEKS,
    FoldRole,
    SlidingWindowGeometry,
)
from software_team_performance.splitting.schemas import (
    CV_FOLD_ASSIGNMENTS_SCHEMA,
    CvFoldSummaryRecord,
)


@dataclass(frozen=True, slots=True)
class FoldCalendarWindow:
    fold_id: int
    train_start: date
    train_end: date
    purge_start: date
    purge_end: date
    val_start: date
    val_end: date


@dataclass(frozen=True, slots=True)
class FoldIndexSlice:
    window: FoldCalendarWindow
    train_idx: np.ndarray
    purged_idx: np.ndarray
    val_idx: np.ndarray


class CalendarSlidingWindowSplit(BaseCrossValidator, BaseEstimator):
    def __init__(
        self,
        n_splits: int = DEFAULT_N_SPLITS,
        train_biweeks: int = DEFAULT_TRAIN_BIWEEKS,
        purge_biweeks: int = DEFAULT_PURGE_BIWEEKS,
        val_biweeks: int = DEFAULT_VAL_BIWEEKS,
        step_biweeks: int = DEFAULT_STEP_BIWEEKS,
        calendar_start_date: date = DEFAULT_CV_START_DATE,
        calendar_end_date: date = DEFAULT_CV_END_DATE,
        bi_week_days: int = DAYS_PER_BI_WEEK,
        origin_start_dates: np.ndarray | Sequence[date] | None = None,
        target_end_dates: np.ndarray | Sequence[date] | None = None,
    ) -> None:
        self.n_splits = n_splits
        self.train_biweeks = train_biweeks
        self.purge_biweeks = purge_biweeks
        self.val_biweeks = val_biweeks
        self.step_biweeks = step_biweeks
        self.calendar_start_date = calendar_start_date
        self.calendar_end_date = calendar_end_date
        self.bi_week_days = bi_week_days
        self.origin_start_dates = origin_start_dates
        self.target_end_dates = target_end_dates

    @classmethod
    def from_frame(
        cls,
        core_train_val_df: pl.DataFrame,
        geometry: SlidingWindowGeometry = SlidingWindowGeometry(),
    ) -> CalendarSlidingWindowSplit:
        if "origin_start_date" not in core_train_val_df.columns or "target_end_date" not in core_train_val_df.columns:
            raise KeyError("core_train_val_df must contain 'origin_start_date' and 'target_end_date'")
        origins = np.asarray(core_train_val_df["origin_start_date"].to_list(), dtype="datetime64[D]")
        targets = np.asarray(core_train_val_df["target_end_date"].to_list(), dtype="datetime64[D]")
        return cls(
            n_splits=geometry.n_splits,
            train_biweeks=geometry.train_biweeks,
            purge_biweeks=geometry.purge_biweeks,
            val_biweeks=geometry.val_biweeks,
            step_biweeks=geometry.step_biweeks,
            calendar_start_date=geometry.calendar_start_date,
            calendar_end_date=geometry.calendar_end_date,
            bi_week_days=geometry.bi_week_days,
            origin_start_dates=origins,
            target_end_dates=targets,
        )

    def get_geometry(self) -> SlidingWindowGeometry:
        return SlidingWindowGeometry(
            calendar_start_date=self.calendar_start_date,
            calendar_end_date=self.calendar_end_date,
            bi_week_days=self.bi_week_days,
            n_splits=self.n_splits,
            train_biweeks=self.train_biweeks,
            purge_biweeks=self.purge_biweeks,
            val_biweeks=self.val_biweeks,
            step_biweeks=self.step_biweeks,
        )

    def iter_fold_windows(self) -> list[FoldCalendarWindow]:
        geometry = self.get_geometry()
        windows: list[FoldCalendarWindow] = []
        for fold_idx in range(geometry.n_splits):
            fold_id = fold_idx + 1
            train_start = geometry.calendar_start_date + timedelta(days=fold_idx * geometry.step_days)
            train_end = train_start + timedelta(days=geometry.train_days - 1)
            purge_start = train_end + timedelta(days=1)
            purge_end = purge_start + timedelta(days=geometry.purge_days - 1)
            val_start = purge_end + timedelta(days=1)
            val_end = val_start + timedelta(days=geometry.val_days - 1)
            windows.append(
                FoldCalendarWindow(
                    fold_id=fold_id,
                    train_start=train_start,
                    train_end=train_end,
                    purge_start=purge_start,
                    purge_end=purge_end,
                    val_start=val_start,
                    val_end=val_end,
                )
            )
        return windows

    def _resolve_date_arrays(self, X: Any) -> tuple[np.ndarray, np.ndarray]:
        frame_origins: np.ndarray | None = None
        frame_targets: np.ndarray | None = None
        if isinstance(X, pl.DataFrame) and "origin_start_date" in X.columns and "target_end_date" in X.columns:
            frame_origins = np.asarray(X["origin_start_date"].to_list(), dtype="datetime64[D]")
            frame_targets = np.asarray(X["target_end_date"].to_list(), dtype="datetime64[D]")

        if self.origin_start_dates is not None and self.target_end_dates is not None:
            origins = np.asarray(self.origin_start_dates, dtype="datetime64[D]")
            targets = np.asarray(self.target_end_dates, dtype="datetime64[D]")
            if origins.shape != targets.shape or origins.ndim != 1:
                raise ValueError("origin_start_dates and target_end_dates must be 1D arrays of equal length")
            if frame_origins is not None and frame_targets is not None:
                if origins.shape != frame_origins.shape or not (
                    np.array_equal(origins, frame_origins) and np.array_equal(targets, frame_targets)
                ):
                    raise ValueError("Provided DataFrame date columns do not match bound splitter dates")
            elif X is not None and hasattr(X, "__len__") and len(X) != origins.shape[0]:
                raise ValueError(
                    f"Input length ({len(X)}) does not match bound splitter length ({origins.shape[0]})"
                )
            return origins, targets

        if frame_origins is not None and frame_targets is not None:
            return frame_origins, frame_targets

        raise ValueError(
            "CalendarSlidingWindowSplit requires bound origin_start_dates/target_end_dates or a Polars DataFrame"
        )

    def iter_fold_slices(self, X: Any = None) -> Iterator[FoldIndexSlice]:
        origins, targets = self._resolve_date_arrays(X)
        for window in self.iter_fold_windows():
            ts = np.datetime64(window.train_start, "D")
            te = np.datetime64(window.train_end, "D")
            ps = np.datetime64(window.purge_start, "D")
            vs = np.datetime64(window.val_start, "D")
            ve = np.datetime64(window.val_end, "D")

            train_mask = (origins >= ts) & (targets <= te)
            val_mask = (origins >= vs) & (targets <= ve)
            span_mask = (origins >= ts) & (targets <= ve)
            purged_mask = span_mask & (~train_mask) & (~val_mask)

            train_idx = np.flatnonzero(train_mask).astype(np.intp)
            purged_idx = np.flatnonzero(purged_mask).astype(np.intp)
            val_idx = np.flatnonzero(val_mask).astype(np.intp)

            if train_idx.size == 0 or val_idx.size == 0:
                raise ValueError(
                    f"Fold {window.fold_id} produced empty slice (train={train_idx.size}, val={val_idx.size})"
                )
            if np.any(train_mask & val_mask) or np.any(train_mask & purged_mask) or np.any(val_mask & purged_mask):
                raise AssertionError(f"Fold {window.fold_id} indices are not mutually disjoint")
            if targets[train_idx].max() >= ps:
                raise AssertionError(f"Fold {window.fold_id} training targets cross purge boundary")
            if origins[val_idx].min() < vs:
                raise AssertionError(f"Fold {window.fold_id} validation origins precede val_start")

            yield FoldIndexSlice(
                window=window,
                train_idx=train_idx,
                purged_idx=purged_idx,
                val_idx=val_idx,
            )

    def get_n_splits(self, X: Any = None, y: Any = None, groups: Any = None) -> int:
        return self.n_splits

    def _iter_test_indices(
        self,
        X: Any = None,
        y: Any = None,
        groups: Any = None,
    ) -> Iterator[np.ndarray]:
        for fold_slice in self.iter_fold_slices(X):
            yield fold_slice.val_idx

    def split(
        self,
        X: Any,
        y: Any = None,
        groups: Any = None,
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        for fold_slice in self.iter_fold_slices(X):
            yield fold_slice.train_idx, fold_slice.val_idx


def _slice_role_frame(
    core_train_val_df: pl.DataFrame,
    fold_id: int,
    fold_role: FoldRole,
    indices: np.ndarray,
) -> pl.DataFrame:
    if indices.size == 0:
        return pl.DataFrame(schema=CV_FOLD_ASSIGNMENTS_SCHEMA)
    sub = core_train_val_df[indices.tolist()]
    return sub.select(
        pl.lit(fold_id, dtype=pl.Int64).alias("fold_id"),
        pl.lit(fold_role.value, dtype=pl.String).alias("fold_role"),
        pl.col("cv_row_idx").cast(pl.Int64),
        pl.col("sample_id").cast(pl.Int64),
        pl.col("org_name").cast(pl.String),
        pl.col("repo_name").cast(pl.String),
        pl.col("origin_start_date").cast(pl.Date),
        pl.col("origin_date").cast(pl.Date),
        pl.col("target_start_date").cast(pl.Date),
        pl.col("target_end_date").cast(pl.Date),
    )


def build_cv_fold_assignments_and_summaries(
    core_train_val_df: pl.DataFrame,
    splitter: CalendarSlidingWindowSplit,
    *,
    sanity_check_fold_ids: Sequence[int] = DEFAULT_SANITY_CHECK_FOLD_IDS,
) -> tuple[pl.DataFrame, list[CvFoldSummaryRecord]]:
    sanity_set = set(sanity_check_fold_ids)
    role_frames: list[pl.DataFrame] = []
    summaries: list[CvFoldSummaryRecord] = []

    for fold_slice in splitter.iter_fold_slices(core_train_val_df):
        win = fold_slice.window
        train_sub = core_train_val_df[fold_slice.train_idx.tolist()]
        purged_sub = core_train_val_df[fold_slice.purged_idx.tolist()]
        val_sub = core_train_val_df[fold_slice.val_idx.tolist()]

        role_frames.append(_slice_role_frame(core_train_val_df, win.fold_id, FoldRole.TRAIN, fold_slice.train_idx))
        role_frames.append(_slice_role_frame(core_train_val_df, win.fold_id, FoldRole.PURGED, fold_slice.purged_idx))
        role_frames.append(_slice_role_frame(core_train_val_df, win.fold_id, FoldRole.VAL, fold_slice.val_idx))

        summaries.append(
            CvFoldSummaryRecord(
                fold_id=win.fold_id,
                is_sanity_check_fold=win.fold_id in sanity_set,
                train_start_date=win.train_start,
                train_end_date=win.train_end,
                purge_start_date=win.purge_start,
                purge_end_date=win.purge_end,
                val_start_date=win.val_start,
                val_end_date=win.val_end,
                train_calendar_days=(win.train_end - win.train_start).days + 1,
                purge_calendar_days=(win.purge_end - win.purge_start).days + 1,
                val_calendar_days=(win.val_end - win.val_start).days + 1,
                n_train_rows=train_sub.height,
                n_train_repos=int(train_sub["repo_name"].n_unique()),
                n_train_orgs=int(train_sub["org_name"].n_unique()),
                n_purged_rows=purged_sub.height,
                n_purged_repos=int(purged_sub["repo_name"].n_unique()) if not purged_sub.is_empty() else 0,
                n_purged_orgs=int(purged_sub["org_name"].n_unique()) if not purged_sub.is_empty() else 0,
                n_val_rows=val_sub.height,
                n_val_repos=int(val_sub["repo_name"].n_unique()),
                n_val_orgs=int(val_sub["org_name"].n_unique()),
                empirical_max_train_target_end_date=train_sub["target_end_date"].max(),
                empirical_min_val_origin_start_date=val_sub["origin_start_date"].min(),
            )
        )

    assignments_df = (
        pl.concat(role_frames, how="vertical")
        .select(list(CV_FOLD_ASSIGNMENTS_SCHEMA.keys()))
        .sort(["fold_id", "fold_role", "cv_row_idx"])
    )
    return assignments_df, summaries


def compute_fold_target_regime_diagnostics(
    core_train_val_df: pl.DataFrame,
    splitter: CalendarSlidingWindowSplit,
    *,
    weights: TpsWeights = TpsWeights(),
    sanity_check_fold_ids: Sequence[int] = DEFAULT_SANITY_CHECK_FOLD_IDS,
) -> pl.DataFrame:
    if (
        core_train_val_df.filter(pl.col("target_split_role") != "core_train_val").height > 0
        or core_train_val_df.filter(pl.col("straddles_pre_cutoff")).height > 0
    ):
        raise AssertionError("Fold target regime diagnostics restricted strictly to core_train_val")

    sanity_set = set(sanity_check_fold_ids)
    records: list[dict[str, Any]] = []
    for fold_slice in splitter.iter_fold_slices(core_train_val_df):
        win = fold_slice.window
        train_df = core_train_val_df[fold_slice.train_idx.tolist()]
        val_df = core_train_val_df[fold_slice.val_idx.tolist()]

        bounds = fit_tps_min_max_bounds(train_df, prefix="target_raw_")
        train_tps_df = compute_tps_from_bounds(train_df, bounds, prefix="target_raw_", weights=weights)
        val_tps_df = compute_tps_from_bounds(val_df, bounds, prefix="target_raw_", weights=weights)

        tr_pr = train_df["target_pr_merged_next_14d"].cast(pl.Float64).to_numpy()
        va_pr = val_df["target_pr_merged_next_14d"].cast(pl.Float64).to_numpy()
        tr_tps = train_tps_df["tps"].cast(pl.Float64).to_numpy()
        va_tps = val_tps_df["tps"].cast(pl.Float64).to_numpy()

        records.append(
            {
                "fold_id": win.fold_id,
                "is_sanity_check_fold": win.fold_id in sanity_set,
                "train_start_date": win.train_start,
                "train_end_date": win.train_end,
                "val_start_date": win.val_start,
                "val_end_date": win.val_end,
                "pr_train_p25": float(np.percentile(tr_pr, 25)),
                "pr_train_median": float(np.median(tr_pr)),
                "pr_train_p75": float(np.percentile(tr_pr, 75)),
                "pr_train_iqr": float(np.percentile(tr_pr, 75) - np.percentile(tr_pr, 25)),
                "pr_train_mean": float(np.mean(tr_pr)),
                "pr_val_p25": float(np.percentile(va_pr, 25)),
                "pr_val_median": float(np.median(va_pr)),
                "pr_val_p75": float(np.percentile(va_pr, 75)),
                "pr_val_iqr": float(np.percentile(va_pr, 75) - np.percentile(va_pr, 25)),
                "pr_val_mean": float(np.mean(va_pr)),
                "tps_train_p25": float(np.percentile(tr_tps, 25)),
                "tps_train_median": float(np.median(tr_tps)),
                "tps_train_p75": float(np.percentile(tr_tps, 75)),
                "tps_train_iqr": float(np.percentile(tr_tps, 75) - np.percentile(tr_tps, 25)),
                "tps_train_mean": float(np.mean(tr_tps)),
                "tps_val_p25": float(np.percentile(va_tps, 25)),
                "tps_val_median": float(np.median(va_tps)),
                "tps_val_p75": float(np.percentile(va_tps, 75)),
                "tps_val_iqr": float(np.percentile(va_tps, 75) - np.percentile(va_tps, 25)),
                "tps_val_mean": float(np.mean(va_tps)),
            }
        )
    return pl.DataFrame(records).sort("fold_id")
