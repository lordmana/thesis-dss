"""Pipeline configuration and heuristic constants."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

from software_team_performance.target_pipeline.contracts import PipelineContractError


@dataclass(frozen=True)
class TpsWeights:
    """Weights for the Team Performance Score (TPS) composite index."""

    wq_cov: float = 0.60  # quality  = wq_cov * review_coverage + (1 - wq_cov) * review_depth
    wr_rej: float = 0.60  # rework   = wr_rej * review_rejection + (1 - wr_rej) * issue_reopen
    a_rework: float = 0.40  # tps_raw  = quality * (1 - a_rework * rework) - b_inflow * inflow_pressure
    b_inflow: float = 0.20

    def __post_init__(self) -> None:
        if not (0.0 <= self.wq_cov <= 1.0):
            raise PipelineContractError(f"wq_cov must be in [0, 1], got {self.wq_cov}")
        if not (0.0 <= self.wr_rej <= 1.0):
            raise PipelineContractError(f"wr_rej must be in [0, 1], got {self.wr_rej}")
        if self.a_rework < 0.0:
            raise PipelineContractError(f"a_rework must be >= 0, got {self.a_rework}")
        if self.b_inflow < 0.0:
            raise PipelineContractError(f"b_inflow must be >= 0, got {self.b_inflow}")


@dataclass(frozen=True)
class PipelineConfig:
    """Global configuration for the target pipeline."""

    window_start: date = date(2022, 1, 3)
    window_end: date = date(2025, 9, 22)
    min_hours: int = 165
    k_min_denom: int = 3
    tau_fixed: float = 0.5
    tau_hist_q: float = 0.60
    m_min_hist: int = 200
    dormant_exit_weeks: int | None = None
    weights: TpsWeights = field(default_factory=TpsWeights)
    extra_bot_logins: frozenset[str] = frozenset()
    rolling_window: int = 12
    acf_lags: tuple[int, ...] = (1, 2, 4)
    acf_min_pairs: int = 12
    sensitivity_seed: int = 20251107
    n_random_weights: int = 200
    k_sensitivity_values: tuple[int, ...] = (1, 3, 5)
    min_hours_report_values: tuple[int, ...] = (168, 165, 156)

    def __post_init__(self) -> None:
        if not isinstance(self.window_start, date) or self.window_start.weekday() != 0:
            raise PipelineContractError(
                f"window_start must be a Monday, got {self.window_start}"
            )
        if not isinstance(self.window_end, date) or self.window_end.weekday() != 0:
            raise PipelineContractError(
                f"window_end must be a Monday, got {self.window_end}"
            )
        if self.window_start > self.window_end:
            raise PipelineContractError(
                f"window_start ({self.window_start}) must be <= window_end ({self.window_end})"
            )
        if not (0 <= self.min_hours <= 168):
            raise PipelineContractError(
                f"min_hours must be between 0 and 168, got {self.min_hours}"
            )
        if self.k_min_denom < 1:
            raise PipelineContractError(
                f"k_min_denom must be >= 1, got {self.k_min_denom}"
            )
        if self.weights is not None:
            if not (0.0 <= self.weights.wq_cov <= 1.0):
                raise PipelineContractError(
                    f"weights.wq_cov must be in [0, 1], got {self.weights.wq_cov}"
                )
            if not (0.0 <= self.weights.wr_rej <= 1.0):
                raise PipelineContractError(
                    f"weights.wr_rej must be in [0, 1], got {self.weights.wr_rej}"
                )
            if self.weights.a_rework < 0.0:
                raise PipelineContractError(
                    f"weights.a_rework must be >= 0, got {self.weights.a_rework}"
                )
            if self.weights.b_inflow < 0.0:
                raise PipelineContractError(
                    f"weights.b_inflow must be >= 0, got {self.weights.b_inflow}"
                )


BOT_CONFIRMED_LOGINS: frozenset[str] = frozenset({
    "dependabot",
    "dependabot-preview",
    "renovate",
    "renovate-bot",
    "github-actions",
    "codecov",
    "codecov-io",
    "codecov-commenter",
    "snyk-bot",
    "greenkeeper",
    "imgbot",
    "allcontributors",
    "stale",
    "mergify",
    "pre-commit-ci",
    "sonarcloud",
    "netlify",
    "vercel",
    "coveralls",
    "k8s-ci-robot",
    "copilot",
})

BOT_SUSPECTED_REGEX: str = r"(bot$|[-_]bot([-_]|$)|^bot[-_])"
AUTOMATION_BRANCH_PREFIXES: tuple[str, ...] = (
    "dependabot/",
    "renovate/",
    "snyk/",
    "pre-commit-ci",
    "imgbot/",
)
AUTOMATION_TITLE_REGEX: str = (
    r"(?i)^(bump |build\(deps\)|chore\(deps\)|update dependency |\[snyk\]|\[pre-commit\.ci\])"
)
AUTOMATION_BODY_REGEX: str = (
    r"(?i)(dependabot will resolve|this pr was (automatically )?(generated|created) by|renovate bot|\bsnyk has created this pr\b)"
)
COMMENT_PLACEHOLDERS: frozenset[str] = frozenset({
    "fix",
    "update",
    "test",
    "wip",
    "done",
    "clean",
    "minor",
    "temp",
    "bug",
    "patch",
    "lgtm",
    "nit",
    "ok",
    "thanks",
})
SENTINEL_TIMESTAMPS: tuple[str, ...] = ("", "1970-01-01 00:00:00")
TIMESTAMP_FORMAT: str = "%Y-%m-%d %H:%M:%S"
