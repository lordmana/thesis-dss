from __future__ import annotations

import re
from typing import Collection, Final, overload

import polars as pl

from software_team_performance.target_pipeline.config import BOT_CONFIRMED_LOGINS
from software_team_performance.target_pipeline.flags import normalize_login_expr

EXTRA_CONFIRMED_CI_BOT_LOGINS: Final[frozenset[str]] = frozenset({
    "amplabjenkins",
    "ansibullbot",
    "ard-wg-gitbot",
    "autorestci",
    "aws-cdk-automation",
    "aws-sdk-java-automation",
    "aws-sdk-rust-ci",
    "aws-toolkit-automation",
    "bors",
    "botwoo",
    "cf-gitbot",
    "comment-bot-dev",
    "craterbot",
    "discoursebot",
    "dpebot",
    "elementarybot",
    "entitybot",
    "evrg-bot-webhook",
    "flathubbot",
    "gardener-ci-robot",
    "gardener-robot",
    "gardener-robot-ci-1",
    "gardener-robot-ci-2",
    "gardener-robot-ci-3",
    "govuk-ci",
    "guacbot",
    "id-jenkins",
    "jenkins-is-staging",
    "jenkins4kodi",
    "k8s-infra-cherrypick-robot",
    "k8s-triage-robot",
    "kibana-ci",
    "libbybot",
    "matticbot",
    "modernisation-platform-ci",
    "mulesoft-es-automation-onprem-jenkins",
    "oca-transbot",
    "ocpdocs-previewbot",
    "openshift-cherrypick-robot",
    "openshift-ci-robot",
    "openshift-merge-robot",
    "pdfjsbot",
    "rancherbot",
    "rspbot",
    "rustbot",
    "rzpcibot",
    "ti-srebot",
    "tityosbot",
    "vscodetriagebot",
    "vtexgithubbot",
    "yoshi-automation",
})

CURATED_BOT_LOGINS: Final[frozenset[str]] = frozenset(
    {login.lower() for login in BOT_CONFIRMED_LOGINS} | EXTRA_CONFIRMED_CI_BOT_LOGINS
)

BOT_SUFFIX_PATTERN: Final[str] = r"(?:\[bot\]|-bot|_bot)$"
_BOT_SUFFIX_RE: Final[re.Pattern[str]] = re.compile(BOT_SUFFIX_PATTERN)


def normalize_login_value(raw_login: str | None) -> str | None:
    if raw_login is None:
        return None
    cleaned = raw_login.strip().lower()
    if cleaned in ("", "null", "none"):
        return None
    return cleaned


def _merged_curated_bots(extra_bot_logins: Collection[str] = ()) -> frozenset[str]:
    if not extra_bot_logins:
        return CURATED_BOT_LOGINS
    normalized = {
        norm
        for item in extra_bot_logins
        if (norm := normalize_login_value(item)) is not None
    }
    return CURATED_BOT_LOGINS | normalized


def is_bot_login_expr(
    login_col: str | pl.Expr = "actor_login",
    extra_bot_logins: Collection[str] = (),
) -> pl.Expr:
    curated = sorted(_merged_curated_bots(extra_bot_logins))
    normalized = (
        normalize_login_expr(login_col)
        if isinstance(login_col, str)
        else login_col.cast(pl.String).str.strip_chars().str.to_lowercase()
    )
    return (
        normalized.is_not_null()
        & (
            normalized.str.ends_with("[bot]")
            | normalized.str.ends_with("-bot")
            | normalized.str.ends_with("_bot")
            | normalized.is_in(curated)
        )
    )


def classify_bot_match_reason_expr(
    login_col: str | pl.Expr = "actor_login",
    extra_bot_logins: Collection[str] = (),
) -> pl.Expr:
    curated = sorted(_merged_curated_bots(extra_bot_logins))
    normalized = (
        normalize_login_expr(login_col)
        if isinstance(login_col, str)
        else login_col.cast(pl.String).str.strip_chars().str.to_lowercase()
    )
    return (
        pl.when(normalized.is_null())
        .then(pl.lit(None, dtype=pl.String))
        .when(normalized.str.ends_with("[bot]"))
        .then(pl.lit("suffix_bracket_bot"))
        .when(normalized.str.ends_with("-bot"))
        .then(pl.lit("suffix_dash_bot"))
        .when(normalized.str.ends_with("_bot"))
        .then(pl.lit("suffix_underscore_bot"))
        .when(normalized.is_in(curated))
        .then(pl.lit("curated_ci_account"))
        .otherwise(pl.lit(None, dtype=pl.String))
    )


@overload
def is_contributor_bot(
    contributor_name: pl.Expr,
    extra_bot_logins: Collection[str] = (),
) -> pl.Expr: ...


@overload
def is_contributor_bot(
    contributor_name: str | None,
    extra_bot_logins: Collection[str] = (),
) -> bool: ...


def is_contributor_bot(
    contributor_name: str | None | pl.Expr,
    extra_bot_logins: Collection[str] = (),
) -> bool | pl.Expr:
    if isinstance(contributor_name, pl.Expr):
        return is_bot_login_expr(contributor_name, extra_bot_logins=extra_bot_logins)
    normalized = normalize_login_value(contributor_name)
    if normalized is None:
        return False
    if _BOT_SUFFIX_RE.search(normalized) is not None:
        return True
    return normalized in _merged_curated_bots(extra_bot_logins)


def filter_bot_events(
    frame: pl.DataFrame | pl.LazyFrame,
    login_col: str = "actor_login",
    extra_bot_logins: Collection[str] = (),
) -> pl.DataFrame | pl.LazyFrame:
    return frame.filter(~is_bot_login_expr(login_col, extra_bot_logins=extra_bot_logins))
