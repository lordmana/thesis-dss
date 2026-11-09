"""Pure Polars expression builders for logins, bot levels, automation, and comments."""

from __future__ import annotations

import polars as pl

from software_team_performance.target_pipeline.config import (
    AUTOMATION_BODY_REGEX,
    AUTOMATION_BRANCH_PREFIXES,
    AUTOMATION_TITLE_REGEX,
    BOT_CONFIRMED_LOGINS,
    BOT_SUSPECTED_REGEX,
    COMMENT_PLACEHOLDERS,
    PipelineConfig,
)


def normalize_login_expr(col_name: str) -> pl.Expr:
    """Normalize user login: strip whitespace, lowercase, map empty and 'null' to None.

    REQ-FLG-01.

    Parameters
    ----------
    col_name:
        Name of the column containing raw GitHub login strings.

    Returns
    -------
    pl.Expr evaluating to nullable String.
    """
    norm = pl.col(col_name).str.strip_chars().str.to_lowercase()
    return (
        pl.when(norm.is_null() | norm.is_in(["", "null"]))
        .then(None)
        .otherwise(norm)
    )


def classify_bot_level_expr(
    norm_login_col: str,
    cfg: PipelineConfig = PipelineConfig(),
) -> pl.Expr:
    """Classify normalized login into bot level: confirmed, suspected, none, or missing.

    REQ-FLG-02.

    Parameters
    ----------
    norm_login_col:
        Name of the normalized login column.
    cfg:
        Pipeline configuration containing extra_bot_logins.

    Returns
    -------
    pl.Expr evaluating to non-null String in {'confirmed', 'suspected', 'none', 'missing'}.
    """
    col = pl.col(norm_login_col)
    confirmed_set = list(BOT_CONFIRMED_LOGINS | cfg.extra_bot_logins)
    is_confirmed = col.str.ends_with("[bot]") | col.is_in(confirmed_set)
    is_suspected = col.str.contains(BOT_SUSPECTED_REGEX)

    return (
        pl.when(col.is_null())
        .then(pl.lit("missing"))
        .when(is_confirmed)
        .then(pl.lit("confirmed"))
        .when(is_suspected)
        .then(pl.lit("suspected"))
        .otherwise(pl.lit("none"))
    )


def _clean_branch_prefix_match(col_name: str) -> pl.Expr:
    """Match branch name against AUTOMATION_BRANCH_PREFIXES after stripping refs/heads/."""
    clean = (
        pl.col(col_name)
        .str.to_lowercase()
        .str.replace(r"^refs/heads/", "")
    )
    checks = [clean.str.starts_with(prefix) for prefix in AUTOMATION_BRANCH_PREFIXES]
    expr = checks[0]
    for c in checks[1:]:
        expr = expr | c
    return expr.fill_null(False)


def automation_branch_expr(
    ref_col: str = "ref",
    head_ref_col: str = "head_ref",
) -> pl.Expr:
    """Detect automated dependency update or CI branches on ref or head_ref.

    REQ-FLG-03.

    Parameters
    ----------
    ref_col:
        Column name for git ref.
    head_ref_col:
        Column name for git head_ref.

    Returns
    -------
    pl.Expr evaluating to non-null Boolean.
    """
    return (
        _clean_branch_prefix_match(ref_col)
        | _clean_branch_prefix_match(head_ref_col)
    ).fill_null(False)


def automation_template_expr(
    title_col: str = "title",
    body_col: str = "body",
) -> pl.Expr:
    """Detect automated dependency update or bot templates in title or body.

    REQ-FLG-04.

    Parameters
    ----------
    title_col:
        Column name for PR/issue title.
    body_col:
        Column name for PR/issue/comment body.

    Returns
    -------
    pl.Expr evaluating to non-null Boolean.
    """
    is_title = pl.col(title_col).str.contains(AUTOMATION_TITLE_REGEX).fill_null(False)
    is_body = pl.col(body_col).str.contains(AUTOMATION_BODY_REGEX).fill_null(False)
    return (is_title | is_body).fill_null(False)


def valid_comment_expr(body_col: str = "body") -> pl.Expr:
    """Determine whether comment body is substantive after stripping HTML, code, URLs, and punctuation.

    REQ-FLG-05.

    Parameters
    ----------
    body_col:
        Column name for comment body.

    Returns
    -------
    pl.Expr evaluating to non-null Boolean.
    """
    col = pl.col(body_col)
    stripped = (
        col
        .str.replace_all(r"(?s)<!--.*?-->", "")
        .str.replace_all(r"(?s)```.*?```", "")
        .str.replace_all(r"https?://\S+", "")
        .str.replace_all(r"\s+", " ")
        .str.strip_chars(" \t\n\r.,!?:;\"'()[]{}-")
    )
    placeholders = list(COMMENT_PLACEHOLDERS)
    is_valid = (
        col.is_not_null()
        & (stripped.str.len_chars() > 1)
        & (~stripped.str.to_lowercase().is_in(placeholders))
    )
    return is_valid.fill_null(False)
