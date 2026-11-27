from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import polars as pl

from software_team_performance.extraction.schemas import (
    EXTRACTION_START_UTC,
    is_restricted_path,
    parse_utc_datetime,
)


@dataclass(frozen=True, slots=True)
class RepoIdentityResolution:
    excluded_repos: frozenset[str]
    alias_to_canonical: dict[str, str]
    canonical_to_aliases: dict[str, tuple[str, ...]]
    in_window_alias_pairs: tuple[tuple[str, str], ...]
    alias_table: pl.DataFrame


def _empty_alias_table() -> pl.DataFrame:
    return pl.DataFrame(
        schema={
            "alias_name": pl.String,
            "canonical_name": pl.String,
            "window_affected": pl.Boolean,
        }
    )


def validate_alias_mapping(alias_to_canonical: dict[str, str]) -> None:
    lower_aliases = [alias.lower() for alias in alias_to_canonical]
    if len(lower_aliases) != len(set(lower_aliases)):
        raise ValueError("Duplicate case-insensitive alias_name detected in alias map")
    lower_canonicals = {canonical.lower() for canonical in alias_to_canonical.values()}
    for alias, canonical in alias_to_canonical.items():
        if alias.lower() != canonical.lower() and alias.lower() in lower_canonicals:
            raise ValueError(f"Chained repository alias mapping detected for {alias!r}")


def load_repo_identity_audit(
    audit_csv_path: Path,
    window_start_utc: datetime = EXTRACTION_START_UTC,
) -> RepoIdentityResolution:
    if not audit_csv_path.exists() or is_restricted_path(audit_csv_path):
        return RepoIdentityResolution(
            excluded_repos=frozenset(),
            alias_to_canonical={},
            canonical_to_aliases={},
            in_window_alias_pairs=(),
            alias_table=_empty_alias_table(),
        )

    df_audit = pl.read_csv(audit_csv_path, infer_schema_length=2000)
    excluded: set[str] = set()
    alias_to_canonical: dict[str, str] = {}
    canonical_to_aliases_list: dict[str, list[str]] = {}
    in_window_pairs: list[tuple[str, str]] = []
    table_rows: list[dict[str, object]] = []

    for row in df_audit.to_dicts():
        repo = str(row.get("repo") or "").strip()
        canonical = str(row.get("canonical_name") or repo).strip()
        status = str(row.get("status") or "ok").strip()
        if not repo or is_restricted_path(repo) or is_restricted_path(canonical):
            continue
        if status != "ok":
            excluded.add(repo)
            excluded.add(canonical)
            continue

        if repo != canonical:
            alias_to_canonical[repo] = canonical
            canonical_to_aliases_list.setdefault(canonical, []).append(repo)

        window_affected = bool(row.get("window_affected", False))
        first_ts = parse_utc_datetime(str(row.get("ch_first_ts") or ""))
        if first_ts is not None and first_ts > window_start_utc and bool(row.get("has_gap", False)):
            window_affected = True

        raw_aliases = str(row.get("confirmed_aliases_detail") or "").strip()
        if raw_aliases:
            for item in raw_aliases.split(";"):
                alias = item.strip()
                if not alias or alias == canonical or is_restricted_path(alias):
                    continue
                alias_to_canonical[alias] = canonical
                canonical_to_aliases_list.setdefault(canonical, []).append(alias)
                table_rows.append(
                    {
                        "alias_name": alias,
                        "canonical_name": canonical,
                        "window_affected": window_affected,
                    }
                )
                if window_affected:
                    in_window_pairs.append((alias, canonical))

    validate_alias_mapping(alias_to_canonical)
    canonical_to_aliases = {
        canon: tuple(dict.fromkeys(items))
        for canon, items in sorted(canonical_to_aliases_list.items())
    }
    alias_table = pl.DataFrame(table_rows) if table_rows else _empty_alias_table()
    return RepoIdentityResolution(
        excluded_repos=frozenset(sorted(excluded)),
        alias_to_canonical=alias_to_canonical,
        canonical_to_aliases=canonical_to_aliases,
        in_window_alias_pairs=tuple(dict.fromkeys(in_window_pairs)),
        alias_table=alias_table,
    )


def apply_canonical_repo_mapping(
    lf: pl.LazyFrame,
    alias_to_canonical: dict[str, str],
) -> pl.LazyFrame:
    schema_names = set(lf.collect_schema().names())
    raw_col_expr = (
        pl.col("raw_repo_name")
        if "raw_repo_name" in schema_names
        else pl.col("repo_name").alias("raw_repo_name")
    )
    if alias_to_canonical:
        canonical_expr = (
            pl.col("repo_name")
            .replace_strict(alias_to_canonical, default=pl.col("repo_name"))
            .alias("repo_name")
        )
    else:
        canonical_expr = pl.col("repo_name")

    mapped = lf.with_columns(raw_col_expr, canonical_expr).with_columns(
        pl.col("repo_name").str.split("/").list.first().alias("org_name")
    )

    dedup_keys = [
        col
        for col in (
            "repo_name",
            "event_type",
            "actor_login",
            "created_at",
            "action",
            "number",
            "comment_id",
            "commit_id",
            "head_sha",
        )
        if col in set(mapped.collect_schema().names())
    ]
    if dedup_keys:
        mapped = mapped.unique(subset=dedup_keys, maintain_order=True)
    return mapped
