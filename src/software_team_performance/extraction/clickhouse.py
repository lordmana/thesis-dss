from __future__ import annotations

import codecs
import csv
import json
import os
import re
import shutil
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence
from urllib.parse import urlencode

import polars as pl
import requests
from tenacity import Retrying, retry_if_exception, stop_after_attempt, wait_exponential

from software_team_performance.extraction.schemas import (
    ACTIVITY_EVENT_TYPES,
    CLICKHOUSE_DEFAULT_USER,
    CLICKHOUSE_PLAY_URL,
    ClickHouseError,
    DEFAULT_MAX_CHUNK_ROWS,
    EXPORT_COLUMNS,
    EXPORT_COLUMN_SPECS,
    POPULARITY_EVENT_TYPES,
    TimeWindow,
    compute_extraction_signature,
    format_utc_clickhouse,
    is_restricted_path,
    validate_repo_fullname,
)

EXCEPTION_MARKER_RE = re.compile(r"(__exception__|Code:\s*\d+\.\s*DB::Exception)")
QUOTA_INTERVAL_RE = re.compile(
    r"Interval will end at (\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})",
    re.IGNORECASE,
)
QUOTA_TEXT_RE = re.compile(r"QUOTA_EXCEEDED|quota.*exceeded", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class LocalRepoCacheEntry:
    repo_name: str
    events_csv_path: Path
    popularity_csv_path: Path | None
    is_complete: bool


def build_github_api_headers(include_token: bool = True) -> dict[str, str]:
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "software-team-performance-step1/1.0",
    }
    if include_token:
        token = os.environ.get("GITHUB_TOKEN")
        if token:
            headers["Authorization"] = f"Bearer {token}"
    return headers


def format_clickhouse_array(values: Sequence[str]) -> str:
    escaped = []
    for item in values:
        safe = item.replace("\\", "\\\\").replace("'", "\\'")
        escaped.append(f"'{safe}'")
    return "[" + ",".join(escaped) + "]"


def build_explicit_select_clause() -> str:
    return ",\n    ".join(expr for _, expr in EXPORT_COLUMN_SPECS)


def build_events_chunk_query(
    repo_fullname: str,
    since_dt: datetime,
    until_dt: datetime,
    event_types: Sequence[str] = ACTIVITY_EVENT_TYPES,
    fmt: str = "CSVWithNames",
) -> tuple[str, dict[str, str]]:
    validate_repo_fullname(repo_fullname)
    if not event_types:
        raise ValueError("event_types must not be empty")
    if since_dt >= until_dt:
        raise ValueError("since_dt must be strictly earlier than until_dt")
    projection = build_explicit_select_clause()
    sql = (
        f"SELECT\n    {projection}\n"
        "FROM github_events\n"
        "WHERE repo_name = {repo:String}\n"
        "  AND event_type IN {types:Array(String)}\n"
        "  AND created_at >= {since:DateTime}\n"
        "  AND created_at < {until:DateTime}\n"
        "ORDER BY created_at ASC, event_type ASC, comment_id ASC\n"
        f"FORMAT {fmt}"
    )
    params = {
        "repo": repo_fullname,
        "types": format_clickhouse_array(event_types),
        "since": format_utc_clickhouse(since_dt),
        "until": format_utc_clickhouse(until_dt),
    }
    return sql, params


def build_multi_repo_events_query(
    repo_fullnames: Sequence[str],
    since_dt: datetime,
    until_dt: datetime,
    event_types: Sequence[str] = ACTIVITY_EVENT_TYPES,
    fmt: str = "CSVWithNames",
) -> tuple[str, dict[str, str]]:
    if not repo_fullnames:
        raise ValueError("repo_fullnames must not be empty")
    for repo in repo_fullnames:
        validate_repo_fullname(repo)
    if not event_types:
        raise ValueError("event_types must not be empty")
    if since_dt >= until_dt:
        raise ValueError("since_dt must be strictly earlier than until_dt")
    projection = build_explicit_select_clause()
    sql = (
        f"SELECT\n    {projection}\n"
        "FROM github_events\n"
        "WHERE repo_name IN {repos:Array(String)}\n"
        "  AND event_type IN {types:Array(String)}\n"
        "  AND created_at >= {since:DateTime}\n"
        "  AND created_at < {until:DateTime}\n"
        "ORDER BY repo_name ASC, created_at ASC, event_type ASC, comment_id ASC\n"
        f"FORMAT {fmt}"
    )
    params = {
        "repos": format_clickhouse_array(repo_fullnames),
        "types": format_clickhouse_array(event_types),
        "since": format_utc_clickhouse(since_dt),
        "until": format_utc_clickhouse(until_dt),
    }
    return sql, params


def build_multi_repo_popularity_query(
    repo_fullnames: Sequence[str],
    since_dt: datetime,
    until_dt: datetime,
    event_types: Sequence[str] = POPULARITY_EVENT_TYPES,
    fmt: str = "CSVWithNames",
) -> tuple[str, dict[str, str]]:
    if not repo_fullnames:
        raise ValueError("repo_fullnames must not be empty")
    for repo in repo_fullnames:
        validate_repo_fullname(repo)
    if since_dt >= until_dt:
        raise ValueError("since_dt must be strictly earlier than until_dt")
    sql = (
        "SELECT\n"
        "    repo_name,\n"
        "    event_type,\n"
        "    toDate(created_at) AS date,\n"
        "    count() AS event_count\n"
        "FROM github_events\n"
        "WHERE repo_name IN {repos:Array(String)}\n"
        "  AND event_type IN {types:Array(String)}\n"
        "  AND created_at >= {since:DateTime}\n"
        "  AND created_at < {until:DateTime}\n"
        "GROUP BY repo_name, event_type, date\n"
        "ORDER BY repo_name ASC, date ASC, event_type ASC\n"
        f"FORMAT {fmt}"
    )
    params = {
        "repos": format_clickhouse_array(repo_fullnames),
        "types": format_clickhouse_array(event_types),
        "since": format_utc_clickhouse(since_dt),
        "until": format_utc_clickhouse(until_dt),
    }
    return sql, params


def build_pre_cutoff_org_ranking_query(
    org_names: Sequence[str],
    start_dt: datetime,
    cutoff_dt: datetime,
    event_types: Sequence[str] = ACTIVITY_EVENT_TYPES,
) -> tuple[str, dict[str, str]]:
    if not org_names:
        raise ValueError("org_names must not be empty")
    prefix_clauses = []
    for org in org_names:
        if is_restricted_path(org) or not re.match(r"^[A-Za-z0-9._-]+$", org):
            raise ValueError(f"Invalid organisation name: {org!r}")
        prefix_clauses.append(f"startsWith(repo_name, '{org}/')")
    or_expr = " OR ".join(prefix_clauses)
    sql = (
        "SELECT\n"
        "    splitByChar('/', repo_name)[1] AS org_name,\n"
        "    uniqExact(actor_login) AS pre_cutoff_contributors,\n"
        "    count() AS pre_cutoff_events\n"
        "FROM github_events\n"
        f"WHERE event_type IN {{types:Array(String)}}\n"
        f"  AND ({or_expr})\n"
        "  AND created_at >= {since:DateTime}\n"
        "  AND created_at < {until:DateTime}\n"
        "GROUP BY org_name\n"
        "FORMAT JSONEachRow"
    )
    params = {
        "types": format_clickhouse_array(event_types),
        "since": format_utc_clickhouse(start_dt),
        "until": format_utc_clickhouse(cutoff_dt),
    }
    return sql, params


def build_pre_cutoff_repo_ranking_query(
    repo_fullnames: Sequence[str],
    start_dt: datetime,
    cutoff_dt: datetime,
    horizon_end_dt: datetime,
    event_types: Sequence[str] = ACTIVITY_EVENT_TYPES,
) -> tuple[str, dict[str, str]]:
    if not repo_fullnames:
        raise ValueError("repo_fullnames must not be empty")
    for repo in repo_fullnames:
        validate_repo_fullname(repo)
    sql = (
        "SELECT\n"
        "    repo_name,\n"
        "    uniqExactIf(actor_login, created_at < {cutoff:DateTime}) AS pre_cutoff_contributors,\n"
        "    countIf(created_at < {cutoff:DateTime}) AS pre_cutoff_events,\n"
        "    count() AS full_horizon_events\n"
        "FROM github_events\n"
        "WHERE event_type IN {types:Array(String)}\n"
        "  AND repo_name IN {repos:Array(String)}\n"
        "  AND created_at >= {since:DateTime}\n"
        "  AND created_at < {until:DateTime}\n"
        "GROUP BY repo_name\n"
        "FORMAT JSONEachRow"
    )
    params = {
        "repos": format_clickhouse_array(repo_fullnames),
        "types": format_clickhouse_array(event_types),
        "since": format_utc_clickhouse(start_dt),
        "cutoff": format_utc_clickhouse(cutoff_dt),
        "until": format_utc_clickhouse(horizon_end_dt),
    }
    return sql, params


def classify_clickhouse_error(
    text: str,
    status_code: int | None,
    exc_code: str | None,
) -> tuple[bool, bool, bool, datetime | None]:
    upper = text.upper()
    quota_exceeded = (
        exc_code == "201"
        or "QUOTA_EXCEEDED" in upper
        or bool(QUOTA_TEXT_RE.search(text))
    )
    retry_after_ts: datetime | None = None
    if quota_exceeded:
        match = QUOTA_INTERVAL_RE.search(text)
        if match:
            try:
                parsed = datetime.strptime(match.group(1), "%Y-%m-%d %H:%M:%S")
                retry_after_ts = parsed.replace(tzinfo=UTC)
            except ValueError:
                retry_after_ts = None

    too_large = (
        exc_code in {"396", "158", "159", "241"}
        or "TOO_MANY_ROWS" in upper
        or "TOO_MANY_BYTES" in upper
        or "TOO_MANY_ROWS_OR_BYTES" in upper
        or "TIMEOUT_EXCEEDED" in upper
        or "MEMORY_LIMIT_EXCEEDED" in upper
        or "LIMIT FOR RESULT EXCEEDED" in upper
    )
    if quota_exceeded:
        retryable = False
    else:
        retryable = (
            status_code in {429, 500, 502, 503, 504}
            or exc_code in {"209", "210"}
        )
    return retryable, too_large, quota_exceeded, retry_after_ts


def inspect_response_for_clickhouse_exception(
    text: str,
    headers: dict[str, str] | None = None,
) -> None:
    lower_headers = {k.lower(): v for k, v in (headers or {}).items()}
    exc_code = lower_headers.get("x-clickhouse-exception-code")
    if exc_code:
        retryable, too_large, quota_exceeded, retry_after_ts = classify_clickhouse_error(
            text, 200, exc_code
        )
        raise ClickHouseError(
            f"ClickHouse header exception {exc_code}: {text[:240]}",
            status_code=200,
            exception_code=exc_code,
            retryable=retryable,
            too_large=too_large,
            quota_exceeded=quota_exceeded,
            retry_after_ts=retry_after_ts,
        )
    match = EXCEPTION_MARKER_RE.search(text)
    if match:
        code_match = re.search(r"Code:\s*(\d+)\.\s*DB::Exception", text)
        detected_code = code_match.group(1) if code_match else None
        snippet = text[max(0, match.start() - 40) : match.start() + 260]
        retryable, too_large, quota_exceeded, retry_after_ts = classify_clickhouse_error(
            snippet, 200, detected_code
        )
        raise ClickHouseError(
            f"ClickHouse embedded exception: {snippet.strip()}",
            status_code=200,
            exception_code=detected_code,
            retryable=retryable,
            too_large=too_large,
            quota_exceeded=quota_exceeded,
            retry_after_ts=retry_after_ts,
        )


def iter_decoded_lines(chunk_iter: Iterator[bytes], encoding: str = "utf-8") -> Iterator[str]:
    csv.field_size_limit(10 * 1024 * 1024)
    decoder = codecs.getincrementaldecoder(encoding)(errors="replace")
    buffer = ""
    for chunk in chunk_iter:
        if not chunk:
            continue
        buffer += decoder.decode(chunk, final=False)
        lines = buffer.splitlines(keepends=True)
        if lines:
            if lines[-1].endswith(("\n", "\r")):
                buffer = ""
                yield from lines
            else:
                buffer = lines.pop()
                yield from lines
    buffer += decoder.decode(b"", final=True)
    if buffer:
        yield from buffer.splitlines(keepends=True)


def split_window_in_half(window: TimeWindow) -> tuple[TimeWindow, TimeWindow]:
    total_sec = (window.until_dt - window.since_dt).total_seconds()
    if total_sec > 2:
        mid_dt = window.since_dt + timedelta(seconds=int(total_sec // 2))
        return (
            TimeWindow(window.since_dt, mid_dt, event_types=window.event_types),
            TimeWindow(mid_dt, window.until_dt, event_types=window.event_types),
        )
    if len(window.event_types) > 1:
        mid_idx = len(window.event_types) // 2
        return (
            TimeWindow(window.since_dt, window.until_dt, event_types=window.event_types[:mid_idx]),
            TimeWindow(window.since_dt, window.until_dt, event_types=window.event_types[mid_idx:]),
        )
    raise RuntimeError(f"Cannot subdivide TimeWindow {window.window_id}")


class RepoExtractionManifest:
    def __init__(self, manifest_path: Path, signature: str) -> None:
        self.manifest_path = manifest_path
        self.signature = signature
        self.windows: dict[str, dict[str, Any]] = {}
        self.load()

    def load(self) -> None:
        if not self.manifest_path.exists():
            return
        try:
            payload = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            if payload.get("signature") == self.signature:
                self.windows = dict(payload.get("windows") or {})
            else:
                self.windows = {}
        except (OSError, ValueError):
            self.windows = {}

    def save(self) -> None:
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.manifest_path.with_suffix(".json.tmp")
        payload = {
            "signature": self.signature,
            "updated_at": datetime.now(UTC).isoformat(),
            "windows": self.windows,
        }
        tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp_path, self.manifest_path)

    def is_done(self, window_id: str) -> bool:
        return self.windows.get(window_id, {}).get("status") == "done"

    def mark_done(self, window_id: str, file_path: Path, rows: int) -> None:
        self.windows[window_id] = {
            "status": "done",
            "file_path": str(file_path),
            "rows": rows,
            "finished_at": datetime.now(UTC).isoformat(),
        }
        self.save()


def _is_retryable_ch_exception(exc: BaseException) -> bool:
    return isinstance(exc, ClickHouseError) and exc.retryable and not exc.quota_exceeded and not exc.too_large


class ClickHouseHttpClient:
    def __init__(
        self,
        base_url: str = CLICKHOUSE_PLAY_URL,
        user: str = CLICKHOUSE_DEFAULT_USER,
        timeout: int = 90,
        max_retries: int = 4,
        min_interval_sec: float = 0.4,
        session: requests.Session | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.base_url = base_url
        self.user = user
        self.timeout = timeout
        self.max_retries = max_retries
        self.min_interval_sec = min_interval_sec
        self.session = session or requests.Session()
        self.sleep_fn = sleep_fn
        self._last_request_ts: float | None = None

    def _throttle(self) -> None:
        if self._last_request_ts is not None and self.min_interval_sec > 0:
            elapsed = time.monotonic() - self._last_request_ts
            if elapsed < self.min_interval_sec:
                self.sleep_fn(self.min_interval_sec - elapsed)
        self._last_request_ts = time.monotonic()

    def build_url(self, params: dict[str, str] | None = None) -> str:
        query_dict: dict[str, str] = {"user": self.user}
        if params:
            for key, val in params.items():
                param_key = key if key.startswith("param_") else f"param_{key}"
                query_dict[param_key] = str(val)
        sep = "&" if "?" in self.base_url else "?"
        return f"{self.base_url}{sep}{urlencode(query_dict)}"

    def query_text(self, sql: str, params: dict[str, str] | None = None) -> str:
        url = self.build_url(params)
        retryer = Retrying(
            stop=stop_after_attempt(self.max_retries),
            wait=wait_exponential(multiplier=1.0, min=0.5, max=8.0),
            retry=retry_if_exception(_is_retryable_ch_exception),
            sleep=self.sleep_fn,
            reraise=True,
        )
        for attempt in retryer:
            with attempt:
                self._throttle()
                try:
                    resp = self.session.post(url, data=sql.encode("utf-8"), timeout=self.timeout)
                except requests.RequestException as exc:
                    raise ClickHouseError(f"Network error: {exc}", retryable=True) from exc
                if resp.status_code != 200:
                    exc_code = resp.headers.get("X-ClickHouse-Exception-Code")
                    retryable, too_large, quota_exceeded, retry_after_ts = classify_clickhouse_error(
                        resp.text, resp.status_code, exc_code
                    )
                    raise ClickHouseError(
                        f"ClickHouse HTTP {resp.status_code}: {resp.text[:240]}",
                        status_code=resp.status_code,
                        exception_code=exc_code,
                        retryable=retryable,
                        too_large=too_large,
                        quota_exceeded=quota_exceeded,
                        retry_after_ts=retry_after_ts,
                    )
                inspect_response_for_clickhouse_exception(resp.text, dict(resp.headers))
                return resp.text
        raise RuntimeError("Unreachable ClickHouse retry state")

    def query_json_rows(self, sql: str, params: dict[str, str] | None = None) -> list[dict[str, Any]]:
        raw = self.query_text(sql, params)
        rows: list[dict[str, Any]] = []
        for line in raw.splitlines():
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
        return rows


def query_pre_cutoff_org_stats(
    client: ClickHouseHttpClient,
    org_names: Sequence[str],
    start_dt: datetime,
    cutoff_dt: datetime,
    batch_size: int = 40,
) -> pl.DataFrame:
    records: list[dict[str, Any]] = []
    safe_orgs = [org for org in org_names if not is_restricted_path(org)]
    for idx in range(0, len(safe_orgs), batch_size):
        batch = safe_orgs[idx : idx + batch_size]
        sql, params = build_pre_cutoff_org_ranking_query(batch, start_dt, cutoff_dt)
        records.extend(client.query_json_rows(sql, params))
    if not records:
        return pl.DataFrame(
            schema={
                "org_name": pl.String,
                "pre_cutoff_contributors": pl.Int64,
                "pre_cutoff_events": pl.Int64,
            }
        )
    return pl.DataFrame(records).select(
        pl.col("org_name").cast(pl.String),
        pl.col("pre_cutoff_contributors").cast(pl.Int64),
        pl.col("pre_cutoff_events").cast(pl.Int64),
    )


def query_pre_cutoff_repo_stats(
    client: ClickHouseHttpClient,
    repo_fullnames: Sequence[str],
    start_dt: datetime,
    cutoff_dt: datetime,
    horizon_end_dt: datetime,
    batch_size: int = 450,
) -> pl.DataFrame:
    records: list[dict[str, Any]] = []
    safe_repos = [repo for repo in repo_fullnames if not is_restricted_path(repo)]
    for idx in range(0, len(safe_repos), batch_size):
        batch = safe_repos[idx : idx + batch_size]
        sql, params = build_pre_cutoff_repo_ranking_query(batch, start_dt, cutoff_dt, horizon_end_dt)
        records.extend(client.query_json_rows(sql, params))
    if not records:
        return pl.DataFrame(
            schema={
                "repo_name": pl.String,
                "pre_cutoff_contributors": pl.Int64,
                "pre_cutoff_events": pl.Int64,
                "full_horizon_events": pl.Int64,
            }
        )
    return pl.DataFrame(records).select(
        pl.col("repo_name").cast(pl.String),
        pl.col("pre_cutoff_contributors").cast(pl.Int64),
        pl.col("pre_cutoff_events").cast(pl.Int64),
        pl.col("full_horizon_events").cast(pl.Int64),
    )


def _infer_repo_fullname_from_csv_path(csv_path: Path) -> str | None:
    org_dir_name = csv_path.parent.name
    prefix = f"{org_dir_name}_"
    if not csv_path.stem.startswith(prefix):
        return None
    repo_slug = csv_path.stem[len(prefix) :]
    if not repo_slug:
        return None
    candidate = f"{org_dir_name}/{repo_slug}"
    if is_restricted_path(candidate):
        return None
    return candidate


def _is_chunk_manifest_complete(csv_path: Path) -> bool:
    chunks_dir = csv_path.parent / f"._chunks_{csv_path.stem}"
    manifest_file = chunks_dir / "_manifest.json"
    if manifest_file.exists() and not is_restricted_path(manifest_file):
        try:
            data = json.loads(manifest_file.read_text(encoding="utf-8"))
            windows = data.get("windows") or {}
            if windows and all(w.get("status") == "done" for w in windows.values()):
                return True
        except (OSError, ValueError):
            pass
    completed_marker = csv_path.parent / ".completed"
    return completed_marker.exists() and csv_path.stat().st_size > 0


def discover_local_repo_cache(raw_dirs: Sequence[Path]) -> dict[str, LocalRepoCacheEntry]:
    discovered: dict[str, LocalRepoCacheEntry] = {}
    for base_dir in raw_dirs:
        if not base_dir.exists() or is_restricted_path(base_dir):
            continue
        for root, dirs, files in base_dir.walk():
            dirs[:] = [
                d
                for d in sorted(dirs)
                if not is_restricted_path(d)
                and not d.startswith("._chunks_")
                and d not in {"_cache", "_logs"}
            ]
            for fn in sorted(files):
                if (
                    is_restricted_path(fn)
                    or not fn.endswith(".csv")
                    or fn.endswith("_selection_manifest.csv")
                    or fn.endswith("_popularity_daily.csv")
                    or fn == "_archive_coverage_daily.csv"
                ):
                    continue
                csv_path = root / fn
                if csv_path.stat().st_size == 0:
                    continue
                repo_fullname = _infer_repo_fullname_from_csv_path(csv_path)
                if repo_fullname is None:
                    continue
                complete = _is_chunk_manifest_complete(csv_path)
                if not complete:
                    continue
                pop_candidate = root / f"{csv_path.stem}_popularity_daily.csv"
                pop_path = (
                    pop_candidate
                    if pop_candidate.exists()
                    and not is_restricted_path(pop_candidate)
                    and pop_candidate.stat().st_size > 0
                    else None
                )
                discovered[repo_fullname] = LocalRepoCacheEntry(
                    repo_name=repo_fullname,
                    events_csv_path=csv_path,
                    popularity_csv_path=pop_path,
                    is_complete=True,
                )
    return discovered


def plan_incremental_repo_fetches(
    required_repos: Sequence[str],
    local_cache: dict[str, LocalRepoCacheEntry],
) -> list[str]:
    missing: list[str] = []
    for repo in dict.fromkeys(required_repos):
        if is_restricted_path(repo):
            continue
        entry = local_cache.get(repo)
        if entry is None or not entry.is_complete or not entry.events_csv_path.exists():
            missing.append(repo)
    return missing


def assemble_chunk_csvs(chunk_files: Sequence[Path], final_csv_path: Path) -> int:
    final_csv_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = final_csv_path.with_suffix(".csv.tmp")
    wrote_header = False
    total_rows = 0
    with tmp_path.open("w", encoding="utf-8", newline="") as out_f:
        for chunk_path in chunk_files:
            with chunk_path.open("r", encoding="utf-8", newline="") as in_f:
                header = in_f.readline()
                if not header:
                    continue
                if not wrote_header:
                    out_f.write(header if header.endswith("\n") else f"{header}\n")
                    wrote_header = True
                remainder_pos = in_f.tell()
                reader = csv.reader(in_f)
                chunk_rows = sum(1 for row in reader if any(cell.strip() for cell in row))
                if chunk_rows > 0:
                    in_f.seek(remainder_pos)
                    shutil.copyfileobj(in_f, out_f, length=65536)
                    total_rows += chunk_rows
        if not wrote_header:
            out_f.write(",".join(f'"{col}"' for col in EXPORT_COLUMNS) + "\n")
    os.replace(tmp_path, final_csv_path)
    return total_rows


def _stream_popularity_batch(
    client: ClickHouseHttpClient,
    repos: Sequence[str],
    since_dt: datetime,
    until_dt: datetime,
    output_root: Path,
) -> dict[str, Path]:
    needing: list[str] = []
    resolved: dict[str, Path] = {}
    for repo in repos:
        owner, slug = repo.split("/", 1)
        org_dir = output_root / owner
        org_dir.mkdir(parents=True, exist_ok=True)
        pop_path = org_dir / f"{owner}_{slug}_popularity_daily.csv"
        if pop_path.exists() and pop_path.stat().st_size > 0:
            resolved[repo] = pop_path
        else:
            needing.append(repo)

    if not needing:
        return resolved

    header_line = '"repo_name","event_type","date","event_count"\n'
    last_exc: Exception | None = None
    for attempt in range(1, client.max_retries + 1):
        handles: dict[str, tuple[Any, Any, Path, Path]] = {}
        try:
            for repo in needing:
                owner, slug = repo.split("/", 1)
                org_dir = output_root / owner
                final_p = org_dir / f"{owner}_{slug}_popularity_daily.csv"
                part_p = final_p.with_suffix(".csv.part")
                fh = part_p.open("w", encoding="utf-8", newline="")
                fh.write(header_line)
                handles[repo] = (fh, csv.writer(fh), part_p, final_p)

            sql, params = build_multi_repo_popularity_query(needing, since_dt, until_dt)
            url = client.build_url(params)
            client._throttle()
            with client.session.post(
                url,
                data=sql.encode("utf-8"),
                timeout=client.timeout,
                stream=True,
            ) as resp:
                if resp.status_code != 200:
                    exc_code = resp.headers.get("X-ClickHouse-Exception-Code")
                    retryable, too_large, quota_exceeded, retry_after_ts = classify_clickhouse_error(
                        resp.text[:240], resp.status_code, exc_code
                    )
                    raise ClickHouseError(
                        f"Popularity stream HTTP {resp.status_code}: {resp.text[:240]}",
                        status_code=resp.status_code,
                        exception_code=exc_code,
                        retryable=retryable,
                        too_large=too_large,
                        quota_exceeded=quota_exceeded,
                        retry_after_ts=retry_after_ts,
                    )
                inspect_response_for_clickhouse_exception("", dict(resp.headers))
                tail_buffer = ""

                def byte_chunks() -> Iterator[bytes]:
                    nonlocal tail_buffer
                    for chunk in resp.iter_content(chunk_size=65536):
                        if chunk:
                            decoded = chunk.decode("utf-8", errors="replace")
                            tail_buffer = (tail_buffer + decoded)[-4096:]
                            yield chunk
                    inspect_response_for_clickhouse_exception(tail_buffer)

                reader = csv.reader(iter_decoded_lines(byte_chunks()))
                next(reader, None)
                for row in reader:
                    if row:
                        r_name = row[0].strip()
                        if r_name in handles:
                            handles[r_name][1].writerow(row)

            for repo, (fh, _, part_p, final_p) in handles.items():
                fh.close()
                os.replace(part_p, final_p)
                resolved[repo] = final_p
            return resolved
        except requests.RequestException as exc:
            last_exc = exc
            for fh, _, part_p, _ in handles.values():
                fh.close()
                if part_p.exists():
                    part_p.unlink()
            if attempt < client.max_retries:
                client.sleep_fn(float(attempt))
                continue
            raise ClickHouseError(f"Popularity stream network failure: {exc}", retryable=True) from exc
        except Exception:
            for fh, _, part_p, _ in handles.values():
                fh.close()
                if part_p.exists():
                    part_p.unlink()
            raise
    raise ClickHouseError(f"Popularity stream exhausted retries: {last_exc}", retryable=True)


def _stream_events_batch(
    client: ClickHouseHttpClient,
    batch_repos: Sequence[str],
    since_dt: datetime,
    until_dt: datetime,
    output_root: Path,
) -> dict[str, Path]:
    header_line = ",".join(f'"{col}"' for col in EXPORT_COLUMNS) + "\n"
    repo_state: dict[str, dict[str, Any]] = {}
    for repo in batch_repos:
        owner, slug = repo.split("/", 1)
        org_dir = output_root / owner
        work_dir = org_dir / f"._chunks_{owner}_{slug}"
        work_dir.mkdir(parents=True, exist_ok=True)
        sig = compute_extraction_signature(repo, since_dt, until_dt)
        manifest = RepoExtractionManifest(work_dir / "_manifest.json", sig)
        repo_state[repo] = {
            "org_dir": org_dir,
            "stem": f"{owner}_{slug}",
            "work_dir": work_dir,
            "manifest": manifest,
            "chunks": [],
        }

    queue: list[TimeWindow] = [TimeWindow(since_dt, until_dt)]
    while queue:
        win = queue.pop(0)
        pending_repos: list[str] = []
        for repo in batch_repos:
            st = repo_state[repo]
            chunk_path = st["work_dir"] / f"{win.window_id}.csv"
            if st["manifest"].is_done(win.window_id) and chunk_path.exists():
                st["chunks"].append(chunk_path)
            else:
                pending_repos.append(repo)

        if not pending_repos:
            continue

        split_triggered = False
        for attempt in range(1, 3):
            handles: dict[str, dict[str, Any]] = {}
            try:
                for repo in pending_repos:
                    st = repo_state[repo]
                    chunk_path = st["work_dir"] / f"{win.window_id}.csv"
                    part_path = chunk_path.with_suffix(".csv.part")
                    fh = part_path.open("w", encoding="utf-8", newline="")
                    fh.write(header_line)
                    handles[repo] = {
                        "fh": fh,
                        "writer": csv.writer(fh),
                        "part_path": part_path,
                        "chunk_path": chunk_path,
                        "rows": 0,
                    }

                sql, params = build_multi_repo_events_query(
                    pending_repos, win.since_dt, win.until_dt, win.event_types
                )
                url = client.build_url(params)
                client._throttle()
                with client.session.post(
                    url,
                    data=sql.encode("utf-8"),
                    timeout=client.timeout,
                    stream=True,
                ) as resp:
                    if resp.status_code != 200:
                        exc_code = resp.headers.get("X-ClickHouse-Exception-Code")
                        retryable, too_large, quota_exceeded, retry_after_ts = classify_clickhouse_error(
                            resp.text[:240], resp.status_code, exc_code
                        )
                        raise ClickHouseError(
                            f"Events stream HTTP {resp.status_code}: {resp.text[:240]}",
                            status_code=resp.status_code,
                            exception_code=exc_code,
                            retryable=retryable,
                            too_large=too_large,
                            quota_exceeded=quota_exceeded,
                            retry_after_ts=retry_after_ts,
                        )
                    inspect_response_for_clickhouse_exception("", dict(resp.headers))
                    tail_buffer = ""

                    def byte_chunks() -> Iterator[bytes]:
                        nonlocal tail_buffer
                        for chunk in resp.iter_content(chunk_size=65536):
                            if chunk:
                                decoded = chunk.decode("utf-8", errors="replace")
                                tail_buffer = (tail_buffer + decoded)[-4096:]
                                yield chunk
                        inspect_response_for_clickhouse_exception(tail_buffer)

                    reader = csv.reader(iter_decoded_lines(byte_chunks()))
                    next(reader, None)
                    for row in reader:
                        if row:
                            r_name = row[0].strip()
                            if r_name in handles:
                                handles[r_name]["writer"].writerow(row)
                                handles[r_name]["rows"] += 1

                for repo, h in handles.items():
                    h["fh"].close()
                    os.replace(h["part_path"], h["chunk_path"])
                    st = repo_state[repo]
                    st["manifest"].mark_done(win.window_id, h["chunk_path"], h["rows"])
                    st["chunks"].append(h["chunk_path"])
                break

            except ClickHouseError as err:
                for h in handles.values():
                    h["fh"].close()
                    if h["part_path"].exists():
                        h["part_path"].unlink()
                if err.quota_exceeded:
                    raise
                if err.too_large:
                    w1, w2 = split_window_in_half(win)
                    queue.insert(0, w2)
                    queue.insert(0, w1)
                    split_triggered = True
                    break
                if err.retryable and attempt == 1:
                    client.sleep_fn(1.5)
                    continue
                if (win.until_dt - win.since_dt).total_seconds() > 3600:
                    w1, w2 = split_window_in_half(win)
                    queue.insert(0, w2)
                    queue.insert(0, w1)
                    split_triggered = True
                    break
                raise
            except requests.RequestException as req_err:
                for h in handles.values():
                    h["fh"].close()
                    if h["part_path"].exists():
                        h["part_path"].unlink()
                if attempt == 1:
                    client.sleep_fn(1.5)
                    continue
                if (win.until_dt - win.since_dt).total_seconds() > 3600:
                    w1, w2 = split_window_in_half(win)
                    queue.insert(0, w2)
                    queue.insert(0, w1)
                    split_triggered = True
                    break
                raise ClickHouseError(f"Events stream network drop: {req_err}", retryable=True) from req_err
            except Exception:
                for h in handles.values():
                    h["fh"].close()
                    if h["part_path"].exists():
                        h["part_path"].unlink()
                raise

        if split_triggered:
            continue

    assembled: dict[str, Path] = {}
    for repo, st in repo_state.items():
        final_csv = st["org_dir"] / f"{st['stem']}.csv"
        assemble_chunk_csvs(st["chunks"], final_csv)
        assembled[repo] = final_csv
    return assembled


def group_repos_into_stream_batches(
    repos: Sequence[str],
    expected_events_by_repo: dict[str, int],
    max_batch_rows: int = DEFAULT_MAX_CHUNK_ROWS,
) -> list[list[str]]:
    batches: list[list[str]] = []
    current: list[str] = []
    current_rows = 0
    for repo in repos:
        est = max(1, int(expected_events_by_repo.get(repo, 25_000)))
        if est >= max_batch_rows:
            if current:
                batches.append(current)
                current = []
                current_rows = 0
            batches.append([repo])
        elif current and (current_rows + est > max_batch_rows):
            batches.append(current)
            current = [repo]
            current_rows = est
        else:
            current.append(repo)
            current_rows += est
    if current:
        batches.append(current)
    return batches


def fetch_missing_repositories(
    client: ClickHouseHttpClient,
    missing_repos: Sequence[str],
    expected_events_by_repo: dict[str, int],
    since_dt: datetime,
    until_dt: datetime,
    output_root: Path,
    max_batch_rows: int = 85_000,
) -> dict[str, LocalRepoCacheEntry]:
    if not missing_repos:
        return {}
    output_root.mkdir(parents=True, exist_ok=True)
    popularity_map: dict[str, Path] = {}
    for idx in range(0, len(missing_repos), 40):
        sub = missing_repos[idx : idx + 40]
        popularity_map.update(_stream_popularity_batch(client, sub, since_dt, until_dt, output_root))

    batches = group_repos_into_stream_batches(
        missing_repos, expected_events_by_repo, max_batch_rows=max_batch_rows
    )
    fetched: dict[str, LocalRepoCacheEntry] = {}
    total_batches = len(batches)
    for idx, batch in enumerate(batches, start=1):
        print(
            f"[stp-step1] streaming batch {idx}/{total_batches} ({len(batch)} repos)",
            file=sys.stderr,
            flush=True,
        )
        events_map = _stream_events_batch(client, batch, since_dt, until_dt, output_root)
        for repo, csv_path in events_map.items():
            fetched[repo] = LocalRepoCacheEntry(
                repo_name=repo,
                events_csv_path=csv_path,
                popularity_csv_path=popularity_map.get(repo),
                is_complete=True,
            )
    return fetched
