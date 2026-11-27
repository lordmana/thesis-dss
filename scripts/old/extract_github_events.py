from __future__ import annotations

import argparse
import codecs
import csv
import hashlib
import json
import os
import re
import shutil
import sys
import time
import warnings
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlencode, urlsplit

import pandas as pd
import requests

# ---------------------------------------------------------------------------
# Constants & Schema Definitions (MVP-1)
# ---------------------------------------------------------------------------
CLICKHOUSE_PLAY_URL = "https://play.clickhouse.com/"
CLICKHOUSE_DEFAULT_USER = "play"
DEFAULT_SINCE = "2020-09-01T00:00:00Z"
DEFAULT_UNTIL = "2025-10-01T00:00:00Z"

REPO_PATTERN = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$")

# 11 event types relevant to software team performance research
EVENT_TYPE_WHITELIST: Tuple[str, ...] = (
    "PushEvent",
    "PullRequestEvent",
    "PullRequestReviewEvent",
    "PullRequestReviewCommentEvent",
    "IssuesEvent",
    "IssueCommentEvent",
    "CommitCommentEvent",
    "CreateEvent",
    "DeleteEvent",
    "ReleaseEvent",
    "MemberEvent",
)

POPULARITY_EVENT_TYPES: Tuple[str, ...] = (
    "WatchEvent",
    "ForkEvent",
)

# Conditional body export expression: retain body only on comments, reviews,
# releases, and issue/PR creation events to avoid massive redundant text on
# every state transition.
BODY_CONDITIONAL_EXPR = (
    "if("
    "event_type IN ('IssueCommentEvent', 'PullRequestReviewCommentEvent', "
    "'CommitCommentEvent', 'PullRequestReviewEvent', 'ReleaseEvent') "
    "OR (event_type IN ('IssuesEvent', 'PullRequestEvent') AND action = 'opened'), "
    "body, ''"
    ")"
)

# Explicit column definitions (41 output columns: 40 from table + 1 derived 'date').
# Strictly forbids SELECT *.
EXPORT_COLUMN_SPECS: Tuple[Tuple[str, str], ...] = (
    ("repo_name", "repo_name"),
    ("event_type", "event_type"),
    ("actor_login", "actor_login"),
    ("created_at", "created_at"),
    ("date", "toString(toDate(created_at)) AS date"),
    ("action", "action"),
    ("number", "number"),
    ("comment_id", "comment_id"),
    ("creator_user_login", "creator_user_login"),
    ("author_association", "author_association"),
    ("merged", "merged"),
    ("merged_at", "merged_at"),
    ("closed_at", "closed_at"),
    ("merged_by", "merged_by"),
    ("commits", "commits"),
    ("additions", "additions"),
    ("deletions", "deletions"),
    ("changed_files", "changed_files"),
    ("review_comments", "review_comments"),
    ("comments", "comments"),
    ("state", "state"),
    ("labels", "labels"),
    ("assignee", "assignee"),
    ("assignees", "assignees"),
    ("review_state", "review_state"),
    ("requested_reviewers", "requested_reviewers"),
    ("push_size", "push_size"),
    ("push_distinct_size", "push_distinct_size"),
    ("ref", "ref"),
    ("ref_type", "ref_type"),
    ("release_tag_name", "release_tag_name"),
    ("member_login", "member_login"),
    ("title", "title"),
    ("body", f"{BODY_CONDITIONAL_EXPR} AS body"),
    ("commit_id", "commit_id"),
    ("original_commit_id", "original_commit_id"),
    ("head_sha", "head_sha"),
    ("path", "path"),
    ("head_ref", "head_ref"),
    ("base_ref", "base_ref"),
    ("maintainer_can_modify", "maintainer_can_modify"),
    ("requested_teams", "requested_teams"),
    ("locked", "locked"),
)

EXPORT_COLUMNS: Tuple[str, ...] = tuple(col for col, _ in EXPORT_COLUMN_SPECS)

_EXCEPTION_MARKER_RE = re.compile(
    r"(__exception__|Code:\s*\d+\.\s*DB::Exception)"
)


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------
class ClickHouseError(RuntimeError):
    """Base exception for ClickHouse query failures."""

    def __init__(
        self,
        message: str,
        *,
        status_code: Optional[int] = None,
        exception_code: Optional[str] = None,
        retryable: bool = False,
        too_large: bool = False,
        quota_exceeded: bool = False,
        retry_after_ts: Optional[datetime] = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.exception_code = exception_code
        self.retryable = retryable
        self.too_large = too_large
        self.quota_exceeded = quota_exceeded
        self.retry_after_ts = retry_after_ts


# ---------------------------------------------------------------------------
# Validation & Formatting Helpers
# ---------------------------------------------------------------------------
def _validate_repo_fullname(repo_fullname: str) -> None:
    """Raise ``ValueError`` unless *repo_fullname* matches ``owner/repo``."""
    if not isinstance(repo_fullname, str) or not REPO_PATTERN.match(repo_fullname):
        raise ValueError(
            f"Invalid repository name '{repo_fullname}'. "
            "Expected format: 'owner/repo' (alphanumeric, '.', '-', '_')."
        )


def parse_dt(dt_str: Optional[str]) -> Optional[datetime]:
    """Parse an ISO 8601 or ``YYYY-MM-DD[ HH:MM:SS]`` string to UTC datetime."""
    if not dt_str:
        return None
    cleaned = dt_str.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    dt = datetime.fromisoformat(cleaned)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def format_ch_datetime(dt: datetime) -> str:
    """Format a datetime object as UTC ``YYYY-MM-DD HH:MM:SS`` for ClickHouse."""
    utc_dt = dt.astimezone(timezone.utc) if dt.tzinfo is not None else dt
    return utc_dt.strftime("%Y-%m-%d %H:%M:%S")


def _build_github_headers(include_token: bool = True) -> Dict[str, str]:
    """Build GitHub REST API headers reading token strictly from environment."""
    headers = {
        "Accept": "application/vnd.github.v3+json",
        "User-Agent": "software-team-performance-extractor/2.0",
    }
    if include_token:
        token = os.getenv("GITHUB_TOKEN")
        if token:
            headers["Authorization"] = f"Bearer {token}"
        else:
            warnings.warn(
                "GITHUB_TOKEN environment variable is not set; running unauthenticated.",
                RuntimeWarning,
                stacklevel=2,
            )
    return headers


def format_ch_array_param(values: Sequence[str]) -> str:
    """Format a sequence of strings as a ClickHouse Array(String) parameter literal."""
    escaped = []
    for val in values:
        safe = val.replace("\\", "\\\\").replace("'", "\\'")
        escaped.append(f"'{safe}'")
    return "[" + ",".join(escaped) + "]"


# ---------------------------------------------------------------------------
# SQL Builders
# ---------------------------------------------------------------------------
def build_select_clause() -> str:
    """Return the explicit SQL column projection list (never ``SELECT *``)."""
    return ",\n    ".join(expr for _, expr in EXPORT_COLUMN_SPECS)


def build_events_chunk_query(
    repo_fullname: str,
    since_dt: datetime,
    until_dt: datetime,
    event_types: Sequence[str] = EVENT_TYPE_WHITELIST,
    fmt: str = "CSVWithNames",
) -> Tuple[str, Dict[str, str]]:
    """Build parameterized SQL query and query parameters for a single time window."""
    _validate_repo_fullname(repo_fullname)
    if not event_types:
        raise ValueError("event_types must not be empty")
    if since_dt >= until_dt:
        raise ValueError(f"since_dt ({since_dt}) must be strictly before until_dt ({until_dt})")

    select_exprs = build_select_clause()
    sql = (
        f"SELECT\n    {select_exprs}\n"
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
        "types": format_ch_array_param(event_types),
        "since": format_ch_datetime(since_dt),
        "until": format_ch_datetime(until_dt),
    }
    return sql, params


def build_multi_repo_events_query(
    repo_fullnames: Sequence[str],
    since_dt: datetime,
    until_dt: datetime,
    event_types: Sequence[str] = EVENT_TYPE_WHITELIST,
    fmt: str = "CSVWithNames",
) -> Tuple[str, Dict[str, str]]:
    """Build parameterized SQL query and query parameters for multiple repositories."""
    if not repo_fullnames:
        raise ValueError("repo_fullnames must not be empty")
    for r in repo_fullnames:
        _validate_repo_fullname(r)
    if not event_types:
        raise ValueError("event_types must not be empty")
    if since_dt >= until_dt:
        raise ValueError(f"since_dt ({since_dt}) must be strictly before until_dt ({until_dt})")

    select_exprs = build_select_clause()
    sql = (
        f"SELECT\n    {select_exprs}\n"
        "FROM github_events\n"
        "WHERE repo_name IN {repos:Array(String)}\n"
        "  AND event_type IN {types:Array(String)}\n"
        "  AND created_at >= {since:DateTime}\n"
        "  AND created_at < {until:DateTime}\n"
        "ORDER BY repo_name ASC, created_at ASC, event_type ASC, comment_id ASC\n"
        f"FORMAT {fmt}"
    )
    params = {
        "repos": format_ch_array_param(repo_fullnames),
        "types": format_ch_array_param(event_types),
        "since": format_ch_datetime(since_dt),
        "until": format_ch_datetime(until_dt),
    }
    return sql, params


def build_multi_repo_popularity_query(
    repo_fullnames: Sequence[str],
    since_dt: datetime,
    until_dt: datetime,
    event_types: Sequence[str] = POPULARITY_EVENT_TYPES,
    fmt: str = "CSVWithNames",
) -> Tuple[str, Dict[str, str]]:
    """Build parameterized SQL query for multi-repo daily popularity (WatchEvent & ForkEvent)."""
    if not repo_fullnames:
        raise ValueError("repo_fullnames must not be empty")
    for r in repo_fullnames:
        _validate_repo_fullname(r)
    if not event_types:
        raise ValueError("event_types must not be empty")
    if since_dt >= until_dt:
        raise ValueError(f"since_dt ({since_dt}) must be strictly before until_dt ({until_dt})")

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
        "repos": format_ch_array_param(repo_fullnames),
        "types": format_ch_array_param(event_types),
        "since": format_ch_datetime(since_dt),
        "until": format_ch_datetime(until_dt),
    }
    return sql, params


# ---------------------------------------------------------------------------
# ClickHouse Client & Embedded Exception Detection
# ---------------------------------------------------------------------------
_QUOTA_INTERVAL_RE = re.compile(
    r"Interval will end at (\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})", re.IGNORECASE
)
_QUOTA_TEXT_RE = re.compile(r"QUOTA_EXCEEDED|[Qq]uota.*exceeded", re.IGNORECASE)


def _classify_ch_error(
    text: str, status_code: Optional[int], exc_code: Optional[str]
) -> Tuple[bool, bool, bool, Optional[datetime]]:
    """Return ``(retryable, too_large, quota_exceeded, retry_after_ts)`` flags for a ClickHouse failure."""
    upper = text.upper()
    quota_exceeded = (
        exc_code == "201"
        or "QUOTA_EXCEEDED" in upper
        or bool(_QUOTA_TEXT_RE.search(text))
    )
    retry_after_ts: Optional[datetime] = None
    if quota_exceeded:
        match = _QUOTA_INTERVAL_RE.search(text)
        if match:
            dt_str = match.group(1)
            try:
                dt = datetime.strptime(dt_str, "%Y-%m-%d %H:%M:%S")
                retry_after_ts = dt.replace(tzinfo=timezone.utc)
            except Exception:
                pass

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
            too_large
            or status_code in {429, 500, 502, 503, 504}
            or exc_code in {"159", "209", "210"}
        )
    return retryable, too_large, quota_exceeded, retry_after_ts


def inspect_text_for_ch_exception(text: str, headers: Optional[Dict[str, str]] = None) -> None:
    """Raise :class:`ClickHouseError` if headers or body contain a ClickHouse exception."""
    hdrs = {k.lower(): v for k, v in (headers or {}).items()}
    exc_code = hdrs.get("x-clickhouse-exception-code")
    if exc_code:
        retryable, too_large, quota_exceeded, retry_after_ts = _classify_ch_error(text, 200, exc_code)
        raise ClickHouseError(
            f"ClickHouse header reported exception code {exc_code}: {text[:300]}",
            status_code=200,
            exception_code=exc_code,
            retryable=retryable,
            too_large=too_large,
            quota_exceeded=quota_exceeded,
            retry_after_ts=retry_after_ts,
        )

    match = _EXCEPTION_MARKER_RE.search(text)
    if match:
        code_match = re.search(r"Code:\s*(\d+)\.\s*DB::Exception", text)
        detected_code = code_match.group(1) if code_match else None
        snippet_start = max(0, match.start() - 40)
        snippet = text[snippet_start : match.start() + 300]
        retryable, too_large, quota_exceeded, retry_after_ts = _classify_ch_error(snippet, 200, detected_code)
        raise ClickHouseError(
            f"ClickHouse embedded exception detected in response body: {snippet.strip()}",
            status_code=200,
            exception_code=detected_code,
            retryable=retryable,
            too_large=too_large,
            quota_exceeded=quota_exceeded,
            retry_after_ts=retry_after_ts,
        )


def _count_csv_data_rows(file_path: str) -> int:
    """Count logical CSV data rows (excluding header) using Python's csv reader."""
    # Increase field size limit for large issue/comment bodies
    csv.field_size_limit(10 * 1024 * 1024)
    with open(file_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        try:
            header = next(reader)
        except StopIteration:
            return 0
        if not header:
            return 0
        expected_cols = len(header)
        count = 0
        for row in reader:
            if not any(cell.strip() for cell in row):
                continue
            if expected_cols <= 1 or len(row) < expected_cols:
                for cell in row:
                    if "__exception__" in cell or "DB::Exception" in cell:
                        inspect_text_for_ch_exception(cell)
            count += 1
        return count


def _count_jsonl_rows(file_path: str) -> int:
    """Count JSONEachRow lines and validate no embedded exceptions."""
    count = 0
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            inspect_text_for_ch_exception(stripped)
            count += 1
    return count


def iter_decoded_lines(chunk_iter, encoding: str = "utf-8"):
    """Incrementally decode byte chunks into complete text lines preserving newlines."""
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
                for line in lines:
                    yield line
            else:
                buffer = lines.pop()
                for line in lines:
                    yield line
    buffer += decoder.decode(b"", final=True)
    if buffer:
        lines = buffer.splitlines(keepends=True)
        for line in lines:
            yield line


class ClickHouseClient:
    """Safe HTTP client for ClickHouse Play instance with parameterization & retries."""

    def __init__(
        self,
        base_url: str = CLICKHOUSE_PLAY_URL,
        user: str = CLICKHOUSE_DEFAULT_USER,
        timeout: int = 90,
        max_retries: int = 5,
        backoff_base: float = 1.5,
        min_interval_sec: float = 1.0,
        session: Optional[requests.Session] = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.base_url = base_url
        self.user = user
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self.min_interval_sec = min_interval_sec
        self.session = session or requests.Session()
        self.sleep_fn = sleep_fn
        self._last_request_ts: Optional[float] = None

    def _throttle(self) -> None:
        if self._last_request_ts is not None and self.min_interval_sec > 0:
            elapsed = time.monotonic() - self._last_request_ts
            if elapsed < self.min_interval_sec:
                self.sleep_fn(self.min_interval_sec - elapsed)
        self._last_request_ts = time.monotonic()

    def build_request_url(self, params: Optional[Dict[str, str]] = None) -> str:
        query_dict: Dict[str, str] = {"user": self.user}
        if params:
            for k, v in params.items():
                key = k if k.startswith("param_") else f"param_{k}"
                query_dict[key] = str(v)
        sep = "&" if "?" in self.base_url else "?"
        return f"{self.base_url}{sep}{urlencode(query_dict)}"

    def query_text(self, sql: str, params: Optional[Dict[str, str]] = None) -> str:
        """Execute a short query and return validated text response with retries."""
        url = self.build_request_url(params)
        last_err: Optional[Exception] = None

        for attempt in range(1, self.max_retries + 1):
            self._throttle()
            try:
                resp = self.session.post(
                    url,
                    data=sql.encode("utf-8"),
                    timeout=self.timeout,
                )
            except requests.RequestException as exc:
                last_err = ClickHouseError(
                    f"ClickHouse network error on attempt {attempt}: {exc}",
                    retryable=True,
                )
            else:
                if resp.status_code != 200:
                    exc_code = resp.headers.get("X-ClickHouse-Exception-Code")
                    retryable, too_large, quota_exceeded, retry_after_ts = _classify_ch_error(
                        resp.text, resp.status_code, exc_code
                    )
                    last_err = ClickHouseError(
                        f"ClickHouse HTTP {resp.status_code}: {resp.text[:300]}",
                        status_code=resp.status_code,
                        exception_code=exc_code,
                        retryable=retryable,
                        too_large=too_large,
                        quota_exceeded=quota_exceeded,
                        retry_after_ts=retry_after_ts,
                    )
                    if quota_exceeded or too_large or not retryable:
                        raise last_err
                else:
                    try:
                        inspect_text_for_ch_exception(resp.text, dict(resp.headers))
                        return resp.text
                    except ClickHouseError as ch_err:
                        last_err = ch_err
                        if ch_err.quota_exceeded or ch_err.too_large or not ch_err.retryable:
                            raise ch_err

            if attempt < self.max_retries:
                wait = self.backoff_base ** (attempt - 1)
                self.sleep_fn(wait)

        assert last_err is not None
        raise last_err

    def stream_to_file(
        self,
        sql: str,
        output_path: str,
        *,
        params: Optional[Dict[str, str]] = None,
        expected_rows: Optional[int] = None,
        fmt: str = "CSVWithNames",
    ) -> int:
        """Stream query result to *output_path*, checking for embedded exceptions and row count."""
        url = self.build_request_url(params)
        tmp_path = f"{output_path}.part"
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        last_err: Optional[Exception] = None

        for attempt in range(1, self.max_retries + 1):
            self._throttle()
            try:
                with self.session.post(
                    url,
                    data=sql.encode("utf-8"),
                    timeout=self.timeout,
                    stream=True,
                ) as resp:
                    if resp.status_code != 200:
                        body_preview = resp.text[:300]
                        exc_code = resp.headers.get("X-ClickHouse-Exception-Code")
                        retryable, too_large, quota_exceeded, retry_after_ts = _classify_ch_error(
                            body_preview, resp.status_code, exc_code
                        )
                        err = ClickHouseError(
                            f"ClickHouse HTTP {resp.status_code}: {body_preview}",
                            status_code=resp.status_code,
                            exception_code=exc_code,
                            retryable=retryable,
                            too_large=too_large,
                            quota_exceeded=quota_exceeded,
                            retry_after_ts=retry_after_ts,
                        )
                        if quota_exceeded or too_large or not retryable:
                            raise err
                        last_err = err
                    else:
                        # Check header before streaming
                        inspect_text_for_ch_exception("", dict(resp.headers))
                        tail_buffer = ""
                        with open(tmp_path, "wb") as out_f:
                            for chunk in resp.iter_content(chunk_size=65536):
                                if not chunk:
                                    continue
                                out_f.write(chunk)
                                decoded = chunk.decode("utf-8", errors="replace")
                                tail_buffer = (tail_buffer + decoded)[-4096:]
                        inspect_text_for_ch_exception(tail_buffer)

                        if fmt == "CSVWithNames":
                            actual_rows = _count_csv_data_rows(tmp_path)
                        elif fmt == "JSONEachRow":
                            actual_rows = _count_jsonl_rows(tmp_path)
                        else:
                            raise ValueError(f"Unsupported stream format: {fmt}")

                        if expected_rows is not None and actual_rows != expected_rows:
                            raise ClickHouseError(
                                f"Row count mismatch: expected {expected_rows}, got {actual_rows}",
                                status_code=200,
                                retryable=True,
                            )

                        os.replace(tmp_path, output_path)
                        return actual_rows

            except requests.RequestException as exc:
                last_err = ClickHouseError(
                    f"Stream network error on attempt {attempt}: {exc}",
                    retryable=True,
                )
            except ClickHouseError as ch_err:
                last_err = ch_err
                if ch_err.quota_exceeded or ch_err.too_large or not ch_err.retryable:
                    if os.path.exists(tmp_path):
                        os.remove(tmp_path)
                    raise ch_err

            if os.path.exists(tmp_path):
                os.remove(tmp_path)

            if attempt < self.max_retries:
                wait = self.backoff_base ** (attempt - 1)
                self.sleep_fn(wait)

        assert last_err is not None
        raise last_err

# ---------------------------------------------------------------------------
# MVP-2: Adaptive Window Planning & Subdivision
# ---------------------------------------------------------------------------
DEFAULT_MAX_CHUNK_ROWS = 200_000
DEFAULT_MAX_CHUNK_BYTES = 300 * 1024 * 1024  # 300 MB


@dataclass(frozen=True)
class TimeWindow:
    since_dt: datetime
    until_dt: datetime
    planned_rows: int = 0
    estimated_bytes: int = 0
    event_types: Tuple[str, ...] = EVENT_TYPE_WHITELIST

    @property
    def window_id(self) -> str:
        s = self.since_dt.strftime("%Y%m%d%H%M%S")
        u = self.until_dt.strftime("%Y%m%d%H%M%S")
        if set(self.event_types) == set(EVENT_TYPE_WHITELIST):
            types_sig = "all"
        elif len(self.event_types) == 1:
            types_sig = self.event_types[0]
        else:
            thash = hashlib.sha256(",".join(sorted(self.event_types)).encode("utf-8")).hexdigest()[:6]
            types_sig = f"t{len(self.event_types)}_{thash}"
        return f"{s}_{u}_{types_sig}"


def _get_next_month_start(dt: datetime) -> datetime:
    """Return the start of the next calendar month in UTC."""
    year = dt.year + (1 if dt.month == 12 else 0)
    month = 1 if dt.month == 12 else dt.month + 1
    return datetime(year, month, 1, 0, 0, 0, tzinfo=timezone.utc)


def query_repo_monthly_stats(
    client: ClickHouseClient,
    repo_fullname: str,
    since_dt: datetime,
    until_dt: datetime,
    event_types: Sequence[str] = EVENT_TYPE_WHITELIST,
) -> List[Tuple[datetime, datetime, int, int]]:
    """Query monthly row counts and estimated text bytes for a repository."""
    _validate_repo_fullname(repo_fullname)
    sql = (
        f"SELECT\n"
        f"    toStartOfMonth(created_at) AS m,\n"
        f"    count() AS c,\n"
        f"    sum(length(title) + length({BODY_CONDITIONAL_EXPR})) AS text_b\n"
        f"FROM github_events\n"
        f"WHERE repo_name = {{repo:String}}\n"
        f"  AND event_type IN {{types:Array(String)}}\n"
        f"  AND created_at >= {{since:DateTime}}\n"
        f"  AND created_at < {{until:DateTime}}\n"
        f"GROUP BY m\n"
        f"ORDER BY m ASC\n"
        f"FORMAT TSV"
    )
    params = {
        "repo": repo_fullname,
        "types": format_ch_array_param(event_types),
        "since": format_ch_datetime(since_dt),
        "until": format_ch_datetime(until_dt),
    }
    raw = client.query_text(sql, params)
    monthly_data: Dict[str, Tuple[int, int]] = {}
    for line in raw.strip().split("\n"):
        if not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) >= 2:
            m_str = parts[0].strip()
            c = int(parts[1].strip())
            tb = int(parts[2].strip()) if len(parts) > 2 and parts[2].strip() else 0
            # m_str is like 'YYYY-MM-DD [HH:MM:SS]'
            monthly_data[m_str[:7]] = (c, tb)

    # Build dense list of calendar months between since_dt and until_dt
    results = []
    curr = datetime(since_dt.year, since_dt.month, 1, tzinfo=timezone.utc)
    while curr < until_dt:
        nxt = _get_next_month_start(curr)
        win_start = max(curr, since_dt)
        win_end = min(nxt, until_dt)
        if win_start < win_end:
            m_key = curr.strftime("%Y-%m")
            cnt, text_b = monthly_data.get(m_key, (0, 0))
            est_b = text_b + cnt * 600
            results.append((win_start, win_end, cnt, est_b))
        curr = nxt

    return results


def subdivide_window_hierarchical(
    client: ClickHouseClient,
    repo_fullname: str,
    since_dt: datetime,
    until_dt: datetime,
    max_chunk_rows: int = DEFAULT_MAX_CHUNK_ROWS,
    max_chunk_bytes: int = DEFAULT_MAX_CHUNK_BYTES,
    event_types: Sequence[str] = EVENT_TYPE_WHITELIST,
) -> List[TimeWindow]:
    """Recursively subdivide an oversized window: Month -> Day -> Hour -> Event Type."""
    span = until_dt - since_dt

    # If span is greater than 1 day, subdivide by day
    if span > timedelta(days=1):
        sql = (
            "SELECT toDate(created_at) AS d, count() AS c\n"
            "FROM github_events\n"
            "WHERE repo_name = {repo:String}\n"
            "  AND event_type IN {types:Array(String)}\n"
            "  AND created_at >= {since:DateTime}\n"
            "  AND created_at < {until:DateTime}\n"
            "GROUP BY d ORDER BY d ASC\n"
            "FORMAT TSV"
        )
        params = {
            "repo": repo_fullname,
            "types": format_ch_array_param(event_types),
            "since": format_ch_datetime(since_dt),
            "until": format_ch_datetime(until_dt),
        }
        raw = client.query_text(sql, params)
        day_counts = {}
        for line in raw.strip().split("\n"):
            if not line.strip():
                continue
            parts = line.split("\t")
            if len(parts) >= 2:
                day_counts[parts[0].strip()] = int(parts[1].strip())

        windows = []
        curr_d = since_dt
        while curr_d < until_dt:
            nxt_d = min(curr_d + timedelta(days=1), until_dt)
            # Normalize nxt_d to start of next day if not reaching until_dt
            if nxt_d < until_dt:
                nxt_d = datetime(curr_d.year, curr_d.month, curr_d.day, tzinfo=timezone.utc) + timedelta(days=1)
                nxt_d = min(nxt_d, until_dt)

            d_key = curr_d.strftime("%Y-%m-%d")
            c = day_counts.get(d_key, 0)
            est_b = c * 1000

            if c <= max_chunk_rows and est_b <= max_chunk_bytes:
                windows.append(TimeWindow(curr_d, nxt_d, planned_rows=c, estimated_bytes=est_b, event_types=tuple(event_types)))
            else:
                windows.extend(subdivide_window_hierarchical(
                    client, repo_fullname, curr_d, nxt_d, max_chunk_rows, max_chunk_bytes, event_types
                ))
            curr_d = nxt_d
        return windows

    # If span is <= 1 day and > 1 hour, subdivide by hour
    if span > timedelta(hours=1):
        sql = (
            "SELECT toStartOfHour(created_at) AS h, count() AS c\n"
            "FROM github_events\n"
            "WHERE repo_name = {repo:String}\n"
            "  AND event_type IN {types:Array(String)}\n"
            "  AND created_at >= {since:DateTime}\n"
            "  AND created_at < {until:DateTime}\n"
            "GROUP BY h ORDER BY h ASC\n"
            "FORMAT TSV"
        )
        params = {
            "repo": repo_fullname,
            "types": format_ch_array_param(event_types),
            "since": format_ch_datetime(since_dt),
            "until": format_ch_datetime(until_dt),
        }
        raw = client.query_text(sql, params)
        hour_counts = {}
        for line in raw.strip().split("\n"):
            if not line.strip():
                continue
            parts = line.split("\t")
            if len(parts) >= 2:
                h_str = parts[0].strip()
                hour_counts[h_str[:13]] = int(parts[1].strip())

        windows = []
        curr_h = since_dt
        while curr_h < until_dt:
            nxt_h = min(curr_h + timedelta(hours=1), until_dt)
            h_key = curr_h.strftime("%Y-%m-%d %H")
            c = hour_counts.get(h_key, 0)
            est_b = c * 1000

            if c <= max_chunk_rows and est_b <= max_chunk_bytes:
                windows.append(TimeWindow(curr_h, nxt_h, planned_rows=c, estimated_bytes=est_b, event_types=tuple(event_types)))
            else:
                windows.extend(subdivide_window_hierarchical(
                    client, repo_fullname, curr_h, nxt_h, max_chunk_rows, max_chunk_bytes, event_types
                ))
            curr_h = nxt_h
        return windows

    # Single hour or smaller still oversized: subdivide by event_type
    windows = []
    for et in event_types:
        windows.append(TimeWindow(since_dt, until_dt, planned_rows=0, estimated_bytes=0, event_types=(et,)))
    return windows


def plan_repo_windows(
    client: ClickHouseClient,
    repo_fullname: str,
    since_dt: datetime,
    until_dt: datetime,
    max_chunk_rows: int = DEFAULT_MAX_CHUNK_ROWS,
    max_chunk_bytes: int = DEFAULT_MAX_CHUNK_BYTES,
    event_types: Sequence[str] = EVENT_TYPE_WHITELIST,
) -> List[TimeWindow]:
    """Greedily group adjacent calendar months into windows; subdivide oversized months."""
    monthly_stats = query_repo_monthly_stats(client, repo_fullname, since_dt, until_dt, event_types)
    windows: List[TimeWindow] = []

    curr_start: Optional[datetime] = None
    curr_end: Optional[datetime] = None
    curr_rows = 0
    curr_bytes = 0

    for m_start, m_end, m_rows, m_bytes in monthly_stats:
        if m_rows > max_chunk_rows or m_bytes > max_chunk_bytes:
            # Flush current accumulation if any
            if curr_start is not None and curr_end is not None:
                windows.append(TimeWindow(curr_start, curr_end, curr_rows, curr_bytes, tuple(event_types)))
                curr_start = None
                curr_end = None
                curr_rows = 0
                curr_bytes = 0

            # Subdivide oversized month
            sub_windows = subdivide_window_hierarchical(
                client, repo_fullname, m_start, m_end, max_chunk_rows, max_chunk_bytes, event_types
            )
            windows.extend(sub_windows)
            continue

        # Check if adding this month exceeds constraints
        if curr_start is None:
            curr_start = m_start
            curr_end = m_end
            curr_rows = m_rows
            curr_bytes = m_bytes
        elif (curr_rows + m_rows <= max_chunk_rows) and (curr_bytes + m_bytes <= max_chunk_bytes):
            curr_end = m_end
            curr_rows += m_rows
            curr_bytes += m_bytes
        else:
            windows.append(TimeWindow(curr_start, curr_end, curr_rows, curr_bytes, tuple(event_types)))
            curr_start = m_start
            curr_end = m_end
            curr_rows = m_rows
            curr_bytes = m_bytes

    if curr_start is not None and curr_end is not None:
        windows.append(TimeWindow(curr_start, curr_end, curr_rows, curr_bytes, tuple(event_types)))

    return windows


def split_window_in_half(window: TimeWindow) -> Tuple[TimeWindow, TimeWindow]:
    """Split a TimeWindow exactly in half temporally, or by event_types if span is tiny."""
    total_sec = (window.until_dt - window.since_dt).total_seconds()
    if total_sec > 2:
        mid_dt = window.since_dt + timedelta(seconds=int(total_sec / 2))
        w1 = TimeWindow(window.since_dt, mid_dt, planned_rows=0, estimated_bytes=0, event_types=window.event_types)
        w2 = TimeWindow(mid_dt, window.until_dt, planned_rows=0, estimated_bytes=0, event_types=window.event_types)
        return w1, w2

    # If time span cannot be cleanly divided, split event_types if more than 1
    if len(window.event_types) > 1:
        mid_idx = len(window.event_types) // 2
        w1 = TimeWindow(window.since_dt, window.until_dt, planned_rows=0, estimated_bytes=0, event_types=window.event_types[:mid_idx])
        w2 = TimeWindow(window.since_dt, window.until_dt, planned_rows=0, estimated_bytes=0, event_types=window.event_types[mid_idx:])
        return w1, w2

    raise RuntimeError(f"Cannot subdivide window {window.window_id} any further")


# ---------------------------------------------------------------------------
# MVP-3: Chunk Streaming, Manifest & Resumability, Assembly & Popularity
# ---------------------------------------------------------------------------
def compute_query_signature(
    repo_fullname: str,
    since_dt: datetime,
    until_dt: datetime,
    event_types: Sequence[str],
    columns: Sequence[str],
) -> str:
    """Compute a deterministic hash signature of the extraction configuration."""
    raw = (
        f"{repo_fullname}|{format_ch_datetime(since_dt)}|{format_ch_datetime(until_dt)}|"
        f"{','.join(sorted(event_types))}|{','.join(columns)}"
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


class RepoExtractionManifest:
    """Manages chunk manifest state machine for resumable extraction."""

    def __init__(self, manifest_path: str, signature: str):
        self.manifest_path = manifest_path
        self.signature = signature
        self.windows: Dict[str, Dict[str, Any]] = {}
        self.load()

    def load(self) -> None:
        if os.path.exists(self.manifest_path):
            try:
                with open(self.manifest_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if data.get("signature") != self.signature:
                    warnings.warn(
                        f"Manifest signature mismatch in {self.manifest_path}. "
                        "Extraction parameters changed; discarding previous chunk progress.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    self.windows = {}
                else:
                    self.windows = data.get("windows", {})
            except Exception as e:
                warnings.warn(f"Failed to read manifest {self.manifest_path}: {e}; resetting.", RuntimeWarning)
                self.windows = {}

    def save(self) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(self.manifest_path)), exist_ok=True)
        tmp = f"{self.manifest_path}.tmp"
        payload = {
            "signature": self.signature,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "windows": self.windows,
        }
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp, self.manifest_path)

    def is_done(self, window_id: str) -> bool:
        return self.windows.get(window_id, {}).get("status") == "done"

    def mark_done(self, window_id: str, file_path: str, rows: int) -> None:
        self.windows[window_id] = {
            "status": "done",
            "file_path": file_path,
            "rows": rows,
            "finished_at": datetime.now(timezone.utc).isoformat(),
        }
        self.save()

    def mark_failed(self, window_id: str, error: str) -> None:
        self.windows[window_id] = {
            "status": "failed",
            "error": error,
            "failed_at": datetime.now(timezone.utc).isoformat(),
        }
        self.save()


def extract_repo_popularity_daily(
    client: ClickHouseClient,
    repo_fullname: str,
    since_dt: datetime,
    until_dt: datetime,
    output_path: str,
) -> int:
    """Aggregate daily WatchEvent & ForkEvent counts as control variables."""
    _validate_repo_fullname(repo_fullname)
    sql = (
        "SELECT\n"
        "    repo_name,\n"
        "    event_type,\n"
        "    toDate(created_at) AS date,\n"
        "    count() AS event_count\n"
        "FROM github_events\n"
        "WHERE repo_name = {repo:String}\n"
        "  AND event_type IN {types:Array(String)}\n"
        "  AND created_at >= {since:DateTime}\n"
        "  AND created_at < {until:DateTime}\n"
        "GROUP BY repo_name, event_type, date\n"
        "ORDER BY date ASC, event_type ASC\n"
        "FORMAT CSVWithNames"
    )
    params = {
        "repo": repo_fullname,
        "types": format_ch_array_param(POPULARITY_EVENT_TYPES),
        "since": format_ch_datetime(since_dt),
        "until": format_ch_datetime(until_dt),
    }
    return client.stream_to_file(sql, output_path, params=params, fmt="CSVWithNames")


def extract_multi_repo_popularity_daily(
    client: ClickHouseClient,
    repo_fullnames: Sequence[str],
    since_dt: datetime,
    until_dt: datetime,
    output_dir: str,
) -> Dict[str, int]:
    """Aggregate daily WatchEvent & ForkEvent counts for multiple repositories in one query."""
    if not repo_fullnames:
        return {}

    needing_repos: List[str] = []
    row_counts: Dict[str, int] = {}

    for repo in repo_fullnames:
        _validate_repo_fullname(repo)
        repo_clean = repo.replace("/", "_")
        pop_file = os.path.join(output_dir, f"{repo_clean}_popularity_daily.csv")
        if os.path.exists(pop_file) and os.path.getsize(pop_file) > 0:
            row_counts[repo] = _count_csv_data_rows(pop_file)
        else:
            needing_repos.append(repo)
            row_counts[repo] = 0

    if not needing_repos:
        return row_counts

    writers: Dict[str, Tuple[Any, Any, str, str]] = {}
    pop_header = ['"repo_name"', '"event_type"', '"date"', '"event_count"']

    try:
        for repo in needing_repos:
            repo_clean = repo.replace("/", "_")
            final_path = os.path.join(output_dir, f"{repo_clean}_popularity_daily.csv")
            part_path = f"{final_path}.part"
            f = open(part_path, "w", encoding="utf-8", newline="")
            f.write(",".join(pop_header) + "\n")
            w = csv.writer(f)
            writers[repo] = (f, w, part_path, final_path)

        sql, params = build_multi_repo_popularity_query(needing_repos, since_dt, until_dt)
        url = client.build_request_url(params)

        for attempt in range(1, client.max_retries + 1):
            client._throttle()
            try:
                with client.session.post(
                    url,
                    data=sql.encode("utf-8"),
                    timeout=client.timeout,
                    stream=True,
                ) as resp:
                    if resp.status_code != 200:
                        body_preview = resp.text[:300]
                        exc_code = resp.headers.get("X-ClickHouse-Exception-Code")
                        retryable, too_large, quota_exceeded, retry_after_ts = _classify_ch_error(
                            body_preview, resp.status_code, exc_code
                        )
                        err = ClickHouseError(
                            f"ClickHouse HTTP {resp.status_code}: {body_preview}",
                            status_code=resp.status_code,
                            exception_code=exc_code,
                            retryable=retryable,
                            too_large=too_large,
                            quota_exceeded=quota_exceeded,
                            retry_after_ts=retry_after_ts,
                        )
                        raise err

                    inspect_text_for_ch_exception("", dict(resp.headers))
                    tail_buffer = ""

                    def chunk_generator():
                        nonlocal tail_buffer
                        for chunk in resp.iter_content(chunk_size=65536):
                            if not chunk:
                                continue
                            decoded = chunk.decode("utf-8", errors="replace")
                            tail_buffer = (tail_buffer + decoded)[-4096:]
                            yield chunk
                        inspect_text_for_ch_exception(tail_buffer)

                    lines_iter = iter_decoded_lines(chunk_generator())
                    reader = csv.reader(lines_iter)
                    try:
                        next(reader)
                    except StopIteration:
                        pass

                    for row in reader:
                        if not row:
                            continue
                        r_name = row[0].strip()
                        if r_name in writers:
                            writers[r_name][1].writerow(row)
                            row_counts[r_name] += 1
                break
            except ClickHouseError as ch_err:
                if ch_err.quota_exceeded or ch_err.too_large or not ch_err.retryable or attempt >= client.max_retries:
                    raise ch_err
                wait = client.backoff_base ** (attempt - 1)
                client.sleep_fn(wait)
            except requests.RequestException as req_err:
                if attempt >= client.max_retries:
                    raise ClickHouseError(f"Stream network error: {req_err}", retryable=True)
                wait = client.backoff_base ** (attempt - 1)
                client.sleep_fn(wait)

        for f, _, part_path, final_path in writers.values():
            f.close()
            os.replace(part_path, final_path)

        return row_counts

    except Exception:
        for f, _, part_path, _ in writers.values():
            try:
                f.close()
            except Exception:
                pass
            if os.path.exists(part_path):
                try:
                    os.remove(part_path)
                except Exception:
                    pass
        raise


def assemble_chunks_to_csv(chunk_files: List[str], final_output_path: str) -> int:
    """Stream multiple CSV chunk files into a single ordered CSV file with one header."""
    os.makedirs(os.path.dirname(os.path.abspath(final_output_path)), exist_ok=True)
    tmp_final = f"{final_output_path}.tmp"

    total_data_rows = 0
    wrote_header = False

    with open(tmp_final, "w", encoding="utf-8", newline="") as out_f:
        for chunk_file in chunk_files:
            if not os.path.exists(chunk_file):
                raise FileNotFoundError(f"Missing chunk file: {chunk_file}")
            rows_in_chunk = _count_csv_data_rows(chunk_file)
            with open(chunk_file, "r", encoding="utf-8", newline="") as in_f:
                header = in_f.readline()
                if not header:
                    continue
                if not wrote_header:
                    out_f.write(header if header.endswith("\n") else header + "\n")
                    wrote_header = True
                if rows_in_chunk > 0:
                    shutil.copyfileobj(in_f, out_f, length=65536)
                    total_data_rows += rows_in_chunk

        if not wrote_header:
            header_cols = ",".join(f'"{c}"' for c in EXPORT_COLUMNS)
            out_f.write(header_cols + "\n")

    os.replace(tmp_final, final_output_path)
    return total_data_rows


def assemble_chunks_to_parquet(chunk_files: List[str], final_output_path: str) -> int:
    """Assemble CSV chunks into a single Parquet file."""
    os.makedirs(os.path.dirname(os.path.abspath(final_output_path)), exist_ok=True)
    tmp_final = f"{final_output_path}.tmp"

    dfs = []
    total_rows = 0
    for chunk_file in chunk_files:
        if not os.path.exists(chunk_file):
            raise FileNotFoundError(f"Missing chunk file: {chunk_file}")
        if os.path.getsize(chunk_file) == 0:
            continue
        df = pd.read_csv(chunk_file, dtype=str, keep_default_na=False)
        if not df.empty:
            total_rows += len(df)
            dfs.append(df)

    if dfs:
        combined = pd.concat(dfs, ignore_index=True)
    else:
        combined = pd.DataFrame(columns=list(EXPORT_COLUMNS))

    combined.to_parquet(tmp_final, engine="fastparquet", index=False)
    os.replace(tmp_final, final_output_path)
    return total_rows


def is_repo_already_extracted(
    output_dir: str,
    repo_fullname: str,
    since_dt: datetime,
    until_dt: datetime,
    event_types: Sequence[str] = EVENT_TYPE_WHITELIST,
    fmt: str = "csv",
) -> Optional[Dict[str, Any]]:
    """Check if repository data and popularity files are already completely extracted."""
    _validate_repo_fullname(repo_fullname)
    repo_clean = repo_fullname.replace("/", "_")
    work_dir = os.path.join(output_dir, f"._chunks_{repo_clean}")
    sig = compute_query_signature(repo_fullname, since_dt, until_dt, event_types, EXPORT_COLUMNS)
    manifest_path = os.path.join(work_dir, "_manifest.json")

    final_ext = "parquet" if fmt == "parquet" else "csv"
    final_file = os.path.join(output_dir, f"{repo_clean}.{final_ext}")
    pop_file = os.path.join(output_dir, f"{repo_clean}_popularity_daily.csv")

    if os.path.exists(final_file) and os.path.getsize(final_file) > 0:
        if os.path.exists(pop_file) and os.path.getsize(pop_file) > 0:
            if os.path.exists(manifest_path):
                manifest = RepoExtractionManifest(manifest_path, sig)
                if manifest.windows:
                    all_done = all(w.get("status") == "done" for w in manifest.windows.values())
                    no_failed = not any(w.get("status") == "failed" for w in manifest.windows.values())
                    if all_done and no_failed:
                        if fmt == "parquet":
                            try:
                                written = len(pd.read_parquet(final_file, columns=[]))
                            except Exception:
                                written = os.path.getsize(final_file)
                        else:
                            written = _count_csv_data_rows(final_file)
                        return {
                            "repo": repo_fullname,
                            "planned_rows": written,
                            "written_rows": written,
                            "failed_windows": 0,
                            "status": "success",
                            "output_file": final_file,
                        }
    return None


def plan_multi_repo_batches(
    repos_to_extract: Sequence[str],
    repo_total_events: Dict[str, int],
    max_chunk_rows: int = DEFAULT_MAX_CHUNK_ROWS,
) -> Tuple[List[List[str]], List[str]]:
    """Partition repositories into batched multi-repo groups and single large repo groups."""
    batched_groups: List[List[str]] = []
    large_repos: List[str] = []

    current_batch: List[str] = []
    current_batch_events = 0

    for repo in repos_to_extract:
        events = repo_total_events.get(repo)
        if events is None or events > max_chunk_rows:
            large_repos.append(repo)
        else:
            if current_batch and (current_batch_events + events > max_chunk_rows):
                batched_groups.append(current_batch)
                current_batch = [repo]
                current_batch_events = events
            else:
                current_batch.append(repo)
                current_batch_events += events

    if current_batch:
        batched_groups.append(current_batch)

    return batched_groups, large_repos


def split_time_range_into_windows(
    since_dt: datetime,
    until_dt: datetime,
    num_windows: int,
    event_types: Sequence[str] = EVENT_TYPE_WHITELIST,
) -> List[TimeWindow]:
    """Split [since_dt, until_dt) into num_windows contiguous TimeWindow segments aligned to whole days."""
    if num_windows <= 1:
        return [TimeWindow(since_dt, until_dt, event_types=tuple(event_types))]
    total_seconds = (until_dt - since_dt).total_seconds()
    step = total_seconds / num_windows
    windows: List[TimeWindow] = []
    cur = since_dt
    for i in range(num_windows):
        if i == num_windows - 1:
            nxt = until_dt
        else:
            raw_nxt = since_dt + timedelta(seconds=step * (i + 1))
            nxt = raw_nxt.replace(hour=0, minute=0, second=0, microsecond=0)
            if nxt <= cur:
                nxt = raw_nxt.replace(minute=0, second=0, microsecond=0)
            if nxt <= cur or nxt >= until_dt:
                nxt = cur + timedelta(seconds=max(1, int(step)))
        if nxt > until_dt:
            nxt = until_dt
        if nxt > cur:
            windows.append(TimeWindow(cur, nxt, event_types=tuple(event_types)))
            cur = nxt
    if cur < until_dt:
        windows.append(TimeWindow(cur, until_dt, event_types=tuple(event_types)))
    return windows


def stream_multi_repo_events(
    client: ClickHouseClient,
    batch_repos: Sequence[str],
    since_dt: datetime,
    until_dt: datetime,
    output_dir: str,
    *,
    windows: Optional[Sequence[TimeWindow]] = None,
    event_types: Sequence[str] = EVENT_TYPE_WHITELIST,
    resume: bool = True,
    fmt: str = "csv",
) -> List[Dict[str, Any]]:
    """Stream events for multiple repositories across one or more time windows and demultiplex to files."""
    if not batch_repos:
        return []

    initial_windows = list(windows) if windows else [
        TimeWindow(since_dt, until_dt, event_types=tuple(event_types))
    ]
    header_line = ",".join(f'"{col}"' for col in EXPORT_COLUMNS) + "\n"

    repo_meta: Dict[str, Dict[str, Any]] = {}
    for repo in batch_repos:
        _validate_repo_fullname(repo)
        clean = repo.replace("/", "_")
        work_dir = os.path.join(output_dir, f"._chunks_{clean}")
        os.makedirs(work_dir, exist_ok=True)
        sig = compute_query_signature(repo, since_dt, until_dt, event_types, EXPORT_COLUMNS)
        manifest_path = os.path.join(work_dir, "_manifest.json")
        manifest = RepoExtractionManifest(manifest_path, sig)
        if not resume:
            manifest.windows = {}
        repo_meta[repo] = {
            "clean": clean,
            "work_dir": work_dir,
            "manifest": manifest,
            "completed_chunks": [],
            "total_rows": 0,
        }

    window_queue: List[TimeWindow] = list(initial_windows)
    while window_queue:
        win = window_queue.pop(0)
        active_repos: List[str] = []
        for repo in batch_repos:
            meta = repo_meta[repo]
            chunk_file = os.path.join(meta["work_dir"], f"{win.window_id}.csv")
            if resume and meta["manifest"].is_done(win.window_id) and os.path.exists(chunk_file):
                meta["completed_chunks"].append(chunk_file)
                meta["total_rows"] += int(meta["manifest"].windows[win.window_id].get("rows", 0))
            else:
                active_repos.append(repo)

        if not active_repos:
            continue

        win_contexts: Dict[str, Dict[str, Any]] = {}
        try:
            for repo in active_repos:
                meta = repo_meta[repo]
                chunk_file = os.path.join(meta["work_dir"], f"{win.window_id}.csv")
                part_file = f"{chunk_file}.part"
                f = open(part_file, "w", encoding="utf-8", newline="")
                f.write(header_line)
                w = csv.writer(f)
                win_contexts[repo] = {
                    "chunk_file": chunk_file,
                    "part_file": part_file,
                    "file": f,
                    "writer": w,
                    "rows": 0,
                }

            sql, params = build_multi_repo_events_query(
                active_repos, win.since_dt, win.until_dt, win.event_types, fmt="CSVWithNames"
            )
            url = client.build_request_url(params)

            for attempt in range(1, client.max_retries + 1):
                client._throttle()
                try:
                    with client.session.post(
                        url,
                        data=sql.encode("utf-8"),
                        timeout=client.timeout,
                        stream=True,
                    ) as resp:
                        if resp.status_code != 200:
                            body_preview = resp.text[:300]
                            exc_code = resp.headers.get("X-ClickHouse-Exception-Code")
                            retryable, too_large, quota_exceeded, retry_after_ts = _classify_ch_error(
                                body_preview, resp.status_code, exc_code
                            )
                            err = ClickHouseError(
                                f"ClickHouse HTTP {resp.status_code}: {body_preview}",
                                status_code=resp.status_code,
                                exception_code=exc_code,
                                retryable=retryable,
                                too_large=too_large,
                                quota_exceeded=quota_exceeded,
                                retry_after_ts=retry_after_ts,
                            )
                            raise err

                        inspect_text_for_ch_exception("", dict(resp.headers))
                        tail_buffer = ""

                        def chunk_generator():
                            nonlocal tail_buffer
                            for chunk in resp.iter_content(chunk_size=65536):
                                if not chunk:
                                    continue
                                decoded = chunk.decode("utf-8", errors="replace")
                                tail_buffer = (tail_buffer + decoded)[-4096:]
                                yield chunk
                            inspect_text_for_ch_exception(tail_buffer)

                        lines_iter = iter_decoded_lines(chunk_generator())
                        reader = csv.reader(lines_iter)
                        try:
                            next(reader)
                        except StopIteration:
                            pass

                        for row in reader:
                            if not row:
                                continue
                            r_name = row[0].strip()
                            if r_name in win_contexts:
                                ctx = win_contexts[r_name]
                                ctx["writer"].writerow(row)
                                ctx["rows"] += 1
                    break
                except ClickHouseError as ch_err:
                    if ch_err.quota_exceeded or ch_err.too_large or not ch_err.retryable or attempt >= client.max_retries:
                        raise ch_err
                    for ctx in win_contexts.values():
                        ctx["file"].seek(0)
                        ctx["file"].truncate(0)
                        ctx["file"].write(header_line)
                        ctx["rows"] = 0
                    wait = client.backoff_base ** (attempt - 1)
                    client.sleep_fn(wait)
                except requests.RequestException as req_err:
                    if attempt >= client.max_retries:
                        raise ClickHouseError(f"Stream network error: {req_err}", retryable=True)
                    for ctx in win_contexts.values():
                        ctx["file"].seek(0)
                        ctx["file"].truncate(0)
                        ctx["file"].write(header_line)
                        ctx["rows"] = 0
                    wait = client.backoff_base ** (attempt - 1)
                    client.sleep_fn(wait)

            for repo, ctx in win_contexts.items():
                ctx["file"].close()
                os.replace(ctx["part_file"], ctx["chunk_file"])
                meta = repo_meta[repo]
                meta["manifest"].mark_done(win.window_id, ctx["chunk_file"], ctx["rows"])
                meta["completed_chunks"].append(ctx["chunk_file"])
                meta["total_rows"] += ctx["rows"]

        except ClickHouseError as e:
            for ctx in win_contexts.values():
                try:
                    ctx["file"].close()
                except Exception:
                    pass
                if os.path.exists(ctx["part_file"]):
                    try:
                        os.remove(ctx["part_file"])
                    except Exception:
                        pass
            if e.too_large:
                try:
                    w1, w2 = split_window_in_half(win)
                    window_queue.insert(0, w2)
                    window_queue.insert(0, w1)
                    continue
                except RuntimeError:
                    pass
            raise
        except Exception:
            for ctx in win_contexts.values():
                try:
                    ctx["file"].close()
                except Exception:
                    pass
                if os.path.exists(ctx["part_file"]):
                    try:
                        os.remove(ctx["part_file"])
                    except Exception:
                        pass
            raise

    results: List[Dict[str, Any]] = []
    for repo in batch_repos:
        meta = repo_meta[repo]
        final_ext = "parquet" if fmt == "parquet" else "csv"
        final_file = os.path.join(output_dir, f"{meta['clean']}.{final_ext}")
        if fmt == "parquet":
            written = assemble_chunks_to_parquet(meta["completed_chunks"], final_file)
        else:
            written = assemble_chunks_to_csv(meta["completed_chunks"], final_file)

        results.append({
            "repo": repo,
            "planned_rows": meta["total_rows"],
            "written_rows": written,
            "failed_windows": 0,
            "status": "success",
            "output_file": final_file,
        })

    return results


def extract_repo_events(
    client: ClickHouseClient,
    repo_fullname: str,
    since_dt: datetime,
    until_dt: datetime,
    output_dir: str,
    *,
    event_types: Sequence[str] = EVENT_TYPE_WHITELIST,
    max_chunk_rows: int = DEFAULT_MAX_CHUNK_ROWS,
    max_chunk_bytes: int = DEFAULT_MAX_CHUNK_BYTES,
    resume: bool = True,
    fmt: str = "csv",
) -> Dict[str, Any]:
    """Execute complete chunked extraction pipeline for a single repository."""
    _validate_repo_fullname(repo_fullname)
    repo_clean = repo_fullname.replace("/", "_")
    work_dir = os.path.join(output_dir, f"._chunks_{repo_clean}")
    os.makedirs(work_dir, exist_ok=True)

    sig = compute_query_signature(repo_fullname, since_dt, until_dt, event_types, EXPORT_COLUMNS)
    manifest_path = os.path.join(work_dir, "_manifest.json")
    manifest = RepoExtractionManifest(manifest_path, sig)
    if not resume:
        manifest.windows = {}

    final_ext = "parquet" if fmt == "parquet" else "csv"
    final_file = os.path.join(output_dir, f"{repo_clean}.{final_ext}")
    pop_file = os.path.join(output_dir, f"{repo_clean}_popularity_daily.csv")

    if resume:
        already = is_repo_already_extracted(
            output_dir, repo_fullname, since_dt, until_dt, event_types=event_types, fmt=fmt
        )
        if already is not None:
            print(f"Repo {repo_fullname} is already completely extracted at {already['output_file']}. Skipping.")
            return already

    initial_windows = plan_repo_windows(
        client, repo_fullname, since_dt, until_dt, max_chunk_rows, max_chunk_bytes, event_types
    )

    planned_rows_total = sum(w.planned_rows for w in initial_windows)
    window_queue: List[TimeWindow] = list(initial_windows)
    completed_chunk_files: List[str] = []
    failed_windows: List[Dict[str, Any]] = []

    while window_queue:
        win = window_queue.pop(0)
        chunk_file = os.path.join(work_dir, f"{win.window_id}.csv")

        if manifest.is_done(win.window_id) and os.path.exists(chunk_file):
            completed_chunk_files.append(chunk_file)
            continue

        if win.planned_rows == 0 and win in initial_windows:
            # Known empty window from monthly planning: skip network call
            continue

        sql, params = build_events_chunk_query(
            repo_fullname, win.since_dt, win.until_dt, win.event_types, fmt="CSVWithNames"
        )
        try:
            rows = client.stream_to_file(
                sql,
                chunk_file,
                params=params,
                expected_rows=win.planned_rows if win.planned_rows > 0 else None,
                fmt="CSVWithNames",
            )
            manifest.mark_done(win.window_id, chunk_file, rows)
            completed_chunk_files.append(chunk_file)
        except ClickHouseError as e:
            if e.quota_exceeded:
                raise e
            if e.too_large:
                # Subdivide on the fly
                try:
                    w1, w2 = split_window_in_half(win)
                    window_queue.insert(0, w2)
                    window_queue.insert(0, w1)
                    continue
                except RuntimeError:
                    pass
            manifest.mark_failed(win.window_id, str(e))
            failed_windows.append({"window_id": win.window_id, "error": str(e)})

    # Assemble chunks if no failures
    written_rows = 0

    if not failed_windows:
        if fmt == "parquet":
            written_rows = assemble_chunks_to_parquet(completed_chunk_files, final_file)
        else:
            written_rows = assemble_chunks_to_csv(completed_chunk_files, final_file)

    # Popularity daily
    if not (resume and os.path.exists(pop_file) and os.path.getsize(pop_file) > 0):
        try:
            extract_repo_popularity_daily(client, repo_fullname, since_dt, until_dt, pop_file)
        except Exception as e:
            if isinstance(e, ClickHouseError) and e.quota_exceeded:
                raise e
            warnings.warn(f"Failed to extract popularity daily for {repo_fullname}: {e}", RuntimeWarning)
    else:
        print(f"Popularity daily already exists for {repo_fullname} at {pop_file}, skipping.")

    return {
        "repo": repo_fullname,
        "planned_rows": planned_rows_total,
        "written_rows": written_rows,
        "failed_windows": len(failed_windows),
        "status": "success" if not failed_windows else "failed",
        "output_file": final_file if not failed_windows else None,
    }


def extract_org_repos_events(
    client: ClickHouseClient,
    repos_to_extract: Sequence[str],
    since_dt: datetime,
    until_dt: datetime,
    output_dir: str,
    *,
    repo_total_events: Optional[Dict[str, int]] = None,
    max_chunk_rows: int = DEFAULT_MAX_CHUNK_ROWS,
    resume: bool = True,
    fmt: str = "csv",
) -> List[Dict[str, Any]]:
    """Extract events and daily popularity for organization repositories efficiently."""
    repo_total_events = repo_total_events or {}
    results: List[Dict[str, Any]] = []
    remaining_repos: List[str] = []

    for r in repos_to_extract:
        if resume:
            already = is_repo_already_extracted(output_dir, r, since_dt, until_dt, fmt=fmt)
            if already is not None:
                print(f"Repo {r} is already completely extracted at {already['output_file']}. Skipping.")
                results.append(already)
                continue
        remaining_repos.append(r)

    if not remaining_repos:
        return results

    if len(remaining_repos) == 1:
        r = remaining_repos[0]
        res = extract_repo_events(
            client,
            r,
            since_dt,
            until_dt,
            output_dir,
            max_chunk_rows=max_chunk_rows,
            resume=resume,
            fmt=fmt,
        )
        results.append(res)
        return results

    # 1. Multi-repo popularity daily in a single query
    try:
        extract_multi_repo_popularity_daily(client, remaining_repos, since_dt, until_dt, output_dir)
    except Exception as e:
        if isinstance(e, ClickHouseError) and e.quota_exceeded:
            raise e
        warnings.warn(f"Failed multi-repo popularity daily extraction: {e}", RuntimeWarning)

    # 2. Partition into multi-repo batches and oversized individual repos
    batched_groups, large_repos = plan_multi_repo_batches(
        remaining_repos, repo_total_events, max_chunk_rows=max_chunk_rows
    )

    # 3. Extract batched groups
    for batch in batched_groups:
        if len(batch) > 1:
            print(f"\n>>> [批量抽取] 联合流式抽取 {len(batch)} 个仓库: {', '.join(batch)}...")
        else:
            print(f"\n>>> [批量抽取] 流式抽取仓库: {batch[0]}...")
        try:
            batch_res = stream_multi_repo_events(
                client, batch, since_dt, until_dt, output_dir, fmt=fmt
            )
            results.extend(batch_res)
        except ClickHouseError as e:
            if e.quota_exceeded:
                raise e
            if e.too_large:
                print(f"Batch exceeded size limit, falling back to per-repo extraction...")
                for r in batch:
                    res = extract_repo_events(
                        client, r, since_dt, until_dt, output_dir,
                        max_chunk_rows=max_chunk_rows, resume=resume, fmt=fmt,
                    )
                    results.append(res)
            else:
                raise e

    # 4. Extract large repos via multi-repo time-windowed batching when event counts are known
    known_large = [r for r in large_repos if r in repo_total_events]
    unknown_large = [r for r in large_repos if r not in repo_total_events]

    if known_large:
        total_large_events = sum(max(1, repo_total_events[r]) for r in known_large)
        max_window_rows = max(max_chunk_rows * 2, 400_000)
        num_windows = max(2, (total_large_events + max_window_rows - 1) // max_window_rows)
        windows = split_time_range_into_windows(since_dt, until_dt, num_windows)
        print(
            f"\n>>> [批量分窗抽取] 联合分 {len(windows)} 个时间窗流式抽取 {len(known_large)} 个大型仓库: "
            f"{', '.join(known_large)}..."
        )
        try:
            large_res = stream_multi_repo_events(
                client,
                known_large,
                since_dt,
                until_dt,
                output_dir,
                windows=windows,
                resume=resume,
                fmt=fmt,
            )
            results.extend(large_res)
        except ClickHouseError as e:
            if e.quota_exceeded:
                raise e
            print(f"Windowed multi-repo batch failed ({e}), falling back to per-repo extraction...")
            unknown_large = known_large + unknown_large

    for repo in unknown_large:
        print(f"\n>>> [单仓下钻] 独立抽取大型仓库: {repo}...")
        res = extract_repo_events(
            client, repo, since_dt, until_dt, output_dir,
            max_chunk_rows=max_chunk_rows, resume=resume, fmt=fmt,
        )
        results.append(res)

    return results


# ---------------------------------------------------------------------------
# MVP-4: Org Repo Selection & Global Coverage Daily
# ---------------------------------------------------------------------------
def parse_org_or_user_from_url(repo_list_url: str) -> Tuple[str, str]:
    """Parse owner type ('org' or 'user') and login from GitHub URL."""
    parsed = urlsplit(repo_list_url)
    parts = [p for p in parsed.path.split("/") if p]
    if len(parts) >= 3 and parts[0] == "orgs" and parts[2] == "repositories":
        return "org", parts[1]
    if len(parts) >= 1:
        return "user", parts[0]
    raise ValueError(
        f"Cannot parse repo list URL '{repo_list_url}'. "
        "Expected format: https://github.com/orgs/<login>/repositories "
        "or https://github.com/<login>?tab=repositories"
    )


def fetch_github_candidate_repos(
    owner_kind: str,
    login: str,
    max_candidates: int = 50,
    session: Optional[requests.Session] = None,
) -> List[Dict[str, Any]]:
    """Fetch repos from GitHub Search API sorted by stars desc, excluding forks/archived."""
    sess = session or requests.Session()
    api_url = "https://api.github.com/search/repositories"
    q_param = f"{owner_kind}:{login} fork:false archived:false"
    params = {
        "q": q_param,
        "sort": "stars",
        "order": "desc",
        "per_page": min(100, max_candidates),
    }
    headers = _build_github_headers(include_token=True)
    resp = sess.get(api_url, headers=headers, params=params, timeout=20)
    if resp.status_code != 200:
        raise RuntimeError(f"GitHub Search API failed ({resp.status_code}): {resp.text[:200]}")
    data = resp.json()
    items = data.get("items", [])
    candidates = []
    for item in items:
        candidates.append({
            "full_name": item["full_name"],
            "stars": item.get("stargazers_count", 0),
            "created_at": item.get("created_at", ""),
            "pushed_at": item.get("pushed_at", ""),
            "archived": item.get("archived", False),
            "fork": item.get("fork", False),
            "language": item.get("language") or "",
            "topics": ",".join(item.get("topics", [])),
        })
    return candidates


def load_stats_cache(cache_path: str) -> Dict[str, Tuple[int, int, int, int]]:
    """Load pre-aggregated repository stats from CSV or Parquet into a dict."""
    if not os.path.exists(cache_path) or os.path.getsize(cache_path) == 0:
        return {}
    if cache_path.endswith(".parquet"):
        df = pd.read_parquet(cache_path)
    else:
        df = pd.read_csv(cache_path)
    if df.empty or "repo_name" not in df.columns:
        return {}
    stats: Dict[str, Tuple[int, int, int, int]] = {}
    names = df["repo_name"].astype(str).str.strip()
    tots = df["total_events"].fillna(0).astype(int) if "total_events" in df.columns else [0] * len(df)
    pr24s = df["pr_24m"].fillna(0).astype(int) if "pr_24m" in df.columns else [0] * len(df)
    act_yrs = df["active_years"].fillna(0).astype(int) if "active_years" in df.columns else [0] * len(df)
    span_ds = df["span_days"].fillna(0).astype(int) if "span_days" in df.columns else [0] * len(df)
    for name, tot, pr24, act_yr, span_d in zip(names, tots, pr24s, act_yrs, span_ds):
        stats[name] = (int(tot), int(pr24), int(act_yr), int(span_d))
    return stats


def append_stats_to_cache(cache_path: str, new_stats: Dict[str, Tuple[int, int, int, int]]) -> None:
    """Incrementally append newly fetched repo statistics to the cache file."""
    if not new_stats or not os.path.exists(cache_path):
        return
    rows = [
        {
            "repo_name": name,
            "total_events": stat[0],
            "pr_24m": stat[1],
            "active_years": stat[2],
            "span_days": stat[3],
        }
        for name, stat in new_stats.items()
    ]
    df_new = pd.DataFrame(rows)
    try:
        if cache_path.endswith(".parquet"):
            df_old = pd.read_parquet(cache_path)
            df_combined = pd.concat([df_old, df_new], ignore_index=True).drop_duplicates(
                subset=["repo_name"], keep="last"
            )
            tmp_path = f"{cache_path}.tmp"
            df_combined.to_parquet(tmp_path, engine="fastparquet", index=False)
            os.replace(tmp_path, cache_path)
        else:
            df_new.to_csv(cache_path, mode="a", header=False, index=False)
    except Exception as e:
        warnings.warn(f"Failed to append new stats to {cache_path}: {e}", RuntimeWarning)


def prefetch_repo_stats(
    client: ClickHouseClient,
    orgs: Sequence[str],
    since_dt: datetime,
    until_dt: datetime,
    cache_path: str,
) -> int:
    """Batch-prefetch statistics for all repositories in *orgs* into local cache file."""
    if not orgs:
        return 0

    os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
    last24m_start = until_dt - timedelta(days=730)
    org_list = [o.strip() for o in orgs if o.strip()]

    sql = (
        "SELECT\n"
        "    repo_name,\n"
        "    count() AS total_events,\n"
        "    countIf(event_type = 'PullRequestEvent' AND created_at >= {since_24m:DateTime}) AS pr_24m,\n"
        "    uniqExact(toYear(created_at)) AS active_years,\n"
        "    dateDiff('day', min(created_at), max(created_at)) AS span_days\n"
        "FROM github_events\n"
        "WHERE splitByChar('/', repo_name)[1] IN {orgs:Array(String)}\n"
        "  AND created_at >= {since:DateTime}\n"
        "  AND created_at < {until:DateTime}\n"
        "  AND repo_name != ''\n"
        "GROUP BY repo_name\n"
        "FORMAT TSV"
    )
    params = {
        "orgs": format_ch_array_param(org_list),
        "since": format_ch_datetime(since_dt),
        "until": format_ch_datetime(until_dt),
        "since_24m": format_ch_datetime(last24m_start),
    }

    rows: List[Dict[str, Any]] = []
    need_yearly_fallback = False

    try:
        raw = client.query_text(sql, params)
        for line in raw.strip().split("\n"):
            if not line.strip():
                continue
            parts = line.split("\t")
            if len(parts) >= 5:
                rows.append({
                    "repo_name": parts[0].strip(),
                    "total_events": int(parts[1].strip()),
                    "pr_24m": int(parts[2].strip()),
                    "active_years": int(parts[3].strip()),
                    "span_days": int(parts[4].strip()),
                })
    except ClickHouseError as e:
        if e.quota_exceeded:
            raise e
        if e.too_large:
            warnings.warn(
                f"Single prefetch query hit limit ({e}); falling back to yearly chunked queries.",
                RuntimeWarning,
            )
            need_yearly_fallback = True
        else:
            raise e

    if need_yearly_fallback:
        chunk_records: List[Dict[str, Any]] = []
        curr_start = since_dt
        while curr_start < until_dt:
            curr_end = min(curr_start + timedelta(days=365), until_dt)
            sql_chunk = (
                "SELECT\n"
                "    repo_name,\n"
                "    count() AS chunk_events,\n"
                "    countIf(event_type = 'PullRequestEvent' AND created_at >= {since_24m:DateTime}) AS chunk_pr_24m,\n"
                "    min(created_at) AS chunk_min_ts,\n"
                "    max(created_at) AS chunk_max_ts,\n"
                "    groupArray(DISTINCT toYear(created_at)) AS chunk_years\n"
                "FROM github_events\n"
                "WHERE splitByChar('/', repo_name)[1] IN {orgs:Array(String)}\n"
                "  AND created_at >= {since:DateTime}\n"
                "  AND created_at < {until:DateTime}\n"
                "  AND repo_name != ''\n"
                "GROUP BY repo_name\n"
                "FORMAT TSV"
            )
            params_chunk = {
                "orgs": format_ch_array_param(org_list),
                "since": format_ch_datetime(curr_start),
                "until": format_ch_datetime(curr_end),
                "since_24m": format_ch_datetime(last24m_start),
            }
            raw_chunk = client.query_text(sql_chunk, params_chunk)
            for line in raw_chunk.strip().split("\n"):
                if not line.strip():
                    continue
                parts = line.split("\t")
                if len(parts) >= 6:
                    yrs_raw = parts[5].strip("[] \t\r\n")
                    yrs = [int(y.strip()) for y in yrs_raw.split(",") if y.strip().isdigit()]
                    chunk_records.append({
                        "repo_name": parts[0].strip(),
                        "chunk_events": int(parts[1].strip()),
                        "chunk_pr_24m": int(parts[2].strip()),
                        "min_ts": parts[3].strip(),
                        "max_ts": parts[4].strip(),
                        "years": yrs,
                    })
            curr_start = curr_end

        if chunk_records:
            df_chunks = pd.DataFrame(chunk_records)
            for name, group in df_chunks.groupby("repo_name"):
                tot = group["chunk_events"].sum()
                pr24 = group["chunk_pr_24m"].sum()
                all_years = set()
                for y_list in group["years"]:
                    all_years.update(y_list)
                min_ts_str = str(group["min_ts"].min())
                max_ts_str = str(group["max_ts"].max())
                try:
                    dt_min = parse_dt(min_ts_str)
                    dt_max = parse_dt(max_ts_str)
                    span_d = (dt_max - dt_min).days if (dt_min and dt_max) else 0
                except Exception:
                    span_d = 0
                rows.append({
                    "repo_name": name,
                    "total_events": int(tot),
                    "pr_24m": int(pr24),
                    "active_years": len(all_years),
                    "span_days": int(span_d),
                })

    df = pd.DataFrame(
        rows,
        columns=["repo_name", "total_events", "pr_24m", "active_years", "span_days"],
    )
    tmp_path = f"{cache_path}.tmp"
    if cache_path.endswith(".parquet"):
        df.to_parquet(tmp_path, engine="fastparquet", index=False)
    else:
        df.to_csv(tmp_path, index=False)
    os.replace(tmp_path, cache_path)
    return len(df)


def filter_and_select_org_repos(
    client: Optional[ClickHouseClient],
    candidates: List[Dict[str, Any]],
    target_amount: int,
    since_dt: datetime,
    until_dt: datetime,
    min_pr_events_last24m: int = 200,
    stats_cache: Optional[Dict[str, Tuple[int, int, int, int]]] = None,
    stats_cache_file: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Filter candidates using precomputed stats cache or a single ClickHouse aggregation query."""
    if not candidates:
        return [], []

    ch_stats: Dict[str, Tuple[int, int, int, int]] = {}
    missing_repos: List[str] = []

    if stats_cache is not None:
        for c in candidates:
            name = c["full_name"]
            if name in stats_cache:
                ch_stats[name] = stats_cache[name]
            else:
                missing_repos.append(name)
    else:
        missing_repos = [c["full_name"] for c in candidates]

    if missing_repos:
        if client is None:
            if stats_cache is None:
                raise ValueError("ClickHouseClient must be provided when stats_cache is None")
        else:
            repo_names = missing_repos
            last24m_start = until_dt - timedelta(days=730)

            sql = (
                "SELECT\n"
                "    repo_name,\n"
                "    count() AS total_events,\n"
                "    countIf(event_type = 'PullRequestEvent' AND created_at >= {since_24m:DateTime}) AS pr_24m,\n"
                "    uniqExact(toYear(created_at)) AS active_years,\n"
                "    dateDiff('day', min(created_at), max(created_at)) AS span_days\n"
                "FROM github_events\n"
                "WHERE repo_name IN {repos:Array(String)}\n"
                "  AND created_at >= {since:DateTime}\n"
                "  AND created_at < {until:DateTime}\n"
                "GROUP BY repo_name\n"
                "FORMAT TSV"
            )
            params = {
                "repos": format_ch_array_param(repo_names),
                "since": format_ch_datetime(since_dt),
                "until": format_ch_datetime(until_dt),
                "since_24m": format_ch_datetime(last24m_start),
            }
            raw = client.query_text(sql, params)
            new_fetched_stats: Dict[str, Tuple[int, int, int, int]] = {}
            for line in raw.strip().split("\n"):
                if not line.strip():
                    continue
                parts = line.split("\t")
                if len(parts) >= 5:
                    stat_val = (
                        int(parts[1].strip()),
                        int(parts[2].strip()),
                        int(parts[3].strip()),
                        int(parts[4].strip()),
                    )
                    ch_stats[parts[0].strip()] = stat_val
                    new_fetched_stats[parts[0].strip()] = stat_val
                elif len(parts) >= 3:
                    stat_val = (
                        int(parts[1].strip()),
                        int(parts[2].strip()),
                        0,
                        0,
                    )
                    ch_stats[parts[0].strip()] = stat_val
                    new_fetched_stats[parts[0].strip()] = stat_val

            if stats_cache is not None:
                stats_cache.update(new_fetched_stats)

            if stats_cache_file and os.path.exists(stats_cache_file) and new_fetched_stats:
                append_stats_to_cache(stats_cache_file, new_fetched_stats)

    effective_until_year = (until_dt - timedelta(seconds=1)).year
    expected_years = max(1, len(set(range(since_dt.year, effective_until_year + 1))))

    active_candidates: List[Dict[str, Any]] = []
    inactive_candidates: List[Dict[str, Any]] = []

    for c in candidates:
        name = c["full_name"]
        tot, pr24, active_years, span_days = ch_stats.get(name, (0, 0, 0, 0))
        is_active = pr24 >= min_pr_events_last24m

        row = dict(c)
        row["ch_events_in_window"] = tot
        row["ch_pr_events_last24m"] = pr24
        row["ch_active_years"] = active_years
        row["ch_span_days"] = span_days
        row["ch_full_span"] = bool(active_years >= expected_years)

        if is_active:
            active_candidates.append(row)
        else:
            inactive_candidates.append(row)

    # Sort active candidates by:
    # (ch_full_span, ch_active_years, ch_span_days, ch_events_in_window, stars) descending
    active_candidates.sort(
        key=lambda r: (
            1 if r["ch_full_span"] else 0,
            r["ch_active_years"],
            r["ch_span_days"],
            r["ch_events_in_window"],
            int(r.get("stars") or 0),
        ),
        reverse=True,
    )

    manifest_rows: List[Dict[str, Any]] = []
    selected: List[Dict[str, Any]] = []

    for idx, row in enumerate(active_candidates):
        if idx < target_amount:
            row["selected"] = True
            row["reason"] = "selected"
            selected.append(row)
        else:
            row["selected"] = False
            row["reason"] = "target_amount_reached"
        manifest_rows.append(row)

    for row in inactive_candidates:
        row["selected"] = False
        row["reason"] = "low_pr_activity"
        manifest_rows.append(row)

    return selected, manifest_rows


def save_selection_manifest(manifest_rows: List[Dict[str, Any]], output_path: str) -> None:
    """Save selection metadata to CSV for reproducibility."""
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    fieldnames = [
        "full_name",
        "stars",
        "created_at",
        "pushed_at",
        "archived",
        "fork",
        "language",
        "topics",
        "ch_events_in_window",
        "ch_pr_events_last24m",
        "ch_active_years",
        "ch_span_days",
        "ch_full_span",
        "selected",
        "reason",
    ]
    with open(output_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in manifest_rows:
            writer.writerow({k: r.get(k, "") for k in fieldnames})


def generate_archive_coverage_daily(
    client: ClickHouseClient,
    since_dt: datetime,
    until_dt: datetime,
    output_path: str,
) -> int:
    """Generate daily event coverage file to distinguish missing days from zero activity."""
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    # Query yearly chunks to avoid max_rows_to_read limit
    daily_counts: Dict[str, int] = {}
    curr_start = since_dt
    while curr_start < until_dt:
        curr_end = min(curr_start + timedelta(days=365), until_dt)
        sql = (
            "SELECT toDate(created_at) AS d, count() AS c\n"
            "FROM github_events\n"
            "WHERE created_at >= {since:DateTime}\n"
            "  AND created_at < {until:DateTime}\n"
            "GROUP BY d ORDER BY d ASC\n"
            "FORMAT TSV"
        )
        params = {
            "since": format_ch_datetime(curr_start),
            "until": format_ch_datetime(curr_end),
        }
        raw = client.query_text(sql, params)
        for line in raw.strip().split("\n"):
            if not line.strip():
                continue
            parts = line.split("\t")
            if len(parts) >= 2:
                daily_counts[parts[0].strip()] = int(parts[1].strip())
        curr_start = curr_end

    # Construct dense daily calendar
    all_days = []
    d_ptr = datetime(since_dt.year, since_dt.month, since_dt.day, tzinfo=timezone.utc)
    until_d = datetime(until_dt.year, until_dt.month, until_dt.day, tzinfo=timezone.utc)
    while d_ptr < until_d:
        d_str = d_ptr.strftime("%Y-%m-%d")
        c = daily_counts.get(d_str, 0)
        all_days.append({"date": d_str, "total_events": c})
        d_ptr += timedelta(days=1)

    df = pd.DataFrame(all_days)
    if not df.empty:
        # 14-day rolling median
        df["rolling_median"] = df["total_events"].rolling(14, min_periods=1, center=True).median()
        df["ratio_to_median"] = df["total_events"] / df["rolling_median"].replace(0, 1)
        df["is_missing"] = df["total_events"] == 0
        df["is_low"] = (df["total_events"] > 0) & (df["ratio_to_median"] < 0.25)
    else:
        df["rolling_median"] = 0
        df["ratio_to_median"] = 0.0
        df["is_missing"] = True
        df["is_low"] = False

    df.to_csv(output_path, index=False)
    return len(df)


# ---------------------------------------------------------------------------
# MVP-5: CLI Entry Point
# ---------------------------------------------------------------------------
def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract GitHub Archive events from ClickHouse Play instance for software team performance research.",
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--repo",
        type=str,
        help="Repository full name, e.g. 'microsoft/vscode'",
    )
    group.add_argument(
        "--repo_list_url",
        type=str,
        help="GitHub URL for org or user repositories, e.g. 'https://github.com/orgs/microsoft/repositories'",
    )
    group.add_argument(
        "--prefetch_orgs_json",
        type=str,
        help="JSON file containing top orgs to prefetch candidate repo statistics and global daily coverage",
    )

    parser.add_argument(
        "--repo_amount",
        type=int,
        default=10,
        help="Number of active repositories to extract when using --repo_list_url (default: 10)",
    )
    parser.add_argument(
        "--since",
        type=str,
        default=DEFAULT_SINCE,
        help=f"Extraction start time in UTC ISO 8601 (default: {DEFAULT_SINCE})",
    )
    parser.add_argument(
        "--until",
        type=str,
        default=DEFAULT_UNTIL,
        help=f"Extraction end time in UTC ISO 8601 (default: {DEFAULT_UNTIL})",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Target output directory for extracted datasets, logs, and manifests (required for --repo or --repo_list_url)",
    )
    parser.add_argument(
        "--format",
        choices=["csv", "parquet"],
        default="csv",
        help="Output dataset file format (default: csv)",
    )
    parser.add_argument(
        "--chunk_rows",
        type=int,
        default=DEFAULT_MAX_CHUNK_ROWS,
        help=f"Maximum planned rows per chunk (default: {DEFAULT_MAX_CHUNK_ROWS})",
    )
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable/disable resume from previous chunk progress (default: --resume)",
    )
    parser.add_argument(
        "--stats_cache_file",
        type=str,
        default=None,
        help="Path to precomputed repository candidate statistics cache (Parquet or CSV)",
    )
    parser.add_argument(
        "--coverage_file",
        type=str,
        default=None,
        help="Path to shared daily archive coverage file",
    )

    args = parser.parse_args(argv)
    if not args.prefetch_orgs_json and not args.output_dir:
        parser.error("--output_dir is required when --repo or --repo_list_url is specified")
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    since_dt = parse_dt(args.since)
    until_dt = parse_dt(args.until)
    if since_dt is None or until_dt is None:
        print("Error: Invalid datetime for --since or --until.", file=sys.stderr)
        return 1
    if since_dt >= until_dt:
        print(f"Error: --since ({since_dt}) must be strictly earlier than --until ({until_dt}).", file=sys.stderr)
        return 1

    client = ClickHouseClient()

    try:
        if args.prefetch_orgs_json:
            if not os.path.exists(args.prefetch_orgs_json):
                print(f"Error: Prefetch orgs file not found: {args.prefetch_orgs_json}", file=sys.stderr)
                return 1
            with open(args.prefetch_orgs_json, "r", encoding="utf-8") as f:
                org_data = json.load(f)
            orgs = []
            if isinstance(org_data, list):
                for item in org_data:
                    if isinstance(item, dict) and "org_name" in item:
                        orgs.append(item["org_name"])
                    elif isinstance(item, str):
                        orgs.append(item)
            if not orgs:
                print(f"Error: No organizations found in {args.prefetch_orgs_json}", file=sys.stderr)
                return 1

            stats_cache_path = args.stats_cache_file or os.path.join(
                args.output_dir or "data/raw/github_events", "_cache", "repo_candidates_stats.csv"
            )
            coverage_path = args.coverage_file or os.path.join(
                args.output_dir or "data/raw/github_events", "_archive_coverage_daily.csv"
            )

            # 1. Global daily coverage if needed
            if not (os.path.exists(coverage_path) and os.path.getsize(coverage_path) > 0):
                print(f"Generating global archive coverage file at {coverage_path}...")
                try:
                    generate_archive_coverage_daily(client, since_dt, until_dt, coverage_path)
                except Exception as e:
                    if isinstance(e, ClickHouseError) and e.quota_exceeded:
                        raise e
                    warnings.warn(f"Failed to generate global archive coverage: {e}", RuntimeWarning)
            else:
                print(f"Archive coverage daily already exists at {coverage_path}, skipping generation.")

            # 2. Prefetch stats
            print(f"Prefetching repo statistics for {len(orgs)} organizations into {stats_cache_path}...")
            n_repos = prefetch_repo_stats(client, orgs, since_dt, until_dt, stats_cache_path)
            print(f"Prefetched statistics for {n_repos} repositories to {stats_cache_path}.")
            return 0

        assert args.output_dir is not None
        os.makedirs(args.output_dir, exist_ok=True)

        # 1. Daily coverage resolution
        coverage_file = args.coverage_file
        if not coverage_file:
            parent_candidate = os.path.join(args.output_dir, "..", "_archive_coverage_daily.csv")
            if os.path.exists(parent_candidate) and os.path.getsize(parent_candidate) > 0:
                coverage_file = parent_candidate
            else:
                coverage_file = os.path.join(args.output_dir, "_archive_coverage_daily.csv")

        if not (os.path.exists(coverage_file) and os.path.getsize(coverage_file) > 0):
            print(f"Generating archive coverage file at {coverage_file}...")
            try:
                generate_archive_coverage_daily(client, since_dt, until_dt, coverage_file)
            except Exception as e:
                if isinstance(e, ClickHouseError) and e.quota_exceeded:
                    raise e
                warnings.warn(f"Failed to generate archive coverage: {e}", RuntimeWarning)
        else:
            print(f"Archive coverage file already exists at {coverage_file}, skipping generation.")

        repos_to_extract: List[str] = []

        if args.repo:
            repos_to_extract.append(args.repo)
        else:
            # Org/User list discovery
            kind, login = parse_org_or_user_from_url(args.repo_list_url)
            manifest_path = os.path.join(args.output_dir, f"{login}_selection_manifest.csv")
            reused_manifest = False

            if args.resume and os.path.exists(manifest_path) and os.path.getsize(manifest_path) > 0:
                try:
                    manifest_df = pd.read_csv(manifest_path, dtype=str, keep_default_na=False)
                    if "selected" in manifest_df.columns and "full_name" in manifest_df.columns:
                        selected_rows = manifest_df[
                            manifest_df["selected"].str.strip().str.lower().isin(["true", "1"])
                        ]
                        repos_to_extract = selected_rows["full_name"].tolist()
                        event_counts = manifest_df.get("ch_events_in_window", pd.Series(["0"])).astype(str).str.strip()
                        has_real_stats = any(s not in ("", "0") for s in event_counts)
                        if repos_to_extract or has_real_stats:
                            print(
                                f"Resuming from existing selection manifest at {manifest_path} "
                                f"(loaded {len(repos_to_extract)} selected repos)."
                            )
                            reused_manifest = True
                        else:
                            print(
                                f"Existing selection manifest at {manifest_path} contains 0 selected repos "
                                f"and zero event stats (likely caused by a stale cache miss). Re-evaluating..."
                            )
                except Exception as e:
                    warnings.warn(f"Failed to read selection manifest {manifest_path}: {e}", RuntimeWarning)

            if not reused_manifest:
                stats_cache = None
                if args.stats_cache_file and os.path.exists(args.stats_cache_file):
                    print(f"Loading repo statistics cache from {args.stats_cache_file}...")
                    stats_cache = load_stats_cache(args.stats_cache_file)

                print(f"Fetching candidate repositories for {kind}:{login} from GitHub...")
                candidates = fetch_github_candidate_repos(
                    kind, login, max_candidates=max(50, args.repo_amount * 3)
                )

                print(f"Filtering {len(candidates)} candidates via activity thresholds (last 24m PR >= 200)...")
                selected, manifest_rows = filter_and_select_org_repos(
                    client,
                    candidates,
                    target_amount=args.repo_amount,
                    since_dt=since_dt,
                    until_dt=until_dt,
                    stats_cache=stats_cache,
                    stats_cache_file=args.stats_cache_file,
                )
                save_selection_manifest(manifest_rows, manifest_path)
                print(f"Saved selection manifest to {manifest_path} (selected {len(selected)} repos).")

                repos_to_extract = [s["full_name"] for s in selected]

        if not repos_to_extract:
            target_name = login if 'login' in locals() else args.repo
            print(f"No repositories selected for extraction for {target_name}.", file=sys.stdout)
            return 0

        repo_total_events: Dict[str, int] = {}
        if args.stats_cache_file and os.path.exists(args.stats_cache_file):
            loaded_stats = load_stats_cache(args.stats_cache_file)
            for r_name, r_stats in loaded_stats.items():
                repo_total_events[r_name] = r_stats[0]

        if 'manifest_df' in locals() and manifest_df is not None:
            if "full_name" in manifest_df.columns and "ch_events_in_window" in manifest_df.columns:
                for _, m_row in manifest_df.iterrows():
                    fn = m_row["full_name"]
                    ev = m_row.get("ch_events_in_window")
                    if ev and str(ev).isdigit():
                        repo_total_events[fn] = int(ev)

        print(f"\nStarting extraction for {len(repos_to_extract)} repositories...")
        results = extract_org_repos_events(
            client,
            repos_to_extract,
            since_dt,
            until_dt,
            args.output_dir,
            repo_total_events=repo_total_events,
            max_chunk_rows=args.chunk_rows,
            resume=args.resume,
            fmt=args.format,
        )
        has_failure = any(r.get("status") != "success" for r in results)

        # Print summary table
        print("\n" + "=" * 78)
        print(f"{'Repository':<35} | {'Planned':<10} | {'Written':<10} | {'Failed Chunks':<13} | {'Status':<8}")
        print("-" * 78)
        for r in results:
            print(f"{r['repo']:<35} | {r['planned_rows']:<10} | {r['written_rows']:<10} | {r.get('failed_windows', 0):<13} | {r['status']:<8}")
        print("=" * 78)

        return 1 if has_failure else 0

    except ClickHouseError as e:
        if e.quota_exceeded:
            now_utc = datetime.now(timezone.utc)
            if e.retry_after_ts is not None:
                delta = (e.retry_after_ts - now_utc).total_seconds()
                wait_sec = max(10, int(delta) + 15)
                reset_at_str = e.retry_after_ts.isoformat()
            else:
                wait_sec = 3660
                reset_at_str = (now_utc + timedelta(seconds=3660)).isoformat()
            print(
                f"[QUOTA_EXCEEDED] wait_seconds={wait_sec} reset_at={reset_at_str}",
                file=sys.stderr,
            )
            return 42
        print(f"ClickHouseError: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

