import os
import json
import re
import shutil
import subprocess
import tempfile
import time

import argparse
import pandas as pd
import requests
from datetime import datetime, timezone
from html.parser import HTMLParser
from urllib.parse import urljoin, urlsplit

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
API_PAGE_SIZE = 100
SUBPROCESS_TIMEOUT = 300  # seconds
REPO_PATTERN = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$")
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN") if os.getenv("GITHUB_TOKEN") else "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"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_headers(include_token=True):
    """Build GitHub API request headers.

    Args:
        include_token: If False the Authorization header is omitted, which is
            appropriate for HTML page fetches where sending the token is
            unnecessary.
    """
    h = {
        "Accept": "application/vnd.github.v3+json",
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/91.0.4472.124 Safari/537.36"
        ),
    }
    if include_token:
        token = os.getenv("GITHUB_TOKEN")
        if token:
            h["Authorization"] = f"token {token}"
    return h


def _validate_repo_fullname(repo_fullname):
    """Raise ``ValueError`` unless *repo_fullname* matches ``owner/repo``."""
    if not REPO_PATTERN.match(repo_fullname):
        raise ValueError(
            f"Invalid repository name '{repo_fullname}'. "
            "Expected format: 'owner/repo' (alphanumeric, '.', '-', '_')."
        )


def parse_dt(dt_str):
    """Parse an ISO 8601 datetime string to a timezone-aware UTC datetime."""
    if not dt_str:
        return None
    if dt_str.endswith("Z"):
        dt_str = dt_str[:-1] + "+00:00"
    return datetime.fromisoformat(dt_str).astimezone(timezone.utc)


def _format_dt(dt):
    """Format a datetime object to ``YYYY-MM-DD HH:MM:SS``."""
    return dt.strftime("%Y-%m-%d %H:%M:%S")


def _check_rate_limit(response):
    """Inspect GitHub rate-limit headers and wait for reset if feasible.

    Returns ``True`` if the caller should **retry** the request (i.e. we
    waited successfully), ``False`` otherwise.
    """
    remaining = response.headers.get("X-RateLimit-Remaining")
    if remaining is not None and int(remaining) == 0:
        reset_ts = response.headers.get("X-RateLimit-Reset")
        if reset_ts:
            reset_time = datetime.fromtimestamp(int(reset_ts), tz=timezone.utc)
            wait_seconds = (reset_time - datetime.now(timezone.utc)).total_seconds()
            if 0 < wait_seconds <= 900:  # wait up to 15 minutes
                print(f"Rate limit exhausted. Waiting {wait_seconds:.0f}s until reset...")
                time.sleep(wait_seconds + 1)
                return True
            print(
                f"Rate limit exhausted. Resets at {reset_time.isoformat()}. "
                "Aborting further API calls."
            )
        else:
            print("Rate limit exhausted (no reset header). Aborting further API calls.")
    return False


def _api_get(url, headers, params):
    """GET with a single rate-limit-aware retry."""
    response = requests.get(url, headers=headers, params=params, timeout=15)
    if response.status_code == 403 and _check_rate_limit(response):
        response = requests.get(url, headers=headers, params=params, timeout=15)
    return response


# ---------------------------------------------------------------------------
# Data extraction
# ---------------------------------------------------------------------------

def get_git_commits(repo_fullname, since_str, until_str):
    """Clone repository metadata and extract commits in the given period."""
    _validate_repo_fullname(repo_fullname)

    temp_dir = tempfile.mkdtemp(prefix="ghextract_")
    try:
        print(f"Cloning repository metadata for {repo_fullname}...")
        repo_url = f"https://github.com/{repo_fullname}.git"
        clone_result = subprocess.run(
            ["git", "clone", "--bare", "--filter=blob:none", repo_url, temp_dir],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            timeout=SUBPROCESS_TIMEOUT,
        )
        if clone_result.returncode != 0:
            raise RuntimeError(
                f"git clone failed (exit {clone_result.returncode}): "
                f"{clone_result.stderr.strip()}"
            )

        # NUL byte delimiter avoids collisions with author names / emails
        cmd = [
            "git", "-C", temp_dir, "log",
            "--format=%H%x00%an%x00%ae%x00%aI%x00%s",
        ]
        if since_str:
            cmd.append(f"--since={since_str}")
        if until_str:
            cmd.append(f"--until={until_str}")

        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=SUBPROCESS_TIMEOUT,
        )

        commits = []
        if result.returncode == 0 and result.stdout:
            for line in result.stdout.strip().split("\n"):
                if not line:
                    continue
                parts = line.split("\x00", 4)
                if len(parts) == 5:
                    commits.append({
                        "sha": parts[0],
                        "author_name": parts[1],
                        "author_email": parts[2],
                        "date_str": parts[3],
                        "message": parts[4],
                    })
        return commits
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def make_push_events(commits, repo_fullname):
    """Convert raw commit dicts into PushEvent records."""
    events = []
    for c in commits:
        dt = parse_dt(c["date_str"])
        created_at = _format_dt(dt)
        date_only = created_at.split(" ")[0]

        payload_dict = {
            "push_id": int(c["sha"][:8], 16),
            "size": 1,
            "distinct_size": 1,
            "commits": [{
                "sha": c["sha"],
                "author": {"email": c["author_email"], "name": c["author_name"]},
                "message": c["message"],
                "distinct": True,
                "url": f"https://api.github.com/repos/{repo_fullname}/commits/{c['sha']}",
            }],
        }
        payload_str = json.dumps(payload_dict, ensure_ascii=False)

        events.append({
            "type": "PushEvent",
            "payload": payload_str,
            "contributor": c["author_name"],
            "created_at": created_at,
            "created_at_dt": dt,
            "date": date_only,
            "event_content": payload_str,
        })
    return events


def get_github_issues_and_prs(repo_fullname, since_dt, until_dt):
    """Fetch Issues and PRs from the GitHub API.

    Note: To avoid deep pagination limits (422 errors after ~100 pages),
    this function sorts by ``updated_at`` and slides the ``since`` window
    forward periodically. Client-side filtering ensures only events
    created within the [since_dt, until_dt] range are kept.
    """
    print("Fetching Issues and PRs from GitHub API...")
    api_headers = _build_headers()
    url = f"https://api.github.com/repos/{repo_fullname}/issues"
    params = {
        "state": "all",
        "per_page": API_PAGE_SIZE,
        "sort": "updated",
        "direction": "asc",
    }
    if since_dt:
        params["since"] = since_dt.isoformat()

    events = []
    seen_ids = set()
    page = 1

    while True:
        params["page"] = page
        response = _api_get(url, api_headers, params)
        if response.status_code != 200:
            print(f"Failed to fetch issues: {response.status_code} {response.text[:200]}")
            break

        data = response.json()
        if not data:
            break

        for item in data:
            item_id = item["id"]
            if item_id in seen_ids:
                continue
            seen_ids.add(item_id)

            dt_created = parse_dt(item["created_at"])

            # We cannot break early because we are sorted by updated_at.
            # An issue created long ago might be updated today.
            if until_dt and dt_created > until_dt:
                continue
            if since_dt and dt_created < since_dt:
                continue

            created_at_formatted = _format_dt(dt_created)
            date_only = created_at_formatted.split(" ")[0]
            contributor = item["user"]["login"] if item.get("user") else "ghost"

            if "pull_request" in item:
                event_type = "PullRequestEvent"
                payload_dict = {
                    "action": "opened",
                    "number": item["number"],
                    "pull_request": {
                        "url": item.get("pull_request", {}).get("html_url", ""),
                        "title": item.get("title", ""),
                        "user": {"login": contributor},
                    },
                }
            else:
                event_type = "IssuesEvent"
                payload_dict = {
                    "action": "opened",
                    "issue": {
                        "url": item.get("html_url", ""),
                        "title": item.get("title", ""),
                        "user": {"login": contributor},
                    },
                }

            payload_str = json.dumps(payload_dict, ensure_ascii=False)
            events.append({
                "type": event_type,
                "payload": payload_str,
                "contributor": contributor,
                "created_at": created_at_formatted,
                "created_at_dt": dt_created,
                "date": date_only,
                "event_content": payload_str,
            })

        if len(data) < API_PAGE_SIZE:
            break

        # Time-Window Checkpoint: slide the window forward to avoid 422 limit
        if page >= 90:
            last_updated = data[-1]["updated_at"]
            if params.get("since") == last_updated:
                # Fallback: too many items with the exact same timestamp.
                # We must increment the page instead of resetting, or we'll infinite loop.
                page += 1
            else:
                params["since"] = last_updated
                page = 1
        else:
            page += 1

    return events


def get_github_comments(repo_fullname, since_dt, until_dt):
    """Fetch Issue Comments from the GitHub API.

    Note: To avoid deep pagination limits (422 errors after ~300 pages),
    this function sorts by ``updated_at`` and slides the ``since`` window
    forward periodically.
    """
    print("Fetching Issue Comments from GitHub API...")
    api_headers = _build_headers()
    url = f"https://api.github.com/repos/{repo_fullname}/issues/comments"
    params = {
        "per_page": API_PAGE_SIZE,
        "sort": "updated",
        "direction": "asc",
    }
    if since_dt:
        params["since"] = since_dt.isoformat()

    events = []
    seen_ids = set()
    page = 1

    while True:
        params["page"] = page
        response = _api_get(url, api_headers, params)
        if response.status_code != 200:
            print(f"Failed to fetch comments: {response.status_code} {response.text[:200]}")
            break

        data = response.json()
        if not data:
            break

        for item in data:
            item_id = item["id"]
            if item_id in seen_ids:
                continue
            seen_ids.add(item_id)

            dt_created = parse_dt(item["created_at"])

            if until_dt and dt_created > until_dt:
                continue
            if since_dt and dt_created < since_dt:
                continue

            created_at_formatted = _format_dt(dt_created)
            date_only = created_at_formatted.split(" ")[0]
            contributor = item["user"]["login"] if item.get("user") else "ghost"
            body = item.get("body", "") or ""

            payload_dict = {
                "action": "created",
                "issue": {
                    "url": item.get("issue_url", ""),
                },
                "comment": {
                    "body": body[:200] + "..." if len(body) > 200 else body,
                    "user": {"login": contributor},
                },
            }

            payload_str = json.dumps(payload_dict, ensure_ascii=False)
            events.append({
                "type": "IssueCommentEvent",
                "payload": payload_str,
                "contributor": contributor,
                "created_at": created_at_formatted,
                "created_at_dt": dt_created,
                "date": date_only,
                "event_content": payload_str,
            })

        if len(data) < API_PAGE_SIZE:
            break

        # Time-Window Checkpoint: slide the window forward to avoid 422 limit
        if page >= 90:
            last_updated = data[-1]["updated_at"]
            if params.get("since") == last_updated:
                # Fallback: too many items with the exact same timestamp.
                # We must increment the page instead of resetting, or we'll infinite loop.
                page += 1
            else:
                params["since"] = last_updated
                page = 1
        else:
            page += 1

    return events


def get_github_projects(projects_url, amount):
    """Return the first *amount* projects shown on a GitHub projects listing.

    Warning: This function scrapes GitHub HTML and may break if GitHub changes
    its front-end markup.
    """
    if not isinstance(amount, int) or isinstance(amount, bool):
        raise TypeError("amount must be an integer")
    if amount < 0:
        raise ValueError("amount must be non-negative")
    if amount == 0:
        return []

    parsed_url = urlsplit(projects_url)
    if parsed_url.scheme not in {"http", "https"} or parsed_url.netloc.lower() not in {
        "github.com",
        "www.github.com",
    }:
        raise ValueError("projects_url must be an http(s) URL on github.com")

    class ProjectLinkParser(HTMLParser):
        def __init__(self):
            super().__init__()
            self.projects = []
            self.current_project = None

        def handle_starttag(self, tag, attrs):
            if tag != "a" or self.current_project is not None:
                return

            href = dict(attrs).get("href", "")
            path_parts = urlsplit(href).path.rstrip("/").split("/")
            if (
                len(path_parts) == 5
                and path_parts[1] in {"orgs", "users"}
                and path_parts[3] == "projects"
                and path_parts[4].isdigit()
            ):
                self.current_project = {
                    "url": urljoin(projects_url, href),
                    "name_parts": [],
                }

        def handle_data(self, data):
            if self.current_project is not None:
                self.current_project["name_parts"].append(data)

        def handle_endtag(self, tag):
            if tag == "a" and self.current_project is not None:
                name = " ".join("".join(self.current_project["name_parts"]).split())
                if name:
                    self.projects.append({
                        "name": name,
                        "url": self.current_project["url"],
                    })
                self.current_project = None

    # Do NOT send auth token for HTML page fetches
    page_headers = _build_headers(include_token=False)
    page_headers["Accept"] = "text/html"
    response = requests.get(projects_url, headers=page_headers, timeout=15)
    response.raise_for_status()

    parser = ProjectLinkParser()
    parser.feed(response.text)
    return parser.projects[:amount]


def get_repos_from_project(project_url):
    """Extract all repository fullnames linked to a GitHub Project V2.

    Parses *project_url* (e.g.
    ``https://github.com/orgs/microsoft/projects/5``) to determine the
    owner type (``orgs`` → organization, ``users`` → user) and project
    number, then queries the GitHub **GraphQL API** to walk every item
    in the project and collect the ``repository.nameWithOwner`` from
    each linked Issue or Pull Request.

    Returns a **sorted, deduplicated** list of ``"owner/repo"`` strings.

    Requires ``GITHUB_TOKEN`` environment variable with the ``project``
    (read) scope.  Raises ``RuntimeError`` on API errors.
    """
    # ── Parse project URL ──────────────────────────────────────────
    parsed = urlsplit(project_url)
    parts = parsed.path.rstrip("/").split("/")
    # Expected: ['', 'orgs'|'users', '<login>', 'projects', '<number>']
    if (
        len(parts) != 5
        or parts[1] not in {"orgs", "users"}
        or parts[3] != "projects"
        or not parts[4].isdigit()
    ):
        raise ValueError(
            f"Cannot parse project URL '{project_url}'. "
            "Expected format: https://github.com/orgs/<login>/projects/<number> "
            "or https://github.com/users/<login>/projects/<number>"
        )

    owner_kind = parts[1]  # "orgs" or "users"
    login = parts[2]
    project_number = int(parts[4])

    # ── Build GraphQL query ────────────────────────────────────────
    # Step 1: determine the root field based on owner type
    if owner_kind == "orgs":
        root_field = "organization"
    else:
        root_field = "user"

    query = """
    query($login: String!, $number: Int!, $cursor: String) {
      ROOT(login: $login) {
        projectV2(number: $number) {
          items(first: 100, after: $cursor) {
            pageInfo {
              hasNextPage
              endCursor
            }
            nodes {
              content {
                ... on Issue {
                  repository { nameWithOwner }
                }
                ... on PullRequest {
                  repository { nameWithOwner }
                }
              }
            }
          }
        }
      }
    }
    """.replace("ROOT", root_field)

    # ── Paginate through all items ─────────────────────────────────
    api_headers = _build_headers(include_token=True)
    if "Authorization" not in api_headers:
        raise RuntimeError(
            "GITHUB_TOKEN environment variable is required for GraphQL API "
            "access. Set it to a personal access token with the 'project' "
            "(read) scope."
        )
    api_headers["Accept"] = "application/json"
    graphql_url = "https://api.github.com/graphql"

    repo_names = set()
    cursor = None

    while True:
        variables = {"login": login, "number": project_number, "cursor": cursor}
        payload = {"query": query, "variables": variables}

        resp = requests.post(
            graphql_url, headers=api_headers, json=payload, timeout=30,
        )

        # Rate-limit retry (same logic as _check_rate_limit / _api_get)
        if resp.status_code == 403 and _check_rate_limit(resp):
            resp = requests.post(
                graphql_url, headers=api_headers, json=payload, timeout=30,
            )

        if resp.status_code != 200:
            raise RuntimeError(
                f"GraphQL request failed ({resp.status_code}): {resp.text[:300]}"
            )

        body = resp.json()
        if "errors" in body:
            raise RuntimeError(f"GraphQL errors: {body['errors']}")

        project_data = body.get("data", {}).get(root_field, {}).get("projectV2")
        if project_data is None:
            raise RuntimeError(
                f"Project not found: {login}/projects/{project_number}. "
                "Check that GITHUB_TOKEN has the 'project' scope."
            )

        items = project_data["items"]
        for node in items["nodes"]:
            content = node.get("content")
            if content and "repository" in content:
                repo_names.add(content["repository"]["nameWithOwner"])

        if not items["pageInfo"]["hasNextPage"]:
            break
        cursor = items["pageInfo"]["endCursor"]

    return sorted(repo_names)


def get_repos_from_list(repo_list_url, amount):
    """Extract up to ``amount`` repositories from an org or user URL.

    Parses *repo_list_url* (e.g.
    ``https://github.com/orgs/microsoft/repositories`` or
    ``https://github.com/microsoft?tab=repositories``) to determine the
    owner type and login, then queries the GitHub REST API to fetch
    repositories, sorted by most recently updated.

    Returns a list of ``"owner/repo"`` strings.
    """
    parsed = urlsplit(repo_list_url)
    parts = [p for p in parsed.path.split("/") if p]

    if len(parts) >= 3 and parts[0] == "orgs" and parts[2] == "repositories":
        owner_kind = "orgs"
        login = parts[1]
    elif len(parts) >= 1:
        # Handles https://github.com/login and https://github.com/login?tab=repositories
        owner_kind = "users"
        login = parts[0]
    else:
        raise ValueError(
            f"Cannot parse repo list URL '{repo_list_url}'. "
            "Expected format: https://github.com/orgs/<login>/repositories "
            "or https://github.com/<login>?tab=repositories"
        )

    api_headers = _build_headers(include_token=True)
    api_url = "https://api.github.com/search/repositories"

    q_param = f"org:{login}" if owner_kind == "orgs" else f"user:{login}"

    # Omitting 'sort' and 'direction' defaults to 'best match' (relevance)
    params = {
        "q": q_param,
        "per_page": min(API_PAGE_SIZE, amount),
    }

    repo_names = []
    page = 1

    print(f"Fetching up to {amount} repositories for {login} by relevance...")

    while len(repo_names) < amount:
        params["page"] = page
        response = _api_get(api_url, api_headers, params)

        if response.status_code != 200:
            raise RuntimeError(
                f"API request failed ({response.status_code}): {response.text[:200]}"
            )

        data = response.json()
        items = data.get("items", [])

        if not items:
            break

        for item in items:
            repo_names.append(item["full_name"])
            if len(repo_names) >= amount:
                break

        if len(items) < params["per_page"]:
            break

        page += 1

    return repo_names


def extract_events_from_clickhouse(repo_fullname, since_str, until_str):
    """Fetch events extremely fast from ClickHouse public github_events dataset."""
    url = "https://play.clickhouse.com/?user=play"

    where_clauses = [f"repo_name = '{repo_fullname}'"]

    if since_str:
        since_dt = parse_dt(since_str)
        since_formatted = since_dt.strftime("%Y-%m-%d %H:%M:%S")
        where_clauses.append(f"created_at >= '{since_formatted}'")

    if until_str:
        until_dt = parse_dt(until_str)
        until_formatted = until_dt.strftime("%Y-%m-%d %H:%M:%S")
        where_clauses.append(f"created_at < '{until_formatted}'")

    where_sql = " AND ".join(where_clauses)

    # query = f"""
    # SELECT
    #   event_type AS type,
    #   actor_login AS contributor,
    #   created_at,
    #   action,
    #   number,
    #   title,
    #   body,
    #   state,
    #   additions,
    #   deletions
    # FROM github_events
    # WHERE {where_sql}
    # ORDER BY created_at ASC
    # FORMAT CSVWithNames
    # """

    query = f"""
    SELECT *
    FROM github_events
    WHERE {where_sql}
    ORDER BY created_at ASC
    FORMAT CSVWithNames
    """

    print(f"Querying ClickHouse public dataset for {repo_fullname}...")

    # We use requests directly for the HTTP POST query
    response = requests.post(url, data=query.encode('utf-8'), timeout=120)
    if response.status_code != 200:
        raise RuntimeError(f"ClickHouse query failed ({response.status_code}): {response.text[:200]}")

    import io
    if not response.text.strip():
        return pd.DataFrame()

    df = pd.read_csv(io.StringIO(response.text), dtype=str)

    # Add 'date' column to match the format of original script
    if not df.empty and 'created_at' in df.columns:
        df['date'] = df['created_at'].str.split(' ').str[0].todatetime()

    return df


def _extract_github_events(repo_fullname, since_str, until_str):
    _validate_repo_fullname(repo_fullname)
    since_dt = parse_dt(since_str) if since_str else None
    until_dt = parse_dt(until_str) if until_str else None

    # 1. Extract commits from git log
    commits = get_git_commits(repo_fullname, since_str, until_str)
    push_events = make_push_events(commits, repo_fullname)
    print(f"Extracted {len(push_events)} PushEvents from git commits.")

    # 2. Extract Issues & PRs from GitHub API
    issue_events = get_github_issues_and_prs(repo_fullname, since_dt, until_dt)
    print(f"Extracted {len(issue_events)} Issues/PullRequests from GitHub API.")

    # 3. Extract Comments from GitHub API
    comment_events = get_github_comments(repo_fullname, since_dt, until_dt)
    print(f"Extracted {len(comment_events)} IssueComments from GitHub API.")

    # Merge and sort by actual datetime objects (not string comparison)
    all_events = push_events + issue_events + comment_events
    all_events = sorted(all_events, key=lambda x: x["created_at_dt"])

    # Drop the intermediate datetime column before saving
    for evt in all_events:
        del evt["created_at_dt"]

    # Save results
    df = pd.DataFrame(all_events)

    return df

def _save_events_to_csv(df, output_path):
    if len(df) > 0:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        df.to_csv(output_path, index=False)
        print(f"\nAll events successfully extracted and saved to: {output_path}")
    else:
        print("\nNo events found in the specified time period.")

    print(f"Total events extracted: {len(df)}")

    # if len(df) > 0:
    #     print("\nPreview of extracted events:")
    #     with pd.option_context("display.max_columns", None, "display.width", 1000):
    #         print(df.head(5)[["type", "contributor", "created_at", "date"]])

# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Extract GitHub Events for a specified period.",
    )
    parser.add_argument(
        "--repo_list_url", default=None,
        help="URL to a GitHub organization or user repository list, e.g., 'https://github.com/orgs/microsoft/repositories'",
    )
    parser.add_argument(
        "--repo_amount", type=int, default=10,
        help="Number of repositories to extract when using --repo_list_url (default: 10)",
    )
    parser.add_argument(
        "--save_separately", type=str, default="True",
        choices=["True", "False", "true", "false"],
        help="If True, save each repo's events to a separate CSV file named <repo_name>.csv when using --repo_list_url (default: True). If False, combines them into the file specified by --output.",
    )
    parser.add_argument(
        "--repo", required=None,
        help="Repository full name, e.g., 'ohs-foundation/android-fhir'",
    )
    parser.add_argument(
        "--use_clickhouse", action="store_true",
        help="Use ClickHouse public dataset for extremely fast event extraction containing 100%% of event types (Option B).",
    )
    parser.add_argument(
        "--since", default=None,
        help="Start time (ISO 8601), e.g., '2012-01-01T00:00:00Z'",
    )
    parser.add_argument(
        "--until", default=None,
        help="End time (ISO 8601), e.g., '2026-12-21T14:26:09Z'",
    )
    parser.add_argument("--output", help="Output CSV path or directory (required with --repo or when --save_separately=True)")
    args = parser.parse_args()

    save_separately = args.save_separately.lower() == "true"

    provided_modes = sum([
        args.repo is not None,
        args.repo_list_url is not None
    ])

    if provided_modes != 1:
        parser.error("Specify exactly one of --repo, --project_url, or --repo_list_url.")

    if args.repo_list_url:
        if not args.output:
            parser.error("--output is required with --repo_list_url (specifies directory if --save_separately=True, else file path).")

        repos = get_repos_from_list(args.repo_list_url, args.repo_amount)
        print(f"\nFound {len(repos)} repositories to process.")

        all_dfs = []
        for i, repo_fullname in enumerate(repos, 1):
            print(f"\n[{i}/{len(repos)}] Extracting events for repository: {repo_fullname}")
            try:
                if args.use_clickhouse:
                    df = extract_events_from_clickhouse(repo_fullname, args.since, args.until)
                else:
                    df = _extract_github_events(repo_fullname, args.since, args.until)

                if save_separately:
                    # Determine output file name based on repo name
                    repo_name = repo_fullname.split("/")[-1]
                    # args.output is treated as a directory if save_separately is True
                    out_dir = args.output
                    if not out_dir.endswith("/"):
                        out_dir += "/"
                    out_path = os.path.join(out_dir, f"{repo_name}.csv")
                    _save_events_to_csv(df, out_path)
                else:
                    all_dfs.append(df)
            except Exception as e:
                print(f"Error processing {repo_fullname}: {e}")

        if not save_separately and all_dfs:
            combined_df = pd.concat(all_dfs, ignore_index=True)
            # Sort combined data
            if "created_at" in combined_df.columns:
                combined_df = combined_df.sort_values(by="created_at")
            print(f"\nSaving combined events from all repositories...")
            _save_events_to_csv(combined_df, args.output)

    else:
        if not args.output:
            parser.error("--output is required with --repo.")

        print(f"Extracting events for repository: {args.repo}")
        if args.use_clickhouse:
            df = extract_events_from_clickhouse(args.repo, args.since, args.until)
        else:
            df = _extract_github_events(args.repo, args.since, args.until)
        _save_events_to_csv(df, args.output)


if __name__ == "__main__":
    main()
