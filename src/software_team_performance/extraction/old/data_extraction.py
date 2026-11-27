"""Core repository event extraction, multi-dimensional classification, and summary caching."""

import concurrent.futures
import csv
import os
from typing import Any, Dict, List, Optional, Set

import pandas as pd

from software_team_performance.extraction.bot_filtering import is_contributor_name_bot
from software_team_performance.extraction.interactive_table_template import generate_interactive_html
from software_team_performance.extraction.org_metadata import (
    DEFAULT_ORG_METADATA,
    EVENT_TYPE_WHITELIST,
    ORG_METADATA_MAP,
    classify_repository_metrics,
    get_org_metadata,
)

__all__ = [
    "ORG_METADATA_MAP",
    "DEFAULT_ORG_METADATA",
    "EVENT_TYPE_WHITELIST",
    "get_org_metadata",
    "classify_repository_metrics",
    "scan_single_repo_events",
    "summarize_extracted_repositories",
    "render_interactive_repo_table",
    "get_project_root",
    "resolve_project_path",
]


def get_project_root() -> str:
    """Find repository root by walking up from this file looking for pyproject.toml or .git."""
    current = os.path.abspath(__file__)
    for _ in range(10):
        parent = os.path.dirname(current)
        if os.path.exists(os.path.join(parent, "pyproject.toml")) or os.path.exists(os.path.join(parent, ".git")):
            return parent
        if parent == current:
            break
        current = parent
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../.."))


def resolve_project_path(path: Optional[str]) -> Optional[str]:
    """Resolve a path relative to the project root directory.

    Always prioritizes the canonical project root over CWD to prevent accidental
    shadowing when scripts/notebooks are executed from subdirectories like `notebooks/`.
    """
    if not path or os.path.isabs(path):
        return path

    root = get_project_root()
    root_path = os.path.abspath(os.path.join(root, path))

    # 1. If path exists under project root, always use project root
    if os.path.exists(root_path):
        return root_path

    # 2. If it exists in CWD but not project root, use CWD
    cwd_path = os.path.abspath(path)
    if os.path.exists(cwd_path):
        return cwd_path

    # 3. Default to project root for new files/dirs
    return root_path



def _read_manifest_metadata(org_dir: str, repo_name: str) -> Dict[str, Any]:

    """Read repository characteristics from the organization selection manifest if present."""
    if not org_dir or not os.path.isdir(org_dir):
        return {}

    org_name = os.path.basename(org_dir.rstrip(os.sep))
    manifest_candidates = [
        os.path.join(org_dir, f"{org_name}_selection_manifest.csv"),
    ]
    # Check any selection manifest in directory
    for f in os.listdir(org_dir):
        if f.endswith("_selection_manifest.csv"):
            manifest_candidates.append(os.path.join(org_dir, f))

    for m_path in manifest_candidates:
        if os.path.isfile(m_path):
            try:
                df_manifest = pd.read_csv(m_path)
                match = df_manifest[df_manifest["full_name"] == repo_name]
                if not match.empty:
                    row = match.iloc[0].to_dict()
                    return {
                        "stars": int(row.get("stars", 0)) if pd.notna(row.get("stars")) else 0,
                        "language": str(row.get("language", "Unknown")) if pd.notna(row.get("language")) else "Unknown",
                        "topics": str(row.get("topics", "")) if pd.notna(row.get("topics")) else "",
                        "repo_created_at": str(row.get("created_at", "")),
                        "repo_pushed_at": str(row.get("pushed_at", "")),
                        "archived": bool(row.get("archived", False)),
                        "fork": bool(row.get("fork", False)),
                        "manifest_events": int(row.get("ch_events_in_window", 0)) if pd.notna(row.get("ch_events_in_window")) else 0,
                        "manifest_active_years": int(row.get("ch_active_years", 0)) if pd.notna(row.get("ch_active_years")) else 0,
                    }
            except Exception:
                pass
    return {}


def scan_single_repo_events(csv_path: str, org_dir: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Scan and aggregate metrics for a single repository event CSV file.

    Optimized for multi-gigabyte datasets via streaming prefix-matching.
    """
    if not os.path.isfile(csv_path):
        return None

    if org_dir is None:
        org_dir = os.path.dirname(os.path.abspath(csv_path))

    file_stat = os.stat(csv_path)
    file_size_bytes = file_stat.st_size

    # Infer repo name from filename e.g. adobe_alloy.csv -> adobe/alloy
    base_file = os.path.basename(csv_path)
    if base_file.endswith(".csv"):
        clean_name = base_file[:-4]
    else:
        clean_name = base_file

    parts = clean_name.split("_", 1)
    if len(parts) == 2:
        org_name, repo_sub = parts[0], parts[1]
        repo_name = f"{org_name}/{repo_sub}"
    else:
        org_name = os.path.basename(org_dir.rstrip(os.sep))
        repo_name = f"{org_name}/{clean_name}"

    prefix = f"{repo_name},"
    quoted_prefix = f'"{repo_name}",'

    total_events = 0
    all_actors: Set[str] = set()
    human_actors: Set[str] = set()
    bot_actors: Set[str] = set()
    active_years: Set[int] = set()
    active_months: Set[str] = set()

    pull_requests = 0
    pull_request_reviews = 0
    pushes = 0
    issues = 0
    releases = 0
    earliest_date = "9999-99-99"
    latest_date = "0000-00-00"

    with open(csv_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith(prefix) or line.startswith(quoted_prefix):
                cols = line.split(",", 4)
                if len(cols) >= 4:
                    total_events += 1
                    evt = cols[1].strip('"\r\n ')
                    actor = cols[2].strip('"\r\n ')
                    timestamp = cols[3].strip('"\r\n ')

                    all_actors.add(actor)
                    if is_contributor_name_bot(actor):
                        bot_actors.add(actor)
                    else:
                        human_actors.add(actor)

                    if len(timestamp) >= 10:
                        date_str = timestamp[:10]
                        if date_str < earliest_date:
                            earliest_date = date_str
                        if date_str > latest_date:
                            latest_date = date_str
                        try:
                            year = int(timestamp[:4])
                            active_years.add(year)
                            active_months.add(timestamp[:7])
                        except ValueError:
                            pass

                    if evt == "PullRequestEvent":
                        pull_requests += 1
                    elif evt in ("PullRequestReviewEvent", "PullRequestReviewCommentEvent"):
                        pull_request_reviews += 1
                    elif evt == "PushEvent":
                        pushes += 1
                    elif evt in ("IssuesEvent", "IssueCommentEvent"):
                        issues += 1
                    elif evt == "ReleaseEvent":
                        releases += 1

    if earliest_date == "9999-99-99":
        earliest_date = "N/A"
    if latest_date == "0000-00-00":
        latest_date = "N/A"

    # Upstream manifest properties
    manifest_meta = _read_manifest_metadata(org_dir, repo_name)
    stars = manifest_meta.get("stars", 0)
    language = manifest_meta.get("language", "Unknown")
    topics = manifest_meta.get("topics", "")

    # Enterprise & Geographic classification
    org_meta = get_org_metadata(org_name)
    enterprise = org_meta["enterprise"]
    continent = org_meta["continent"]
    country = org_meta["country"]
    org_category = org_meta["org_category"]

    # Deterministic metric tiers
    tiers = classify_repository_metrics(
        contributors_total=len(all_actors),
        contributors_human=len(human_actors),
        active_years=len(active_years),
        active_months=len(active_months),
        total_events=total_events,
        stars=stars,
    )

    reviews_per_pr = round(pull_request_reviews / max(1, pull_requests), 2)
    human_ratio = round(len(human_actors) / max(1, len(all_actors)), 3)

    return {
        "repo_name": repo_name,
        "org_name": org_name,
        "enterprise": enterprise,
        "continent": continent,
        "country": country,
        "org_category": org_category,
        "language": language,
        "stars": stars,
        "topics": topics,
        "total_events": total_events,
        "contributors_total": len(all_actors),
        "contributors_human": len(human_actors),
        "contributors_bot": len(bot_actors),
        "human_contributor_ratio": human_ratio,
        "pull_requests": pull_requests,
        "pull_request_reviews": pull_request_reviews,
        "reviews_per_pr": reviews_per_pr,
        "pushes": pushes,
        "issues": issues,
        "releases": releases,
        "active_years_count": len(active_years),
        "active_months_count": len(active_months),
        "earliest_event": earliest_date,
        "latest_event": latest_date,
        "contributor_tier": tiers["contributor_tier"],
        "time_coverage": tiers["time_coverage"],
        "continuity_tier": tiers["continuity_tier"],
        "event_scale_tier": tiers["event_scale_tier"],
        "stars_tier": tiers["stars_tier"],
        "file_size_bytes": file_size_bytes,
        "csv_path": csv_path,
    }


def _worker_scan_repo(task: tuple) -> Optional[Dict[str, Any]]:
    csv_path, org_dir = task
    return scan_single_repo_events(csv_path, org_dir)


def summarize_extracted_repositories(
    data_dir: str = "data/raw/github_events",
    cache_path: str = "data/raw/github_events/_cache/extracted_repos_summary.csv",
    use_cache: bool = True,
    max_workers: int = 8,
) -> pd.DataFrame:
    """Summarize all extracted repositories across organizations with disk caching and parallel execution.

    Args:
        data_dir: Base directory containing organization subdirectories.
        cache_path: File path to save/load pre-aggregated summary CSV.
        use_cache: If True and cache_path exists, load from disk immediately.
        max_workers: Concurrency level for scanning repository files.

    Returns:
        Pandas DataFrame containing aggregated repository metrics sorted by total_events desc.
    """
    resolved_data_dir = resolve_project_path(data_dir)
    resolved_cache_path = resolve_project_path(cache_path) if cache_path else None

    # Fallback to project root canonical path if resolved directory lacks organization manifests
    root_data_dir = os.path.join(get_project_root(), "data/raw/github_events")
    root_cache_path = os.path.join(root_data_dir, "_cache/extracted_repos_summary.csv")

    def _has_org_manifests(d: Optional[str]) -> bool:
        if not d or not os.path.isdir(d):
            return False
        for item in os.listdir(d):
            if item.startswith(("_", ".")):
                continue
            item_path = os.path.join(d, item)
            if os.path.isdir(item_path):
                m = os.path.join(item_path, f"{item}_selection_manifest.csv")
                if os.path.isfile(m):
                    return True
        return False

    if not _has_org_manifests(resolved_data_dir) and _has_org_manifests(root_data_dir):
        resolved_data_dir = root_data_dir
        if not resolved_cache_path or not os.path.isfile(resolved_cache_path) or os.path.getsize(resolved_cache_path) <= 30:
            resolved_cache_path = root_cache_path

    # Load from cache if valid and non-empty
    if use_cache and resolved_cache_path and os.path.isfile(resolved_cache_path):
        if os.path.getsize(resolved_cache_path) > 30:
            try:
                df_cached = pd.read_csv(resolved_cache_path)
                if not df_cached.empty and "repo_name" in df_cached.columns:
                    return df_cached
            except Exception:
                pass

    tasks: List[tuple] = []

    # Identify target repositories from selection manifests
    if resolved_data_dir and os.path.isdir(resolved_data_dir):
        for entry in sorted(os.listdir(resolved_data_dir)):
            if entry.startswith("_") or entry.startswith("."):
                continue
            org_dir = os.path.join(resolved_data_dir, entry)
            if not os.path.isdir(org_dir):
                continue

            manifest_file = os.path.join(org_dir, f"{entry}_selection_manifest.csv")
            if os.path.isfile(manifest_file):
                try:
                    m_df = pd.read_csv(manifest_file)
                    selected_df = m_df[m_df.get("selected", False) == True]
                    for _, row in selected_df.iterrows():
                        r_name = row["full_name"]
                        clean_r = r_name.replace("/", "_")
                        csv_file = os.path.join(org_dir, f"{clean_r}.csv")
                        if os.path.isfile(csv_file):
                            tasks.append((csv_file, org_dir))
                except Exception:
                    pass

    records: List[Dict[str, Any]] = []
    if tasks:
        with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
            results = executor.map(_worker_scan_repo, tasks, chunksize=4)
            for res in results:
                if res:
                    records.append(res)

    df_summary = pd.DataFrame(records)
    if df_summary.empty:
        raise FileNotFoundError(
            f"No extracted repositories could be summarized under data_dir='{resolved_data_dir}'. "
            f"Please verify that organization directories and selection manifests exist."
        )

    df_summary.sort_values(by="total_events", ascending=False, inplace=True)
    df_summary.reset_index(drop=True, inplace=True)

    # Persist cache only if non-empty
    if resolved_cache_path:
        cache_dir = os.path.dirname(resolved_cache_path)
        if cache_dir and not os.path.exists(cache_dir):
            os.makedirs(cache_dir, exist_ok=True)
        df_summary.to_csv(resolved_cache_path, index=False)

    return df_summary


def render_interactive_repo_table(
    df: Optional[pd.DataFrame] = None,
    data_dir: str = "data/raw/github_events",
    output_html_path: str = "reports/extracted_repos_interactive.html",
    display_in_notebook: bool = True,
) -> str:
    """Generate self-contained interactive web table dashboard for extracted repository metrics.

    Args:
        df: Optional pre-computed DataFrame. If None, computes from data_dir.
        data_dir: Data directory to summarize if df is None.
        output_html_path: Optional path to save HTML file.
        display_in_notebook: If True and in Jupyter, renders embedded HTML directly.

    Returns:
        Complete HTML string.
    """
    resolved_data_dir = resolve_project_path(data_dir)
    resolved_output_path = resolve_project_path(output_html_path) if output_html_path else None

    if df is None:
        df = summarize_extracted_repositories(data_dir=resolved_data_dir)

    records = df.to_dict(orient="records")
    html_content = generate_interactive_html(records)

    if resolved_output_path:
        out_dir = os.path.dirname(resolved_output_path)
        if out_dir and not os.path.exists(out_dir):
            os.makedirs(out_dir, exist_ok=True)
        with open(resolved_output_path, "w", encoding="utf-8") as f:
            f.write(html_content)

    if display_in_notebook:
        try:
            from IPython.display import HTML, display
            display(HTML(html_content))
        except (ImportError, Exception):
            pass

    return html_content

