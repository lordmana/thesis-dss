#!/usr/bin/env python3
"""Batch extractor for regional GitHub organizations data.

Extracts historical events into data/raw/github_events_more/ following the
project schema and conventions, with multi-level idempotency and quota backoff.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_BASE = PROJECT_ROOT / "data" / "raw" / "github_events_more"
COVERAGE_FILE = PROJECT_ROOT / "data" / "raw" / "github_events" / "_archive_coverage_daily.csv"
ORGS_JSON = PROJECT_ROOT / "scripts" / "top_regional_github_orgs.json"
SINCE_TIME = "2020-09-01T00:00:00Z"
UNTIL_TIME = "2025-10-01T00:00:00Z"


def load_target_orgs() -> List[Dict[str, str]]:
    if not ORGS_JSON.exists():
        raise FileNotFoundError(f"Missing configuration file: {ORGS_JSON}")
    with open(ORGS_JSON, "r", encoding="utf-8") as f:
        return json.load(f)


def get_selected_repos_from_manifest(manifest_path: Path) -> List[str]:
    if not manifest_path.exists():
        return []
    import pandas as pd
    try:
        df = pd.read_csv(manifest_path, dtype=str)
        if "selected" in df.columns and "full_name" in df.columns:
            selected = df[df["selected"].astype(str).str.strip().str.lower().isin(["true", "1"])]
            return selected["full_name"].tolist()
    except Exception as e:
        print(f"[WARN] Error reading {manifest_path}: {e}")
    return []


def run_repo_extraction(repo: str, output_dir: Path) -> bool:
    cmd = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "extract_github_events.py"),
        "--repo", repo,
        "--output_dir", str(output_dir),
        "--since", SINCE_TIME,
        "--until", UNTIL_TIME,
        "--resume",
    ]
    if COVERAGE_FILE.exists():
        cmd.extend(["--coverage_file", str(COVERAGE_FILE)])

    while True:
        print(f"  -> Extracting repository: {repo} ...")
        proc = subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=True, text=True)
        if proc.returncode == 0:
            print(f"  [OK] Successfully extracted {repo}")
            return True

        output = proc.stdout + "\n" + proc.stderr
        if proc.returncode == 42 or "[QUOTA_EXCEEDED]" in output:
            wait_sec = 3660
            for line in output.splitlines():
                if "wait_seconds=" in line:
                    try:
                        wait_sec = int(line.split("wait_seconds=")[1].split()[0])
                    except Exception:
                        pass
            print(f"  [QUOTA_EXCEEDED] ClickHouse quota hit. Sleeping for {wait_sec}s ...")
            time.sleep(wait_sec)
            print("  [RESUME] Retrying extraction after cooldown...")
            continue
        else:
            print(f"  [ERROR] Extraction failed for {repo} (exit {proc.returncode}):")
            print(output[-1000:] if len(output) > 1000 else output)
            return False


def main() -> int:
    orgs = load_target_orgs()
    OUTPUT_BASE.mkdir(parents=True, exist_ok=True)

    print(f"=================================================================")
    print(f"Regional GitHub Events Extractor Starting")
    print(f"Total target organizations: {len(orgs)}")
    print(f"Output directory: {OUTPUT_BASE}")
    print(f"Coverage baseline: {COVERAGE_FILE}")
    print(f"=================================================================")

    failed_repos: List[str] = []

    for i, org_info in enumerate(orgs, 1):
        org = org_info["org_name"]
        region = f"{org_info['continent']} / {org_info['country']}"
        org_dir = OUTPUT_BASE / org
        org_dir.mkdir(parents=True, exist_ok=True)

        completed_marker = org_dir / ".completed"
        if completed_marker.exists():
            print(f"\n[{i}/{len(orgs)}] [SKIP] Organization {org} ({region}) already completed.")
            continue

        print(f"\n[{i}/{len(orgs)}] Processing organization: {org} ({region})")
        manifest_path = org_dir / f"{org}_selection_manifest.csv"
        repos = get_selected_repos_from_manifest(manifest_path)
        if not repos:
            print(f"  [WARN] No selected repositories found in {manifest_path}, skipping.")
            continue

        all_ok = True
        for repo in repos:
            # Check if repo CSV already exists and is non-empty
            repo_clean = repo.replace("/", "_")
            csv_path = org_dir / f"{repo_clean}.csv"
            if csv_path.exists() and csv_path.stat().st_size > 1000:
                print(f"  [SKIP] Repo {repo} already extracted ({csv_path.stat().st_size} bytes).")
                continue

            success = run_repo_extraction(repo, org_dir)
            if not success:
                all_ok = False
                failed_repos.append(repo)

        if all_ok:
            now_iso = datetime.now(timezone.utc).isoformat()
            completed_marker.write_text(now_iso, encoding="utf-8")
            print(f"  [COMPLETE] Marked organization {org} as completed.")

    print(f"\n=================================================================")
    if failed_repos:
        print(f"[FINISHED WITH FAILURES] Failed repositories: {failed_repos}")
        return 1
    else:
        print(f"[ALL COMPLETED] All {len(orgs)} regional organizations extracted successfully.")
        return 0


if __name__ == "__main__":
    sys.exit(main())
