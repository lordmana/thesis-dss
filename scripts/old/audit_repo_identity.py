import argparse
import csv
import glob
import io
import os
import re
import sys
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set, Tuple

import pandas as pd
import requests

CH_PLAY_URL = "https://play.clickhouse.com/"
CH_DEFAULT_USER = "play"
GH_API_BASE = "https://api.github.com"
GH_ARCHIVE_START_TS = pd.to_datetime("2011-02-12 00:00:00").tz_localize("UTC")
STUDY_WINDOW_START_TS = pd.to_datetime("2020-09-01 00:00:00").tz_localize("UTC")
_QUOTA_INTERVAL_RE = re.compile(r"Interval will end at (\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})", re.IGNORECASE)


def get_gh_session() -> requests.Session:
    s = requests.Session()
    s.headers["Accept"] = "application/vnd.github+json"
    token = os.getenv("GITHUB_TOKEN")
    if token:
        s.headers["Authorization"] = f"Bearer {token}"
    return s


def gh_api_get(session: requests.Session, path: str, max_retries: int = 3) -> Optional[requests.Response]:
    url = f"{GH_API_BASE}{path}"
    for attempt in range(max_retries):
        try:
            resp = session.get(url, timeout=15, allow_redirects=True)
        except requests.RequestException:
            time.sleep(2 ** attempt)
            continue

        if resp.status_code in (403, 429) and resp.headers.get("X-RateLimit-Remaining") == "0":
            reset_ts = int(resp.headers.get("X-RateLimit-Reset", time.time() + 60))
            wait_sec = max(reset_ts - int(time.time()), 1) + 1
            print(f"  [GH_RATE_LIMIT] Rate limited. Waiting {wait_sec}s until reset...", file=sys.stderr)
            time.sleep(wait_sec)
            continue
        return resp
    return None


def ch_query(sql: str, params: Optional[Dict[str, str]] = None, timeout: int = 60, max_retries: int = 5) -> pd.DataFrame:
    q_params = {"user": CH_DEFAULT_USER}
    if params:
        for k, v in params.items():
            q_params[f"param_{k}"] = v

    data_payload = (sql.strip() + " FORMAT JSONEachRow").encode("utf-8")
    for attempt in range(max_retries):
        resp = requests.post(CH_PLAY_URL, params=q_params, data=data_payload, timeout=timeout)
        if resp.status_code != 200 or "__exception__" in resp.text or "DB::Exception" in resp.text:
            text = resp.text
            if "QUOTA_EXCEEDED" in text or "Code: 201" in text or "quota" in text.lower():
                match = _QUOTA_INTERVAL_RE.search(text)
                now_utc = datetime.now(timezone.utc)
                if match:
                    reset_dt = datetime.strptime(match.group(1), "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
                    wait_sec = max(10, int((reset_dt - now_utc).total_seconds()) + 5)
                else:
                    wait_sec = 65
                print(f"\n  [CH_QUOTA] Play quota reached. Sleeping {wait_sec}s until reset...", file=sys.stderr)
                time.sleep(wait_sec)
                continue

            err_msg = text[:300].replace("\n", " ")
            raise RuntimeError(f"ClickHouse HTTP {resp.status_code}: {err_msg}")

        text = resp.text.strip()
        if not text:
            return pd.DataFrame()
        return pd.read_json(io.StringIO(text), lines=True)

    raise RuntimeError("ClickHouse query exceeded retry limit due to quota.")


def load_manifest_repos(root_dir: str = "data/raw") -> List[str]:
    manifests = glob.glob(f"{root_dir}/**/*_selection_manifest.csv", recursive=True)
    all_repos: List[str] = []
    seen: Set[str] = set()
    for m in sorted(manifests):
        try:
            df = pd.read_csv(m)
            if "selected" in df.columns and "full_name" in df.columns:
                sel = df[df["selected"].astype(str).str.lower().isin(["true", "1"])]["full_name"].dropna().tolist()
                for r in sel:
                    r_clean = r.strip()
                    if r_clean and r_clean not in seen:
                        seen.add(r_clean)
                        all_repos.append(r_clean)
        except Exception:
            continue
    return all_repos


def audit_single_repo(
    repo_fullname: str,
    session: requests.Session,
    gap_days_threshold: int = 45,
) -> Dict[str, Any]:
    owner, short_name = repo_fullname.split("/", 1)
    res: Dict[str, Any] = {
        "repo": repo_fullname,
        "status": "ok",
        "canonical_name": repo_fullname,
        "repo_id": None,
        "gh_created_at": None,
        "ch_first_ts": None,
        "ch_first_number": None,
        "has_gap": False,
        "window_affected": False,
        "confirmed_aliases": [],
        "notes": [],
    }

    # 1. GitHub API 权威标识
    resp = gh_api_get(session, f"/repos/{repo_fullname}")
    if resp is None:
        res["status"] = "network_error"
        res["notes"].append("GitHub API request failed")
        return res
    if resp.status_code != 200:
        res["status"] = f"gh_{resp.status_code}"
        res["notes"].append(f"GitHub API returned HTTP {resp.status_code}")
        return res

    gh_meta = resp.json()
    canonical_name = gh_meta.get("full_name") or repo_fullname
    res["canonical_name"] = canonical_name
    res["repo_id"] = gh_meta.get("id")

    gh_created_raw = gh_meta.get("created_at")
    gh_created_ts = pd.to_datetime(gh_created_raw).tz_convert("UTC") if gh_created_raw else None
    res["gh_created_at"] = str(gh_created_ts) if gh_created_ts is not None else None

    if canonical_name.lower() != repo_fullname.lower():
        res["notes"].append(f"Queried '{repo_fullname}' but GitHub canonical is '{canonical_name}'")
        res["has_gap"] = True

    # 2. ClickHouse 查询该名称全历史起点与首个 Issue/PR 序号
    sql_first = """
    SELECT
        min(created_at) AS first_ts,
        argMinIf(number, created_at, event_type IN ('IssuesEvent', 'PullRequestEvent') AND number > 0) AS first_num
    FROM default.github_events
    WHERE repo_name = {repo:String}
    """
    try:
        first_df = ch_query(sql_first, {"repo": repo_fullname})
    except Exception as e:
        res["notes"].append(f"ClickHouse query failed: {e}")
        return res

    if first_df.empty or pd.isna(first_df.loc[0, "first_ts"]):
        res["notes"].append("No events found in ClickHouse under this name")
        res["has_gap"] = True
        return res

    ch_first_str = str(first_df.loc[0, "first_ts"])
    ch_first_ts = pd.to_datetime(ch_first_str).tz_localize("UTC")
    ch_first_num = int(first_df.loc[0, "first_num"] or 0)
    res["ch_first_ts"] = str(ch_first_ts)
    res["ch_first_number"] = ch_first_num

    # 计算合理起点（考虑 2011-02 GH Archive 起始日）
    effective_origin = max(gh_created_ts, GH_ARCHIVE_START_TS) if gh_created_ts is not None else GH_ARCHIVE_START_TS
    gap_days = (ch_first_ts - effective_origin).days

    if gap_days > gap_days_threshold:
        res["has_gap"] = True
        res["notes"].append(f"Late debut: first event is {gap_days} days after effective creation ({effective_origin.date()})")

    if ch_first_num > 50:
        res["has_gap"] = True
        res["notes"].append(f"First Issue/PR number is high: #{ch_first_num}")

    # 3. 候选别名检索：
    # 策略区分：
    # A. 若该仓库在 2020-09-01 之前就已在当前名称下活跃，窗口内事件天然完整（SAFE_PRE_WINDOW）。
    #    此时仅需极低开销检测大小写漂移（精确比对，无前缀通配符），避免对通用词（如 javascript/docs/cli）拉取数千个旧分支而卡死。
    # B. 若首次出现时间在 2020-09-01 之后且存在延迟（WINDOW_TRUNCATED 候选），说明更名发生在研究窗口内部。
    #    此时在 ClickHouse 中反查同短名候选，且按事件量降序取 Top 15、门槛 n>=30，防范通用词暴力遍历耗尽 GitHub API 配额。
    if res["has_gap"]:
        if ch_first_ts < STUDY_WINDOW_START_TS:
            sql_case_only = """
            SELECT repo_name, min(created_at) AS first_ts, max(created_at) AS last_ts, count() AS n
            FROM default.github_events
            WHERE lower(repo_name) = lower({repo:String})
              AND repo_name != {repo:String}
            GROUP BY repo_name
            """
            try:
                cand_df = ch_query(sql_case_only, {"repo": repo_fullname})
            except Exception:
                cand_df = pd.DataFrame()
        else:
            sql_candidates = """
            SELECT
                repo_name,
                min(created_at) AS first_ts,
                max(created_at) AS last_ts,
                count() AS n
            FROM default.github_events
            WHERE lower(repo_name) LIKE {pattern:String}
              AND repo_name != {repo:String}
            GROUP BY repo_name
            HAVING (lower(repo_name) = lower({repo:String}))
                OR (
                    min(created_at) <= toDateTime({ch_first:String})
                    AND max(created_at) <= toDateTime({ch_first:String}) + INTERVAL 30 DAY
                    AND n >= 30
                )
            ORDER BY n DESC
            LIMIT 15
            """
            try:
                cand_df = ch_query(sql_candidates, {
                    "pattern": f"%/{short_name.lower()}",
                    "repo": repo_fullname,
                    "ch_first": ch_first_str,
                })
            except Exception as e:
                res["notes"].append(f"Candidate search failed: {e}")
                cand_df = pd.DataFrame()

        # 4. GitHub API 逐个对高疑候选进行 ID 比对（最多 15 个）
        if not cand_df.empty:
            for row in cand_df.itertuples():
                cand_name = str(row.repo_name)
                c_resp = gh_api_get(session, f"/repos/{cand_name}")
                if c_resp is not None and c_resp.status_code == 200:
                    c_data = c_resp.json()
                    c_id = c_data.get("id")
                    c_canonical = c_data.get("full_name")
                    if c_id == res["repo_id"]:
                        res["confirmed_aliases"].append({
                            "alias_name": cand_name,
                            "canonical": c_canonical,
                            "events_in_ch": int(row.n),
                            "first_seen": str(row.first_ts),
                            "last_seen": str(row.last_ts),
                            "type": "case_variant" if cand_name.lower() == repo_fullname.lower() else "transfer",
                        })

        if res["confirmed_aliases"]:
            alias_summary = "; ".join(f"{a['alias_name']} ({a['type']}, {a['events_in_ch']} events)" for a in res["confirmed_aliases"])
            res["notes"].append(f"Confirmed aliases found: {alias_summary}")

    if ch_first_ts is not None:
        if ch_first_ts > STUDY_WINDOW_START_TS and res["has_gap"]:
            res["window_affected"] = True
            res["notes"].append("WINDOW_TRUNCATED: First event in ClickHouse is after 2020-09-01; extracted events in window are incomplete")
        elif res["has_gap"]:
            res["window_affected"] = False
            res["notes"].append("SAFE_PRE_WINDOW: Gap/rename occurred before study window (2020-09-01); extracted data in window is intact")

    return res


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit extracted GitHub repos for renames, migrations, and case drift.")
    parser.add_argument("--repo", type=str, default=None, help="Specific repo to audit (e.g. 'microsoft/vscode')")
    parser.add_argument("--sample", type=int, default=5, help="Number of sample repos across different orgs to test (default: 5)")
    parser.add_argument("--all", action="store_true", help="Audit all selected repos from existing manifests")
    parser.add_argument("--output", type=str, default="data/raw/repo_identity_audit_all.csv", help="Output audit report path")
    parser.add_argument("--no-resume", action="store_true", help="Overwrite existing output without resuming")
    args = parser.parse_args()

    session = get_gh_session()
    has_token = bool(os.getenv("GITHUB_TOKEN"))
    print(f"=== GitHub Repository Identity & Migration Audit ===")
    print(f"GitHub Token Configured: {has_token}")

    repos_to_audit: List[str] = []
    if args.repo:
        repos_to_audit = [args.repo]
    else:
        manifest_repos = load_manifest_repos()
        print(f"Total extracted repos discovered in manifests: {len(manifest_repos)}")
        if args.all:
            repos_to_audit = manifest_repos
        else:
            seen_orgs: Set[str] = set()
            for r in manifest_repos:
                org = r.split("/")[0]
                if org not in seen_orgs:
                    seen_orgs.add(org)
                    repos_to_audit.append(r)
                    if len(repos_to_audit) >= args.sample:
                        break

    # Resume support: load existing valid results
    completed_repos: Dict[str, Dict[str, Any]] = {}
    if not args.no_resume and os.path.exists(args.output) and os.path.getsize(args.output) > 0:
        try:
            existing_df = pd.read_csv(args.output)
            valid_existing = existing_df[
                ~existing_df["notes"].astype(str).str.contains("QUOTA_EXCEEDED|ClickHouse query failed", na=False)
                & (existing_df["status"] != "network_error")
            ]
            for _, r in valid_existing.iterrows():
                completed_repos[r["repo"]] = dict(r)
            print(f"Loaded {len(completed_repos)} previously completed valid audits from {args.output}")
        except Exception as e:
            print(f"Warning: could not read existing {args.output}: {e}")

    print(f"Auditing {len(repos_to_audit)} repositories (Remaining to process: {len(repos_to_audit) - len(completed_repos)})...")
    print("-" * 80)

    fieldnames = [
        "repo", "status", "canonical_name", "repo_id", "gh_created_at",
        "ch_first_ts", "ch_first_number", "has_gap", "window_affected",
        "confirmed_aliases_count", "confirmed_aliases_detail", "notes"
    ]

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    all_results: Dict[str, Dict[str, Any]] = dict(completed_repos)

    for idx, repo in enumerate(repos_to_audit, 1):
        if repo in completed_repos:
            continue

        print(f"[{idx}/{len(repos_to_audit)}] Auditing: {repo} ...", end=" ", flush=True)
        t0 = time.time()
        res = audit_single_repo(repo, session)
        elapsed = time.time() - t0

        if res["window_affected"]:
            status_tag = "[WINDOW_TRUNCATED]"
        elif res["has_gap"]:
            status_tag = "[SAFE_PRE_WINDOW]"
        else:
            status_tag = "[CLEAN]"
        print(f"{status_tag} ({elapsed:.1f}s)")

        if res["confirmed_aliases"]:
            for a in res["confirmed_aliases"]:
                print(f"      -> Confirmed Alias: {a['alias_name']} [{a['type']}] ({a['events_in_ch']} events)")
        elif res["notes"]:
            print(f"      -> Note: {res['notes'][0]}")

        all_results[repo] = {
            "repo": res["repo"],
            "status": res["status"],
            "canonical_name": res["canonical_name"],
            "repo_id": res["repo_id"],
            "gh_created_at": res["gh_created_at"],
            "ch_first_ts": res["ch_first_ts"],
            "ch_first_number": res["ch_first_number"],
            "has_gap": res["has_gap"],
            "window_affected": res["window_affected"],
            "confirmed_aliases_count": len(res["confirmed_aliases"]),
            "confirmed_aliases_detail": "; ".join(a["alias_name"] for a in res["confirmed_aliases"]),
            "notes": " | ".join(res["notes"]),
        }

        # Incremental save
        pd.DataFrame(list(all_results.values()), columns=fieldnames).to_csv(args.output, index=False)

    print("-" * 80)
    print(f"Audit completed. Summary written to {args.output}")

    window_affected_count = sum(1 for r in all_results.values() if r.get("window_affected"))
    pre_window_gap_count = sum(1 for r in all_results.values() if r.get("has_gap") and not r.get("window_affected"))
    clean_count = sum(1 for r in all_results.values() if not r.get("has_gap"))
    print(f"Summary: Total={len(all_results)}, Clean={clean_count}, Safe (Pre-2020 Gaps)={pre_window_gap_count}, Truncated in Window={window_affected_count}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
