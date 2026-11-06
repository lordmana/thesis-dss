import json
import os
import re
import time
from urllib.parse import quote

import pandas as pd
import requests
import asyncio
import aiohttp
from pathlib import Path

GITHUB_TOKEN = os.getenv("GITHUB_TOKEN")
HEADERS = {
    "Accept": "application/vnd.github.v3+json",
    "User-Agent": "Bot-Verifier-Script",
}
if GITHUB_TOKEN:
    HEADERS["Authorization"] = f"token {GITHUB_TOKEN}"

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CACHE_FILE = PROJECT_ROOT / "data" / "cache" / "user_type_cache.json"
_KNOWN_GITHUB_TYPES = {"Bot", "User", "Organization"}
_MAX_RATE_LIMIT_RETRIES = 2
_MAX_RATE_LIMIT_WAIT = 60


def load_cache() -> dict:
    if os.path.exists(CACHE_FILE):
        with open(CACHE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_cache(cache: dict):
    with open(CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(cache, f, indent=2)


def verify_github_users(usernames: list[str]) -> pd.DataFrame:
    """查询账号类型；未知结果保持为 pd.NA，避免误判为真人或 Bot。"""
    cache = load_cache()
    results = []

    for name in usernames:
        clean_name = name.strip() if isinstance(name, str) else ""
        if not clean_name:
            results.append(_verification_record(name, "InvalidInput"))
            continue

        cached_record = _cached_verification_record(cache.get(clean_name), clean_name)
        if cached_record is not None:
            results.append(cached_record)
            continue

        record = None
        url = f"https://api.github.com/users/{quote(clean_name, safe='')}"
        for attempt in range(_MAX_RATE_LIMIT_RETRIES + 1):
            try:
                resp = requests.get(url, headers=HEADERS, timeout=10)
            except requests.RequestException as exc:
                record = _verification_record(clean_name, f"RequestError: {exc}")
                break

            if resp.status_code == 200:
                try:
                    data = resp.json()
                except ValueError:
                    record = _verification_record(clean_name, "InvalidResponse")
                    break

                github_type = data.get("type")
                if github_type not in _KNOWN_GITHUB_TYPES:
                    record = _verification_record(
                        clean_name, "UnknownAccountType", exists=True,
                        github_type=github_type,
                    )
                    break

                record = _verification_record(
                    clean_name,
                    "Verified",
                    exists=True,
                    github_type=github_type,
                    created_at=data.get("created_at"),
                    bio=data.get("bio") or "",
                )
                cache[clean_name] = record
                break

            if resp.status_code == 404:
                record = _verification_record(clean_name, "NotFound", exists=False)
                break

            if _is_rate_limited(resp):
                retry_after = _rate_limit_delay(resp)
                if (
                    attempt < _MAX_RATE_LIMIT_RETRIES
                    and retry_after <= _MAX_RATE_LIMIT_WAIT
                ):
                    time.sleep(retry_after)
                    continue
                record = _verification_record(
                    clean_name, "RateLimited", retry_after=retry_after
                )
                break

            record = _verification_record(
                clean_name, f"HTTP_{resp.status_code}"
            )
            break

        if record is None:
            record = _verification_record(clean_name, "Unknown")

        results.append(record)
        time.sleep(0.05)

    save_cache(cache)
    result_frame = pd.DataFrame(results)
    if not result_frame.empty:
        result_frame["exists"] = pd.array(result_frame["exists"], dtype="boolean")
        result_frame["is_verified_bot"] = pd.array(
            result_frame["is_verified_bot"], dtype="boolean"
        )
        result_frame["is_non_human"] = pd.array(
            result_frame["is_non_human"], dtype="boolean"
        )
    return result_frame


def _verification_record(
    username,
    verification_status,
    *,
    exists=None,
    github_type=None,
    created_at=None,
    bio="",
    retry_after=None,
):
    verified = github_type in _KNOWN_GITHUB_TYPES
    return {
        "username": username,
        "exists": exists,
        "github_type": github_type or verification_status,
        "is_verified_bot": github_type == "Bot" if verified else pd.NA,
        "is_non_human": github_type in {"Bot", "Organization"} if verified else pd.NA,
        "verification_status": verification_status,
        "created_at": created_at,
        "bio": bio,
        "retry_after": retry_after,
    }


def _cached_verification_record(record, username):
    if not isinstance(record, dict):
        return None
    github_type = record.get("github_type")
    if record.get("exists") is not True or github_type not in _KNOWN_GITHUB_TYPES:
        return None
    return _verification_record(
        username,
        "Verified",
        exists=True,
        github_type=github_type,
        created_at=record.get("created_at"),
        bio=record.get("bio") or "",
    )


def _is_rate_limited(response):
    if response.status_code == 429:
        return True
    if response.status_code != 403:
        return False
    if response.headers.get("X-RateLimit-Remaining") == "0":
        return True
    if response.headers.get("Retry-After") is not None:
        return True
    try:
        message = response.json().get("message", "")
    except (ValueError, AttributeError):
        return False
    return bool(re.search(r"rate.?limit|secondary rate", message, re.IGNORECASE))


def _rate_limit_delay(response):
    retry_after = response.headers.get("Retry-After")
    if retry_after is not None:
        try:
            return max(0, int(float(retry_after)))
        except ValueError:
            pass

    reset_at = response.headers.get("X-RateLimit-Reset")
    if reset_at is not None:
        try:
            return max(0, int(float(reset_at) - time.time()))
        except ValueError:
            pass

    return _MAX_RATE_LIMIT_WAIT

def fetch_users_batch_graphql(usernames, token=GITHUB_TOKEN):
    # 构建 GraphQL 别名查询块
    query_parts = []
    for i, user in enumerate(usernames):
        # GraphQL 要求别名不能以数字开头，且不能包含特殊字符
        safe_alias = f"user_{i}" 
        query_parts.append(f'{safe_alias}: user(login: "{user}") {{ login isBountyHunter ...on Bot {{ id }} }}')
    
    query = "query { " + " ".join(query_parts) + " }"
    
    headers = {"Authorization": f"Bearer {token}"}
    response = requests.post("https://api.github.com/graphql", json={"query": query}, headers=headers)
    return response.json()


async def verify_github_users_async(usernames, token=GITHUB_TOKEN):
    headers = {
        "Authorization": f"token {token}",
        "Accept": "application/vnd.github.v3+json"
    }
    results = {}
    
    async with aiohttp.ClientSession(headers=headers) as session:
        # 并发信号量：限制最高 50 并发，防止触发 GitHub Abuse Rate Limit (防滥用机制)
        semaphore = asyncio.Semaphore(50)
        
        async def fetch(username):
            async with semaphore:
                async with session.get(f"https://api.github.com/users/{username}") as resp:
                    if resp.status == 200:
                        data = await resp.json()
                        # 精确返回账号类型：'User', 'Bot', 'Organization'
                        results[username] = data.get("type")
                        results["bio"] = data.get("bio", "")
                    else:
                        results[username] = "Invalid_Or_RateLimited"
                        
        # 将所有网络请求推入事件循环池
        tasks = [fetch(u) for u in usernames]
        await asyncio.gather(*tasks)
        
    return results

# Jupyter 单元格调用方式：
# bot_double_check = await verify_github_users_async(message_outliner.contributor.unique().tolist(), "YOUR_TOKEN")