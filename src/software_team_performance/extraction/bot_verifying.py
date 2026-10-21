import json
import os
import time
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


def load_cache() -> dict:
    if os.path.exists(CACHE_FILE):
        with open(CACHE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_cache(cache: dict):
    with open(CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(cache, f, indent=2)


def verify_github_users(usernames: list[str]) -> pd.DataFrame:
    """批量查询 GitHub 用户类型，返回结构化验证结果"""
    cache = load_cache()
    results = []

    for name in usernames:
        # 去除 [bot] 后缀以便兼容 API 查询（API 通常接受完整名或主名）
        clean_name = name.strip()

        if clean_name in cache:
            results.append(cache[clean_name])
            continue

        url = f"https://api.github.com/users/{clean_name}"
        try:
            resp = requests.get(url, headers=HEADERS, timeout=10)
            if resp.status_code == 200:
                data = resp.json()
                record = {
                    "username": clean_name,
                    "exists": True,
                    "github_type": data.get("type"),  # 'Bot', 'User', 'Organization'
                    "is_verified_bot": data.get("type") == "Bot",
                    "created_at": data.get("created_at"),
                    "bio": data.get("bio", ""),
                }
            elif resp.status_code == 404:
                record = {
                    "username": clean_name,
                    "exists": False,
                    "github_type": "NotFound",
                    "is_verified_bot": True if "[bot]" in clean_name.lower() else False,
                    "created_at": None,
                    "bio": "",
                }
            elif resp.status_code in (403, 429):
                print(f"[RateLimit] 达到 API 限制，等待重试...")
                time.sleep(60)
                continue
            else:
                record = {
                    "username": clean_name,
                    "exists": None,
                    "github_type": f"Error_{resp.status_code}",
                    "is_verified_bot": False,
                    "created_at": None,
                    "bio": "",
                }
        except requests.RequestException as e:
            record = {
                "username": clean_name,
                "exists": None,
                "github_type": f"Exception_{str(e)}",
                "is_verified_bot": False,
                "created_at": None,
                "bio": "",
            }

        cache[clean_name] = record
        results.append(record)
        time.sleep(0.05)  # 避免突发高频触发限流

    save_cache(cache)
    
    return pd.DataFrame(results)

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