import re
import pandas as pd
import polars as pl


_BOT_PATTERNS = [
    'bot', 'Bot', 'BOT',
    'automation', 'auto',
    '[bot]', '-bot', '_bot',
    'dependabot', 'codecov',
    'stale', 'renovate',
    'CI', 'cd', 'CD',
    'github-actions'
]
_BOT_PATTERN = '|'.join(re.escape(pattern) for pattern in _BOT_PATTERNS)


def is_contributor_bot(contributor_name: str | pl.Expr) -> bool | pl.Expr:
    if isinstance(contributor_name, pl.Expr):
        return contributor_name.str.contains(_BOT_PATTERN)

    return any(pattern in contributor_name for pattern in _BOT_PATTERNS)

# def is_contributor_name_bot(contributor_name: str) -> float:
#     bot_name_pattern = re.compile(
#         r"(\[bot\]|bot$|^bot-|ci-|automation|service-account|stale|github-actions|dependentbot|codecov)",
#         re.IGNORECASE,
#     )
    
#     return 1.0 if bot_name_pattern.search(contributor_name) else 0.0

def is_contributor_name_bot(contributor_name: str | pl.Expr) -> bool | pl.Expr:
    bot_name_pattern = re.compile(
        r"(\[bot\]|bot$|^bot-|ci-|automation|service-account|stale|github-actions|dependentbot|codecov)",
        re.IGNORECASE,
    )

    if isinstance(contributor_name, pl.Expr):
        return contributor_name.str.contains(bot_name_pattern.pattern, strict=False)

    return bot_name_pattern.search(contributor_name) is not None

def calculate_entropy_score(created_at: str) -> float:
    """_summary_
    Calculate a score based on the normalized Circadian entropy
    Args:
        created_at (str): GitHub event timestamp

    Returns:
        float: An indication score (1.0 or 0.0)
    """
    
    
    
    return 0.0

def check_event_interval(created_at: str) -> float:
    timestamp = pd.to_datetime(created_at)
    
    
    return 0.0

def prepare_bot_list(df_users: pd.DataFrame, bot_locator: str = "is_verified_bot", name_col: str = "username") -> list:
    bots = df_users[df_users[bot_locator]][name_col]
    
    return bots.to_list()

def remove_bot_events(df_event: pd.DataFrame, bot_list: list, name_col: str = "contributor") -> int:
    bots = df_event[name_col].isin(bot_list)
    df_filtered = df_event[~bots]
    
    return df_filtered