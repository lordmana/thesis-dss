import re
import pandas as pd

def is_contributor_bot(contributor_name: str) -> bool:
    bot_patterns = [
        'bot', 'Bot', 'BOT',
        'automation', 'auto',
        '[bot]', '-bot', '_bot',
        'dependabot', 'codecov',
        'stale', 'renovate',
        'CI', 'cd', 'CD',
        'github-actions'
    ]
    return any(pattern in contributor_name for pattern in bot_patterns)

# def is_contributor_name_bot(contributor_name: str) -> float:
#     bot_name_pattern = re.compile(
#         r"(\[bot\]|bot$|^bot-|ci-|automation|service-account|stale|github-actions|dependentbot|codecov)",
#         re.IGNORECASE,
#     )
    
#     return 1.0 if bot_name_pattern.search(contributor_name) else 0.0

def is_contributor_name_bot(contributor_name: str) -> bool:
    bot_name_pattern = re.compile(
        r"(\[bot\]|bot$|^bot-|ci-|automation|service-account|stale|github-actions|dependentbot|codecov)",
        re.IGNORECASE,
    )
    
    return bot_name_pattern.search(contributor_name)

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