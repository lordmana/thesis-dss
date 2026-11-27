import pandas as pd
import numpy as np
import ast
from datetime import timedelta

def calculate_daily_exp_contributors(
    df: pd.DataFrame, active_days: int = 14, time_window: int = 30
) -> pd.DataFrame:
    # Ensure date column is in datetime format
    df['date'] = pd.to_datetime(df['date'])

    # Pre-process contributors column to avoid repeated literal_eval
    def safe_literal_eval(c):
        if isinstance(c, str):
            try:
                return ast.literal_eval(c)
            except (ValueError, SyntaxError):
                return []
        return c if isinstance(c, list) else []

    if('contributors' in df.columns):
        df['contributor_set'] = df['contributors'].apply(safe_literal_eval).apply(set)
    else:
        df['contributor_set'] = df['contributor'].apply(safe_literal_eval).apply(set)

    # Create a dictionary of contributor activity for faster lookups
    contributor_activity = {}
    for _, row in df.iterrows():
        for contributor in row['contributor_set']:
            if contributor not in contributor_activity:
                contributor_activity[contributor] = set()
            contributor_activity[contributor].add(row['date'])

    experienced_contributors = []

    # Iterate through each day in the dataframe
    for _, row in df.iterrows():
        current_date = row['date']
        current_contributors = row['contributor_set']

        # Define the time window for past activity
        start_date = current_date - timedelta(days=time_window)
        end_date = current_date - timedelta(days=1)

        exp_count = 0
        exp_contributors = []
        for contributor in current_contributors:
            past_dates = contributor_activity.get(contributor, set())
            activity_in_window = sum(1 for d in past_dates if start_date <= d <= end_date)

            if activity_in_window >= active_days:
                exp_count += 1
                exp_contributors.append(contributor)

        experienced_contributors.append({
            "date": current_date,
            "exp_contributor_count": exp_count,
            "exp_contributor": exp_contributors,
        })

    return pd.DataFrame(experienced_contributors)

def calculate_daily_new_contributors(df: pd.DataFrame) -> pd.DataFrame:
    first_events = {}
    daily_new_members = []

    dates = pd.to_datetime(df.date)

    for date, contributors in zip(dates, df.contributors):
        # Convert string representation to list if needed (safer than eval)
        if isinstance(contributors, str):
            try:
                contributors = ast.literal_eval(contributors)
            except Exception:
                contributors = []

        if contributors is None:
            contributors = []

        # Find new members (those who haven't appeared before)
        new_members = [c for c in contributors if c not in first_events]

        # Update first events dictionary
        for member in new_members:
            first_events[member] = date

        daily_new_members.append(
            {"date": date, 
             "new_members": new_members, 
             "new_members_count": len(new_members)
            }
        )

    return pd.DataFrame(daily_new_members)

def calculate_role_diversity(df: pd.DataFrame, roles: dict[str, list[str]] = None) -> pd.DataFrame:
    if roles is None:
        # Define role categories
        roles = {
            "code_contributor": ["PushEvent", "CreateEvent", "DeleteEvent", "PullRequestEvent"],  # Code changes and new branches
            "reviewer": ["PullRequestReviewEvent", "PullRequestReviewCommentEvent", "ReleaseEvent"],  # Code reviews
            "maintainer": ["IssuesEvent", "PullRequestEvent", "GollumEvent"],  # Issue/PR management
            "commenter": ["IssueCommentEvent", "CommitCommentEvent"],  # Discussion participation
        }

    # Calculate role metrics
    metrics = pd.DataFrame()
    metrics.index = df.index

    # Calculate number of contributors in each role
    for role, events in roles.items():
        # Sum events for this role
        role_events = df[events].sum(axis=1)
        # Store count of contributors with this role
        metrics[f"{role}_count"] = (role_events > 0).astype(int)

    # Calculate overall role diversity metrics
    metrics["total_roles"] = metrics.sum(axis=1)  # How many different roles are active
    metrics["role_ratio"] = round(metrics["total_roles"] / len(roles), 2)  # Ratio of active to possible roles

    # metrics["role_intensity"] = round(df.contributors_count / metrics["total_roles"], 2)

    # Calculate role concentration (higher means more concentrated in fewer roles)
    # metrics["role_concentration"] = metrics[
    #     [col for col in metrics.columns if "_count" in col]
    # ].mean(axis=1).round(2)

    # Add contributor count for reference
    # metrics["contributors_count"] = df["contributors_count"]

    # Calculate role diversity index (0-1, higher means more diverse)
    metrics["role_diversity"] = round((metrics["total_roles"] * metrics["role_ratio"]) / 4, 2)

    return metrics

def calculate_role_diversity_with_experience(df):
    """
    Calculate daily diversity metrics for contributor roles, including new and experienced member metrics.
    Handles edge cases where there are no new or experienced members.
    """
    # Define role categories
    roles = {
        'code_contributor': ['PushEvent', 'CreateEvent'],  # Code changes and new branches
        'reviewer': ['PullRequestReviewEvent', 'PullRequestReviewCommentEvent'],  # Code reviews
        'maintainer': ['IssuesEvent', 'PullRequestEvent'],  # Issue/PR management 
        'commenter': ['IssueCommentEvent', 'CommitCommentEvent']  # Discussion participation
    }
    
    # Calculate role metrics
    metrics = pd.DataFrame()
    metrics.index = df.index
    
    # Calculate number of contributors in each role
    for role, events in roles.items():
        # Sum events for this role
        role_events = df[events].sum(axis=1)
        # Store count of contributors with this role
        metrics[f'{role}_count'] = (role_events > 0).astype(int)
    
    # Calculate overall role diversity metrics
    metrics['total_roles'] = metrics[[col for col in metrics.columns if '_count' in col]].sum(axis=1)
    metrics['role_ratio'] = metrics['total_roles'] / len(roles)  # Ratio of active to possible roles
    
    # Add contributor counts
    metrics['contributors_count'] = df['contributors_count']
    
    metrics['new_members_count'] = df['new_members_count']
    metrics['exp_members_count'] = df['exp_contributors_count']

    # Calculate role intensity for different groups
    # Handle edge cases where counts are zero
    metrics['overall_role_intensity'] = metrics['total_roles'].div(metrics['contributors_count']).fillna(0)
    
    # New members role intensity - set to 0 if no new members
    metrics['new_members_role_intensity'] = np.where(
        metrics['new_members_count'] > 0,
        metrics['total_roles'].div(metrics['new_members_count']),
        0
    )
    
    # Experienced members role intensity - set to 0 if no experienced members
    metrics['experienced_members_role_intensity'] = np.where(
        metrics['exp_members_count'] > 0,
        metrics['total_roles'].div(metrics['exp_members_count']),
        0
    )
    
    # Calculate relative role intensities - handle division by zero
    metrics['new_vs_exp_role_ratio'] = np.where(
        (metrics['new_members_role_intensity'] > 0) & (metrics['experienced_members_role_intensity'] > 0),
        metrics['new_members_role_intensity'] / metrics['experienced_members_role_intensity'],
        0
    )
    
    # Calculate role concentration
    metrics['role_concentration'] = metrics[[col for col in metrics.columns if '_count' in col]].mean(axis=1)
    
    # Calculate role diversity index (0-1, higher means more diverse)
    metrics['role_diversity'] = (metrics['total_roles'] * metrics['role_ratio']) / 4
    
    return metrics

def calculate_daily_files_per_pr(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculates the daily average of files changed per pull request in a vectorized way.
    """
    # 1. Filter for PullRequestEvents only
    pr_events = df[df['type'] == 'PullRequestEvent'].copy()

    # 2. Define a helper to safely extract 'changed_files'
    def extract_changed_files(content):
        try:
            # Safely evaluate string content
            data = ast.literal_eval(content) if isinstance(content, str) else content
            return data.get('pull_request', {}).get('changed_files')
        except (ValueError, SyntaxError):
            return 0

    # 3. Apply the extraction function
    pr_events['files_changed'] = pr_events['EventContent'].apply(extract_changed_files)

    # 4. Group by date and aggregate
    daily_stats = pr_events.groupby('date').agg(
        files_per_pr=('files_changed', 'mean'),
        total_prs=('type', 'count')
    ).round({'files_per_pr': 2})

    return daily_stats

def calculate_group_workload_ratio(
    df: pd.DataFrame,
    col_event_counts: str = "contri_events_count",
    col_old_members: str = "exp",
    col_new_members: str = "new",
) -> pd.DataFrame:
    """
    Calculates daily event sums and cross-group ratios for three member groups.

    Groups:
        - old: experienced / veteran contributors
        - new: first-time contributors within the observation window
        - other: contributors present in the event dict but NOT in old and NOT in new

    Args:
        df: DataFrame with per-day rows containing event dicts and member lists.
        col_event_counts: Column holding {contributor: event_count} dicts.
        col_old_members: Column holding the list of old/experienced members.
        col_new_members: Column holding the list of new members.

    Returns:
        pd.DataFrame with columns:
            - exp_events_sum
            - new_events_sum
            - other_events_sum
            - exp_vs_new_ratio   (experienced / new)
            - exp_vs_other_ratio (experienced / other)
            - other_vs_new_ratio (other / new)
    """
    def _parse_column_value(raw_value: object, expected_type: type) -> object:
        """Safely parse a column value that may be stored as a string literal."""
        if isinstance(raw_value, str):
            try:
                raw_value = ast.literal_eval(raw_value)
            except (ValueError, SyntaxError):
                return expected_type()
        if not isinstance(raw_value, expected_type):
            return expected_type()
        return raw_value
    
    def _safe_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
        """Element-wise division with zero-denominator protection."""
        return np.round(np.where(denominator > 0, numerator / denominator, 0.0), 2)

    exp_sums: list[int] = []
    new_sums: list[int] = []
    other_sums: list[int] = []

    for _, row in df.iterrows():
        event_counts: dict = _parse_column_value(row.get(col_event_counts, {}), dict)
        exp_members: list = _parse_column_value(row.get(col_old_members, []), list)
        new_members: list = _parse_column_value(row.get(col_new_members, []), list)

        exp_set = set(exp_members)
        new_set = set(new_members)

        exp_total = round(sum(event_counts.get(member, 0) for member in exp_set), 2)
        new_total = round(sum(event_counts.get(member, 0) for member in new_set), 2)
        other_total = round(sum(
            count for member, count in event_counts.items()
            if member not in exp_set and member not in new_set
        ), 2)

        exp_sums.append(exp_total)
        new_sums.append(new_total)
        other_sums.append(other_total)

    result = pd.DataFrame(index=df.index)
    result["exp_events_sum"] = exp_sums
    result["new_events_sum"] = new_sums
    result["other_events_sum"] = other_sums
    result["exp_vs_new_ratio"] = _safe_ratio(result["exp_events_sum"], result["new_events_sum"])
    result["exp_vs_other_ratio"] = _safe_ratio(result["exp_events_sum"], result["other_events_sum"])
    result["other_vs_new_ratio"] = _safe_ratio(result["other_events_sum"], result["new_events_sum"])

    return result