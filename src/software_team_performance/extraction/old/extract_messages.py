import pandas as pd
import re
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# def init_nltk_resources():
#     required_packages = [
#         'punkt',
#         'punkt_tab',
#         'stopwords',
#         'wordnet',
#         'omw-1.4'
#     ]
#     for pkg in required_packages:
#         try:
#             nltk.download(pkg, quiet=True)
#         except Exception as e:
#             print(f"[Warning] Failed to download {pkg}: {e}")
            
# init_nltk_resources()

# RE_CODE_BLOCK_MULTI = re.compile(r"```[\s\S]*?```")
# RE_CODE_BLOCK_INLINE = re.compile(r"`[^`]+`")
# RE_URL = re.compile(r"https?://\S+|www\.\S+")
# RE_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b")
# RE_NON_ALPHA = re.compile(r"[^a-zA-Z\s\-]")
# RE_STANDALONE_HYPHEN = re.compile(r"(?<=\s)-(?=\s)|^-+|-+$")
# RE_WHITESPACE = re.compile(r"\s+")
# STOP_WORDS = set(stopwords.words("english"))
# LEMMATIZER = WordNetLemmatizer()

# Pre-compile regex for performance
_RE_CODE_BLOCK_MULTI = re.compile(r"```[\s\S]*?```")
_RE_URL = re.compile(r"https?://\S+|www\.\S+")
_RE_EMAIL = re.compile(r"\S+@\S+")
_RE_CAMEL_CASE = re.compile(r"([a-z0-9])([A-Z])")
# _RE_WORD_EXTRACT = re.compile(r"\b[a-zA-Z][a-zA-Z0-9]*\b")
# 支持字母或数字开头，并允许词内部存在小数点以兼容版本号 (如 1.8, 2.0.1, node.js)
_RE_WORD_EXTRACT = re.compile(r"\b[a-zA-Z0-9]+(?:\.[a-zA-Z0-9]+)*\b")
# Git 系统生成模板前缀截断正则
_RE_GIT_TITLE_PREFIX = re.compile(
    r"^(?:created branch|deleted branch|merge branch|merge pull request|bump|release)\b[:\s]*", 
    re.IGNORECASE
)

_STOP_WORDS = None
_LEMMATIZER = None

# Pre-compute translation table at module level for maximum execution speed
_CLEANING_TABLE = str.maketrans("`_-", "   ")

def _init_nlp_tools():
    global _STOP_WORDS, _LEMMATIZER
    if _STOP_WORDS is None:
        try:
            nltk.download("stopwords", quiet=True)
            nltk.download("wordnet", quiet=True)
            nltk.download("averaged_perceptron_tagger", quiet=True)
        except Exception:
            pass
        _STOP_WORDS = set(stopwords.words("english"))
        _LEMMATIZER = WordNetLemmatizer()
    return _STOP_WORDS, _LEMMATIZER

# def preprocess_text(text: str) -> str:
#     """高效文本预处理流水线，适配 Series.apply。"""
#     if pd.isna(text):
#         return ""
#     text = str(text)
#     # 1. 优先剔除大结构代码块
#     text = RE_CODE_BLOCK_MULTI.sub(" ", text)
#     text = RE_CODE_BLOCK_INLINE.sub(" ", text)
#     # 2. 剔除 URL 与 Email
#     text = RE_URL.sub(" ", text)
#     text = RE_EMAIL.sub(" ", text)
#     # 3. 转小写与非字母符号清洗
#     text = text.lower()
#     text = RE_NON_ALPHA.sub(" ", text)
#     text = RE_STANDALONE_HYPHEN.sub(" ", text)
#     text = RE_WHITESPACE.sub(" ", text)
#     # 4. 分词、停用词过滤与词形还原
#     words = word_tokenize(text)
#     processed_words = [
#         LEMMATIZER.lemmatize(word)
#         for word in words
#         if word not in STOP_WORDS and len(word) > 1 and word != "-"
#     ]
#     return " ".join(processed_words)

def preprocess_text(text: str, is_title: bool = False) -> str:
    """
    高效、保真的文本预处理流水线，适配 GitHub 事件文本 (Series.apply)。
    
    优化：
    1. 动态区分标题与正文策略 (is_title)
    2. 提取 CamelCase 词界，保护技术标识符
    3. 支持双遍 POS 词形还原 (动词优先)
    4. 采用编译正则提速向量化计算
    """
    if pd.isna(text):
        return ""

    text = str(text)

    # 1. 结构化噪声剔除
    if not is_title:
        # 仅针对正文剔除多行代码块
        text = _RE_CODE_BLOCK_MULTI.sub(" ", text)

    text = _RE_URL.sub(" ", text)
    text = _RE_EMAIL.sub(" ", text)

    # 2. 剥离行内反引号，保护代码实体标识符本身
    text = text.replace("`", " ")

    # 3. 标识符边界安全拆分 (在转小写前)
    # CamelCase 拆分: UserProfile -> User Profile
    text = _RE_CAMEL_CASE.sub(r"\1 \2", text)
    # snake_case / kebab-case 拆分
    text = text.replace("_", " ").replace("-", " ")

    # 4. 统一小写
    text = text.lower()

    # 5. 高效正则分词 (替代缓慢的 word_tokenize)
    # 保留首字母为字母，且包含数字的版本标识 (如 v2, python3)
    words = _RE_WORD_EXTRACT.findall(text)

    # 6. 词形还原与停用词过滤
    stop_words, lemmatizer = _init_nlp_tools()

    processed_words = []
    for word in words:
        if word not in stop_words and len(word) > 1:
            # 采用双遍还原策略解决软件工程动作词 (如 fixed, added) 高频问题
            lem_v = lemmatizer.lemmatize(word, pos='v')
            final_word = lem_v if lem_v != word else lemmatizer.lemmatize(word, pos='n')
            processed_words.append(final_word)

    return " ".join(processed_words).strip()

def preprocess_text_v2(text: str, is_title: bool = False) -> str:
    """
    针对软件工程 GitHub 语料优化的预处理流水线 V2。
    
    核心演进：
    1. 动态滤除 Git 自动生成的模板噪音 (Title)
    2. 词形还原后的有序去重，消除因路径拆分引发的词频膨胀
    """
    if pd.isna(text):
        return ""
    text = str(text)
    # 1. 结构化噪声与系统模板剔除
    if is_title:
        # 仅针对标题：剥离 "Created branch: " 等无语义模板前缀
        text = _RE_GIT_TITLE_PREFIX.sub("", text)
    else:
        # 仅针对正文：剔除多行代码堆栈块
        text = _RE_CODE_BLOCK_MULTI.sub(" ", text)
    text = _RE_URL.sub(" ", text)
    text = _RE_EMAIL.sub(" ", text)
    # 2. 剥离行内反引号，保护代码实体标识符本身
    text = text.replace("`", " ")
    # 3. 标识符边界安全拆分 (处理 db/db_revision_mgmt 与 CamelCase)
    text = _RE_CAMEL_CASE.sub(r"\1 \2", text)
    text = text.replace("_", " ").replace("-", " ")
    
    # 将斜杠等其余符号统一转为空格，确保结构隔离 (可选，_RE_WORD_EXTRACT 会自动绕过)
    text = text.replace("/", " ")
    # 4. 统一小写
    text = text.lower()
    # 5. 高效正则分词
    words = _RE_WORD_EXTRACT.findall(text)
    # 6. 词形还原与停用词过滤
    stop_words, lemmatizer = _init_nlp_tools()
    processed_words = []
    for word in words:
        if word not in stop_words and len(word) > 1:
            # 动词优先双遍还原
            lem_v = lemmatizer.lemmatize(word, pos='v')
            final_word = lem_v if lem_v != word else lemmatizer.lemmatize(word, pos='n')
            processed_words.append(final_word)
    # 7. 有序局部去重：消除 db db revision mgmt 冗余，同时保持原始词序
    deduplicated_words = list(dict.fromkeys(processed_words))
    
    return " ".join(deduplicated_words).strip()

def simple_preprocess_text(text: str) -> str:
    # Handle NaN values explicitly
    if not text:
        return ""
    
    text = text.replace("`", " ").replace(":", "").replace("/", " ")

    text = _RE_CAMEL_CASE.sub(r"\1 \2", text)
        
    # Translate handles all single-character replacements in one C-level pass
    cleaned_text = str(text).translate(_CLEANING_TABLE).lower()
    
    # .split() handles all whitespace variations (\n, \r, \t, multiple spaces).
    # dict.fromkeys() deduplicates word sequence in O(N) while preserving order.
    # .join() iterates directly over the dict keys, skipping the intermediate list.
    return " ".join(dict.fromkeys(cleaned_text.split()))
        

def extract_title_and_message(row: pd.Series, content_col: str = "payload") -> pd.Series:
    event_type = row["type"]
    content = row[content_col]
    action = row[content_col].get("action", "")
    
    title = ""
    message = ""

    try:
        if event_type == "CommitCommentEvent":
            # For commit comments, use commit id as title and comment body as message
            commit_id = content.get("comment", {}).get("commit_id", "")
            title = f"Comment on commit {commit_id}"
            message = content.get("comment", {}).get("body", "")

        elif event_type == "CreateEvent":
            action = "created"
            # For create events, use ref type and name as title
            ref_type = content.get("ref_type", "")
            ref = content.get("ref", "")
            title = f"Created {ref_type}: {ref}"
            message = content.get("description", "")

        elif event_type == "DeleteEvent":
            action = "deleted"
            # For delete events, use ref type and name as title
            ref_type = content.get("ref_type", "")
            ref = content.get("ref", "")
            title = f"Deleted {ref_type}: {ref}"
            message = content.get("description", "")

        elif event_type == "ForkEvent":
            # For fork events, use repository names
            source_repo = content.get("repository", {}).get("full_name", "")
            forked_repo = content.get("forkee", {}).get("full_name", "")
            title = f"Forked {source_repo} to {forked_repo}"

        elif event_type == "IssueCommentEvent":
            # For issue comments, use issue title and comment body
            title = content.get("issue", {}).get("title", "")
            message = content.get("comment", {}).get("body", "")

        elif event_type == "IssuesEvent":
            # For issues events, use issue title and body
            action = content.get("action", "")
            title = f"{action.capitalize()} issue: {content.get('issue', {}).get('title', '')}"
            message = content.get("issue", {}).get("body", "")

        elif event_type == "PullRequestEvent":
            # For PR events, use PR title and body
            action = content.get("action", "")
            title = f"{action.capitalize()} PR: {content.get('pull_request', {}).get('title', '')}"
            message = content.get("pull_request", {}).get("body", "")

        elif event_type == "PullRequestReviewEvent":
            # For PR review events, use PR title and review body
            title = content.get("pull_request", {}).get("title", "")
            message = content.get("review", {}).get("body", "")

        elif event_type == "PullRequestReviewCommentEvent":
            # For PR review comment events, use PR title and comment body
            title = content.get("pull_request", {}).get("title", "")
            message = content.get("comment", {}).get("body", "")

        elif event_type == "PushEvent":
            action = "pushed"
            # For push events, use branch name and collect commit messages
            ref = content.get("ref", "").replace("refs/heads/", "")
            title = f"Push to {ref}"

            # Collect commit messages
            commits = content.get("commits", [])
            if commits:
                # Join all commit messages with newlines
                message = "\n".join([commit.get("message", "") for commit in commits])

        elif event_type == "PublicEvent":
            # For public events, repository was made public
            repo_name = content.get("repository", {}).get("full_name", "")
            title = f"Repository made public: {repo_name}"
            message = content.get("repository", {}).get("description", "")

        elif event_type == "ReleaseEvent":
            # For release events, use release tag and body
            action = content.get("action", "")
            tag = content.get("release", {}).get("tag_name", "")
            title = f"{action.capitalize()} release: {tag}"
            message = content.get("release", {}).get("body", "")

        elif event_type == "GollumEvent":
            # For wiki (Gollum) events, use page title and action
            action = content.get("pages", [{}])[0].get("action", "")
            page_title = content.get("pages", [{}])[0].get("title", "")
            title = f"{action.capitalize()} wiki page: {page_title}"
            message = content.get("pages", [{}])[0].get("html_url", "")

        # Handle other event types as needed
        else:
            title = f"{event_type}"

    except (AttributeError, KeyError, TypeError) as e:
        # Handle any errors in extracting data
        title = f"Error extracting title for {event_type}"
        message = f"Error: {str(e)}"

    return pd.Series(
        {"date": row["date"], "action": action, "event_title": title, "event_message": message}
    )
    
def extract_event_interaction(row: pd.Series, column_name: str = "payload") -> pd.Series:
    content = row[column_name]
    event_type = row["type"]

    # Initialize vector components
    comment_length = 0
    mentions_count = 0
    mentioned_names = []
    involves_review = 0
    involves_reply = 0
    # emoji_count = 0
    # emoji_types = []
    commit_count = 0  # New field for counting commits

    # Process state tracking
    issue_created = 0
    issue_closed = 0
    issue_edited = 0
    issue_reopened = 0
    issue_assigned = 0
    issue_labeled = 0
    issue_unlabeled = 0
    pr_opened = 0
    pr_closed = 0
    pr_merged = 0
    pr_reviewed = 0

    # Communication tracking
    sender = row.get("contributor", "")
    target = ""

    try:
        # Extract comment body if available
        comment_body = ""
        if event_type == "IssueCommentEvent":
            comment_body = content.get("comment", {}).get("body", "")
            target = content.get("issue", {}).get("user", {}).get("login", "")

        elif event_type == "PullRequestReviewCommentEvent":
            comment_body = content.get("comment", {}).get("body", "")
            target = content.get("pull_request", {}).get("user", {}).get("login", "")

        elif event_type == "CommitCommentEvent":
            comment_body = content.get("comment", {}).get("body", "")
            target = content.get("commit", {}).get("author", {}).get("login", "")
            commit_count = 1  # A CommitCommentEvent is related to a single commit

        # Track process states
        elif event_type == "IssuesEvent":
            action = content.get("action", "")
            issue_created = 1 if action == "opened" else 0
            issue_closed = 1 if action == "closed" else 0
            issue_edited = 1 if action == "edited" else 0
            issue_reopened = 1 if action == "reopened" else 0
            issue_assigned = 1 if action == "assigned" else 0
            issue_labeled = 1 if action == "labeled" else 0
            issue_unlabeled = 1 if action == "unlabeled" else 0
            target = content.get("issue", {}).get("user", {}).get("login", "")

        elif event_type == "PullRequestEvent":
            action = content.get("action", "")
            pr_opened = 1 if action == "opened" else 0
            pr_closed = 1 if action == "closed" else 0
            pr_merged = (
                1
                if action == "closed" and content.get("pull_request", {}).get("merged", False)
                else 0
            )
            target = content.get("pull_request", {}).get("user", {}).get("login", "")

            # Count commits in pull request
            if "pull_request" in content:
                commit_count = content.get("pull_request", {}).get("commits", 0)

        elif event_type == "PullRequestReviewEvent":
            pr_reviewed = 1
            involves_review = 1
            target = content.get("pull_request", {}).get("user", {}).get("login", "")

        # Count commits in PushEvent
        elif event_type == "PushEvent":
            if "commits" in content:
                commit_count = len(content.get("commits", []))

        elif event_type == "PublicEvent":
            # No specific target, but we can consider the description as a message
            comment_body = content.get("repository", {}).get("description", "")

        elif event_type == "ReleaseEvent":
            # The release body is the message
            comment_body = content.get("release", {}).get("body", "")
            target = content.get("release", {}).get("author", {}).get("login", "")

        elif event_type == "GollumEvent":
            # For wiki events, there isn't a message body in the same way.
            # The 'summary' or 'sha' could be used, but they are not standard.
            # We'll consider the action on the page. No direct message content.
            pass

        # Simplify review check: it's already set for PullRequestReviewEvent
        if event_type == "PullRequestReviewCommentEvent":
            involves_review = 1
        # Check if involves reply (has in_reply_to_id)
        if "comment" in content:
            involves_reply = 1 if content["comment"].get("in_reply_to_id") else 0

        if comment_body:
            # Get comment length
            comment_length = len(comment_body)

            # Count mentions (@username)
            mentions_count = comment_body.count("@")
            mentioned_names = re.findall(r"@([a-zA-Z0-9_-]+)", comment_body)

    except (AttributeError, KeyError, TypeError):
        pass

    return pd.Series(
        {
            "comment_length": comment_length,
            "mentions_count": mentions_count,
            "mentioned_names": ",".join(mentioned_names) if mentioned_names else "",
            "involves_review": involves_review,
            "involves_reply": involves_reply,
            "issue_created": issue_created,
            "issue_closed": issue_closed,
            "issue_edited": issue_edited,
            "issue_reopened": issue_reopened,
            "issue_assigned": issue_assigned,
            "issue_labeled": issue_labeled,
            "issue_unlabeled": issue_unlabeled,
            "pr_opened": pr_opened,
            "pr_closed": pr_closed,
            "pr_merged": pr_merged,
            "pr_reviewed": pr_reviewed,
            "commit_count": commit_count, 
            "sender": sender,
            "target": target,
        }
    )
    
def extract_global_extreme_outliers(df: pd.DataFrame, text_col: str) -> pd.DataFrame:
    # Compute lengths
    char_lens = pd.Series([len(str(s)) for s in df[text_col].to_numpy()], index=df.index)
    
    # Calculate single global threshold
    global_p99 = char_lens.quantile(0.99)
    
    # Apply mask directly
    outliers_df = df[char_lens > global_p99].copy()
    outliers_df["_char_len"] = char_lens[char_lens > global_p99]
    
    return outliers_df.sort_values(by="_char_len", ascending=False)

# def preprocess_text(text: str) -> str:
#     # Download required NLTK data
#     try:
#         # 基础分词与句子划分（含新版 NLTK 必需的 punkt_tab）
#         nltk.download('punkt')
#         nltk.download('punkt_tab')
#         # 停用词表
#         nltk.download('stopwords')
#         # 词形还原（Lemmatization）与多语言词网支持
#         nltk.download('wordnet')
#         nltk.download('omw-1.4')
        
#         # nltk.download("punkt")
#         # nltk.download("stopwords")
#         # nltk.download("wordnet")
#         # nltk.download("averaged_perceptron_tagger")
#     except:
#         print("NLTK data already downloaded or error downloading")

#     if pd.isna(text):
#         return ""

#     # Convert to string if not already
#     text = str(text)

#     # Convert to lowercase
#     text = text.lower()

#     # Remove URLs
#     text = re.sub(r"http\S+|www\S+|https\S+", "", text)

#     # Remove email addresses
#     text = re.sub(r"\S+@\S+", "", text)

#     # Remove code blocks (text between ``` or between single backticks)
#     text = re.sub(r"```[\s\S]*?```", "", text)
#     text = re.sub(r"`[^`]+`", "", text)

#     # Remove special characters and numbers but keep words with hyphens
#     text = re.sub(r"[^a-zA-Z\s\-]", " ", text)

#     # Replace multiple spaces with single space
#     text = re.sub(r"\s+", " ", text)

#     # Get stop words
#     stop_words = set(stopwords.words("english"))

#     # Initialize lemmatizer
#     lemmatizer = WordNetLemmatizer()

#     # Tokenize
#     words = word_tokenize(text)

#     # Remove stop words and lemmatize
#     words = [lemmatizer.lemmatize(word) for word in words if word not in stop_words]

#     # Join words back together
#     text = " ".join(words)

#     return text.strip()