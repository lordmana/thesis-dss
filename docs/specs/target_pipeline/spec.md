# SPEC: Target Pipeline（GitHub 事件 → repo-week / global-week 双 Target）

| 字段 | 值 |
|---|---|
| Spec ID | `STP-TARGET-001` |
| 版本 | 1.0.0 |
| 状态 | Frozen（变更需走第 13 节变更流程） |
| 实现包 | `src/software_team_performance/target_pipeline/` |
| 测试目录 | `tests/target_pipeline/` |
| 运行时 | Python 3.13.2，Polars 2.1.0（均已在本仓库 `.venv` 实测） |

本文档是唯一真值源（Single Source of Truth）。实现、测试、MVP 提示词三者若与本文冲突，以本文为准。关键词 MUST / SHOULD / MAY 按 RFC 2119 理解。

---

## 1. 目标与范围

### 1.1 目标
将 GH Archive（经 ClickHouse 过滤）得到的事件级表转换为：

- **主输出** `repo_week_targets.parquet`：`repo_key × ISO 周` 粒度，预测每个仓库下一周表现的目标表。
- **辅助输出** `global_week_targets.parquet`：`ISO 周` 粒度，生态整体趋势与目标对比。
- **诊断输出** `diagnostics.json`：数据质量、覆盖、Bot、去重、分布、Target 对比、敏感性、断言结果。

### 1.2 非目标（Non-Goals）
- NG1：不做特征工程。commits、additions、labels 等列不读取。
- NG2：不训练模型。仅在诊断中给出评估切分建议。
- NG3：不生成 `df_week_coverage`。覆盖表由外部步骤提供（参考查询见附录 B）。
- NG4：不修改仓库内既有模块（`calculation/`、`extraction/`、`plotting/`、`cli.py`）。

### 1.3 已核实的环境事实（2026-11-07 实测）

| 事实 | 值 |
|---|---|
| 事件文件 | `data/interim/european_events_all_cols.parquet`、`data/interim/north_america_events_all_cols.parquet`（各 43 列，无 `year`/`week`） |
| 总行数 / 仓库数 | 22,610,823 行 / 438 个 `repo_name` |
| `created_at` 范围 | `2022-01-01 00:00:40` 至 `2025-09-30 23:59:49`（String） |
| `merged` dtype | Boolean，0 个 null |
| `PullRequestReviewEvent` 的 action | `created`（已确认，非 `submitted`） |
| `PushEvent` 的 action | 字面字符串 `"none"` |
| repo-week 理论上限 | 438 × 195 = 85,410 行 |
| `dt.truncate("1w")` | 对齐到周一（已验证） |
| Polars 无扩展窗口分位数 | 只有 `cum_count/max/min/prod/sum`、`cumulative_eval` |

---

## 2. 术语

| 术语 | 定义 |
|---|---|
| 周 / `week_start_date` | ISO 周，以周一日期（`pl.Date`）标识 |
| 窗口 | `[window_start, window_end]` = `[2022-01-03, 2025-09-22]`，按周一计，共 195 周 |
| `repo_key` | 实体主键：别名映射后名称的小写形式（REQ-PRE-03） |
| 覆盖完整周 | `hours_present >= min_hours` 的周（全局，不分仓库） |
| 存在期 | 仓库从 `first_week` 到 `end_week` 的周区间（REQ-CAL-04） |
| repo-week 行集合 | 存在期 ∩ 覆盖完整周 |
| 原子信号 | 第 6.2 节定义的 9 个周计数 |
| 分量 | quality、rework、inflow_pressure 三个 [0,1] 代理指标 |
| 预测原点 t | 当前行所在周；Target 取 t+1 周（`week_start_date + 7 天`） |
| 近似去重 | 无 `event_id` 时用复合键去重（可能误合并同秒事件或漏去重） |

---

## 3. 架构

### 3.1 模块与职责

| 模块 | 职责 | 依赖 |
|---|---|---|
| `config.py` | 配置 dataclass、常量、Bot/模板/占位词清单 | 无 |
| `contracts.py` | 列名、dtype 契约、异常类、schema 校验函数 | `config` |
| `flags.py` | 纯 `pl.Expr` 构造器：登录名规范化、Bot 等级、自动化标记、评论有效性 | `config` |
| `preflight.py` | Step 0：别名与排除清单预检 | `contracts`, `config` |
| `cleaning.py` | Step 1：投影、时间解析、规范化、别名映射、打标记 | `contracts`, `config`, `flags` |
| `signals.py` | Step 2a：信号筛选、去重、归周、周计数 | `contracts`, `config` |
| `calendar.py` | Step 2b：周骨架、覆盖表、仓库存在期、repo-week 行集合 | `contracts`, `config` |
| `weekly.py` | Step 2c：组装 repo-week 与 global-week 信号表 | `signals`, `calendar` |
| `targets.py` | Step 3：分量、TPS、下一周 Target | `contracts`, `config` |
| `comparison.py` | Step 4a：分布统计、序列统计、相关、背离周 | `contracts`, `config` |
| `sensitivity.py` | Step 4b：S1–S5 敏感性 | `targets`, `contracts`, `config` |
| `assertions.py` | 不变量断言 A1–A12 | `contracts`, `config` |
| `report.py` | Step 4c：汇总诊断字典 | `comparison`, `sensitivity`, `assertions` |
| `io.py` | 写出 parquet/json 并读回校验 | `contracts` |
| `pipeline.py` | 端到端编排 `run_pipeline` | 以上全部 |
| `scripts/run_target_pipeline.py` | 命令行入口 | `pipeline` |

### 3.2 数据流

```mermaid
flowchart TD
    RAW["df_raw (events)"] --> PRE["preflight_repo_checks"]
    ALIAS["df_repo_alias / excluded_repos"] --> PRE
    RAW --> CLN["clean_raw_events"]
    ALIAS --> CLN
    CLN --> SIG["extract_signal_events / count_weekly_signals"]
    CLN --> CAL["build_repo_week_frame"]
    COV["df_week_coverage"] --> WC["build_week_coverage"]
    WC --> CAL
    SIG --> WK["extract_weekly_atomic_signals"]
    CAL --> WK
    WC --> WK
    WK --> TGT["build_targets"]
    TGT --> CMP["comparison"]
    TGT --> SEN["sensitivity"]
    TGT --> AST["assertions"]
    CMP --> REP["run_sanity_check_and_comparison"]
    SEN --> REP
    AST --> REP
    TGT --> IO["write_outputs"]
    REP --> IO
```

### 3.3 全局不变量（Invariants）

- **INV-1 无特征工程**：最终两张表的列集合 MUST 精确等于第 5.6、5.7 节的定义，不多不少。
- **INV-2 不因 Bot 删除事件**：Bot 等级与自动化标记只影响第 6.3 节规定的评审信号口径。
- **INV-3 纯 Polars**：`target_pipeline/` 下所有模块 MUST NOT 导入 `pandas`，MUST NOT 调用 `.to_pandas()`、`.to_numpy()`、`.map_elements()`、`.apply()`。可以使用 Python 标准库（`random`、`math`、`json`、`datetime`、`dataclasses`、`pathlib`）。
- **INV-4 不静默**：任何被剔除、置 null、判为非法的记录 MUST 进入诊断计数；契约违规 MUST 抛异常。
- **INV-5 无泄漏**：主 Target 不估计任何数据驱动参数；诊断中的数据驱动参数（S1、S2）只用 ≤ t 的数据。
- **INV-6 下一周通过 join 获取**：MUST 用 `(分组键, week_start_date + 7 天)` 自连接取 t+1，MUST NOT 用 `shift`。
- **INV-7 确定性**：相同输入与配置 MUST 产生逐字节相同的 parquet 内容（行按 `repo_key, week_start_date` 排序；随机数使用 `cfg.sensitivity_seed`）。
- **INV-8 惰性优先**：事件级处理 MUST 使用 `pl.LazyFrame`；只允许在周粒度或聚合诊断处 `collect()`。

---

## 4. 配置（`config.py`）

```python
from dataclasses import dataclass, field
from datetime import date

@dataclass(frozen=True)
class TpsWeights:
    wq_cov: float = 0.60    # quality  = wq_cov * review_coverage + (1 - wq_cov) * review_depth
    wr_rej: float = 0.60    # rework   = wr_rej * review_rejection + (1 - wr_rej) * issue_reopen
    a_rework: float = 0.40  # tps_raw  = quality * (1 - a_rework * rework) - b_inflow * inflow_pressure
    b_inflow: float = 0.20

@dataclass(frozen=True)
class PipelineConfig:
    window_start: date = date(2022, 1, 3)
    window_end: date = date(2025, 9, 22)
    min_hours: int = 165
    k_min_denom: int = 3
    tau_fixed: float = 0.5
    tau_hist_q: float = 0.60
    m_min_hist: int = 200
    dormant_exit_weeks: int | None = None
    weights: TpsWeights = field(default_factory=TpsWeights)
    extra_bot_logins: frozenset[str] = frozenset()
    rolling_window: int = 12
    acf_lags: tuple[int, ...] = (1, 2, 4)
    acf_min_pairs: int = 12
    sensitivity_seed: int = 20251107
    n_random_weights: int = 200
    k_sensitivity_values: tuple[int, ...] = (1, 3, 5)
    min_hours_report_values: tuple[int, ...] = (168, 165, 156)
```

`PipelineConfig.__post_init__` MUST 校验以下条件，违反时抛 `PipelineContractError`：
- `window_start` 与 `window_end` 都是周一；
- `window_start <= window_end`；
- `0 <= min_hours <= 168`；
- `k_min_denom >= 1`；
- 权重满足 `0 <= wq_cov, wr_rej <= 1`，且 `a_rework, b_inflow >= 0`。

`config.py` 中的模块级常量：

```python
BOT_CONFIRMED_LOGINS: frozenset[str] = frozenset({
    "dependabot", "dependabot-preview", "renovate", "renovate-bot", "github-actions",
    "codecov", "codecov-io", "codecov-commenter", "snyk-bot", "greenkeeper", "imgbot",
    "allcontributors", "stale", "mergify", "pre-commit-ci", "sonarcloud", "netlify",
    "vercel", "coveralls", "k8s-ci-robot", "copilot",
})  # [Pending Verification] 启发式清单，用户可通过 cfg.extra_bot_logins 扩充
BOT_SUSPECTED_REGEX: str = r"(bot$|[-_]bot([-_]|$)|^bot[-_])"   # 作用于已小写化的登录名
AUTOMATION_BRANCH_PREFIXES: tuple[str, ...] = ("dependabot/", "renovate/", "snyk/", "pre-commit-ci", "imgbot/")
AUTOMATION_TITLE_REGEX: str = r"(?i)^(bump |build\(deps\)|chore\(deps\)|update dependency |\[snyk\]|\[pre-commit\.ci\])"
AUTOMATION_BODY_REGEX: str = r"(?i)(dependabot will resolve|this pr was (automatically )?(generated|created) by|renovate bot|\bsnyk has created this pr\b)"
COMMENT_PLACEHOLDERS: frozenset[str] = frozenset({
    "fix", "update", "test", "wip", "done", "clean", "minor", "temp",
    "bug", "patch", "lgtm", "nit", "ok", "thanks",
})
SENTINEL_TIMESTAMPS: tuple[str, ...] = ("", "1970-01-01 00:00:00")
TIMESTAMP_FORMAT: str = "%Y-%m-%d %H:%M:%S"
```

---

## 5. 数据契约（`contracts.py`）

`contracts.py` MUST 以模块级常量导出下列 schema（`dict[str, pl.DataType]` 或 `dict[str, tuple[pl.DataType, ...]]`），以及：

```python
class PipelineContractError(ValueError): ...      # 输入/配置/schema 违规
class PipelineAssertionError(AssertionError): ... # 运行期不变量违规

def validate_columns(schema: pl.Schema, required: dict, *, context: str) -> None
    # 缺列或 dtype 不在允许集合内 → PipelineContractError，消息含 context、缺失列名、实际 dtype
def assert_exact_schema(df: pl.DataFrame, expected: dict[str, pl.DataType], *, context: str) -> None
    # 列名集合、顺序、dtype 必须与 expected 完全一致 → 否则 PipelineAssertionError
```

### 5.1 `RAW_REQUIRED_COLS`（入口必需列）

| 列 | 允许 dtype | 可空 |
|---|---|---|
| repo_name | String | 否 |
| event_type | String | 否 |
| actor_login | String | 是 |
| created_at | String | 否（哨兵值视为缺失） |
| date | String | 否 |
| action | String | 是 |
| number | Int64 | 是 |
| comment_id | Int64 | 是 |
| creator_user_login | String | 是 |
| author_association | String | 是 |
| merged | Boolean, Int64, String | 是 |
| merged_at | String | 是 |
| closed_at | String | 是 |
| merged_by | String | 是 |
| review_state | String | 是 |
| ref | String | 是 |
| head_ref | String | 是 |
| title | String | 是 |
| body | String | 是 |

`RAW_OPTIONAL_COLS`：`event_id`（Int64 或 String），`year`（任意整数类型），`week`（任意整数类型）。存在即投影，不存在不报错。

### 5.2 `df_week_coverage`

| 列 | dtype | 约束 |
|---|---|---|
| week_start_date | Date | 周一；唯一 |
| hours_present | Int16（接受任意整数类型后 cast） | 0..168 |

### 5.3 `df_repo_alias`

| 列 | dtype | 约束 |
|---|---|---|
| alias_name | String | 非空；`lower()` 后唯一 |
| canonical_name | String | 非空 |
| migrated_at | Date | 可空；新名首次出现日期 |

链式别名（A→B→C）MUST 抛 `PipelineContractError`：任何 `canonical_name.lower()` 不得出现在 `alias_name.lower()` 中。

### 5.4 `CLEANED_EVENTS_SCHEMA`（`clean_raw_events` 返回的 LazyFrame）

| 列 | dtype | 说明 |
|---|---|---|
| repo_key | String | 小写、映射后 |
| repo_name | String | 映射后名称（保留原大小写） |
| event_type | String | |
| action | String | strip + lower；`""`/`"none"` → null |
| actor_login | String | strip + lower；`""`/`"null"` → null |
| creator_user_login | String | 同上 |
| merged_by | String | 同上 |
| author_association | String | strip + upper |
| created_at | Datetime("us","UTC") | 非空 |
| merged_at | Datetime("us","UTC") | 可空 |
| closed_at | Datetime("us","UTC") | 可空 |
| week_start_date | Date | `created_at` 所在周 |
| merged_week_start_date | Date | `merged_at` 所在周，可空 |
| number | Int64 | |
| comment_id | Int64 | |
| merged | Int8 | 0/1，非空 |
| review_state | String | strip + lower；`""`/`"none"` → null |
| actor_bot_level | String | ∈ {confirmed, suspected, none, missing} |
| creator_bot_level | String | 同上 |
| automation_branch | Boolean | 非空 |
| automation_template | Boolean | 非空 |
| is_valid_comment | Boolean | 非空；body 为 null 时 False |
| event_id | String | 可空；仅当输入含 event_id 时有值，否则全 null |

### 5.5 `SIGNAL_EVENTS_SCHEMA`（`extract_signal_events` 返回，长表）

| 列 | dtype | 说明 |
|---|---|---|
| repo_key | String | |
| week_start_date | Date | **归属周**（pr_merged 为 merged 周） |
| signal | String | ∈ `ATOMIC_SIGNALS` |
| bot_level | String | PR/Issue 信号取 `creator_bot_level`；评审信号取 `actor_bot_level` |

### 5.6 `REPO_WEEK_TARGETS_SCHEMA`（主输出，列顺序即此顺序）

| 列 | dtype | 类别 |
|---|---|---|
| repo_key | String | 标识 |
| repo_name | String | 标识（展示） |
| iso_year | Int32 | 标识 |
| iso_week | Int8 | 标识 |
| week_start_date | Date | 标识 |
| next_week_start_date | Date | 标识 |
| hours_missing | Int16 | 覆盖诊断 |
| pr_opened … review_comments_valid（9 列，顺序同 `ATOMIC_SIGNALS`） | Int64 | 原子信号 |
| target_pr_merged_next_wk | Int64 | Target |
| target_composite_tps_next_wk | Float64 | Target |
| target_composite_class_next_wk | Int8 | Target |
| target_quality_norm_next_wk | Float64 | Target 诊断 |
| target_rework_norm_next_wk | Float64 | Target 诊断 |
| target_inflow_pressure_norm_next_wk | Float64 | Target 诊断 |

```python
ATOMIC_SIGNALS = ("pr_opened", "pr_closed", "pr_merged", "issue_opened", "issue_closed",
                  "issue_reopened", "review_events", "review_changes_requested", "review_comments_valid")
```

### 5.7 `GLOBAL_WEEK_TARGETS_SCHEMA`

| 列 | dtype | 类别 |
|---|---|---|
| iso_year | Int32 | 标识 |
| iso_week | Int8 | 标识 |
| week_start_date | Date | 标识 |
| next_week_start_date | Date | 标识 |
| hours_missing | Int16 | 覆盖诊断 |
| coverage_status | String | ∈ {complete, incomplete} |
| eligible_repos | Int64 | 当周 repo-week 行数；incomplete 周为 null |
| 9 个原子信号 | Int64 | 当周合格仓库求和；incomplete 周为 null |
| target_pr_merged_next_wk | Int64 | |
| target_pr_merged_per_repo_next_wk | Float64 | |
| target_composite_tps_next_wk | Float64 | |
| target_composite_class_next_wk | Int8 | |
| target_quality_norm_next_wk | Float64 | |
| target_rework_norm_next_wk | Float64 | |
| target_inflow_pressure_norm_next_wk | Float64 | |

### 5.8 中间周表

- `REPO_WEEK_SIGNALS_SCHEMA`：`repo_key, repo_name, iso_year, iso_week, week_start_date, hours_missing` 加 9 个信号（Int64，非空）。
- `GLOBAL_WEEK_SIGNALS_SCHEMA`：`iso_year, iso_week, week_start_date, hours_missing, coverage_status, eligible_repos` 加 9 个信号（Int64，可空）。
- `COMPONENT_COLS = ("review_coverage", "review_depth", "quality", "review_rejection", "issue_reopen", "rework", "inflow_pressure", "tps_norm")`，均为 Float64。

### 5.9 诊断字典契约

`diagnostics.json` 顶层键 MUST 精确为：

```
meta, preflight, cleaning, signals, coverage, bot, distribution,
global_target_comparison, repo_target_comparison, divergence_cases, sensitivity, assertions
```

- 值只允许 JSON 原生类型（dict/list/str/int/float/bool/None）；`date` 序列化为 ISO 字符串；`NaN`/`inf` 序列化为 `null`。
- 任何"不可计算"的数值 MUST 为 `null`，并在同级附带 `"<name>_null_reason": "<原因>"`。
- `assertions` 结构：`{"A1": {"status": "PASS"|"FAIL", "detail": str}, ...}`。
- `meta` 至少包含：`spec_id`、`polars_version`、`config`（序列化后的 `PipelineConfig`）、`dedup_mode`（`exact`|`approximate`）、`coverage_assumed`（bool）、`row_counts`（各表行数）、`generated_at`（UTC ISO 字符串）。


---

## 6. 功能需求与函数规格 (Functional Requirements)

### 6.1 预检 (`preflight.py`)
```python
def preflight_repo_checks(
    df_raw: pl.DataFrame | pl.LazyFrame,
    df_repo_alias: pl.DataFrame | None = None,
    excluded_repos: list[str] | tuple[str, ...] = (),
    cfg: PipelineConfig = PipelineConfig(),
) -> dict:
```
- **REQ-PRE-01**：仅投影 `repo_name, created_at`（转为 LazyFrame 执行），严禁加载全表其余列。
- **REQ-PRE-02**：若提供 `df_repo_alias`，校验 `alias_name, canonical_name` 存在且无链式别名（即 `canonical_name.str.to_lowercase()` 与 `alias_name.str.to_lowercase()` 交集为空），否则抛 `PipelineContractError`。
- **REQ-PRE-03**：按大小写不敏感匹配统计每个 `alias_name` 在 `[cfg.window_start, cfg.window_end]` 内的事件数、首末事件时间。若某别名满足 `migrated_at is not null and migrated_at > cfg.window_start` 且窗口内事件数为 `0`，MUST 抛出 `PipelineContractError`（提示需按别名从 ClickHouse 补取数据）。
- **REQ-PRE-04**：统计 `excluded_repos`（大小写不敏感）各自的总事件数与最后事件时间。
- **REQ-PRE-05**：返回结构：`{"alias_stats": list[dict], "excluded_stats": list[dict], "missing_in_window_aliases": list[str]}`。

### 6.2 表达式标记器 (`flags.py`)
所有函数均为无副作用的纯 `pl.Expr` 构造器：
```python
def normalize_login_expr(col_name: str) -> pl.Expr
def classify_bot_level_expr(norm_login_col: str, cfg: PipelineConfig = PipelineConfig()) -> pl.Expr
def automation_branch_expr(ref_col: str = "ref", head_ref_col: str = "head_ref") -> pl.Expr
def automation_template_expr(title_col: str = "title", body_col: str = "body") -> pl.Expr
def valid_comment_expr(body_col: str = "body") -> pl.Expr
```
- **REQ-FLG-01 (`normalize_login_expr`)**：`strip_chars().to_lowercase()`；若结果为 `""` 或 `"null"` 则置为 `None`。
- **REQ-FLG-02 (`classify_bot_level_expr`)**：输入已规范化的登录名列：
  1. `is_null()` → `"missing"`
  2. `str.ends_with("[bot]")` 或 `is_in(BOT_CONFIRMED_LOGINS | cfg.extra_bot_logins)` → `"confirmed"`
  3. `str.contains(BOT_SUSPECTED_REGEX)` → `"suspected"`
  4. 其余 → `"none"`
- **REQ-FLG-03 (`automation_branch_expr`)**：`ref` 或 `head_ref` 转小写后去除 `"refs/heads/"` 前缀，若以 `AUTOMATION_BRANCH_PREFIXES` 任一前缀开头则为 `True`，否则（含 null）为 `False`。
- **REQ-FLG-04 (`automation_template_expr`)**：`title` 匹配 `AUTOMATION_TITLE_REGEX` 或 `body` 匹配 `AUTOMATION_BODY_REGEX` 时为 `True`，否则为 `False`。
- **REQ-FLG-05 (`valid_comment_expr`)**：对 `body` 依次执行：
  1. `.str.replace_all(r"(?s)<!--.*?-->", "")`
  2. `.str.replace_all(r"(?s)```.*?```", "")`
  3. `.str.replace_all(r"https?://\S+", "")`
  4. `.str.replace_all(r"\s+", " ").str.strip_chars(" \t\n\r.,!?:;\"'()[]{}-")`
  若 `body` 非空、清理后 `.str.len_chars() > 1` 且 `.str.to_lowercase()` 不在 `COMMENT_PLACEHOLDERS` 中，返回 `True`，否则 `False`。

### 6.3 清洗与规范化 (`cleaning.py`)
```python
def clean_raw_events(
    df_raw: pl.DataFrame | pl.LazyFrame,
    df_repo_alias: pl.DataFrame | None = None,
    excluded_repos: list[str] | tuple[str, ...] = (),
    cfg: PipelineConfig = PipelineConfig(),
) -> tuple[pl.LazyFrame, dict]:
```
- **REQ-CLN-01**：调用 `validate_columns` 校验 `RAW_REQUIRED_COLS`，立即仅投影 `RAW_REQUIRED_COLS + 存在的 RAW_OPTIONAL_COLS`。
- **REQ-CLN-02**：剔除 `repo_name.str.to_lowercase()` 在 `excluded_repos` 中的行，记录 `excluded_events_count`。
- **REQ-CLN-03**：若提供 `df_repo_alias`，按 `repo_name.str.to_lowercase() == alias_name.str.to_lowercase()` 映射为 `canonical_name`，并生成 `repo_key = canonical_name.str.to_lowercase()`；统计 `alias_mapped_events_count` 及合并后多名称仓库数。
- **REQ-CLN-04**：对 `created_at, merged_at, closed_at` 将 `SENTINEL_TIMESTAMPS` 置为 `None`，统计各列哨兵值数；按 `TIMESTAMP_FORMAT` 解析为 `pl.Datetime("us", "UTC")`（`strict=False`），统计非空且非哨兵但解析后为 null 的失败数。
- **REQ-CLN-05**：剔除 `created_at` 为 null 的行，记录 `dropped_null_created_at_count`；校验 `created_at.dt.date().cast(pl.String) == date`，记录 `date_mismatch_count`。若输入含 `year` 或 `week` 列，与 `created_at.dt.iso_year()` / `dt.week()` 比对，记录 `year_week_mismatch_count` 后丢弃输入 `year, week` 列。
- **REQ-CLN-06**：派生 `week_start_date = created_at.dt.truncate("1w").dt.date()` 与 `merged_week_start_date = merged_at.dt.truncate("1w").dt.date()`；断言非空日期的 `dt.weekday() == 1`。
- **REQ-CLN-07**：规范化 `action, review_state`（`strip_chars().to_lowercase()`，`""` 与 `"none"` 置 null）；规范化 `author_association`（`strip_chars().to_uppercase()`，`""` 与 `"NONE"` 保留 `"NONE"`，null 保持 null）。
- **REQ-CLN-08**：规范化 `merged` → `pl.Int8`（Boolean `True→1/False→0`；Int `1→1/其余→0`；String Lower `"true"/"1"→1`、`"false"/"0"→0`、其余非空计入 `merged_invalid_count` 并置 `0`；null 计入 `merged_null_count` 并置 `0`）。
- **REQ-CLN-09**：调用 `flags.py` 生成 `actor_bot_level, creator_bot_level, automation_branch, automation_template, is_valid_comment`；统计完诊断计数后立即 drop `title, body, ref, head_ref`；补齐 `event_id`（若原表无该列则添加全 null 的 `pl.String` 列），严格对齐 `CLEANED_EVENTS_SCHEMA`。

### 6.4 原子信号提取与计数 (`signals.py`)
```python
def extract_signal_events(
    df_cleaned: pl.LazyFrame,
    cfg: PipelineConfig = PipelineConfig(),
) -> tuple[pl.DataFrame, dict]:

def count_weekly_signals(
    df_signal_events: pl.DataFrame,
    include_bots_in_reviews: bool = False,
) -> pl.DataFrame:
```
- **REQ-SIG-01（时间归属与窗口过滤）**：
  - 除 `pr_merged` 外的 8 个信号：归属周为 `week_start_date`；仅保留 `cfg.window_start <= week_start_date <= cfg.window_end`。
  - `pr_merged`：要求 `event_type == "PullRequestEvent" & action == "closed" & merged == 1 & number > 0`。若 `merged_week_start_date` 为 null，排除并计入 `merged_missing_merged_at_count`；否则归属周为 `merged_week_start_date`，仅保留归属周在 `[cfg.window_start, cfg.window_end]` 内的记录，并统计 `merged_week_differs_from_event_week_count`。
- **REQ-SIG-02（去重规则）**：
  - 若 `event_id` 非全空，设 `dedup_mode = "exact"`，流事件先按 `event_id` 去重；否则设 `dedup_mode = "approximate"`。
  - 实体级唯一信号（无论是否有 `event_id` 均須按实体聚合）：
    - `pr_opened` (`PullRequestEvent`, `action=="opened"`, `number>0`)：按 `(repo_key, number)` 按 `created_at` 升序取首条。
    - `issue_opened` (`IssuesEvent`, `action=="opened"`, `number>0`)：按 `(repo_key, number)` 按 `created_at` 升序取首条。
    - `pr_merged`：按 `(repo_key, number)` 按 `merged_at` 升序取首条；若同一 `(repo_key, number)` 存在多个不同的 `merged_at` 值，计入 `pr_merged_conflict_count`。计算 `pr_merge_dedup_inflation_pct = (raw_valid_merge_events - unique_merged_prs) / max(unique_merged_prs, 1) * 100.0`。
    - `review_comments_valid` (`PullRequestReviewCommentEvent`, `action=="created"`, `comment_id>0`, `is_valid_comment==True`)：按 `(repo_key, comment_id)` 按 `created_at` 升序取首条。另单独统计分母 `review_comment_total_created`（不限 `is_valid_comment` 去重后数）与 `review_comment_invalid_pct`。
  - 状态转换 / 流事件信号（`exact` 模式下按 `event_id` 去重；`approximate` 模式下按下列复合键去重）：
    - `pr_closed` (`PullRequestEvent`, `action=="closed"`, `number>0`)：`(repo_key, number, created_at, actor_login)`
    - `issue_closed` (`IssuesEvent`, `action=="closed"`, `number>0`)：`(repo_key, number, created_at, actor_login)`
    - `issue_reopened` (`IssuesEvent`, `action=="reopened"`, `number>0`)：`(repo_key, number, created_at, actor_login)`
    - `review_events` (`PullRequestReviewEvent`, `action=="created"`, `number>0`)：`(repo_key, number, actor_login, created_at)`
    - `review_changes_requested`：从已去重的 `review_events` 中筛选 `review_state == "changes_requested"`。
- **REQ-SIG-03（`bot_level` 绑定）**：
  - `pr_opened, issue_opened`：取 `creator_bot_level`（若 `creator_bot_level == "missing"` 则回退取 `actor_bot_level`）。
  - `pr_closed, pr_merged, issue_closed, issue_reopened`：取 `actor_bot_level`。
  - `review_events, review_changes_requested, review_comments_valid`：取 `actor_bot_level`。
- **REQ-SIG-04（`count_weekly_signals` 口径）**：
  - PR/Issue 6 项信号：始终计入所有 `bot_level`。
  - 评审 3 项信号：`include_bots_in_reviews=False`（主口径）时仅计入 `bot_level == "none"`；`include_bots_in_reviews=True`（S3 敏感性）时计入所有 `bot_level`。
  - 输出列：`repo_key, week_start_date` + 9 个 `ATOMIC_SIGNALS`（`Int64`）。

### 6.5 周历骨架、覆盖与仓库存在期 (`calendar.py`, `weekly.py`)
```python
def build_week_spine(cfg: PipelineConfig = PipelineConfig()) -> pl.DataFrame
def build_week_coverage(df_week_coverage: pl.DataFrame, cfg: PipelineConfig = PipelineConfig()) -> tuple[pl.DataFrame, dict]
def build_repo_week_frame(
    df_cleaned: pl.LazyFrame,
    df_week_cov: pl.DataFrame,
    cfg: PipelineConfig = PipelineConfig(),
) -> tuple[pl.DataFrame, dict]
def extract_weekly_atomic_signals(
    df_cleaned: pl.LazyFrame,
    df_week_coverage: pl.DataFrame,
    cfg: PipelineConfig = PipelineConfig(),
) -> tuple[pl.DataFrame, pl.DataFrame, dict]
```
- **REQ-CAL-01 (`build_week_spine`)**：生成 `cfg.window_start` 至 `cfg.window_end` 步长 `"1w"` 的连续周一序列，派生 `iso_year: Int32`, `iso_week: Int8`, `week_start_date: Date`（默认窗口下精确 195 行）。
- **REQ-CAL-02 (`build_week_coverage`)**：校验 `df_week_coverage` 契约；左连接至 `week_spine`，未出现周 `hours_present` 置 `0`；计算 `hours_missing = (168 - hours_present).cast(pl.Int16)`、`coverage_complete = hours_present >= cfg.min_hours`、`coverage_status = pl.when(coverage_complete).then("complete").otherwise("incomplete")`。统计 `cfg.min_hours_report_values` 下各自的完整周数。
- **REQ-CAL-03（仓库存在期起点与展示名）**：对每个 `repo_key`，取窗口内（按 `created_at` 所在周或有效 `merged_at` 所在周）首次出现任意事件的周为 `first_week`，取窗口内按 `created_at` 最晚事件对应的 `repo_name` 为规范展示名。
- **REQ-CAL-04（休眠退出与 repo-week 骨架）**：
  - 若 `cfg.dormant_exit_weeks is None`，`end_week = cfg.window_end`；否则当某仓库自某周起连续 `dormant_exit_weeks` 个完整覆盖周无任何事件时，在该连续零值段首周之前截断。
  - **repo-week 行集合** = `{(repo_key, week_start_date) | first_week <= week_start_date <= end_week 且 coverage_complete == True}`。不完整周 MUST NOT 出现在 repo-week 表中。
- **REQ-CAL-05 (`extract_weekly_atomic_signals`)**：
  - 将 `count_weekly_signals` 左连接到 repo-week 骨架，缺失信号填 `0`（`Int64`），严格对齐 `REPO_WEEK_SIGNALS_SCHEMA` 并按 `(repo_key, week_start_date)` 排序。
  - **global-week 信号表**：以 195 周 `df_week_cov` 为底表，按 `week_start_date` 汇总 repo-week 表：
    - `coverage_complete == True` 的周：`eligible_repos` 为当周 repo-week 行数（若当周 `eligible_repos == 0`，信号求和为 `0`）；9 个信号为当周 repo-week 各列求和。
    - `coverage_complete == False` 的周：`eligible_repos` 及 9 个信号全部置 `null`（绝不填 `0`）。
    - 严格对齐 `GLOBAL_WEEK_SIGNALS_SCHEMA` 并按 `week_start_date` 排序。

### 6.6 分量与双 Target 计算 (`targets.py`)
```python
def compute_components(
    df_weekly: pl.DataFrame,
    cfg: PipelineConfig = PipelineConfig(),
    weights: TpsWeights | None = None,
    k_min_denom: int | None = None,
) -> pl.DataFrame

def build_targets(
    repo_week_signals: pl.DataFrame,
    global_week_signals: pl.DataFrame,
    cfg: PipelineConfig = PipelineConfig(),
) -> tuple[pl.DataFrame, pl.DataFrame]
```
- **REQ-TGT-01（分量公式与小分母置空）**：设 `w = weights or cfg.weights`，`k = k_min_denom if k_min_denom is not None else cfg.k_min_denom`：
  - `review_coverage`：当 `pr_opened >= k` 时为 `pl.min_horizontal(pl.col("review_events") / pl.col("pr_opened"), pl.lit(1.0))`，否则 `null`。
  - `review_depth`：当 `review_events >= k` 时，令 `d = pl.col("review_comments_valid") / pl.col("review_events")`，值为 `d / (1.0 + d)`，否则 `null`。
  - `quality`：当 `review_coverage` 与 `review_depth` 均非 null 时为 `w.wq_cov * review_coverage + (1.0 - w.wq_cov) * review_depth`，否则 `null`。
  - `review_rejection`：当 `review_events >= k` 时为 `pl.col("review_changes_requested") / pl.col("review_events")`，否则 `null`。
  - `issue_reopen`：当 `issue_closed >= k` 时为 `pl.min_horizontal(pl.col("issue_reopened") / pl.col("issue_closed"), pl.lit(1.0))`，否则 `null`。
  - `rework`：当 `review_rejection` 与 `issue_reopen` 均非 null 时为 `w.wr_rej * review_rejection + (1.0 - w.wr_rej) * issue_reopen`，否则 `null`。
  - `inflow_pressure`：令 `opened = pr_opened + issue_opened`, `closed = pr_closed + issue_closed`；当 `opened >= k` 时为 `pl.max_horizontal(pl.lit(0), opened - closed) / opened`，否则 `null`。
  - `tps_raw = quality * (1.0 - w.a_rework * rework) - w.b_inflow * inflow_pressure`（任一输入分量为 null 则为 null）。
  - `tps_norm = ((tps_raw + w.b_inflow) / (1.0 + w.b_inflow)).clip(0.0, 1.0)`。
- **REQ-TGT-02（下一周连接，严禁跨仓或跨缺口移位）**：
  - 派生 `next_week_start_date = pl.col("week_start_date") + pl.duration(days=7)`。
  - **repo-week**：将右侧子表 `repo_week.select(repo_key, week_start_date, pr_merged, tps_norm, quality, rework, inflow_pressure)` 按 `left_on=["repo_key", "next_week_start_date"]`, `right_on=["repo_key", "week_start_date"]` 左连接回主表。若目标周不存在（如末周或目标周覆盖不完整被剔除），连接结果自然为 `null`。
  - **global-week**：将右侧子表（仅限 `coverage_status == "complete"` 的周）按 `left_on="next_week_start_date"`, `right_on="week_start_date"` 左连接回主表；同时计算 `target_pr_merged_per_repo_next_wk = pl.when(next_eligible_repos > 0).then(target_pr_merged_next_wk / next_eligible_repos).otherwise(None)`。
  - `target_composite_class_next_wk = pl.when(target_composite_tps_next_wk.is_not_null()).then((target_composite_tps_next_wk >= cfg.tau_fixed).cast(pl.Int8)).otherwise(None)`。
  - 输出前丢弃当周中间分量列，严格对齐 `REPO_WEEK_TARGETS_SCHEMA` 与 `GLOBAL_WEEK_TARGETS_SCHEMA`。

### 6.7 分布、对比与背离周 (`comparison.py`)
```python
def compute_signal_distributions(df_weekly: pl.DataFrame) -> dict
def compute_series_diagnostics(df_seq: pl.DataFrame, value_col: str, cfg: PipelineConfig = PipelineConfig()) -> dict
def compare_global_targets(global_week_targets: pl.DataFrame, cfg: PipelineConfig = PipelineConfig()) -> tuple[dict, list[dict]]
def compare_repo_targets(repo_week_targets: pl.DataFrame, cfg: PipelineConfig = PipelineConfig()) -> dict
```
- **REQ-CMP-01 (`compute_signal_distributions`)**：对 9 个 `ATOMIC_SIGNALS` 分别计算 `zero_week_pct`、偏度 `skew`、`p99`、`median`、`p99_over_median`（当 `median == 0` 时返回 `None` 并附 `p99_over_median_null_reason="median_is_zero"`）。
- **REQ-CMP-02 (`compute_series_diagnostics`)**：输入按 `week_start_date` 升序排列的单序列 DataFrame：
  - **Drift Ratio**：取窗口时间中点 `mid_date = cfg.window_start + (cfg.window_end - cfg.window_start) // 2`，前半程为 `week_start_date <= mid_date` 的非空值均值 `m1`，后半程为 `week_start_date > mid_date` 的非空值均值 `m2`。若 `m1 is None or m1 == 0`，`drift_ratio = None` 并附原因；否则 `(m2 - m1) / m1`。
  - **Rolling Std**：仅在连续周上计算 `rolling_mean(window_size=cfg.rolling_window, min_samples=cfg.rolling_window).std()`（先把缺失周显式补齐为 null 行再算滚动均值，避免跨缺口窗口）。
  - **Lag-k ACF (`k in cfg.acf_lags`)**：严禁 `shift` 跨缺口！构造右表 `df_seq.select(week_start_date, val)`，按 `left_on=pl.col("week_start_date") + pl.duration(days=7*k)`, `right_on="week_start_date"` 内连接，仅保留两端均非空的配对；若配对数 `< cfg.acf_min_pairs` 或任一侧方差为 0，返回 `None` 并附原因，否则用 `pl.corr(col_t, col_tk)` 计算 Pearson 自相关。
- **REQ-CMP-03 (`compare_global_targets`)**：
  - 对 `target_pr_merged_next_wk` 与 `target_composite_tps_next_wk` 调用 `compute_series_diagnostics`；对 `target_pr_merged_per_repo_next_wk` 同样调用并标注其与原生 Target 的关系。
  - 在 `target_pr_merged_next_wk` 与 `target_composite_tps_next_wk` 同时非空的行上计算 Pearson `r`、Spearman `rho` 及有效周数 `n_valid_weeks`。
  - **背离周 (`divergence_cases`)**：在同时非空的行上求 `p75_merged = quantile(0.75, "linear")` 与 `p25_tps = quantile(0.25, "linear")`；筛选 `target_pr_merged_next_wk >= p75_merged & target_composite_tps_next_wk <= p25_tps`，输出字典列表（含 `week_start_date, next_week_start_date, target_pr_merged_next_wk, target_composite_tps_next_wk, target_quality_norm_next_wk, target_rework_norm_next_wk, target_inflow_pressure_norm_next_wk`）。
- **REQ-CMP-04 (`compare_repo_targets`)**：
  - MUST 在每个 `repo_key` 内部独立计算 Pearson `r`、Spearman `rho`、Lag-1/2/4 ACF、Drift Ratio、Target 非空率、class 正例率，**严禁将不同仓库拼成单序列计算 ACF**。
  - 汇总跨仓库的 `valid_repo_count`、各指标的 `p25, median, p75`。
  - 附上固定的 `evaluation_protocol` 字段：声明下游训练验证集必须使用按 `week_start_date` 的时间切分，跨仓库泛化必须使用 `GroupKFold(groups=repo_key)`。

### 6.8 敏感性分析 (`sensitivity.py`)
```python
def run_sensitivity_suite(
    repo_week_signals: pl.DataFrame,
    global_week_signals: pl.DataFrame,
    repo_week_targets: pl.DataFrame,
    global_week_targets: pl.DataFrame,
    df_signal_events: pl.DataFrame,
    df_week_cov: pl.DataFrame,
    cfg: PipelineConfig = PipelineConfig(),
) -> dict
```
- **REQ-SEN-01（S1 历史 pooled 因果归一化）**：
  - 先在 `repo_week_signals` 上按 6.6 节计算原始未缩放分量 `S_raw in {quality_raw, rework_raw, inflow_pressure}`（其中 `quality_raw, rework_raw, inflow_pressure` 即 6.6 节中的 `quality, rework, inflow_pressure`）。
  - 对每个预测原点周 `t`（共最多 195 个不同周），筛选 `week_start_date <= t` 的全部 repo-week 行：若有效样本数 `< cfg.m_min_hist`，该原点 `t` 的参数为 `null`；否则计算 `L_{S,t} = min(S_raw)`、`U_{S,t} = quantile(S_raw, 0.95, "linear")`。
  - 用原点 `t` 的 `(L_{S,t}, U_{S,t})` 缩放**历史周 `k <= t`** 与**目标周 `t+1`** 的分量：`S_tilde_{k|t} = clip((S_{raw,k} - L_{S,t}) / (U_{S,t} - L_{S,t}), 0, 1)`（若 `U == L` 则置 `0.5`），合成 `tps_raw_{k|t}`，再在 `k <= t` 的历史 `tps_raw_{0..t|t}` 上求 `L^{tps}_t = min`、`U^{tps}_t = quantile(0.95, "linear")`，将 `tps_raw_{t+1|t}` 缩放到 `[0, 1]` 得到 `tps_pooled_next_wk`。
  - **实现提示**：由于 `t` 最多只有 195 个周，直接对 `unique(week_start_date)` 做 195 次Polars 过滤聚合，组装出 `195 行` 的周级参数表 `(origin_week, L_q, U_q, L_r, U_r, L_i, U_i, L_tps, U_tps)`，再 join 回 `repo_week_targets` 即可，耗时 < 0.2 秒且 100% 满足因果无泄漏。
  - 报告与主 `target_composite_tps_next_wk` 的 Spearman `rho` 及 class 一致率。
- **REQ-SEN-02（S2 历史分位分类阈值）**：
  - 对每个原点周 `t`，在 `week_start_date <= t` 的全部 repo-week 的主 `tps_norm` 上（样本数 `>= cfg.m_min_hist`）求 `tau_t = quantile(cfg.tau_hist_q, "linear")`，生成 `class_hist_next_wk = (target_composite_tps_next_wk >= tau_t).cast(pl.Int8)`。
  - 报告 `tau_t` 序列摘要、与主 `target_composite_class_next_wk` 的一致率、Cohen's kappa 及两者的正例率。
- **REQ-SEN-03（S3 评审信号含 Bot）**：
  - 调用 `count_weekly_signals(df_signal_events, include_bots_in_reviews=True)` 重算周信号与 Target，报告与主 TPS 的 Spearman `rho`、均值绝对偏差（MAD）与 class 一致率。
- **REQ-SEN-04（S4 小分母阈值 `k in cfg.k_sensitivity_values`）**：
  - 对每个 `k` 调用 `compute_components(..., k_min_denom=k)`，报告 repo-week 与 global-week 的 `tps_non_null_pct` 及与主 TPS 的 Spearman `rho`。
- **REQ-SEN-05（S5 权重敏感性）**：
  - 实现纯 Polars 辅助函数计算两序列的：Spearman `rho`、class 一致率、Cohen's `kappa`、正例率、Top-10% 与 Bottom-10% 集合的 Jaccard 重合率。
  - 执行单因素扰动（20 组）、联合随机抽样（`cfg.n_random_weights=200` 组，用 `random.Random(cfg.sensitivity_seed)` 生成）、基准对照（等权 `(0.5, 0.5, 0.5, 0.5)` 及仅 quality / 仅 rework / 仅 inflow 三组单分量）。
  - 汇总联合随机组各指标的 `p5, p50, p95`；若 `rho_p5 >= 0.90 and kappa_p5 >= 0.70` 则标记 `robust = True`，否则 `False` 并按单因素变化幅度降序排列最敏感参数。

### 6.9 不变量断言 (`assertions.py`)
```python
def run_all_assertions(
    repo_week_targets: pl.DataFrame,
    global_week_targets: pl.DataFrame,
    df_week_cov: pl.DataFrame,
    df_signal_events: pl.DataFrame,
    cfg: PipelineConfig = PipelineConfig(),
) -> dict[str, dict]
```
任一断言失败 MUST 抛 `PipelineAssertionError`（除非调用方传入 `raise_on_fail=False` 仅收集结果）：
- **A1（Schema 精确闭合）**：`repo_week_targets` 与 `global_week_targets` 通过 `assert_exact_schema`（INV-1，无任何特征列或临时列残留）。
- **A2（主键唯一与排序）**：`repo_week_targets` 按 `(repo_key, week_start_date)` 唯一且升序；`global_week_targets` 按 `week_start_date` 唯一、升序且行数为 195。
- **A3（周一对齐与下一周步长）**：两张表中所有 `week_start_date.dt.weekday() == 1`，且 `next_week_start_date == week_start_date + pl.duration(days=7)`。
- **A4（不完整周隔离）**：`repo_week_targets` 中不存在 `coverage_complete == False` 的周；`global_week_targets` 中 `coverage_status == "incomplete"` 的行其 9 个信号与所有 Target 均为 `null`。
- **A5（跨缺口 / 末周 Target 置空）**：若某行对应的 `(repo_key, next_week_start_date)` 不在 `repo_week_targets` 的 `(repo_key, week_start_date)` 集合中，该行所有 `target_*_next_wk` MUST 为 `null`（同时天然保证末周与跨仓库边界为 `null`）。
- **A6（Target 值有界性）**：所有非空 `target_composite_tps_next_wk, target_quality_norm_next_wk, target_rework_norm_next_wk, target_inflow_pressure_norm_next_wk` 均在 `[0.0, 1.0]` 内；`target_composite_class_next_wk` 非空值仅在 `{0, 1}` 内。
- **A7（小分母掩码一致性）**：若目标周 `t+1` 的 `pr_opened < cfg.k_min_denom` 或 `review_events < cfg.k_min_denom` 或 `issue_closed < cfg.k_min_denom` 或 `(pr_opened + issue_opened) < cfg.k_min_denom`，则 `t` 行的 `target_composite_tps_next_wk` MUST 为 `null`。
- **A8（因果无泄漏扰动断言）**：构造拷贝将某原点 `t0` 之后（`week_start_date > t0`）所有信号乘以 `10`，重新计算 S1 的 `(L_{S,t0}, U_{S,t0})` 与 S2 的 `tau_{t0}`，断言与原值逐位相等。

### 6.10 落盘与编排 (`io.py`, `report.py`, `pipeline.py`)
```python
def write_outputs(
    repo_week_targets: pl.DataFrame,
    global_week_targets: pl.DataFrame,
    diagnostics: dict,
    out_dir: str | Path,
) -> dict[str, Path]

def run_pipeline(
    df_raw: pl.DataFrame | pl.LazyFrame,
    df_week_coverage: pl.DataFrame,
    df_repo_alias: pl.DataFrame | None = None,
    excluded_repos: list[str] | tuple[str, ...] = (),
    out_dir: str | Path | None = None,
    cfg: PipelineConfig = PipelineConfig(),
    coverage_assumed: bool = False,
) -> tuple[pl.DataFrame, pl.DataFrame, dict]
```
- **REQ-IO-01**：`write_outputs` 将两张表写出为 `out_dir / "repo_week_targets.parquet"` 与 `out_dir / "global_week_targets.parquet"`，随后立即用 `pl.read_parquet` 读回，调用 `assert_exact_schema` 并断言行数相等；将 `diagnostics` 写入 `out_dir / "diagnostics.json"`，并用 `json.loads` 读回校验顶层 12 个键齐全。

---

## 7. 测试规格 (`tests/target_pipeline/`)

测试使用确定性合成小样本 fixture（3 个仓库 `org/alpha`, `org/beta`（中途由 `old/beta` 迁移）, `org/gamma` × 20 周 `2022-01-03 .. 2022-05-16`），覆盖 T1–T7 全部验收场景：
- **T1（因果无泄漏）**：修改 `t+1` 周数据，S1 的 `L_t/U_t` 与 S2 的 `tau_t` 不变。
- **T2（不跨仓库移位）**：`org/alpha` 末周与 `org/beta` 首周相邻排列时，`org/alpha` 末周 Target 为 `null`。
- **T3（覆盖缺口传播）**：第 10 周 `hours_present = 100 < min_hours`，断言第 10 周不在 repo-week 中，且第 9 周的 `target_*_next_wk` 全部为 `null`。
- **T4（合并归周与无时间排除）**：W02 创建的 PR 在 W04 合并，计入 W04 的 `pr_merged`；`merged==1` 但 `merged_at==""` 的记录不计入任何周且 `merged_missing_merged_at_count == 1`。
- **T5（去重与近似模式披露）**：同一 PR 重复 opened 事件只计 1 次；无 `event_id` 时 `dedup_mode == "approximate"`。
- **T6（存在期与别名合并）**：`old/beta`（W01–W05）与 `org/beta`（W06–W20）合并为同一 `repo_key == "org/beta"`；`org/gamma` 首事件在 W05，则 W01–W04 不生成行。
- **T7（小分母置空）**：当目标周 `review_events == 2 < k_min_denom(3)` 时，`target_composite_tps_next_wk` 为 `null`，而 `target_pr_merged_next_wk` 正常取值。

---

## 8. 附录：从现有数据构造输入表的辅助约定

CLI 入口 `scripts/run_target_pipeline.py` 支持：
1. 从 `data/raw/repo_identity_audit.csv` 自动提取 `confirmed_aliases_count > 0` 的映射构造 `df_repo_alias`，提取 `status != "ok"`（404 仓库）构造 `excluded_repos`。
2. 若用户传入 `--week-coverage <path>`，加载该表；若传入 `--assume-full-coverage`（仅用于本地快速试跑），构造 195 周 `hours_present = 168` 的覆盖表，但强制设置 `coverage_assumed = True` 写入 `diagnostics.json["meta"]`。
