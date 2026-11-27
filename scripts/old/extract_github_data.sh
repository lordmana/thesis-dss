#!/usr/bin/env bash
# ==============================================================================
# Script Name: extract_github_data.sh
# Description: GitHub Archive Dataset Batch Extractor.
#              Reads organizations dynamically from a JSON file.
#              Supports multi-level idempotency, pre-aggregated caching,
#              and automatic quota-exceeded cooldown retry.
# ==============================================================================

# 遇到错误立即中断，且管道中任意命令失败均视为失败
set -euo pipefail

# ---------------------------- 环境与目录解析 ----------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

# ---------------------------- 依赖与输入源校验 --------------------------------
if ! command -v jq >/dev/null 2>&1; then
    echo "Error: 缺少必要依赖 'jq'。请通过包管理器安装 (例如: apt-get install jq 或 brew install jq)。" >&2
    exit 1
fi

# 引入动态数据源，默认读取 top_100_github_orgs.json
INPUT_JSON="${INPUT_JSON:-top_100_github_orgs.json}"
RESOLVED_INPUT_JSON=""
if [[ -f "${INPUT_JSON}" ]]; then
    RESOLVED_INPUT_JSON="${INPUT_JSON}"
elif [[ -f "${SCRIPT_DIR}/${INPUT_JSON}" ]]; then
    RESOLVED_INPUT_JSON="${SCRIPT_DIR}/${INPUT_JSON}"
elif [[ -f "${PROJECT_ROOT}/scripts/${INPUT_JSON}" ]]; then
    RESOLVED_INPUT_JSON="${PROJECT_ROOT}/scripts/${INPUT_JSON}"
else
    echo "Error: 找不到组织数据源文件: ${INPUT_JSON}" >&2
    echo "请先运行 fetch_top_orgs.sh, 或通过 INPUT_JSON=xxx 指定正确路径。" >&2
    exit 1
fi

# ---------------------------- 提取量与时间范围解析 ----------------------------
NUMBER="${1:-${REPO_AMOUNT:-}}"
if [ -z "$NUMBER" ]; then
    if [ -t 0 ]; then
        read -p "Enter how many active repos you want to extract per org [default: 5]: " NUMBER
    fi
fi
NUMBER="${NUMBER:-5}"

if ! [[ "$NUMBER" =~ ^[1-9][0-9]*$ ]]; then
    echo "Error: 请输入有效的正整数（>= 1), 当前输入: '$NUMBER'" >&2
    exit 1
fi

SINCE_TIME="${SINCE:-2020-09-01T00:00:00Z}"
UNTIL_TIME="${UNTIL:-2025-10-01T00:00:00Z}"

# ---------------------------- 解析上游数据源 ----------------------------------
ORGS=()
while IFS= read -r org_name; do
    if [[ -n "${org_name}" ]]; then
        ORGS+=("${org_name}")
    fi
done < <(jq -r '.[].org_name' "${RESOLVED_INPUT_JSON}")

if [[ ${#ORGS[@]} -eq 0 ]]; then
    echo "Error: 从 ${RESOLVED_INPUT_JSON} 中未解析到任何组织名称！" >&2
    exit 1
fi

# ---------------------------- 日志与目录初始化 --------------------------------
TIMESTAMP="$(date -u +"%Y%m%d_%H%M%S")"
LOG_DIR="$PROJECT_ROOT/data/raw/github_events/_logs"
mkdir -p "$LOG_DIR"
GLOBAL_LOG="$LOG_DIR/extraction_${TIMESTAMP}.log"

STATS_CACHE_DIR="$PROJECT_ROOT/data/raw/github_events/_cache"
mkdir -p "$STATS_CACHE_DIR"
STATS_CACHE_FILE="${STATS_CACHE_FILE:-$STATS_CACHE_DIR/repo_candidates_stats.csv}"
GLOBAL_COVERAGE_FILE="${GLOBAL_COVERAGE_FILE:-$PROJECT_ROOT/data/raw/github_events/_archive_coverage_daily.csv}"

echo "=== GitHub Archive 数据集提取流水线启动 ===" | tee -a "$GLOBAL_LOG"
echo "项目根目录: $PROJECT_ROOT" | tee -a "$GLOBAL_LOG"
echo "上游数据源: $RESOLVED_INPUT_JSON (共加载 ${#ORGS[@]} 个组织)" | tee -a "$GLOBAL_LOG"
echo "每组织抽取项目数: $NUMBER" | tee -a "$GLOBAL_LOG"
echo "统计时间范围: $SINCE_TIME ~ $UNTIL_TIME" | tee -a "$GLOBAL_LOG"
echo "候选仓库指标缓存: $STATS_CACHE_FILE" | tee -a "$GLOBAL_LOG"
echo "全局日历覆盖文件: $GLOBAL_COVERAGE_FILE" | tee -a "$GLOBAL_LOG"
echo "执行日志记录于: $GLOBAL_LOG" | tee -a "$GLOBAL_LOG"

# ---------------------------- 阶段零：批量全量预聚合 --------------------------
if [[ ! -f "$STATS_CACHE_FILE" ]]; then
    echo "" | tee -a "$GLOBAL_LOG"
    echo ">>> [预聚合] 统计指标缓存文件不存在，正在批量获取候选组织仓库指标及全局日历统计..." | tee -a "$GLOBAL_LOG"
    while true; do
        PREFETCH_LOG=$(mktemp)
        set +e
        (cd "$PROJECT_ROOT" && uv run python "$PROJECT_ROOT/scripts/extract_github_events.py" \
            --prefetch_orgs_json "$RESOLVED_INPUT_JSON" \
            --stats_cache_file "$STATS_CACHE_FILE" \
            --coverage_file "$GLOBAL_COVERAGE_FILE" \
            --since "$SINCE_TIME" \
            --until "$UNTIL_TIME" 2>&1) | tee -a "$GLOBAL_LOG" "$PREFETCH_LOG"
        PREFETCH_EXIT="${PIPESTATUS[0]}"
        set -e

        if [ "$PREFETCH_EXIT" -eq 0 ]; then
            echo ">>> [预聚合] 批量指标与全局日历已成功写入缓存。" | tee -a "$GLOBAL_LOG"
            rm -f "$PREFETCH_LOG"
            break
        elif [ "$PREFETCH_EXIT" -eq 42 ] || grep -q "\[QUOTA_EXCEEDED\]" "$PREFETCH_LOG"; then
            WAIT_SEC=$(grep -Eo "wait_seconds=[0-9]+" "$PREFETCH_LOG" | head -n 1 | cut -d'=' -f2 || true)
            RESET_AT=$(grep -Eo "reset_at=[^ ]+" "$PREFETCH_LOG" | head -n 1 | cut -d'=' -f2 || true)
            WAIT_SEC="${WAIT_SEC:-3660}"
            RESET_AT="${RESET_AT:-未知时间}"
            rm -f "$PREFETCH_LOG"
            echo ">>> [配额熔断] 预聚合阶段检测到 ClickHouse Play 配额耗尽！预计解冻时间: ${RESET_AT}" | tee -a "$GLOBAL_LOG"
            echo ">>> 进入冷却休眠: ${WAIT_SEC} 秒后自动原地重试预聚合..." | tee -a "$GLOBAL_LOG"
            sleep "$WAIT_SEC"
            echo ">>> 冷却期结束，正在重新尝试批量预聚合..." | tee -a "$GLOBAL_LOG"
        else
            echo ">>> [警告] 批量预聚合执行失败 (退出码: ${PREFETCH_EXIT})，后续将降级为按组织处理。" | tee -a "$GLOBAL_LOG"
            rm -f "$PREFETCH_LOG"
            break
        fi
    done
else
    echo ">>> [预聚合] 检测到已有指标缓存: ${STATS_CACHE_FILE}，直接复用。" | tee -a "$GLOBAL_LOG"
fi

# ---------------------------- 核心批处理循环 ----------------------------------
OVERALL_STATUS=0
CURRENT_COUNT=0
TOTAL_COUNT=${#ORGS[@]}

for org in "${ORGS[@]}"; do
    ((CURRENT_COUNT++))
    OUTPUT_DIR="$PROJECT_ROOT/data/raw/github_events/${org}"
    mkdir -p "$OUTPUT_DIR"

    # 组织级幂等检查
    if [[ -f "$OUTPUT_DIR/.completed" ]]; then
        echo ">>> [SKIP] [${CURRENT_COUNT}/${TOTAL_COUNT}] 组织 ${org} 已提取完成，跳过。" | tee -a "$GLOBAL_LOG"
        continue
    fi

    echo "" | tee -a "$GLOBAL_LOG"
    echo "=================================================================" | tee -a "$GLOBAL_LOG"
    echo ">>> [${CURRENT_COUNT}/${TOTAL_COUNT}] 开始处理组织: ${org} (目标数: ${NUMBER})..." | tee -a "$GLOBAL_LOG"
    echo "=================================================================" | tee -a "$GLOBAL_LOG"

    # 原地重试循环：配额耗尽则休眠后原地重试，正常完成或常规错误则退出循环
    while true; do
        ATTEMPT_LOG=$(mktemp)
        set +e
        (cd "$PROJECT_ROOT" && uv run python "$PROJECT_ROOT/scripts/extract_github_events.py" \
            --repo_list_url "https://github.com/orgs/${org}/repositories" \
            --repo_amount "$NUMBER" \
            --since "$SINCE_TIME" \
            --until "$UNTIL_TIME" \
            --output_dir "$OUTPUT_DIR" \
            --stats_cache_file "$STATS_CACHE_FILE" \
            --coverage_file "$GLOBAL_COVERAGE_FILE" \
            --resume \
            2>&1) | tee -a "$GLOBAL_LOG" "$ATTEMPT_LOG"
        PY_EXIT="${PIPESTATUS[0]}"
        set -e

        if [ "$PY_EXIT" -eq 0 ]; then
            date -u +"%Y-%m-%dT%H:%M:%SZ" > "$OUTPUT_DIR/.completed"
            echo ">>> 组织 ${org} 提取完成。" | tee -a "$GLOBAL_LOG"
            rm -f "$ATTEMPT_LOG"
            break
        elif [ "$PY_EXIT" -eq 42 ] || grep -q "\[QUOTA_EXCEEDED\]" "$ATTEMPT_LOG"; then
            WAIT_SEC=$(grep -Eo "wait_seconds=[0-9]+" "$ATTEMPT_LOG" | head -n 1 | cut -d'=' -f2 || true)
            RESET_AT=$(grep -Eo "reset_at=[^ ]+" "$ATTEMPT_LOG" | head -n 1 | cut -d'=' -f2 || true)
            WAIT_SEC="${WAIT_SEC:-3660}"
            RESET_AT="${RESET_AT:-未知时间}"
            rm -f "$ATTEMPT_LOG"
            echo ">>> [配额熔断] 检测到 ClickHouse Play 配额耗尽！预计解冻时间: ${RESET_AT}" | tee -a "$GLOBAL_LOG"
            echo ">>> 进入冷却休眠: ${WAIT_SEC} 秒后自动原地重试组织 ${org} ..." | tee -a "$GLOBAL_LOG"
            sleep "$WAIT_SEC"
            echo ">>> 冷却期结束，正在重新尝试组织 ${org} ..." | tee -a "$GLOBAL_LOG"
        else
            echo ">>> [警告] 组织 ${org} 提取过程中发生错误 (退出码: ${PY_EXIT})！流水线将继续处理下一个..." | tee -a "$GLOBAL_LOG"
            OVERALL_STATUS=1
            rm -f "$ATTEMPT_LOG"
            break
        fi
    done
done

echo "" | tee -a "$GLOBAL_LOG"
echo "=== 全部组织批处理结束 (总计: $TOTAL_COUNT, 退出码: $OVERALL_STATUS) ===" | tee -a "$GLOBAL_LOG"
exit "$OVERALL_STATUS"