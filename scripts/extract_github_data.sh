#!/usr/bin/env bash
# ==============================================================================
# Script Name: extract_github_data.sh
# Description: GitHub Archive Dataset Batch Extractor.
#              Reads organizations dynamically from a JSON file.
# ==============================================================================

# 遇到错误立即中断，且管道中任意命令失败均视为失败
set -euo pipefail

# ---------------------------- 环境与目录解析 ----------------------------------
# 获取脚本所在目录及项目根目录 (极佳的工程实践)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

# ---------------------------- 依赖与输入源校验 --------------------------------
if ! command -v jq >/dev/null 2>&1; then
    echo "Error: 缺少必要依赖 'jq'。请通过包管理器安装 (例如: apt-get install jq 或 brew install jq)。" >&2
    exit 1
fi

# 引入动态数据源，默认读取 top_100_github_orgs.json
INPUT_JSON="${INPUT_JSON:-top_100_github_orgs.json}"

if [[ ! -f "${INPUT_JSON}" ]]; then
    echo "Error: 找不到组织数据源文件: ${INPUT_JSON}" >&2
    echo "请先运行 fetch_top_orgs.sh, 或通过 INPUT_JSON=xxx 指定正确路径。" >&2
    exit 1
fi

# ---------------------------- 提取量 (NUMBER) 解析 ----------------------------
# 优先从第 1 个命令行参数读取，其次从环境变量 REPO_AMOUNT 读取；若处于 TTY 交互模式则提示输入；默认 5
NUMBER="${1:-${REPO_AMOUNT:-}}"
if [ -z "$NUMBER" ]; then
    if [ -t 0 ]; then
        read -p "Enter how many active repos you want to extract per org [default: 5]: " NUMBER
    fi
fi
NUMBER="${NUMBER:-5}"

# 严格校验必须是 >= 1 的正整数
if ! [[ "$NUMBER" =~ ^[1-9][0-9]*$ ]]; then
    echo "Error: 请输入有效的正整数（>= 1), 当前输入: '$NUMBER'" >&2
    exit 1
fi

# ---------------------------- 解析上游数据源 ----------------------------------
# 利用 mapfile 和 jq 安全地将 JSON 中的组织名注入到 ORGS 数组中
# mapfile -t ORGS < <(jq -r '.[].org_name' "${INPUT_JSON}")

# 降级使用 while read 循环以兼容 macOS 自带的 Bash 3.2 (替代 mapfile)
ORGS=()
while IFS= read -r org_name; do
    # 剔除可能的空行，并压入数组
    if [[ -n "${org_name}" ]]; then
        ORGS+=("${org_name}")
    fi
done < <(jq -r '.[].org_name' "${INPUT_JSON}")

if [[ ${#ORGS[@]} -eq 0 ]]; then
    echo "Error: 从 ${INPUT_JSON} 中未解析到任何组织名称！" >&2
    exit 1
fi

# ---------------------------- 日志与目录初始化 --------------------------------
TIMESTAMP="$(date -u +"%Y%m%d_%H%M%S")"
LOG_DIR="$PROJECT_ROOT/data/raw/github_events/_logs"
mkdir -p "$LOG_DIR"
GLOBAL_LOG="$LOG_DIR/extraction_${TIMESTAMP}.log"

echo "=== GitHub Archive 数据集提取流水线启动 ===" | tee -a "$GLOBAL_LOG"
echo "项目根目录: $PROJECT_ROOT" | tee -a "$GLOBAL_LOG"
echo "上游数据源: $INPUT_JSON (共加载 ${#ORGS[@]} 个组织)" | tee -a "$GLOBAL_LOG"
echo "每组织抽取项目数: $NUMBER" | tee -a "$GLOBAL_LOG"
echo "执行日志记录于: $GLOBAL_LOG" | tee -a "$GLOBAL_LOG"

# ---------------------------- 核心批处理循环 ----------------------------------
OVERALL_STATUS=0
CURRENT_COUNT=0
TOTAL_COUNT=${#ORGS[@]}

for org in "${ORGS[@]}"; do
    ((CURRENT_COUNT++))
    echo "" | tee -a "$GLOBAL_LOG"
    echo "=================================================================" | tee -a "$GLOBAL_LOG"
    echo ">>> [$CURRENT_COUNT/$TOTAL_COUNT] 开始处理组织: $org (目标数: $NUMBER)..." | tee -a "$GLOBAL_LOG"
    echo "=================================================================" | tee -a "$GLOBAL_LOG"

    OUTPUT_DIR="$PROJECT_ROOT/data/raw/github_events/$org"
    mkdir -p "$OUTPUT_DIR"

    # 使用项目专属环境 uv run 启动提取，且全局日志通过 tee 同步输出
    # 注意: 因包裹在 if 条件中，内部的非零退出码不会触发 set -e 导致整个脚本崩溃
    if (cd "$PROJECT_ROOT" && uv run python "$PROJECT_ROOT/scripts/extract_github_events.py" \
        --repo_list_url "https://github.com/orgs/$org/repositories" \
        --repo_amount "$NUMBER" \
        --since "2020-09-01T00:00:00Z" \
        --until "2025-10-01T00:00:00Z" \
        --output_dir "$OUTPUT_DIR" 2>&1 | tee -a "$GLOBAL_LOG"); then
        
        echo ">>> 组织 $org 提取完成。" | tee -a "$GLOBAL_LOG"
    else
        echo ">>> [警告] 组织 $org 提取过程中发生错误！流水线将继续处理下一个..." | tee -a "$GLOBAL_LOG"
        OVERALL_STATUS=1
    fi
done

echo "" | tee -a "$GLOBAL_LOG"
echo "=== 全部组织批处理结束 (总计: $TOTAL_COUNT, 退出码: $OVERALL_STATUS) ===" | tee -a "$GLOBAL_LOG"
exit "$OVERALL_STATUS"