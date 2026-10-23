#!/usr/bin/env bash

# 遇到错误立即中断
set -euo pipefail

# 获取脚本所在目录及项目根目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

# 优先从第 1 个命令行参数读取，其次从环境变量 REPO_AMOUNT 读取；若处于 TTY 交互模式则提示输入；默认 10
NUMBER="${1:-${REPO_AMOUNT:-}}"
if [ -z "$NUMBER" ]; then
    if [ -t 0 ]; then
        read -p "Enter how many active repos you want to extract per org [default: 10]: " NUMBER
    fi
fi
NUMBER="${NUMBER:-10}"

# 严格校验必须是 >= 1 的正整数
if ! [[ "$NUMBER" =~ ^[1-9][0-9]*$ ]]; then
    echo "Error: 请输入有效的正整数（>= 1），当前输入: '$NUMBER'" >&2
    exit 1
fi

# 组织名单列表
# 注意 [Pending Verification]:
# - 'meta' 组织对应 GitHub 登录名可能是 'facebook'；
# - 'crypto' 组织对应 GitHub 登录名可能是 'crypto-com'。
ORGS=("microsoft" "google")

TIMESTAMP="$(date -u +"%Y%m%d_%H%M%S")"
LOG_DIR="$PROJECT_ROOT/data/raw/github_events/_logs"
mkdir -p "$LOG_DIR"
GLOBAL_LOG="$LOG_DIR/extraction_${TIMESTAMP}.log"

echo "=== GitHub Archive 数据集提取流水线启动 ===" | tee -a "$GLOBAL_LOG"
echo "项目根目录: $PROJECT_ROOT" | tee -a "$GLOBAL_LOG"
echo "每组织抽取项目数: $NUMBER" | tee -a "$GLOBAL_LOG"
echo "执行日志记录于: $GLOBAL_LOG" | tee -a "$GLOBAL_LOG"

OVERALL_STATUS=0

for org in "${ORGS[@]}"; do
    echo "" | tee -a "$GLOBAL_LOG"
    echo "=================================================================" | tee -a "$GLOBAL_LOG"
    echo ">>> 开始处理组织: $org (目标数: $NUMBER)..." | tee -a "$GLOBAL_LOG"
    echo "=================================================================" | tee -a "$GLOBAL_LOG"

    OUTPUT_DIR="$PROJECT_ROOT/data/raw/github_events/$org"
    mkdir -p "$OUTPUT_DIR"

    # 使用项目专属环境 uv run 启动提取，且全局日志通过 tee 同步输出
    if (cd "$PROJECT_ROOT" && uv run python "$PROJECT_ROOT/scripts/extract_github_events.py" \
        --repo_list_url "https://github.com/orgs/$org/repositories" \
        --repo_amount "$NUMBER" \
        --since "2020-09-01T00:00:00Z" \
        --until "2025-10-01T00:00:00Z" \
        --output_dir "$OUTPUT_DIR" 2>&1 | tee -a "$GLOBAL_LOG"); then
        echo ">>> 组织 $org 提取完成。" | tee -a "$GLOBAL_LOG"
    else
        echo ">>> [警告] 组织 $org 提取过程中发生错误！" | tee -a "$GLOBAL_LOG"
        OVERALL_STATUS=1
    fi
done

echo "" | tee -a "$GLOBAL_LOG"
echo "=== 全部组织批处理结束 (退出码: $OVERALL_STATUS) ===" | tee -a "$GLOBAL_LOG"
exit "$OVERALL_STATUS"
