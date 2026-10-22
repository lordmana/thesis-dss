#!/usr/bin/env bash

# 遇到错误立即中断
set -euo pipefail

# 获取脚本所在目录及项目根目录，避免相对路径执行失败
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

read -p "Enter how many repos you want to extract per company [default: 10]: " NUMBER
NUMBER="${NUMBER:-10}"

# 校验输入是否为纯数字
if ! [[ "$NUMBER" =~ ^[0-9]+$ ]]; then
    echo "Error: 请输入有效的正整数！" >&2
    exit 1
fi

# 将你名单里精选的组织列在这里
# ORGS=("microsoft" "google" "meta" "nvidia" "netflix" "alibaba" "tencent" "baidu" "tsmc" "asus" "gogoro" "lalamove" "welab" "crypto" "SenseTime"
#     "SAP" "mercadolibre" "atlassian" "PaystackHQ" "open-mmlab" "gojek" "razorpay")

ORGS=("microsoft" "google")

for org in "${ORGS[@]}"; do
    echo "======================================="
    echo "开始提取组织: $org 的 $NUMBER 个最具代表性项目..."
    echo "======================================="

    OUTPUT_DIR="/Users/lordmana/Downloads/global_dataset/$org"
    mkdir -p "$OUTPUT_DIR"

    python3 "$PROJECT_ROOT/scripts/extract_github_events.py" \
      --repo_list_url "https://github.com/orgs/$org/repositories" \
      --repo_amount "$NUMBER" \
      --since "2012-01-01T00:00:00Z" \
      --until "2027-01-01T00:00:00Z" \
      --use_clickhouse \
      --output "$OUTPUT_DIR"
done