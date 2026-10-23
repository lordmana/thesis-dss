#!/usr/bin/env bash
# ==============================================================================
# Script Name: fetch_top_orgs.sh
# Description: Two-Stage Fetcher for GitHub Organizations
#   Stage 1: Pre-aggregated top active owners via ClickHouse OLAP
#   Stage 2: Exact Entity Type Verification via GitHub REST API
# ==============================================================================

set -euo pipefail

# ---------------------------- 帮助信息 ----------------------------------------
show_help() {
    cat << 'EOF'
用法: 
  ./fetch_top_orgs.sh [选项]

描述:
  获取 GitHub 活跃度排名前 N 的真实组织。
  采用“ClickHouse 批量提取候选池 + GitHub API 逐个交叉验证”架构，100% 过滤个人开发者。

选项:
  -h, --help        显示此帮助信息并退出

核心环境变量:
  TOP_N             最终需要的合规组织数量 (默认: 100)
  PREVIEW_N         终端表格预览的行数 (默认: 10)
  FETCH_MULTIPLIER  候补水库乘数 (默认: 2。若提取 100 家，则先查 200 家供清洗)
  GITHUB_TOKEN      GitHub 个人访问令牌 (强烈建议配置以避免被官方 API 限流熔断)
  
  START_DATE        统计时间窗口起点 (默认: 2024-01-01 00:00:00)
  END_DATE          统计时间窗口终点 (默认: 2025-12-31 23:59:59)
  OUTPUT_CSV        产物 CSV 文件路径 (默认: top_${TOP_N}_github_orgs.csv)
  OUTPUT_JSON       产物 JSON 文件路径 (默认: top_${TOP_N}_github_orgs.json)
EOF
}

parse_args() {
    for arg in "$@"; do
        case ${arg} in
            -h|--help) show_help; exit 0 ;;
            *) log_error "未知选项: ${arg}"; exit 1 ;;
        esac
    done
}

# ---------------------------- 参数化配置区 ------------------------------------
TOP_N="${TOP_N:-100}"
PREVIEW_N="${PREVIEW_N:-10}"
FETCH_MULTIPLIER="${FETCH_MULTIPLIER:-2}"
GITHUB_TOKEN="${GITHUB_TOKEN:-}"
START_DATE="${START_DATE:-2024-01-01 00:00:00}"
END_DATE="${END_DATE:-2025-12-31 23:59:59}"

CH_ENDPOINT="${CH_ENDPOINT:-https://play.clickhouse.com}"
CH_USER="${CH_USER:-explorer}"
CH_PASSWORD="${CH_PASSWORD:-}"
CH_TIMEOUT_CLIENT="${CH_TIMEOUT:-120}"

OUTPUT_CSV="${OUTPUT_CSV:-top_${TOP_N}_github_orgs.csv}"
OUTPUT_JSON="${OUTPUT_JSON:-top_${TOP_N}_github_orgs.json}"

# 临时文件句柄
TMP_CH_BODY=""
TMP_VALID_ORGS=""
cleanup() {
    [[ -n "${TMP_CH_BODY}" && -f "${TMP_CH_BODY}" ]] && rm -f "${TMP_CH_BODY}"
    [[ -n "${TMP_VALID_ORGS}" && -f "${TMP_VALID_ORGS}" ]] && rm -f "${TMP_VALID_ORGS}"
}
trap cleanup EXIT INT TERM

# ---------------------------- 日志辅助函数 ------------------------------------
log_info() { printf "[INFO] %s\n" "$*" >&2; }
log_warn() { printf "\033[33m[WARN] %s\033[0m\n" "$*" >&2; }
log_error() { printf "\033[31m[ERROR] %s\033[0m\n" "$*" >&2; }

# ---------------------------- 依赖检查 ----------------------------------------
check_dependencies() {
    for cmd in curl jq tr sed; do
        if ! command -v "$cmd" >/dev/null 2>&1; then
            log_error "缺少必要依赖命令: $cmd"
            exit 1
        fi
    done
}

# ---------------------------- 阶段一：ClickHouse 数据拉取 ---------------------
fetch_from_clickhouse() {
    local limit=$((TOP_N * FETCH_MULTIPLIER))
    
    # 构造防越权与防 NBSP 污染的 SQL
    local query
    query=$(cat <<EOF | LC_ALL=C sed 's/\xc2\xa0/ /g'
SELECT
    splitByChar('/', repo_name)[1] AS org_name,
    countIf(event_type = 'WatchEvent') AS stars,
    uniq(actor_login) AS active_contributors,
    countIf(event_type = 'PullRequestEvent' AND action = 'closed') AS merged_prs,
    round(0.2 * stars + 0.4 * active_contributors + 0.4 * merged_prs, 2) AS composite_score
FROM github_events
WHERE created_at >= '${START_DATE}'
  AND created_at <= '${END_DATE}'
  AND repo_name != ''
GROUP BY org_name
HAVING active_contributors > 0
ORDER BY composite_score DESC
LIMIT ${limit}
FORMAT JSONEachRow
EOF
)

    log_info "【阶段一】从 ClickHouse 提取 Top ${limit} 候选对象 (乘数: ${FETCH_MULTIPLIER}x)..."
    
    local auth_header=("-u" "${CH_USER}:${CH_PASSWORD}")
    TMP_CH_BODY=$(mktemp)
    local http_code curl_exit=0

    http_code=$(curl -sS -L --post302 -w "%{http_code}" -o "${TMP_CH_BODY}" \
        --max-time "${CH_TIMEOUT_CLIENT}" \
        --retry 3 --retry-delay 2 --retry-connrefused \
        "${auth_header[@]}" \
        --data-binary "${query}" \
        "${CH_ENDPOINT}/") || curl_exit=$?

    if [[ ${curl_exit} -ne 0 ]]; then
        log_error "ClickHouse 网络层请求失败 (cURL Code: ${curl_exit})。"
        exit 2
    fi

    local raw_response
    raw_response=$(cat "${TMP_CH_BODY}")

    if [[ "${http_code}" -ne 200 ]]; then
        log_error "ClickHouse 引擎执行失败 (HTTP ${http_code}):\n${raw_response}"
        exit 3
    fi

    if grep -q -E "DB::Exception|Code: [0-9]+" <<< "${raw_response}"; then
        log_error "ClickHouse 引擎返回内部异常:\n${raw_response}"
        exit 4
    fi
}

# ---------------------------- 阶段二：GitHub API 实体清洗 ---------------------
clean_with_github_api() {
    log_info "【阶段二】启动 GitHub API 交叉验证流水线..."
    
    if [[ -z "${GITHUB_TOKEN}" ]]; then
        log_warn "未配置 GITHUB_TOKEN！将使用匿名配额 (60次/小时)，极易触发限流熔断。"
    fi

    local gh_headers=("-H" "Accept: application/vnd.github+json" "-H" "X-GitHub-Api-Version: 2022-11-28")
    if [[ -n "${GITHUB_TOKEN}" ]]; then
        gh_headers+=("-H" "Authorization: Bearer ${GITHUB_TOKEN}")
    fi

    TMP_VALID_ORGS=$(mktemp)
    local valid_count=0
    local process_count=0

    # 逐行读取 ClickHouse 返回的 JSONEachRow
    while IFS= read -r row; do
        # 满足目标数量，立即短路跳出
        if [[ ${valid_count} -ge ${TOP_N} ]]; then
            break
        fi

        local org_name
        org_name=$(echo "$row" | jq -r '.org_name')
        ((process_count++))
        
        # 调用 GitHub API 查询 Type
        local api_res api_http_code
        api_res=$(curl -sS -w "\n%{http_code}" "${gh_headers[@]}" "https://api.github.com/users/${org_name}")
        api_http_code=$(echo "${api_res}" | tail -n1)
        local api_body
        api_body=$(echo "${api_res}" | sed '$d')

        # 核心防线：Rate Limit 熔断检查
        if [[ "${api_http_code}" == "403" || "${api_http_code}" == "429" ]] && echo "${api_body}" | grep -q -i "rate limit"; then
            log_error "💥 GitHub API 速率超限！当前进度: 已收集 ${valid_count}/${TOP_N}。"
            log_error "解决方案: 请申请并 export GITHUB_TOKEN='your_token' 后重试。"
            exit 5
        fi

        local owner_type
        owner_type=$(echo "${api_body}" | jq -r '.type // empty')

        if [[ "${owner_type}" == "Organization" ]]; then
            ((valid_count++))
            # 重新打上准确的连续 Rank 排名
            echo "$row" | jq -c ". + {rank: ${valid_count}}" >> "${TMP_VALID_ORGS}"
            printf "\r[INFO] 验证进度: 组织 [%d/%d] | 剔除: %d ... " "${valid_count}" "${TOP_N}" "$((process_count - valid_count))" >&2
        elif [[ "${owner_type}" == "User" ]]; then
            # 个人开发者，静默丢弃
            continue
        else
            log_warn "\n[WARN] 跳过异常实体或查询失败: ${org_name} (HTTP ${api_http_code})"
        fi
    done < "${TMP_CH_BODY}"

    echo "" >&2 # 换行收尾进度条

    if [[ ${valid_count} -lt ${TOP_N} ]]; then
        log_warn "警告: 候选池耗尽。配置项 FETCH_MULTIPLIER (${FETCH_MULTIPLIER}x) 不足以筛出 ${TOP_N} 个组织。"
        log_warn "当前仅获取了 ${valid_count} 个组织。建议通过环境变量调大 FETCH_MULTIPLIER (例如设为 3 或 4)。"
    fi

    # 封装备用产物 (JSON Array -> CSV)
    log_info "正在将合规数据打包写入文件..."
    
    if [[ ${valid_count} -eq 0 ]]; then
        log_error "未找到任何合规的组织！"
        exit 6
    fi

    jq -s '.' "${TMP_VALID_ORGS}" > "${OUTPUT_JSON}"

    {
        echo "rank,org_name,score,stars,contributors,merged_prs"
        jq -r '.[] | [
            .rank, .org_name, .score, .stars, .contributors, .merged_prs
        ] | @csv' "${OUTPUT_JSON}"
    } > "${OUTPUT_CSV}"

    log_info "导出成功: ${OUTPUT_CSV}"
}

# ---------------------------- 预览渲染 ----------------------------------------
render_preview() {
    log_info "Top ${PREVIEW_N} GitHub 组织概览:"
    printf "%-6s %-25s %-12s %-10s %-15s %-12s\n" "Rank" "Organization" "Score" "Stars" "Contribs" "Merged PRs" >&2
    printf "%-6s %-25s %-12s %-10s %-15s %-12s\n" "------" "-------------------------" "------------" "----------" "---------------" "------------" >&2

    jq -r --argjson n "${PREVIEW_N}" '.[:$n][] | [
        .rank, .org_name, .score, .stars, .contributors, .merged_prs
    ] | @tsv' "${OUTPUT_JSON}" | while IFS=$'\t' read -r rank org score stars contrib prs; do
        printf "%-6s %-25s %-12s %-10s %-15s %-12s\n" "${rank}" "${org}" "${score}" "${stars}" "${contrib}" "${prs}" >&2
    done
}

# ---------------------------- 主执行流 ----------------------------------------
main() {
    parse_args "$@"
    check_dependencies
    fetch_from_clickhouse
    clean_with_github_api
    render_preview
}

main "$@"