#!/usr/bin/env bash
# ==============================================================================
# Script Name: fetch_top_orgs.sh
# Description: Two-Stage Fetcher for GitHub Organizations
#   Stage 1: Pre-aggregated top active owners via ClickHouse OLAP
#   Stage 2: Exact Entity Type Verification via GitHub REST API
# ==============================================================================

set -euo pipefail

# ---------------------------- 目录解析 ----------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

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
  KNOWN_ORGS_FILE   已知组织缓存文件路径 (可选，避免匿名 API 限流)
  
  START_DATE        统计时间窗口起点 (默认: 2020-01-01 00:00:00)
  END_DATE          统计时间窗口终点 (默认: 2025-12-31 23:59:59)
  MIN_REPO_PRS      单仓库窗口期内最少 PR 事件数 (默认: 100)
  FULL_SPAN_YEARS   完整跨度覆盖年份数 (默认: 6)
  OUTPUT_CSV        产物 CSV 文件路径 (默认: scripts/top_${TOP_N}_github_orgs.csv)
  OUTPUT_JSON       产物 JSON 文件路径 (默认: scripts/top_${TOP_N}_github_orgs.json)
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
KNOWN_ORGS_FILE="${KNOWN_ORGS_FILE:-}"

START_DATE="${START_DATE:-2020-01-01 00:00:00}"
END_DATE="${END_DATE:-2025-12-31 23:59:59}"
MIN_REPO_PRS="${MIN_REPO_PRS:-100}"
FULL_SPAN_YEARS="${FULL_SPAN_YEARS:-6}"

CH_ENDPOINT="${CH_ENDPOINT:-https://play.clickhouse.com}"
CH_USER="${CH_USER:-play}"
CH_PASSWORD="${CH_PASSWORD:-}"
CH_TIMEOUT_CLIENT="${CH_TIMEOUT:-120}"

OUTPUT_CSV="${OUTPUT_CSV:-${SCRIPT_DIR}/top_${TOP_N}_github_orgs.csv}"
OUTPUT_JSON="${OUTPUT_JSON:-${SCRIPT_DIR}/top_${TOP_N}_github_orgs.json}"

# 临时文件句柄
TMP_CH_BODY=""
TMP_VALID_ORGS=""
TMP_KNOWN_ORGS=""
cleanup() {
    [[ -n "${TMP_CH_BODY}" && -f "${TMP_CH_BODY}" ]] && rm -f "${TMP_CH_BODY}"
    [[ -n "${TMP_VALID_ORGS}" && -f "${TMP_VALID_ORGS}" ]] && rm -f "${TMP_VALID_ORGS}"
    [[ -n "${TMP_KNOWN_ORGS}" && -f "${TMP_KNOWN_ORGS}" ]] && rm -f "${TMP_KNOWN_ORGS}"
}
trap cleanup EXIT INT TERM

# ---------------------------- 日志辅助函数 ------------------------------------
log_info() { printf "[INFO] %s\n" "$*" >&2; }
log_warn() { printf "\033[33m[WARN] %s\033[0m\n" "$*" >&2; }
log_error() { printf "\033[31m[ERROR] %s\033[0m\n" "$*" >&2; }

# ---------------------------- 依赖检查 ----------------------------------------
check_dependencies() {
    for cmd in curl jq tr sed grep; do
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
WITH repo_stats AS (
    SELECT
        repo_name,
        splitByChar('/', repo_name)[1] AS org_name,
        dateDiff('day', min(created_at), max(created_at)) AS span_days,
        uniqExact(toYear(created_at)) AS active_years,
        uniqExact(toYYYYMM(created_at)) AS active_months,
        count() AS pr_events
    FROM github_events
    WHERE event_type = 'PullRequestEvent'
      AND created_at >= '${START_DATE}'
      AND created_at <= '${END_DATE}'
      AND repo_name != ''
    GROUP BY repo_name
    HAVING pr_events >= ${MIN_REPO_PRS}
)
SELECT
    org_name,
    countIf(active_years >= ${FULL_SPAN_YEARS}) AS full_span_repos,
    count() AS qualifying_repos,
    round(avg(span_days), 1) AS avg_span_days,
    max(span_days) AS max_span_days,
    round(avg(active_months), 1) AS avg_active_months
FROM repo_stats
GROUP BY org_name
HAVING qualifying_repos > 0
ORDER BY full_span_repos DESC, qualifying_repos DESC, avg_span_days DESC
LIMIT ${limit}
FORMAT JSONEachRow
EOF
)

    log_info "【阶段一】从 ClickHouse 提取 Top ${limit} 候选对象 (乘数: ${FETCH_MULTIPLIER}x)..."
    
    local auth_header=("-u" "${CH_USER}:${CH_PASSWORD}")
    TMP_CH_BODY=$(mktemp)
    local http_code curl_exit=0

    local endpoint_url="${CH_ENDPOINT}/"
    if [[ "${endpoint_url}" != *\?* ]]; then
        endpoint_url="${endpoint_url}?user=${CH_USER}"
    else
        endpoint_url="${endpoint_url}&user=${CH_USER}"
    fi

    http_code=$(curl -sS -L --post302 -w "%{http_code}" -o "${TMP_CH_BODY}" \
        --max-time "${CH_TIMEOUT_CLIENT}" \
        --retry 3 --retry-delay 2 --retry-connrefused \
        "${auth_header[@]}" \
        --data-binary "${query}" \
        "${endpoint_url}") || curl_exit=$?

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
        log_warn "未配置 GITHUB_TOKEN！将使用匿名配额 (60次/小时)，超限后将触发自动降级保护。"
    fi

    # 初始化已知组织白名单缓存
    TMP_KNOWN_ORGS=$(mktemp)
    if [[ -n "${KNOWN_ORGS_FILE}" && -f "${KNOWN_ORGS_FILE}" ]]; then
        if jq -e . "${KNOWN_ORGS_FILE}" >/dev/null 2>&1; then
            jq -r '.[].org_name // empty' "${KNOWN_ORGS_FILE}" 2>/dev/null >> "${TMP_KNOWN_ORGS}" || true
        else
            cat "${KNOWN_ORGS_FILE}" >> "${TMP_KNOWN_ORGS}"
        fi
    elif [[ -f "${SCRIPT_DIR}/top_100_github_orgs.json" ]]; then
        jq -r '.[].org_name // empty' "${SCRIPT_DIR}/top_100_github_orgs.json" 2>/dev/null >> "${TMP_KNOWN_ORGS}" || true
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
        
        local owner_type=""

        # 优先使用已知白名单，跳过 API 消耗
        if grep -F -x -i -q "${org_name}" "${TMP_KNOWN_ORGS}" 2>/dev/null; then
            owner_type="Organization"
        else
            # 调用 GitHub API 查询 Type
            local api_res api_http_code
            api_res=$(curl -sS -w "\n%{http_code}" --max-time 10 "${gh_headers[@]}" "https://api.github.com/users/${org_name}")
            api_http_code=$(echo "${api_res}" | tail -n1)
            local api_body
            api_body=$(echo "${api_res}" | sed '$d')

            # 核心防线：Rate Limit 处理与降级
            if [[ "${api_http_code}" == "403" || "${api_http_code}" == "429" ]] && echo "${api_body}" | grep -q -i "rate limit"; then
                log_warn "GitHub API 速率限制 (HTTP ${api_http_code})，启动网页实体降级校验: ${org_name}"
                local web_code
                web_code=$(curl -s -L -o /dev/null -w "%{http_code}" --max-time 10 --retry 2 "https://github.com/orgs/${org_name}")
                if [[ "${web_code}" == "200" ]]; then
                    owner_type="Organization"
                elif [[ "${web_code}" == "404" ]]; then
                    owner_type="User"
                else
                    log_error "GitHub API 超限且降级校验异常 (HTTP ${web_code})。当前进度: 已收集 ${valid_count}/${TOP_N}。"
                    log_error "解决方案: 请申请并 export GITHUB_TOKEN='your_token' 后重试。"
                    exit 5
                fi
            else
                owner_type=$(echo "${api_body}" | jq -r '.type // empty')
            fi
        fi

        if [[ "${owner_type}" == "Organization" ]]; then
            ((valid_count++))
            echo "${org_name}" >> "${TMP_KNOWN_ORGS}"
            # 重新打上准确的连续 Rank 排名
            echo "$row" | jq -c ". + {rank: ${valid_count}}" >> "${TMP_VALID_ORGS}"
            printf "\r[INFO] 验证进度: 组织 [%d/%d] | 候选扫描: %d ... " "${valid_count}" "${TOP_N}" "${process_count}" >&2
        elif [[ "${owner_type}" == "User" ]]; then
            # 个人开发者，静默丢弃
            continue
        else
            log_warn "\n[WARN] 跳过异常实体或查询失败: ${org_name}"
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
        echo "rank,org_name,full_span_repos,qualifying_repos,avg_span_days,max_span_days,avg_active_months"
        jq -r '.[] | [
            .rank, .org_name, .full_span_repos, .qualifying_repos, .avg_span_days, .max_span_days, .avg_active_months
        ] | @csv' "${OUTPUT_JSON}"
    } > "${OUTPUT_CSV}"

    log_info "导出成功: ${OUTPUT_CSV}"
}

# ---------------------------- 预览渲染 ----------------------------------------
render_preview() {
    log_info "Top ${PREVIEW_N} GitHub 组织概览:"
    printf "%-6s %-25s %-14s %-12s %-12s %-12s %-10s\n" "Rank" "Organization" "FullSpanRepos" "QualRepos" "AvgSpanDays" "MaxSpanDays" "AvgMonths" >&2
    printf "%-6s %-25s %-14s %-12s %-12s %-12s %-10s\n" "------" "-------------------------" "--------------" "------------" "------------" "------------" "----------" >&2

    jq -r --argjson n "${PREVIEW_N}" '.[:$n][] | [
        .rank, .org_name, .full_span_repos, .qualifying_repos, .avg_span_days, .max_span_days, .avg_active_months
    ] | @tsv' "${OUTPUT_JSON}" | while IFS=$'\t' read -r rank org full_span qual avg_span max_span avg_months; do
        printf "%-6s %-25s %-14s %-12s %-12s %-12s %-10s\n" "${rank}" "${org}" "${full_span}" "${qual}" "${avg_span}" "${max_span}" "${avg_months}" >&2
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
