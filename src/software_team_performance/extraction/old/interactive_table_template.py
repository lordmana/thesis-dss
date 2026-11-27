"""HTML, CSS, and Vanilla JavaScript template for interactive repository table."""

import json
from typing import Any, Dict, List


def generate_interactive_html(repo_records: List[Dict[str, Any]], title: str = "Extracted GitHub Repositories Analysis") -> str:
    """Generate a self-contained interactive HTML dashboard with client-side multi-dimensional filtering.
    
    Zero external dependencies (native HTML5, CSS, and JavaScript).
    """
    records_json = json.dumps(repo_records, ensure_ascii=False)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>{title}</title>
  <style>
    :root {{
      --bg: #f8fafc;
      --surface: #ffffff;
      --border: #e2e8f0;
      --text: #0f172a;
      --text-muted: #64748b;
      --primary: #0284c7;
      --primary-hover: #0369a1;
      --primary-light: #e0f2fe;
      --badge-bg: #f1f5f9;
      --font: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      font-family: var(--font);
      background-color: var(--bg);
      color: var(--text);
      padding: 24px;
      line-height: 1.5;
    }}
    .header {{
      margin-bottom: 20px;
    }}
    .header h1 {{
      font-size: 24px;
      font-weight: 700;
      color: var(--text);
    }}
    .header p {{
      color: var(--text-muted);
      font-size: 14px;
      margin-top: 4px;
    }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      gap: 16px;
      margin-bottom: 24px;
    }}
    .kpi-card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 16px;
    }}
    .kpi-label {{
      font-size: 12px;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--text-muted);
    }}
    .kpi-value {{
      font-size: 24px;
      font-weight: 700;
      color: var(--text);
      margin-top: 4px;
    }}
    .controls {{
      display: flex;
      flex-wrap: wrap;
      gap: 12px;
      align-items: center;
      margin-bottom: 16px;
      background: var(--surface);
      padding: 14px 16px;
      border: 1px solid var(--border);
      border-radius: 8px;
    }}
    .search-box {{
      flex: 1;
      min-width: 220px;
      padding: 8px 12px;
      border: 1px solid var(--border);
      border-radius: 6px;
      font-size: 14px;
      outline: none;
    }}
    .search-box:focus {{ border-color: var(--primary); }}
    .btn {{
      padding: 8px 14px;
      font-size: 13px;
      font-weight: 600;
      border-radius: 6px;
      border: 1px solid var(--border);
      background: var(--surface);
      cursor: pointer;
      color: var(--text);
      transition: all 0.15s ease;
    }}
    .btn:hover {{ background: #f1f5f9; }}
    .btn-primary {{
      background: var(--primary);
      color: #fff;
      border-color: var(--primary);
    }}
    .btn-primary:hover {{ background: var(--primary-hover); }}
    .btn.active {{
      background: var(--primary-light);
      border-color: var(--primary);
      color: var(--primary-hover);
    }}
    .filter-tags {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      align-items: center;
      margin-bottom: 16px;
      min-height: 24px;
    }}
    .tag {{
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 4px 10px;
      background: var(--primary-light);
      color: var(--primary-hover);
      border-radius: 12px;
      font-size: 12px;
      font-weight: 500;
    }}
    .tag-remove {{
      cursor: pointer;
      font-weight: bold;
    }}
    .clear-all-link {{
      color: var(--primary);
      font-size: 12px;
      cursor: pointer;
      text-decoration: underline;
      margin-left: 8px;
    }}
    .table-container {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 8px;
      overflow-x: auto;
      box-shadow: 0 1px 3px rgba(0,0,0,0.03);
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
      text-align: left;
    }}
    th {{
      position: sticky;
      top: 0;
      background: #f8fafc;
      border-bottom: 2px solid var(--border);
      padding: 10px 14px;
      font-weight: 600;
      white-space: nowrap;
      user-select: none;
    }}
    th .th-content {{
      display: inline-flex;
      align-items: center;
      gap: 6px;
      cursor: pointer;
    }}
    .filter-btn {{
      padding: 2px 6px;
      font-size: 11px;
      border-radius: 4px;
      border: 1px solid var(--border);
      background: #fff;
      cursor: pointer;
      color: var(--text-muted);
    }}
    .filter-btn.active {{
      background: var(--primary);
      color: #fff;
      border-color: var(--primary);
    }}
    td {{
      padding: 10px 14px;
      border-bottom: 1px solid var(--border);
      white-space: nowrap;
    }}
    tr:hover td {{
      background-color: #f8fafc;
    }}
    .badge {{
      display: inline-block;
      padding: 2px 8px;
      font-size: 11px;
      font-weight: 500;
      border-radius: 4px;
      background: var(--badge-bg);
      color: var(--text);
    }}
    .badge-primary {{ background: var(--primary-light); color: var(--primary-hover); }}
    .badge-success {{ background: #dcfce7; color: #15803d; }}
    .badge-warning {{ background: #fef3c7; color: #b45309; }}
    .pagination {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      padding: 14px 16px;
      background: var(--surface);
      border-top: 1px solid var(--border);
      font-size: 13px;
      color: var(--text-muted);
    }}
    .dropdown-overlay {{
      position: fixed;
      top: 0; left: 0; right: 0; bottom: 0;
      z-index: 99;
      display: none;
    }}
    .filter-dropdown {{
      position: absolute;
      background: #ffffff;
      border: 1px solid var(--border);
      border-radius: 8px;
      box-shadow: 0 10px 25px rgba(0,0,0,0.12);
      padding: 12px;
      z-index: 100;
      max-height: 320px;
      width: 250px;
      overflow-y: auto;
      display: none;
      font-size: 12px;
    }}
    .dropdown-header {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 8px;
      padding-bottom: 6px;
      border-bottom: 1px solid var(--border);
      font-weight: 600;
    }}
    .dropdown-item {{
      display: flex;
      align-items: center;
      gap: 8px;
      padding: 4px 0;
      cursor: pointer;
    }}
    .dropdown-item:hover {{ color: var(--primary); }}
    .dropdown-actions {{
      display: flex;
      justify-content: space-between;
      margin-top: 8px;
      padding-top: 6px;
      border-top: 1px solid var(--border);
    }}
  </style>
</head>
<body>
  <div class="header">
    <h1>{title}</h1>
    <p>Multi-dimensional classification & interactive filtering across 100 organizations and 444 extracted repositories</p>
  </div>

  <div class="kpi-grid">
    <div class="kpi-card">
      <div class="kpi-label">Filtered Repositories</div>
      <div class="kpi-value" id="kpiRepos">0</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Enterprises / Orgs</div>
      <div class="kpi-value" id="kpiEnterprises">0</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Total Events</div>
      <div class="kpi-value" id="kpiEvents">0</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Human Contributors</div>
      <div class="kpi-value" id="kpiHumans">0</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Total Stars</div>
      <div class="kpi-value" id="kpiStars">0</div>
    </div>
  </div>

  <div class="controls">
    <input type="text" id="searchInput" class="search-box" placeholder="Search repository, enterprise, language, or topic..." />
    <button class="btn btn-primary" id="btnDetailView">Repository Detail View</button>
    <button class="btn" id="btnGroupView">Enterprise Summary View</button>
    <button class="btn" id="btnExportCsv">Export Filtered CSV</button>
    <button class="btn" id="btnResetFilters">Reset Filters</button>
  </div>

  <div class="filter-tags" id="activeFilterTags"></div>

  <div class="dropdown-overlay" id="dropdownOverlay"></div>
  <div class="filter-dropdown" id="filterDropdown"></div>

  <div class="table-container">
    <table id="dataTable">
      <thead id="tableHead"></thead>
      <tbody id="tableBody"></tbody>
    </table>
    <div class="pagination">
      <div id="pageInfo">Showing 0-0 of 0</div>
      <div style="display:flex; gap:8px; align-items:center;">
        <label>Per page:
          <select id="pageSizeSelect" style="padding:4px; border:1px solid var(--border); border-radius:4px;">
            <option value="25">25</option>
            <option value="50">50</option>
            <option value="100">100</option>
            <option value="all">All</option>
          </select>
        </label>
        <button class="btn" id="btnPrevPage">Prev</button>
        <button class="btn" id="btnNextPage">Next</button>
      </div>
    </div>
  </div>

  <script>
    const RAW_DATA = {records_json};
    let activeView = 'detail'; // 'detail' or 'group'
    let currentFilteredData = [...RAW_DATA];
    let activeFilters = {{}}; // colKey -> Set of allowed values
    let searchQuery = '';
    let sortColumn = 'total_events';
    let sortDirection = 'desc';
    let currentPage = 1;
    let pageSize = 25;

    const DETAIL_COLUMNS = [
      {{ key: 'repo_name', label: 'Repository', sortable: true, filterable: false }},
      {{ key: 'enterprise', label: 'Enterprise', sortable: true, filterable: true }},
      {{ key: 'continent', label: 'Continent', sortable: true, filterable: true }},
      {{ key: 'country', label: 'Country', sortable: true, filterable: true }},
      {{ key: 'org_category', label: 'Category', sortable: true, filterable: true }},
      {{ key: 'language', label: 'Language', sortable: true, filterable: true }},
      {{ key: 'contributor_tier', label: 'Contributor Tier', sortable: true, filterable: true }},
      {{ key: 'time_coverage', label: 'Time Coverage', sortable: true, filterable: true }},
      {{ key: 'continuity_tier', label: 'Continuity Tier', sortable: true, filterable: true }},
      {{ key: 'total_events', label: 'Total Events', sortable: true, filterable: true, numeric: true }},
      {{ key: 'contributors_human', label: 'Human Devs', sortable: true, filterable: false, numeric: true }},
      {{ key: 'stars', label: 'Stars', sortable: true, filterable: true, numeric: true }},
      {{ key: 'pull_requests', label: 'PRs', sortable: true, filterable: false, numeric: true }},
      {{ key: 'reviews_per_pr', label: 'Reviews / PR', sortable: true, filterable: false, numeric: true }},
    ];

    const GROUP_COLUMNS = [
      {{ key: 'enterprise', label: 'Enterprise / Entity', sortable: true, filterable: true }},
      {{ key: 'continent', label: 'Continent', sortable: true, filterable: true }},
      {{ key: 'country', label: 'Country', sortable: true, filterable: true }},
      {{ key: 'org_category', label: 'Category', sortable: true, filterable: true }},
      {{ key: 'repo_count', label: 'Repos Extracted', sortable: true, filterable: false, numeric: true }},
      {{ key: 'total_events', label: 'Aggregate Events', sortable: true, filterable: false, numeric: true }},
      {{ key: 'contributors_human', label: 'Total Human Devs', sortable: true, filterable: false, numeric: true }},
      {{ key: 'stars', label: 'Total Stars', sortable: true, filterable: false, numeric: true }},
      {{ key: 'top_languages', label: 'Primary Languages', sortable: false, filterable: false }},
    ];

    function formatNumber(num) {{
      if (num === null || num === undefined) return '0';
      return Number(num).toLocaleString();
    }}

    function aggregateGroupData(data) {{
      const groups = {{}};
      data.forEach(r => {{
        const key = r.enterprise || r.org_name;
        if (!groups[key]) {{
          groups[key] = {{
            enterprise: key,
            continent: r.continent,
            country: r.country,
            org_category: r.org_category,
            repo_count: 0,
            total_events: 0,
            contributors_human: 0,
            stars: 0,
            languages: new Set(),
          }};
        }}
        groups[key].repo_count += 1;
        groups[key].total_events += (r.total_events || 0);
        groups[key].contributors_human += (r.contributors_human || 0);
        groups[key].stars += (r.stars || 0);
        if (r.language) groups[key].languages.add(r.language);
      }});

      return Object.values(groups).map(g => ({{
        ...g,
        top_languages: Array.from(g.languages).slice(0, 3).join(', ') || 'N/A'
      }}));
    }}

    function applyFilters() {{
      const q = searchQuery.toLowerCase().trim();
      currentFilteredData = RAW_DATA.filter(row => {{
        if (q) {{
          const match = (
            (row.repo_name && row.repo_name.toLowerCase().includes(q)) ||
            (row.enterprise && row.enterprise.toLowerCase().includes(q)) ||
            (row.language && row.language.toLowerCase().includes(q)) ||
            (row.topics && row.topics.toLowerCase().includes(q))
          );
          if (!match) return false;
        }}
        for (const [col, allowedSet] of Object.entries(activeFilters)) {{
          if (allowedSet.size > 0 && !allowedSet.has(String(row[col]))) {{
            return false;
          }}
        }}
        return true;
      }});

      currentPage = 1;
      updateKPIs();
      renderActiveFilterTags();
      renderTable();
    }}

    function updateKPIs() {{
      document.getElementById('kpiRepos').textContent = formatNumber(currentFilteredData.length);
      const enterprises = new Set(currentFilteredData.map(r => r.enterprise || r.org_name));
      document.getElementById('kpiEnterprises').textContent = formatNumber(enterprises.size);
      const totalEvts = currentFilteredData.reduce((acc, r) => acc + (r.total_events || 0), 0);
      document.getElementById('kpiEvents').textContent = formatNumber(totalEvts);
      const totalHumans = currentFilteredData.reduce((acc, r) => acc + (r.contributors_human || 0), 0);
      document.getElementById('kpiHumans').textContent = formatNumber(totalHumans);
      const totalStars = currentFilteredData.reduce((acc, r) => acc + (r.stars || 0), 0);
      document.getElementById('kpiStars').textContent = formatNumber(totalStars);
    }}

    function renderActiveFilterTags() {{
      const container = document.getElementById('activeFilterTags');
      container.innerHTML = '';
      let count = 0;
      for (const [col, values] of Object.entries(activeFilters)) {{
        values.forEach(val => {{
          count++;
          const tag = document.createElement('span');
          tag.className = 'tag';
          tag.innerHTML = `<span>${{col}}: ${{val}}</span> <span class="tag-remove">&times;</span>`;
          tag.querySelector('.tag-remove').onclick = () => {{
            activeFilters[col].delete(val);
            if (activeFilters[col].size === 0) delete activeFilters[col];
            applyFilters();
          }};
          container.appendChild(tag);
        }});
      }}
      if (count > 0) {{
        const clearBtn = document.createElement('span');
        clearBtn.className = 'clear-all-link';
        clearBtn.textContent = 'Clear All Filters';
        clearBtn.onclick = () => {{
          activeFilters = {{}};
          applyFilters();
        }};
        container.appendChild(clearBtn);
      }}
    }}

    function renderTable() {{
      const cols = activeView === 'detail' ? DETAIL_COLUMNS : GROUP_COLUMNS;
      let displayRows = activeView === 'detail' ? [...currentFilteredData] : aggregateGroupData(currentFilteredData);

      // Sort
      if (sortColumn) {{
        displayRows.sort((a, b) => {{
          let valA = a[sortColumn];
          let valB = b[sortColumn];
          if (valA === undefined || valA === null) valA = '';
          if (valB === undefined || valB === null) valB = '';
          if (typeof valA === 'number' && typeof valB === 'number') {{
            return sortDirection === 'asc' ? valA - valB : valB - valA;
          }}
          return sortDirection === 'asc' ? String(valA).localeCompare(String(valB)) : String(valB).localeCompare(String(valA));
        }});
      }}

      // Table Header
      const thead = document.getElementById('tableHead');
      thead.innerHTML = '';
      const headerTr = document.createElement('tr');
      cols.forEach(col => {{
        const th = document.createElement('th');
        const content = document.createElement('div');
        content.className = 'th-content';
        let sortIndicator = '';
        if (sortColumn === col.key) {{
          sortIndicator = sortDirection === 'asc' ? ' &uarr;' : ' &darr;';
        }}
        content.innerHTML = `<span>${{col.label}}${{sortIndicator}}</span>`;
        if (col.sortable) {{
          content.onclick = () => {{
            if (sortColumn === col.key) {{
              sortDirection = sortDirection === 'asc' ? 'desc' : 'asc';
            }} else {{
              sortColumn = col.key;
              sortDirection = col.numeric ? 'desc' : 'asc';
            }}
            renderTable();
          }};
        }}
        th.appendChild(content);

        if (col.filterable) {{
          const filterBtn = document.createElement('button');
          filterBtn.className = 'filter-btn' + (activeFilters[col.key]?.size ? ' active' : '');
          filterBtn.innerHTML = '&#9660;';
          filterBtn.title = `Filter by ${{col.label}}`;
          filterBtn.onclick = (e) => {{
            e.stopPropagation();
            openFilterDropdown(col.key, col.label, filterBtn);
          }};
          th.appendChild(filterBtn);
        }}
        headerTr.appendChild(th);
      }});
      thead.appendChild(headerTr);

      // Pagination
      const totalRows = displayRows.length;
      let pSize = pageSize === 'all' ? totalRows : parseInt(pageSize, 10);
      if (pSize <= 0) pSize = totalRows || 1;
      const totalPages = Math.ceil(totalRows / pSize) || 1;
      if (currentPage > totalPages) currentPage = totalPages;
      const startIdx = (currentPage - 1) * pSize;
      const endIdx = Math.min(startIdx + pSize, totalRows);
      const pageRows = displayRows.slice(startIdx, endIdx);

      // Table Body
      const tbody = document.getElementById('tableBody');
      tbody.innerHTML = '';
      pageRows.forEach(row => {{
        const tr = document.createElement('tr');
        cols.forEach(col => {{
          const td = document.createElement('td');
          const val = row[col.key];
          if (col.numeric) {{
            td.textContent = formatNumber(val);
          }} else if (col.key === 'repo_name') {{
            td.innerHTML = `<strong>${{val}}</strong>`;
          }} else if (col.key === 'contributor_tier' || col.key === 'time_coverage' || col.key === 'continuity_tier') {{
            td.innerHTML = `<span class="badge badge-primary">${{val || 'N/A'}}</span>`;
          }} else if (col.key === 'org_category') {{
            td.innerHTML = `<span class="badge badge-success">${{val || 'N/A'}}</span>`;
          }} else {{
            td.textContent = val !== undefined && val !== null ? val : 'N/A';
          }}
          tr.appendChild(td);
        }});
        tbody.appendChild(tr);
      }});

      // Pagination Controls
      document.getElementById('pageInfo').textContent = `Showing ${{totalRows ? startIdx + 1 : 0}}-${{endIdx}} of ${{totalRows}} entries`;
      document.getElementById('btnPrevPage').disabled = currentPage <= 1;
      document.getElementById('btnNextPage').disabled = currentPage >= totalPages;
    }}

    function openFilterDropdown(colKey, colLabel, btnEl) {{
      const dropdown = document.getElementById('filterDropdown');
      const overlay = document.getElementById('dropdownOverlay');
      
      const distinctCounts = {{}};
      RAW_DATA.forEach(r => {{
        const v = String(r[colKey] || 'N/A');
        distinctCounts[v] = (distinctCounts[v] || 0) + 1;
      }});

      const sortedVals = Object.keys(distinctCounts).sort();
      const selectedSet = activeFilters[colKey] || new Set();

      let itemsHtml = sortedVals.map(val => {{
        const checked = selectedSet.has(val) ? 'checked' : '';
        return `
          <label class="dropdown-item">
            <input type="checkbox" value="${{val}}" ${{checked}} />
            <span>${{val}} (${{distinctCounts[val]}})</span>
          </label>
        `;
      }}).join('');

      dropdown.innerHTML = `
        <div class="dropdown-header">
          <span>Filter: ${{colLabel}}</span>
          <span style="cursor:pointer;" onclick="closeFilterDropdown()">&times;</span>
        </div>
        <div style="max-height: 200px; overflow-y: auto;">
          ${{itemsHtml}}
        </div>
        <div class="dropdown-actions">
          <button class="btn" style="padding:2px 8px; font-size:11px;" id="btnSelectAll">All</button>
          <button class="btn" style="padding:2px 8px; font-size:11px;" id="btnClearCol">Clear</button>
          <button class="btn btn-primary" style="padding:2px 8px; font-size:11px;" id="btnApplyCol">Apply</button>
        </div>
      `;

      dropdown.querySelector('#btnSelectAll').onclick = () => {{
        dropdown.querySelectorAll('input[type="checkbox"]').forEach(cb => cb.checked = true);
      }};
      dropdown.querySelector('#btnClearCol').onclick = () => {{
        dropdown.querySelectorAll('input[type="checkbox"]').forEach(cb => cb.checked = false);
      }};
      dropdown.querySelector('#btnApplyCol').onclick = () => {{
        const selected = new Set();
        dropdown.querySelectorAll('input[type="checkbox"]:checked').forEach(cb => selected.add(cb.value));
        if (selected.size === 0 || selected.size === sortedVals.length) {{
          delete activeFilters[colKey];
        }} else {{
          activeFilters[colKey] = selected;
        }}
        closeFilterDropdown();
        applyFilters();
      }};

      const rect = btnEl.getBoundingClientRect();
      dropdown.style.top = `${{rect.bottom + window.scrollY + 4}}px`;
      dropdown.style.left = `${{Math.min(rect.left + window.scrollX, window.innerWidth - 270)}}px`;
      dropdown.style.display = 'block';
      overlay.style.display = 'block';
    }}

    function closeFilterDropdown() {{
      document.getElementById('filterDropdown').style.display = 'none';
      document.getElementById('dropdownOverlay').style.display = 'none';
    }}

    // Event listeners
    document.getElementById('dropdownOverlay').onclick = closeFilterDropdown;
    document.getElementById('searchInput').addEventListener('input', (e) => {{
      searchQuery = e.target.value;
      applyFilters();
    }});
    document.getElementById('btnDetailView').onclick = () => {{
      activeView = 'detail';
      document.getElementById('btnDetailView').className = 'btn btn-primary';
      document.getElementById('btnGroupView').className = 'btn';
      renderTable();
    }};
    document.getElementById('btnGroupView').onclick = () => {{
      activeView = 'group';
      document.getElementById('btnGroupView').className = 'btn btn-primary';
      document.getElementById('btnDetailView').className = 'btn';
      renderTable();
    }};
    document.getElementById('btnResetFilters').onclick = () => {{
      activeFilters = {{}};
      searchQuery = '';
      document.getElementById('searchInput').value = '';
      applyFilters();
    }};
    document.getElementById('pageSizeSelect').onchange = (e) => {{
      pageSize = e.target.value;
      currentPage = 1;
      renderTable();
    }};
    document.getElementById('btnPrevPage').onclick = () => {{
      if (currentPage > 1) {{
        currentPage--;
        renderTable();
      }}
    }};
    document.getElementById('btnNextPage').onclick = () => {{
      currentPage++;
      renderTable();
    }};

    document.getElementById('btnExportCsv').onclick = () => {{
      const cols = activeView === 'detail' ? DETAIL_COLUMNS : GROUP_COLUMNS;
      const rows = activeView === 'detail' ? currentFilteredData : aggregateGroupData(currentFilteredData);
      const csvHeader = cols.map(c => `"${{c.label}}"`).join(',');
      const csvRows = rows.map(r => cols.map(c => {{
        let v = r[c.key];
        if (v === null || v === undefined) v = '';
        return `"${{String(v).replace(/"/g, '""')}}"`;
      }}).join(','));
      const csvContent = 'data:text/csv;charset=utf-8,' + encodeURIComponent([csvHeader, ...csvRows].join('\\n'));
      const link = document.createElement('a');
      link.setAttribute('href', csvContent);
      link.setAttribute('download', `extracted_repos_${{activeView}}_${{Date.now()}}.csv`);
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);
    }};

    // Initial render
    applyFilters();
  </script>
</body>
</html>"""
