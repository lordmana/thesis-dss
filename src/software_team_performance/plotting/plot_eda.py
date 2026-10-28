import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import scipy.stats as stats
import numpy as np

from sklearn.preprocessing import PowerTransformer
from pandas import DataFrame
from typing import List, Optional

def plot_multi_line_chart(df: DataFrame, xname: str, yname: list, length: int=10, width: int=6) -> None:
    _, ax = plt.subplots(figsize=(length, width), dpi=300)
    
    for name in yname:
        ax.plot(df[xname], df[name], label=name)
    
    ax.legend()     
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    
    plt.tight_layout()
    plt.show()

def plot_multi_shapiro_histogram_graph(df: DataFrame, col_list: Optional[List[str]] = None, col_range: Optional[int] = 0) -> None:
    if col_list is not None:
        target_cols = [c for c in col_list if c in df.columns]
    else:
        numeric_cols = df.select_dtypes(include="number").columns.tolist()
        if col_range > 0:
            target_cols = numeric_cols[:col_range]
        else: 
            target_cols = numeric_cols
        
    num_cols = len(target_cols)
    
    if num_cols == 0:
        raise ValueError("未找到可供绘制的有效数值列。")
    
    pt = PowerTransformer(method="yeo-johnson")
    
    # 2. squeeze=False 确保 axes 始终为 2D 数组 (shape: [num_cols, 2])
    _, axes = plt.subplots(
        num_cols, 2, figsize=(12, 3.5 * num_cols), dpi=300, squeeze=False
    )
    for i, col_name in enumerate(target_cols):
        # 提取 Series 并清除 NaN
        series_data = df[col_name].dropna()
        if len(series_data) < 3:
            continue  # Shapiro 检验要求样本量 >= 3
        
        series_data = pt.fit_transform(series_data.values.reshape(-1, 1)).flatten()
        
        # Shapiro-Wilk 检验
        _, p_value = stats.shapiro(series_data)
        # ----------------- 直方图与正态拟合 -----------------
        ax_hist = axes[i, 0]
        _, bins, _ = ax_hist.hist(series_data, bins=20, density=True, alpha=0.6, color="steelblue")
        
        mean_val = series_data.mean()
        std_val = series_data.std()
        x_grid = np.linspace(bins[0], bins[-1], 100)
        pdf = stats.norm.pdf(x_grid, mean_val, std_val)
        ax_hist.plot(
            x_grid, 
            pdf, 
            color="darkred", 
            linewidth=1.8, 
            label=f"Fitted Norm\n(mean={mean_val:.2f}, std={std_val:.2f})"
        )
        ax_hist.set_title(f"{col_name} - Histogram & Fit (p-value: {p_value:.4e})")
        ax_hist.set_xlabel("Value")
        ax_hist.set_ylabel("Density")
        ax_hist.legend()
        # ----------------- Normal Q-Q 图 -----------------
        ax_qq = axes[i, 1]
        stats.probplot(series_data, dist="norm", plot=ax_qq)
        
        # 美化 Q-Q 图图元
        lines = ax_qq.get_lines()
        lines[0].set_markerfacecolor("steelblue")
        lines[0].set_markeredgecolor("none")
        lines[0].set_markersize(5.0)
        lines[1].set_color("red")
        
        ax_qq.set_title(f"{col_name} - Normal Q-Q Plot")
        
    plt.tight_layout()
    plt.show()


from software_team_performance.extraction.data_extraction import (
    render_interactive_repo_table,
    summarize_extracted_repositories,
)

__all__ = [
    "plot_multi_line_chart",
    "plot_multi_shapiro_histogram_graph",
    "render_interactive_repo_table",
    "summarize_extracted_repositories",
]



