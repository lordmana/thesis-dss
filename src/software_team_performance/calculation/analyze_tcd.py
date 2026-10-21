"""
Topological Coordination Dynamics (TCD) Analytical Pipeline.
Contains numerical functions for Phases 1 through 5.
"""

from typing import Dict, List, Optional, Tuple
import networkx as nx
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist


# ============================================================================
# Phase 1: Spatiotemporal & State-Space Reconstruction
# ============================================================================

def sliding_window_aggregation(
    df: pd.DataFrame,
    time_col: str,
    feature_cols: List[str],
    window_size: str = "7D",
    step_size: str = "1D",
    agg_func: str = "mean"
) -> pd.DataFrame:
    """
    Aggregates point-in-time metrics into dynamic state vectors via sliding windows.
    
    Parameters:
        df: Input panel dataset.
        time_col: Column name containing datetime stamps.
        feature_cols: Numeric columns representing coordination dimensions.
        window_size: Rolling window width (pandas offset string).
        step_size: Step increment between window evaluations.
        agg_func: Aggregation metric ('mean', 'median', 'sum').
    
    Returns:
        pd.DataFrame: Time-indexed trajectory matrix X(t) in R^{T x D}.
    """
    data = df.copy()
    data[time_col] = pd.to_datetime(data[time_col])
    data = data.sort_values(by=time_col).set_index(time_col)

    rolled = data[feature_cols].rolling(window=window_size)
    if agg_func == "median":
        aggregated = rolled.median()
    elif agg_func == "sum":
        aggregated = rolled.sum()
    else:
        aggregated = rolled.mean()

    # Resample at step_size to enforce uniform temporal stepping
    trajectory_df = aggregated.resample(step_size).last().dropna()
    return trajectory_df


def takens_delay_embedding(
    series: np.ndarray,
    delay: int,
    dimension: int
) -> np.ndarray:
    """
    Reconstructs phase space via Takens' Delay Embedding Theorem.
    Y(t) = [s(t), s(t + tau), ..., s(t + (m-1)*tau)]
    
    Parameters:
        series: 1D univariate time-series array of shape (N,).
        delay: Embedding delay tau (steps).
        dimension: Embedding dimension m.
    
    Returns:
        np.ndarray: Embedded trajectory matrix of shape (N - (dimension - 1) * delay, dimension).
    """
    n = len(series)
    max_idx = n - (dimension - 1) * delay
    if max_idx <= 0:
        raise ValueError("Series length is too short for chosen delay and dimension.")

    embedded = np.empty((max_idx, dimension), dtype=series.dtype)
    for dim in range(dimension):
        start = dim * delay
        end = start + max_idx
        embedded[:, dim] = series[start:end]

    return embedded


# ============================================================================
# Phase 2: Topological Data Analysis (TDA) via Persistent Homology
# ============================================================================

def compute_persistent_homology(
    point_cloud: np.ndarray,
    max_dim: int = 1
) -> Dict[str, np.ndarray]:
    """
    Computes Vietoris-Rips persistent homology across dimensions 0 to max_dim.
    [Pending Verification: Requires ripser package installed]
    
    Parameters:
        point_cloud: Array of shape (N, D) representing coordinates in state space.
        max_dim: Maximum homology dimension (0 for components, 1 for loops, 2 for voids).
        
    Returns:
        Dict[str, np.ndarray]: Mapping from 'H0', 'H1', etc. to persistence diagrams (birth, death).
    """
    from ripser import ripser

    results = ripser(point_cloud, maxdim=max_dim)
    diagrams = {f"H{dim}": results["dgms"][dim] for dim in range(max_dim + 1)}
    return diagrams


def persistent_entropy(diagram: np.ndarray) -> float:
    """
    Calculates the persistent entropy of a persistence diagram.
    Quantifies diversity and structural complexity of topological lifetimes.
    
    E = -sum(p_i * log2(p_i)), where p_i = l_i / sum(l_j) and l_i = death_i - birth_i.
    """
    if len(diagram) == 0:
        return 0.0

    # Filter out infinite persistence features
    finite_mask = np.isfinite(diagram[:, 1])
    finite_dgm = diagram[finite_mask]
    if len(finite_dgm) == 0:
        return 0.0

    lifetimes = finite_dgm[:, 1] - finite_dgm[:, 0]
    lifetimes = lifetimes[lifetimes > 0]
    total_life = np.sum(lifetimes)

    if total_life == 0:
        return 0.0

    probs = lifetimes / total_life
    entropy = -np.sum(probs * np.log2(probs + 1e-15))
    return float(entropy)


def topological_velocity(
    diagram_t: np.ndarray,
    diagram_next: np.ndarray
) -> float:
    """
    Computes 2-Wasserstein distance between consecutive persistence diagrams
    to quantify topological transition velocity.
    [Pending Verification: Requires persim package installed]
    """
    from persim import wasserstein

    # Filter infinite points
    d1 = diagram_t[np.isfinite(diagram_t[:, 1])]
    d2 = diagram_next[np.isfinite(diagram_next[:, 1])]

    dist = wasserstein(d1, d2, matching=False)
    return float(dist)


# ============================================================================
# Phase 3: Higher-Order Dynamic Network Topology
# ============================================================================

def compute_higher_order_topology(
    G: nx.Graph,
    max_k: int = 4
) -> Dict[str, float]:
    """
    Quantifies network coordination capacity and higher-order simplicial motifs.
    
    Parameters:
        G: Undirected NetworkX interaction graph.
        max_k: Maximum clique order to evaluate.
        
    Returns:
        Dict[str, float]: Algebraic connectivity (lambda_2) and k-clique density.
    """
    results: Dict[str, float] = {}

    # 1. Algebraic Connectivity (Fiedler value of Normalized Laplacian)
    if G.number_of_nodes() > 1 and nx.is_connected(G):
        results["algebraic_connectivity"] = float(nx.algebraic_connectivity(G, method="lanczos"))
    else:
        results["algebraic_connectivity"] = 0.0

    # 2. Higher-order simplicial motifs (k-cliques for k >= 3)
    clique_counts = {k: 0 for k in range(3, max_k + 1)}
    for clique in nx.enumerate_all_cliques(G):
        k = len(clique)
        if k > max_k:
            break
        if k >= 3:
            clique_counts[k] += 1

    total_nodes = G.number_of_nodes()
    for k, count in clique_counts.items():
        # Normalize by node scale
        results[f"clique_{k}_density"] = count / (total_nodes if total_nodes > 0 else 1)

    return results


# ============================================================================
# Phase 4: Order Parameters, Criticality, and Metastability
# ============================================================================

def compute_early_warning_signals(
    series: np.ndarray,
    window_size: int
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes variance and lag-1 autocorrelation (ACF1) over a sliding window
    to detect critical slowing down prior to coordination phase transitions.
    
    Returns:
        Tuple[np.ndarray, np.ndarray]: (rolling_variance, rolling_acf1)
    """
    n = len(series)
    variances = np.full(n, np.nan)
    acf1_vals = np.full(n, np.nan)

    for i in range(window_size, n):
        sub = series[i - window_size : i]
        mean_sub = np.mean(sub)
        var = np.var(sub)
        variances[i] = var

        if var > 1e-12:
            centered = sub - mean_sub
            c0 = np.dot(centered, centered) / len(centered)
            c1 = np.dot(centered[:-1], centered[1:]) / (len(centered) - 1)
            acf1_vals[i] = c1 / c0
        else:
            acf1_vals[i] = 0.0

    return variances, acf1_vals


def recurrence_quantification_analysis(
    trajectory: np.ndarray,
    radius: float,
    min_vertical_len: int = 2
) -> Dict[str, float]:
    """
    Computes Recurrence Matrix R_{i,j} and basic RQA metrics to assess
    metastability and dwell-escape dynamics.
    
    Parameters:
        trajectory: Phase space trajectory matrix of shape (N, D).
        radius: Neighborhood threshold epsilon.
        min_vertical_len: Minimum vertical line length for laminarity.
    """
    # 1. Recurrence Matrix
    dists = cdist(trajectory, trajectory, metric="euclidean")
    R = (dists <= radius).astype(int)
    n = R.shape[0]

    # Recurrence Rate (RR)
    rr = (np.sum(R) - n) / (n * (n - 1)) if n > 1 else 0.0

    # 2. Vertical Line Detection for Laminarity (LAM) and Trapping Time (TT)
    vertical_lengths = []
    for col in range(n):
        cur_len = 0
        for row in range(n):
            if row != col and R[row, col] == 1:
                cur_len += 1
            else:
                if cur_len >= min_vertical_len:
                    vertical_lengths.append(cur_len)
                cur_len = 0
        if cur_len >= min_vertical_len:
            vertical_lengths.append(cur_len)

    total_vertical_points = sum(l for l in vertical_lengths)
    total_recurrence_points = np.sum(R) - n

    lam = (total_vertical_points / total_recurrence_points) if total_recurrence_points > 0 else 0.0
    tt = np.mean(vertical_lengths) if len(vertical_lengths) > 0 else 0.0

    return {
        "recurrence_rate": float(rr),
        "laminarity": float(lam),
        "trapping_time": float(tt)
    }


# ============================================================================
# Phase 5: Falsification & Null Hypothesis Testing
# ============================================================================

def fourier_phase_randomized_surrogate(
    series: np.ndarray,
    seed: Optional[int] = None
) -> np.ndarray:
    """
    Generates an Amplitude-Preserving Fourier Phase-Randomized surrogate.
    Preserves linear autocorrelation and power spectrum while destroying nonlinear phase coupling.
    """
    rng = np.random.default_rng(seed)
    n = len(series)
    
    # FFT
    fft_coeffs = np.fft.rfft(series)
    magnitudes = np.abs(fft_coeffs)

    # Randomize phases uniformly in [0, 2*pi)
    random_phases = rng.uniform(0, 2 * np.pi, size=len(fft_coeffs))
    random_phases[0] = 0.0  # Preserve DC offset
    if n % 2 == 0:
        random_phases[-1] = 0.0  # Preserve Nyquist phase

    surrogate_fft = magnitudes * np.exp(1j * random_phases)
    surrogate_series = np.fft.irfft(surrogate_fft, n=n)

    # Rescale to match exact empirical mean and variance
    surrogate_series = (surrogate_series - np.mean(surrogate_series)) / np.std(surrogate_series)
    surrogate_series = surrogate_series * np.std(series) + np.mean(series)
    return surrogate_series


def degree_preserving_graph_surrogate(
    G: nx.Graph,
    n_swaps_factor: float = 10.0,
    seed: Optional[int] = None
) -> nx.Graph:
    """
    Generates a null configuration model via Maslov-Sneppen double edge swapping.
    Preserves exact node degree distributions while destroying higher-order topology.
    """
    surrogate = G.copy()
    n_edges = surrogate.number_of_edges()
    if n_edges < 2:
        return surrogate

    n_swaps = int(n_edges * n_swaps_factor)
    nx.connected_double_edge_swap(surrogate, nswap=n_swaps, max_tries=n_swaps * 10, seed=seed)
    return surrogate