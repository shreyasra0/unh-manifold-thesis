"""
Persistent Homology Pipeline for UNH Ecosystem
================================================

Computes Vietoris-Rips persistent homology on sliding windows of
the UNH + 9 peer cross-correlation matrix, extracting:

1. Betti curves (b0, b1, b2) across filtration
2. Persistence diagrams
3. Three market-meaningful TDA features:
   - Persistent entropy of H1 (feedback loop disorder)
   - L2 norm of persistence landscape (total topological signal)
   - Weighted bottleneck + Wasserstein distance from calm-market reference
"""

import numpy as np
import pandas as pd
from ripser import ripser
from persim import plot_diagrams, bottleneck, wasserstein
import warnings
warnings.filterwarnings('ignore')

DATA_DIR = '/home/user/workspace/finance_data'
WINDOW = 60       # 60 trading days per window
STEP = 1          # slide by 1 day
MAX_DIM = 2       # compute up to H2 (voids)

# ============================================================
# 1. LOAD PRICE DATA FOR UNH + 9 PEERS
# ============================================================
tickers = ['UNH', 'CI', 'HUM', 'ELV', 'MOH', 'HCA', 'CVS', 'MCK', 'LLY', 'ABBV']

print("Loading price data...")
prices = {}
for t in tickers:
    df = pd.read_csv(f'{DATA_DIR}/{t}.csv', parse_dates=['date']).set_index('date')
    prices[t] = df.iloc[:, 0]  # close price column

price_df = pd.DataFrame(prices).ffill().dropna()
returns_df = price_df.pct_change().dropna()

print(f"Returns matrix: {returns_df.shape[0]} days x {len(tickers)} tickers")
print(f"Date range: {returns_df.index[0].date()} to {returns_df.index[-1].date()}")

# ============================================================
# 2. COMPUTE PERSISTENT HOMOLOGY PER WINDOW
# ============================================================
def correlation_to_distance(corr_matrix):
    """Convert correlation matrix to distance: d = sqrt(2(1 - rho))"""
    # Clip to handle numerical issues
    corr_clipped = np.clip(corr_matrix, -1, 1)
    dist = np.sqrt(2 * (1 - corr_clipped))
    np.fill_diagonal(dist, 0)
    return dist

def persistent_entropy(diagram, dim=1):
    """
    Persistent entropy of H_dim features.
    Measures disorder in the persistence barcode — high = chaotic feedback loops,
    low = stable/ordered structure.
    
    PE = -sum(p_i * log(p_i)) where p_i = persistence_i / total_persistence
    """
    # Filter to the requested dimension
    if len(diagram) <= dim:
        return 0.0
    
    dgm = diagram[dim]
    # Remove infinite death times
    finite_mask = np.isfinite(dgm[:, 1])
    dgm = dgm[finite_mask]
    
    if len(dgm) == 0:
        return 0.0
    
    lifetimes = dgm[:, 1] - dgm[:, 0]
    lifetimes = lifetimes[lifetimes > 0]
    
    if len(lifetimes) == 0 or lifetimes.sum() == 0:
        return 0.0
    
    # Normalize to probabilities
    probs = lifetimes / lifetimes.sum()
    probs = probs[probs > 0]
    
    return -np.sum(probs * np.log(probs))

def persistence_landscape_l2(diagram, dim=1, num_points=100):
    """
    L2 norm of the persistence landscape for H_dim.
    Captures total topological signal strength — spikes before crashes.
    """
    if len(diagram) <= dim:
        return 0.0
    
    dgm = diagram[dim]
    finite_mask = np.isfinite(dgm[:, 1])
    dgm = dgm[finite_mask]
    
    if len(dgm) == 0:
        return 0.0
    
    births = dgm[:, 0]
    deaths = dgm[:, 1]
    
    # Sample the landscape at evenly spaced points
    t_min = births.min()
    t_max = deaths.max()
    if t_max <= t_min:
        return 0.0
    
    t_grid = np.linspace(t_min, t_max, num_points)
    
    # For each t, compute the landscape function (max of tent functions)
    landscape_values = np.zeros(num_points)
    for i, t in enumerate(t_grid):
        # Tent function: min(t - birth, death - t) when birth <= t <= death
        tent_vals = []
        for b, d in zip(births, deaths):
            if b <= t <= d:
                tent_vals.append(min(t - b, d - t))
        if tent_vals:
            landscape_values[i] = max(tent_vals)
    
    # L2 norm
    dt = (t_max - t_min) / num_points
    return np.sqrt(np.sum(landscape_values**2) * dt)

def betti_curve(diagram, dim, num_points=50, max_eps=None):
    """Compute Betti number as function of filtration parameter epsilon."""
    if len(diagram) <= dim:
        return np.zeros(num_points)
    
    dgm = diagram[dim]
    births = dgm[:, 0]
    deaths = dgm[:, 1].copy()
    deaths[~np.isfinite(deaths)] = 999  # treat inf as very large
    
    if max_eps is None:
        max_eps = np.sqrt(2) * 1.1  # correlation distance max
    
    eps_grid = np.linspace(0, max_eps, num_points)
    betti = np.zeros(num_points)
    
    for i, eps in enumerate(eps_grid):
        betti[i] = np.sum((births <= eps) & (deaths > eps))
    
    return betti

# ============================================================
# 3. MAIN COMPUTATION LOOP
# ============================================================
print("\nComputing persistent homology across sliding windows...")
print(f"Window size: {WINDOW} days, Step: {STEP} day(s)")

n_windows = (len(returns_df) - WINDOW) // STEP + 1
print(f"Total windows: {n_windows}")

# Storage
window_dates = []
pe_h1_values = []           # Persistent entropy of H1
landscape_l2_values = []     # L2 norm of persistence landscape
diagrams_list = []           # Store diagrams for distance computation

# Also store Betti curves for visualization
betti0_curves = []
betti1_curves = []
betti2_curves = []

# Reference "calm market" diagram — we'll use the median from a stable period
# (computed after the loop)

for w in range(0, n_windows, STEP):
    window_returns = returns_df.iloc[w:w+WINDOW]
    window_date = returns_df.index[w + WINDOW - 1]
    
    # Compute correlation matrix
    corr = window_returns.corr().values
    
    # Convert to distance matrix
    dist = correlation_to_distance(corr)
    
    # Run Vietoris-Rips persistent homology
    result = ripser(dist, maxdim=MAX_DIM, distance_matrix=True, thresh=np.sqrt(2))
    dgms = result['dgms']
    
    # Extract features
    pe = persistent_entropy(dgms, dim=1)
    l2 = persistence_landscape_l2(dgms, dim=1)
    
    # Store
    window_dates.append(window_date)
    pe_h1_values.append(pe)
    landscape_l2_values.append(l2)
    diagrams_list.append(dgms)
    
    # Betti curves
    betti0_curves.append(betti_curve(dgms, dim=0))
    betti1_curves.append(betti_curve(dgms, dim=1))
    betti2_curves.append(betti_curve(dgms, dim=2))
    
    if (w + 1) % 500 == 0 or w == n_windows - 1:
        print(f"  Processed window {w+1}/{n_windows} ({window_date.date()})")

print(f"\nComputed {len(window_dates)} persistence diagrams")

# ============================================================
# 4. COMPUTE WEIGHTED BOTTLENECK + WASSERSTEIN DISTANCE
# ============================================================
print("\nComputing topological distances from calm-market reference...")

# Define calm market reference: median diagram from a stable period
# Use 2017-2018 (low VIX, steady bull market for managed care)
calm_start = pd.Timestamp('2017-01-01')
calm_end = pd.Timestamp('2018-06-30')
calm_indices = [i for i, d in enumerate(window_dates) if calm_start <= d <= calm_end]

if len(calm_indices) > 0:
    # Use median persistence entropy window as the "calm" reference
    calm_pe_values = [pe_h1_values[i] for i in calm_indices]
    median_pe = np.median(calm_pe_values)
    calm_ref_idx = calm_indices[np.argmin(np.abs(np.array(calm_pe_values) - median_pe))]
    calm_ref_diagram = diagrams_list[calm_ref_idx]
    print(f"  Calm reference: {window_dates[calm_ref_idx].date()} (PE_H1={pe_h1_values[calm_ref_idx]:.4f})")
else:
    # Fallback: use the window with median PE overall
    median_pe = np.median(pe_h1_values)
    calm_ref_idx = np.argmin(np.abs(np.array(pe_h1_values) - median_pe))
    calm_ref_diagram = diagrams_list[calm_ref_idx]
    print(f"  Calm reference (fallback): {window_dates[calm_ref_idx].date()}")

# Compute weighted distance for each window
# Weight: 0.4 * bottleneck + 0.6 * wasserstein
# Bottleneck captures max single-feature discrepancy
# Wasserstein captures overall distributional shift
ALPHA = 0.4  # bottleneck weight
BETA = 0.6   # wasserstein weight

topo_distances = []
for i in range(len(diagrams_list)):
    # Compare H1 diagrams (feedback loop topology)
    dgm_current_h1 = diagrams_list[i][1] if len(diagrams_list[i]) > 1 else np.array([]).reshape(0, 2)
    dgm_ref_h1 = calm_ref_diagram[1] if len(calm_ref_diagram) > 1 else np.array([]).reshape(0, 2)
    
    # Remove infinities
    mask_c = np.isfinite(dgm_current_h1[:, 1]) if len(dgm_current_h1) > 0 else np.array([], dtype=bool)
    mask_r = np.isfinite(dgm_ref_h1[:, 1]) if len(dgm_ref_h1) > 0 else np.array([], dtype=bool)
    
    dgm_c = dgm_current_h1[mask_c] if mask_c.sum() > 0 else np.array([[0, 0]])
    dgm_r = dgm_ref_h1[mask_r] if mask_r.sum() > 0 else np.array([[0, 0]])
    
    try:
        bn_dist = bottleneck(dgm_c, dgm_r)
        ws_dist = wasserstein(dgm_c, dgm_r, order=2)
    except Exception:
        bn_dist = 0.0
        ws_dist = 0.0
    
    weighted_dist = ALPHA * bn_dist + BETA * ws_dist
    topo_distances.append(weighted_dist)

    if (i + 1) % 500 == 0 or i == len(diagrams_list) - 1:
        print(f"  Distance computation: {i+1}/{len(diagrams_list)}")

# ============================================================
# 5. BUILD TDA FEATURE DATAFRAME
# ============================================================
tda_features = pd.DataFrame({
    'date': window_dates,
    'pe_h1': pe_h1_values,
    'landscape_l2_h1': landscape_l2_values,
    'topo_dist_weighted': topo_distances,
}, )
tda_features = tda_features.set_index('date')

# Also save Betti curves for visualization
betti_df = pd.DataFrame({
    'date': window_dates,
    'betti0_mean': [b.mean() for b in betti0_curves],
    'betti1_mean': [b.mean() for b in betti1_curves],
    'betti2_mean': [b.mean() for b in betti2_curves],
    'betti0_max': [b.max() for b in betti0_curves],
    'betti1_max': [b.max() for b in betti1_curves],
})
betti_df = betti_df.set_index('date')

# Save
tda_features.to_csv('/home/user/workspace/tda_features.csv')
betti_df.to_csv('/home/user/workspace/betti_curves.csv')

print(f"\n{'='*70}")
print("TDA FEATURE SUMMARY")
print(f"{'='*70}")
print(f"\nDate range: {window_dates[0].date()} to {window_dates[-1].date()}")
print(f"Windows computed: {len(window_dates)}")

# Current regime values
print(f"\n--- Current Regime TDA Features ({window_dates[-1].date()}) ---")
print(f"  Persistent Entropy H1:           {pe_h1_values[-1]:.4f}")
print(f"  Landscape L2 Norm H1:            {landscape_l2_values[-1]:.4f}")
print(f"  Weighted Topo Distance:          {topo_distances[-1]:.4f}")

# Percentiles
from scipy.stats import percentileofscore
for name, vals in [('PE_H1', pe_h1_values), ('L2_H1', landscape_l2_values), ('TopoDist', topo_distances)]:
    pctl = percentileofscore(vals, vals[-1])
    print(f"  {name} percentile: {pctl:.1f}th")

# Betti number summary
print(f"\n--- Current Betti Numbers ---")
print(f"  Mean b0 (components):  {betti0_curves[-1].mean():.2f}  (max: {betti0_curves[-1].max():.0f})")
print(f"  Mean b1 (loops):       {betti1_curves[-1].mean():.2f}  (max: {betti1_curves[-1].max():.0f})")
print(f"  Mean b2 (voids):       {betti2_curves[-1].mean():.2f}  (max: {betti2_curves[-1].max():.0f})")

print(f"\nSaved to /home/user/workspace/tda_features.csv")
print(f"Saved to /home/user/workspace/betti_curves.csv")
