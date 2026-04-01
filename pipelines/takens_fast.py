"""
Takens Delay Embedding — Fast Version
======================================
UNH-only Takens attractor + lightweight ecosystem correlation topology.
Optimized for speed: every 5th window, UNH only (no ecosystem Ripser).
For ecosystem, use the V2 correlation-based approach already computed.
"""

import numpy as np
import pandas as pd
from ripser import ripser
from persim import bottleneck, wasserstein
from scipy.stats import percentileofscore
import warnings
warnings.filterwarnings('ignore')

DATA_DIR = '/home/user/workspace/finance_data'
WINDOW = 60
MAX_DIM = 2
LAGS = [1, 5, 20, 60]
STEP = 5  # every 5th window

# ============================================================
# 1. LOAD DATA
# ============================================================
print("Loading data...")
unh_df = pd.read_csv(f'{DATA_DIR}/UNH.csv', parse_dates=['date']).set_index('date')
unh_df.columns = ['close', 'volume']
returns = unh_df['close'].pct_change().dropna()
print(f"UNH returns: {len(returns)} days")

# ============================================================
# 2. TAKENS EMBEDDING
# ============================================================
def takens_embed(series, lags=LAGS):
    max_lag = max(lags)
    n_pts = len(series) - max_lag
    if n_pts <= 0:
        return np.array([]).reshape(0, len(lags))
    cloud = np.zeros((n_pts, len(lags)))
    for j, lag in enumerate(lags):
        for i in range(n_pts):
            cloud[i, j] = series[max_lag + i - lag]
    return cloud

def persistent_entropy(dgms, dim=1):
    if len(dgms) <= dim: return 0.0
    dgm = dgms[dim]
    finite = dgm[np.isfinite(dgm[:, 1])]
    if len(finite) == 0: return 0.0
    lifetimes = finite[:, 1] - finite[:, 0]
    lifetimes = lifetimes[lifetimes > 0]
    if len(lifetimes) == 0 or lifetimes.sum() == 0: return 0.0
    probs = lifetimes / lifetimes.sum()
    probs = probs[probs > 0]
    return -np.sum(probs * np.log(probs))

def landscape_l2(dgms, dim=1, num_points=100):
    if len(dgms) <= dim: return 0.0
    dgm = dgms[dim]
    finite = dgm[np.isfinite(dgm[:, 1])]
    if len(finite) == 0: return 0.0
    births, deaths = finite[:, 0], finite[:, 1]
    t_min, t_max = births.min(), deaths.max()
    if t_max <= t_min: return 0.0
    t_grid = np.linspace(t_min, t_max, num_points)
    lscape = np.zeros(num_points)
    for i, t in enumerate(t_grid):
        tents = [min(t - b, d - t) for b, d in zip(births, deaths) if b <= t <= d]
        if tents: lscape[i] = max(tents)
    dt = (t_max - t_min) / num_points
    return np.sqrt(np.sum(lscape**2) * dt)

def total_persistence(dgms, dim=1):
    if len(dgms) <= dim: return 0.0
    dgm = dgms[dim]
    finite = dgm[np.isfinite(dgm[:, 1])]
    if len(finite) == 0: return 0.0
    return np.sum(finite[:, 1] - finite[:, 0])

def n_features(dgms, dim=1):
    if len(dgms) <= dim: return 0
    dgm = dgms[dim]
    return int(np.sum(np.isfinite(dgm[:, 1])))

# ============================================================
# 3. COMPUTE
# ============================================================
max_lag = max(LAGS)
start_idx = max_lag + WINDOW
all_indices = list(range(start_idx, len(returns), STEP))

# Ensure we include the very last window
if all_indices[-1] != len(returns) - 1:
    all_indices.append(len(returns) - 1)

print(f"Computing Takens PH for {len(all_indices)} windows (step={STEP})...")

dates = []
pe_h1_vals = []
l2_h1_vals = []
total_h1_vals = []
n_h1_vals = []
diagrams = []

for count, idx_end in enumerate(all_indices):
    # Get the returns from idx_end - WINDOW - max_lag to idx_end  
    series_start = idx_end - WINDOW - max_lag + 1
    if series_start < 0:
        series_start = 0
    
    series = returns.iloc[series_start:idx_end + 1].values
    window_date = returns.index[idx_end]
    
    cloud = takens_embed(series, LAGS)
    
    if len(cloud) > 5:
        # Set threshold based on data spread
        thresh = np.percentile(np.linalg.norm(cloud - cloud.mean(axis=0), axis=1), 95) * 2
        result = ripser(cloud, maxdim=MAX_DIM, thresh=thresh)
        dgms = result['dgms']
    else:
        dgms = [np.array([[0, 0]])] * 3
    
    dates.append(window_date)
    pe_h1_vals.append(persistent_entropy(dgms, 1))
    l2_h1_vals.append(landscape_l2(dgms, 1))
    total_h1_vals.append(total_persistence(dgms, 1))
    n_h1_vals.append(n_features(dgms, 1))
    diagrams.append(dgms)
    
    if (count + 1) % 100 == 0 or count == len(all_indices) - 1:
        nh1 = n_features(dgms, 1)
        print(f"  {count+1}/{len(all_indices)} ({window_date.date()}) H1_features={nh1}")

print(f"\nComputed {len(dates)} diagrams")
print(f"Mean H1 features per diagram: {np.mean(n_h1_vals):.1f} (vs ~0.5 in V2 correlation approach)")

# ============================================================
# 4. TOPOLOGICAL DISTANCES
# ============================================================
print("\nComputing distances from calm reference...")

calm_start = pd.Timestamp('2017-01-01')
calm_end = pd.Timestamp('2018-06-30')
calm_idx = [i for i, d in enumerate(dates) if calm_start <= d <= calm_end]
if calm_idx:
    calm_pe = [pe_h1_vals[i] for i in calm_idx]
    ref_idx = calm_idx[np.argmin(np.abs(np.array(calm_pe) - np.median(calm_pe)))]
else:
    ref_idx = len(dates) // 2

ref_dgm = diagrams[ref_idx]
print(f"  Reference: {dates[ref_idx].date()}")

ALPHA, BETA = 0.4, 0.6
topo_dists = []

for i in range(len(diagrams)):
    dgm_c = diagrams[i][1] if len(diagrams[i]) > 1 else np.array([[0, 0]])
    dgm_r = ref_dgm[1] if len(ref_dgm) > 1 else np.array([[0, 0]])
    dgm_c = dgm_c[np.isfinite(dgm_c[:, 1])] if len(dgm_c) > 0 else np.array([[0, 0]])
    dgm_r = dgm_r[np.isfinite(dgm_r[:, 1])] if len(dgm_r) > 0 else np.array([[0, 0]])
    if len(dgm_c) == 0: dgm_c = np.array([[0, 0]])
    if len(dgm_r) == 0: dgm_r = np.array([[0, 0]])
    try:
        d = ALPHA * bottleneck(dgm_c, dgm_r) + BETA * wasserstein(dgm_c, dgm_r, order=2)
    except:
        d = 0.0
    topo_dists.append(d)

# ============================================================
# 5. SAVE
# ============================================================
tda_v3 = pd.DataFrame({
    'date': dates,
    'takens_pe_h1': pe_h1_vals,
    'takens_l2_h1': l2_h1_vals,
    'takens_total_h1': total_h1_vals,
    'takens_n_h1': n_h1_vals,
    'takens_topo_dist': topo_dists,
}).set_index('date')

tda_v3.to_csv('/home/user/workspace/tda_v3_takens.csv')

print(f"\n{'='*70}")
print("TAKENS TDA V3 SUMMARY")
print(f"{'='*70}")
print(f"Date range: {dates[0].date()} to {dates[-1].date()}")
print(f"Windows: {len(dates)} (step={STEP})")

print(f"\n--- Current Regime ({dates[-1].date()}) ---")
for name, vals in [
    ('PE_H1 (entropy)', pe_h1_vals),
    ('L2_H1 (landscape)', l2_h1_vals),
    ('Total_H1 (persist)', total_h1_vals),
    ('N_H1 (features)', n_h1_vals),
    ('TopoDist (wt. B+W)', topo_dists),
]:
    pctl = percentileofscore(vals, vals[-1])
    print(f"  {name:25s}: {vals[-1]:.4f}  ({pctl:.1f}th percentile)")

print(f"\nSaved to /home/user/workspace/tda_v3_takens.csv")
