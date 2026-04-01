"""
Sector-Level TDA + Betti Number Time Series
=============================================

1. Three separate Rips filtrations per window:
   - Managed Care: UNH, CI, HUM, ELV, MOH (5 stocks)
   - Pharma: LLY, ABBV, PFE, MRK, JNJ (5 stocks)
   - Hospitals: HCA, THC, UHS (3 stocks)
   
   Each uses Takens delay embedding for richer point clouds.

2. Betti time series: b0, b1, b2 at a fixed filtration threshold
   for each sector across the full history — with market event annotations.
"""

import numpy as np
import pandas as pd
from ripser import ripser
from scipy.stats import percentileofscore
import json
import warnings
warnings.filterwarnings('ignore')

DATA_DIR = '/home/user/workspace/finance_data'
WINDOW = 60
STEP = 10  # every 10th day for speed
LAGS = [1, 5, 20, 60]

# ============================================================
# 1. LOAD ALL SECTOR DATA
# ============================================================
print("Loading sector data...")

sectors = {
    'managed_care': ['UNH', 'CI', 'HUM', 'ELV', 'MOH'],
    'pharma': ['LLY', 'ABBV', 'PFE', 'MRK', 'JNJ'],
    'hospitals': ['HCA', 'THC', 'UHS'],
}

all_prices = {}
for sector, tickers in sectors.items():
    for t in tickers:
        df = pd.read_csv(f'{DATA_DIR}/{t}.csv', parse_dates=['date']).set_index('date')
        all_prices[t] = df.iloc[:, 0]

price_df = pd.DataFrame(all_prices).ffill().dropna()
returns_df = price_df.pct_change().dropna()
print(f"Returns: {returns_df.shape[0]} days x {len(returns_df.columns)} stocks")

# ============================================================
# 2. TAKENS EMBEDDING + RIPS PER SECTOR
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

def sector_takens_cloud(returns_window, tickers):
    """Build combined Takens point cloud for a sector."""
    clouds = []
    for t in tickers:
        if t in returns_window.columns:
            cloud = takens_embed(returns_window[t].values)
            if len(cloud) > 0:
                clouds.append(cloud)
    if not clouds:
        return np.array([]).reshape(0, len(LAGS))
    combined = np.vstack(clouds)
    # Subsample for speed
    if len(combined) > 150:
        idx = np.random.RandomState(42).choice(len(combined), 150, replace=False)
        combined = combined[idx]
    return combined

def compute_betti_at_threshold(dgms, dim, threshold):
    """Compute Betti number at a specific filtration threshold."""
    if len(dgms) <= dim:
        return 0
    dgm = dgms[dim]
    births = dgm[:, 0]
    deaths = dgm[:, 1].copy()
    deaths[~np.isfinite(deaths)] = 999
    return int(np.sum((births <= threshold) & (deaths > threshold)))

def compute_betti_curve(dgms, dim, n_pts=50, max_eps=None):
    """Full Betti curve across filtration."""
    if len(dgms) <= dim:
        return np.zeros(n_pts)
    dgm = dgms[dim]
    births = dgm[:, 0]
    deaths = dgm[:, 1].copy()
    deaths[~np.isfinite(deaths)] = 999
    if max_eps is None:
        max_eps = np.percentile(births[np.isfinite(births)], 95) * 2 if len(births) > 0 else 1
    eps_grid = np.linspace(0, max_eps, n_pts)
    return np.array([np.sum((births <= e) & (deaths > e)) for e in eps_grid])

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

def total_persistence(dgms, dim=1):
    if len(dgms) <= dim: return 0.0
    dgm = dgms[dim]
    finite = dgm[np.isfinite(dgm[:, 1])]
    if len(finite) == 0: return 0.0
    return np.sum(finite[:, 1] - finite[:, 0])

# ============================================================
# 3. MAIN COMPUTATION
# ============================================================
max_lag = max(LAGS)
start_idx = max_lag + WINDOW
all_indices = list(range(start_idx, len(returns_df), STEP))
if all_indices[-1] != len(returns_df) - 1:
    all_indices.append(len(returns_df) - 1)

print(f"\nComputing sector TDA for {len(all_indices)} windows...")

# Storage per sector
results = {sector: {
    'dates': [],
    'b0_median': [], 'b1_median': [], 'b2_median': [],
    'b0_max': [], 'b1_max': [], 'b2_max': [],
    'pe_h1': [], 'total_h1': [],
    'n_h1': [],
} for sector in sectors}

# Fixed threshold for Betti time series (use median of observed thresholds)
# We'll compute at the median distance within each sector's point cloud
FIXED_THRESH = {}  # Will be set after first pass

for count, idx_end in enumerate(all_indices):
    series_start = idx_end - WINDOW - max_lag + 1
    if series_start < 0:
        series_start = 0
    
    window = returns_df.iloc[series_start:idx_end + 1]
    window_date = returns_df.index[idx_end]
    
    for sector, tickers in sectors.items():
        cloud = sector_takens_cloud(window, tickers)
        
        if len(cloud) > 5:
            thresh = np.percentile(np.linalg.norm(cloud - cloud.mean(axis=0), axis=1), 95) * 2
            maxd = 1 if sector == 'hospitals' else 2  # hospitals only 3 stocks, b2 trivial
            result = ripser(cloud, maxdim=maxd, thresh=thresh)
            dgms = result['dgms']
        else:
            dgms = [np.array([[0, 0]])] * 3
        
        # Betti curves
        b0_curve = compute_betti_curve(dgms, 0)
        b1_curve = compute_betti_curve(dgms, 1)
        b2_curve = compute_betti_curve(dgms, 2)
        
        results[sector]['dates'].append(window_date)
        results[sector]['b0_median'].append(float(np.median(b0_curve)))
        results[sector]['b1_median'].append(float(np.median(b1_curve)))
        results[sector]['b2_median'].append(float(np.median(b2_curve)))
        results[sector]['b0_max'].append(float(b0_curve.max()))
        results[sector]['b1_max'].append(float(b1_curve.max()))
        results[sector]['b2_max'].append(float(b2_curve.max()))
        results[sector]['pe_h1'].append(persistent_entropy(dgms, 1))
        results[sector]['total_h1'].append(total_persistence(dgms, 1))
        
        n_h1 = len(dgms[1][np.isfinite(dgms[1][:, 1])]) if len(dgms) > 1 else 0
        results[sector]['n_h1'].append(n_h1)
    
    if (count + 1) % 100 == 0 or count == len(all_indices) - 1:
        print(f"  {count+1}/{len(all_indices)} ({window_date.date()})")

# ============================================================
# 4. BUILD OUTPUT DATAFRAMES
# ============================================================
print("\nBuilding sector DataFrames...")

sector_dfs = {}
for sector in sectors:
    df = pd.DataFrame(results[sector]).set_index('dates')
    df.index.name = 'date'
    sector_dfs[sector] = df
    df.to_csv(f'/home/user/workspace/sector_tda_{sector}.csv')

# ============================================================
# 5. SUMMARY + SECTOR COMPARISON
# ============================================================
print(f"\n{'='*80}")
print("SECTOR-LEVEL TDA COMPARISON — CURRENT REGIME")
print(f"{'='*80}")

print(f"\n  {'Metric':30s} {'Managed Care':>15} {'Pharma':>15} {'Hospitals':>15}")
print(f"  {'─'*75}")

for metric in ['b0_max', 'b1_max', 'b2_max', 'pe_h1', 'total_h1', 'n_h1']:
    vals = []
    pctls = []
    for sector in ['managed_care', 'pharma', 'hospitals']:
        df = sector_dfs[sector]
        current = df[metric].iloc[-1]
        pctl = percentileofscore(df[metric].dropna(), current)
        vals.append(current)
        pctls.append(pctl)
    
    label_map = {
        'b0_max': 'b0 max (components)',
        'b1_max': 'b1 max (loops)',
        'b2_max': 'b2 max (voids)',
        'pe_h1': 'PE H1 (entropy)',
        'total_h1': 'Total H1 (persist)',
        'n_h1': 'N H1 features',
    }
    
    label = label_map.get(metric, metric)
    print(f"  {label:30s} {vals[0]:8.2f} ({pctls[0]:4.0f}p) {vals[1]:8.2f} ({pctls[1]:4.0f}p) {vals[2]:8.2f} ({pctls[2]:4.0f}p)")

# ============================================================
# 6. KEY MARKET EVENTS FOR BETTI OVERLAY
# ============================================================
market_events = [
    ('2013-05-22', 'Taper Tantrum'),
    ('2015-08-24', 'China Devaluation'),
    ('2016-02-11', 'Oil Crash Bottom'),
    ('2018-02-05', 'Volmageddon'),
    ('2018-12-24', 'Fed Pivot'),
    ('2020-02-20', 'COVID Start'),
    ('2020-03-23', 'COVID Bottom'),
    ('2021-11-22', 'Omicron/Taper'),
    ('2022-01-04', 'Rate Hike Cycle'),
    ('2022-06-16', 'Bear Market Low'),
    ('2023-03-13', 'SVB Collapse'),
    ('2024-08-05', 'Yen Carry Unwind'),
    ('2025-04-17', 'UNH Q1 Crash -22%'),
    ('2026-02-28', 'Iran War Begins'),
]

# Save for visualization
output = {
    'sectors': {},
    'market_events': [{'date': d, 'label': l} for d, l in market_events],
}

for sector in sectors:
    df = sector_dfs[sector]
    # Downsample for JSON
    output['sectors'][sector] = {
        'tickers': sectors[sector],
        'dates': [d.strftime('%Y-%m-%d') for d in df.index],
        'b0_max': [round(float(v), 2) for v in df['b0_max']],
        'b1_max': [round(float(v), 2) for v in df['b1_max']],
        'b2_max': [round(float(v), 2) for v in df['b2_max']],
        'pe_h1': [round(float(v), 4) for v in df['pe_h1']],
        'total_h1': [round(float(v), 4) for v in df['total_h1']],
        'n_h1': [int(v) for v in df['n_h1']],
        'current_percentiles': {
            metric: round(float(percentileofscore(df[metric].dropna(), df[metric].iloc[-1])), 1)
            for metric in ['b0_max', 'b1_max', 'b2_max', 'pe_h1', 'total_h1', 'n_h1']
        }
    }

with open('/home/user/workspace/sector_betti_data.json', 'w') as f:
    json.dump(output, f)

print(f"\nSaved sector CSVs and sector_betti_data.json")

# ============================================================
# 7. BETTI TIME SERIES INTERPRETATION GUIDE
# ============================================================
print(f"\n{'='*80}")
print("BETTI TIME SERIES — WHAT TO LOOK FOR")
print(f"{'='*80}")

print("""
b0 (Connected Components):
  ↑ RISING b0 = stocks decoupling, correlation structure fragmenting
    → Early warning signal: the old regime is breaking down
    → Historically rises BEFORE crashes (Yen & Cheong 2021)
  ↓ FALLING b0 = stocks converging, single narrative dominates  
    → Could be strong trend (bull) or panic (bear selloff)

b1 (Loops/Cycles):
  ↑ RISING b1 = feedback loops forming in the sector
    → Contagion risk: shock to one stock propagates around the cycle
    → Self-reinforcing momentum (up or down)
  ↓ FALLING b1 = clean hierarchical structure
    → Price discovery is orderly, less amplification risk

b2 (Voids/Cavities):
  ↑ RISING b2 = hollow structures in correlation topology
    → Stocks that look correlated on surface but have gaps
    → Hidden fragility — the regime looks stable but isn't
  ↓ FALLING b2 = solid, dense topology
    → What you see is what you get

SECTOR-SPECIFIC INTERPRETATION:
  If managed care has HIGH b1 but pharma has LOW b1:
    → The stress is sector-specific (managed care contagion)
    → NOT a broad healthcare selloff
    → UNH short thesis is supported by sector-isolated stress
  
  If ALL sectors have HIGH b1:
    → Broad healthcare stress (possibly Iran-related supply chain)
    → UNH thesis is diluted — it's not company/sector-specific
""")
