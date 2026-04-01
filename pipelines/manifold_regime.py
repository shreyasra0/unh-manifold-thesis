"""
Manifold Learning + Homotopy Regime Matching for UNH Investment Thesis
======================================================================

Architecture:
1. Construct 13-dimensional feature manifold from rolling windows
2. Embed into low-dim space via UMAP (preserves local + global topology)  
3. Use geodesic distance on the manifold as the "homotopy" metric
4. Find past 60-day windows whose manifold coordinates are closest to NOW
5. Track what happened AFTER those historical regimes (1-3 month forward returns)
"""

import pandas as pd
import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import percentileofscore
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import umap
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# 1. LOAD ALL DATA
# ============================================================
DATA_DIR = '/home/user/workspace/finance_data'

# Central stock
unh = pd.read_csv(f'{DATA_DIR}/UNH.csv', parse_dates=['date']).set_index('date')
unh.columns = ['UNH_close', 'UNH_volume']

# Horizontal peers (competitors)
horiz_tickers = ['CI', 'HUM', 'ELV', 'MOH']  # skip CNC (bad data)
horiz_dfs = {}
for t in horiz_tickers:
    df = pd.read_csv(f'{DATA_DIR}/{t}.csv', parse_dates=['date']).set_index('date')
    df.columns = [f'{t}_close', f'{t}_volume']
    horiz_dfs[t] = df

# Vertical peers (supply chain)
vert_tickers = ['HCA', 'CVS', 'MCK', 'LLY', 'ABBV']
vert_dfs = {}
for t in vert_tickers:
    df = pd.read_csv(f'{DATA_DIR}/{t}.csv', parse_dates=['date']).set_index('date')
    df.columns = [f'{t}_close', f'{t}_volume']
    vert_dfs[t] = df

# Macro
vix = pd.read_csv(f'{DATA_DIR}/VIX.csv', parse_dates=['date']).set_index('date')
vix.columns = ['VIX_close']
ixic = pd.read_csv(f'{DATA_DIR}/IXIC.csv', parse_dates=['date']).set_index('date')
ixic.columns = ['IXIC_close']

# Merge everything
all_data = unh.copy()
for df in list(horiz_dfs.values()) + list(vert_dfs.values()):
    all_data = all_data.join(df, how='left')
all_data = all_data.join(vix, how='left')
all_data = all_data.join(ixic, how='left')
all_data = all_data.ffill().dropna()

print(f"Combined dataset: {len(all_data)} trading days, {all_data.shape[1]} columns")
print(f"Date range: {all_data.index[0].date()} to {all_data.index[-1].date()}")

# ============================================================
# 2. CONSTRUCT 13-DIMENSIONAL MANIFOLD VARIABLES
# ============================================================
WINDOW = 60  # 60 trading days ≈ 3 months (your target horizon)

features = pd.DataFrame(index=all_data.index)

# --- LOCAL VARIABLES (UNH-specific) ---
# V1: UNH 60-day rolling return (trend)
features['unh_trend'] = all_data['UNH_close'].pct_change(WINDOW)

# V2: UNH 20-day realized volatility (annualized)
features['unh_vol_20d'] = all_data['UNH_close'].pct_change().rolling(20).std() * np.sqrt(252)

# V3: UNH 60-day realized volatility (annualized)
features['unh_vol_60d'] = all_data['UNH_close'].pct_change().rolling(60).std() * np.sqrt(252)

# V4: UNH RSI (14-day)
delta = all_data['UNH_close'].diff()
gain = delta.clip(lower=0).rolling(14).mean()
loss = (-delta.clip(upper=0)).rolling(14).mean()
rs = gain / loss
features['unh_rsi'] = 100 - (100 / (1 + rs))

# V5: UNH relative volume (current vs 60-day avg)
features['unh_rel_volume'] = all_data['UNH_volume'] / all_data['UNH_volume'].rolling(WINDOW).mean()

# V6: UNH price distance from 200-day SMA (%)
sma200 = all_data['UNH_close'].rolling(200).mean()
features['unh_sma200_dist'] = (all_data['UNH_close'] - sma200) / sma200

# --- GLOBAL VARIABLES (market-wide) ---
# V7: VIX level (absolute fear gauge)
features['vix_level'] = all_data['VIX_close']

# V8: VIX 20-day change (acceleration of fear)
features['vix_change_20d'] = all_data['VIX_close'].pct_change(20)

# V9: NASDAQ 60-day return (broad market trend)
features['nasdaq_trend'] = all_data['IXIC_close'].pct_change(WINDOW)

# V10: NASDAQ 20-day volatility
features['nasdaq_vol'] = all_data['IXIC_close'].pct_change().rolling(20).std() * np.sqrt(252)

# --- HORIZONTAL INTEGRATION (peer relative performance) ---
# V11: UNH vs managed care peers (relative strength)
peer_returns = pd.DataFrame()
for t in horiz_tickers:
    peer_returns[t] = all_data[f'{t}_close'].pct_change(WINDOW)
features['unh_vs_horiz_peers'] = features['unh_trend'] - peer_returns.mean(axis=1)

# V12: Horizontal peer dispersion (how spread out the sector is)
features['horiz_dispersion'] = peer_returns.std(axis=1)

# --- VERTICAL INTEGRATION (supply chain dynamics) ---
# V13: UNH vs vertical chain (relative strength vs hospitals/pharma/PBMs)
vert_returns = pd.DataFrame()
for t in vert_tickers:
    vert_returns[t] = all_data[f'{t}_close'].pct_change(WINDOW)
features['unh_vs_vert_chain'] = features['unh_trend'] - vert_returns.mean(axis=1)

# Drop NaN rows from rolling calculations
features = features.dropna()
print(f"\nManifold feature matrix: {features.shape[0]} windows x {features.shape[1]} dimensions")
print(f"Feature date range: {features.index[0].date()} to {features.index[-1].date()}")

# ============================================================
# 3. STANDARDIZE AND EMBED VIA UMAP
# ============================================================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(features.values)

# UMAP embedding: preserve both local and global structure
# n_neighbors=60 (one window length) for multi-scale topology
# min_dist=0.1 for moderate clustering (we want regime clusters)
reducer = umap.UMAP(
    n_components=3,  # 3D for rich topology
    n_neighbors=60,
    min_dist=0.1,
    metric='euclidean',
    random_state=42
)
embedding = reducer.fit_transform(X_scaled)

print(f"\nUMAP embedding shape: {embedding.shape}")

# ============================================================
# 4. HOMOTOPY-BASED REGIME MATCHING
# ============================================================
# The "current regime" is the last 60-day window
current_idx = -1
current_point = embedding[current_idx].reshape(1, -1)
current_features = X_scaled[current_idx].reshape(1, -1)

# Compute geodesic-approximated distances (Euclidean on the manifold embedding)
manifold_distances = cdist(current_point, embedding, metric='euclidean')[0]

# Also compute feature-space distances for validation
feature_distances = cdist(current_features, X_scaled, metric='euclidean')[0]

# Combined distance: weighted blend of manifold and feature space
# This is the "homotopy" distance — close in both topology AND raw features
combined_dist = 0.6 * (manifold_distances / manifold_distances.max()) + \
                0.4 * (feature_distances / feature_distances.max())

# Exclude the last 60 days (can't compute forward returns) and very recent period
# to avoid autocorrelation with current regime
exclusion_zone = 90  # exclude last 90 trading days
combined_dist[-exclusion_zone:] = np.inf

# Find top-K closest historical regimes
K = 10
closest_indices = np.argsort(combined_dist)[:K]

print("\n" + "=" * 80)
print("HOMOTOPY REGIME MATCHING RESULTS")
print("=" * 80)
print(f"\nCurrent date: {features.index[-1].date()}")
print(f"Current UNH price: ${all_data['UNH_close'].iloc[-1]:.2f}")

# Current feature values
print(f"\n--- Current Manifold Coordinates (standardized) ---")
for i, col in enumerate(features.columns):
    raw = features.iloc[-1][col]
    std = X_scaled[-1, i]
    pctile = percentileofscore(features[col].dropna(), raw)
    print(f"  {col:25s}: {raw:8.4f} (z={std:+.2f}, {pctile:.0f}th percentile)")

# ============================================================
# 5. ANALYZE FORWARD RETURNS FROM MATCHED REGIMES
# ============================================================
print(f"\n{'='*80}")
print(f"TOP {K} HISTORICAL REGIME MATCHES (sorted by homotopy distance)")
print(f"{'='*80}")

forward_windows = [21, 42, 63]  # 1, 2, 3 months
forward_labels = ['1-Month', '2-Month', '3-Month']

results = []
for rank, idx in enumerate(closest_indices):
    match_date = features.index[idx]
    dist = combined_dist[idx]
    
    # Get UNH price at match date
    match_price = all_data.loc[match_date, 'UNH_close']
    
    # Calculate forward returns
    fwd_returns = {}
    for fw, label in zip(forward_windows, forward_labels):
        # Find the actual date fw trading days later
        match_pos = all_data.index.get_loc(match_date)
        if match_pos + fw < len(all_data):
            future_price = all_data['UNH_close'].iloc[match_pos + fw]
            fwd_returns[label] = (future_price / match_price - 1) * 100
        else:
            fwd_returns[label] = None
    
    results.append({
        'rank': rank + 1,
        'date': match_date,
        'price': match_price,
        'distance': dist,
        **fwd_returns
    })
    
    print(f"\n  #{rank+1} | {match_date.date()} | UNH=${match_price:.2f} | dist={dist:.4f}")
    for label in forward_labels:
        ret = fwd_returns.get(label)
        if ret is not None:
            arrow = "↑" if ret > 0 else "↓"
            print(f"       {label} forward: {arrow} {ret:+.2f}%")

# ============================================================
# 6. STATISTICAL SUMMARY OF REGIME OUTCOMES
# ============================================================
results_df = pd.DataFrame(results)

print(f"\n{'='*80}")
print(f"REGIME OUTCOME STATISTICS (n={K} matched regimes)")
print(f"{'='*80}")

for label in forward_labels:
    valid = results_df[label].dropna()
    if len(valid) > 0:
        mean_ret = valid.mean()
        median_ret = valid.median()
        win_rate = (valid > 0).sum() / len(valid) * 100
        max_ret = valid.max()
        min_ret = valid.min()
        std_ret = valid.std()
        
        print(f"\n  {label} Forward Returns:")
        print(f"    Mean:     {mean_ret:+.2f}%")
        print(f"    Median:   {median_ret:+.2f}%")
        print(f"    Std Dev:  {std_ret:.2f}%")
        print(f"    Win Rate: {win_rate:.0f}%")
        print(f"    Best:     {max_ret:+.2f}%")
        print(f"    Worst:    {min_ret:+.2f}%")

# ============================================================
# 7. THESIS DETERMINATION
# ============================================================
print(f"\n{'='*80}")
print("THESIS DETERMINATION")
print(f"{'='*80}")

# Use 2-month (42 trading day) as primary horizon
primary_returns = results_df['2-Month'].dropna()
mean_2m = primary_returns.mean()
win_rate_2m = (primary_returns > 0).sum() / len(primary_returns) * 100

if mean_2m > 3 and win_rate_2m > 60:
    direction = "LONG"
    confidence = "HIGH"
elif mean_2m > 1 and win_rate_2m > 55:
    direction = "LONG"
    confidence = "MODERATE"
elif mean_2m < -3 and win_rate_2m < 40:
    direction = "SHORT"
    confidence = "HIGH"
elif mean_2m < -1 and win_rate_2m < 45:
    direction = "SHORT"
    confidence = "MODERATE"
else:
    direction = "NEUTRAL/LONG" if mean_2m > 0 else "NEUTRAL/SHORT"
    confidence = "LOW"

print(f"\n  Direction: {direction}")
print(f"  Confidence: {confidence}")
print(f"  Primary horizon: 2-month")
print(f"  Expected return: {mean_2m:+.2f}% (median: {primary_returns.median():+.2f}%)")
print(f"  Win rate: {win_rate_2m:.0f}%")

# Risk-reward
if mean_2m != 0:
    sharpe_like = mean_2m / primary_returns.std() if primary_returns.std() > 0 else 0
    print(f"  Reward/Risk ratio: {sharpe_like:.2f}")

# Save results for later use
results_df.to_csv('/home/user/workspace/regime_results.csv', index=False)
features.to_csv('/home/user/workspace/manifold_features.csv')

print(f"\n  Results saved to /home/user/workspace/regime_results.csv")
print(f"  Feature matrix saved to /home/user/workspace/manifold_features.csv")

