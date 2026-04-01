"""
Manifold V2: 16-Dimensional UMAP + Homotopy Regime Matching
=============================================================

Integrates the original 13 market features with 3 TDA features:
  V14: Persistent entropy of H1 (feedback loop disorder)
  V15: L2 norm of persistence landscape H1 (total topological signal)
  V16: Weighted bottleneck+Wasserstein distance (topological regime distance)

Then re-runs UMAP embedding + homotopy regime matching.
"""

import pandas as pd
import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import percentileofscore
from sklearn.preprocessing import StandardScaler
import umap
import warnings
warnings.filterwarnings('ignore')

DATA_DIR = '/home/user/workspace/finance_data'

# ============================================================
# 1. REBUILD ORIGINAL 13 FEATURES (same as v1)
# ============================================================
print("Building original 13-dim feature space...")

unh = pd.read_csv(f'{DATA_DIR}/UNH.csv', parse_dates=['date']).set_index('date')
unh.columns = ['UNH_close', 'UNH_volume']

horiz_tickers = ['CI', 'HUM', 'ELV', 'MOH']
vert_tickers = ['HCA', 'CVS', 'MCK', 'LLY', 'ABBV']

all_data = unh.copy()
for t in horiz_tickers + vert_tickers:
    df = pd.read_csv(f'{DATA_DIR}/{t}.csv', parse_dates=['date']).set_index('date')
    df.columns = [f'{t}_close', f'{t}_volume']
    all_data = all_data.join(df, how='left')

vix = pd.read_csv(f'{DATA_DIR}/VIX.csv', parse_dates=['date']).set_index('date')
vix.columns = ['VIX_close']
ixic = pd.read_csv(f'{DATA_DIR}/IXIC.csv', parse_dates=['date']).set_index('date')
ixic.columns = ['IXIC_close']
all_data = all_data.join(vix, how='left').join(ixic, how='left').ffill().dropna()

WINDOW = 60
features = pd.DataFrame(index=all_data.index)

# Local
features['unh_trend'] = all_data['UNH_close'].pct_change(WINDOW)
features['unh_vol_20d'] = all_data['UNH_close'].pct_change().rolling(20).std() * np.sqrt(252)
features['unh_vol_60d'] = all_data['UNH_close'].pct_change().rolling(60).std() * np.sqrt(252)
delta = all_data['UNH_close'].diff()
gain = delta.clip(lower=0).rolling(14).mean()
loss = (-delta.clip(upper=0)).rolling(14).mean()
features['unh_rsi'] = 100 - (100 / (1 + gain / loss))
features['unh_rel_volume'] = all_data['UNH_volume'] / all_data['UNH_volume'].rolling(WINDOW).mean()
sma200 = all_data['UNH_close'].rolling(200).mean()
features['unh_sma200_dist'] = (all_data['UNH_close'] - sma200) / sma200

# Global
features['vix_level'] = all_data['VIX_close']
features['vix_change_20d'] = all_data['VIX_close'].pct_change(20)
features['nasdaq_trend'] = all_data['IXIC_close'].pct_change(WINDOW)
features['nasdaq_vol'] = all_data['IXIC_close'].pct_change().rolling(20).std() * np.sqrt(252)

# Horizontal
peer_returns = pd.DataFrame({t: all_data[f'{t}_close'].pct_change(WINDOW) for t in horiz_tickers})
features['unh_vs_horiz_peers'] = features['unh_trend'] - peer_returns.mean(axis=1)
features['horiz_dispersion'] = peer_returns.std(axis=1)

# Vertical
vert_returns = pd.DataFrame({t: all_data[f'{t}_close'].pct_change(WINDOW) for t in vert_tickers})
features['unh_vs_vert_chain'] = features['unh_trend'] - vert_returns.mean(axis=1)

features = features.dropna()
print(f"  Original features: {features.shape}")

# ============================================================
# 2. LOAD AND MERGE TDA FEATURES
# ============================================================
print("Merging TDA features...")

tda = pd.read_csv('/home/user/workspace/tda_features.csv', parse_dates=['date']).set_index('date')
betti = pd.read_csv('/home/user/workspace/betti_curves.csv', parse_dates=['date']).set_index('date')

# Merge on date index
features_v2 = features.join(tda, how='inner')
features_v2 = features_v2.join(betti[['betti0_mean', 'betti1_max']], how='inner')

# Handle any NaN in TDA features (replace with median)
for col in ['pe_h1', 'landscape_l2_h1', 'topo_dist_weighted']:
    features_v2[col] = features_v2[col].fillna(features_v2[col].median())

# Also add b0_mean as it captures fragmentation (early warning)
# Rename for clarity
features_v2 = features_v2.rename(columns={
    'pe_h1': 'tda_persistent_entropy_h1',
    'landscape_l2_h1': 'tda_landscape_l2',
    'topo_dist_weighted': 'tda_topo_distance',
})

# Final feature set: 13 original + 3 TDA = 16 dimensions
feature_cols = [
    # Original 13
    'unh_trend', 'unh_vol_20d', 'unh_vol_60d', 'unh_rsi', 'unh_rel_volume', 'unh_sma200_dist',
    'vix_level', 'vix_change_20d', 'nasdaq_trend', 'nasdaq_vol',
    'unh_vs_horiz_peers', 'horiz_dispersion', 'unh_vs_vert_chain',
    # TDA 3
    'tda_persistent_entropy_h1', 'tda_landscape_l2', 'tda_topo_distance',
]

features_v2 = features_v2[feature_cols].dropna()
print(f"  V2 features: {features_v2.shape[0]} windows x {features_v2.shape[1]} dimensions")
print(f"  Date range: {features_v2.index[0].date()} to {features_v2.index[-1].date()}")

# ============================================================
# 3. UMAP EMBEDDING (16D → 3D)
# ============================================================
print("\nRunning UMAP on 16D manifold...")

scaler = StandardScaler()
X_scaled = scaler.fit_transform(features_v2.values)

reducer = umap.UMAP(
    n_components=3,
    n_neighbors=60,
    min_dist=0.1,
    metric='euclidean',
    random_state=42
)
embedding = reducer.fit_transform(X_scaled)
print(f"  UMAP embedding: {embedding.shape}")

# ============================================================
# 4. HOMOTOPY REGIME MATCHING
# ============================================================
print("\nRunning homotopy regime matching...")

current_idx = -1
current_point = embedding[current_idx].reshape(1, -1)
current_features = X_scaled[current_idx].reshape(1, -1)

manifold_distances = cdist(current_point, embedding, metric='euclidean')[0]
feature_distances = cdist(current_features, X_scaled, metric='euclidean')[0]

combined_dist = 0.6 * (manifold_distances / manifold_distances.max()) + \
                0.4 * (feature_distances / feature_distances.max())

exclusion_zone = 90
combined_dist[-exclusion_zone:] = np.inf

K = 10
closest_indices = np.argsort(combined_dist)[:K]

# ============================================================
# 5. FORWARD RETURN ANALYSIS
# ============================================================
print(f"\n{'='*80}")
print(f"V2 MANIFOLD REGIME MATCHING (16-Dimensional: 13 Market + 3 TDA)")
print(f"{'='*80}")
print(f"\nCurrent date: {features_v2.index[-1].date()}")
print(f"Current UNH price: ${all_data['UNH_close'].iloc[-1]:.2f}")

# Feature percentiles
print(f"\n--- Feature Percentiles (Current vs All History) ---")
for i, col in enumerate(feature_cols):
    raw = features_v2.iloc[-1][col]
    pctl = percentileofscore(features_v2[col].dropna(), raw)
    marker = " ⚠" if (pctl <= 10 or pctl >= 90) else ""
    print(f"  {col:35s}: {pctl:5.1f}th pctl{marker}")

# Forward returns
forward_windows = [21, 42, 63]
forward_labels = ['1-Month', '2-Month', '3-Month']

print(f"\n--- Top {K} Matched Regimes ---")
results = []
for rank, idx in enumerate(closest_indices):
    match_date = features_v2.index[idx]
    match_price = all_data.loc[match_date, 'UNH_close']
    dist = combined_dist[idx]
    
    fwd_returns = {}
    for fw, label in zip(forward_windows, forward_labels):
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
    
    # TDA features at match point
    tda_vals = features_v2.loc[match_date, ['tda_persistent_entropy_h1', 'tda_landscape_l2', 'tda_topo_distance']]
    
    print(f"\n  #{rank+1} | {match_date.date()} | UNH=${match_price:.2f} | dist={dist:.4f}")
    print(f"       PE_H1={tda_vals.iloc[0]:.4f}  L2={tda_vals.iloc[1]:.4f}  TopoDist={tda_vals.iloc[2]:.4f}")
    for label in forward_labels:
        ret = fwd_returns.get(label)
        if ret is not None:
            arrow = "↑" if ret > 0 else "↓"
            print(f"       {label}: {arrow} {ret:+.2f}%")

results_df = pd.DataFrame(results)

# ============================================================
# 6. OUTCOME STATISTICS
# ============================================================
print(f"\n{'='*80}")
print(f"V2 OUTCOME STATISTICS (n={K})")
print(f"{'='*80}")

for label in forward_labels:
    valid = results_df[label].dropna()
    if len(valid) > 0:
        mean_ret = valid.mean()
        median_ret = valid.median()
        win_rate = (valid > 0).sum() / len(valid) * 100
        std_ret = valid.std()
        
        print(f"\n  {label}:")
        print(f"    Mean: {mean_ret:+.2f}% | Median: {median_ret:+.2f}% | WinRate: {win_rate:.0f}% | StdDev: {std_ret:.2f}%")

# Compare V1 vs V2
print(f"\n{'='*80}")
print("V1 vs V2 COMPARISON")
print(f"{'='*80}")

v1_results = pd.read_csv('/home/user/workspace/regime_results.csv')

for label in forward_labels:
    v1_mean = v1_results[label].dropna().mean()
    v2_mean = results_df[label].dropna().mean()
    v1_wr = (v1_results[label].dropna() > 0).sum() / len(v1_results[label].dropna()) * 100
    v2_wr = (results_df[label].dropna() > 0).sum() / len(results_df[label].dropna()) * 100
    print(f"  {label}: V1 mean={v1_mean:+.2f}% WR={v1_wr:.0f}% → V2 mean={v2_mean:+.2f}% WR={v2_wr:.0f}%")

# Thesis
primary = results_df['2-Month'].dropna()
mean_2m = primary.mean()
win_rate_2m = (primary > 0).sum() / len(primary) * 100

if mean_2m > 3 and win_rate_2m > 60:
    direction, confidence = "LONG", "HIGH"
elif mean_2m > 1 and win_rate_2m > 55:
    direction, confidence = "LONG", "MODERATE"
elif mean_2m < -3 and win_rate_2m < 40:
    direction, confidence = "SHORT", "HIGH"
elif mean_2m < -1 and win_rate_2m < 45:
    direction, confidence = "SHORT", "MODERATE"
else:
    direction = "NEUTRAL/LONG" if mean_2m > 0 else "NEUTRAL/SHORT"
    confidence = "LOW"

print(f"\n  V2 THESIS: {direction} (Confidence: {confidence})")
print(f"  2-Month Expected: {mean_2m:+.2f}% | Win Rate: {win_rate_2m:.0f}%")

# Save
results_df.to_csv('/home/user/workspace/regime_results_v2.csv', index=False)
features_v2.to_csv('/home/user/workspace/manifold_features_v2.csv')

print(f"\n  Results → /home/user/workspace/regime_results_v2.csv")
print(f"  Features → /home/user/workspace/manifold_features_v2.csv")
