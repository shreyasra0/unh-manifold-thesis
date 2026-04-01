"""
Manifold V3: 18-Dimensional — Market + Correlation TDA + Takens TDA
====================================================================

Combines:
  - 13 original market features
  - 2 best from V2 correlation TDA (PE_H1, L2_H1)  
  - 3 from V3 Takens attractor TDA (PE_H1, L2_H1, Total_H1)

= 18 dimensions total.

The Takens features add the single-stock attractor geometry that the
correlation approach missed. We keep 2 correlation features because
they capture inter-stock topology which Takens doesn't directly measure.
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
# 1. LOAD ALL FEATURE SOURCES
# ============================================================
print("Loading feature sources...")

# Original market features (13D)
features_base = pd.read_csv('/home/user/workspace/manifold_features_v2.csv', 
                            parse_dates=['date'], index_col='date')
# Keep only the 13 original market columns
market_cols = [
    'unh_trend', 'unh_vol_20d', 'unh_vol_60d', 'unh_rsi', 'unh_rel_volume', 'unh_sma200_dist',
    'vix_level', 'vix_change_20d', 'nasdaq_trend', 'nasdaq_vol',
    'unh_vs_horiz_peers', 'horiz_dispersion', 'unh_vs_vert_chain',
]
market_features = features_base[market_cols]

# V2 correlation TDA (2 best features)
tda_v2 = pd.read_csv('/home/user/workspace/tda_features.csv', parse_dates=['date'], index_col='date')
tda_v2_cols = tda_v2[['pe_h1', 'landscape_l2_h1']].rename(columns={
    'pe_h1': 'corr_pe_h1',
    'landscape_l2_h1': 'corr_l2_h1',
})

# V3 Takens TDA (3 features — sampled at step=5, need to interpolate)
tda_v3 = pd.read_csv('/home/user/workspace/tda_v3_takens.csv', parse_dates=['date'], index_col='date')
tda_v3_cols = tda_v3[['takens_pe_h1', 'takens_l2_h1', 'takens_total_h1']]

# Merge all
features_v3 = market_features.copy()
features_v3 = features_v3.join(tda_v2_cols, how='left')
features_v3 = features_v3.join(tda_v3_cols, how='left')

# Interpolate Takens features (they were computed every 5th day)
for col in ['takens_pe_h1', 'takens_l2_h1', 'takens_total_h1']:
    features_v3[col] = features_v3[col].interpolate(method='linear')

# Fill remaining NaN with median
features_v3 = features_v3.fillna(features_v3.median())
features_v3 = features_v3.dropna()

all_feature_cols = market_cols + ['corr_pe_h1', 'corr_l2_h1', 'takens_pe_h1', 'takens_l2_h1', 'takens_total_h1']
features_v3 = features_v3[all_feature_cols]

print(f"V3 feature matrix: {features_v3.shape[0]} windows x {features_v3.shape[1]} dimensions")
print(f"Date range: {features_v3.index[0].date()} to {features_v3.index[-1].date()}")

# ============================================================
# 2. UMAP 18D → 3D
# ============================================================
print("\nRunning UMAP on 18D manifold...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(features_v3.values)

reducer = umap.UMAP(n_components=3, n_neighbors=60, min_dist=0.1, metric='euclidean', random_state=42)
embedding = reducer.fit_transform(X_scaled)
print(f"  Embedding: {embedding.shape}")

# ============================================================
# 3. HOMOTOPY REGIME MATCHING
# ============================================================
print("\nRunning homotopy regime matching...")

current_point = embedding[-1].reshape(1, -1)
current_features = X_scaled[-1].reshape(1, -1)

manifold_dist = cdist(current_point, embedding, metric='euclidean')[0]
feature_dist = cdist(current_features, X_scaled, metric='euclidean')[0]
combined_dist = 0.6 * (manifold_dist / manifold_dist.max()) + 0.4 * (feature_dist / feature_dist.max())

combined_dist[-90:] = np.inf

K = 10
closest = np.argsort(combined_dist)[:K]

# ============================================================
# 4. FORWARD RETURNS
# ============================================================
unh = pd.read_csv(f'{DATA_DIR}/UNH.csv', parse_dates=['date']).set_index('date')
unh.columns = ['UNH_close', 'UNH_volume']
all_data = unh.copy()

forward_windows = [21, 42, 63]
forward_labels = ['1-Month', '2-Month', '3-Month']

print(f"\n{'='*80}")
print(f"V3 MANIFOLD REGIME MATCHING (18D: 13 Market + 2 Corr TDA + 3 Takens TDA)")
print(f"{'='*80}")
print(f"\nCurrent date: {features_v3.index[-1].date()}")
print(f"Current UNH price: ${all_data['UNH_close'].iloc[-1]:.2f}")

# Feature percentiles
print(f"\n--- All 18 Feature Percentiles ---")
for i, col in enumerate(all_feature_cols):
    raw = features_v3.iloc[-1][col]
    pctl = percentileofscore(features_v3[col].dropna(), raw)
    marker = " ⚠" if (pctl <= 10 or pctl >= 90) else ""
    print(f"  {col:35s}: {pctl:5.1f}th{marker}")

# Regime matches
print(f"\n--- Top {K} Matched Regimes ---")
results = []
for rank, idx in enumerate(closest):
    match_date = features_v3.index[idx]
    if match_date not in all_data.index:
        continue
    match_price = all_data.loc[match_date, 'UNH_close']
    
    fwd = {}
    for fw, label in zip(forward_windows, forward_labels):
        pos = all_data.index.get_loc(match_date)
        if pos + fw < len(all_data):
            fwd[label] = (all_data['UNH_close'].iloc[pos + fw] / match_price - 1) * 100
        else:
            fwd[label] = None
    
    results.append({'rank': rank + 1, 'date': match_date, 'price': match_price, 'distance': combined_dist[idx], **fwd})
    
    # Show Takens features
    takens_vals = features_v3.loc[match_date, ['takens_pe_h1', 'takens_l2_h1', 'takens_total_h1']]
    print(f"\n  #{rank+1} | {match_date.date()} | UNH=${match_price:.2f} | dist={combined_dist[idx]:.4f}")
    print(f"       Takens: PE={takens_vals.iloc[0]:.3f}  L2={takens_vals.iloc[1]:.5f}  Total={takens_vals.iloc[2]:.4f}")
    for label in forward_labels:
        ret = fwd.get(label)
        if ret is not None:
            print(f"       {label}: {'↑' if ret > 0 else '↓'} {ret:+.2f}%")

results_df = pd.DataFrame(results)

# ============================================================
# 5. STATISTICS + COMPARISON
# ============================================================
print(f"\n{'='*80}")
print("V3 OUTCOME STATISTICS")
print(f"{'='*80}")

for label in forward_labels:
    valid = results_df[label].dropna()
    if len(valid) > 0:
        print(f"\n  {label}: Mean={valid.mean():+.2f}% | Median={valid.median():+.2f}% | WR={((valid > 0).sum() / len(valid) * 100):.0f}% | Std={valid.std():.2f}%")

# Compare all versions
v1 = pd.read_csv('/home/user/workspace/regime_results.csv')
v2 = pd.read_csv('/home/user/workspace/regime_results_v2.csv')

print(f"\n{'='*80}")
print("V1 vs V2 vs V3 COMPARISON")
print(f"{'='*80}")
print(f"  {'Metric':20s} {'V1 (13D)':>12} {'V2 (16D)':>12} {'V3 (18D)':>12}")
print(f"  {'-'*60}")

for label in forward_labels:
    v1m = v1[label].dropna().mean()
    v2m = v2[label].dropna().mean()
    v3m = results_df[label].dropna().mean()
    print(f"  {label+' Mean':20s} {v1m:+11.2f}% {v2m:+11.2f}% {v3m:+11.2f}%")
    
    v1w = (v1[label].dropna() > 0).mean() * 100
    v2w = (v2[label].dropna() > 0).mean() * 100
    v3w = (results_df[label].dropna() > 0).mean() * 100
    print(f"  {label+' WinRate':20s} {v1w:11.0f}% {v2w:11.0f}% {v3w:11.0f}%")

# Thesis
primary = results_df['2-Month'].dropna()
mean_2m = primary.mean()
wr_2m = (primary > 0).sum() / len(primary) * 100

if mean_2m > 3 and wr_2m > 60: direction, conf = "LONG", "HIGH"
elif mean_2m > 1 and wr_2m > 55: direction, conf = "LONG", "MODERATE"
elif mean_2m < -3 and wr_2m < 40: direction, conf = "SHORT", "HIGH"
elif mean_2m < -1 and wr_2m < 45: direction, conf = "SHORT", "MODERATE"
else: direction, conf = "NEUTRAL/LONG" if mean_2m > 0 else "NEUTRAL/SHORT", "LOW"

print(f"\n  V3 THESIS: {direction} (Confidence: {conf})")
print(f"  2-Month Expected: {mean_2m:+.2f}% | Win Rate: {wr_2m:.0f}%")

# Save
results_df.to_csv('/home/user/workspace/regime_results_v3.csv', index=False)
features_v3.to_csv('/home/user/workspace/manifold_features_v3.csv')
print(f"\n  Saved → regime_results_v3.csv, manifold_features_v3.csv")
