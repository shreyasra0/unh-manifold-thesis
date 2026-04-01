"""
Sensitivity Analysis + Two-Phase Strategy Backtest
====================================================

Part 1: Test robustness across 4 parameterizations:
  A) Original V3 (60-day window) — baseline
  B) 30-day window — shorter regime detection
  C) 90-day window — longer regime detection
  D) Exclude 2025 — does the thesis hold on pre-2025 data alone?

Part 2: Backtest two-phase strategy:
  Phase 1: Short at regime entry, cover after 21 trading days (expected bounce)
  Phase 2: Re-enter short after bounce, hold for 42 more trading days (expected collapse)
  Net P&L = Phase1 loss + Phase2 gain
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
# LOAD BASE DATA
# ============================================================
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

# Load TDA features (interpolated, from V3)
tda_v2 = pd.read_csv('/home/user/workspace/tda_features.csv', parse_dates=['date'], index_col='date')
tda_v3_takens = pd.read_csv('/home/user/workspace/tda_v3_takens.csv', parse_dates=['date'], index_col='date')

def build_features(window, data=all_data):
    """Build the 13 market features with a given window size."""
    features = pd.DataFrame(index=data.index)
    features['unh_trend'] = data['UNH_close'].pct_change(window)
    features['unh_vol_20d'] = data['UNH_close'].pct_change().rolling(20).std() * np.sqrt(252)
    features['unh_vol_60d'] = data['UNH_close'].pct_change().rolling(window).std() * np.sqrt(252)
    delta = data['UNH_close'].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    features['unh_rsi'] = 100 - (100 / (1 + gain / loss))
    features['unh_rel_volume'] = data['UNH_volume'] / data['UNH_volume'].rolling(window).mean()
    sma200 = data['UNH_close'].rolling(200).mean()
    features['unh_sma200_dist'] = (data['UNH_close'] - sma200) / sma200
    features['vix_level'] = data['VIX_close']
    features['vix_change_20d'] = data['VIX_close'].pct_change(20)
    features['nasdaq_trend'] = data['IXIC_close'].pct_change(window)
    features['nasdaq_vol'] = data['IXIC_close'].pct_change().rolling(20).std() * np.sqrt(252)
    peer_returns = pd.DataFrame({t: data[f'{t}_close'].pct_change(window) for t in horiz_tickers})
    features['unh_vs_horiz_peers'] = features['unh_trend'] - peer_returns.mean(axis=1)
    features['horiz_dispersion'] = peer_returns.std(axis=1)
    vert_returns = pd.DataFrame({t: data[f'{t}_close'].pct_change(window) for t in vert_tickers})
    features['unh_vs_vert_chain'] = features['unh_trend'] - vert_returns.mean(axis=1)
    return features.dropna()

def add_tda_features(features):
    """Merge TDA features onto market features."""
    tda_corr = tda_v2[['pe_h1', 'landscape_l2_h1']].rename(columns={
        'pe_h1': 'corr_pe_h1', 'landscape_l2_h1': 'corr_l2_h1'
    })
    tda_tak = tda_v3_takens[['takens_pe_h1', 'takens_l2_h1', 'takens_total_h1']]
    
    merged = features.join(tda_corr, how='left').join(tda_tak, how='left')
    for col in ['corr_pe_h1', 'corr_l2_h1', 'takens_pe_h1', 'takens_l2_h1', 'takens_total_h1']:
        merged[col] = merged[col].interpolate(method='linear').fillna(merged[col].median())
    return merged.dropna()

def run_regime_matching(features_df, exclusion_zone=90, K=10, exclude_year=None):
    """Run UMAP + homotopy regime matching. Returns results DataFrame."""
    if exclude_year:
        # Split: fit on all data, but only match against pre-exclude_year
        all_features = features_df.copy()
        current_features_row = all_features.iloc[-1:]
        
        # Only consider matches from before the excluded year
        mask = all_features.index.year < exclude_year
        candidate_features = all_features[mask]
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(features_df.values)
    
    reducer = umap.UMAP(n_components=3, n_neighbors=min(60, len(features_df)//4), 
                         min_dist=0.1, metric='euclidean', random_state=42)
    embedding = reducer.fit_transform(X_scaled)
    
    current_point = embedding[-1].reshape(1, -1)
    current_feat = X_scaled[-1].reshape(1, -1)
    
    manifold_dist = cdist(current_point, embedding, metric='euclidean')[0]
    feature_dist = cdist(current_feat, X_scaled, metric='euclidean')[0]
    combined = 0.6 * (manifold_dist / manifold_dist.max()) + 0.4 * (feature_dist / feature_dist.max())
    
    # Exclusion zone
    combined[-exclusion_zone:] = np.inf
    
    # If excluding a year, also exclude all of that year and after (except current)
    if exclude_year:
        for i, date in enumerate(features_df.index):
            if date.year >= exclude_year and i != len(features_df) - 1:
                combined[i] = np.inf
    
    closest = np.argsort(combined)[:K]
    
    # Forward returns
    results = []
    for rank, idx in enumerate(closest):
        match_date = features_df.index[idx]
        if match_date not in all_data.index:
            continue
        match_price = all_data.loc[match_date, 'UNH_close']
        
        fwd = {}
        for fw, label in [(21, '1M'), (42, '2M'), (63, '3M')]:
            pos = all_data.index.get_loc(match_date)
            if pos + fw < len(all_data):
                fwd[label] = (all_data['UNH_close'].iloc[pos + fw] / match_price - 1) * 100
            else:
                fwd[label] = None
        
        results.append({
            'rank': rank + 1, 'date': match_date, 'price': match_price,
            'year': match_date.year, **fwd
        })
    
    return pd.DataFrame(results)

# ============================================================
# PART 1: SENSITIVITY ANALYSIS
# ============================================================
print("=" * 80)
print("SENSITIVITY ANALYSIS — ROBUSTNESS ACROSS PARAMETERIZATIONS")
print("=" * 80)

configs = [
    ("A: V3 Baseline (60d window)", 60, False, None),
    ("B: Short Window (30d)", 30, False, None),
    ("C: Long Window (90d)", 90, False, None),
    ("D: Exclude 2025 Entirely", 60, False, 2025),
]

all_results = {}

for label, window, _, exclude_year in configs:
    print(f"\n{'─'*60}")
    print(f"  {label}")
    print(f"{'─'*60}")
    
    feat = build_features(window)
    feat = add_tda_features(feat)
    
    results = run_regime_matching(feat, exclusion_zone=90, K=10, exclude_year=exclude_year)
    all_results[label] = results
    
    # Summary
    year_dist = results['year'].value_counts().to_dict()
    print(f"  Match date distribution: {year_dist}")
    
    for period in ['1M', '2M', '3M']:
        valid = results[period].dropna()
        if len(valid) > 0:
            mean = valid.mean()
            wr = (valid > 0).sum() / len(valid) * 100
            print(f"  {period}: mean={mean:+.2f}%  WR={wr:.0f}%  (n={len(valid)})")

# ============================================================
# SENSITIVITY COMPARISON TABLE
# ============================================================
print(f"\n{'='*80}")
print("SENSITIVITY COMPARISON TABLE")
print(f"{'='*80}")
print(f"\n  {'Config':45s} {'1M Mean':>10} {'2M Mean':>10} {'3M Mean':>10} {'2M WR':>8} {'Match Years':>20}")
print(f"  {'─'*105}")

for label, results in all_results.items():
    m1 = results['1M'].dropna().mean() if len(results['1M'].dropna()) > 0 else float('nan')
    m2 = results['2M'].dropna().mean() if len(results['2M'].dropna()) > 0 else float('nan')
    m3 = results['3M'].dropna().mean() if len(results['3M'].dropna()) > 0 else float('nan')
    wr2 = (results['2M'].dropna() > 0).sum() / max(len(results['2M'].dropna()), 1) * 100
    
    years = sorted(results['year'].unique())
    year_str = ', '.join(str(y) for y in years)
    
    print(f"  {label:45s} {m1:+9.2f}% {m2:+9.2f}% {m3:+9.2f}% {wr2:7.0f}% {year_str:>20}")

# Robustness verdict
print(f"\n  ROBUSTNESS VERDICT:")
short_confirmed = 0
total_configs = len(all_results)
for label, results in all_results.items():
    m2 = results['2M'].dropna().mean()
    wr2 = (results['2M'].dropna() > 0).sum() / max(len(results['2M'].dropna()), 1) * 100
    if m2 < -3 and wr2 < 40:
        short_confirmed += 1
        print(f"    ✓ {label}: SHORT confirmed (2M mean={m2:+.1f}%, WR={wr2:.0f}%)")
    else:
        print(f"    ✗ {label}: SHORT NOT confirmed (2M mean={m2:+.1f}%, WR={wr2:.0f}%)")

print(f"\n  {short_confirmed}/{total_configs} parameterizations confirm the short thesis")

# ============================================================
# PART 2: TWO-PHASE STRATEGY BACKTEST
# ============================================================
print(f"\n{'='*80}")
print("TWO-PHASE STRATEGY BACKTEST")
print(f"{'='*80}")

print("""
Strategy Rules:
  Phase 1 (Days 1-21): SHORT at regime entry → cover after 21 trading days
    Expected outcome: LOSS (bounce), but capped by the cover
  Phase 2 (Days 22-63): RE-ENTER SHORT at day 21 price → hold to day 63
    Expected outcome: GAIN (post-bounce collapse)
  
  The thesis is that the bounce is temporary and the subsequent decline 
  more than compensates for the Phase 1 loss.
""")

# Use V3 baseline matches
baseline_results = all_results["A: V3 Baseline (60d window)"]

print(f"  {'Match':8s} {'Date':12s} {'Entry$':>8s} {'Day21$':>8s} {'Day63$':>8s} {'Ph1 P&L':>10s} {'Ph2 P&L':>10s} {'Net P&L':>10s} {'Net %':>8s}")
print(f"  {'─'*90}")

phase1_pnl = []
phase2_pnl = []
net_pnl = []
net_pct = []

for _, row in baseline_results.iterrows():
    match_date = row['date']
    if match_date not in all_data.index:
        continue
    
    pos = all_data.index.get_loc(match_date)
    entry_price = all_data['UNH_close'].iloc[pos]
    
    # Phase 1: Short from entry to day 21
    if pos + 21 < len(all_data):
        day21_price = all_data['UNH_close'].iloc[pos + 21]
        p1 = (entry_price - day21_price) / entry_price * 100  # Short P&L
    else:
        day21_price = None
        p1 = None
    
    # Phase 2: Short from day 21 to day 63
    if pos + 63 < len(all_data) and day21_price is not None:
        day63_price = all_data['UNH_close'].iloc[pos + 63]
        p2 = (day21_price - day63_price) / day21_price * 100  # Short P&L
    else:
        day63_price = None
        p2 = None
    
    # Net
    if p1 is not None and p2 is not None:
        # Combined: assume $100 notional per phase
        net = p1 + p2  # Simplified: equal allocation per phase
        phase1_pnl.append(p1)
        phase2_pnl.append(p2)
        net_pnl.append(net)
        net_pct.append(net)
        
        p1_str = f"{p1:+.2f}%"
        p2_str = f"{p2:+.2f}%"
        net_str = f"{net:+.2f}%"
        
        print(f"  #{int(row['rank']):2d}     {match_date.strftime('%Y-%m-%d'):12s} ${entry_price:7.2f} ${day21_price:7.2f} ${day63_price:7.2f} {p1_str:>10s} {p2_str:>10s} {net_str:>10s} {net:>+7.2f}%")
    else:
        print(f"  #{int(row['rank']):2d}     {match_date.strftime('%Y-%m-%d'):12s} ${entry_price:7.2f}  {'N/A':>8s}  {'N/A':>8s}  {'N/A':>10s}  {'N/A':>10s}  {'N/A':>10s}  {'N/A':>8s}")

# Statistics
if len(net_pnl) > 0:
    p1_arr = np.array(phase1_pnl)
    p2_arr = np.array(phase2_pnl)
    net_arr = np.array(net_pnl)
    
    print(f"\n  {'─'*90}")
    print(f"\n  PHASE 1 (Short days 1-21):")
    print(f"    Mean: {p1_arr.mean():+.2f}% | Win Rate: {(p1_arr > 0).sum()/len(p1_arr)*100:.0f}% | Worst: {p1_arr.min():+.2f}%")
    
    print(f"\n  PHASE 2 (Short days 22-63):")
    print(f"    Mean: {p2_arr.mean():+.2f}% | Win Rate: {(p2_arr > 0).sum()/len(p2_arr)*100:.0f}% | Best: {p2_arr.max():+.2f}%")
    
    print(f"\n  NET STRATEGY:")
    print(f"    Mean: {net_arr.mean():+.2f}%")
    print(f"    Median: {np.median(net_arr):+.2f}%")
    print(f"    Win Rate: {(net_arr > 0).sum()/len(net_arr)*100:.0f}%")
    print(f"    Best: {net_arr.max():+.2f}%")
    print(f"    Worst: {net_arr.min():+.2f}%")
    print(f"    Std Dev: {net_arr.std():.2f}%")
    
    sharpe = net_arr.mean() / net_arr.std() if net_arr.std() > 0 else 0
    print(f"    Sharpe-like: {sharpe:.2f}")
    
    # Max drawdown within the strategy
    max_dd = min(p1_arr.min(), net_arr.min())
    print(f"    Max single-trade drawdown: {max_dd:+.2f}%")
    
    # Alternative: Phase 2 only (skip the bounce, enter short at day 21)
    print(f"\n  ALTERNATIVE — PHASE 2 ONLY (Wait for bounce, then short):")
    print(f"    Mean: {p2_arr.mean():+.2f}%")
    print(f"    Win Rate: {(p2_arr > 0).sum()/len(p2_arr)*100:.0f}%")
    print(f"    Sharpe-like: {p2_arr.mean()/p2_arr.std() if p2_arr.std() > 0 else 0:.2f}")

# Save all results
import json
output = {
    'sensitivity': {},
    'backtest': {
        'phase1_mean': round(float(p1_arr.mean()), 2) if len(phase1_pnl) > 0 else None,
        'phase2_mean': round(float(p2_arr.mean()), 2) if len(phase2_pnl) > 0 else None,
        'net_mean': round(float(net_arr.mean()), 2) if len(net_pnl) > 0 else None,
        'net_winrate': round(float((net_arr > 0).sum()/len(net_arr)*100), 0) if len(net_pnl) > 0 else None,
        'sharpe': round(float(sharpe), 2) if len(net_pnl) > 0 else None,
    }
}

for label, results in all_results.items():
    m2 = results['2M'].dropna().mean()
    wr2 = (results['2M'].dropna() > 0).sum() / max(len(results['2M'].dropna()), 1) * 100
    years = sorted(results['year'].unique().tolist())
    output['sensitivity'][label] = {
        'mean_2m': round(float(m2), 2),
        'wr_2m': round(float(wr2), 0),
        'match_years': years,
        'short_confirmed': m2 < -3 and wr2 < 40,
    }

with open('/home/user/workspace/sensitivity_backtest.json', 'w') as f:
    json.dump(output, f, indent=2, default=str)

print(f"\n\nSaved to /home/user/workspace/sensitivity_backtest.json")
