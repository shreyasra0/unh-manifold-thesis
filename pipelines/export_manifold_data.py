"""Export UMAP embedding + metadata as JSON for the Three.js visualization"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from scipy.spatial.distance import cdist
from scipy.stats import percentileofscore
import umap
import json
import warnings
warnings.filterwarnings('ignore')

DATA_DIR = '/home/user/workspace/finance_data'

# Rebuild the manifold (same params as before)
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
features['vix_level'] = all_data['VIX_close']
features['vix_change_20d'] = all_data['VIX_close'].pct_change(20)
features['nasdaq_trend'] = all_data['IXIC_close'].pct_change(WINDOW)
features['nasdaq_vol'] = all_data['IXIC_close'].pct_change().rolling(20).std() * np.sqrt(252)
peer_returns = pd.DataFrame({t: all_data[f'{t}_close'].pct_change(WINDOW) for t in horiz_tickers})
features['unh_vs_horiz_peers'] = features['unh_trend'] - peer_returns.mean(axis=1)
features['horiz_dispersion'] = peer_returns.std(axis=1)
vert_returns = pd.DataFrame({t: all_data[f'{t}_close'].pct_change(WINDOW) for t in vert_tickers})
features['unh_vs_vert_chain'] = features['unh_trend'] - vert_returns.mean(axis=1)
features = features.dropna()

scaler = StandardScaler()
X_scaled = scaler.fit_transform(features.values)

reducer = umap.UMAP(n_components=3, n_neighbors=60, min_dist=0.1, metric='euclidean', random_state=42)
embedding = reducer.fit_transform(X_scaled)

# Compute distances from current
current_point = embedding[-1].reshape(1, -1)
current_features = X_scaled[-1].reshape(1, -1)
manifold_distances = cdist(current_point, embedding, metric='euclidean')[0]
feature_distances = cdist(current_features, X_scaled, metric='euclidean')[0]
combined_dist = 0.6 * (manifold_distances / manifold_distances.max()) + 0.4 * (feature_distances / feature_distances.max())

# Forward returns for each point
forward_returns_21 = []
forward_returns_63 = []
for i, date in enumerate(features.index):
    pos = all_data.index.get_loc(date)
    price = all_data['UNH_close'].iloc[pos]
    
    r21 = None
    if pos + 21 < len(all_data):
        r21 = round((all_data['UNH_close'].iloc[pos + 21] / price - 1) * 100, 2)
    
    r63 = None
    if pos + 63 < len(all_data):
        r63 = round((all_data['UNH_close'].iloc[pos + 63] / price - 1) * 100, 2)
    
    forward_returns_21.append(r21)
    forward_returns_63.append(r63)

# Top 10 matches (excluding last 90 days)
combined_dist_copy = combined_dist.copy()
combined_dist_copy[-90:] = np.inf
top_10_indices = np.argsort(combined_dist_copy)[:10]

# Downsample for performance: every 3rd point + all top matches + current
keep_indices = set(range(0, len(features), 3))
keep_indices.update(top_10_indices.tolist())
keep_indices.add(len(features) - 1)
keep_indices = sorted(keep_indices)

# Build JSON
points = []
for i in keep_indices:
    date = features.index[i]
    price = all_data.loc[date, 'UNH_close']
    
    is_current = (i == len(features) - 1)
    is_match = i in top_10_indices
    match_rank = list(top_10_indices).index(i) + 1 if is_match else None
    
    point = {
        'x': round(float(embedding[i, 0]), 4),
        'y': round(float(embedding[i, 1]), 4),
        'z': round(float(embedding[i, 2]), 4),
        'date': date.strftime('%Y-%m-%d'),
        'price': round(float(price), 2),
        'dist': round(float(combined_dist[i]), 4),
        'fwd21': forward_returns_21[i],
        'fwd63': forward_returns_63[i],
        'isCurrent': is_current,
        'isMatch': is_match,
        'matchRank': match_rank,
        'vix': round(float(all_data.loc[date, 'VIX_close']), 1),
        'rsi': round(float(features.loc[date, 'unh_rsi']), 1),
        'trend': round(float(features.loc[date, 'unh_trend'] * 100), 2),
    }
    points.append(point)

# Current regime percentiles for the side panel
current_pctiles = {}
for col in features.columns:
    current_pctiles[col] = round(percentileofscore(features[col].dropna(), features[col].iloc[-1]), 1)

output = {
    'points': points,
    'currentPercentiles': current_pctiles,
    'featureNames': list(features.columns),
    'stats': {
        'totalPoints': len(features),
        'displayedPoints': len(points),
        'matchCount': 10,
        'currentDate': features.index[-1].strftime('%Y-%m-%d'),
        'currentPrice': round(float(all_data['UNH_close'].iloc[-1]), 2),
        'mean1m': round(float(np.mean([forward_returns_21[i] for i in top_10_indices if forward_returns_21[i] is not None])), 2),
        'mean3m': round(float(np.mean([forward_returns_63[i] for i in top_10_indices if forward_returns_63[i] is not None])), 2),
        'winRate1m': round(sum(1 for i in top_10_indices if forward_returns_21[i] and forward_returns_21[i] > 0) / 10 * 100),
        'winRate3m': round(sum(1 for i in top_10_indices if forward_returns_63[i] and forward_returns_63[i] > 0) / sum(1 for i in top_10_indices if forward_returns_63[i] is not None) * 100),
    }
}

with open('/home/user/workspace/manifold_data.json', 'w') as f:
    json.dump(output, f)

print(f"Exported {len(points)} points ({len(features)} total, downsampled)")
print(f"Top 10 match dates: {[features.index[i].strftime('%Y-%m-%d') for i in top_10_indices]}")
