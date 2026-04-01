"""Export V3 manifold data for the interactive 3D visualization."""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from scipy.spatial.distance import cdist
from scipy.stats import percentileofscore
import umap, json, warnings
warnings.filterwarnings('ignore')

DATA_DIR = '/home/user/workspace/finance_data'

features_v3 = pd.read_csv('/home/user/workspace/manifold_features_v3.csv', parse_dates=['date'], index_col='date')
results_v3 = pd.read_csv('/home/user/workspace/regime_results_v3.csv', parse_dates=['date'])
betti = pd.read_csv('/home/user/workspace/betti_curves.csv', parse_dates=['date']).set_index('date')

unh = pd.read_csv(f'{DATA_DIR}/UNH.csv', parse_dates=['date']).set_index('date')
unh.columns = ['UNH_close', 'UNH_volume']
vix_data = pd.read_csv(f'{DATA_DIR}/VIX.csv', parse_dates=['date']).set_index('date')
vix_data.columns = ['VIX_close']
all_data = unh.join(vix_data, how='left').ffill().dropna()

# Re-run UMAP
scaler = StandardScaler()
X_scaled = scaler.fit_transform(features_v3.values)
reducer = umap.UMAP(n_components=3, n_neighbors=60, min_dist=0.1, metric='euclidean', random_state=42)
embedding = reducer.fit_transform(X_scaled)

# Distances
cp = embedding[-1].reshape(1, -1)
cf = X_scaled[-1].reshape(1, -1)
md = cdist(cp, embedding, metric='euclidean')[0]
fd = cdist(cf, X_scaled, metric='euclidean')[0]
cd = 0.6 * (md / md.max()) + 0.4 * (fd / fd.max())

# Forward returns
fwd21 = []; fwd63 = []
for i, date in enumerate(features_v3.index):
    if date in all_data.index:
        pos = all_data.index.get_loc(date)
        p = all_data['UNH_close'].iloc[pos]
        fwd21.append(round((all_data['UNH_close'].iloc[pos+21]/p-1)*100, 2) if pos+21 < len(all_data) else None)
        fwd63.append(round((all_data['UNH_close'].iloc[pos+63]/p-1)*100, 2) if pos+63 < len(all_data) else None)
    else:
        fwd21.append(None); fwd63.append(None)

# Top 10
cd_copy = cd.copy(); cd_copy[-90:] = np.inf
top10 = np.argsort(cd_copy)[:10]

# Downsample
keep = set(range(0, len(features_v3), 3))
keep.update(top10.tolist())
keep.add(len(features_v3) - 1)
keep = sorted(keep)

points = []
for i in keep:
    date = features_v3.index[i]
    price = all_data.loc[date, 'UNH_close'] if date in all_data.index else 0
    vix = all_data.loc[date, 'VIX_close'] if date in all_data.index else 0
    b0 = round(float(betti.loc[date, 'betti0_mean']), 2) if date in betti.index else 0
    b1 = round(float(betti.loc[date, 'betti1_max']), 0) if date in betti.index else 0
    
    points.append({
        'x': round(float(embedding[i,0]), 4), 'y': round(float(embedding[i,1]), 4), 'z': round(float(embedding[i,2]), 4),
        'date': date.strftime('%Y-%m-%d'), 'price': round(float(price), 2),
        'dist': round(float(cd[i]), 4),
        'fwd21': fwd21[i], 'fwd63': fwd63[i],
        'isCurrent': i == len(features_v3)-1,
        'isMatch': i in top10,
        'matchRank': list(top10).index(i)+1 if i in top10 else None,
        'vix': round(float(vix), 1),
        'rsi': round(float(features_v3.iloc[i]['unh_rsi']), 1),
        'trend': round(float(features_v3.iloc[i]['unh_trend']*100), 2),
        'pe_h1': round(float(features_v3.iloc[i]['takens_pe_h1']), 3),
        'l2_h1': round(float(features_v3.iloc[i]['takens_l2_h1']), 5),
        'total_h1': round(float(features_v3.iloc[i]['takens_total_h1']), 4),
        'b0': b0, 'b1': b1,
    })

# Percentiles
pctiles = {}
for col in features_v3.columns:
    pctiles[col] = round(percentileofscore(features_v3[col].dropna(), features_v3[col].iloc[-1]), 1)

# Load V1/V2 for comparison
v1 = pd.read_csv('/home/user/workspace/regime_results.csv')
v2 = pd.read_csv('/home/user/workspace/regime_results_v2.csv')

output = {
    'points': points,
    'currentPercentiles': pctiles,
    'featureNames': list(features_v3.columns),
    'stats': {
        'totalPoints': len(features_v3), 'displayedPoints': len(points), 'matchCount': 10,
        'currentDate': features_v3.index[-1].strftime('%Y-%m-%d'),
        'currentPrice': round(float(all_data['UNH_close'].iloc[-1]), 2),
        'v3_mean1m': round(float(results_v3['1-Month'].dropna().mean()), 2),
        'v3_mean2m': round(float(results_v3['2-Month'].dropna().mean()), 2),
        'v3_mean3m': round(float(results_v3['3-Month'].dropna().mean()), 2),
        'v3_wr1m': round(float((results_v3['1-Month'].dropna() > 0).mean() * 100)),
        'v3_wr2m': round(float((results_v3['2-Month'].dropna() > 0).mean() * 100)),
        'v3_wr3m': round(float((results_v3['3-Month'].dropna() > 0).mean() * 100)),
        'v2_mean1m': round(float(v2['1-Month'].dropna().mean()), 2),
        'v2_mean2m': round(float(v2['2-Month'].dropna().mean()), 2),
        'v2_mean3m': round(float(v2['3-Month'].dropna().mean()), 2),
        'v2_wr1m': round(float((v2['1-Month'].dropna() > 0).mean() * 100)),
        'v2_wr2m': round(float((v2['2-Month'].dropna() > 0).mean() * 100)),
        'v2_wr3m': round(float((v2['3-Month'].dropna() > 0).mean() * 100)),
        'v1_mean1m': round(float(v1['1-Month'].dropna().mean()), 2),
        'v1_mean2m': round(float(v1['2-Month'].dropna().mean()), 2),
        'v1_mean3m': round(float(v1['3-Month'].dropna().mean()), 2),
        'v1_wr1m': round(float((v1['1-Month'].dropna() > 0).mean() * 100)),
        'v1_wr2m': round(float((v1['2-Month'].dropna() > 0).mean() * 100)),
        'v1_wr3m': round(float((v1['3-Month'].dropna() > 0).mean() * 100)),
        'dimensions': '18D (13 Market + 2 Corr TDA + 3 Takens TDA)',
    }
}

with open('/home/user/workspace/manifold-viz/data.json', 'w') as f:
    json.dump(output, f)
print(f"Exported {len(points)} points for V3")
