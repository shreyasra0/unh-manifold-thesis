# UNH Manifold Regime Analysis

**Topological Data Analysis + Manifold Learning for Investment Thesis Construction**

An 18-dimensional manifold embedding combining market features, cross-correlation persistent homology, and Takens delay-coordinate attractor topology to identify regime matches and construct a data-driven investment thesis on UnitedHealth Group (UNH).

## Live Demo

[Interactive 3D Manifold Visualization](https://www.perplexity.ai/computer/a/unh-manifold-regime-analysis-0lZBPTG9TGO8mXJF9HXM3g)

## Methodology

### 1. Feature Construction (18 dimensions)

**13 Market Features:**
- Local: UNH 60d trend, 20d/60d volatility, RSI, relative volume, SMA200 distance
- Global: VIX level, VIX change, NASDAQ trend, NASDAQ volatility
- Horizontal: UNH vs managed care peers (CI, HUM, ELV, MOH) relative strength + dispersion
- Vertical: UNH vs supply chain (HCA, CVS, MCK, LLY, ABBV) relative strength

**2 Correlation TDA Features:**
- Persistent entropy of H1 from 10-stock cross-correlation Vietoris-Rips complex
- L2 norm of persistence landscape from correlation topology

**3 Takens Attractor TDA Features:**
- Persistent entropy of H1 from UNH delay-coordinate embedding (lags: 1d, 5d, 20d, 60d)
- L2 norm of persistence landscape from Takens attractor
- Total H1 persistence (sum of barcode lifetimes)

### 2. Manifold Embedding

UMAP projects the 18D feature space into 3D while preserving both local neighborhoods and global topology. Each point represents a 60-day rolling window.

### 3. Homotopy Regime Matching

Weighted blend of geodesic distance (on the UMAP manifold) and Euclidean distance (in the original feature space) identifies the 10 closest historical regimes to the current state. Forward returns from these matches inform the thesis.

### 4. Sensitivity Analysis

Tested across 4 parameterizations:
- 30-day window, 60-day baseline, 90-day window, exclude-2025

Result: 2/4 confirm the short thesis. The signal depends on March 2025 regime data. Pre-2025 analogs (Oct 2019, Dec 2015) led to recoveries, not collapses.

### 5. Fundamental Overlay

3-scenario DCF (bull $542, base $324, bear $172) with probability-weighted fair value of $322. Current price of $262 implies 11.5x forward P/E — cheapest in a decade. April 21, 2026 earnings is the binary catalyst.

## Key Finding

The manifold identifies UNH as being in a topological stress regime (27 H1 loops in the Takens attractor, 97.5th percentile). Sensitivity analysis reveals this regime is historically unprecedented outside of March 2025. The thesis is:

- **Short-term (1 month): LONG bias** — all parameterizations agree on a near-term bounce
- **Post-earnings: Data-dependent** — April 21 earnings resolves whether this is a 2019-type dip (long) or 2025-type structural break (short)

## Project Structure

```
├── manifold-viz/          # Interactive Three.js 3D visualization
├── pipelines/             # Python analysis scripts (run sequentially)
│   ├── manifold_regime.py       # V1: 13D manifold + regime matching
│   ├── persistent_homology.py   # V2: Correlation Vietoris-Rips TDA
│   ├── takens_fast.py           # V3: Takens delay embedding TDA
│   ├── manifold_v3.py           # V3: 18D integrated manifold
│   ├── sensitivity_and_backtest.py  # Robustness + strategy backtest
│   └── fundamental_analysis.py  # DCF, earnings, integrated thesis
├── results/               # Output CSVs and JSONs
├── finance_data/          # Raw OHLCV price data (2011-2026)
└── README.md
```

## Requirements

```
pip install numpy pandas scikit-learn umap-learn ripser persim scipy
```

## Disclaimer

This is research and analysis only, not personalized financial advice. Consult a qualified financial advisor before making investment decisions.
