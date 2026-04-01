"""
UNH Fundamental Analysis — DCF, Earnings Events, Integrated Thesis
===================================================================
"""
import pandas as pd
import numpy as np
import json

# ============================================================
# 1. DCF MODEL — 3 SCENARIOS
# ============================================================
print("=" * 70)
print("UNH 3-SCENARIO DCF ANALYSIS")
print("=" * 70)

# Historical data (from finance_financials)
hist = {
    'year':    [2021,       2022,       2023,       2024,       2025],
    'revenue': [287597e6,   324162e6,   371622e6,   400278e6,   447567e6],
    'fcf':     [19889e6,    23404e6,    25682e6,    20705e6,    16075e6],
    'ebitda':  [27073e6,    31835e6,    36330e6,    28076e6,    23060e6],
    'ni':      [17285e6,    20120e6,    22381e6,    14405e6,    12056e6],
    'eps':     [18.33,      21.54,      24.12,      15.64,      13.23],
    'shares':  [943e6,      934e6,      928e6,      929e6,      910e6],
}

# Consensus estimates
consensus = {
    2026: {'eps': 22.85, 'revenue': 441917e6, 'fcf': 16989e6},
    2027: {'eps': 25.57, 'revenue': 456160e6, 'fcf': 16265e6},
    2028: {'eps': 29.33, 'revenue': 482280e6, 'fcf': 19047e6},
}

# Current market data
CURRENT_PRICE = 261.79
SHARES = 910e6  # million shares
MARKET_CAP = CURRENT_PRICE * SHARES
TOTAL_DEBT = 78389e6
CASH = 24365e6
EV = MARKET_CAP + TOTAL_DEBT - CASH

print(f"\nCurrent: ${CURRENT_PRICE} | Mkt Cap: ${MARKET_CAP/1e9:.1f}B | EV: ${EV/1e9:.1f}B")
print(f"Trailing EPS: $13.23 (FY2025) | P/E: {CURRENT_PRICE/13.23:.1f}x")
print(f"Consensus FY2026 EPS: $22.85 | Fwd P/E: {CURRENT_PRICE/22.85:.1f}x")

# --- DCF Setup ---
WACC_BASE = 0.09  # 9% WACC
TERMINAL_GROWTH = 0.03  # 3% terminal growth
PROJECTION_YEARS = 5

def run_dcf(label, rev_growth_rates, fcf_margins, wacc, terminal_g, terminal_multiple=None):
    """Simple 2-stage DCF: explicit projection + terminal value."""
    projected_fcf = []
    rev = hist['revenue'][-1]  # Start from 2025 revenue
    
    for i in range(PROJECTION_YEARS):
        rev *= (1 + rev_growth_rates[i])
        fcf = rev * fcf_margins[i]
        projected_fcf.append(fcf)
    
    # Terminal value (Gordon Growth or EV/EBITDA exit multiple)
    if terminal_multiple:
        terminal_ebitda = projected_fcf[-1] / fcf_margins[-1] * 0.055  # rough EBITDA proxy
        terminal_value = terminal_ebitda * terminal_multiple
    else:
        terminal_value = projected_fcf[-1] * (1 + terminal_g) / (wacc - terminal_g)
    
    # Discount
    pv_fcf = sum(fcf / (1 + wacc)**(i+1) for i, fcf in enumerate(projected_fcf))
    pv_terminal = terminal_value / (1 + wacc)**PROJECTION_YEARS
    
    enterprise_value = pv_fcf + pv_terminal
    equity_value = enterprise_value - TOTAL_DEBT + CASH
    per_share = equity_value / SHARES
    
    upside = (per_share / CURRENT_PRICE - 1) * 100
    
    print(f"\n  {label}:")
    print(f"    Rev growth: {[f'{g:.1%}' for g in rev_growth_rates]}")
    print(f"    FCF margins: {[f'{m:.1%}' for m in fcf_margins]}")
    print(f"    WACC: {wacc:.1%} | Terminal g: {terminal_g:.1%}")
    print(f"    PV(FCF): ${pv_fcf/1e9:.1f}B | PV(Terminal): ${pv_terminal/1e9:.1f}B")
    print(f"    Implied EV: ${enterprise_value/1e9:.1f}B")
    print(f"    Implied price: ${per_share:.0f} ({upside:+.1f}% vs current)")
    
    return per_share

# BULL CASE: Management delivers on turnaround, Optum margins recover, MA stabilizes
bull = run_dcf(
    "BULL — Turnaround Succeeds",
    rev_growth_rates=[0.00, 0.04, 0.06, 0.07, 0.07],  # Flat 2026, accelerating
    fcf_margins=[0.038, 0.045, 0.052, 0.055, 0.058],    # FCF margin recovery to 2022-2023 levels
    wacc=0.085, terminal_g=0.035
)

# BASE CASE: Consensus trajectory, moderate execution
base = run_dcf(
    "BASE — Consensus Path",
    rev_growth_rates=[-0.01, 0.03, 0.05, 0.05, 0.05],  # Slight rev decline in 2026 (membership loss)
    fcf_margins=[0.038, 0.040, 0.042, 0.044, 0.046],    # Gradual FCF improvement
    wacc=0.09, terminal_g=0.03
)

# BEAR CASE: MCR stays elevated, MA funding cuts deepen, Optum restructuring drags
bear = run_dcf(
    "BEAR — Structural Headwinds Persist",
    rev_growth_rates=[-0.03, 0.00, 0.02, 0.03, 0.03],   # Membership contraction, slow recovery
    fcf_margins=[0.032, 0.033, 0.035, 0.037, 0.038],     # FCF stays compressed
    wacc=0.10, terminal_g=0.025
)

print(f"\n  PROBABILITY-WEIGHTED: Bull 20%, Base 50%, Bear 30%")
weighted = 0.20 * bull + 0.50 * base + 0.30 * bear
upside_wt = (weighted / CURRENT_PRICE - 1) * 100
print(f"  Weighted fair value: ${weighted:.0f} ({upside_wt:+.1f}% vs ${CURRENT_PRICE})")

# ============================================================
# 2. EARNINGS EVENT MAPPING
# ============================================================
print(f"\n{'='*70}")
print("EARNINGS EVENT MAP — REGIME MATCH CONTAMINATION CHECK")
print(f"{'='*70}")

# Earnings dates from the data
earnings_dates = [
    ('2026-04-21', 'Q1 2026', 'UPCOMING — consensus EPS $6.48'),
    ('2026-01-27', 'Q4 2025', 'EPS $2.11 beat $2.09, rev miss, stock -0.2%'),
    ('2025-10-28', 'Q3 2025', 'EPS $2.92 beat $2.75, stock flat'),
    ('2025-07-29', 'Q2 2025', 'EPS $4.08 MISS $4.84, stock -7.5%'),
    ('2025-04-17', 'Q1 2025', 'EPS $7.20 miss $7.27, rev miss $2B, stock -22.4%'),
    ('2025-01-16', 'Q4 2024', 'EPS $6.81 beat $6.71, stock -6.0%'),
    ('2024-10-15', 'Q3 2024', 'EPS $7.15 beat $7.02, stock -8.1%'),
    ('2024-07-16', 'Q2 2024', 'EPS $6.80 beat $6.65, stock +6.5%'),
    ('2024-04-16', 'Q1 2024', 'EPS $6.91 beat $6.63, stock +5.2%'),
]

# V3 regime matches
v3_matches = pd.read_csv('/home/user/workspace/regime_results_v3.csv', parse_dates=['date'])

print("\nChecking if regime matches fall within ±10 trading days of an earnings event:")
earnings_timestamps = [pd.Timestamp(d[0]) for d in earnings_dates]

for _, match in v3_matches.iterrows():
    match_date = match['date']
    contaminated = False
    for ed, period, desc in earnings_dates:
        ed_ts = pd.Timestamp(ed)
        gap = abs((match_date - ed_ts).days)
        if gap <= 15:  # within ~10 trading days
            contaminated = True
            print(f"\n  ⚠ MATCH #{int(match['rank'])} ({match_date.date()}) — {gap} days from {period} earnings")
            print(f"    Earnings: {desc}")
            print(f"    Forward returns may be DISTORTED by earnings reaction, not pure regime signal")
            break
    if not contaminated:
        print(f"\n  ✓ Match #{int(match['rank'])} ({match_date.date()}) — Clean (no nearby earnings)")

# ============================================================
# 3. KEY FUNDAMENTAL SIGNALS FROM TRANSCRIPT
# ============================================================
print(f"\n{'='*70}")
print("KEY FUNDAMENTAL SIGNALS (Q4 2025 Earnings Call)")
print(f"{'='*70}")

signals = [
    ("GUIDANCE", "FY2026 adj EPS >$17.75 (8.6% growth from $16.35 FY2025)"),
    ("MA MEMBERSHIP", "Expects -1.3M to -1.4M MA members in 2026 (intentional repricing)"),
    ("MEDICAID", "Expects -565K to -715K Medicaid members (eligibility + state exit)"),
    ("COMMERCIAL", "Total membership contraction of 2.3M-2.8M across all UHC"),
    ("MCR", "2026E MCR 88.8% ±50bps (improving from 89.1% in 2025)"),
    ("MEDICARE TREND", "2026 medical cost trend expectation: 10% (elevated)"),
    ("OPTUM HEALTH", "Narrowed provider network ~20%, reduced risk membership ~15%"),
    ("OPTUM RX", "800+ new customer relationships, 95%+ on full rebate pass-through"),
    ("AI INVESTMENT", "$1.5B AI investment planned in 2026, $1B OpEx savings expected"),
    ("CASH FLOW", "2026E operating cash flow >$18B (1.1x net income)"),
    ("LEVERAGE", "Target 40% debt-to-capital by year-end 2026"),
    ("CMS RATES", "2027 Advance Notice 'doesn't reflect reality' — lobbying for higher rates"),
    ("NEXT EARNINGS", "Q1 2026 reports April 21, 2026 — 21 DAYS FROM NOW"),
]

for category, detail in signals:
    print(f"  [{category:18s}] {detail}")

# ============================================================
# 4. INTEGRATED THESIS SYNTHESIS
# ============================================================
print(f"\n{'='*70}")
print("INTEGRATED THESIS — MANIFOLD + FUNDAMENTALS")
print(f"{'='*70}")

print("""
THE MANIFOLD SAYS SHORT. HERE'S WHAT THE FUNDAMENTALS ADD:

SUPPORTING THE SHORT (manifold-aligned):
  • EPS collapsed from $24.12 (2023) → $13.23 (2025) — 45% decline
  • FCF declined from $25.7B (2023) → $16.1B (2025) — 37% decline
  • Optum Health operating income: -$2.8B in Q4 2025 (massive loss)
  • Membership intentionally shrinking 2.3-2.8M in 2026
  • 10% Medicare cost trend vs minimal CMS rate increases
  • Earnings on April 21 could be a catalyst if Q1 disappoints
  • 5 of 10 regime matches are contaminated by earnings events
    → Post-earnings volatility may have amplified the forward declines

CHALLENGING THE SHORT (fundamentals push back):
  • At $262, stock is trading at 11.5x forward FY2026 EPS of $22.85
  • This is the cheapest UNH has been on forward P/E in over a decade
  • Management guiding to 8.6% EPS growth despite membership declines
  • MCR improving from 89.1% → 88.8% (margin recovery underway)
  • $1B in AI-driven OpEx savings is structural, not one-time
  • Weighted DCF fair value = ${weighted:.0f} ({upside_wt:+.1f}% vs current)
  • The 2019 and 2015 regime matches (which had similar Takens topology)
    resulted in +29% and +8% 2-month returns respectively

SYNTHESIS:
  The manifold correctly identifies this as a stress regime. But the 
  fundamentals suggest the stock may be overshooting to the downside.
  The current 11.5x forward P/E implies the market expects the 
  turnaround to fail — which contradicts management's track record
  (UNH has beaten EPS consensus in 5 of last 7 quarters).

  THESIS REFINEMENT: SHORT-TERM SHORT, MEDIUM-TERM LONG
  • Month 1: Expect volatility around April 21 earnings
  • Month 2-3: If earnings confirm MCR improvement + Optum stabilization,
    the regime likely transitions and the stock re-rates toward fair value
  • If earnings disappoint, the manifold's -10% to -18% 2-month signal
    remains in play

RISK/REWARD MATRIX:
  Entry SHORT at current $262:
    Target: $220 (-16%) if April earnings miss
    Stop: $290 (+11%) if April earnings strongly beat
    Risk/Reward: 1.5:1 for the short
  
  Entry LONG after earnings clarity (late April):
    Target: ${weighted:.0f} ({upside_wt:+.1f}%) over 6-12 months
    Stop: $200 (-24%) if structural deterioration confirmed
    Risk/Reward: favorable for the long
""".format(weighted=weighted, upside_wt=upside_wt))

# Save the analysis
output = {
    'dcf': {
        'bull': round(bull, 0),
        'base': round(base, 0),
        'bear': round(bear, 0),
        'weighted': round(weighted, 0),
        'upside_pct': round(upside_wt, 1),
    },
    'earnings_next': '2026-04-21',
    'consensus_eps_q1': 6.48,
    'fwd_pe': round(CURRENT_PRICE / 22.85, 1),
    'trailing_pe': round(CURRENT_PRICE / 13.23, 1),
    'key_risks': [
        'April 21 earnings — 21 days away',
        'MCR trend: 10% medical cost growth',
        'CMS 2027 rate decision',
        'DOJ antitrust investigation',
        'Optum Health restructuring execution',
    ],
    'signals': signals,
}

with open('/home/user/workspace/fundamental_analysis.json', 'w') as f:
    json.dump(output, f, indent=2, default=str)

print("\nSaved to /home/user/workspace/fundamental_analysis.json")
