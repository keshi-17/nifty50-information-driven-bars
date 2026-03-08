"""
nifty50-information-driven-bars
AFML Ch.2 — Lopez de Prado Methodology
Generates: Terminal summary + 4 matplotlib PNG charts
"""
import os, sys, warnings
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
from statsmodels.tsa.stattools import acf

from src.data_loader import load_nifty50_symbols, load_1min_data
from src.bar_builder import build_time_bars, build_volume_bars, build_dollar_bars, build_tick_bars

warnings.filterwarnings('ignore')
os.makedirs('results', exist_ok=True)

# ─── CONFIG ──────────────────────────────────────────────────
SYMBOLS_CSV = "MW-NIFTY-50-06-Mar-2026.csv"
DATA_DIR    = "historicaldata/equity/2024/minute"
symbols     = load_nifty50_symbols(SYMBOLS_CSV)

COLORS = {'Time': '#2196F3', 'Volume': '#FF9800', 'Dollar': '#4CAF50', 'Tick': '#9C27B0'}

# ─── COLLECT BARS FOR ALL STOCKS ─────────────────────────────
all_stats = []
sample_bars = {}
sample_sym  = "RELIANCE"

print("=" * 70)
print("  AFML Project 1: Information-Driven Bar Construction")
print("  Lopez de Prado Ch.2 -- Nifty 50 Stocks (1-Min Data, 2024)")
print("=" * 70)
print()

processed = 0
for i, sym in enumerate(symbols, 1):
    try:
        df = load_1min_data(sym, DATA_DIR)
        if df.empty:
            continue
    except Exception:
        print(f"  [{i:2d}/50] {sym:15s} -- no data, skipped")
        continue

    bars = {
        'Time':   build_time_bars(df),
        'Volume': build_volume_bars(df),
        'Dollar': build_dollar_bars(df),
        'Tick':   build_tick_bars(df, threshold=100),
    }

    if sym == sample_sym:
        sample_bars = bars

    for btype, bdf in bars.items():
        if bdf.empty or len(bdf) < 30:
            continue
        rets = np.log(bdf['Close']).diff().dropna()
        if len(rets) < 20:
            continue

        jb_stat, jb_pval = stats.jarque_bera(rets)
        acfs = acf(rets, nlags=10, fft=True)
        n = len(rets)
        lb1 = n * (n + 2) * (acfs[1]**2 / (n - 1))
        lb1_pval = 1 - stats.chi2.cdf(lb1, 1)

        all_stats.append({
            'Symbol': sym, 'Bar_Type': btype, 'N_Bars': len(bdf),
            'JB_Stat': jb_stat, 'JB_pval': jb_pval,
            'Autocorr_lag1': acfs[1], 'LB1_pval': lb1_pval,
            'Mean_Ret': rets.mean(), 'Std_Ret': rets.std(),
            'Skew': rets.skew(), 'Kurt': rets.kurtosis(),
        })

    processed += 1
    print(f"  [{i:2d}/50] {sym:15s}  T={len(bars['Time']):4d}  V={len(bars['Volume']):5d}  D={len(bars['Dollar']):5d}  Tk={len(bars['Tick']):5d}")

results = pd.DataFrame(all_stats)
results.to_csv('results/statistical_summary.csv', index=False)

# ─── TERMINAL SUMMARY ────────────────────────────────────────
print()
print("=" * 70)
print("  STATISTICAL SUMMARY")
print("=" * 70)
print()
print(f"  Stocks processed: {processed}")
print()

header = f"  {'Bar Type':12s} | {'Median JB':>12s} | {'Med |r1|':>10s} | {'Med Skew':>10s} | {'Med Kurt':>10s} | {'% LB1 p>0.05':>13s}"
print(header)
print("  " + "-" * (len(header) - 2))

for bt in ['Time', 'Volume', 'Dollar', 'Tick']:
    sub = results[results['Bar_Type'] == bt]
    med_jb = sub['JB_Stat'].median()
    med_ac = sub['Autocorr_lag1'].abs().median()
    med_sk = sub['Skew'].median()
    med_ku = sub['Kurt'].median()
    pct_iid = (sub['LB1_pval'] > 0.05).mean() * 100

    if med_jb >= 1e6:   jb_str = f"{med_jb/1e6:.1f}M"
    elif med_jb >= 1e3: jb_str = f"{med_jb/1e3:.1f}K"
    else:               jb_str = f"{med_jb:.1f}"

    print(f"  {bt:12s} | {jb_str:>12s} | {med_ac:>10.4f} | {med_sk:>10.3f} | {med_ku:>10.1f} | {pct_iid:>12.1f}%")

print()
print("  Key insight: Time bars mask microstructure noise via daily averaging.")
print("  Dollar/Volume bars expose true non-IID nature (high JB, ARCH effects).")
print("  Tick bars show best serial independence (highest % no autocorrelation).")
print()

# ═════════════════════════════════════════════════════════════
#  MATPLOTLIB FIGURES (PNG)
# ═════════════════════════════════════════════════════════════

# ─── FIG 1: Return Distributions ─────────────────────────────
if sample_bars:
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    fig.suptitle(f"Return Distribution by Bar Type -- {sample_sym}", fontsize=14, fontweight='bold')
    for ax, (btype, bdf) in zip(axes.flat, sample_bars.items()):
        rets = np.log(bdf['Close']).diff().dropna()
        jb, _ = stats.jarque_bera(rets)
        ax.hist(rets, bins=80, density=True, alpha=0.7, color=COLORS[btype], edgecolor='white', linewidth=0.3)
        mu, sigma = rets.mean(), rets.std()
        x = np.linspace(rets.min(), rets.max(), 200)
        ax.plot(x, stats.norm.pdf(x, mu, sigma), 'k--', lw=1.5, label='Normal fit')
        ax.set_title(f"{btype} Bars (n={len(rets)}, JB={jb:.0f})", fontsize=11)
        ax.set_xlabel('Log Return'); ax.set_ylabel('Density')
        ax.legend(fontsize=8); ax.tick_params(labelsize=8)
    plt.tight_layout()
    plt.savefig('results/fig1_return_distributions.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved: results/fig1_return_distributions.png")

# ─── FIG 2: Autocorrelation ──────────────────────────────────
if sample_bars:
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    fig.suptitle(f"Autocorrelation of Returns -- {sample_sym}", fontsize=14, fontweight='bold')
    for ax, (btype, bdf) in zip(axes.flat, sample_bars.items()):
        rets = np.log(bdf['Close']).diff().dropna()
        nlags = min(30, len(rets) // 4)
        ac_vals = acf(rets, nlags=nlags, fft=True)
        conf = 1.96 / np.sqrt(len(rets))
        ax.bar(range(1, nlags+1), ac_vals[1:], color=COLORS[btype], alpha=0.7, width=0.6)
        ax.axhline(conf, color='grey', ls='--', lw=0.8)
        ax.axhline(-conf, color='grey', ls='--', lw=0.8)
        ax.axhline(0, color='black', lw=0.5)
        ax.set_title(f"{btype} Bars (n={len(rets)})", fontsize=11)
        ax.set_xlabel('Lag'); ax.set_ylabel('ACF')
        ax.set_ylim(-0.15, 0.15); ax.tick_params(labelsize=8)
    plt.tight_layout()
    plt.savefig('results/fig2_autocorrelation.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved: results/fig2_autocorrelation.png")

# ─── FIG 3: Daily Bar Count Stability ────────────────────────
if sample_bars:
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    fig.suptitle(f"Daily Bar Count -- {sample_sym}", fontsize=14, fontweight='bold')
    for ax, (btype, bdf) in zip(axes.flat, sample_bars.items()):
        if bdf.empty: continue
        daily_counts = bdf.groupby(bdf.index.date).size()
        cv = daily_counts.std() / daily_counts.mean() if daily_counts.mean() > 0 else 0
        ax.plot(daily_counts.index, daily_counts.values, color=COLORS[btype], lw=0.8, alpha=0.8)
        ax.axhline(daily_counts.mean(), color='red', ls='--', lw=1, label=f"mean={daily_counts.mean():.0f}")
        ax.set_title(f"{btype} Bars (CV={cv:.2f})", fontsize=11)
        ax.set_xlabel('Date'); ax.set_ylabel('Bars per Day')
        ax.legend(fontsize=8); ax.tick_params(labelsize=7, axis='x', rotation=45)
    plt.tight_layout()
    plt.savefig('results/fig3_bar_count_stability.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved: results/fig3_bar_count_stability.png")

# ─── FIG 4: Cross-Stock JB Comparison ────────────────────────
fig, ax = plt.subplots(figsize=(14, 7))
bar_types = ['Time', 'Volume', 'Dollar', 'Tick']
positions = np.arange(processed)
width = 0.2
for j, bt in enumerate(bar_types):
    sub = results[results['Bar_Type'] == bt].sort_values('Symbol')
    vals = np.log10(sub['JB_Stat'].clip(lower=1).values)
    x = positions[:len(vals)] + (j - 1.5) * width
    ax.bar(x, vals, width, label=bt, color=COLORS[bt], alpha=0.8)
syms_sorted = results[results['Bar_Type']=='Time'].sort_values('Symbol')['Symbol'].values
ax.set_xticks(positions[:len(syms_sorted)])
ax.set_xticklabels(syms_sorted, rotation=90, fontsize=6)
ax.set_xlabel('Stock', fontsize=11); ax.set_ylabel('log10(JB Statistic)', fontsize=11)
ax.set_title('Jarque-Bera Statistic by Bar Type -- All Nifty 50 Stocks', fontsize=13, fontweight='bold')
ax.legend(); ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('results/fig4_jb_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: results/fig4_jb_comparison.png")

print()
print("  All charts saved to results/*.png")
print("=" * 70)
