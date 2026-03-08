# nifty50-information-driven-bars

Implementation of Chapter 2 from **"Advances in Financial Machine Learning"** by Marcos Lopez de Prado, adapted for Indian NSE market data.

## What This Project Does

Compares the statistical properties of four different bar types constructed from 1-minute OHLCV data of 47 Nifty 50 stocks:

- **Time Bars** — standard daily OHLC (resample 1-min to daily)
- **Volume Bars** — new bar every X shares traded
- **Dollar Bars** — new bar every Rs. Y worth traded
- **Tick Bars** — new bar every N 1-min candles

Statistical tests performed on returns from each bar type:
1. **Jarque-Bera** — normality of return distribution
2. **Autocorrelation (ACF)** — serial dependence in returns
3. **Ljung-Box** — formal test for serial independence

## Key Results

| Bar Type | Median JB | Med |ACF lag-1| | % No Autocorrelation |
|----------|-----------|-------------------|----------------------|
| Time     | 311       | 0.0403            | 80.9%                |
| Volume   | 11.0M     | 0.0220            | 17.0%                |
| Dollar   | 11.2M     | 0.0233            | 12.8%                |
| Tick     | 12.8K     | 0.0256            | 85.1%                |

Time bars appear "cleaner" because daily resampling averages out intraday noise. Dollar and volume bars expose the true non-IID structure of returns — which is what ML models need to see.

## Output

Four figures are generated:

1. **Return Distributions** — Histogram with normal fit overlay per bar type
2. **Autocorrelation** — ACF bar plots with 95% confidence bands
3. **Daily Bar Count Stability** — Bar count over time with CV (coefficient of variation)
4. **Cross-Stock JB Comparison** — Jarque-Bera statistic across all 47 stocks

## How to Run

```bash
pip install pandas numpy scipy statsmodels matplotlib
python run_analysis.py
```

Results are saved to `results/`.

## Data

This project uses 1-minute OHLCV data for Nifty 50 stocks (not included in this repo due to size). Place your data files in:
```
historicaldata/equity/2024/minute/XXXX_SYMBOL.csv
```

Stock list: Download the Nifty 50 watchlist CSV from NSE India website.

## Project Structure

```
src/
  data_loader.py    # Load symbols and 1-min CSVs
  bar_builder.py    # Build Time/Volume/Dollar/Tick bars
run_analysis.py     # Main script — builds bars, runs tests, generates charts
results/
  statistical_summary.csv
  fig1_return_distributions.png
  fig2_autocorrelation.png
  fig3_bar_count_stability.png
  fig4_jb_comparison.png
```

## Reference

Lopez de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley. Chapter 2: Financial Data Structures.
