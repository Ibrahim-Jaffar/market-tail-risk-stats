# Testing the Normal Distribution Assumption on Stock Returns

An empirical statistics project testing whether daily equity returns (NASDAQ Composite, 2021-12-31 to 2026-12-30) actually behave like a Normal distribution, and measuring what happens when a simple Normal risk threshold is tested out-of-sample.

## Questions Tested

1. **Do extreme crashes happen too often?** Compares observed $>2\sigma, >3\sigma, >4\sigma,$ and $>5\sigma$ days against Normal $Z$-table predictions, alongside skewness, excess kurtosis, the Jarque-Bera test, and a Normal Q-Q plot.
2. **Does a Normal 1% risk model fail out-of-sample?** Walks forward day-by-day using only the past 250 trading days (no look-ahead bias) to compare:
   - **Normal 1% threshold:** $\mu_{\text{past}} - 2.326\,\sigma_{\text{past}}$
   - **Historical 1st percentile:** empirical 1st percentile of the past 250 days
   Each model's breach count is tested against $H_0: p = 0.01$ with a two-sided exact Binomial hypothesis test.
3. **Does volatility cluster?** Compares lag-1 and lag-5 correlation of raw returns $r_t$ against absolute returns $|r_t|$, and checks 21-day rolling volatility against the CBOE VIX index.

## Data Sources

Both CSVs download automatically into `data/` on the first run from **Federal Reserve Economic Data (FRED)** (no API key required):

- **NASDAQ Composite Index (`NASDAQCOM`):** `fred.stlouisfed.org/series/NASDAQCOM`
- **CBOE Volatility Index (`VIXCLS`, optional):** `fred.stlouisfed.org/series/VIXCLS`

## How to Run

```bash
pip install -r requirements.txt
python tail_risk_analysis.py
```

Outputs are saved to `outputs/`:
- `normality_and_tails.png` - log-scale return histogram vs. Normal bell curve + Normal Q-Q plot
- `rolling_risk_backtest.png` - daily returns, rolling 1% thresholds, and Normal model breach markers
- `sigma_tail_counts.csv` - observed vs. Normal-expected extreme day counts
- `risk_backtest_summary.csv` - breach rates, exact Binomial $p$-values, and average breach-day loss
- `tail_risk_summary.txt` - console summary report

## Key Findings

- **Sample span:** 2021-12-31 to 2026-12-30 (n = 1,254 trading days; annualized mean +9.08%, annualized volatility 23.39%, max drawdown -35.5%)
- **Excess kurtosis & Jarque-Bera $p$-value:** Excess kurtosis = +4.33 (Normal = 0.00), Jarque-Bera = 978.9 ($p = 2.68 \times 10^{-213}$, strongly rejecting normality)
- **Days beyond $5\sigma$:** 1 observed vs. 0.0007 expected under Normal (1,391× more frequent)
- **Rolling 1% breach rate (Normal vs. Historical):** 1.99% (20 breaches, $p = 3.90 \times 10^{-3}$) vs. 1.59% (16 breaches, $p = 7.72 \times 10^{-2}$) across 1,004 out-of-sample days
- **Lag-1 correlation ($r_t$ vs. $|r_t|$):** -0.035 vs. +0.134 (and 21-day realized volatility vs. CBOE VIX correlation $r = 0.707$ across 1,233 days)

## Limitations

- **Price-only index:** `NASDAQCOM` tracks index prices without reinvested dividends (negligible for daily tail risk, though it lowers long-run total return).
- **Equal-weighted rolling window:** A 250-day window reacts more slowly to sudden volatility spikes than exponentially weighted or GARCH volatility models.
