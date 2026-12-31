"""
Testing the Normal Distribution Assumption on Stock Market Returns (2000-Present)
-------------------------------------------------------------------------------
Introductory statistics and finance courses often model daily stock returns
using a Normal (Gaussian) distribution. Under a Normal curve, a 5-sigma daily
move should happen roughly once every 7,000 trading years -- yet real markets
experience extreme crashes far more often, and turbulent days tend to cluster.

Using official Federal Reserve (FRED) daily NASDAQ Composite data since 2000
(plus optional CBOE VIX data), this script runs four quantitative checks:
  1. Tail-event audit: computes skewness, excess kurtosis, the Jarque-Bera
     normality test, and observed vs. Normal-predicted >2, >3, >4, >5-sigma days.
  2. Visual normality check: log-scale density histogram + Normal Q-Q plot.
  3. Rolling 250-day 1% downside risk backtest (zero look-ahead bias): compares
     a Normal 1% threshold (mu - 2.326 * sd) against a Historical 1% percentile,
     then tests each model's breach count with an exact Binomial hypothesis test.
  4. Volatility clustering: compares lag-1 and lag-5 correlation of raw returns
     r_t versus absolute returns |r_t|, plus realized volatility vs. CBOE VIX.
"""

from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

# Keep paths relative to this script so it works from any folder
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
NASDAQ_CSV = DATA_DIR / "nasdaq_composite.csv"
VIX_CSV = DATA_DIR / "vix_index.csv"

# Keyless official Federal Reserve (FRED) CSV endpoints (no API key needed)
FRED_URLS = {
    NASDAQ_CSV: "https://fred.stlouisfed.org/graph/fredgraph.csv?id=NASDAQCOM",
    VIX_CSV: "https://fred.stlouisfed.org/graph/fredgraph.csv?id=VIXCLS",
}

# Settings you can easily customize before re-running
START_DATE = "2000-01-01"       # covers 2000 dot-com, 2008 crisis, 2020 crash, 2022+
TRADING_DAYS = 252              # standard trading days per year
ROLL_WINDOW = 250               # ~1 trading year lookback for rolling risk thresholds
ALPHA = 0.01                    # 1% worst-case downside threshold (99% confidence)


def download_fred_if_missing(csv_path, required=True):
    """Download a FRED CSV into data/ automatically on the first run."""
    if csv_path.exists():
        return True

    url = FRED_URLS[csv_path]
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading data/{csv_path.name} from FRED...")

    req = Request(url, headers={"User-Agent": "market-tail-risk-stats/1.0"})
    try:
        with urlopen(req, timeout=30) as resp:
            raw = resp.read().decode("utf-8-sig")
    except (HTTPError, URLError, TimeoutError, OSError, UnicodeDecodeError) as exc:
        if not required:
            print(f"Note: optional file {csv_path.name} skipped ({exc}).")
            return False
        raise FileNotFoundError(
            f"Download failed ({exc}).\n"
            f"Please download manually and save to {csv_path}:\n  {url}"
        ) from exc

    first_line = raw.splitlines()[0].lower() if raw.splitlines() else ""
    if "date" not in first_line or "," not in first_line:
        if not required:
            return False
        raise ValueError(f"Unexpected file format for {csv_path.name}.\nManual link:\n  {url}")

    csv_path.write_text(raw, encoding="utf-8")
    print(f"Saved data/{csv_path.name}.")
    return True


def load_fred_series(csv_path, value_name, start_date=START_DATE):
    """
    Load a two-column FRED CSV (date, value).
    FRED marks market holidays with '.', which pd.to_numeric(..., errors='coerce')
    cleanly turns into NaN so we can drop non-trading days.
    """
    raw = pd.read_csv(csv_path)
    raw.columns = raw.columns.str.strip()
    df = pd.DataFrame({
        "date": pd.to_datetime(raw[raw.columns[0]], errors="coerce"),
        value_name: pd.to_numeric(raw[raw.columns[1]], errors="coerce"),
    }).dropna()
    df = df[(df["date"] >= pd.Timestamp(start_date)) & (df[value_name] > 0)]
    return df.sort_values("date").drop_duplicates(subset=["date"]).reset_index(drop=True)


def normality_and_tail_audit(returns):
    """
    Check how badly daily log returns violate a Normal distribution:
      - Skewness (0 for Normal; negative means crashes are sharper than rallies)
      - Excess kurtosis (0 for Normal; positive means heavier tails)
      - Jarque-Bera test: JB = (n / 6) * (skew^2 + excess_kurt^2 / 4) ~ chi^2(df=2)
      - Observed vs. Normal-expected counts beyond 2, 3, 4, and 5 standard deviations
    """
    r = np.asarray(returns, dtype=float)
    n = len(r)
    mean_r = float(np.mean(r))
    centered = r - mean_r
    sd_pop = float(np.sqrt(np.mean(centered ** 2)))
    sd_sample = float(np.std(r, ddof=1))

    skew = float(np.mean((centered / sd_pop) ** 3))
    ex_kurt = float(np.mean((centered / sd_pop) ** 4) - 3.0)
    jb_stat = float((n / 6.0) * (skew ** 2 + (ex_kurt ** 2) / 4.0))
    jb_pval = float(stats.chi2.sf(jb_stat, df=2))

    # Count two-sided extreme days vs. Normal Z-table probabilities
    abs_z = np.abs(centered) / sd_sample
    sigma_rows = []
    for k in (2, 3, 4, 5):
        observed = int(np.sum(abs_z > k))
        expected = float(2.0 * stats.norm.sf(k) * n)
        ratio = observed / expected if expected > 0 else float("nan")
        sigma_rows.append({
            "Threshold": f">{k} sigma",
            "Observed_Days": observed,
            "Normal_Expected": round(expected, 4),
            "Obs_to_Exp_Ratio": round(ratio, 1),
        })

    return {
        "n": n,
        "mean": mean_r,
        "sd": sd_sample,
        "skew": skew,
        "ex_kurt": ex_kurt,
        "jb_stat": jb_stat,
        "jb_pval": jb_pval,
        "sigma_df": pd.DataFrame(sigma_rows),
    }


def run_rolling_risk_backtest(df, roll_window=ROLL_WINDOW, alpha=ALPHA):
    """
    Walk forward day-by-day to predict tomorrow's 1% downside threshold using
    ONLY the previous 250 trading days (strictly no look-ahead bias):
      1. Normal model:     mean + z_0.01 * sd   (z_0.01 is approx -2.326)
      2. Historical model: 1st percentile of the past 250 daily returns
    """
    r = df["log_ret"].to_numpy(float)
    if len(r) <= roll_window + 50:
        raise ValueError("Time series is too short for the rolling backtest.")

    z_alpha = float(stats.norm.ppf(alpha))
    n_test = len(r) - roll_window
    thresh_norm = np.empty(n_test)
    thresh_hist = np.empty(n_test)

    for k, i in enumerate(range(roll_window, len(r))):
        past = r[i - roll_window : i]
        thresh_norm[k] = float(np.mean(past) + z_alpha * np.std(past, ddof=1))
        thresh_hist[k] = float(np.percentile(past, alpha * 100.0))

    bt = df.iloc[roll_window:].copy().reset_index(drop=True)
    bt["thresh_norm"] = thresh_norm
    bt["thresh_hist"] = thresh_hist
    return bt


def binomial_breach_test(breaches, alpha=ALPHA):
    """
    Test whether a 1% risk model's breach count matches H0: p = 0.01.

    If a model is calibrated properly, each day has a 1% chance of breaching,
    so the total breaches over N days follows Binomial(N, 0.01).
    """
    b = np.asarray(breaches, dtype=int)
    n_days = len(b)
    n_breaches = int(np.sum(b))
    pval = float(stats.binomtest(n_breaches, n_days, p=alpha, alternative="two-sided").pvalue)
    return {
        "n_days": n_days,
        "breaches": n_breaches,
        "expected": round(n_days * alpha, 1),
        "rate_pct": round(100.0 * n_breaches / n_days, 2),
        "binom_p": pval,
    }


def lag_correlation(series, lag):
    """Compute sample correlation between x_t and x_{t-lag}."""
    x = np.asarray(series, dtype=float)
    return float(np.corrcoef(x[:-lag], x[lag:])[0, 1])


def save_charts(returns, bt, out_dir):
    """
    Save two charts to outputs/:
      1. normality_and_tails.png   - log-scale histogram + Normal Q-Q plot.
      2. rolling_risk_backtest.png - daily returns vs. rolling 1% risk lines.
    """
    r_pct = np.asarray(returns, dtype=float) * 100.0
    mu_pct, sd_pct = float(np.mean(r_pct)), float(np.std(r_pct, ddof=1))

    # Chart 1: Side-by-side Log Histogram and Normal Q-Q Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8))

    grid = np.linspace(np.percentile(r_pct, 0.05), np.percentile(r_pct, 99.95), 400)
    ax1.hist(r_pct, bins=85, density=True, alpha=0.55, color="#64748b", label="Observed returns")
    ax1.plot(grid, stats.norm.pdf(grid, loc=mu_pct, scale=sd_pct), "--", color="#dc2626", lw=2.2, label="Normal bell curve")
    ax1.set_yscale("log")
    ax1.set_ylim(1e-4, None)
    ax1.set(
        title="Daily Return Tails vs. Normal Curve (Log Scale)",
        xlabel="Daily Log Return (%)",
        ylabel="Probability Density (log scale)",
    )
    ax1.grid(alpha=0.25, which="both")
    ax1.legend(fontsize=8.5)

    # Normal Q-Q plot: straight line means Normal; S-curve shows fat tails
    z_sorted = np.sort((r_pct - mu_pct) / sd_pct)
    probs = (np.arange(1, len(z_sorted) + 1) - 0.5) / len(z_sorted)
    theo_q = stats.norm.ppf(probs)
    ax2.scatter(theo_q, z_sorted, s=10, alpha=0.55, color="#1d4ed8", label="Observed quantiles")
    lim = max(abs(theo_q[0]), abs(theo_q[-1]))
    ax2.plot([-lim, lim], [-lim, lim], "--", color="#dc2626", lw=1.8, label="45-deg Normal line")
    ax2.set(
        title="Normal Q-Q Plot of Standardized Returns",
        xlabel="Theoretical Normal Quantiles (z)",
        ylabel="Observed Standardized Returns (z)",
    )
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=8.5)

    plt.tight_layout()
    plt.savefig(out_dir / "normality_and_tails.png", dpi=150)
    plt.close()

    # Chart 2: Out-of-sample rolling 1% downside threshold backtest
    fig, ax = plt.subplots(figsize=(9.8, 5.0))
    ax.plot(bt["date"], bt["log_ret"] * 100.0, color="#94a3b8", lw=0.6, alpha=0.75, label="Daily log return (%)")
    ax.plot(bt["date"], bt["thresh_norm"] * 100.0, "--", color="#dc2626", lw=1.4, label="Rolling 1% Normal threshold")
    ax.plot(bt["date"], bt["thresh_hist"] * 100.0, "-", color="#1d4ed8", lw=1.4, label="Rolling 1% Historical percentile")

    breach_mask = bt["log_ret"] < bt["thresh_norm"]
    ax.scatter(
        bt.loc[breach_mask, "date"],
        bt.loc[breach_mask, "log_ret"] * 100.0,
        color="#991b1b", s=16, zorder=4,
        label=f"Normal threshold breaches (n={int(breach_mask.sum())})",
    )
    ax.set(
        title="Out-of-Sample Rolling 250-Day 1% Downside Risk Backtest",
        xlabel="Date",
        ylabel="Daily Log Return (%)",
    )
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.2, loc="lower left")
    plt.tight_layout()
    plt.savefig(out_dir / "rolling_risk_backtest.png", dpi=150)
    plt.close()


def main():
    """Run the full pipeline: download FRED data -> normality audit -> backtest -> export."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    download_fred_if_missing(NASDAQ_CSV, required=True)
    has_vix = download_fred_if_missing(VIX_CSV, required=False)

    df = load_fred_series(NASDAQ_CSV, "close")
    df["log_ret"] = np.log(df["close"] / df["close"].shift(1))
    df = df.dropna(subset=["log_ret"]).reset_index(drop=True)
    r = df["log_ret"].to_numpy(float)

    # Worst peak-to-trough percentage drop over the sample
    max_dd_pct = float(((df["close"] / df["close"].cummax()) - 1.0).min() * 100.0)

    # 1. Higher moments, Jarque-Bera test, and extreme sigma counts
    audit = normality_and_tail_audit(r)
    audit["sigma_df"].to_csv(OUTPUT_DIR / "sigma_tail_counts.csv", index=False)

    # 2. Rolling 250-day 1% risk backtest + exact Binomial hypothesis test
    bt = run_rolling_risk_backtest(df)
    bt_rows = []
    for col, label in [
        ("thresh_norm", "Normal Model (mu - 2.326*sd)"),
        ("thresh_hist", "Historical 1st Percentile"),
    ]:
        breaches = bt["log_ret"] < bt[col]
        res = binomial_breach_test(breaches)
        avg_loss_pct = float(bt.loc[breaches, "log_ret"].mean() * 100.0) if breaches.any() else float("nan")
        bt_rows.append({
            "Model": label,
            "Breaches": res["breaches"],
            "Expected": res["expected"],
            "Breach_Rate_Pct": res["rate_pct"],
            "Binomial_p": f"{res['binom_p']:.2e}",
            "Avg_Breach_Loss_Pct": round(avg_loss_pct, 2),
        })
    bt_df = pd.DataFrame(bt_rows)
    bt_df.to_csv(OUTPUT_DIR / "risk_backtest_summary.csv", index=False)

    # 3. Volatility clustering: raw returns vs. absolute returns + optional VIX check
    corr_r1, corr_r5 = lag_correlation(r, 1), lag_correlation(r, 5)
    corr_abs1, corr_abs5 = lag_correlation(np.abs(r), 1), lag_correlation(np.abs(r), 5)

    vix_line = "  VIX comparison: skipped (vix_index.csv not available)."
    if has_vix and VIX_CSV.exists():
        vix = load_fred_series(VIX_CSV, "vix")
        df["rv21_pct"] = df["log_ret"].rolling(21).std() * np.sqrt(TRADING_DAYS) * 100.0
        merged = df[["date", "rv21_pct"]].dropna().merge(vix, on="date")
        if len(merged) >= 50:
            r_vix = float(merged["rv21_pct"].corr(merged["vix"]))
            vix_line = f"  21-day realized volatility vs. CBOE VIX correlation: r = {r_vix:.3f} (n={len(merged):,} days)"

    save_charts(r, bt, OUTPUT_DIR)

    # 4. Print and save plain-text report
    ann_mean = audit["mean"] * TRADING_DAYS * 100.0
    ann_vol = audit["sd"] * np.sqrt(TRADING_DAYS) * 100.0
    lines = [
        "=== Testing the Normal Assumption on Equity Returns (FRED NASDAQ Composite) ===",
        f"Sample: {df['date'].min().date()} to {df['date'].max().date()} (n={audit['n']:,} trading days)",
        f"Annualized mean: {ann_mean:+.2f}% | Annualized volatility: {ann_vol:.2f}% | Max drawdown: {max_dd_pct:.1f}%",
        "",
        "[1. Higher Moments & Normality Test]",
        f"  Skewness: {audit['skew']:+.3f} | Excess kurtosis: {audit['ex_kurt']:+.2f} (Normal = 0.00)",
        f"  Jarque-Bera = {audit['jb_stat']:,.1f} (p = {audit['jb_pval']:.2e}) -> "
        f"{'Rejects' if audit['jb_pval'] < 0.05 else 'Fails to reject'} normality",
        "",
        "[2. Extreme Days: Observed vs. Normal Z-Table Expectation]",
        audit["sigma_df"].to_string(index=False),
        "",
        f"[3. Out-of-Sample Rolling 250-Day 1% Downside Backtest (n={len(bt):,} days, target = {ALPHA * 100:.1f}%)]",
        bt_df.to_string(index=False),
        "",
        "[4. Volatility Clustering Check]",
        f"  Lag correlation of raw returns r_t:      lag-1 = {corr_r1:+.3f}, lag-5 = {corr_r5:+.3f}",
        f"  Lag correlation of absolute returns |r|: lag-1 = {corr_abs1:+.3f}, lag-5 = {corr_abs5:+.3f}",
        vix_line,
        "",
    ]

    report = "\n".join(lines)
    (OUTPUT_DIR / "tail_risk_summary.txt").write_text(report, encoding="utf-8")
    print(report)
    print(f"Saved outputs to: {OUTPUT_DIR.name}/")


if __name__ == "__main__":
    main()
