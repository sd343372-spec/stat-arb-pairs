"""
pairs_screener_v2.py
Sector-filtered + BH-corrected cointegration screener with OU half-life
filter and walk-forward validation.

Fixes applied vs v1:
  1. Only test pairs within the same sector (kills cross-sector spurious hits
     like CVX/JPM, CVX/MA).
  2. Benjamini-Hochberg FDR correction on whatever survives sector filtering.
  3. OU half-life filter on the spread of BH-surviving pairs (rejects pairs
     that mean-revert too slowly/fast to be tradeable).
  4. Walk-forward validation: refit hedge ratio + re-check cointegration on
     rolling train/test splits, only keep pairs that pass on multiple windows.


"""

import itertools
import numpy as np
import pandas as pd
import yfinance as yf
from statsmodels.tsa.stattools import coint
from statsmodels.stats.multitest import multipletests
import statsmodels.api as sm

# ---------------------------------------------------------------------------
# 1. Universe + sector map  (edit freely)
# ---------------------------------------------------------------------------
SECTORS = {
    "Energy":            ["CVX", "XOM"],
    "Financials":        ["JPM", "XLF"],
    "Payments":          ["MA", "V"],
    "ConsumerStaples":   ["PEP", "KO", "PG", "CL"],
}

START = "2023-01-01"
END = "2026-01-01"
ALPHA = 0.05                      # BH FDR level
HALF_LIFE_MIN, HALF_LIFE_MAX = 5, 60   # trading days, tune to your horizon

# ---------------------------------------------------------------------------
# 2. Data
# ---------------------------------------------------------------------------
def load_prices(tickers, start=START, end=END):
    px = yf.download(tickers, start=start, end=end, auto_adjust=True)["Close"]
    return px.dropna(how="any")

# ---------------------------------------------------------------------------
# 3. Sector-filtered candidate pairs
# ---------------------------------------------------------------------------
def sector_filtered_pairs(sectors=SECTORS):
    pairs = []
    for sector, tickers in sectors.items():
        for a, b in itertools.combinations(tickers, 2):
            pairs.append((a, b, sector))
    return pairs

# ---------------------------------------------------------------------------
# 4. Engle-Granger screen + BH correction
# ---------------------------------------------------------------------------
def run_screen(px, pairs):
    rows = []
    for a, b, sector in pairs:
        score, pval, _ = coint(px[a], px[b])
        rows.append({"pair": f"{a}/{b}", "a": a, "b": b,
                      "sector": sector, "p_raw": pval})
    df = pd.DataFrame(rows).sort_values("p_raw").reset_index(drop=True)
    if len(df) == 0:
        df["p_bh"] = []
        df["bh_significant"] = []
        return df
    reject, p_bh, _, _ = multipletests(df["p_raw"], alpha=ALPHA, method="fdr_bh")
    df["p_bh"] = p_bh
    df["bh_significant"] = reject
    return df

# ---------------------------------------------------------------------------
# 5. OU half-life filter
# ---------------------------------------------------------------------------
def hedge_ratio(y, x):
    x_ = sm.add_constant(x)
    model = sm.OLS(y, x_).fit()
    return model.params.iloc[1]

def ou_half_life(spread):
    """Fit spread_t - spread_{t-1} = lambda * spread_{t-1} + eps  (AR(1) in
    levels form). half_life = -ln(2)/lambda. lambda must be negative
    (mean-reverting) for a finite positive half-life."""
    spread_lag = spread.shift(1).dropna()
    spread_ret = spread.diff().dropna()
    spread_lag = spread_lag.loc[spread_ret.index]
    x_ = sm.add_constant(spread_lag)
    model = sm.OLS(spread_ret, x_).fit()
    lam = model.params.iloc[1]
    if lam >= 0:
        return np.inf  # not mean-reverting
    return -np.log(2) / lam

def apply_half_life_filter(px, df_bh):
    keep = df_bh[df_bh["bh_significant"]].copy()
    half_lives = []
    for _, row in keep.iterrows():
        a, b = row["a"], row["b"]
        beta = hedge_ratio(px[a], px[b])
        spread = px[a] - beta * px[b]
        half_lives.append(ou_half_life(spread))
    keep["half_life_days"] = half_lives
    keep["hl_pass"] = keep["half_life_days"].between(HALF_LIFE_MIN, HALF_LIFE_MAX)
    return keep

# ---------------------------------------------------------------------------
# 6. Walk-forward validation
# ---------------------------------------------------------------------------
def walk_forward(px, pair_row, n_splits=4, train_frac=0.6):
    a, b = pair_row["a"], pair_row["b"]
    n = len(px)
    train_len = int(n * train_frac)
    step = (n - train_len) // n_splits
    passes = 0
    for i in range(n_splits):
        start = i * step
        train = px.iloc[start:start + train_len]
        test = px.iloc[start + train_len:start + train_len + step]
        if len(test) < 20:
            continue
        beta = hedge_ratio(train[a], train[b])
        test_spread = test[a] - beta * test[b]
        _, pval, _ = coint(test[a], test[b])
        # require cointegration to still hold (loosely) out-of-sample
        # and spread to still show mean reversion
        hl = ou_half_life(test_spread)
        if pval < 0.10 and HALF_LIFE_MIN <= hl <= HALF_LIFE_MAX:
            passes += 1
    return passes, n_splits

def run_walk_forward(px, df_hl_passed):
    results = []
    for _, row in df_hl_passed[df_hl_passed["hl_pass"]].iterrows():
        passes, total = walk_forward(px, row)
        results.append({**row.to_dict(),
                         "wf_passes": passes, "wf_total": total,
                         "wf_pass_rate": passes / total})
    return pd.DataFrame(results).sort_values("wf_pass_rate", ascending=False)

# ---------------------------------------------------------------------------
# 7. Pipeline
# ---------------------------------------------------------------------------
def main():
    all_tickers = sorted({t for ts in SECTORS.values() for t in ts})
    px = load_prices(all_tickers)

    pairs = sector_filtered_pairs()
    print(f"Sector-filtered candidate pairs: {len(pairs)} "
          f"(down from {len(list(itertools.combinations(all_tickers, 2)))} unrestricted)")

    screen = run_screen(px, pairs)
    print("\n--- Sector-filtered screen (raw + BH-corrected) ---")
    print(screen.to_string(index=False))

    n_bh = screen["bh_significant"].sum()
    print(f"\n{n_bh} pair(s) survive BH-FDR correction at alpha={ALPHA}")

    if n_bh == 0:
        print("No pairs survived. Stop here — do not backtest anything from "
              "this universe/window. Consider a wider same-sector universe "
              "or a different lookback window.")
        return

    hl_filtered = apply_half_life_filter(px, screen)
    print("\n--- OU half-life filter ---")
    print(hl_filtered[["pair", "sector", "p_bh", "half_life_days", "hl_pass"]]
          .to_string(index=False))

    n_hl = hl_filtered["hl_pass"].sum()
    print(f"\n{n_hl} pair(s) survive half-life filter "
          f"({HALF_LIFE_MIN}-{HALF_LIFE_MAX} day window)")

    if n_hl == 0:
        print("No pairs left after half-life filter. Stop here.")
        return

    wf = run_walk_forward(px, hl_filtered)
    print("\n--- Walk-forward validation ---")
    print(wf[["pair", "sector", "p_bh", "half_life_days", "wf_passes",
               "wf_total", "wf_pass_rate"]].to_string(index=False))

    final = wf[wf["wf_pass_rate"] >= 0.5]
    print(f"\nFinal candidates for backtesting ({len(final)}):")
    print(final["pair"].tolist() if len(final) else "None — none of the "
          "screened pairs held up out-of-sample. Report this null result "
          "in the writeup; it's a legitimate finding.")

if __name__ == "__main__":
    main()