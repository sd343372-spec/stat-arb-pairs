"""
Statistical Arbitrage: Pairs Trading Strategy
------------------------------------------------
Tests whether a pair of historically correlated assets is cointegrated,
then trades the mean-reverting spread using a rolling hedge ratio and
z-score signal, with transaction costs applied.

Usage:
    python backtest_v1.py
"""
import sys
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import coint

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
TICKER_A = "KO"
TICKER_B = "PEP"
START = "2023-01-01"
END = "2026-01-01"

ROLLING_WINDOW = 30          # window for hedge ratio + z-score
ENTRY_Z = 1.5
EXIT_Z = 0.2
COST_BPS = 5                 # per-leg transaction cost, in basis points


# ---------------------------------------------------------------------------
# Step 1: Data
# ---------------------------------------------------------------------------
def fetch_data(ticker_a: str, ticker_b: str, start: str, end: str) -> pd.DataFrame:
    raw = yf.download([ticker_a, ticker_b], start=start, end=end)["Close"]
    raw = raw.ffill().dropna()
    if raw.empty or ticker_a not in raw.columns or ticker_b not in raw.columns:
        raise RuntimeError(
            f"Download failed or incomplete for {ticker_a}/{ticker_b}. "
            "Check ticker symbols and date range."
        )
    return raw


# ---------------------------------------------------------------------------
# Step 2: Cointegration check (statistical justification for the pair)
# ---------------------------------------------------------------------------
def check_cointegration(series_a: pd.Series, series_b: pd.Series) -> None:
    score, pvalue, _ = coint(series_a, series_b)
    print(f"Engle-Granger cointegration p-value: {pvalue:.4f}")
    if pvalue > 0.05:
        print(
            "WARNING: p-value > 0.05 - this pair does NOT show strong "
            "statistical evidence of cointegration. Mean-reversion signals "
            "below may be unreliable. Consider a different pair."
        )
    else:
        print("Pair shows statistically significant cointegration (p < 0.05).")


# ---------------------------------------------------------------------------
# Step 3: Rolling hedge ratio + spread + z-score
# ---------------------------------------------------------------------------
def build_spread(data: pd.DataFrame, ticker_a: str, ticker_b: str, window: int) -> pd.DataFrame:
    df = data.copy()

    # Rolling beta instead of a single full-sample fit - avoids using
    # future data to compute a trade signal at time t.
    rolling_beta = (
        df[ticker_a].rolling(window)
        .corr(df[ticker_b])
        * (df[ticker_a].rolling(window).std() / df[ticker_b].rolling(window).std())
    )
    df["Beta"] = rolling_beta
    df["Spread"] = df[ticker_a] - (df["Beta"] * df[ticker_b])

    rolling_mean = df["Spread"].rolling(window).mean()
    rolling_std = df["Spread"].rolling(window).std().replace(0, np.nan)
    df["Z_Score"] = (df["Spread"] - rolling_mean) / rolling_std
    return df


# ---------------------------------------------------------------------------
# Step 4: Signals + positions
# ---------------------------------------------------------------------------
def generate_positions(df: pd.DataFrame, entry_z: float, exit_z: float) -> pd.DataFrame:
    df = df.copy()
    df["Signal"] = np.where(
        df["Z_Score"] < -entry_z, 1, np.where(df["Z_Score"] > entry_z, -1, 0)
    )
    df["Position"] = df["Signal"].replace(0, np.nan).ffill().fillna(0)
    df["Position"] = np.where(df["Z_Score"].abs() < exit_z, 0, df["Position"])
    return df


# ---------------------------------------------------------------------------
# Step 5: Backtest with transaction costs
# ---------------------------------------------------------------------------
def backtest(df: pd.DataFrame, ticker_a: str, ticker_b: str, cost_bps: float) -> pd.DataFrame:
    df = df.copy()
    df["Ret_A"] = df[ticker_a].pct_change()
    df["Ret_B"] = df[ticker_b].pct_change()
    df["Spread_Ret"] = df["Ret_A"] - (df["Beta"] * df["Ret_B"])

    # Lag position by 1 day: trade on tomorrow's open using today's signal.
    lagged_position = df["Position"].shift(1)
    df["Strategy_Ret_Gross"] = lagged_position * df["Spread_Ret"]

    # Transaction costs: charged on every position CHANGE (both legs).
    position_change = lagged_position.diff().abs().fillna(0)
    df["Costs"] = position_change * (cost_bps / 10000) * 2  # 2 legs per trade
    df["Strategy_Ret"] = df["Strategy_Ret_Gross"] - df["Costs"]

    df["Equity_Curve"] = (1 + df["Strategy_Ret"].fillna(0)).cumprod()
    return df


# ---------------------------------------------------------------------------
# Step 6: Risk metrics
# ---------------------------------------------------------------------------
def risk_metrics(df: pd.DataFrame) -> dict:
    strategy_returns = df["Strategy_Ret"].dropna()
    if strategy_returns.std() == 0 or strategy_returns.empty:
        return {"sharpe": float("nan"), "max_drawdown": float("nan"),
                "num_trades": 0, "final_equity": float("nan")}

    sharpe = (strategy_returns.mean() / strategy_returns.std()) * np.sqrt(252)
    peak = df["Equity_Curve"].cummax()
    drawdown = (df["Equity_Curve"] - peak) / peak
    max_drawdown = drawdown.min()
    num_trades = int((df["Position"].diff().fillna(0) != 0).sum())

    return {
        "sharpe": sharpe,
        "max_drawdown": max_drawdown,
        "num_trades": num_trades,
        "final_equity": df["Equity_Curve"].iloc[-1],
    }


# ---------------------------------------------------------------------------
# Step 7: Plot
# ---------------------------------------------------------------------------
def plot_results(df: pd.DataFrame, ticker_a: str, ticker_b: str) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    axes[0].plot(df.index, df["Z_Score"], label="Z-Score", color="steelblue")
    axes[0].axhline(ENTRY_Z, color="red", linestyle="--", linewidth=0.8)
    axes[0].axhline(-ENTRY_Z, color="green", linestyle="--", linewidth=0.8)
    axes[0].axhline(0, color="black", linewidth=0.6)
    axes[0].set_title(f"Spread Z-Score: {ticker_a} vs {ticker_b}")
    axes[0].legend()

    axes[1].plot(df.index, df["Equity_Curve"], label="Strategy Equity Curve", color="darkorange")
    axes[1].set_title("Cumulative Strategy Returns")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig("backtest_results.png", dpi=150)
    print("Saved chart to backtest_results.png")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print(f"Fetching {TICKER_A} / {TICKER_B} from {START} to {END}...")
    try:
        data = fetch_data(TICKER_A, TICKER_B, START, END)
    except RuntimeError as e:
        print(f"ERROR: {e}")
        sys.exit(1)

    check_cointegration(data[TICKER_A], data[TICKER_B])

    df = build_spread(data, TICKER_A, TICKER_B, ROLLING_WINDOW)
    df = generate_positions(df, ENTRY_Z, EXIT_Z)
    df = backtest(df, TICKER_A, TICKER_B, COST_BPS)

    metrics = risk_metrics(df)
    print("\n--- RISK ANALYSIS OUTPUT (net of transaction costs) ---")
    print(f"Sharpe Ratio:     {metrics['sharpe']:.2f}")
    print(f"Max Drawdown:     {metrics['max_drawdown']*100:.2f}%")
    print(f"Number of Trades: {metrics['num_trades']}")
    print(f"Final Equity:     {metrics['final_equity']:.4f} (starting from 1.0)")

    plot_results(df, TICKER_A, TICKER_B)


if __name__ == "__main__":
    main()