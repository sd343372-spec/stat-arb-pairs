import yfinance as yf
import pandas as pd
from statsmodels.tsa.stattools import coint
from itertools import combinations

# candidate pairs to screen — same-sector picks work best
tickers = ["KO", "PEP", "PG", "CL", "XOM", "CVX", "V", "MA", "JPM", "XLF"]
start, end = "2023-01-01", "2026-01-01"

data = yf.download(tickers, start=start, end=end)["Close"].dropna()

results = []
for a, b in combinations(tickers, 2):
    score, pvalue, _ = coint(data[a], data[b])
    results.append({"Pair": f"{a}/{b}", "p-value": round(pvalue, 4)})

df = pd.DataFrame(results).sort_values("p-value")
print(df.to_string(index=False))

# only pairs with p-value < 0.05 are worth backtesting
candidates = df[df["p-value"] < 0.05]
print(f"\n{len(candidates)} cointegrated pair(s) found:")
print(candidates.to_string(index=False))