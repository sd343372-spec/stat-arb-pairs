# Statistical Arbitrage: Pairs Trading Screener & Backtest

A small project testing whether classic "pairs trading" (buy the cheap leg,
short the expensive leg of two historically-linked stocks, bet on the
spread reverting) actually works on a handful of well-known same-sector
pairs, using free daily data from `yfinance`.

I started this after reading about cointegration-based pairs trading and
wanted to actually test it myself instead of just reading about it —
partly to practice `pandas`/`statsmodels`, partly to see if the "it just
works" pitch holds up once you check it properly.

## What's in here

- `src/backtest_v1.py` — single-pair backtest (Engle-Granger cointegration
  test, rolling hedge ratio + z-score signal, transaction costs, Sharpe /
  drawdown). Originally built for KO/PEP.
- `src/batch_screener.py` — runs the cointegration test across every pair
  in a 10-ticker universe (consumer staples, energy, payments, financials)
  and ranks by raw p-value.
- `src/pairs_screener_v2.py` — the "did I fool myself" version. Restricts
  candidate pairs to same-sector only, applies a Benjamini-Hochberg
  false-discovery-rate correction on top of the raw p-values, adds an OU
  half-life filter (rejects spreads that mean-revert too slowly or too
  fast to be tradeable), and walk-forward validates anything that survives.

## What I found

1. **v1, KO/PEP:** not cointegrated (p = 0.36). No real backtest to run.
2. **v1, XLF/JPM:** not cointegrated (p = 0.41). Sharpe on the backtest
   anyway was 0.51, with a -25% max drawdown — not something I'd trust.
3. **Batch screen, 44 pairs / 11 tickers:** 11 came back "cointegrated"
   at p < 0.05 (best: CVX/JPM at 0.0038). This looked exciting until I
   remembered that testing 44 pairs at alpha = 0.05 will throw up ~2
   false positives by chance alone even if nothing is really related —
   CVX/JPM and CVX/MA (oil company vs. a bank and a payments company)
   have no real economic link, so this was very likely noise.
4. **v2, sector-restricted + BH-corrected:** cut the candidate pairs down
   to 9 economically-sensible ones and corrected for multiple testing.
   **0 of 9 survived.** KO/PEP was re-checked here too and still wasn't
   cointegrated.

So the honest conclusion is a **null result**: on this universe and this
2023–2026 window, I couldn't find a same-sector pair that's cointegrated
once you control for the fact that you tested a bunch of pairs at once.
That's a real finding, not a failure — screening out false positives is
the actual point of the FDR-corrected pipeline, and it's the reason v1's
"successful" hits shouldn't be trusted.

## Running it

```bash
pip install -r requirements.txt
python src/backtest_v1.py       # single-pair backtest, edit tickers at top
python src/batch_screener.py    # naive batch cointegration screen
python src/pairs_screener_v2.py # sector-filtered + BH + half-life + walk-forward
```

## Possible next steps

- Widen the universe (more tickers per sector) so the BH correction has
  more of a chance to find something real.
- Try a longer or different lookback window.
- Add a Kalman-filter hedge ratio instead of a fixed/rolling OLS beta.
