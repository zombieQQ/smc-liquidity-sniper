# SMC Liquidity Sniper — a falsification study

**A fully mechanical ICT / Smart Money Concepts intraday strategy, implemented as a
lookahead-free multi-timeframe backtest, validated across crypto, forex, 16.5 years of
deep history and two independent data sources — and honestly falsified.**

> 🔗 **Live interactive report:** [smc-liquidity-sniper.streamlit.app](https://smc-liquidity-sniper.streamlit.app)
> 📬 **Get the next study by email:** [subscribe](https://buttondown.com/beautifulboyq)

## TL;DR

| Stage | Universe / Data | Result |
|---|---|---|
| Crypto spot | 10 Binance pairs · 2019–2026 | basket PF **0.6–0.8**, −54% to −76%. One outlier (ETH PF 2.47) = survivorship bias |
| Forex, broker data | 8 FX pairs · Exness real per-bar spreads · 2022–2026 | **PF 2.25, +85%, every year profitable, walk-forward passed** — the seduction |
| Same window, independent data | HistData · 2022–2026 | PF **~1.1** — the star pair (GBPUSD) does not replicate |
| **Deep history** | 11 FX pairs · HistData · **2010–2026, 325 trades** | **PF 0.74, −68%, max DD −76% — falsified** |

**Verdict: this SMC chain (4H bias → 1H order block → liquidity sweep → structure
reclaim → FVG limit entry) has no robust edge after costs. Do not trade it live.**
The interesting part is *how* it fooled a reasonable validation checklist first — and
which tests finally killed it.

## The strategy

A faithful mechanical port of a discretionary ICT model. Every rule reads a
pre-computed indicator column (Python port of LuxAlgo's *Smart Money Concepts*);
no subjective judgment anywhere.

```
4H   swing_trend                → directional bias (+ no-trade gates:
                                   fresh flip, equilibrium band)
1H   order blocks (swing+internal) → premium/discount hard filter
                                   → scored, top-1 POI only
15M  liquidity sweep of 14-bar pivot → close reclaims pivot (Turtle-Soup MSS)
                                   → displacement FVG within 2 bars
15M  limit order at FVG midpoint (CE), TTL 8 bars
Exit TP1 = nearest opposing 15M swing clamped to [1.5R, 2R] (close 50%, SL→BE)
     TP2 = 4H swing / external liquidity
Risk 1.5% per trade · SL = wick ± 0.5×ATR(14) · daily −3% circuit breaker
     London + NY kill zones (DST-aware New York time)
```

Two sweep-confirmation modes were tested: waiting for an independent CHoCH kills 84%
of sweeps; `reclaim` mode (sweep + close back through the pivot *is* the shift)
produced 6× the trades and kept PF > 2 on the broker window — it became the final
config, and it is also the config that deep history falsified.

## Methodology (where most SMC backtests lie)

- **No-lookahead multi-TF alignment** — every timeframe gets its own indicator pass;
  higher-TF columns join the 15M decision axis via `merge_asof(direction="backward")`
  **on bar close time**. A decision at bar *t* can only see fully closed 4H/1H bars.
- **No repainting pivots** — a swing of length *n* is only recorded *n* bars after the
  extreme (`i + n`), legs read from `i − n` windows.
- **Execution realism** — event-driven engine; fills on the next bar; limit fills only
  if traded through; same-bar SL+TP resolves as SL (conservative); buys fill at ask;
  slippage = 0.5 × spread on stop-outs.
- **Costs** — real per-bar MT5 spread column (broker dataset), fixed synthetic spreads
  (deep history), round-trip bps incl. taker fee (crypto).
- **Validation ladder** — controlled ablations → walk-forward → concentration &
  leave-one-symbol-out → parameter sweeps → **deep history** → **cross-data-source
  replication**. Stages 1–4 passed. Stages 5–6 killed it.

A full lookahead audit (pivot lag, join direction, next-bar fills, resample
close-time alignment) came back clean — which is exactly what makes the negative
result trustworthy.

## Key results

**Deep history, 11 pairs, 2010–2026, 325 trades, 1.5% risk:**

- PF **0.74** · win rate 29% · total **−66.1R** · −68.4% · max DD −76.1%
- 2010–2021 loses almost every year (2018: PF 0.04); only 2023–24 is good —
  exactly the window short backtests see
- 8 of 11 pairs negative; leave-any-symbol-out PF stays 0.67–0.82
- Risk % ladder (1–2%) and SL buffer sweep (0.3–1.5×ATR) are flat at PF ~0.7:
  **nothing to tune**
- The "hero symbol" rotates across datasets (ETH → GBPUSD → AUDJPY) — the signature
  of noise, not edge

**What was real:** the kill-zone ablation (PF 2.25 with sessions on vs 0.72 off, on
identical rules) shows genuine session structure in FX. The entry chain just doesn't
monetize it after costs.

Interactive charts (equity curve with risk slider, per-year PF, per-pair breakdown,
robustness tables): **[live app](https://smc-liquidity-sniper.streamlit.app)**.

## Repo layout

```
app.py                  Streamlit report (this is what's deployed)
results/                Aggregated run outputs the app renders
  deep_history_summary.json     final 16.5y validation (numbers above)
  lucky_window_exness.json      the seductive 4y broker-data window
  crypto_summary.json           crypto stage summary
  trades_deep_history.csv       per-trade record of the final validation
engine/                 The backtest engine (read this if you read one thing)
  engine.py             event-driven state machine (sweep→MSS→FVG→fills→exits)
  data.py               multi-TF indicator panels + close-time merge_asof alignment
  config.py             strategy params, cost models, symbol specs
  smc_indicators.py     Python port of LuxAlgo SMC (structures, OBs, FVGs, sweeps)
  run_forex_full.py     one-shot deep-history validation runner
```

## Reproducing

Raw market data is not redistributed here (HistData/Binance/broker terms). To re-run:
M1 FX data from [HistData.com](https://www.histdata.com) resampled to M15/H1/H4, or
Binance klines for crypto; drop CSVs under `data/` and run
`python engine/run_forex_full.py`. The engine is deterministic — the JSON in
`results/` is the exact output of the runs described above.

Run the app locally:

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Lessons (the actual deliverable)

1. A 4-year backtest **with a passing walk-forward** can still be luck.
2. Cross-data-source replication is brutal and underused: PF 2.25 → 1.1 on a feed swap.
3. One outlier symbol carrying the basket, changing identity across datasets = noise.
4. Flat parameter response (all sweeps → PF ~0.7) means there's no signal underneath.
5. An ablation can be real (kill zones) while the strategy isn't.
6. Audit lookahead first; a clean audit is what lets you *believe* a negative result and stop.
7. A falsified backtest is the cheapest losing trade you'll ever make: this one cost
   CPU hours instead of −68%.

## License & disclaimer

Code: MIT. Indicator logic adapted from LuxAlgo's Smart Money Concepts
(TradingView, CC BY-NC-SA 4.0) — that module inherits its license; non-commercial
research use.

Nothing here is financial advice. Backtests — especially failed ones — do not
predict future returns.
