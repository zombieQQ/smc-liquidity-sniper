"""
SMC Liquidity Sniper — interactive research report.

A multi-timeframe ICT/SMC intraday strategy, implemented as a lookahead-free
event-driven backtest, validated across crypto + forex + 16.5 years of deep
history — and honestly falsified. This app is the public write-up.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

# ----------------------------------------------------------------------
BUTTONDOWN_USER = "beautifulboyq"    # buttondown.com newsletter slug
GITHUB_URL = "https://github.com/zombieQQ/smc-liquidity-sniper"
# ----------------------------------------------------------------------

st.set_page_config(
    page_title="SMC Liquidity Sniper — A Falsification Study",
    page_icon="🎯",
    layout="wide",
)

ROOT = os.path.dirname(os.path.abspath(__file__))


@st.cache_data
def load_json(name: str) -> dict:
    with open(os.path.join(ROOT, "results", name)) as f:
        return json.load(f)


@st.cache_data
def load_trades() -> pd.DataFrame | None:
    fp = os.path.join(ROOT, "results", "trades_deep_history.csv")
    if not os.path.exists(fp):
        return None
    tr = pd.read_csv(fp, parse_dates=["open_time"])
    return tr.sort_values("open_time").reset_index(drop=True)


deep = load_json("deep_history_summary.json")
lucky = load_json("lucky_window_exness.json")
crypto = load_json("crypto_summary.json")
trades = load_trades()

GREEN, RED, GREY = "#2ca02c", "#d62728", "#888888"


def pf_colors(values, threshold=1.0):
    return [GREEN if v >= threshold else RED for v in values]


# ======================================================================
# Header
# ======================================================================
st.title("🎯 SMC Liquidity Sniper")
st.markdown(
    "**A fully mechanical ICT / Smart Money Concepts intraday strategy — "
    "built, backtested without lookahead, and falsified.**"
)
st.error(
    "**Verdict: no robust edge.** 11 FX pairs × 16.5 years × 325 trades → "
    "profit factor **0.74**, −68% total return. An intermediate 4-year window "
    "looked great (PF 2.25, walk-forward passed) — deep history and a "
    "data-source swap revealed it was luck. **This page explains how a "
    "seductive backtest dies under proper validation.**"
)

h = deep["headline"]
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Trades", h["trades"])
c2.metric("Win rate", f"{h['win_rate_pct']}%")
c3.metric("Profit factor", f"{h['profit_factor']:.2f}")
c4.metric("Total return", f"{h['return_pct']:+.1f}%")
c5.metric("Max drawdown", f"{h['max_dd_pct']:.1f}%")
st.caption(
    f"Final validation: {deep['meta']['pairs']} FX pairs · "
    f"{deep['meta']['period']} · risk {deep['meta']['risk_per_trade_pct']}% "
    f"per trade · {deep['meta']['data_source']}"
)

tab_res, tab_strat, tab_method, tab_journey, tab_lessons = st.tabs(
    ["📉 Results", "🎯 Strategy", "🔬 Methodology", "📖 The Journey", "🧠 Lessons"]
)

# ======================================================================
# Results
# ======================================================================
with tab_res:
    st.subheader("Portfolio equity, 2010 – 2026")

    risk = st.slider(
        "Risk per trade (%) — pure money management: same trade sequence, "
        "compounding only",
        0.5, 2.0, 1.5, 0.1,
    )
    rk = risk / 100.0

    if trades is not None:
        eq = 10_000.0
        xs, ys = [], []
        for t, r in zip(trades["open_time"], trades["pnl_R"]):
            eq *= 1.0 + rk * r
            xs.append(t)
            ys.append(eq)
        curve = pd.Series(ys, index=pd.DatetimeIndex(xs))
        note = "Real per-trade equity (each point = one closed trade)."
    else:
        # Fallback: yearly reconstruction from per-year R totals
        eq = 10_000.0
        xs, ys = [], []
        for row in deep["per_year"]:
            eq *= float(np.exp(rk * row["total_R"]))
            xs.append(pd.Timestamp(f"{row['year']}-12-31"))
            ys.append(eq)
        curve = pd.Series(ys, index=pd.DatetimeIndex(xs))
        note = "Approximate curve reconstructed from yearly R totals."

    dd = (curve / curve.cummax() - 1.0).min() * 100
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=curve.index, y=curve.values, mode="lines",
                   line=dict(color=RED, width=2), name="Equity")
    )
    fig.add_hline(y=10_000, line_dash="dot", line_color=GREY,
                  annotation_text="start $10,000")
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=30, b=10),
                      yaxis_title="Equity ($)", showlegend=False)
    st.plotly_chart(fig, use_container_width=True)
    st.caption(
        f"{note} At {risk:.1f}% risk per trade: final equity "
        f"**${curve.iloc[-1]:,.0f}** ({curve.iloc[-1]/10_000-1:+.1%}), "
        f"max drawdown **{dd:.1f}%**. Changing risk % cannot save a negative-"
        "expectancy sequence — it only picks how fast you lose."
    )

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Profit factor by year")
        py = pd.DataFrame(deep["per_year"])
        fig = go.Figure(
            go.Bar(x=py["year"], y=py["profit_factor"],
                   marker_color=pf_colors(py["profit_factor"]),
                   text=py["trades"], textposition="outside")
        )
        fig.add_hline(y=1.0, line_dash="dash", line_color=GREY)
        fig.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10),
                          yaxis_title="PF (bar label = trades)")
        st.plotly_chart(fig, use_container_width=True)
        st.caption(
            "2010–2021 loses almost every year (2018: PF 0.04). Only "
            "2023–2024 looks good — exactly the window short backtests see."
        )
    with col2:
        st.subheader("Total R by pair")
        ps = pd.DataFrame(deep["per_symbol"]).sort_values("total_R")
        fig = go.Figure(
            go.Bar(x=ps["total_R"], y=ps["symbol"], orientation="h",
                   marker_color=pf_colors(ps["total_R"], threshold=0.0))
        )
        fig.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10),
                          xaxis_title="Total R (16.5 years)")
        st.plotly_chart(fig, use_container_width=True)
        st.caption(
            "8 of 11 pairs lose. The one winner (AUDJPY, PF 2.25 on 20 "
            "trades) is the same 'one lucky symbol' pattern seen with ETH "
            "in crypto and GBPUSD on the broker window — the outlier "
            "rotates across datasets, which is what randomness looks like."
        )

    st.subheader("Robustness checks — all pointing the same way")
    r1, r2, r3 = st.columns(3)
    with r1:
        st.markdown("**Leave-one-symbol-out** — remove any single pair and "
                    "the basket PF stays 0.67–0.82. The loss is broad, not "
                    "driven by one bad symbol.")
        loso = pd.DataFrame(deep["loso"]).rename(
            columns={"excluded": "Excluded", "profit_factor": "Basket PF",
                     "trades": "Trades"})
        st.dataframe(loso, hide_index=True, height=240)
    with r2:
        st.markdown("**Stop-loss buffer sweep** — 0.3–1.5×ATR all land at "
                    "PF 0.69–0.74. There is no parameter to tune your way "
                    "out of this.")
        buf = pd.DataFrame(deep["sl_buffer_sweep"]).rename(
            columns={"buffer_atr": "SL buffer ×ATR", "trades": "Trades",
                     "profit_factor": "PF", "max_dd_pct": "Max DD %",
                     "win_rate_pct": "Win %", "total_R": "Total R"})
        st.dataframe(buf[["SL buffer ×ATR", "Trades", "Win %", "PF",
                          "Max DD %"]], hide_index=True, height=240)
    with r3:
        st.markdown("**Risk-per-trade ladder** — position sizing changes "
                    "nothing but the speed of the bleed.")
        rl = pd.DataFrame(deep["risk_ladder"]).rename(
            columns={"risk_pct": "Risk %", "final_equity": "Final $",
                     "return_pct": "Return %", "max_dd_pct": "Max DD %"})
        st.dataframe(rl, hide_index=True, height=240)

# ======================================================================
# Strategy
# ======================================================================
with tab_strat:
    st.subheader("What was tested")
    st.markdown("""
A faithful, fully mechanical port of a discretionary ICT/SMC intraday model.
Every rule is bound to a pre-computed indicator column (a Python port of the
LuxAlgo *Smart Money Concepts* logic) — zero subjective judgment.

**The timeframe ladder**

| Step | Timeframe | Rule |
|---|---|---|
| 1 · Bias | 4H | `swing_trend` (structure of 50-bar swings) sets long/short only. No-trade gates: bias flipped < 6 bars ago, price inside equilibrium ±5% band |
| 2 · POI | 1H | Candidate order blocks (swing + internal), hard premium/discount filter, scored (swing > internal, discount depth, freshness, distance) → **top-1 only** |
| 3 · Trigger | 15M | Liquidity **sweep** of a 14-bar pivot (wick pierces, close reclaims) → market structure shift → displacement-leg **FVG** within 2 bars |
| 4 · Entry | 15M | Limit order at **CE** (FVG midpoint). TTL 8 bars, unfilled → cancel |
| 5 · Exits | 15M / 4H | TP1 = nearest opposing 15M swing, clamped to [1.5R, 2R], close 50%, SL→breakeven; TP2 = 4H swing (external liquidity) |

**Two MSS confirmation modes were tested**

- `choch` (original spec): after the sweep, wait for an independent 15M
  change-of-character. Kills 84% of sweeps (666 → 100 setups).
- `reclaim` (Turtle-Soup style): sweep + close back through the pivot *is*
  the structure shift. 6× more trades (705 → 647 setups converted), and on
  the 4-year broker window PF held above 2 — this became the final config.

**Risk & account rules**

- 1.5% of equity per trade (position size from SL distance; SL = wick ± 0.5×ATR(14))
- Daily circuit breaker −3%, pause after 3 consecutive losses, 1 setup at a time
- **Kill zones**: London 02:00–05:00 & NY 07:00–10:00 (New York time,
  DST-aware). On forex this is structural: same rules with kill zones off →
  PF 0.72 on the broker window.
""")
    st.info(
        "The point was never to strawman SMC: the port was faithful, the "
        "sweep/reclaim trigger *does* concentrate volatility, and the "
        "kill-zone ablation shows real session structure. The chain just "
        "has no net edge after costs across regimes."
    )

# ======================================================================
# Methodology
# ======================================================================
with tab_method:
    st.subheader("Backtest engineering — where most SMC backtests lie")
    st.markdown("""
**No-lookahead multi-timeframe alignment.** Each timeframe (15M/1H/4H) gets
its own indicator pass; higher-timeframe columns are joined to the 15M
decision axis with `merge_asof(direction="backward")` **on bar close time** —
a decision at 15M bar *t* can only see 4H/1H bars that have already closed:

```python
panel = pd.merge_asof(
    entry_tf_frame,            # 15M decision axis (close_time)
    htf_frame.add_prefix("h4_"),
    on="close_time",           # bar CLOSE time, not open time
    direction="backward",      # last fully closed HTF bar only
)
```

**Pivot confirmation lag.** A swing pivot of length *n* only exists *n* bars
after the extreme. The indicator port records it at `i + n` (no repainting),
and legs/FVGs are read from `i − n` windows. This is the single most common
source of fake SMC results.

**Execution realism.** Event-driven engine on the 15M axis: fills on the
*next* bar, limit orders fill only if price trades through, same-bar SL+TP
resolves as SL (conservative), buys fill at ask (spread), slippage =
0.5 × spread on stop-outs.

**Costs.**
- Forex (broker dataset): real per-bar spread column exported from MT5
- Forex (deep history): fixed synthetic spreads per pair
- Crypto: round-trip bps (spread + taker fee) folded into fills

**Validation protocol** (what actually killed the strategy):
1. Ablations with controls — kill zones on/off, MSS mode, TP variants
2. Walk-forward split (train < 2025 / test ≥ 2025)
3. Concentration checks — profit share of top symbol, leave-one-symbol-out
4. Parameter sweeps — risk %, SL buffer (flat PF response = nothing to tune)
5. **Deep history** — 16.5 years instead of a lucky 4-year window
6. **Cross-data-source replication** — same window, independent data feed
""")
    st.warning(
        "A strategy that passes 1–4 can still fail 5–6. This one did "
        "exactly that. The full lookahead audit (pivot lag, merge direction, "
        "next-bar fills, resample close-time alignment) came back clean — "
        "the negative result is real, and so was the earlier lucky positive."
    )

# ======================================================================
# The Journey
# ======================================================================
with tab_journey:
    st.subheader("Act 1 — Crypto spot: no edge (and a first outlier)")
    st.markdown(
        f"*{crypto['meta']['universe']}, {crypto['meta']['period']}, "
        f"{crypto['meta']['data_source']}*"
    )
    st.markdown(
        f"- Every variant: basket PF **{crypto['headline']['basket_pf_range'][0]}–"
        f"{crypto['headline']['basket_pf_range'][1]}**, return "
        f"**{crypto['headline']['basket_return_range_pct'][0]}% to "
        f"{crypto['headline']['basket_return_range_pct'][1]}%** over 7.5 years\n"
        f"- The one winner: **ETH PF 2.47 (+33%)** — 1 of 10 coins = "
        f"survivorship bias, not signal (LTC 0.21, BNB 0.30)\n"
        f"- Rescue attempts that failed honestly:"
    )
    st.dataframe(
        pd.DataFrame(crypto["experiments"]).rename(
            columns={"name": "Experiment", "outcome": "Outcome"}),
        hide_index=True,
    )

    st.subheader("Act 2 — Forex, broker data: the seduction (PF 2.25)")
    lh = lucky["headline"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Trades", lh["trades"])
    m2.metric("Profit factor", f"{lh['profit_factor']:.2f}")
    m3.metric("Return (4.1y)", f"+{lh['return_pct']}%")
    m4.metric("Max drawdown", f"{lh['max_dd_pct']}%")
    st.markdown("""
Moving to ICT's home turf (FX majors, kill zones ON, real per-bar broker
spreads) produced something that looked like a career: **PF 2.25 over 4.1
years**, walk-forward passed (train 2.35 / test 2.03), **every single year
profitable**, and a clean structural ablation (kill zones off → PF 0.72).

Two red flags were visible even then: GBPUSD alone contributed **58%** of
profits (standalone PF 11; basket without it → 1.55), and EURUSD — the most
liquid pair on earth — *lost* money (PF 0.25).
""")

    st.subheader("Act 3 — Deep history + data-source swap: falsified")
    comp = pd.DataFrame([
        {"Test": "Broker window (Exness, real spreads)", "Period": "2022–2026 · 8 pairs",
         "Trades": "64", "PF": 2.25, "Outcome": "looks amazing"},
        {"Test": "Same rules, independent data (HistData)", "Period": "2022–2026 (same window)",
         "Trades": "—", "PF": 1.1, "Outcome": "star pair does not replicate (GBPUSD PF 1.13)"},
        {"Test": "Deep history (HistData)", "Period": "2010–2026 · 11 pairs",
         "Trades": "325", "PF": 0.74, "Outcome": "−68%, DD −76% — falsified"},
    ])
    st.dataframe(comp, hide_index=True)
    st.markdown("""
The 2022–2026 profit was a **lucky window on a lucky data source**. A real
edge survives a data-source swap; this one lost its best trades the moment
the feed changed. And the "one hero symbol" kept rotating — ETH (crypto),
GBPUSD (broker window), AUDJPY (deep history) — which is precisely the
signature of noise.
""")

# ======================================================================
# Lessons
# ======================================================================
with tab_lessons:
    st.subheader("What this project actually produced")
    st.markdown("""
Not a money machine — a **validated falsification pipeline** and a set of
expensive lessons, free for you:

1. **A 4-year backtest with walk-forward can still be luck.** Train/test
   split passed (2.35 / 2.03) on a window that deep history exposed as one
   of the only profitable stretches in 16 years.
2. **Cross-data-source replication is a brutal, underused test.** Same
   rules, same window, different feed: PF 2.25 → 1.1. If your edge lives in
   one broker's ticks, it isn't an edge.
3. **Watch the hero-symbol rotation.** ETH → GBPUSD → AUDJPY. One outlier
   carrying the basket that *changes identity across datasets* is noise
   wearing a costume.
4. **Flat parameter response is diagnostic.** Risk % and SL buffer sweeps
   all landing at PF ~0.7 means there is no signal underneath — tuning
   would only fit noise.
5. **Some ablations are real even when the strategy isn't.** Kill zones
   on/off (PF 2.25 vs 0.72, structural across 72 trades) shows genuine
   session structure in FX — the *entry chain* just doesn't monetize it.
6. **Audit lookahead before believing anything** — pivot confirmation lag,
   close-time joins, next-bar fills. A clean audit is what lets you trust a
   negative result (and stop).
7. **Negative results are the cheapest trades you'll ever make.** The
   entire study cost some CPU hours. Trading this live at 1.5% risk would
   have cost −68% and a −76% drawdown.

**What survives:** the lookahead-free multi-TF engine, the cost models, and
the validation protocol — currently being pointed at mechanically different
families (trend / momentum / volatility breakout).
""")

# ======================================================================
# Sidebar
# ======================================================================
with st.sidebar:
    st.markdown("### About")
    st.markdown(
        "Independent quant research. I implement discretionary trading "
        "models as mechanical, lookahead-free backtests and publish what "
        "actually happens — including the failures."
    )
    st.markdown(f"[⭐ Source code on GitHub]({GITHUB_URL})")
    st.divider()
    st.markdown("### 📬 Get the next study")
    st.markdown(
        "One email when the next strategy report drops (trend/momentum "
        "families are next). No spam."
    )
    components.html(
        f"""
        <form
          action="https://buttondown.com/api/emails/embed-subscribe/{BUTTONDOWN_USER}"
          method="post" target="popupwindow"
          onsubmit="window.open('https://buttondown.com/{BUTTONDOWN_USER}', 'popupwindow')"
          style="display:flex;flex-direction:column;gap:8px;font-family:sans-serif;">
          <input type="email" name="email" placeholder="you@example.com" required
            style="padding:8px;border:1px solid #ccc;border-radius:6px;font-size:14px;"/>
          <input type="submit" value="Subscribe"
            style="padding:8px;border:none;border-radius:6px;background:#ff4b4b;
                   color:white;font-weight:600;cursor:pointer;font-size:14px;"/>
        </form>
        """,
        height=100,
    )
    st.divider()
    st.caption(
        "Nothing here is financial advice. Backtests — especially failed "
        "ones — do not predict future returns. Indicator logic adapted from "
        "LuxAlgo's Smart Money Concepts (CC BY-NC-SA 4.0)."
    )
