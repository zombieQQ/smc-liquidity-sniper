"""
run_forex_full.py — 外汇 v2.1+reclaim · 一键完整验证(扩品种后直接重跑)
==========================================================================
自动发现 data/ 下所有 *_M15.csv(剔黄金),新增品种自动建缓存。一次产出:
  ① 组合汇总 + 剔最大贡献品种后 PF(广谱性核心问题)
  ② 分品种战绩
  ③ 时间分段 walk-forward(训练/测试 PF)
  ④ 分年 PF
  ⑤ 品种留一法 LOSO
锁定 forex_preset(reclaim·KZ·结构TP1·4H TP2·0.5ATR·1.5%),不调参,只验证。
用法: python3 engine/run_forex_full.py  (CSV 放在 repo 根的 data/ 下)
"""
from __future__ import annotations
import os, glob
import numpy as np
import pandas as pd

from config import forex_preset
from data import load_csv, prepare
from engine import Engine

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_panel_cache")
EXCLUDE = {"XAUUSDm", "XAUUSD"}
INIT, RISK, SPLIT_YEAR, GMT = 10_000.0, 0.015, 2025, 0


def discover():
    syms = [os.path.basename(f).replace("_M15.csv", "")
            for f in sorted(glob.glob(os.path.join(DATA_DIR, "*_M15.csv")))]
    return [s for s in syms if s not in EXCLUDE]


def spec_for(c, sym):
    from config import SymbolSpec
    base = sym if sym in c.symbols else (sym[:-1] if sym[:-1] in c.symbols else None)
    s = c.symbols[base] if base else SymbolSpec(sym, 100_000, 3 if "JPY" in sym else 5)
    s.server_gmt_offset = GMT
    return s


def get_panel(sym):
    os.makedirs(CACHE, exist_ok=True)
    fp = os.path.join(CACHE, f"{sym}_fx.pkl")
    if os.path.exists(fp):
        return pd.read_pickle(fp)
    print(f"  (建缓存 {sym} …)", flush=True)
    raw = {"15M": load_csv(os.path.join(DATA_DIR, f"{sym}_M15.csv")),
           "1H": load_csv(os.path.join(DATA_DIR, f"{sym}_H1.csv")),
           "4H": load_csv(os.path.join(DATA_DIR, f"{sym}_H4.csv"))}
    panel = prepare(raw, forex_preset().params); panel.to_pickle(fp); return panel


def stats(tr):
    if len(tr) == 0:
        return dict(n=0, wr=np.nan, totR=0.0, pf=np.nan, avgR=np.nan)
    w = tr[tr.pnl_R > 0].pnl_R.sum(); l = abs(tr[tr.pnl_R <= 0].pnl_R.sum())
    return dict(n=len(tr), wr=(tr.pnl_R > 0).mean()*100, totR=tr.pnl_R.sum(),
                pf=(w/l if l > 0 else np.inf), avgR=tr.pnl_R.mean())


def perf(tr):
    tr = tr.sort_values("open_time"); eq = INIT; curve = []
    for r in tr.pnl_R:
        eq += r * (eq*RISK); curve.append(eq)
    e = pd.Series(curve)
    dd = ((e-e.cummax())/e.cummax()).min()*100 if len(e) else 0
    s = stats(tr)
    yrs = max((tr.open_time.max()-tr.open_time.min()).days/365.25, 0.1)
    return dict(**s, ret=(eq/INIT-1)*100, cagr=((eq/INIT)**(1/yrs)-1)*100, dd=dd)


def sline(name, s):
    if s["n"] == 0:
        return f"  {name:<14}{'0':>4}"
    return (f"  {name:<14}{s['n']:>4}{s['wr']:>6.0f}%{s['totR']:>+8.1f}R{s['pf']:>7.2f}"
            f"{s.get('avgR',0):>+8.3f}R")


def main():
    syms = discover()
    if not syms:
        print("⚠ data/ 下无 *_M15.csv"); return
    allt = []
    spans = []
    for sym in syms:
        panel = get_panel(sym)
        spans += [panel["close_time"].iloc[0], panel["close_time"].iloc[-1]]
        c = forex_preset(); eng = Engine(c, spec_for(c, sym)); eng.run(panel)
        cl = pd.DataFrame(eng.closed)
        if len(cl):
            cl["open_time"] = pd.to_datetime(cl["open_time"]); cl["sym"] = sym
            cl["year"] = cl.open_time.dt.year; allt.append(cl)
    tr = pd.concat(allt, ignore_index=True)
    p = perf(tr)

    print("\n" + "=" * 72)
    print(f"SMC 外汇 v2.1+reclaim · 完整验证 · {len(syms)} 品种")
    print(f"  {min(spans)} → {max(spans)}   风险 {RISK:.1%} · 0.5ATR · KZ开")
    print("=" * 72)

    # ① 组合 + 剔最大贡献
    top = tr.groupby("sym").pnl_R.sum().idxmax()
    ex = perf(tr[tr.sym != top])
    print(f"\n【①组合】{p['n']}笔 胜率{p['wr']:.0f}% PF {p['pf']:.2f} 总R{p['totR']:+.1f} "
          f"收益{p['ret']:+.1f}% CAGR{p['cagr']:+.1f}% 回撤{p['dd']:.1f}%")
    print(f"   剔最大贡献({top})后 → PF {ex['pf']:.2f} / 总R {ex['totR']:+.1f} / "
          f"收益 {ex['ret']:+.1f}%   ← 广谱性核心")

    # ② 分品种
    print(f"\n【②分品种】{'品种':<12}{'笔数':>4}{'胜率':>6}{'总R':>8}{'PF':>7}{'均R':>8}")
    for sym, g in tr.groupby("sym"):
        print(sline(sym, stats(g)))

    # ③ 时间分段
    print(f"\n【③时间分段】{'':<6}{'笔数':>4}{'胜率':>6}{'总R':>8}{'PF':>7}{'均R':>8}")
    print(sline(f"训练<{SPLIT_YEAR}", stats(tr[tr.year < SPLIT_YEAR])))
    print(sline(f"测试≥{SPLIT_YEAR}", stats(tr[tr.year >= SPLIT_YEAR])))

    # ④ 分年
    print(f"\n【④分年】")
    for y, g in tr.groupby("year"):
        print(sline(str(y), stats(g)))

    # ⑤ LOSO
    print(f"\n【⑤品种留一(剔它后篮子PF)】")
    for sym in syms:
        rest = stats(tr[tr.sym != sym])
        if rest["n"]:
            print(f"  剔 {sym:<10} → PF {rest['pf']:>5.2f}  ({rest['n']}笔)")


if __name__ == "__main__":
    main()
