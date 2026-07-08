"""
data.py — 数据加载 + 多周期指标 + 无未来函数对齐
=================================================
职责:
  1. 读 MT5 导出的 CSV(time, OHLC, tick_volume, spread_price)
  2. 在每个周期上分别计算 smc() / liquidity_sweeps() 指标
  3. 把 4H/1H/5M 的指标【按"最近一根已收盘"】对齐到 15M 决策时间轴
     —— 用 merge_asof(direction='backward'),严格杜绝前瞻

⚠ 时间约定:MT5 的 bar.time 是【开盘时间】。
  close_time = time + 周期时长。对齐一律用 close_time,保证"已收盘"。
"""
from __future__ import annotations
import os
from typing import Dict, List
import numpy as np
import pandas as pd

from smc_indicators import smc, liquidity_sweeps

# ------------------------------------------------------------
# 周期映射
# ------------------------------------------------------------
TF_TD = {"5M": pd.Timedelta("5min"), "15M": pd.Timedelta("15min"),
         "1H": pd.Timedelta("1h"),  "4H": pd.Timedelta("4h")}
TF_RULE = {"5M": "5min", "15M": "15min", "1H": "1h", "4H": "4h"}

# 各周期进 panel 的列(entry_tf 全留,其余裁剪 + 前缀)
KEEP_BIAS = ["swing_trend", "swing_high_level", "swing_low_level", "equilibrium",
             "premium_top", "premium_bottom", "discount_top", "discount_bottom",
             "eqh", "eql", "weak_high", "strong_high", "weak_low", "strong_low",
             "swing_label", "er", "range_high", "range_low"]   # opt1: ER + 区间边界
KEEP_POI = ["swing_bull_ob_high", "swing_bull_ob_low", "swing_bull_ob_active",
            "swing_bear_ob_high", "swing_bear_ob_low", "swing_bear_ob_active",
            "internal_bull_ob_high", "internal_bull_ob_low", "internal_bull_ob_active",
            "internal_bear_ob_high", "internal_bear_ob_low", "internal_bear_ob_active",
            "swing_choch", "swing_choch_bear", "equilibrium",
            "discount_top", "discount_bottom", "premium_top", "premium_bottom",
            "swing_high_level", "swing_low_level", "eqh", "eql"]
KEEP_TP1 = ["swing_high_level", "swing_low_level",
            "bullish_fvg_top", "bullish_fvg_bottom",
            "bearish_fvg_top", "bearish_fvg_bottom"]


# ============================================================
# 加载
# ============================================================
def load_csv(path: str) -> pd.DataFrame:
    """读单个 CSV,返回 time/open/high/low/close/tick_volume/spread_price"""
    df = pd.read_csv(path)
    df["time"] = pd.to_datetime(df["time"], format="%Y.%m.%d %H:%M:%S")
    df = df.sort_values("time").reset_index(drop=True)
    if "spread_price" not in df.columns:
        df["spread_price"] = np.nan
    return df


def add_close_time(df: pd.DataFrame, tf: str) -> pd.DataFrame:
    df = df.copy()
    df["close_time"] = df["time"] + TF_TD[tf]
    return df


# ============================================================
# 指标计算
# ============================================================
def compute_tf_indicators(df: pd.DataFrame, tf: str, params, is_entry: bool) -> pd.DataFrame:
    """在单个周期上计算指标。df 需含 time/OHLC/tick_volume。"""
    vol = df["tick_volume"].values if "tick_volume" in df.columns else np.ones(len(df))
    work = pd.DataFrame({
        "Open": df["open"].values, "High": df["high"].values,
        "Low": df["low"].values,   "Close": df["close"].values,
        "Volume": vol,
    })

    if tf == params.bias_tf:
        out = smc(work, swing_length=params.bias_swing_len, internal_length=5)
        # opt1: Kaufman 效率比(regime) + 滚动区间边界(BSL/SSL)
        c = out["Close"].to_numpy()
        N = params.er_len
        change = np.abs(c - np.roll(c, N))
        vol = pd.Series(np.abs(np.diff(c, prepend=c[0]))).rolling(N, min_periods=1).sum().to_numpy()
        er = np.divide(change, vol, out=np.zeros_like(change), where=vol > 0)
        er[:N] = np.nan
        out["er"] = er
        out["range_high"] = out["High"].rolling(params.range_len, min_periods=params.range_len).max().to_numpy()
        out["range_low"] = out["Low"].rolling(params.range_len, min_periods=params.range_len).min().to_numpy()
    elif tf == params.poi_tf:
        out = smc(work, swing_length=params.poi_swing_len,
                  internal_length=params.poi_internal_len)
    elif tf == params.tp1_tf:
        out = smc(work, swing_length=params.tp1_swing_len, internal_length=5)
    else:  # entry_tf
        out = smc(work, swing_length=50, internal_length=params.mss_len)

    if is_entry:
        out = liquidity_sweeps(out, length=params.sweep_len, area="wick")
        # ATR(14) 供 SL 缓冲用
        h, l, c = out["High"].values, out["Low"].values, out["Close"].values
        pc = np.roll(c, 1); pc[0] = c[0]
        tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
        out["atr14"] = pd.Series(tr).rolling(14, min_periods=1).mean().values
        out = add_breaker_ifvg(out, ifvg_max_age=params.ifvg_max_age)   # opt2: BPR + IFVG

    # 还原对齐用的列
    out["time"] = df["time"].values
    out["close_time"] = df["time"].values + TF_TD[tf]
    out["spread_price"] = df["spread_price"].values
    return out


def add_breaker_ifvg(out: pd.DataFrame, ifvg_max_age: int = 60) -> pd.DataFrame:
    """在入场 TF 上派生【破位块 BPR】与【反转缺口 IFVG】入场区(规格 §6 v2 · opt2)。
    全部在【事件根】发出(稀疏,与 FVG 同),区间已归一化为 top≥bottom。

    破位块(Breaker):OB 被实体击穿那根,指标会把该 OB 的 high/low 抹成 NaN,
      故用 shift(1) 恢复"击穿前一根仍 active 的 OB 区间":
      - bull_breaker(多头支撑)= 前【空头 OB】被向上击穿(bear_ob_mitigated)
      - bear_breaker(空头阻力)= 前【多头 OB】被向下击穿(bull_ob_mitigated)
    反转缺口(IFVG):反向 FVG 被实体收盘穿越 → 极性翻转:
      - bull_ifvg = 空头 FVG 被收盘上穿(c>top)→ 翻转为支撑
      - bear_ifvg = 多头 FVG 被收盘下破(c<bottom)→ 翻转为阻力
    """
    n = len(out)
    # —— 破位块:多/空两侧分别取 internal+swing 中先发生的那个 ——
    def _brk(side):
        mit = out[side + "_mitigated"].fillna(False).to_numpy(dtype=bool)
        hi = out[side + "_high"].shift(1).to_numpy()
        lo = out[side + "_low"].shift(1).to_numpy()
        return np.where(mit, hi, np.nan), np.where(mit, lo, np.nan)
    bbh1, bbl1 = _brk("internal_bear_ob")     # 空 OB 被破 → 多头破位块
    bbh2, bbl2 = _brk("swing_bear_ob")
    rbh1, rbl1 = _brk("internal_bull_ob")     # 多 OB 被破 → 空头破位块
    rbh2, rbl2 = _brk("swing_bull_ob")
    bull_bk_h = np.where(~np.isnan(bbh1), bbh1, bbh2); bull_bk_l = np.where(~np.isnan(bbl1), bbl1, bbl2)
    bear_bk_h = np.where(~np.isnan(rbh1), rbh1, rbh2); bear_bk_l = np.where(~np.isnan(rbl1), rbl1, rbl2)
    out["bull_breaker_top"] = np.fmax(bull_bk_h, bull_bk_l)
    out["bull_breaker_bottom"] = np.fmin(bull_bk_h, bull_bk_l)
    out["bear_breaker_top"] = np.fmax(bear_bk_h, bear_bk_l)
    out["bear_breaker_bottom"] = np.fmin(bear_bk_h, bear_bk_l)

    # —— IFVG:扫描活跃反向 FVG,收盘穿越则翻转(max_age 根后作废)——
    c = out["Close"].to_numpy()
    bft, bfb = out["bearish_fvg_top"].to_numpy(), out["bearish_fvg_bottom"].to_numpy()
    uft, ufb = out["bullish_fvg_top"].to_numpy(), out["bullish_fvg_bottom"].to_numpy()
    bull_t = np.full(n, np.nan); bull_b = np.full(n, np.nan)
    bear_t = np.full(n, np.nan); bear_b = np.full(n, np.nan)
    act_bear, act_bull = [], []
    for i in range(n):
        if not np.isnan(bft[i]):
            act_bear.append((i, max(bft[i], bfb[i]), min(bft[i], bfb[i])))
        if not np.isnan(uft[i]):
            act_bull.append((i, max(uft[i], ufb[i]), min(uft[i], ufb[i])))
        keep = []
        for (j, tp, bo) in act_bear:
            if i - j > ifvg_max_age:
                continue
            if c[i] > tp:
                bull_t[i], bull_b[i] = tp, bo
            else:
                keep.append((j, tp, bo))
        act_bear = keep
        keep = []
        for (j, tp, bo) in act_bull:
            if i - j > ifvg_max_age:
                continue
            if c[i] < bo:
                bear_t[i], bear_b[i] = tp, bo
            else:
                keep.append((j, tp, bo))
        act_bull = keep
    out["bull_ifvg_top"] = bull_t; out["bull_ifvg_bottom"] = bull_b
    out["bear_ifvg_top"] = bear_t; out["bear_ifvg_bottom"] = bear_b
    return out


def _select_prefixed(df: pd.DataFrame, keep: List[str], prefix: str) -> pd.DataFrame:
    cols = [c for c in keep if c in df.columns]
    sub = df[["close_time"] + cols].copy()
    sub = sub.rename(columns={c: prefix + c for c in cols})
    return sub.sort_values("close_time").reset_index(drop=True)


# ============================================================
# 对齐成决策面板
# ============================================================
def build_panel(by_tf: Dict[str, pd.DataFrame], params) -> pd.DataFrame:
    """
    by_tf: {tf_str: 已算好指标的 df}。以 entry_tf 为基准时间轴,
    把 4H/1H/5M 用 merge_asof(backward) 贴上"最近已收盘"的值。
    """
    base = by_tf[params.entry_tf].sort_values("close_time").reset_index(drop=True)

    pieces = [
        (params.bias_tf, KEEP_BIAS, "h4_"),
        (params.poi_tf,  KEEP_POI,  "h1_"),
        (params.tp1_tf,  KEEP_TP1,  "m5_"),
    ]
    panel = base
    for tf, keep, prefix in pieces:
        if tf not in by_tf:
            continue
        right = _select_prefixed(by_tf[tf], keep, prefix)
        panel = pd.merge_asof(panel, right, on="close_time", direction="backward")
    return panel


def add_prev_day_levels(panel: pd.DataFrame, entry_df: pd.DataFrame) -> pd.DataFrame:
    """给 panel 贴【前一日高低 PDH/PDL】(UTC 日)。无前瞻:某日 H/L 仅在该日收盘后可用,
    故 avail_time = day + 1D,再 merge_asof(backward)。TP2='pdhpdl' 用。"""
    d = entry_df[["time", "high", "low"]].copy()
    d["day"] = d["time"].dt.floor("1D")
    daily = d.groupby("day").agg(pdh=("high", "max"), pdl=("low", "min")).reset_index()
    daily["close_time"] = daily["day"] + pd.Timedelta("1D")   # 当日收盘后才可引用
    right = daily[["close_time", "pdh", "pdl"]].sort_values("close_time").reset_index(drop=True)
    panel = pd.merge_asof(panel.sort_values("close_time"), right,
                          on="close_time", direction="backward")
    return panel


def prepare(raw_by_tf: Dict[str, pd.DataFrame], params) -> pd.DataFrame:
    """raw_by_tf: {tf: 原始 OHLCV df} → 决策面板"""
    by_tf = {}
    for tf, df in raw_by_tf.items():
        is_entry = (tf == params.entry_tf)
        by_tf[tf] = compute_tf_indicators(df, tf, params, is_entry)
    panel = build_panel(by_tf, params)
    panel = add_prev_day_levels(panel, raw_by_tf[params.entry_tf])
    return panel


# ============================================================
# 合成数据冒烟测试
# ============================================================
def _synthetic_m5(n_days: int = 30, seed: int = 7) -> pd.DataFrame:
    """生成 n_days 的 M5 合成 OHLCV(带趋势+噪声),用于验证管线。"""
    rng = np.random.default_rng(seed)
    bars = n_days * 24 * 12  # 每天 288 根 M5
    idx = pd.date_range("2024-01-01", periods=bars, freq="5min")
    t = np.arange(bars)
    mid = 2000 + 40 * np.sin(2 * np.pi * t / (288 * 7)) + 0.002 * t
    noise = np.cumsum(rng.standard_normal(bars)) * 0.5
    close = mid + noise
    spread = np.abs(rng.standard_normal(bars)) * 0.3 + 0.5
    high = close + np.abs(rng.standard_normal(bars)) * 0.6
    low = close - np.abs(rng.standard_normal(bars)) * 0.6
    open_ = np.concatenate([[close[0]], close[:-1]])
    return pd.DataFrame({
        "time": idx, "open": open_, "high": np.maximum(high, np.maximum(open_, close)),
        "low": np.minimum(low, np.minimum(open_, close)), "close": close,
        "tick_volume": rng.integers(50, 500, bars).astype(float),
        "spread_price": spread,
    })


def _resample(m5: pd.DataFrame, rule: str) -> pd.DataFrame:
    g = m5.set_index("time").resample(rule).agg(
        open=("open", "first"), high=("high", "max"), low=("low", "min"),
        close=("close", "last"), tick_volume=("tick_volume", "sum"),
        spread_price=("spread_price", "mean")).dropna().reset_index()
    return g


if __name__ == "__main__":
    from config import StrategyParams
    p = StrategyParams()

    print("=" * 64)
    print("data.py 冒烟测试 — 合成数据 + 多周期对齐")
    print("=" * 64)

    m5 = _synthetic_m5(n_days=40)
    raw = {
        "5M":  m5,
        "15M": _resample(m5, "15min"),
        "1H":  _resample(m5, "1h"),
        "4H":  _resample(m5, "4h"),
    }
    for tf, df in raw.items():
        print(f"  {tf:>4s}: {len(df):>6d} 根  {df['time'].iloc[0]} → {df['time'].iloc[-1]}")

    panel = prepare(raw, p)
    print(f"\n面板: {panel.shape[0]} 行 × {panel.shape[1]} 列(基准=15M)")

    n_bias = panel["h4_swing_trend"].notna().sum()
    n_poi_ob = panel[["h1_swing_bull_ob_active", "h1_internal_bull_ob_active"]].any(axis=1).sum()
    n_sweep_cols = [c for c in panel.columns if c in ("ph", "pl", "ph_crossed", "pl_crossed")]
    n_fvg = panel["bullish_fvg_top"].notna().sum() + panel["bearish_fvg_top"].notna().sum()

    print(f"  贴上 4H 方向的行数:      {n_bias}")
    print(f"  有活跃 1H 牛市 OB 的行数: {n_poi_ob}")
    print(f"  15M FVG 总数(牛+熊):    {n_fvg}")
    print(f"  扫单列是否就位:          {n_sweep_cols}")
    print(f"  15M internal_choch 次数:  {int(panel['internal_choch'].sum())} (牛) / "
          f"{int(panel['internal_choch_bear'].sum())} (熊)")

    sample_cols = ["close_time", "close", "spread_price", "h4_swing_trend",
                   "h1_swing_bull_ob_active", "internal_choch",
                   "bullish_fvg_top", "m5_swing_high_level"]
    sample_cols = [c for c in sample_cols if c in panel.columns]
    print("\n面板抽样(中段 5 行):")
    print(panel[sample_cols].iloc[len(panel)//2: len(panel)//2 + 5].to_string(index=False))

    print("\n✅ 管线跑通:加载→多周期指标→无未来函数对齐 OK")
