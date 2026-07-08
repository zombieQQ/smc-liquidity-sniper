"""
smc_indicators.py
=================
TradingView Pine Script → Python 平移翻译

指标 1: Liquidity Swings [LuxAlgo]  →  liquidity_sweeps()
指标 2: Smart Money Concepts [LuxAlgo] →  smc()

纯特征计算函数 —— 不含任何买卖逻辑。
输入: 标准 pandas.DataFrame (需包含 Open, High, Low, Close, Volume 列)
输出: 在原 DataFrame 上附加指标列后返回

Attribution / License
---------------------
Python port of "Smart Money Concepts" and "Liquidity Swings" by LuxAlgo
(https://www.tradingview.com/u/LuxAlgo/), original Pine Script published
under CC BY-NC-SA 4.0. This derived module inherits that license:
non-commercial use, attribution required, share-alike. It is included here
for research reproducibility only.
"""

import numpy as np
import pandas as pd
from typing import Tuple

# ============================================================
# 通用辅助函数
# ============================================================

def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    统一列名为首字母大写格式 (Open, High, Low, Close, Volume)
    兼容 QuantConnect 的小写列名 (open, high, low, close, volume)
    """
    mapping = {}
    for std_name in ['Open', 'High', 'Low', 'Close', 'Volume']:
        for col in df.columns:
            if col.lower() == std_name.lower():
                mapping[col] = std_name
                break
    if mapping:
        df = df.rename(columns=mapping)
    return df

# ============================================================
# 通用辅助函数
# ============================================================

def _true_range(high: np.ndarray, low: np.ndarray, close: np.ndarray) -> np.ndarray:
    """计算 True Range"""
    prev_close = np.roll(close, 1)
    prev_close[0] = close[0]
    tr1 = high - low
    tr2 = np.abs(high - prev_close)
    tr3 = np.abs(low - prev_close)
    return np.maximum(np.maximum(tr1, tr2), tr3)


def _atr_array(high: np.ndarray, low: np.ndarray, close: np.ndarray,
               length: int = 200) -> np.ndarray:
    """
    计算 ATR (Average True Range)
    对应 Pine Script: ta.atr(200)
    使用 RMA (Wilder's smoothing) 方式做向量化近似
    """
    tr = _true_range(high, low, close)
    # Wilder's RMA: rma = (prev_rma * (length-1) + tr) / length
    atr = np.empty_like(tr)
    # 前 length 根用 SMA 初始化
    if len(tr) >= length:
        atr[:length] = np.nan
        atr[length - 1] = np.mean(tr[:length])
        for i in range(length, len(tr)):
            atr[i] = (atr[i - 1] * (length - 1) + tr[i]) / length
    else:
        atr[:] = np.mean(tr)
    return atr


def _rolling_highest(series: np.ndarray, length: int) -> np.ndarray:
    """
    ta.highest(source, length) 等效：
    过去 length 根 K 线（含当前）的最高值
    """
    result = np.empty_like(series)
    result[:length - 1] = np.nan
    for i in range(length - 1, len(series)):
        result[i] = np.max(series[i - length + 1:i + 1])
    return result


def _rolling_lowest(series: np.ndarray, length: int) -> np.ndarray:
    """
    ta.lowest(source, length) 等效：
    过去 length 根 K 线（含当前）的最低值
    """
    result = np.empty_like(series)
    result[:length - 1] = np.nan
    for i in range(length - 1, len(series)):
        result[i] = np.min(series[i - length + 1:i + 1])
    return result


def _pivot_high(high: np.ndarray, length: int) -> np.ndarray:
    """
    检测 pivot high，等效 Pine Script: ta.pivothigh(length, length)

    参数:
        high: 最高价数组
        length: 左右各 length 根 K 线
    返回:
        与 high 等长的数组。若 bar i-length 是 pivot high，
        则在 bar i 处返回 high[i-length]；否则为 NaN。

    逻辑对应 Pine Script 第 152 行: ph = ta.pivothigh(length, length)
    检测有 length 根 K 线的延迟（需要右侧确认）。
    """
    n = len(high)
    result = np.full(n, np.nan)

    for i in range(length, n - length):
        # 检查 high[i] 是否严格高于左右各 length 根 K 线
        left_max = np.max(high[i - length:i])
        right_max = np.max(high[i + 1:i + length + 1])
        if high[i] > left_max and high[i] > right_max:
            # pivot 在 bar i 确认，检测信号记录在 bar i+length
            result[i + length] = high[i]

    return result


def _pivot_low(low: np.ndarray, length: int) -> np.ndarray:
    """
    检测 pivot low，等效 Pine Script: ta.pivotlow(length, length)
    逻辑同上，方向相反。
    对应 Pine Script 第 190 行: pl = ta.pivotlow(length, length)
    """
    n = len(low)
    result = np.full(n, np.nan)

    for i in range(length, n - length):
        left_min = np.min(low[i - length:i])
        right_min = np.min(low[i + 1:i + length + 1])
        if low[i] < left_min and low[i] < right_min:
            result[i + length] = low[i]

    return result


# ============================================================
# 指标 1: Liquidity Swings [LuxAlgo]
# ============================================================

def liquidity_sweeps(
    df: pd.DataFrame,
    length: int = 14,
    area: str = 'wick',
    filter_by: str = 'count'
) -> pd.DataFrame:
    """
    Liquidity Swings [LuxAlgo] — Python 平移

    核心逻辑：
      1. 检测 pivot high / pivot low（ta.pivothigh / ta.pivotlow）
      2. 对每个 pivot 定义一个「流动性区域」(top, btm)
      3. 统计后续有多少根 K 线的价格范围与该区域重叠（流动性扫荡计数）
      4. 检测价格是否突破了 pivot 水平（crossed）

    参数:
        df:         含 Open, High, Low, Close, Volume 的 DataFrame
        length:     Pivot 回溯周期，默认 14
        area:       流动性区域定义方式
                    'wick' = Wick Extremity（影线极值）
                    'full' = Full Range（完整范围）
        filter_by:  过滤方式 'count' 或 'volume'

    返回:
        附加了以下新列的 DataFrame:
          ph             - pivot high 检测信号（对应原版 ph）
          pl             - pivot low 检测信号（对应原版 pl）
          ph_top         - pivot high 区域上边界
          ph_btm         - pivot high 区域下边界
          pl_top         - pivot low 区域上边界
          pl_btm         - pivot low 区域下边界
          ph_count       - pivot high 的累计扫荡次数
          ph_vol         - pivot high 的累计扫荡量
          pl_count       - pivot low 的累计扫荡次数
          pl_vol         - pivot low 的累计扫荡量
          ph_crossed     - pivot high 是否已被收盘价突破
          pl_crossed     - pivot low 是否已被收盘价突破
    """
    df = df.copy()
    df = _normalize_columns(df)
    n = len(df)

    high = df['High'].values
    low = df['Low'].values
    close = df['Close'].values
    open_ = df['Open'].values
    volume = df['Volume'].values

    # ----------------------------------------------------------
    # Step 1: 检测 pivot  —— 对应 Pine Script 第 152、190 行
    # ----------------------------------------------------------
    ph_signal = _pivot_high(high, length)   # ta.pivothigh(length, length)
    pl_signal = _pivot_low(low, length)     # ta.pivotlow(length, length)

    # ----------------------------------------------------------
    # Step 2: 逐根 K 线维护状态 —— 对应 Pine Script 第 150-223 行的 var 变量逻辑
    # ----------------------------------------------------------
    # 输出数组
    ph_top_arr = np.full(n, np.nan)
    ph_btm_arr = np.full(n, np.nan)
    pl_top_arr = np.full(n, np.nan)
    pl_btm_arr = np.full(n, np.nan)
    ph_count_arr = np.zeros(n)
    ph_vol_arr = np.zeros(n)
    pl_count_arr = np.zeros(n)
    pl_vol_arr = np.zeros(n)
    ph_crossed_arr = np.full(n, False)
    pl_crossed_arr = np.full(n, False)

    # ---- Pivot High 状态变量（对应 Pine Script 第 132-138 行 var 变量） ----
    cur_ph_top = np.nan       # 当前活跃 pivot high 的上边界
    cur_ph_btm = np.nan       # 当前活跃 pivot high 的下边界
    cur_ph_crossed = False    # 是否已被突破
    cur_ph_count = 0          # 累计扫荡次数
    cur_ph_vol = 0.0          # 累计扫荡量
    cur_ph_pivot_bar = -1     # pivot K 线的实际索引（n - length 处）

    # ---- Pivot Low 状态变量（对应 Pine Script 第 140-148 行 var 变量） ----
    cur_pl_top = np.nan
    cur_pl_btm = np.nan
    cur_pl_crossed = False
    cur_pl_count = 0
    cur_pl_vol = 0.0
    cur_pl_pivot_bar = -1

    for i in range(n):
        # ================================================================
        # Pivot High 处理 —— 对应 Pine Script 第 152-186 行
        # ================================================================
        if not np.isnan(ph_signal[i]):
            # 新 pivot high 检测到 —— 对应 Pine Script 第 158 行: if ph and showTop
            pivot_bar = i - length   # pivot 实际发生在 length 根 K 线前
            cur_ph_top = high[pivot_bar]

            # 对应 Pine Script 第 160-162 行: ph_btm 的计算
            if area == 'wick':
                # Wick Extremity: max(close[length], open[length])
                cur_ph_btm = max(close[pivot_bar], open_[pivot_bar])
            else:
                # Full Range: low[length]
                cur_ph_btm = low[pivot_bar]

            cur_ph_pivot_bar = pivot_bar
            cur_ph_crossed = False      # 对应 Pine Script 第 165 行: ph_crossed := false
            cur_ph_count = 0            # 对应 Pine Script 第 47-52 行: 新 pivot 重置 count/vol
            cur_ph_vol = 0.0
        else:
            # 无新 pivot —— 累计统计扫荡次数
            # 对应 Pine Script 第 53-63 行 get_counts 函数的 else 分支
            if i >= length and cur_ph_pivot_bar >= 0:
                check_idx = i - length
                # 只统计 pivot K 线之后的 bar  —— 避免前瞻偏差
                if check_idx > cur_ph_pivot_bar:
                    # 对应 Pine Script 第 60 行:
                    # vol += low[length] < top and high[length] > btm ? volume[length] : 0
                    overlaps = (low[check_idx] < cur_ph_top and
                                high[check_idx] > cur_ph_btm)
                    if overlaps:
                        cur_ph_count += 1       # 对应 Pine Script 第 62 行
                        cur_ph_vol += volume[check_idx]  # 对应 Pine Script 第 60 行

            # 检测突破 —— 对应 Pine Script 第 170 行: ph_crossed := close > ph_top ? true : ph_crossed
            if not np.isnan(cur_ph_top) and close[i] > cur_ph_top:
                cur_ph_crossed = True

        # 记录当前 K 线状态
        ph_top_arr[i] = cur_ph_top
        ph_btm_arr[i] = cur_ph_btm
        ph_count_arr[i] = cur_ph_count
        ph_vol_arr[i] = cur_ph_vol
        ph_crossed_arr[i] = cur_ph_crossed

        # ================================================================
        # Pivot Low 处理 —— 对应 Pine Script 第 188-223 行
        # ================================================================
        if not np.isnan(pl_signal[i]):
            # 新 pivot low 检测到 —— 对应 Pine Script 第 196 行: if pl and showBtm
            pivot_bar = i - length
            cur_pl_btm = low[pivot_bar]

            # 对应 Pine Script 第 197-199 行: pl_top 的计算
            if area == 'wick':
                # Wick Extremity: min(close[length], open[length])
                cur_pl_top = min(close[pivot_bar], open_[pivot_bar])
            else:
                # Full Range: high[length]
                cur_pl_top = high[pivot_bar]

            cur_pl_pivot_bar = pivot_bar
            cur_pl_crossed = False       # 对应 Pine Script 第 203 行
            cur_pl_count = 0
            cur_pl_vol = 0.0
        else:
            # 累计统计
            if i >= length and cur_pl_pivot_bar >= 0:
                check_idx = i - length
                if check_idx > cur_pl_pivot_bar:
                    overlaps = (low[check_idx] < cur_pl_top and
                                high[check_idx] > cur_pl_btm)
                    if overlaps:
                        cur_pl_count += 1
                        cur_pl_vol += volume[check_idx]

            # 检测向下突破 —— 对应 Pine Script 第 208 行:
            # pl_crossed := close < pl_btm ? true : pl_crossed
            if not np.isnan(cur_pl_btm) and close[i] < cur_pl_btm:
                cur_pl_crossed = True

        pl_top_arr[i] = cur_pl_top
        pl_btm_arr[i] = cur_pl_btm
        pl_count_arr[i] = cur_pl_count
        pl_vol_arr[i] = cur_pl_vol
        pl_crossed_arr[i] = cur_pl_crossed

    # ----------------------------------------------------------
    # Step 3: 附加到 DataFrame
    # ----------------------------------------------------------
    df['ph'] = ph_signal
    df['pl'] = pl_signal
    df['ph_top'] = ph_top_arr
    df['ph_btm'] = ph_btm_arr
    df['pl_top'] = pl_top_arr
    df['pl_btm'] = pl_btm_arr
    df['ph_count'] = ph_count_arr
    df['ph_vol'] = ph_vol_arr
    df['pl_count'] = pl_count_arr
    df['pl_vol'] = pl_vol_arr
    df['ph_crossed'] = ph_crossed_arr
    df['pl_crossed'] = pl_crossed_arr

    return df


# ============================================================
# 指标 2: Smart Money Concepts [LuxAlgo]
# ============================================================

def smc(
    df: pd.DataFrame,
    swing_length: int = 50,
    internal_length: int = 5,
    show_internals: bool = True,
    show_swing_structure: bool = True,
    show_order_blocks: bool = True,
    show_eqh_eql: bool = True,
    eqh_eql_length: int = 3,
    eqh_eql_threshold: float = 0.1,
    show_premium_discount: bool = True,
    ob_filter: str = 'atr',
    ob_mitigation: str = 'highlow',
    fvg_auto_threshold: bool = True,
) -> pd.DataFrame:
    """
    Smart Money Concepts [LuxAlgo] — Python 平移

    SMC 核心概念提取：
      - Leg 检测：通过相对高低点判断当前腿的方向
      - 结构 (Structure)：BOS（趋势延续）/ CHoCH（趋势反转）
      - Order Blocks：供需区 —— 结构突破时 K 线的最高/最低范围
      - Fair Value Gaps：价格跳空缺口
      - Equal Highs / Equal Lows：流动性区域
      - Premium / Discount Zones：基于摆动极值的溢价/折价区
      - Swing Labels：HH, HL, LH, LL

    参数:
        df:                     含 OHLCV 的 DataFrame
        swing_length:           摆动结构检测的 K 线数，默认 50
        swing_length:           内部结构检测的 K 线数，默认 5
        show_internals:         是否计算内部结构
        show_swing_structure:   是否计算摆动结构
        show_order_blocks:      是否计算 Order Blocks
        show_eqh_eql:           是否检测 Equal Highs/Lows
        eqh_eql_length:         EQH/EQL 确认 K 线数，默认 3
        eqh_eql_threshold:      EQH/EQL 灵敏度阈值 (0~0.5)，默认 0.1
        show_premium_discount:  是否计算溢价/折价区
        ob_filter:              OB 过滤方式 'atr' 或 'range'
        ob_mitigation:          OB  mitigation 方式 'close' 或 'highlow'
        fvg_auto_threshold:     FVG 是否自动阈值

    返回:
        附加了 SMC 指标列的 DataFrame
    """
    df = df.copy()
    df = _normalize_columns(df)
    n = len(df)

    high = df['High'].values
    low = df['Low'].values
    close = df['Close'].values
    open_ = df['Open'].values
    volume = df['Volume'].values

    # ============================================================
    # 预计算: ATR / 波动率 —— 对应 Pine Script 第 318-322 行
    # ============================================================
    atr = _atr_array(high, low, close, 200)                 # ta.atr(200)

    tr = _true_range(high, low, close)
    cum_tr = np.cumsum(tr)
    bar_indices = np.arange(1, n + 1, dtype=np.float64)
    cum_mean_range = cum_tr / bar_indices                    # ta.cum(ta.tr) / bar_index

    # volatilityMeasure: 对应 Pine Script 第 320 行
    vol_measure = atr if ob_filter == 'atr' else cum_mean_range

    # highVolatilityBar: 对应 Pine Script 第 322 行
    high_vol = (high - low) >= (2.0 * vol_measure)

    # parsedHigh / parsedLow: 对应 Pine Script 第 324-326 行
    # 高波动 K 线的高低点互换以过滤噪音
    parsed_high = np.where(high_vol, low, high)
    parsed_low = np.where(high_vol, high, low)

    # ============================================================
    # Mitigation source —— 对应 Pine Script 第 314-316 行
    # ============================================================
    bear_mit = close if ob_mitigation == 'close' else high    # bearish OB mitigation
    bull_mit = close if ob_mitigation == 'close' else low     # bullish OB mitigation

    # ============================================================
    # 初始化输出列
    # ============================================================
    # Swing 结构
    swing_leg_arr = np.full(n, np.nan, dtype=np.float64)
    swing_high_level = np.full(n, np.nan)
    swing_low_level = np.full(n, np.nan)
    swing_trend_arr = np.zeros(n, dtype=np.int8)
    swing_bos_bull = np.full(n, False)
    swing_choch_bull = np.full(n, False)
    swing_bos_bear = np.full(n, False)
    swing_choch_bear = np.full(n, False)
    swing_label_arr = np.full(n, '', dtype=object)

    # Internal 结构
    internal_leg_arr = np.full(n, np.nan, dtype=np.float64)
    internal_high_level = np.full(n, np.nan)
    internal_low_level = np.full(n, np.nan)
    internal_trend_arr = np.zeros(n, dtype=np.int8)
    internal_bos_bull = np.full(n, False)
    internal_choch_bull = np.full(n, False)
    internal_bos_bear = np.full(n, False)
    internal_choch_bear = np.full(n, False)

    # Order Blocks —— 四类独立输出（对应 Pine Script 内部/摆动 × 牛/熊 OB）
    # 最近一个未失效的 OB 边界
    swing_bull_ob_high = np.full(n, np.nan)
    swing_bull_ob_low = np.full(n, np.nan)
    swing_bear_ob_high = np.full(n, np.nan)
    swing_bear_ob_low = np.full(n, np.nan)
    internal_bull_ob_high = np.full(n, np.nan)
    internal_bull_ob_low = np.full(n, np.nan)
    internal_bear_ob_high = np.full(n, np.nan)
    internal_bear_ob_low = np.full(n, np.nan)
    # 是否有活跃的未失效 OB
    swing_bull_ob_active = np.full(n, False)
    swing_bear_ob_active = np.full(n, False)
    internal_bull_ob_active = np.full(n, False)
    internal_bear_ob_active = np.full(n, False)
    # 新 OB 形成信号（在突破发生的 bar 上标记）
    swing_bull_ob_new = np.full(n, False)
    swing_bear_ob_new = np.full(n, False)
    internal_bull_ob_new = np.full(n, False)
    internal_bear_ob_new = np.full(n, False)
    # OB 失效信号
    swing_bull_ob_mitigated = np.full(n, False)
    swing_bear_ob_mitigated = np.full(n, False)
    internal_bull_ob_mitigated = np.full(n, False)
    internal_bear_ob_mitigated = np.full(n, False)

    # FVG
    bullish_fvg_top = np.full(n, np.nan)
    bullish_fvg_bottom = np.full(n, np.nan)
    bearish_fvg_top = np.full(n, np.nan)
    bearish_fvg_bottom = np.full(n, np.nan)

    # EQH / EQL
    eqh_arr = np.full(n, False)
    eql_arr = np.full(n, False)

    # Premium / Discount
    premium_top = np.full(n, np.nan)
    premium_bottom = np.full(n, np.nan)
    equilibrium_level = np.full(n, np.nan)
    discount_top = np.full(n, np.nan)
    discount_bottom = np.full(n, np.nan)

    # Strong/Weak High/Low
    strong_high_arr = np.full(n, False)
    weak_high_arr = np.full(n, False)
    strong_low_arr = np.full(n, False)
    weak_low_arr = np.full(n, False)

    # High volatility marker
    high_volatility_arr = high_vol.copy()

    # ============================================================
    # 状态变量 —— 对应 Pine Script 第 242-298 行的 var 变量
    # ============================================================
    # --- Swing pivots (对应 pivot swingHigh / swingLow) ---
    sh_cur = np.nan    # swingHigh.currentLevel
    sh_last = np.nan   # swingHigh.lastLevel
    sh_crossed = False
    sh_bar_idx = -1

    sl_cur = np.nan    # swingLow.currentLevel
    sl_last = np.nan
    sl_crossed = False
    sl_bar_idx = -1

    s_trend = 0        # swingTrend.bias: 1=bullish, -1=bearish

    # --- Internal pivots (对应 pivot internalHigh / internalLow) ---
    ih_cur = np.nan
    ih_last = np.nan
    ih_crossed = False
    ih_bar_idx = -1

    il_cur = np.nan
    il_last = np.nan
    il_crossed = False
    il_bar_idx = -1

    i_trend = 0        # internalTrend.bias

    # --- Trailing extremes (对应 trailingExtremes trailing) ---
    trail_top = -np.inf
    trail_bottom = np.inf
    trail_bar_idx = -1
    trail_last_top_time = -1
    trail_last_bottom_time = -1

    # --- EQH/EQL pivots (对应 pivot equalHigh / equalLow) ---
    eqh_cur = np.nan
    eqh_last = np.nan
    eql_cur = np.nan
    eql_last = np.nan
    eqh_bar_idx = -1
    eql_bar_idx = -1

    # --- Leg values (每个 size 独立的 var leg，对应 Pine Script 第 341 行) ---
    swing_leg_val = 0      # BULLISH_LEG=1, BEARISH_LEG=0
    internal_leg_val = 0
    eqh_eql_leg_val = 0

    # --- Order Block 列表 ---
    swing_obs = []         # list of dict: {bar_high, bar_low, bias, bar_idx}
    internal_obs = []

    # --- FVG 列表 ---
    fvg_list = []          # list of dict: {top, bottom, bias}

    # --- 前一根 leg 值（用于检测变化）---
    prev_swing_leg = 0
    prev_internal_leg = 0
    prev_eqh_eql_leg = 0

    # ============================================================
    # 主循环 —— 逐根 K 线处理状态机
    # ============================================================
    for i in range(n):
        # ========================================================
        # Leg 检测 —— 对应 Pine Script 第 340-349 行 leg() 函数
        # ========================================================

        # --- Swing leg (size = swing_length) ---
        if i >= swing_length:
            check_idx = i - swing_length
            # 对应 Pine Script 第 342 行: newLegHigh = high[size] > ta.highest(size)
            # ta.highest(size) = 最近 size 根 K 线的最高价
            window_h = high[check_idx + 1:i + 1]
            if len(window_h) > 0 and high[check_idx] > np.max(window_h):
                swing_leg_val = 0   # BEARISH_LEG —— 对应第 346 行
            # 对应 Pine Script 第 343 行: newLegLow = low[size] < ta.lowest(size)
            window_l = low[check_idx + 1:i + 1]
            if len(window_l) > 0 and low[check_idx] < np.min(window_l):
                swing_leg_val = 1   # BULLISH_LEG —— 对应第 348 行

        swing_leg_arr[i] = swing_leg_val

        # --- Internal leg (size = internal_length, 默认 5) ---
        if i >= internal_length:
            check_idx = i - internal_length
            window_h = high[check_idx + 1:i + 1]
            if len(window_h) > 0 and high[check_idx] > np.max(window_h):
                internal_leg_val = 0
            window_l = low[check_idx + 1:i + 1]
            if len(window_l) > 0 and low[check_idx] < np.min(window_l):
                internal_leg_val = 1

        internal_leg_arr[i] = internal_leg_val

        # --- EQH/EQL leg (size = eqh_eql_length, 默认 3) ---
        if i >= eqh_eql_length:
            check_idx = i - eqh_eql_length
            window_h = high[check_idx + 1:i + 1]
            if len(window_h) > 0 and high[check_idx] > np.max(window_h):
                eqh_eql_leg_val = 0
            window_l = low[check_idx + 1:i + 1]
            if len(window_l) > 0 and low[check_idx] < np.min(window_l):
                eqh_eql_leg_val = 1

        # ========================================================
        # 新 pivot 检测 —— 对应 Pine Script 第 354-364 行
        # startOfNewLeg / startOfBullishLeg / startOfBearishLeg
        # ========================================================
        # Swing
        swing_new_pivot = (swing_leg_val != prev_swing_leg) and i > 0
        swing_pivot_low = (swing_leg_val == 1 and prev_swing_leg == 0)    # 0→1: 牛市腿开始
        swing_pivot_high = (swing_leg_val == 0 and prev_swing_leg == 1)   # 1→0: 熊市腿开始

        # Internal
        internal_new_pivot = (internal_leg_val != prev_internal_leg) and i > 0
        internal_pivot_low = (internal_leg_val == 1 and prev_internal_leg == 0)
        internal_pivot_high = (internal_leg_val == 0 and prev_internal_leg == 1)

        # EQH/EQL
        eqh_eql_new_pivot = (eqh_eql_leg_val != prev_eqh_eql_leg) and i > 0
        eqh_eql_pivot_low = (eqh_eql_leg_val == 1 and prev_eqh_eql_leg == 0)
        eqh_eql_pivot_high = (eqh_eql_leg_val == 0 and prev_eqh_eql_leg == 1)

        # ========================================================
        # Swing pivot 更新 —— 对应 Pine Script 第 412-460 行
        # getCurrentStructure(swing_length, false, false)
        # ========================================================
        if swing_new_pivot:
            if swing_pivot_low:
                # 牛市 pivot low —— 对应 Pine Script 第 419-439 行
                sw_pivot_bar = i - swing_length   # pivot K 线实际索引
                if sw_pivot_bar >= 0:
                    # 对应第 426-430 行
                    sl_last = sl_cur
                    sl_cur = low[sw_pivot_bar]
                    sl_crossed = False
                    sl_bar_idx = sw_pivot_bar

                    # 对应第 432-436 行: 更新 trailing bottom
                    trail_bottom = sl_cur
                    trail_bar_idx = sw_pivot_bar
                    trail_last_bottom_time = sw_pivot_bar

                    # 对应第 438-439 行: swing label
                    if not np.isnan(sl_last):
                        swing_label_arr[i] = 'LL' if sl_cur < sl_last else 'HL'
            else:
                # 熊市 pivot high —— 对应 Pine Script 第 440-460 行
                sw_pivot_bar = i - swing_length
                if sw_pivot_bar >= 0:
                    # 对应第 447-451 行
                    sh_last = sh_cur
                    sh_cur = high[sw_pivot_bar]
                    sh_crossed = False
                    sh_bar_idx = sw_pivot_bar

                    # 对应第 453-457 行
                    trail_top = sh_cur
                    trail_bar_idx = sw_pivot_bar
                    trail_last_top_time = sw_pivot_bar

                    if not np.isnan(sh_last):
                        swing_label_arr[i] = 'HH' if sh_cur > sh_last else 'LH'

        # ========================================================
        # Internal pivot 更新 —— 对应 Pine Script 第 412-460 行
        # getCurrentStructure(internal_length, false, true)
        # ========================================================
        if show_internals and internal_new_pivot:
            if internal_pivot_low:
                int_pivot_bar = i - internal_length
                if int_pivot_bar >= 0:
                    il_last = il_cur
                    il_cur = low[int_pivot_bar]
                    il_crossed = False
                    il_bar_idx = int_pivot_bar
            else:
                int_pivot_bar = i - internal_length
                if int_pivot_bar >= 0:
                    ih_last = ih_cur
                    ih_cur = high[int_pivot_bar]
                    ih_crossed = False
                    ih_bar_idx = int_pivot_bar

        # ========================================================
        # EQH/EQL pivot 更新 —— 对应 Pine Script 第 788-789 行
        # getCurrentStructure(eqh_eql_length, true)
        # ========================================================
        if show_eqh_eql and eqh_eql_new_pivot:
            if eqh_eql_pivot_low:
                eq_pivot_bar = i - eqh_eql_length
                if eq_pivot_bar >= 0:
                    # 对应 Pine Script 第 422-424 行:
                    # 检查与前一个 pivot low 的距离是否在 threshold * ATR 内
                    if (not np.isnan(eql_cur) and
                            abs(eql_cur - low[eq_pivot_bar]) < eqh_eql_threshold * atr[i]):
                        eql_arr[i] = True
                    eql_last = eql_cur
                    eql_cur = low[eq_pivot_bar]
                    eql_bar_idx = eq_pivot_bar
            else:
                eq_pivot_bar = i - eqh_eql_length
                if eq_pivot_bar >= 0:
                    # 对应 Pine Script 第 443-445 行
                    if (not np.isnan(eqh_cur) and
                            abs(eqh_cur - high[eq_pivot_bar]) < eqh_eql_threshold * atr[i]):
                        eqh_arr[i] = True
                    eqh_last = eqh_cur
                    eqh_cur = high[eq_pivot_bar]
                    eqh_bar_idx = eq_pivot_bar

        # ========================================================
        # Swing 结构突破检测 —— 对应 Pine Script 第 554-615 行
        # displayStructure(false) → 检查 close 突破 swing pivot
        # ========================================================
        if show_swing_structure:
            # ---- 牛市突破 (close 上穿 pivot high) ----
            # 对应 Pine Script 第 571 行: ta.crossover(close, p_ivot.currentLevel)
            if (not np.isnan(sh_cur) and not sh_crossed and
                    i > 0 and close[i - 1] <= sh_cur and close[i] > sh_cur):
                # 对应第 572 行: tag = t_rend.bias == BEARISH ? CHOCH : BOS
                if s_trend == -1:  # BEARISH → 反转 = CHoCH
                    swing_choch_bull[i] = True
                else:             # 延续 = BOS
                    swing_bos_bull[i] = True

                sh_crossed = True
                s_trend = 1  # BULLISH

                # 存储 Order Block —— 对应 Pine Script 第 589-590 行
                # storeOrdeBlock(p_ivot, internal=false, bias=BULLISH)
                if show_order_blocks and sh_bar_idx >= 0:
                    # 对应 Pine Script 第 519-528 行: 牛市 OB
                    # parsedLows.slice(p_ivot.barIndex, bar_index) — 不包含当前bar
                    seg_lows = parsed_low[sh_bar_idx:i]  # 左闭右开，对应 Pine slice
                    if len(seg_lows) > 0:
                        min_idx_rel = np.argmin(seg_lows)
                        ob_bar_idx = sh_bar_idx + min_idx_rel
                        ob_high_val = parsed_high[ob_bar_idx]
                        ob_low_val = parsed_low[ob_bar_idx]
                        swing_obs.append({
                            'bar_high': ob_high_val,
                            'bar_low': ob_low_val,
                            'bias': 1,        # BULLISH
                            'bar_idx': ob_bar_idx,
                        })
                        swing_bull_ob_new[i] = True  # 标记新 Swing Bullish OB 形成
                    if len(swing_obs) > 100:
                        swing_obs.pop(0)

            # ---- 熊市突破 (close 下穿 pivot low) ----
            # 对应 Pine Script 第 596 行: ta.crossunder(close, p_ivot.currentLevel)
            if (not np.isnan(sl_cur) and not sl_crossed and
                    i > 0 and close[i - 1] >= sl_cur and close[i] < sl_cur):
                if s_trend == 1:   # BULLISH → 反转 = CHoCH
                    swing_choch_bear[i] = True
                else:              # 延续 = BOS
                    swing_bos_bear[i] = True

                sl_crossed = True
                s_trend = -1  # BEARISH

                if show_order_blocks and sl_bar_idx >= 0:
                    # 对应 Pine Script 第 516-518 行: 熊市 OB
                    # parsedHighs.slice(p_ivot.barIndex, bar_index) — 不包含当前bar
                    seg_highs = parsed_high[sl_bar_idx:i]
                    if len(seg_highs) > 0:
                        max_idx_rel = np.argmax(seg_highs)
                        ob_bar_idx = sl_bar_idx + max_idx_rel
                        ob_high_val = parsed_high[ob_bar_idx]
                        ob_low_val = parsed_low[ob_bar_idx]
                        swing_obs.append({
                            'bar_high': ob_high_val,
                            'bar_low': ob_low_val,
                            'bias': -1,       # BEARISH
                            'bar_idx': ob_bar_idx,
                        })
                        swing_bear_ob_new[i] = True  # 标记新 Swing Bearish OB 形成
                    if len(swing_obs) > 100:
                        swing_obs.pop(0)

        # ========================================================
        # Internal 结构突破检测 —— 对应 Pine Script 第 554-615 行
        # displayStructure(true) → 检查 close 突破 internal pivot
        # ========================================================
        if show_internals:
            # ---- 牛市突破 ----
            if (not np.isnan(ih_cur) and not ih_crossed and
                    i > 0 and close[i - 1] <= ih_cur and close[i] > ih_cur):
                if i_trend == -1:
                    internal_choch_bull[i] = True
                else:
                    internal_bos_bull[i] = True
                ih_crossed = True
                i_trend = 1

                if show_order_blocks and ih_bar_idx >= 0:
                    seg_lows = parsed_low[ih_bar_idx:i]  # 不包含当前bar
                    if len(seg_lows) > 0:
                        min_idx_rel = np.argmin(seg_lows)
                        ob_bar_idx = ih_bar_idx + min_idx_rel
                        internal_obs.append({
                            'bar_high': parsed_high[ob_bar_idx],
                            'bar_low': parsed_low[ob_bar_idx],
                            'bias': 1,
                            'bar_idx': ob_bar_idx,
                        })
                        internal_bull_ob_new[i] = True  # 标记新 Internal Bullish OB 形成
                    if len(internal_obs) > 100:
                        internal_obs.pop(0)

            # ---- 熊市突破 ----
            if (not np.isnan(il_cur) and not il_crossed and
                    i > 0 and close[i - 1] >= il_cur and close[i] < il_cur):
                if i_trend == 1:
                    internal_choch_bear[i] = True
                else:
                    internal_bos_bear[i] = True
                il_crossed = True
                i_trend = -1

                if show_order_blocks and il_bar_idx >= 0:
                    seg_highs = parsed_high[il_bar_idx:i]  # 不包含当前bar
                    if len(seg_highs) > 0:
                        max_idx_rel = np.argmax(seg_highs)
                        ob_bar_idx = il_bar_idx + max_idx_rel
                        internal_obs.append({
                            'bar_high': parsed_high[ob_bar_idx],
                            'bar_low': parsed_low[ob_bar_idx],
                            'bias': -1,
                            'bar_idx': ob_bar_idx,
                        })
                        internal_bear_ob_new[i] = True  # 标记新 Internal Bearish OB 形成
                    if len(internal_obs) > 100:
                        internal_obs.pop(0)

        # ========================================================
        # Order Block Mitigation 检查 —— 对应 Pine Script 第 484-503 行
        # deleteOrderBlocks() — OB 被突破时移除
        # ========================================================
        if show_order_blocks:
            # Swing Bearish OB mitigation
            for ob in swing_obs[:]:
                if ob['bias'] == -1 and bear_mit[i] > ob['bar_high']:
                    swing_bear_ob_mitigated[i] = True  # 对应 Pine Script 第 495 行
                    swing_obs.remove(ob)
            # Swing Bullish OB mitigation
            for ob in swing_obs[:]:
                if ob['bias'] == 1 and bull_mit[i] < ob['bar_low']:
                    swing_bull_ob_mitigated[i] = True  # 对应 Pine Script 第 500 行
                    swing_obs.remove(ob)

            # Internal Bearish OB mitigation
            for ob in internal_obs[:]:
                if ob['bias'] == -1 and bear_mit[i] > ob['bar_high']:
                    internal_bear_ob_mitigated[i] = True
                    internal_obs.remove(ob)
            # Internal Bullish OB mitigation
            for ob in internal_obs[:]:
                if ob['bias'] == 1 and bull_mit[i] < ob['bar_low']:
                    internal_bull_ob_mitigated[i] = True
                    internal_obs.remove(ob)

            # ---- 记录当前活跃 OB 边界 ----
            # Pine Script unshift 将最新 OB 放在 index 0；我们 append 放在末尾
            # 所以取 [-1] 才是最新的 OB
            # Swing Bullish OB（取最近一个）
            s_bull = [o for o in swing_obs if o['bias'] == 1]
            if s_bull:
                swing_bull_ob_high[i] = s_bull[-1]['bar_high']
                swing_bull_ob_low[i] = s_bull[-1]['bar_low']
                swing_bull_ob_active[i] = True
            # Swing Bearish OB
            s_bear = [o for o in swing_obs if o['bias'] == -1]
            if s_bear:
                swing_bear_ob_high[i] = s_bear[-1]['bar_high']
                swing_bear_ob_low[i] = s_bear[-1]['bar_low']
                swing_bear_ob_active[i] = True
            # Internal Bullish OB
            i_bull = [o for o in internal_obs if o['bias'] == 1]
            if i_bull:
                internal_bull_ob_high[i] = i_bull[-1]['bar_high']
                internal_bull_ob_low[i] = i_bull[-1]['bar_low']
                internal_bull_ob_active[i] = True
            # Internal Bearish OB
            i_bear = [o for o in internal_obs if o['bias'] == -1]
            if i_bear:
                internal_bear_ob_high[i] = i_bear[-1]['bar_high']
                internal_bear_ob_low[i] = i_bear[-1]['bar_low']
                internal_bear_ob_active[i] = True

        # ========================================================
        # Fair Value Gap 检测 —— 对应 Pine Script 第 637-652 行
        # drawFairValueGaps()
        # ========================================================
        if i >= 2:
            # 对应 Pine Script 第 638 行:
            # [lastClose, lastOpen, currentHigh, currentLow, last2High, last2Low]
            last_close = close[i - 1]
            last_open = open_[i - 1]
            current_high_ = high[i]
            current_low_ = low[i]
            last2_high = high[i - 2]
            last2_low = low[i - 2]

            # 对应 Pine Script 第 640 行:
            # barDeltaPercent = (lastClose - lastOpen) / (lastOpen * 100)
            if last_open != 0:
                bar_delta_pct = (last_close - last_open) / (last_open * 100.0)
            else:
                bar_delta_pct = 0.0

            # 对应 Pine Script 第 642 行: 自动阈值
            if fvg_auto_threshold:
                # ta.cum(abs(barDeltaPercent)) / bar_index * 2
                if i > 0:
                    cum_abs_delta = np.sum(np.abs(
                        (close[1:i + 1] - open_[1:i + 1]) /
                        np.where(open_[1:i + 1] != 0, open_[1:i + 1] * 100.0, 1.0)
                    ))
                    threshold = cum_abs_delta / (i + 1) * 2
                else:
                    threshold = 0.0
            else:
                threshold = 0.0

            # 对应 Pine Script 第 644 行: 牛市 FVG
            # bullishFairValueGap = currentLow > last2High and lastClose > last2High
            #                      and barDeltaPercent > threshold and newTimeframe
            if (current_low_ > last2_high and last_close > last2_high
                    and bar_delta_pct > threshold):
                bullish_fvg_top[i] = current_low_
                bullish_fvg_bottom[i] = last2_high
                fvg_list.append({
                    'top': current_low_,
                    'bottom': last2_high,
                    'bias': 1,  # BULLISH
                })

            # 对应 Pine Script 第 645 行: 熊市 FVG
            if (current_high_ < last2_low and last_close < last2_low
                    and -bar_delta_pct > threshold):
                bearish_fvg_top[i] = current_high_
                bearish_fvg_bottom[i] = last2_low
                fvg_list.append({
                    'top': current_high_,
                    'bottom': last2_low,
                    'bias': -1,  # BEARISH
                })

        # ========================================================
        # FVG Mitigation —— 对应 Pine Script 第 628-633 行
        # deleteFairValueGaps()
        # ========================================================
        for fvg in fvg_list[:]:
            if fvg['bias'] == 1:  # BULLISH FVG
                # 对应第 630 行: low < FVG.bottom → mitigation
                if low[i] < fvg['bottom']:
                    fvg_list.remove(fvg)
            else:  # BEARISH FVG
                if high[i] > fvg['top']:
                    fvg_list.remove(fvg)

        # ========================================================
        # Trailing Extremes 更新 —— 对应 Pine Script 第 712-716 行
        # updateTrailingExtremes()
        # ========================================================
        if show_premium_discount:
            if high[i] > trail_top:
                trail_top = high[i]
                trail_last_top_time = i
            if low[i] < trail_bottom:
                trail_bottom = low[i]
                trail_last_bottom_time = i

        # ========================================================
        # Premium / Discount Zones —— 对应 Pine Script 第 758-764 行
        # drawPremiumDiscountZones()
        # ========================================================
        if show_premium_discount and not np.isinf(trail_top) and not np.isinf(trail_bottom):
            # 对应 Pine Script 第 759 行: Premium zone
            premium_top[i] = trail_top
            premium_bottom[i] = 0.95 * trail_top + 0.05 * trail_bottom

            # 对应 Pine Script 第 761-762 行: Equilibrium
            eq_level = (trail_top + trail_bottom) / 2.0
            equilibrium_level[i] = eq_level

            # 对应 Pine Script 第 764 行: Discount zone
            discount_top[i] = 0.95 * trail_bottom + 0.05 * trail_top
            discount_bottom[i] = trail_bottom

        # ========================================================
        # Strong/Weak High/Low —— 对应 Pine Script 第 720-736 行
        # drawHighLowSwings()
        # ========================================================
        if show_premium_discount and not np.isinf(trail_top):
            # 对应第 731 行: swingTrend.bias == BEARISH ? 'Strong High' : 'Weak High'
            if s_trend == -1:
                strong_high_arr[i] = True
            else:
                weak_high_arr[i] = True

            # 对应第 736 行: swingTrend.bias == BULLISH ? 'Strong Low' : 'Weak Low'
            if s_trend == 1:
                strong_low_arr[i] = True
            else:
                weak_low_arr[i] = True

        # ========================================================
        # 记录本 K 线状态
        # ========================================================
        swing_high_level[i] = sh_cur
        swing_low_level[i] = sl_cur
        swing_trend_arr[i] = s_trend

        internal_high_level[i] = ih_cur
        internal_low_level[i] = il_cur
        internal_trend_arr[i] = i_trend

        # 更新前一根 leg 值（用于 change 检测）
        prev_swing_leg = swing_leg_val
        prev_internal_leg = internal_leg_val
        prev_eqh_eql_leg = eqh_eql_leg_val

    # ============================================================
    # 附加所有列到 DataFrame
    # ============================================================
    # Swing 结构
    df['swing_leg'] = swing_leg_arr
    df['swing_high_level'] = swing_high_level
    df['swing_low_level'] = swing_low_level
    df['swing_trend'] = swing_trend_arr
    df['swing_bos'] = swing_bos_bull
    df['swing_choch'] = swing_choch_bull
    df['swing_bos_bear'] = swing_bos_bear
    df['swing_choch_bear'] = swing_choch_bear
    df['swing_label'] = swing_label_arr

    # Internal 结构
    df['internal_leg'] = internal_leg_arr
    df['internal_high_level'] = internal_high_level
    df['internal_low_level'] = internal_low_level
    df['internal_trend'] = internal_trend_arr
    df['internal_bos'] = internal_bos_bull
    df['internal_choch'] = internal_choch_bull
    df['internal_bos_bear'] = internal_bos_bear
    df['internal_choch_bear'] = internal_choch_bear

    # Order Blocks —— Swing
    df['swing_bull_ob_high'] = swing_bull_ob_high
    df['swing_bull_ob_low'] = swing_bull_ob_low
    df['swing_bear_ob_high'] = swing_bear_ob_high
    df['swing_bear_ob_low'] = swing_bear_ob_low
    df['swing_bull_ob_active'] = swing_bull_ob_active
    df['swing_bear_ob_active'] = swing_bear_ob_active
    df['swing_bull_ob_new'] = swing_bull_ob_new
    df['swing_bear_ob_new'] = swing_bear_ob_new
    df['swing_bull_ob_mitigated'] = swing_bull_ob_mitigated
    df['swing_bear_ob_mitigated'] = swing_bear_ob_mitigated
    # Order Blocks —— Internal
    df['internal_bull_ob_high'] = internal_bull_ob_high
    df['internal_bull_ob_low'] = internal_bull_ob_low
    df['internal_bear_ob_high'] = internal_bear_ob_high
    df['internal_bear_ob_low'] = internal_bear_ob_low
    df['internal_bull_ob_active'] = internal_bull_ob_active
    df['internal_bear_ob_active'] = internal_bear_ob_active
    df['internal_bull_ob_new'] = internal_bull_ob_new
    df['internal_bear_ob_new'] = internal_bear_ob_new
    df['internal_bull_ob_mitigated'] = internal_bull_ob_mitigated
    df['internal_bear_ob_mitigated'] = internal_bear_ob_mitigated

    # Fair Value Gaps
    df['bullish_fvg_top'] = bullish_fvg_top
    df['bullish_fvg_bottom'] = bullish_fvg_bottom
    df['bearish_fvg_top'] = bearish_fvg_top
    df['bearish_fvg_bottom'] = bearish_fvg_bottom

    # EQH / EQL
    df['eqh'] = eqh_arr
    df['eql'] = eql_arr

    # Premium / Discount Zones
    df['premium_top'] = premium_top
    df['premium_bottom'] = premium_bottom
    df['equilibrium'] = equilibrium_level
    df['discount_top'] = discount_top
    df['discount_bottom'] = discount_bottom

    # Strong/Weak
    df['strong_high'] = strong_high_arr
    df['weak_high'] = weak_high_arr
    df['strong_low'] = strong_low_arr
    df['weak_low'] = weak_low_arr

    # Volatility
    df['high_volatility'] = high_volatility_arr

    return df


# ============================================================
# 测试代码
# ============================================================
if __name__ == '__main__':
    print("=" * 70)
    print("SMC Indicators — 测试运行")
    print("=" * 70)

    # 构造虚拟 OHLC 数据：模拟一段先涨后跌再涨的价格走势
    np.random.seed(42)
    n_bars = 300

    # 基础趋势 + 噪声
    t = np.arange(n_bars)
    trend = 100 + 10 * np.sin(2 * np.pi * t / 100) + 0.05 * t
    noise = np.random.randn(n_bars) * 1.5

    close_prices = trend + noise

    # 构造 OHLC
    high_prices = close_prices + np.abs(np.random.randn(n_bars) * 1.0)
    low_prices = close_prices - np.abs(np.random.randn(n_bars) * 1.0)
    open_prices = close_prices + np.random.randn(n_bars) * 0.5
    volume_prices = np.random.randint(1000, 10000, n_bars)

    # 确保 High >= max(Open, Close) 且 Low <= min(Open, Close)
    for i in range(n_bars):
        mx = max(open_prices[i], close_prices[i])
        mn = min(open_prices[i], close_prices[i])
        if high_prices[i] < mx:
            high_prices[i] = mx + abs(np.random.randn() * 0.3)
        if low_prices[i] > mn:
            low_prices[i] = mn - abs(np.random.randn() * 0.3)

    df = pd.DataFrame({
        'Open': open_prices,
        'High': high_prices,
        'Low': low_prices,
        'Close': close_prices,
        'Volume': volume_prices.astype(float),
    })

    print(f"\n数据规模: {len(df)} 根 K 线")
    print(f"价格范围: {df['Close'].min():.2f} ~ {df['Close'].max():.2f}")

    # ---- 测试 1: Liquidity Swings ----
    print("\n" + "-" * 50)
    print("测试 1: liquidity_sweeps()")
    print("-" * 50)
    df1 = liquidity_sweeps(df, length=14, area='wick')

    ph_count = (~df1['ph'].isna()).sum()
    pl_count = (~df1['pl'].isna()).sum()
    ph_crossed_count = df1['ph_crossed'].sum()
    pl_crossed_count = df1['pl_crossed'].sum()

    print(f"  Pivot High 检测数: {ph_count}")
    print(f"  Pivot Low  检测数: {pl_count}")
    print(f"  Pivot High 累计被突破次数: {ph_crossed_count}")
    print(f"  Pivot Low  累计被突破次数: {pl_crossed_count}")
    print(f"  最大扫荡次数 (ph_count): {df1['ph_count'].max():.0f}")
    print(f"  最大扫荡量   (ph_vol):   {df1['ph_vol'].max():.0f}")

    # 展示最近几个 pivot 信号
    recent_ph = df1[df1['ph'].notna()][['ph', 'ph_top', 'ph_btm', 'ph_count', 'ph_crossed']].tail(3)
    recent_pl = df1[df1['pl'].notna()][['pl', 'pl_top', 'pl_btm', 'pl_count', 'pl_crossed']].tail(3)
    if len(recent_ph) > 0:
        print("\n  最近 Pivot High 信号:")
        print(recent_ph.to_string())
    if len(recent_pl) > 0:
        print("\n  最近 Pivot Low 信号:")
        print(recent_pl.to_string())

    # ---- 测试 2: SMC ----
    print("\n" + "-" * 50)
    print("测试 2: smc()")
    print("-" * 50)
    df2 = smc(df, swing_length=50, internal_length=5)

    swing_bos_total = df2['swing_bos'].sum()
    swing_choch_total = df2['swing_choch'].sum()
    swing_bos_bear_total = df2['swing_bos_bear'].sum()
    swing_choch_bear_total = df2['swing_choch_bear'].sum()
    internal_bos_total = df2['internal_bos'].sum()
    internal_choch_total = df2['internal_choch'].sum()
    fvg_bull_total = df2['bullish_fvg_top'].notna().sum()
    fvg_bear_total = df2['bearish_fvg_top'].notna().sum()
    eqh_total = df2['eqh'].sum()
    eql_total = df2['eql'].sum()

    print(f"  Swing 牛市 BOS:    {swing_bos_total}")
    print(f"  Swing 牛市 CHoCH:  {swing_choch_total}")
    print(f"  Swing 熊市 BOS:    {swing_bos_bear_total}")
    print(f"  Swing 熊市 CHoCH:  {swing_choch_bear_total}")
    print(f"  Internal 牛市 BOS: {internal_bos_total}")
    print(f"  Internal 牛市 CHoCH:{internal_choch_total}")
    print(f"  牛市 FVG 数:       {fvg_bull_total}")
    print(f"  熊市 FVG 数:       {fvg_bear_total}")
    print(f"  Equal Highs:       {eqh_total}")
    print(f"  Equal Lows:        {eql_total}")

    # 展示 Swing Labels
    labels_found = df2[df2['swing_label'] != ''][['swing_label', 'swing_high_level', 'swing_low_level']].tail(10)
    if len(labels_found) > 0:
        print("\n  最近 Swing Labels (HH/HL/LH/LL):")
        print(labels_found.to_string())

    # 展示 Premium/Discount 区
    zones_found = df2[df2['premium_top'].notna()][['premium_top', 'premium_bottom', 'equilibrium', 'discount_top', 'discount_bottom']].tail(3)
    if len(zones_found) > 0:
        print("\n  最近 Premium/Discount Zones:")
        print(zones_found.to_string())

    print("\n" + "=" * 70)
    print("测试完成！所有指标列已成功计算并附加到 DataFrame。")
    print("=" * 70)
