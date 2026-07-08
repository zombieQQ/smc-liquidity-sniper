"""
config.py — SMC 流动性狙击策略 · 回测配置
==========================================
集中管理三类配置:
  1. StrategyParams  策略参数(对应规格 §1)
  2. CostModel       成本模型(点差/滑点/佣金 —— Exness Standard/Pro)
  3. SymbolSpec      每品种规格(合约规模、黄金标记、服务器时区)

所有"成本"相关默认值偏保守。Standard/Pro 账户:commission_per_lot=0,
成本主要来自【真实逐根点差】(从 MT5 导出的 spread_price 列)+ 模拟滑点。
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict


# ============================================================
# 1. 策略参数(规格 §1)
# ============================================================
@dataclass
class StrategyParams:
    # ---- 周期阶梯 ----
    bias_tf: str = "4H"       # 方向
    poi_tf: str = "1H"        # POI
    entry_tf: str = "15M"     # 扣扳机(决策时间轴)
    tp1_tf: str = "5M"        # TP1 精修

    # ---- 指标参数 ----
    bias_swing_len: int = 50      # 4H smc(swing_length)
    poi_swing_len: int = 50       # 1H swing 长度 ⭐待网格标定: 20/30/50
    poi_internal_len: int = 5     # 1H internal 长度(internal OB)
    sweep_len: int = 14           # 15M liquidity_sweeps(length)
    mss_len: int = 5              # 15M internal_length(MSS)
    tp1_swing_len: int = 10       # 5M swing 长度(TP1 取摆点)

    # ---- 入场 / 止损 ----
    entry_mode: str = "ce"        # 'ce'=单挂 FVG 中点 | 'split'=分批(边缘+中点)
    sl_buf: float = 0.5           # 外汇:针尖外 0.5×ATR(14,15M)
    sl_buf_xau: float = 0.8       # 黄金:0.8×ATR
    sl_buf_crypto: float = 0.5    # 加密:0.5×ATR(14,15M),crypto 插针多可调宽
    fvg_max_lag: int = 2          # MSS 后 ≤N 根内形成的入场区(FVG/BPR/IFVG)才算位移腿
    # ⭐opt2: 15M 入场触发模型(任一最先出现即用)。'fvg'=标准缺口回踩,
    #   'bpr'=破位块(被击穿的反向 OB),'ifvg'=反转缺口(被实体穿越的反向 FVG)
    entry_models: tuple = ("fvg",)
    ifvg_max_age: int = 60        # IFVG: 反向 FVG 形成后多少根内被穿越才算有效翻转
    # ⭐分批建仓(规格 §7 v2):总风险拆到 [边缘, 中点] 两腿,各占比例。
    # 边缘=回踩侧近边(多=fvg_top),中点=CE。各腿同一 SL,深填腿 RR 更高。
    split_risk_fracs: tuple = (0.5, 0.5)   # 两腿风险占比(和=1)

    # ---- 风险 / 离场 ----
    risk_per_trade: float = 0.015 # 单笔 1.5%(新策略 v2)
    rr_tp1_min: float = 1.5       # TP1 盈亏比下限,不达标放弃
    rr_tp1_max: float = 2.0       # 结构 TP1 的 RR 上限参考(1:1.5~1:2)
    tp1_mode: str = "structure"   # TP1: 'structure'(15M 反向摆点) | 'fixed_r'(固定 R 倍)
    tp1_close_pct: float = 0.5    # TP1 平 50%
    order_ttl_bars: int = 8       # 限价单 8 根 15M 未成交则撤
    tp2_mode: str = "swing4h"     # TP2 目标: 'swing4h'(4H 摆点) | 'pdhpdl'(前一日高低,贴 ICT)
    tp2_rr_fallback: float = 3.0  # 无合适流动性目标时,TP2 退而求其次的 R 倍数
    be_mode: str = "structure"    # TP1 后保本: 'structure'(MSS 摆点) | 'entry'(整数BE)

    # ---- 检测状态机窗口(15M 根)----
    setup_ttl: int = 192          # 进 POI 后最多等多少根(~2 天)
    mss_window: int = 16          # 扫单后等 MSS 的窗口
    # ⭐opt-freq: MSS 确认方式。'choch'=扫单后还要等独立 15M internal_choch(严,原版);
    #   'reclaim'=扫单+收盘夺回 pivot 本身即结构转变(Turtle Soup 式),直接找入场区。
    mss_mode: str = "choch"

    # ---- 账户级风控 ----
    daily_max_loss: float = 0.03      # 当日 -3% 停手
    consec_loss_pause: int = 3        # 连亏 3 笔暂停到下一场次
    max_active_setups: int = 1        # 同方向同时 1 个

    # ---- 过滤 ----
    use_pd_filter: bool = True        # POI 折价/溢价硬过滤
    poi_max_dist_atr: float = 10.0    # POI 必须在价格回踩侧且 ≤N×ATR(可达性)
    k_flip: int = 6                   # 4H bias 刚翻转 N 根内不交易
    eq_band: float = 0.05             # 均衡带 ±5%×range 不交易

    # ---- opt1: regime(效率比)+ 区间 External-to-External 模块 ----
    er_len: int = 14                  # 4H Kaufman 效率比窗口
    range_len: int = 30               # 4H 滚动区间边界窗口(BSL/SSL)
    use_er_filter: bool = False       # opt1a: 趋势模块只在 ER≥阈值(趋势)时开仓
    er_trend_min: float = 0.30        # 趋势阈值(ER≥此值算趋势)
    use_range_module: bool = False    # opt1b: 启用区间边界 fade 模块
    er_range_max: float = 0.30        # 震荡阈值(ER<此值算震荡, 区间模块激活)
    range_sweep_buf_atr: float = 0.1  # 边界刺穿需超出至少 N×ATR 才算扫单

    # ---- POI 打分权重(规格 §4)----
    w_swing: float = 1.0
    w_choch: float = 0.8
    w_discount: float = 0.6
    w_fresh: float = 0.4
    w_dist: float = 0.5

    # ---- Kill Zone(EST/纽约时间, 24h)----
    # 服务器时间 → EST 的换算用 SymbolSpec.server_gmt_offset 与 est_offset
    use_killzone: bool = True
    london_kz: tuple = (2, 5)         # 02:00–05:00 EST
    ny_am_kz: tuple = (7, 10)         # 07:00–10:00 EST
    silver_bullet: tuple = (10, 11)   # 可选
    use_silver_bullet: bool = False

    # ---- 新闻黑窗(分钟)----
    news_block_before: int = 15       # 前 15min 禁开新仓
    news_block_after: int = 5         # 后 5min
    news_flat_before: int = 10        # 前 10min 市价全平


# ============================================================
# 2. 成本模型(Exness Standard / Pro)
# ============================================================
@dataclass
class CostModel:
    prices_are_bid: bool = True       # MT5 默认图表 = bid
    # 滑点 = slip_mult × 当根真实点差,仅作用于市价式离场(SL / 新闻平仓)
    slip_mult: float = 0.5
    commission_per_lot_per_side: float = 0.0   # Standard/Pro = 0
    min_spread_floor: float = 0.0     # 点差地板(价格单位),0=用真实值
    # 点差缺失时的兜底(价格单位),按品种在 SymbolSpec 里覆盖
    default_spread: float = 0.0


# ============================================================
# 3. 品种规格
# ============================================================
@dataclass
class SymbolSpec:
    name: str
    contract_size: float      # 1 手对应的标的数量
    digits: int               # 小数位
    is_gold: bool = False     # 选 sl_buf 还是 sl_buf_xau
    server_gmt_offset: int = 0   # 经纪商服务器 = GMT+offset(导出脚本会打印)
    fallback_spread: float = 0.0 # 真实点差缺失时兜底(价格单位)
    is_crypto: bool = False   # 加密: 7×24,无外汇盘口,成本按 bps 折算
    cost_bps: float = 0.0     # 加密综合来回成本(点差+taker费),折进 spread_price

    @property
    def point(self) -> float:
        return 10 ** (-self.digits)


# Exness 首批品种(digits/contract 以 Exness 常见值为准,实盘前用导出数据核对)
SYMBOLS: Dict[str, SymbolSpec] = {
    "XAUUSDm": SymbolSpec("XAUUSDm", contract_size=100,    digits=3, is_gold=True,
                          fallback_spread=0.20),   # 黄金 1 手=100oz
    "EURUSD":  SymbolSpec("EURUSD",  contract_size=100_000, digits=5,
                          fallback_spread=0.00012),
    "GBPUSD":  SymbolSpec("GBPUSD",  contract_size=100_000, digits=5,
                          fallback_spread=0.00018),
    "USDJPY":  SymbolSpec("USDJPY",  contract_size=100_000, digits=3,
                          fallback_spread=0.012),
    "AUDUSD":  SymbolSpec("AUDUSD",  contract_size=100_000, digits=5,
                          fallback_spread=0.00016),
    "USDCAD":  SymbolSpec("USDCAD",  contract_size=100_000, digits=5,
                          fallback_spread=0.00020),
    "NZDUSD":  SymbolSpec("NZDUSD",  contract_size=100_000, digits=5,
                          fallback_spread=0.00022),
    "EURJPY":  SymbolSpec("EURJPY",  contract_size=100_000, digits=3,
                          fallback_spread=0.018),
    "GBPJPY":  SymbolSpec("GBPJPY",  contract_size=100_000, digits=3,
                          fallback_spread=0.022),
    # —— 加密(Binance 现货, 1 手=1 枚, UTC 服务器)——
    # cost_bps: 综合来回成本。Binance 现货 taker 0.075%(BNB抵扣后~0.06%)+ 点差,
    # 取 ~8bp(BTC 流动性好)/ ~10bp(ETH),偏保守。实盘可按手续费档位调。
    "BTCUSDT": SymbolSpec("BTCUSDT", contract_size=1, digits=2,
                          is_crypto=True, server_gmt_offset=0, cost_bps=8.0),
    "ETHUSDT": SymbolSpec("ETHUSDT", contract_size=1, digits=2,
                          is_crypto=True, server_gmt_offset=0, cost_bps=10.0),
    # —— 一篮子流动性山寨(cost_bps 比主流略宽, 含点差+taker)——
    "BNBUSDT": SymbolSpec("BNBUSDT", contract_size=1, digits=2,
                          is_crypto=True, server_gmt_offset=0, cost_bps=10.0),
    "SOLUSDT": SymbolSpec("SOLUSDT", contract_size=1, digits=2,
                          is_crypto=True, server_gmt_offset=0, cost_bps=12.0),
    "XRPUSDT": SymbolSpec("XRPUSDT", contract_size=1, digits=4,
                          is_crypto=True, server_gmt_offset=0, cost_bps=12.0),
    "ADAUSDT": SymbolSpec("ADAUSDT", contract_size=1, digits=4,
                          is_crypto=True, server_gmt_offset=0, cost_bps=12.0),
    "AVAXUSDT": SymbolSpec("AVAXUSDT", contract_size=1, digits=3,
                           is_crypto=True, server_gmt_offset=0, cost_bps=13.0),
    "DOGEUSDT": SymbolSpec("DOGEUSDT", contract_size=1, digits=5,
                           is_crypto=True, server_gmt_offset=0, cost_bps=13.0),
    "LINKUSDT": SymbolSpec("LINKUSDT", contract_size=1, digits=3,
                           is_crypto=True, server_gmt_offset=0, cost_bps=13.0),
    "LTCUSDT": SymbolSpec("LTCUSDT", contract_size=1, digits=2,
                          is_crypto=True, server_gmt_offset=0, cost_bps=12.0),
}

# EST 相对 GMT 的偏移(夏令时 -4 / 冬令时 -5)。
# v1 先用固定 -5;DST 精确处理留作 TODO(进新闻/kill-zone 校准时再做)。
EST_GMT_OFFSET: int = -5


@dataclass
class BacktestConfig:
    params: StrategyParams = field(default_factory=StrategyParams)
    cost: CostModel = field(default_factory=CostModel)
    symbols: Dict[str, SymbolSpec] = field(default_factory=lambda: dict(SYMBOLS))
    init_equity: float = 10_000.0
    data_dir: str = "smc/data"

    def sym(self, name: str) -> SymbolSpec:
        return self.symbols[name]


# ============================================================
# 外汇适配基线 v2.1(已固化的"第一层"结构性适配,非对样本调参)
# ============================================================
# 相对加密版的改动,全部是【还原到 spec 原版 / 修正 bug】,不是对那 16 笔拟合:
#   1. Kill Zone 打开(外汇 session 是策略命根子;DST 感知见 engine.run)
#   2. mss_window=16(spec 原默认;加密的 24 是过拟合)
#   3. TP2=swing4h(spec 原版 4H 摆点;PDH/PDL 是加密期换的)
#   4. 黄金不进 FX 篮子(spec 一直要求黄金单列;XAUUSDm 单独跑)
def forex_preset() -> "BacktestConfig":
    c = BacktestConfig()
    p = c.params
    p.use_killzone = True
    p.use_silver_bullet = False
    p.mss_window = 16
    p.mss_mode = "reclaim"     # ⭐扫单+夺回即结构转变(Turtle Soup);6× 频率 + PF 守住 + 逐年均衡
    p.tp1_mode = "structure"
    p.tp2_mode = "swing4h"
    p.entry_mode = "ce"
    p.entry_models = ("fvg",)
    p.use_pd_filter = True
    p.risk_per_trade = 0.015
    return c
