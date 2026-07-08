"""
engine.py — SMC 流动性狙击策略 · 事件驱动回测引擎
==================================================
按 15M 决策时间轴逐根推进,实现规格 §11 状态机:
  IDLE → watch_poi → in_poi → swept → (MSS) → await_fvg → PENDING → IN_TRADE → RUNNER

成本模型(价格序列默认 = bid,Exness Standard/Pro 无佣金):
  - 买单成交于 ask = price + spread;卖单成交于 bid = price
  - 即:多单点差扣在入场;空单点差扣在离场。每来回付一次点差。
  - 滑点 = slip_mult × 当根真实点差,仅作用于市价式离场(SL)。

⚠ v1 已知近似(Phase B 模拟盘补真实度):
  - SL/TP 用 15M 当根 high/low 触发(bar 级,非 tick);同根 SL+TP 都中按 SL 先(保守)
  - TP1 暂用固定 rr_tp1_min×R(结构化 TP1 留作增强)
  - 无新闻日历(news 闸门留空 hook);k_flip 闸门暂略
"""
from __future__ import annotations
from collections import defaultdict
import numpy as np
import pandas as pd
from config import EST_GMT_OFFSET


class Engine:
    def __init__(self, cfg, spec):
        self.cfg = cfg
        self.p = cfg.params
        self.cost = cfg.cost
        self.spec = spec
        self.equity = cfg.init_equity

        self.position = None
        self.pending = None
        self.setup = {"phase": "idle"}

        self.cur_date = None
        self.day_start_eq = self.equity
        self.daily_pnl = 0.0
        self.paused = False
        self.consec_losses = 0

        self.trades = []        # 单笔分段成交明细
        self.closed = []        # 仓位级汇总
        self.equity_curve = []
        self.dbg = defaultdict(int)   # 状态机漏斗计数

    # ============================================================
    # 主循环
    # ============================================================
    def run(self, panel: pd.DataFrame):
        # KZ 用:服务器时间 → UTC → 纽约本地小时(DST 感知, 一次性向量化)
        panel = panel.copy()
        ct = pd.to_datetime(panel["close_time"])
        utc_naive = ct - pd.Timedelta(hours=self.spec.server_gmt_offset)
        ny = utc_naive.dt.tz_localize("UTC").dt.tz_convert("America/New_York")
        panel["ny_hour"] = ny.dt.hour.to_numpy()
        recs = panel.to_dict("records")
        for i, bar in enumerate(recs):
            t = bar["close_time"]
            d = t.date()
            if d != self.cur_date:                     # 日切:重置日内闸门
                self.cur_date = d
                self.day_start_eq = self.equity
                self.daily_pnl = 0.0
                self.paused = False
                self.consec_losses = 0

            if self.position is not None:
                self._manage_position(i, bar)
            if self.position is None and self.pending is not None:
                self._manage_pending(i, bar)
            if self.position is None and self.pending is None and not self.paused:
                self._dispatch_detect(i, bar)

            self.equity_curve.append((t, self.equity))
        return self._results()

    # ============================================================
    # 闸门
    # ============================================================
    def _tradable_bias(self, bar) -> int:
        st = bar.get("h4_swing_trend", 0)
        if pd.isna(st) or st == 0:
            return 0
        return int(st)

    def _gates_ok(self, bar) -> bool:
        # 均衡带闸门:价格卡在 4H equilibrium ±eq_band×range 内不交易
        eq = bar.get("h4_equilibrium", np.nan)
        top = bar.get("h4_premium_top", np.nan)
        bot = bar.get("h4_discount_bottom", np.nan)
        if not (pd.isna(eq) or pd.isna(top) or pd.isna(bot)):
            rng = top - bot
            if rng > 0 and abs(bar["Close"] - eq) < self.p.eq_band * rng:
                return False
        return True

    def _in_killzone(self, bar) -> bool:
        if not self.p.use_killzone:
            return True
        h = bar["ny_hour"]                       # DST 感知的纽约本地小时(run 里预算)
        lo, ny, sb = self.p.london_kz, self.p.ny_am_kz, self.p.silver_bullet
        if lo[0] <= h < lo[1]:
            return True
        if ny[0] <= h < ny[1]:
            return True
        if self.p.use_silver_bullet and sb[0] <= h < sb[1]:
            return True
        return False

    # ============================================================
    # 检测状态机
    # ============================================================
    def _select_poi(self, bar, bias):
        """从 1H swing/internal OB 中选【可达】的最优 POI。返回 (low, high) 或 None。

        可达性约束(关键):OB 必须在价格的回踩侧,且距当前价 ≤ poi_max_dist_atr×ATR。
        否则强趋势里会锁定永不失效的远古 OB,价格根本回不去。
        """
        atr = bar.get("atr14", np.nan)
        if pd.isna(atr) or atr <= 0:
            return None
        close = bar["Close"]
        maxd = self.p.poi_max_dist_atr * atr
        equ = bar.get("h1_equilibrium", np.nan)
        disc_bot = bar.get("h1_discount_bottom", np.nan)
        prem_top = bar.get("h1_premium_top", np.nan)

        if bias > 0:
            cands = [("h1_swing_bull_ob", 1), ("h1_internal_bull_ob", 0)]
        else:
            cands = [("h1_swing_bear_ob", 1), ("h1_internal_bear_ob", 0)]

        best, best_score = None, -1e9
        for pref, is_swing in cands:
            if not bool(bar.get(pref + "_active", False)):
                continue
            hi, lo = bar.get(pref + "_high", np.nan), bar.get(pref + "_low", np.nan)
            if pd.isna(hi) or pd.isna(lo):
                continue
            mid = (hi + lo) / 2.0
            # —— 可达性:OB 中点在价格回踩侧附近(上方≤1ATR,下方≤maxd)——
            d = (close - mid) if bias > 0 else (mid - close)   # >0 = 在回踩侧
            if d < -atr or d > maxd:
                continue
            prox = float(np.clip((maxd - d) / maxd, 0, 1))     # 越近越高(0~1)
            # —— 折价/溢价过滤 ——
            if self.p.use_pd_filter and not pd.isna(equ):
                if bias > 0 and mid > equ:
                    continue
                if bias < 0 and mid < equ:
                    continue
            # —— 质量打分(仅在可达候选内排序)——
            depth = 0.0
            if bias > 0 and not pd.isna(equ) and not pd.isna(disc_bot) and equ > disc_bot:
                depth = np.clip((equ - mid) / (equ - disc_bot), 0, 1)
            elif bias < 0 and not pd.isna(equ) and not pd.isna(prem_top) and prem_top > equ:
                depth = np.clip((mid - equ) / (prem_top - equ), 0, 1)
            score = (self.p.w_swing * is_swing + self.p.w_discount * depth
                     + self.p.w_dist * prox)
            if score > best_score:
                best_score, best = score, (lo, hi)
        return best

    def _check_sweep(self, bar, bias):
        if bias > 0:
            pl = bar.get("pl_btm", np.nan)
            if not pd.isna(pl) and bar["Low"] < pl and bar["Close"] > pl:
                return bar["Low"]
        else:
            ph = bar.get("ph_top", np.nan)
            if not pd.isna(ph) and bar["High"] > ph and bar["Close"] < ph:
                return bar["High"]
        return None

    # opt2: 三类入场区列名前缀(多头/空头),按 entry_models 顺序取先出现者
    _ZONE_COLS = {
        "fvg":  ("bullish_fvg", "bearish_fvg"),
        "bpr":  ("bull_breaker", "bear_breaker"),
        "ifvg": ("bull_ifvg", "bear_ifvg"),
    }

    def _get_entry_zone(self, bar, bias):
        """从启用的入场模型(fvg/bpr/ifvg)里取本根最先出现的回踩区 (top, bot)。
        守卫:区间须在回踩侧(多头 mid≤close,空头 mid≥close),否则限价无意义。
        返回 (top, bot, model) 或 None。"""
        close = bar["Close"]
        for model in self.p.entry_models:
            bull_p, bear_p = self._ZONE_COLS[model]
            pre = bull_p if bias > 0 else bear_p
            a, b = bar.get(pre + "_top", np.nan), bar.get(pre + "_bottom", np.nan)
            if pd.isna(a) or pd.isna(b):
                continue
            top, bot = max(a, b), min(a, b)        # 统一归一化 top≥bottom
            mid = (top + bot) / 2.0
            if (bias > 0 and mid <= close) or (bias < 0 and mid >= close):
                return (top, bot, model)
        return None

    def _detect(self, i, bar, bias):
        s = self.setup
        # bias 翻转 → 整组重置
        if s.get("bias") != bias:
            s = self.setup = {"phase": "idle", "bias": bias}
        poi = self._select_poi(bar, bias)
        if poi is None:
            s["phase"] = "idle"        # 暂无可达 POI,停在 idle 等下一根
            return
        s["poi"] = poi
        poi_low, poi_high = poi
        # 只要有 POI 且当前 idle,就(重新)武装
        if s["phase"] == "idle":
            s.update(phase="watch_poi", start=i)

        if s["phase"] == "watch_poi":
            entered = (bar["Low"] <= poi_high) if bias > 0 else (bar["High"] >= poi_low)
            if entered:
                s["phase"], s["start"] = "in_poi", i
                self.dbg["reach_in_poi"] += 1

        elif s["phase"] == "in_poi":
            if i - s["start"] > self.p.setup_ttl:
                s["phase"] = "idle"
                self.dbg["in_poi_timeout"] += 1
                return
            tip = self._check_sweep(bar, bias)
            if tip is not None:
                s.update(phase="swept", sweep_tip=tip, start=i)
                self.dbg["reach_swept"] += 1

        elif s["phase"] in ("swept", "await_fvg"):
            self._advance_after_sweep(i, bar, s)

    def _advance_after_sweep(self, i, bar, s):
        """扫单后:等 15M MSS → 取入场区 → 挂单。趋势/区间模块共用。
        区间模块通过 s['tp2_override'] 把 TP2 指向对侧边界。"""
        bias = s["bias"]
        ov = s.get("tp2_override")
        if s["phase"] == "swept":
            if i - s["start"] > self.p.mss_window:
                s["phase"] = "idle"
                self.dbg["swept_no_mss"] += 1
                return
            # reclaim 模式:扫单+收盘夺回本身即结构转变,无需再等独立 CHoCH
            if self.p.mss_mode == "reclaim":
                mss = True
            else:
                mss = bar["internal_choch"] if bias > 0 else bar["internal_choch_bear"]
            if bool(mss):
                self.dbg["reach_mss"] += 1
                s["mss_bar"] = i
                s["mss_swing"] = (bar.get("internal_low_level") if bias > 0
                                  else bar.get("internal_high_level"))
                zone = self._get_entry_zone(bar, bias)
                if zone is not None:
                    self.dbg["fvg_on_mss_bar"] += 1
                    self.dbg["zone_" + zone[2]] += 1
                    self._place_order(i, bar, bias, s["sweep_tip"], s["mss_swing"], zone[:2], ov)
                    s["phase"] = "idle"
                else:
                    s["phase"] = "await_fvg"
        elif s["phase"] == "await_fvg":
            if i - s["mss_bar"] > self.p.fvg_max_lag:
                s["phase"] = "idle"
                self.dbg["mss_no_fvg"] += 1
                return
            zone = self._get_entry_zone(bar, bias)
            if zone is not None:
                self.dbg["fvg_after_mss"] += 1
                self.dbg["zone_" + zone[2]] += 1
                self._place_order(i, bar, bias, s["sweep_tip"], s["mss_swing"], zone[:2], ov)
                s["phase"] = "idle"

    # ============================================================
    # opt1: regime 分流 + 区间 External-to-External 模块
    # ============================================================
    def _dispatch_detect(self, i, bar):
        if not self._in_killzone(bar):
            return
        s = self.setup
        # 进行中的 setup:沿用其 mode 继续推进
        if s.get("phase", "idle") != "idle":
            if s.get("mode") == "range":
                self._detect_range(i, bar)
            else:
                bias = self._tradable_bias(bar)
                if bias != 0:
                    self._detect(i, bar, bias)
            return
        # idle:按 regime 选模块
        er = bar.get("h4_er", np.nan)
        if self.p.use_range_module and not pd.isna(er) and er < self.p.er_range_max:
            self._detect_range(i, bar)
            return
        bias = self._tradable_bias(bar)
        if bias == 0:
            return
        if self.p.use_er_filter and (pd.isna(er) or er < self.p.er_trend_min):
            return                          # opt1a: 非趋势,跳过趋势 setup
        if self._gates_ok(bar):
            self._detect(i, bar, bias)

    def _detect_range(self, i, bar):
        """区间 External-to-External:震荡市里扫边界 → fade 向对侧边界。
        扫下沿(SSL)→ 做多去猎杀上沿(BSL);扫上沿 → 做空去猎杀下沿。
        方向由【被扫的边界】决定,不看 swing_trend;复用 swept→MSS→zone→order。"""
        s = self.setup
        if s.get("phase", "idle") != "idle" and s.get("mode") == "range":
            self._advance_after_sweep(i, bar, s)
            return
        rh, rl = bar.get("h4_range_high", np.nan), bar.get("h4_range_low", np.nan)
        atr = bar.get("atr14", np.nan)
        if pd.isna(rh) or pd.isna(rl) or pd.isna(atr) or rh <= rl:
            return
        buf = self.p.range_sweep_buf_atr * atr
        # 扫下沿 → 多;目标上沿
        if bar["Low"] < rl - buf and bar["Close"] > rl:
            self.dbg["range_sweep"] += 1
            self.setup = {"mode": "range", "phase": "swept", "bias": 1,
                          "sweep_tip": bar["Low"], "tp2_override": rh, "start": i}
        # 扫上沿 → 空;目标下沿
        elif bar["High"] > rh + buf and bar["Close"] < rh:
            self.dbg["range_sweep"] += 1
            self.setup = {"mode": "range", "phase": "swept", "bias": -1,
                          "sweep_tip": bar["High"], "tp2_override": rl, "start": i}

    # ============================================================
    # 挂单 / 成交
    # ============================================================
    def _sl_buffer(self, atr):
        if self.spec.is_gold:
            return self.p.sl_buf_xau * atr
        if getattr(self.spec, "is_crypto", False):
            return self.p.sl_buf_crypto * atr
        return self.p.sl_buf * atr

    def _tp1_target(self, bar, bias, entry, sl, R):
        """TP1 目标(规格 §9 v2)。
        'structure': 取 15M 最近【反向摆点】(swing/internal high/low)作目标,但把 TP1 夹到
                     [rr_tp1_min, rr_tp1_max]×R 区间内 —— 摆点太近(<1.5R)就用 1.5R 地板,
                     太远(>2R)就收到 2R(TP1 是快速锁仓位,不是终极目标,留给 TP2 跑趋势)。
                     新策略本意是"找一个能给 ≥1.5R 的位置",故地板兜底而非放弃 setup。
        'fixed_r':   固定 rr_tp1_min×R。
        """
        lo = entry + self.p.rr_tp1_min * R if bias > 0 else entry - self.p.rr_tp1_min * R
        if self.p.tp1_mode == "fixed_r":
            return lo
        hi = entry + self.p.rr_tp1_max * R if bias > 0 else entry - self.p.rr_tp1_max * R
        cands = []
        if bias > 0:
            for col in ("swing_high_level", "internal_high_level"):
                v = bar.get(col, np.nan)
                if not pd.isna(v) and v > entry:
                    cands.append(v)
            tp1 = min(cands) if cands else lo     # 最近的上方摆点,无则用地板
            return float(np.clip(tp1, lo, hi))    # 夹到 [1.5R, 2R]
        else:
            for col in ("swing_low_level", "internal_low_level"):
                v = bar.get(col, np.nan)
                if not pd.isna(v) and v < entry:
                    cands.append(v)
            tp1 = max(cands) if cands else lo
            return float(np.clip(tp1, hi, lo))    # 注意空头 hi<lo

    def _place_order(self, i, bar, bias, sweep_tip, mss_swing, fvg, tp2_override=None):
        top, bot = fvg
        ce = (top + bot) / 2.0
        edge = top if bias > 0 else bot           # 回踩侧近边(多=fvg_top,空=fvg_bottom)
        atr = bar.get("atr14", np.nan)
        if pd.isna(atr) or atr <= 0:
            return
        buf = self._sl_buffer(atr)
        sl = sweep_tip - buf if bias > 0 else sweep_tip + buf

        # —— 入场腿 + 锚点(R/TP 以锚点计)——
        #   ce   : 单挂中点,        anchor=ce
        #   edge : 单挂近边(满仓),  anchor=edge —— 纯提成交率,不加仓
        #   split: 近边+中点两腿,    anchor=ce
        if self.p.entry_mode == "edge":
            leg_prices, leg_fracs, anchor = [edge], [1.0], edge
        elif self.p.entry_mode == "split":
            leg_prices, leg_fracs, anchor = [edge, ce], list(self.p.split_risk_fracs), ce
        else:
            leg_prices, leg_fracs, anchor = [ce], [1.0], ce

        R = abs(anchor - sl)
        if R <= 0:
            return
        # —— TP1(结构化, 夹到 [1.5R,2R])——
        tp1 = self._tp1_target(bar, bias, anchor, sl, R)
        if tp1 is None:
            self.dbg["tp1_reject"] += 1
            return
        # —— TP2:区间模块用对侧边界(tp2_override);否则 pdhpdl / 4H 摆点。退化用 R 倍 ——
        if tp2_override is not None:
            tgt = tp2_override
        elif self.p.tp2_mode == "pdhpdl":
            tgt = bar.get("pdh", np.nan) if bias > 0 else bar.get("pdl", np.nan)
        else:
            tgt = bar.get("h4_swing_high_level", np.nan) if bias > 0 else bar.get("h4_swing_low_level", np.nan)
        if bias > 0:
            tp2 = tgt if (not pd.isna(tgt) and tgt > tp1) else anchor + self.p.tp2_rr_fallback * R
        else:
            tp2 = tgt if (not pd.isna(tgt) and tgt < tp1) else anchor - self.p.tp2_rr_fallback * R

        risk_total = self.equity * self.p.risk_per_trade
        cs = self.spec.contract_size
        legs = []
        for price, frac in zip(leg_prices, leg_fracs):
            leg_R = abs(price - sl)
            if leg_R <= 0:
                continue
            rd = risk_total * frac
            legs.append(dict(entry=price, lots=rd / (leg_R * cs),
                             risk_dollar=rd, filled=False))
        if not legs:
            return
        self.dbg["orders_placed"] += 1
        self.pending = dict(bias=bias, sl=sl, tp1=tp1, tp2=tp2, top=top, bot=bot,
                            mss_swing=mss_swing, R=R, ce=ce, legs=legs,
                            placed=i, expiry=i + self.p.order_ttl_bars)

    def _try_fill_legs(self, i, bar, holder):
        """检查 holder['legs'] 各未成交腿是否触及限价,成交则并入 position。返回是否有成交。"""
        bias = holder["bias"]
        filled_any = False
        for leg in holder["legs"]:
            if leg["filled"]:
                continue
            hit = (bar["Low"] <= leg["entry"]) if bias > 0 else (bar["High"] >= leg["entry"])
            if not hit:
                continue
            leg["filled"] = True
            filled_any = True
            fill = leg["entry"] + bar["spread_price"] if bias > 0 else leg["entry"]  # 多买ask/空卖bid
            self._fill_leg(i, bar, holder, leg, fill)
        if filled_any:
            self.dbg["fills"] += 1
        return filled_any

    def _fill_leg(self, i, bar, holder, leg, fill):
        if self.position is None:                  # 第一腿 → 开仓
            self.position = dict(
                bias=holder["bias"], entry=fill, lots=leg["lots"], remaining=leg["lots"],
                sl=holder["sl"], tp1=holder["tp1"], tp2=holder["tp2"],
                mss_swing=holder["mss_swing"], R=holder["R"], ce=holder["ce"],
                top=holder["top"], bot=holder["bot"], legs=holder["legs"],
                risk_dollar=leg["risk_dollar"], be_moved=False, realized=0.0,
                open_time=bar["close_time"], open_bar=i)
            self.pending = None
            self.setup = {"phase": "idle"}
        else:                                       # 追加腿 → 加权均价并仓
            pos = self.position
            nl = pos["lots"] + leg["lots"]
            pos["entry"] = (pos["entry"] * pos["lots"] + fill * leg["lots"]) / nl
            pos["lots"] = nl
            pos["remaining"] += leg["lots"]
            pos["risk_dollar"] += leg["risk_dollar"]

    def _manage_pending(self, i, bar):
        pend = self.pending
        bias = pend["bias"]
        # 硬失效:超时 / 离开 kill zone
        if i > pend["expiry"] or not self._in_killzone(bar):
            self.dbg["pend_timeout"] += 1
            self.pending = None
            self.setup = {"phase": "idle"}
            return
        # 尝试成交各腿(任一腿成交即开仓,剩余腿随 position 继续挂)
        if self._try_fill_legs(i, bar, pend):
            return
        # 收盘式失效:FVG 被填补 / 反向 CHoCH(仅未成交时整单撤)
        mitig = (bar["Low"] < pend["bot"]) if bias > 0 else (bar["High"] > pend["top"])
        rev = bar["internal_choch_bear"] if bias > 0 else bar["internal_choch"]
        if bool(mitig) or bool(rev):
            self.dbg["pend_invalid"] += 1
            self.pending = None
            self.setup = {"phase": "idle"}

    # ============================================================
    # 持仓管理
    # ============================================================
    def _manage_position(self, i, bar):
        pos = self.position
        bias = pos["bias"]
        sp = bar["spread_price"]
        slip = self.cost.slip_mult * sp
        hi, lo = bar["High"], bar["Low"]

        # 分批:TP1 前继续尝试成交剩余腿(TP1 已减仓/移保本后不再加仓)
        if not pos["be_moved"] and pos.get("legs") and any(not l["filled"] for l in pos["legs"]):
            self._try_fill_legs(i, bar, pos)

        if bias > 0:
            sl_hit, tp1_hit, tp2_hit = lo <= pos["sl"], hi >= pos["tp1"], hi >= pos["tp2"]
        else:
            sl_hit, tp1_hit, tp2_hit = hi >= pos["sl"], lo <= pos["tp1"], lo <= pos["tp2"]

        # SL 优先(同根 SL+TP 都中按 SL,保守)
        if sl_hit:
            fill = pos["sl"] - slip if bias > 0 else pos["sl"] + sp + slip
            reason = "BE" if pos["be_moved"] else "SL"
            self._close(i, bar, fill, pos["remaining"], reason)
            self._finalize()
            return

        if not pos["be_moved"]:
            if tp1_hit:
                portion = pos["lots"] * self.p.tp1_close_pct
                fill = pos["tp1"] if bias > 0 else pos["tp1"] + sp
                self._close(i, bar, fill, portion, "TP1")
                pos["remaining"] -= portion
                # 保本:结构位(MSS 摆点)或整数 BE
                if (self.p.be_mode == "structure" and pos["mss_swing"] is not None
                        and not pd.isna(pos["mss_swing"])):
                    pos["sl"] = pos["mss_swing"]
                else:
                    pos["sl"] = pos["entry"]
                pos["be_moved"] = True
        else:
            if tp2_hit:
                fill = pos["tp2"] if bias > 0 else pos["tp2"] + sp
                self._close(i, bar, fill, pos["remaining"], "TP2")
                self._finalize()
                return

    def _close(self, i, bar, fill, lots, reason):
        pos = self.position
        bias = pos["bias"]
        if bias > 0:
            pnl = (fill - pos["entry"]) * self.spec.contract_size * lots
        else:
            pnl = (pos["entry"] - fill) * self.spec.contract_size * lots
        pnl -= self.cost.commission_per_lot_per_side * lots  # 此段离场佣金(Standard=0)
        self.equity += pnl
        self.daily_pnl += pnl
        pos["realized"] += pnl
        self.trades.append(dict(time=bar["close_time"], bias=bias, reason=reason,
                                fill=fill, lots=lots, pnl=pnl))

    def _finalize(self):
        pos = self.position
        total = pos["realized"]
        self.closed.append(dict(open_time=pos["open_time"], bias=pos["bias"],
                                entry=pos["entry"], R=pos["R"],
                                pnl=total, pnl_R=total / pos["risk_dollar"]))
        # 连亏 / 日内闸门
        if total < 0:
            self.consec_losses += 1
        else:
            self.consec_losses = 0
        if self.consec_losses >= self.p.consec_loss_pause:
            self.paused = True
        if self.daily_pnl <= -self.p.daily_max_loss * self.day_start_eq:
            self.paused = True
        self.position = None

    # ============================================================
    # 结果
    # ============================================================
    def _results(self):
        closed = pd.DataFrame(self.closed)
        eq = pd.DataFrame(self.equity_curve, columns=["time", "equity"]).set_index("time")
        out = {"n_trades": len(closed), "trades": closed, "equity_curve": eq,
               "final_equity": self.equity}
        if len(closed) == 0:
            out.update(win_rate=np.nan, total_R=0.0, avg_R=np.nan,
                       profit_factor=np.nan, max_dd=0.0, ret_pct=0.0)
            return out
        wins = closed[closed.pnl > 0]
        losses = closed[closed.pnl <= 0]
        gross_win = wins.pnl.sum()
        gross_loss = abs(losses.pnl.sum())
        roll_max = eq["equity"].cummax()
        dd = (eq["equity"] - roll_max)
        out.update(
            win_rate=len(wins) / len(closed),
            total_R=closed.pnl_R.sum(),
            avg_R=closed.pnl_R.mean(),
            profit_factor=(gross_win / gross_loss) if gross_loss > 0 else np.inf,
            max_dd=dd.min(),
            ret_pct=(self.equity / self.cfg.init_equity - 1) * 100,
        )
        return out
