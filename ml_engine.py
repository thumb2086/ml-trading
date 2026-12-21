"""混合決策引擎實驗：per-coin 專門化模型 + 跨幣通用模型 雙重確認 + 資金層複利。

評估：3 個時間窗口 × 17 個未參與通用模型訓練的幣。
- per：只用該幣自己的過去資料訓練
- gen：只用 TRAIN_COINS 訓練（該幣完全未見過）
- hybrid：兩者同向（p_down 皆 >= 0.55）且價格 < 200h 均線才做空
資金層：風險 0.5% 權益 × 回撤分級（1.0/0.5/0.25/0），止損 4%，2x 槓桿，單筆保證金上限 25% 權益。
"""

import sys

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from cross_coin2 import (  # noqa: E402
    ABS_F,
    CS_F,
    FEE,
    G_F,
    LABEL_H,
    SPLITS,
    TEST_COINS,
    TRAIN_COINS,
    build_panel,
)

THR_EXIT = 0.40


def sim_trades(df: pd.DataFrame, p_down: np.ndarray, thr: float, capital: bool) -> dict:
    s = df.reset_index(drop=True)
    returns = []
    i, n = 0, len(s)
    while i < n:
        if p_down[i] >= thr and s.loc[i, "close"] < s.loc[i, "ema200"]:
            entry = s.loc[i, "open"]
            stop = entry * 1.04
            take = entry * 0.90
            exit_price = None
            j = i
            for j in range(i + 1, min(i + LABEL_H + 1, n)):
                if s.loc[j, "high"] >= stop:
                    exit_price = stop
                    break
                if s.loc[j, "low"] <= take:
                    exit_price = take
                    break
                if p_down[j] < 0.4:
                    exit_price = s.loc[j, "open"]
                    break
            if exit_price is None:
                j = min(i + LABEL_H, n - 1)
                exit_price = s.loc[j, "close"]
            returns.append((entry - exit_price) / entry - 2 * FEE)
            i = j + 1
        else:
            i += 1
    if not returns:
        return {"n": 0, "win": float("nan"), "exp%": float("nan"), "comp%": 0.0, "dd%": 0.0}
    r = np.array(returns)
    out = {"n": len(r), "win": float((r > 0).mean() * 100), "exp%": float(r.mean() * 100), "comp%": 0.0, "dd%": 0.0}
    if capital:
        equity, peak, maxdd = 1.0, 1.0, 0.0
        for tr in r:
            dd = (peak - equity) / peak
            mult = 1.0
            for limit, m in ((0.05, 0.5), (0.10, 0.25), (0.20, 0.0)):
                if dd >= limit:
                    mult = m
            risk = equity * 0.005 * mult
            margin = min(risk / 0.04, equity * 0.25)
            notional = margin * 2.0
            equity += notional * tr
            peak = max(peak, equity)
            maxdd = max(maxdd, (peak - equity) / peak)
            if equity <= 0.2:
                break
        out["comp%"] = float((equity - 1) * 100)
        out["dd%"] = float(maxdd * 100)
    return out


def fit_model(df, fcols, label="label_abs", seed=7):
    from lightgbm import LGBMClassifier

    m = LGBMClassifier(
        objective="multiclass", num_class=3, n_estimators=300, learning_rate=0.05,
        num_leaves=31, min_child_samples=50, subsample=0.8, colsample_bytree=0.8, random_state=seed,
    )
    m.fit(df[fcols], df[label])
    cls = list(m.classes_)
    down_ix = cls.index("down") if "down" in cls else None
    return m, down_ix


def pdown(df, model, down_ix, fcols):
    if down_ix is None:
        return np.zeros(len(df))
    return model.predict_proba(df[fcols])[:, down_ix]


_PRED_CACHE = {}


def pooled_sim(panel, split_str: str, thr: float = 0.55, risk_pct: float = 0.005, leverage: float = 2.0, sl: float = 0.04, tp: float = 0.10, exit_prob: float = 0.40, months: int = 6, sides: str = "short", max_pos: int = 5, fcols=None) -> dict:
    """共用一個帳戶的時序模擬（最多 5 倉、保證金 <=75%、資金分級）；sides: short|long|both。"""
    fcols = fcols or ABS_F
    fkey = "g" if fcols is G_F else "abs"
    split = pd.Timestamp(split_str, tz="UTC")
    cut = split - pd.Timedelta(hours=LABEL_H)
    te = panel[(panel.coin.isin(TEST_COINS)) & (panel["date"] >= split) & (panel["date"] < split + pd.DateOffset(months=months))]
    prob_d, prob_u = {}, {}
    for coin in TEST_COINS:
        key = (split_str, coin, fkey)
        if key in _PRED_CACHE:
            dates, pdow, pup = _PRED_CACHE[key]
            prob_d[coin] = pd.Series(pdow, index=dates)
            prob_u[coin] = pd.Series(pup, index=dates)
            continue
        sub = te[te.coin == coin].reset_index(drop=True)
        tr_c = panel[(panel.coin == coin) & (panel["date"] < cut)]
        if len(sub) < 100 or len(tr_c) < 2000:
            continue
        m, down_ix = fit_model(tr_c, fcols)
        if down_ix is None:
            continue
        cls = list(m.classes_)
        proba = m.predict_proba(sub[fcols])
        pdow = proba[:, cls.index("down")]
        pup = proba[:, cls.index("up")] if "up" in cls else np.zeros(len(sub))
        _PRED_CACHE[key] = (sub["date"].to_numpy(), pdow, pup)
        prob_d[coin] = pd.Series(pdow, index=sub["date"].to_numpy())
        prob_u[coin] = pd.Series(pup, index=sub["date"].to_numpy())
    if not prob_d:
        return {}
    probs_d = pd.DataFrame(prob_d)
    probs_u = pd.DataFrame(prob_u)
    win = te[te.coin.isin(probs_d.columns)]
    def piv(col):
        return win.pivot_table(index="date", columns="coin", values=col, aggfunc="last")
    O, H, L, C, E200 = piv("open"), piv("high"), piv("low"), piv("close"), piv("ema200")
    probs_d = probs_d.reindex(O.index)
    probs_u = probs_u.reindex(O.index)

    equity, peak, maxdd = 1.0, 1.0, 0.0
    positions = {}
    trades = []
    curve = []
    coins_p = list(O.columns)
    cidx = {c: i for i, c in enumerate(coins_p)}
    tm = O.index.to_numpy()
    On, Hn, Ln, Cn, E2n = (x.to_numpy() for x in (O, H, L, C, E200))
    Dn = probs_d.reindex(columns=coins_p).to_numpy()
    Un = probs_u.reindex(columns=coins_p).to_numpy()
    for ti in range(len(tm)):
        t = tm[ti]
        # 1) 管理持倉
        for coin in list(positions):
            pos = positions[coin]
            ci = cidx[coin]
            cl = Cn[ti, ci]
            if np.isnan(cl):
                continue
            hi, lo = Hn[ti, ci], Ln[ti, ci]
            pd_ = Dn[ti, ci]
            pu_ = Un[ti, ci]
            held = (t - pos["opened"]) / np.timedelta64(1, "h")
            exit_price, reason = None, None
            if pos["side"] == "short":
                if hi >= pos["stop"]:
                    exit_price, reason = pos["stop"], "stop"
                elif lo <= pos["take"]:
                    exit_price, reason = pos["take"], "take"
                elif not np.isnan(pd_) and pd_ < exit_prob:
                    exit_price, reason = cl, "prob"
            else:
                if lo <= pos["stop"]:
                    exit_price, reason = pos["stop"], "stop"
                elif hi >= pos["take"]:
                    exit_price, reason = pos["take"], "take"
                elif not np.isnan(pu_) and pu_ < exit_prob:
                    exit_price, reason = cl, "prob"
            if exit_price is None and held >= LABEL_H:
                exit_price, reason = cl, "time"
            if exit_price is not None:
                if pos["side"] == "short":
                    ret = (pos["entry"] - exit_price) / pos["entry"] - 2 * FEE
                else:
                    ret = (exit_price - pos["entry"]) / pos["entry"] - 2 * FEE
                pnl = pos["notional"] * ret
                equity += pnl
                peak = max(peak, equity)
                maxdd = max(maxdd, (peak - equity) / peak)
                trades.append(ret)
                del positions[coin]
        # 2) 開新倉
        dd = (peak - equity) / peak
        mult = 1.0
        for limit, mm in ((0.05, 0.5), (0.10, 0.25), (0.20, 0.0)):
            if dd >= limit:
                mult = mm
        used_margin = sum(p["notional"] / 2.0 for p in positions.values())
        if mult > 0 and len(positions) < max_pos:
            cand = []
            for coin in coins_p:
                if coin in positions:
                    continue
                ci = cidx[coin]
                cl = Cn[ti, ci]
                if np.isnan(cl):
                    continue
                pdv = Dn[ti, ci]
                puv = Un[ti, ci]
                below = cl < E2n[ti, ci]
                above = cl > E2n[ti, ci]
                if sides in ("short", "both") and not np.isnan(pdv) and pdv >= thr and below:
                    if sides == "both" and not np.isnan(puv) and puv > pdv and above:
                        cand.append((puv, coin, "long"))
                    else:
                        cand.append((pdv, coin, "short"))
                elif sides in ("long", "both") and not np.isnan(puv) and puv >= thr and above:
                    cand.append((puv, coin, "long"))
            for sc, coin, side in sorted(cand, reverse=True):
                risk = equity * risk_pct * mult
                margin = min(risk / sl, equity * 0.25)
                if used_margin + margin > equity * 0.75 or len(positions) >= max_pos:
                    break
                ci = cidx[coin]
                entry = On[ti, ci] if not np.isnan(On[ti, ci]) else Cn[ti, ci]
                if side == "short":
                    stop, take = entry * (1 + sl), entry * (1 - tp)
                else:
                    stop, take = entry * (1 - sl), entry * (1 + tp)
                positions[coin] = {"entry": entry, "notional": margin * leverage, "opened": t,
                                   "stop": stop, "take": take, "side": side}
                used_margin += margin
        curve.append(equity)
    if not trades:
        return {"n": 0, "win": float("nan"), "comp%": 0.0, "dd%": float(maxdd * 100)}
    r = np.array(trades)
    return {"n": len(r), "win": float((r > 0).mean() * 100), "comp%": float((equity - 1) * 100), "dd%": float(maxdd * 100),
            "curve": pd.Series(curve, index=O.index)}


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    panel = build_panel(TRAIN_COINS + TEST_COINS)
    print(f"panel {len(panel)} rows, {panel.coin.nunique()} coins")
    if mode == "pooled":
        print("\n=== 合併單一帳戶模擬（per-coin 模型、共用權益） ===")
        for split_str in SPLITS:
            r = pooled_sim(panel, split_str)
            if r:
                print(f"{split_str}: trades={r['n']} win%={r['win']:.1f} comp={r['comp%']:+.2f}% maxDD={r['dd%']:.2f}%")
        return
    if mode == "perg":
        print("\n=== per-coin 模型加多面向特徵（G_F）＋資金層 ===")
        for split_str in SPLITS:
            split = pd.Timestamp(split_str, tz="UTC")
            cut = split - pd.Timedelta(hours=LABEL_H)
            te_all = panel[(panel["date"] >= split) & (panel["date"] < split + pd.DateOffset(months=6))]
            sims = []
            for coin in TEST_COINS:
                sub = te_all[te_all.coin == coin].reset_index(drop=True)
                tr_c = panel[(panel.coin == coin) & (panel["date"] < cut)]
                if len(sub) < 300 or len(tr_c) < 2000:
                    continue
                m, dix = fit_model(tr_c, G_F)
                if dix is None:
                    continue
                prob = m.predict_proba(sub[G_F])[:, dix]
                sims.append(sim_trades(sub, prob, 0.55, True))
            sims = [s for s in sims if not np.isnan(s["exp%"])]
            n = sum(s["n"] for s in sims)
            exp = sum(s["exp%"] * s["n"] for s in sims) / max(n, 1)
            comp = float(np.mean([s["comp%"] for s in sims]))
            dd = float(np.mean([s["dd%"] for s in sims]))
            print(f"{split_str}: trades={n} exp={exp:+.3f}% comp={comp:+.2f}% maxDD={dd:.2f}%")
        return
    if mode == "rank15":
        import json as _json
        vs = _json.load(open(r"C:\ml-trading-work\ml_lab\variants.json", encoding="utf-8"))
        print("\n=== LAB 變體回測排名（同一框架：3 窗口、0.5%、3x、10 倉、資金層） ===")
        print(f"{'id':<6}{'src':<10}{'thr':<6}{'mkt':<6}{'sl':<6}{'tp':<6}{'sides':<7}{'avg comp%':<11}{'月化%':<8}{'DD%':<7}{'worst%':<9}")
        out = []
        for v in vs:
            if v["status"] != "active":
                continue
            comps, dds = [], []
            for split_str in SPLITS:
                r = pooled_sim(panel, split_str, thr=v["threshold"], sl=v.get("sl", 0.04), tp=v.get("tp", 0.10),
                               leverage=3.0, sides=v.get("sides", "short"), max_pos=10,
                               fcols=G_F if v.get("mkt") else ABS_F)
                if r:
                    comps.append(r["comp%"])
                    dds.append(r["dd%"])
            if comps:
                avg = float(np.mean(comps))
                monthly = ((1 + avg / 100) ** (1 / 6) - 1) * 100
                out.append((v["id"], v.get("source", "grid"), v["threshold"], v.get("mkt"), v.get("sl", 0.04), v.get("tp", 0.10),
                            v.get("sides", "short"), avg, monthly, float(np.mean(dds)), min(comps)))
        out.sort(key=lambda r: -r[7])
        for r in out:
            print(f"{r[0]:<6}{r[1]:<10}{r[2]:<6.2f}{str(r[3]):<6}{r[4]:<6.2f}{r[5]:<6.2f}{r[6]:<7}{r[7]:<+11.1f}{r[8]:<8.1f}{r[9]:<7.1f}{r[10]:<+9.1f}")
        return
    if mode == "final":
        print("\n=== 最終組態完整報告（多空、0.5%、3x、10 倉、SL5%/TP8%/xp0.4） ===")
        comps = []
        for split_str in SPLITS:
            r = pooled_sim(panel, split_str, sl=0.05, tp=0.08, leverage=3.0, sides="both", max_pos=10)
            if not r:
                continue
            comps.append(r["comp%"])
            monthly = ((1 + r["comp%"] / 100) ** (1 / 6) - 1) * 100
            annual = ((1 + r["comp%"] / 100) ** 2 - 1) * 100
            print(f"{split_str}: 半年={r['comp%']:+.1f}%  月均={monthly:+.1f}%  年化={annual:+.1f}%  DD={r['dd%']:.1f}%  交易={r['n']}  勝率={r['win']:.1f}%")
        if comps:
            avg = float(np.mean(comps))
            print(f"3 窗口平均: 半年={avg:+.1f}%  月均={((1 + avg / 100) ** (1 / 6) - 1) * 100:+.1f}%  年化={((1 + avg / 100) ** 2 - 1) * 100:+.1f}%  最差窗口={min(comps):+.1f}%")
        now = pd.Timestamp.now(tz="UTC").floor("h")
        recent = str(now - pd.DateOffset(months=12))
        r = pooled_sim(panel, recent, sl=0.05, tp=0.08, leverage=3.0, sides="both", max_pos=10, months=12)
        if r and "curve" in r:
            print(f"\n最近 12 個月（{recent[:10]} 起）: 年化={r['comp%']:+.1f}%  DD={r['dd%']:.1f}%  交易={r['n']}  勝率={r['win']:.1f}%")
            mret = r["curve"].resample("ME").last().pct_change().dropna() * 100
            print("逐月報酬:")
            for d, v in mret.items():
                print(f"  {d.strftime('%Y-%m')}: {v:+.1f}%")
        return
    if mode == "v10cmp":
        print("\n=== v10 參數 vs 冠軍參數（同一框架：多空、0.5%、3x、10 倉上限、3 窗口） ===")
        for name, thr, tp in (("冠軍 0.55/8%", 0.55, 0.08), ("v10  0.65/10%", 0.65, 0.10)):
            comps, dds = [], []
            for split_str in SPLITS:
                r = pooled_sim(panel, split_str, thr=thr, sl=0.05, tp=tp, leverage=3.0, sides="both", max_pos=10)
                if r:
                    comps.append(r["comp%"])
                    dds.append(r["dd%"])
            if comps:
                avg = float(np.mean(comps))
                monthly = ((1 + avg / 100) ** (1 / 6) - 1) * 100
                print(f"{name:<14} avg comp={avg:+.1f}%  月化={monthly:.1f}%  DD={np.mean(dds):.1f}%  worst={min(comps):+.1f}%")
        return
    if mode == "poscap":
        print("\n=== 持倉上限掃描（多空、0.5% 風險、3x、冠軍交易參數、3 窗口） ===")
        print(f"{'max_pos':<10}{'avg comp%':<12}{'月化%':<9}{'avg DD%':<9}{'worst comp%':<12}")
        for mp in (5, 8, 10, 14):
            comps, dds = [], []
            for split_str in SPLITS:
                r = pooled_sim(panel, split_str, sl=0.05, tp=0.08, leverage=3.0, sides="both", max_pos=mp)
                if r:
                    comps.append(r["comp%"])
                    dds.append(r["dd%"])
            if comps:
                avg = float(np.mean(comps))
                monthly = ((1 + avg / 100) ** (1 / 6) - 1) * 100
                print(f"{mp:<10}{avg:<+12.1f}{monthly:<9.1f}{np.mean(dds):<9.1f}{min(comps):<+12.1f}")
        return
    if mode == "baseline":
        print("\n=== 現成基線對照（同樣 3 窗口 × 17 未見幣，1h，含手續費） ===")
        print(f"{'split':<12}{'rule':<10}{'avg comp%':<12}{'maxDD%':<9}")
        for split_str in SPLITS:
            split = pd.Timestamp(split_str, tz="UTC")
            te = panel[(panel.coin.isin(TEST_COINS)) & (panel["date"] >= split) & (panel["date"] < split + pd.DateOffset(months=6))]
            for rule in ("buy&hold", "trend", "btc"):
                comps, dds = [], []
                for coin in TEST_COINS + (["BTC"] if rule == "btc" else []):
                    sub = te[te.coin == coin].sort_values("date").reset_index(drop=True)
                    if len(sub) < 100:
                        continue
                    r = sub["close"].pct_change().fillna(0)
                    if rule == "trend":
                        sig = np.where(sub["close"] > sub["ema200"], 1.0, -1.0)
                        sig = pd.Series(sig).shift(1).fillna(0)
                        flips = (sig != sig.shift(1)).astype(float)
                        pnl = sig * r - flips * 2 * FEE
                    else:
                        pnl = r
                    eq = (1 + pnl).cumprod()
                    comps.append(eq.iloc[-1] - 1)
                    peak = eq.cummax()
                    dds.append(float(((peak - eq) / peak).max() * 100))
                    if rule == "btc":
                        break
                if comps:
                    print(f"{split_str:<12}{rule:<10}{np.mean(comps)*100:<+12.1f}{np.mean(dds):<9.1f}")
        return
    if mode == "boost":
        print("\n=== 加強掃描（多空、冠軍交易參數、3 窗口） ===")
        print(f"{'risk%':<8}{'lev':<6}{'avg comp%(6mo)':<16}{'月化%':<9}{'avg DD%':<9}{'worst comp%':<12}")
        for risk_pct in (0.005, 0.01, 0.02, 0.03):
            for lev in (2.0, 3.0, 5.0):
                comps, dds = [], []
                for split_str in SPLITS:
                    r = pooled_sim(panel, split_str, sl=0.05, tp=0.08, risk_pct=risk_pct, leverage=lev, sides="both")
                    if r:
                        comps.append(r["comp%"])
                        dds.append(r["dd%"])
                if comps:
                    avg = float(np.mean(comps))
                    monthly = ((1 + avg / 100) ** (1 / 6) - 1) * 100
                    print(f"{risk_pct*100:<8.1f}{lev:<6.1f}{avg:<+16.1f}{monthly:<9.1f}{np.mean(dds):<9.1f}{min(comps):<+12.1f}")
        return
    if mode == "sides":
        now = pd.Timestamp.now(tz="UTC").floor("h")
        recent = str(now - pd.DateOffset(months=12))
        print("\n=== 多空對照（冠軍參數 0.55 / SL5% / TP8% / xp0.4，0.5% 風險、2x、資金層） ===")
        for sd in ("short", "long", "both"):
            comps, dds, wins = [], [], []
            for split_str in SPLITS:
                r = pooled_sim(panel, split_str, sl=0.05, tp=0.08, sides=sd)
                if r:
                    comps.append(r["comp%"])
                    dds.append(r["dd%"])
                    wins.append(r["win"])
            rr = pooled_sim(panel, recent, sl=0.05, tp=0.08, months=12, sides=sd)
            print(f"{sd:<6} 3窗口: 平均 comp={np.mean(comps):+.1f}%  DD={np.mean(dds):.1f}%  最差={min(comps):+.1f}%  勝率={np.mean(wins):.1f}%  |  最近12月: comp={rr['comp%']:+.1f}%  DD={rr['dd%']:.1f}%  勝率={rr['win']:.1f}%  n={rr['n']}")
        return
    if mode == "recent":
        now = pd.Timestamp.now(tz="UTC").floor("h")
        split_str = str(now - pd.DateOffset(months=12))
        print(f"\n=== 冠軍參數 · 最近 12 個月（{split_str} 起） ===")
        r = pooled_sim(panel, split_str, thr=0.55, sl=0.05, tp=0.08, exit_prob=0.40, months=12)
        if r:
            print(f"trades={r['n']} win%={r['win']:.1f} comp={r['comp%']:+.2f}% maxDD={r['dd%']:.2f}%")
        return
    if mode == "sweep":
        print("\n=== 風險–報酬前緣（3 窗口平均，per-coin 模型、共用帳戶） ===")
        print(f"{'risk%':<8}{'lev':<6}{'avg comp%':<12}{'avg maxDD%':<12}{'worst window comp%':<20}")
        for risk_pct in (0.005, 0.01, 0.02):
            for lev in (2.0, 3.0, 5.0):
                comps, dds = [], []
                for split_str in SPLITS:
                    r = pooled_sim(panel, split_str, risk_pct=risk_pct, leverage=lev)
                    if r:
                        comps.append(r["comp%"])
                        dds.append(r["dd%"])
                if comps:
                    print(f"{risk_pct*100:<8.1f}{lev:<6.1f}{np.mean(comps):<+12.2f}{np.mean(dds):<12.2f}{min(comps):<+20.2f}")
        return
    if mode == "tsweep":
        print("\n=== 交易參數掃描（per-coin 模型、0.5% 風險、2x、共用帳戶、3 窗口） ===")
        rows = []
        for thr in (0.50, 0.55, 0.60, 0.65):
            for sl in (0.03, 0.04, 0.05):
                for tp in (0.08, 0.10, 0.12):
                    for xp in (0.30, 0.40):
                        comps, dds = [], []
                        for split_str in SPLITS:
                            r = pooled_sim(panel, split_str, thr=thr, sl=sl, tp=tp, exit_prob=xp)
                            if r:
                                comps.append(r["comp%"])
                                dds.append(r["dd%"])
                        if comps:
                            rows.append({"thr": thr, "sl": sl, "tp": tp, "xp": xp,
                                         "comp": float(np.mean(comps)), "dd": float(np.mean(dds)),
                                         "worst": float(min(comps))})
        rows.sort(key=lambda r: -r["worst"])
        print(f"{'thr':<6}{'sl':<6}{'tp':<6}{'xp':<6}{'avg comp%':<12}{'avg DD%':<10}{'worst comp%':<12}")
        for r in rows[:20]:
            print(f"{r['thr']:<6.2f}{r['sl']:<6.2f}{r['tp']:<6.2f}{r['xp']:<6.2f}{r['comp']:<+12.2f}{r['dd']:<10.2f}{r['worst']:<+12.2f}")
        return
    agg = {}
    for split_str in SPLITS:
        split = pd.Timestamp(split_str, tz="UTC")
        cut = split - pd.Timedelta(hours=LABEL_H)
        tr_g = panel[(panel.coin.isin(TRAIN_COINS)) & (panel["date"] < cut)]
        m_gen, gen_down = fit_model(tr_g, CS_F)
        te_all = panel[(panel["date"] >= split) & (panel["date"] < split + pd.DateOffset(months=6))]
        for coin in TEST_COINS:
            sub = te_all[te_all.coin == coin].reset_index(drop=True)
            if len(sub) < 300:
                continue
            tr_c = panel[(panel.coin == coin) & (panel["date"] < cut)]
            if len(tr_c) < 2000:
                continue
            m_per, per_down = fit_model(tr_c, ABS_F)
            gp = pdown(sub, m_gen, gen_down, CS_F)
            pp = pdown(sub, m_per, per_down, ABS_F)
            hy = np.minimum(pp, gp)
            for name, prob, thr in (("per", pp, 0.55), ("gen", gp, 0.55), ("hybrid", hy, 0.55)):
                for cap in (False, True):
                    key = (split_str, name, cap)
                    agg.setdefault(key, []).append(sim_trades(sub, prob, thr, cap))
    rows = []
    for (split_str, name, cap), sims in sorted(agg.items()):
        sims = [s for s in sims if not np.isnan(s["exp%"])]
        n = sum(s["n"] for s in sims)
        if n == 0:
            continue
        exp = sum(s["exp%"] * s["n"] for s in sims) / n
        win = sum(s["win"] * s["n"] for s in sims) / n
        comp = float(np.mean([s["comp%"] for s in sims]))
        dd = float(np.mean([s["dd%"] for s in sims]))
        rows.append((name, cap, split_str, n, win, exp, comp, dd))
    print(f"\n{'leg':<8}{'capital':<9}{'split':<12}{'trades':>8}{'win%':>7}{'exp%':>8}{'comp%':>9}{'maxDD%':>9}")
    for name, cap, split_str, n, win, exp, comp, dd in rows:
        print(f"{name:<8}{str(cap):<9}{split_str:<12}{n:>8}{win:>7.1f}{exp:>+8.3f}{comp:>+9.2f}{dd:>9.2f}")
    print("\n=== 3 窗口彙總 ===")
    summ = {}
    for name, cap, split_str, n, win, exp, comp, dd in rows:
        summ.setdefault((name, cap), []).append((n, exp, comp))
    for (name, cap), vals in sorted(summ.items()):
        n = sum(v[0] for v in vals)
        exp = sum(v[0] * v[1] for v in vals) / n
        comp = float(np.mean([v[2] for v in vals]))
        print(f"{name:<8} capital={str(cap):<6} trades={n:<6} exp={exp:+.3f}%  avg comp={comp:+.2f}%")

    print("\n=== 合併單一帳戶模擬（per-coin 模型、共用權益） ===")
    for split_str in SPLITS:
        r = pooled_sim(panel, split_str)
        if r:
            print(f"{split_str}: trades={r['n']} win%={r['win']:.1f} comp={r['comp%']:+.2f}% maxDD={r['dd%']:.2f}%")


if __name__ == "__main__":
    main()
