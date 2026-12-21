"""ml_sieve.py - 變體篩選器：大量候選先回測，成績好的才晉級紙上實跑。

流程：
1. 對 3 個時間窗口 × 17 個未見過的幣，訓練多種模型組態（特徵開關 × 樹葉數），存下每筆預測
2. 用同一批預測掃描 270 種交易參數（門檻 × 特徵 × 樹葉數 × 停損 × 停利）
3. 只錄取：平均期望 > 0、至少 2/3 窗口為正、總交易數 >= 100
4. 前 5 名寫進 ml_lab 的變體池晉級實跑
"""

import json
import os
import sys

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from cross_coin2 import CS_F, FEE, G_F, LABEL_H, SPLITS, TEST_COINS, TRAIN_COINS, build_panel  # noqa: E402
from ml_engine import fit_model  # noqa: E402
from ml_lab import load_variants, save_variants  # noqa: E402

THR_EXIT = 0.40
MODEL_GRID = [(mkt, leaves) for mkt in (False, True) for leaves in (15, 31, 63)]
TRADE_GRID = [
    (thr, mkt, leaves, sl, tp)
    for thr in (0.45, 0.50, 0.55, 0.60, 0.65)
    for mkt, leaves in MODEL_GRID
    for sl in (0.03, 0.04, 0.05)
    for tp in (0.08, 0.10, 0.12)
]


def sim(df: pd.DataFrame, p_down: np.ndarray, thr: float, sl: float, tp: float) -> list:
    s = df.reset_index(drop=True)
    out = []
    i, n = 0, len(s)
    while i < n:
        if p_down[i] >= thr and s.loc[i, "close"] < s.loc[i, "ema200"]:
            entry = s.loc[i, "open"]
            stop = entry * (1 + sl)
            take = entry * (1 - tp)
            exit_price = None
            j = i
            for j in range(i + 1, min(i + LABEL_H + 1, n)):
                if s.loc[j, "high"] >= stop:
                    exit_price = stop
                    break
                if s.loc[j, "low"] <= take:
                    exit_price = take
                    break
                if p_down[j] < THR_EXIT:
                    exit_price = s.loc[j, "open"]
                    break
            if exit_price is None:
                j = min(i + LABEL_H, n - 1)
                exit_price = s.loc[j, "close"]
            out.append((entry - exit_price) / entry - 2 * FEE)
            i = j + 1
        else:
            i += 1
    return out


def main():
    panel = build_panel(TRAIN_COINS + TEST_COINS)
    print(f"panel {len(panel)} rows")
    preds = {}
    for split_str in SPLITS:
        split = pd.Timestamp(split_str, tz="UTC")
        cut = split - pd.Timedelta(hours=LABEL_H)
        te = panel[(panel["date"] >= split) & (panel["date"] < split + pd.DateOffset(months=6))]
        for coin in TEST_COINS:
            sub = te[te.coin == coin].reset_index(drop=True)
            tr_c = panel[(panel.coin == coin) & (panel["date"] < cut)]
            if len(sub) < 300 or len(tr_c) < 2000:
                continue
            for mkt, leaves in MODEL_GRID:
                fcols = G_F if mkt else CS_F
                m, dix = fit_model(tr_c.assign(**{}), fcols, seed=leaves)
                if dix is None:
                    continue
                p = m.predict_proba(sub[fcols])[:, dix]
                preds[(split_str, coin, mkt, leaves)] = (sub, p)
        print(f"{split_str}: trained {sum(1 for k in preds if k[0] == split_str)} prediction sets")

    results = []
    for thr, mkt, leaves, sl, tp in TRADE_GRID:
        per_window = []
        total_n = 0
        for split_str in SPLITS:
            rets = []
            for coin in TEST_COINS:
                key = (split_str, coin, mkt, leaves)
                if key not in preds:
                    continue
                sub, p = preds[key]
                rets += sim(sub, p, thr, sl, tp)
            n = len(rets)
            exp = float(np.mean(rets) * 100) if n else float("nan")
            per_window.append((exp, n))
            total_n += n
        valid = [(e, n) for e, n in per_window if n > 0 and not np.isnan(e)]
        if not valid or total_n < 100:
            continue
        avg_exp = sum(e * n for e, n in valid) / sum(n for _, n in valid)
        pos_windows = sum(1 for e, _ in valid if e > 0)
        results.append({"thr": thr, "mkt": mkt, "leaves": leaves, "sl": sl, "tp": tp,
                        "exp": avg_exp, "n": total_n, "windows_pos": pos_windows, "windows": len(valid)})
    results.sort(key=lambda r: -r["exp"])
    print(f"\n{'rank':<6}{'thr':<6}{'mkt':<6}{'leaves':<7}{'sl':<6}{'tp':<6}{'exp%':<9}{'trades':<8}{'windows':<8}")
    qualified = [r for r in results if r["exp"] > 0 and r["windows_pos"] >= 2 and r["windows"] >= 2]
    for rank, r in enumerate(results[:15], 1):
        mark = "*" if r in qualified[:5] else " "
        print(f"{rank:<5}{mark}{r['thr']:<6.2f}{str(r['mkt']):<6}{r['leaves']:<7}{r['sl']:<6.2f}{r['tp']:<6.2f}{r['exp']:<+9.3f}{r['n']:<8}{r['windows_pos']}/{r['windows']}")

    promote = qualified[:5]
    if not promote:
        print("\nno qualified variant to promote")
        return
    vs = load_variants()
    next_num = max((int(v["id"][1:]) for v in vs if v["id"][1:].isdigit()), default=0) + 1
    ts = str(pd.Timestamp.now(tz="UTC").floor("h"))
    existing = {(v["threshold"], v.get("mkt"), v.get("leaves"), v.get("sl"), v.get("tp")) for v in vs}
    added = 0
    for r in promote:
        key = (r["thr"], r["mkt"], r["leaves"], r["sl"], r["tp"])
        if key in existing:
            continue
        vs.append({"id": f"v{next_num}", "status": "active", "born": ts, "gen": 1,
                   "source": "sieve", "threshold": r["thr"], "mkt": r["mkt"], "leaves": r["leaves"],
                   "sl": r["sl"], "tp": r["tp"]})
        next_num += 1
        added += 1
    save_variants(vs)
    print(f"\npromoted {added} sieve winners into the paper-trade pool")


if __name__ == "__main__":
    main()
