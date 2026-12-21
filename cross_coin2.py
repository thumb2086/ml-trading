"""跨幣種通用實驗 v2：16 幣池、相對強弱標籤、多時間窗口。

訓練幣（6）：BTC ETH SOL BNB XRP DOGE
測試幣（10，完全不進訓練）：ADA LINK AVAX LTC AAVE DOT ATOM NEAR TON ARB
時間切點（3 個）：train<2025-01 test 2025H1；train<2025-07 test 2025H2；train<2026-01 test 2026H1
（每個切點都保留 72 小時 purge，避免標籤跨入測試期）
"""

import os
import sys

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DATA_DIR = r"C:\ml-trading-work\freqtrade\user_data\data\binance\futures"
TRAIN_COINS = ["BTC", "ETH", "SOL", "BNB", "XRP", "DOGE"]
TEST_COINS = ["ADA", "LINK", "AVAX", "LTC", "AAVE", "DOT", "ATOM", "NEAR", "ARB", "SUI", "APT", "SEI", "INJ", "OP", "FIL", "TIA", "WLD"]
SPLITS = ["2025-01-01", "2025-07-01", "2026-01-01"]
LABEL_H = 72
FEE = 0.0005
THRESH_ABS = 0.008
THRESH_REL = 0.005


def load(coin: str) -> pd.DataFrame:
    f = os.path.join(DATA_DIR, f"{coin}_USDT_USDT-1h-futures.feather")
    df = pd.read_feather(f)
    return df.sort_values("date").reset_index(drop=True)


def features(df: pd.DataFrame) -> pd.DataFrame:
    c = df["close"]
    v = df["volume"]
    out = pd.DataFrame(index=df.index)
    delta = c.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    out["rsi"] = 100 - 100 / (1 + gain / (loss + 1e-12))
    tp = (df["high"] + df["low"] + c) / 3
    mf = tp * v
    pos_mf = mf.where(tp > tp.shift(1), 0.0).rolling(14).sum()
    neg_mf = mf.where(tp < tp.shift(1), 0.0).rolling(14).sum()
    out["mfi"] = 100 - 100 / (1 + pos_mf / (neg_mf + 1e-12))
    out["roc10"] = c.pct_change(10)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - c.shift()).abs(), (df["low"] - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    up_m = df["high"].diff().clip(lower=0).rolling(14).mean()
    dn_m = (-df["low"].diff().clip(upper=0)).rolling(14).mean()
    dx = (up_m - dn_m).abs() / (up_m + dn_m + 1e-12) * 100
    out["adx"] = dx.rolling(14).mean()
    out["atr_pct"] = atr / c
    out["ema_fast"] = c.ewm(span=9, adjust=False).mean() / c - 1
    out["ema_slow"] = c.ewm(span=50, adjust=False).mean() / c - 1
    out["vol_rel"] = v / (v.rolling(48).mean() + 1e-12) - 1
    for h in (1, 4, 24, 72):
        out[f"ret{h}"] = c.pct_change(h)
    r1 = c.pct_change()
    out["vol24"] = r1.rolling(24).std()
    out["vol72"] = r1.rolling(72).std()
    out["dist_hi168"] = c / df["high"].rolling(168).max() - 1
    out["dist_lo168"] = c / df["low"].rolling(168).min() - 1
    out["body"] = (c - df["open"]) / df["open"]
    return out


def build_panel(coins):
    frames = []
    for coin in coins:
        df = load(coin)
        feat = features(df)
        feat["fwd"] = df["close"].shift(-LABEL_H) / df["close"] - 1
        feat["date"] = df["date"]
        feat["coin"] = coin
        feat["close"] = df["close"]
        feat["open"] = df["open"]
        feat["high"] = df["high"]
        feat["low"] = df["low"]
        feat["ema200"] = df["close"].ewm(span=200, adjust=False).mean()
        frames.append(feat)
    p = pd.concat(frames, ignore_index=True)
    p = p.dropna(subset=[c for c in p.columns if c not in ("fwd", "coin")])
    # 橫截面排名（同一時刻跨幣；只用同時刻資訊，推論時也拿得到）
    cs_base = ["rsi", "ret24", "ret72", "vol72", "adx", "atr_pct", "dist_hi168", "dist_lo168", "mfi", "ema_slow"]
    for f in cs_base:
        p[f"cs_{f}"] = p.groupby("date")[f].rank(pct=True)
    # 市場 regime 特徵：寬度（多少比例的幣在 200 小時均線上方）、橫截面離散度
    p["breadth"] = (p["close"] > p["ema200"]).groupby(p["date"]).transform("mean")
    p["disp24"] = p.groupby("date")["ret24"].transform("std")
    p["cs_disp_rank"] = p.groupby("date")["vol72"].transform("rank", pct=True)
    # 資金費率（多空持倉情緒）與恐慌貪婪指數（消息面代理），全部 backward merge
    fs = []
    for coin in coins:
        fp = os.path.join(DATA_DIR, f"{coin}_USDT_USDT-1h-funding_rate.feather")
        if os.path.exists(fp):
            fd = pd.read_feather(fp)[["date", "funding_rate"]]
            fs.append(fd.assign(coin=coin))
    if fs:
        fund = pd.concat(fs, ignore_index=True).sort_values("date")
        p = pd.merge_asof(p.sort_values("date").reset_index(drop=True), fund, on="date", by="coin", direction="backward")
    else:
        p["funding_rate"] = 0.0
    p["funding"] = p.groupby("coin")["funding_rate"].ffill().fillna(0)
    roll = p.groupby("coin")["funding"]
    p["funding_z"] = (p["funding"] - roll.transform(lambda s: s.rolling(720, min_periods=60).mean())) / (
        roll.transform(lambda s: s.rolling(720, min_periods=60).std()) + 1e-9
    )
    p["cs_funding"] = p.groupby("date")["funding"].rank(pct=True)
    p["cs_funding_z"] = p.groupby("date")["funding_z"].rank(pct=True)
    fg = pd.read_csv(r"C:\ml-trading-work\fear_greed.csv")
    fg["date"] = pd.to_datetime(fg["date"], unit="s", utc=True).astype(p["date"].dtype)
    fg = fg.sort_values("date").rename(columns={"value": "fg"})
    p = pd.merge_asof(p.sort_values("date").reset_index(drop=True), fg, on="date", direction="backward")
    p["fg"] = p["fg"].ffill().fillna(50)
    p["fg_chg7"] = p.groupby("coin")["fg"].diff(168)
    # 相對標籤：未來 72h 報酬減去同時刻全幣中位數
    med = p.groupby("date")["fwd"].transform("median")
    p["fwd_rel"] = p["fwd"] - med
    p["label_abs"] = np.where(p["fwd"] > THRESH_ABS, "up", np.where(p["fwd"] < -THRESH_ABS, "down", "neutral"))
    p["label_rel"] = np.where(p["fwd_rel"] > THRESH_REL, "up", np.where(p["fwd_rel"] < -THRESH_REL, "down", "neutral"))
    return p.dropna(subset=["fwd_rel", "label_abs", "label_rel"]).reset_index(drop=True)


ABS_F = ["rsi", "mfi", "roc10", "adx", "atr_pct", "ema_fast", "ema_slow", "vol_rel", "ret1", "ret4", "ret24", "ret72", "vol24", "vol72", "dist_hi168", "dist_lo168", "body"]
CS_F = [f"cs_{f}" for f in ["rsi", "ret24", "ret72", "vol72", "adx", "atr_pct", "dist_hi168", "dist_lo168", "mfi", "ema_slow"]]
BOTH_F = ABS_F + CS_F
CS_F2 = CS_F + ["breadth", "disp24"]
G_F = CS_F + ["funding", "funding_z", "cs_funding", "cs_funding_z", "fg", "fg_chg7"]


def simulate_short(df: pd.DataFrame, p_down: np.ndarray) -> dict:
    s = df.reset_index(drop=True)
    trades = []
    i, n = 0, len(s)
    while i < n:
        if p_down[i] >= 0.55 and s.loc[i, "close"] < s.loc[i, "ema200"]:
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
            trades.append((entry - exit_price) / entry - 2 * FEE)
            i = j + 1
        else:
            i += 1
    if not trades:
        return {"n": 0, "win": float("nan"), "exp%": float("nan"), "tot%": 0.0}
    t = np.array(trades)
    return {"n": len(t), "win": float((t > 0).mean() * 100), "exp%": float(t.mean() * 100), "tot%": float(t.sum() * 100)}


def run_variant(panel, fcols, label, split_str):
    from lightgbm import LGBMClassifier

    split = pd.Timestamp(split_str, tz="UTC")
    tr = panel[(panel.coin.isin(TRAIN_COINS)) & (panel["date"] < split - pd.Timedelta(hours=LABEL_H))]
    te = panel[(panel.coin.isin(TEST_COINS)) & (panel["date"] >= split) & (panel["date"] < split + pd.DateOffset(months=6))]
    if len(tr) < 2000 or len(te) < 500:
        return None
    m = LGBMClassifier(
        objective="multiclass", num_class=3, n_estimators=300, learning_rate=0.05,
        num_leaves=31, min_child_samples=50, subsample=0.8, colsample_bytree=0.8, random_state=7,
    )
    m.fit(tr[fcols], tr[label])
    cls = list(m.classes_)
    scores, fwds, sims = [], [], []
    for coin in TEST_COINS:
        sub = te[te.coin == coin].reset_index(drop=True)
        if len(sub) < 100:
            continue
        p = pd.DataFrame(m.predict_proba(sub[fcols]), columns=cls)
        for k in ("up", "down", "neutral"):
            if k not in p.columns:
                p[k] = 0.0
        sc = (p["down"] - p["up"]).to_numpy()
        scores.append(sc)
        fwds.append(sub["fwd"].to_numpy())
        sims.append(simulate_short(sub, p["down"].to_numpy()))
    if not scores:
        return None
    score = np.concatenate(scores)
    fwd = np.concatenate(fwds)
    corr = float(pd.Series(score).corr(pd.Series(fwd)))
    n = sum(s["n"] for s in sims if not np.isnan(s["exp%"]))
    wavg = sum(s["exp%"] * s["n"] for s in sims if not np.isnan(s["exp%"])) / max(n, 1)
    pos = sum(1 for s in sims if not np.isnan(s["exp%"]) and s["exp%"] > 0)
    ncoins = sum(1 for s in sims if not np.isnan(s["exp%"]))
    return {"corr": corr, "exp%": wavg, "n": n, "pos": pos, "coins": ncoins}


def simulate_short_thr(df: pd.DataFrame, p_down: np.ndarray, thr: float) -> dict:
    s = df.reset_index(drop=True)
    trades = []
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
            trades.append((entry - exit_price) / entry - 2 * FEE)
            i = j + 1
        else:
            i += 1
    if not trades:
        return {"n": 0, "exp%": float("nan"), "win": float("nan")}
    t = np.array(trades)
    return {"n": len(t), "exp%": float(t.mean() * 100), "win": float((t > 0).mean() * 100)}


def sweep_b(panel):
    from lightgbm import LGBMClassifier

    print("\n=== 變體 B 穩健化：5 種子集成 × 門檻掃描（每列為 3 窗口平均） ===")
    seeds = [7, 17, 27, 37, 47]
    results = {}
    for split_str in SPLITS:
        split = pd.Timestamp(split_str, tz="UTC")
        tr = panel[(panel.coin.isin(TRAIN_COINS)) & (panel["date"] < split - pd.Timedelta(hours=LABEL_H))]
        te = panel[(panel.coin.isin(TEST_COINS)) & (panel["date"] >= split) & (panel["date"] < split + pd.DateOffset(months=6))]
        if len(tr) < 2000 or len(te) < 500:
            continue
        models = []
        cls = None
        for sd in seeds:
            m = LGBMClassifier(
                objective="multiclass", num_class=3, n_estimators=300, learning_rate=0.05,
                num_leaves=31, min_child_samples=50, subsample=0.8, colsample_bytree=0.8, random_state=sd,
            )
            m.fit(tr[CS_F], tr["label_abs"])
            models.append(m)
            cls = list(m.classes_)
        down_ix = cls.index("down") if "down" in cls else None
        for coin in TEST_COINS:
            sub = te[te.coin == coin].reset_index(drop=True)
            if len(sub) < 100 or down_ix is None:
                continue
            probs = np.mean([m.predict_proba(sub[CS_F])[:, down_ix] for m in models], axis=0)
            for thr in (0.55, 0.60, 0.65):
                key = (split_str, thr)
                results.setdefault(key, []).append(simulate_short_thr(sub, probs, thr))
    thrs = (0.55, 0.60, 0.65)
    print(f"{'threshold':<12}{'avg exp%':>10}{'windows':>10}{'total trades':>14}")
    for thr in thrs:
        rows = [(sp, results[(sp, thr)]) for sp in SPLITS if (sp, thr) in results]
        exps = []
        tot_n = 0
        for _, sims in rows:
            sims_v = [s for s in sims if not np.isnan(s["exp%"])]
            n = sum(s["n"] for s in sims_v)
            if n:
                exps.append(sum(s["exp%"] * s["n"] for s in sims_v) / n)
                tot_n += n
        if exps:
            print(f"{thr:<12}{np.mean(exps):>+10.3f}{sum(1 for e in exps if e > 0):>7}/{len(exps)}{tot_n:>14}")


def inner_val_b(panel):
    """門檻在訓練期內部的驗證段選擇（不偷看測試期），再用選出的門檻評估未見過的幣。"""
    from lightgbm import LGBMClassifier

    seeds = [7, 17, 27, 37, 47]
    grid = (0.50, 0.55, 0.60, 0.65, 0.70)
    print("\n=== 內部驗證選門檻（訓練幣驗證段選參數 → 未見過的幣測試） ===")
    for split_str in SPLITS:
        split = pd.Timestamp(split_str, tz="UTC")
        inner_end = split - pd.DateOffset(months=6)
        tr = panel[(panel.coin.isin(TRAIN_COINS)) & (panel["date"] < inner_end - pd.Timedelta(hours=LABEL_H))]
        va = panel[(panel.coin.isin(TRAIN_COINS)) & (panel["date"] >= inner_end) & (panel["date"] < split - pd.Timedelta(hours=LABEL_H))]
        if len(tr) < 2000 or len(va) < 500:
            print(f"{split_str}: insufficient data")
            continue
        models = []
        cls = None
        for sd in seeds:
            m = LGBMClassifier(
                objective="multiclass", num_class=3, n_estimators=300, learning_rate=0.05,
                num_leaves=31, min_child_samples=50, subsample=0.8, colsample_bytree=0.8, random_state=sd,
            )
            m.fit(tr[CS_F], tr["label_abs"])
            models.append(m)
            cls = list(m.classes_)
        down_ix = cls.index("down")
        va_probs = {}
        for coin in TRAIN_COINS:
            sub = va[va.coin == coin].reset_index(drop=True)
            if len(sub) >= 100:
                va_probs[coin] = (sub, np.mean([m.predict_proba(sub[CS_F])[:, down_ix] for m in models], axis=0))
        best_thr, best_exp = None, -1e9
        for thr in grid:
            sims = [simulate_short_thr(sub, prob, thr) for sub, prob in va_probs.values()]
            sims = [s for s in sims if not np.isnan(s["exp%"])]
            n = sum(s["n"] for s in sims)
            if n < 20:
                continue
            exp = sum(s["exp%"] * s["n"] for s in sims) / n
            if exp > best_exp:
                best_thr, best_exp = thr, exp
        # 用完整訓練期重訓，套用選出的門檻在未見過的幣上
        tr2 = panel[(panel.coin.isin(TRAIN_COINS)) & (panel["date"] < split - pd.Timedelta(hours=LABEL_H))]
        te = panel[(panel.coin.isin(TEST_COINS)) & (panel["date"] >= split) & (panel["date"] < split + pd.DateOffset(months=6))]
        models2 = []
        for sd in seeds:
            m = LGBMClassifier(
                objective="multiclass", num_class=3, n_estimators=300, learning_rate=0.05,
                num_leaves=31, min_child_samples=50, subsample=0.8, colsample_bytree=0.8, random_state=sd,
            )
            m.fit(tr2[CS_F], tr2["label_abs"])
            models2.append(m)
        sims = []
        for coin in TEST_COINS:
            sub = te[te.coin == coin].reset_index(drop=True)
            if len(sub) < 100:
                continue
            prob = np.mean([m.predict_proba(sub[CS_F])[:, down_ix] for m in models2], axis=0)
            sims.append(simulate_short_thr(sub, prob, best_thr))
        sims = [s for s in sims if not np.isnan(s["exp%"])]
        n = sum(s["n"] for s in sims)
        exp = sum(s["exp%"] * s["n"] for s in sims) / max(n, 1)
        win = sum(s["win"] * s["n"] for s in sims) / max(n, 1)
        pos = sum(1 for s in sims if s["exp%"] > 0)
        print(f"{split_str}: 驗證選出門檻 {best_thr:.2f}（驗證期望 {best_exp:+.3f}%）→ 測試期望 {exp:+.3f}%、勝率 {win:.1f}%、{n} 筆、正期望幣 {pos}/{len(sims)}")


def main():
    panel = build_panel(TRAIN_COINS + TEST_COINS)
    print(f"panel rows {len(panel)}, coins {panel.coin.nunique()}, dates {panel.date.min()} -> {panel.date.max()}")
    variants = {
        "A 絕對特徵+絕對標籤": (ABS_F, "label_abs"),
        "B 橫截面特徵+絕對標籤": (CS_F, "label_abs"),
        "C 橫截面特徵+相對標籤": (CS_F, "label_rel"),
        "D 全部特徵+相對標籤": (BOTH_F, "label_rel"),
        "E 橫截面+寬度特徵+絕對標籤": (CS_F2, "label_abs"),
        "F 橫截面+寬度特徵+相對標籤": (CS_F2, "label_rel"),
        "G 橫截面+資金費率+情緒+絕對標籤": (G_F, "label_abs"),
    }
    print(f"\n{'variant':<24}{'split':<12}{'corr':>8}{'exp%':>8}{'trades':>8}{'pos coins':>11}")
    summary = {}
    for name, (fcols, label) in variants.items():
        rows = []
        for sp in SPLITS:
            r = run_variant(panel, fcols, label, sp)
            if r is None:
                print(f"{name:<24}{sp:<12}   (insufficient data)")
                continue
            rows.append(r)
            print(f"{name:<24}{sp:<12}{r['corr']:>+8.4f}{r['exp%']:>+8.3f}{r['n']:>8}{r['pos']:>5}/{r['coins']:<5}")
        if rows:
            exp_avg = float(np.mean([r["exp%"] for r in rows]))
            corr_avg = float(np.mean([r["corr"] for r in rows]))
            pos_windows = sum(1 for r in rows if r["exp%"] > 0)
            summary[name] = (corr_avg, exp_avg, pos_windows, len(rows))
    print("\n=== 彙總（3 個時間窗口平均） ===")
    for name, (ca, ea, pw, nw) in sorted(summary.items(), key=lambda kv: -kv[1][1]):
        print(f"{name:<24} corr={ca:+.4f} exp={ea:+.3f}% 正期望窗口 {pw}/{nw}")

    sweep_b(panel)
    inner_val_b(panel)


if __name__ == "__main__":
    main()
