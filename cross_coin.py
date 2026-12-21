"""跨幣種泛化實驗：在一組幣上訓練，在完全沒見過且性質不同的幣上測試。

訓練幣：BTC、SOL、LINK、DOGE
測試幣：XRP、BNB、AAVE、LTC
時間：2024-01-01 → 2025-06-30 訓練；2025-07-01 → 2026-12-15 測試（72 小時標籤 purge）
"""

import os
import sys

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DATA_DIR = r"C:\ml-trading-work\freqtrade\user_data\data\binance\futures"
TRAIN_COINS = ["BTC", "SOL", "LINK", "DOGE"]
TEST_COINS = ["XRP", "BNB", "AAVE", "LTC"]
SPLIT = pd.Timestamp("2025-07-01", tz="UTC")
LABEL_H = 72
THRESH = 0.008
FEE = 0.0005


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
    rs = gain / (loss + 1e-12)
    out["rsi"] = 100 - 100 / (1 + rs)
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
    out["ema_regime"] = c.ewm(span=4800, adjust=False).mean() / c - 1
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


def make_dataset(coins):
    frames = []
    for coin in coins:
        df = load(coin)
        feat = features(df)
        fwd = df["close"].shift(-LABEL_H) / df["close"] - 1
        label = np.where(fwd > THRESH, "up", np.where(fwd < -THRESH, "down", "neutral"))
        feat["label"] = label
        feat["fwd"] = fwd
        feat["date"] = df["date"]
        feat["coin"] = coin
        feat["close"] = df["close"]
        feat["open"] = df["open"]
        feat["high"] = df["high"]
        feat["low"] = df["low"]
        feat["ema200"] = df["close"].ewm(span=200, adjust=False).mean()
        frames.append(feat)
    allf = pd.concat(frames, ignore_index=True)
    allf = allf.dropna(subset=[c for c in allf.columns if c not in ("label", "fwd", "coin", "date")])
    allf = allf[allf["label"].notna()]
    return allf


def simulate_short(df: pd.DataFrame, p_down: np.ndarray) -> dict:
    """鏡像 V8：只做空；p_down>=0.55 且價<200EMA 進場；SL 4%、TP 10%、p_down<0.4 出場、最多 72 根。"""
    s = df.reset_index(drop=True)
    trades = []
    i = 0
    n = len(s)
    while i < n:
        in_regime = s.loc[i, "close"] < s.loc[i, "ema200"]
        if p_down[i] >= 0.55 and in_regime:
            entry = s.loc[i, "open"]
            stop = entry * 1.04
            take = entry * 0.90
            exit_price = None
            for j in range(i + 1, min(i + LABEL_H + 1, n)):
                lo = s.loc[j, "low"]
                hi = s.loc[j, "high"]
                if hi >= stop:
                    exit_price = stop
                    break
                if lo <= take:
                    exit_price = take
                    break
                if p_down[j] < 0.4:
                    exit_price = s.loc[j, "open"]
                    break
            if exit_price is None:
                j = min(i + LABEL_H, n - 1)
                exit_price = s.loc[j, "close"]
            ret = (entry - exit_price) / entry - 2 * FEE
            trades.append(ret)
            i = j + 1
        else:
            i += 1
    if not trades:
        return {"n": 0, "win": float("nan"), "total%": 0.0, "exp%": float("nan")}
    t = np.array(trades)
    return {"n": len(t), "win": float((t > 0).mean() * 100), "total%": float(t.sum() * 100), "exp%": float(t.mean() * 100)}


def main():
    from lightgbm import LGBMClassifier

    print("loading data ...")
    train = make_dataset(TRAIN_COINS)
    test = make_dataset(TEST_COINS)
    train = train[train["date"] < SPLIT - pd.Timedelta(hours=LABEL_H)]
    test = test[test["date"] >= SPLIT]
    fcols = [c for c in train.columns if c not in ("label", "fwd", "coin", "date", "close", "open", "high", "low", "ema200")]
    print(f"train rows {len(train)} ({TRAIN_COINS}), test rows {len(test)} ({TEST_COINS}), features {len(fcols)}")

    model = LGBMClassifier(
        objective="multiclass", num_class=3, n_estimators=300, learning_rate=0.05,
        num_leaves=31, min_child_samples=50, subsample=0.8, colsample_bytree=0.8, random_state=7,
    )
    model.fit(train[fcols], train["label"])
    classes = list(model.classes_)
    print("classes:", classes)

    def probs(df):
        p = model.predict_proba(df[fcols])
        out = pd.DataFrame(p, columns=classes)
        for k in ("up", "down", "neutral"):
            if k not in out.columns:
                out[k] = 0.0
        return out["down"].to_numpy(), out["up"].to_numpy()

    print("\n=== 訓練幣（樣本內，僅供對照） ===")
    for coin in TRAIN_COINS:
        sub = train[train.coin == coin].reset_index(drop=True)
        pd_, pu_ = probs(sub)
        cal = float(pd.Series(pd_ - pu_).corr(pd.Series(sub["fwd"].to_numpy())))
        sim = simulate_short(sub, pd_)
        print(f"{coin}: corr(score,fwd)={cal:+.4f} | sim n={sim['n']} win%={sim['win']:.1f} tot={sim['total%']:+.2f}% exp={sim['exp%']:+.3f}%")

    print("\n=== 測試幣（完全未見過） ===")
    for coin in TEST_COINS:
        sub = test[test.coin == coin].reset_index(drop=True)
        pd_, pu_ = probs(sub)
        cal = float(pd.Series(pd_ - pu_).corr(pd.Series(sub["fwd"].to_numpy())))
        sim = simulate_short(sub, pd_)
        print(f"{coin}: corr(score,fwd)={cal:+.4f} | sim n={sim['n']} win%={sim['win']:.1f} tot={sim['total%']:+.2f}% exp={sim['exp%']:+.3f}%")

    allpd = []
    allpu = []
    allfwd = []
    for coin in TEST_COINS:
        sub = test[test.coin == coin].reset_index(drop=True)
        pd_, pu_ = probs(sub)
        allpd.append(pd_)
        allpu.append(pu_)
        allfwd.append(sub["fwd"].to_numpy())
    score = np.concatenate(allpd) - np.concatenate(allpu)
    fwd = np.concatenate(allfwd)
    print(f"\npooled test corr: {float(pd.Series(score).corr(pd.Series(fwd))):+.4f}")
    q = pd.qcut(pd.Series(score), 5, duplicates="drop")
    tab = pd.DataFrame({"score": score, "fwd": fwd, "q": q}).groupby("q", observed=True)["fwd"].agg(["size", "mean"])
    tab["mean"] = tab["mean"] * 100
    print(tab.round(3).to_string())

    # --- 實驗 2：更強正則化（同一組訓練/測試幣） ---
    print("\n=== 實驗 2：正則化 LightGBM（leaves 15, min_samples 200, colsample 0.7） ===")
    model2 = LGBMClassifier(
        objective="multiclass", num_class=3, n_estimators=200, learning_rate=0.05,
        num_leaves=15, min_child_samples=200, subsample=0.8, colsample_bytree=0.7, random_state=7,
    )
    model2.fit(train[fcols], train["label"])
    classes2 = list(model2.classes_)

    def probs2(df):
        p = model2.predict_proba(df[fcols])
        out = pd.DataFrame(p, columns=classes2)
        for k in ("up", "down", "neutral"):
            if k not in out.columns:
                out[k] = 0.0
        return out["down"].to_numpy(), out["up"].to_numpy()

    sc2, fw2 = [], []
    for coin in TEST_COINS:
        sub = test[test.coin == coin].reset_index(drop=True)
        pd_, pu_ = probs2(sub)
        sim = simulate_short(sub, pd_)
        cal = float(pd.Series(pd_ - pu_).corr(pd.Series(sub["fwd"].to_numpy())))
        sc2.append(pd_ - pu_)
        fw2.append(sub["fwd"].to_numpy())
        print(f"{coin}: corr={cal:+.4f} | sim n={sim['n']} win%={sim['win']:.1f} tot={sim['total%']:+.2f}% exp={sim['exp%']:+.3f}%")
    print(f"pooled test corr: {float(pd.Series(np.concatenate(sc2)).corr(pd.Series(np.concatenate(fw2)))):+.4f}")

    # --- 實驗 3：8 幣 leave-one-out（每幣輪流當測試幣，其餘 7 幣訓練） ---
    print("\n=== 實驗 3：leave-one-out（8 幣輪流當測試，其餘 7 幣訓練） ===")
    allcoins = TRAIN_COINS + TEST_COINS
    full = make_dataset(allcoins)
    loo_rows = []
    for held in allcoins:
        tr = full[(full.coin != held) & (full["date"] < SPLIT - pd.Timedelta(hours=LABEL_H))]
        te = full[(full.coin == held) & (full["date"] >= SPLIT)]
        if len(tr) < 1000 or len(te) < 100:
            continue
        m = LGBMClassifier(
            objective="multiclass", num_class=3, n_estimators=300, learning_rate=0.05,
            num_leaves=31, min_child_samples=50, subsample=0.8, colsample_bytree=0.8, random_state=7,
        )
        m.fit(tr[fcols], tr["label"])
        cls = list(m.classes_)
        p = pd.DataFrame(m.predict_proba(te[fcols]), columns=cls)
        for k in ("up", "down", "neutral"):
            if k not in p.columns:
                p[k] = 0.0
        sim = simulate_short(te.reset_index(drop=True), p["down"].to_numpy())
        cal = float(pd.Series(p["down"] - p["up"]).corr(pd.Series(te["fwd"].to_numpy())))
        loo_rows.append((held, cal, sim))
        print(f"held={held}: corr={cal:+.4f} | sim n={sim['n']} win%={sim['win']:.1f} tot={sim['total%']:+.2f}% exp={sim['exp%']:+.3f}%")
    if loo_rows:
        avg_corr = np.mean([r[1] for r in loo_rows])
        exps = [r[2]["exp%"] for r in loo_rows if not np.isnan(r[2]["exp%"])]
        print(f"LOO average corr={avg_corr:+.4f}, average sim exp={np.mean(exps):+.3f}%, coins positive exp: {sum(1 for e in exps if e > 0)}/{len(exps)}")

    # --- 實驗 4：橫截面特徵（同時間跨幣排名，強制學相對強弱而非幣種個性） ---
    print("\n=== 實驗 4：橫截面排名特徵 ===")
    cs_base = ["rsi", "ret24", "ret72", "vol72", "adx", "atr_pct", "dist_hi168", "dist_lo168", "mfi", "ema_slow"]
    panel = full8 = full.copy()
    for f in cs_base:
        panel[f"cs_{f}"] = panel.groupby("date")[f].rank(pct=True)
    panel = panel.dropna(subset=[f"cs_{f}" for f in cs_base])
    cs_cols = [f"cs_{f}" for f in cs_base]
    tr4 = panel[(panel.coin.isin(TRAIN_COINS)) & (panel["date"] < SPLIT - pd.Timedelta(hours=LABEL_H))]
    te4 = panel[(panel.coin.isin(TEST_COINS)) & (panel["date"] >= SPLIT)]
    m4 = LGBMClassifier(
        objective="multiclass", num_class=3, n_estimators=300, learning_rate=0.05,
        num_leaves=31, min_child_samples=50, subsample=0.8, colsample_bytree=0.8, random_state=7,
    )
    m4.fit(tr4[cs_cols], tr4["label"])
    cls4 = list(m4.classes_)
    sc4, fw4 = [], []
    for coin in TEST_COINS:
        sub = te4[te4.coin == coin].reset_index(drop=True)
        p = pd.DataFrame(m4.predict_proba(sub[cs_cols]), columns=cls4)
        for k in ("up", "down", "neutral"):
            if k not in p.columns:
                p[k] = 0.0
        sim = simulate_short(sub, p["down"].to_numpy())
        cal = float(pd.Series(p["down"] - p["up"]).corr(pd.Series(sub["fwd"].to_numpy())))
        sc4.append((p["down"] - p["up"]).to_numpy())
        fw4.append(sub["fwd"].to_numpy())
        print(f"{coin}: corr={cal:+.4f} | sim n={sim['n']} win%={sim['win']:.1f} tot={sim['total%']:+.2f}% exp={sim['exp%']:+.3f}%")
    print(f"pooled test corr: {float(pd.Series(np.concatenate(sc4)).corr(pd.Series(np.concatenate(fw4)))):+.4f}")


if __name__ == "__main__":
    main()
