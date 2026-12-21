"""ml_lab.py - 永動進化實驗室：多個模型變體同時紙上交易、定期汰弱留強。

用法：
  python ml_lab.py cycle     跑一輪（每個變體：抓資料→預測→管理紙上帳戶→排名→進化）
  python ml_lab.py board     顯示排行榜
  python ml_lab.py init      初始化變體族群

防作弊設計：每個變體只用自己的誕生之後的資料評分（forward-only），
訓練資料永遠是該時刻之前的歷史，標籤是未來 72h（有 72h purge）。
"""

import glob
import json
import os
import pickle
import random
import sys
import time

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, r"C:\ml-trading-work")

from ml_live import ABS_F, FEE, LABEL_H, THR_EXIT, UNIVERSE, fetch_klines, features  # noqa: E402

BASE = r"C:\ml-trading-work\ml_lab"
VARIANTS = os.path.join(BASE, "variants.json")
MODELS = os.path.join(BASE, "models")
DATA_FUT = r"C:\ml-trading-work\freqtrade\user_data\data\binance\futures"
FG_CSV = r"C:\ml-trading-work\fear_greed.csv"
START_EQUITY = 1000.0
MAX_ACTIVE = 10
MIN_TRADES_TO_JUDGE = 30
LEVERAGE = 3.0


def ensure_dirs():
    for d in (BASE, MODELS):
        os.makedirs(d, exist_ok=True)


def load_variants():
    if os.path.exists(VARIANTS):
        with open(VARIANTS, encoding="utf-8") as f:
            return json.load(f)
    return []


def save_variants(vs):
    with open(VARIANTS, "w", encoding="utf-8") as f:
        json.dump(vs, f, ensure_ascii=False, indent=1)


def variant_state_path(vid):
    return os.path.join(BASE, f"state_{vid}.json")


def load_vstate(vid):
    p = variant_state_path(vid)
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    return {"equity": START_EQUITY, "peak": START_EQUITY, "positions": {}, "trades": []}


def save_vstate(vid, st):
    with open(variant_state_path(vid), "w", encoding="utf-8") as f:
        json.dump(st, f, ensure_ascii=False, indent=1)


def init_variants():
    ensure_dirs()
    if load_variants():
        print("variants already exist")
        return
    ts = str(pd.Timestamp.now(tz="UTC").floor("h"))
    base = [
        {"threshold": 0.50, "mkt": False, "leaves": 31, "sl": 0.04, "tp": 0.10},
        {"threshold": 0.55, "mkt": False, "leaves": 31, "sl": 0.04, "tp": 0.10},
        {"threshold": 0.55, "mkt": True, "leaves": 31, "sl": 0.04, "tp": 0.10},
        {"threshold": 0.60, "mkt": True, "leaves": 15, "sl": 0.04, "tp": 0.10},
        {"threshold": 0.50, "mkt": True, "leaves": 15, "sl": 0.03, "tp": 0.08},
        {"threshold": 0.55, "mkt": True, "leaves": 31, "sl": 0.03, "tp": 0.12},
        {"threshold": 0.45, "mkt": False, "leaves": 63, "sl": 0.05, "tp": 0.12},
        {"threshold": 0.60, "mkt": False, "leaves": 15, "sl": 0.05, "tp": 0.08},
    ]
    vs = []
    for i, cfg in enumerate(base):
        vs.append({"id": f"v{i+1}", "status": "active", "born": ts, "gen": 0, **cfg})
    save_variants(vs)
    print(f"initialized {len(vs)} variants")


def market_feats(coin, dates):
    d = pd.Series(pd.to_datetime(dates)).dt.tz_convert("UTC").dt.tz_localize(None).reset_index(drop=True)
    out = pd.DataFrame({"date": d})
    fp = os.path.join(DATA_FUT, f"{coin}_USDT_USDT-1h-funding_rate.feather")
    if os.path.exists(fp):
        fund = pd.read_feather(fp)[["date", "funding_rate"]].sort_values("date")
        fund["date"] = fund["date"].dt.tz_convert("UTC").dt.tz_localize(None)
        merged = pd.merge_asof(out.sort_values("date"), fund, on="date", direction="backward")
        merged["funding"] = merged["funding_rate"].ffill().fillna(0)
        roll = merged["funding"].rolling(720, min_periods=60)
        merged["funding_z"] = (merged["funding"] - roll.mean()) / (roll.std() + 1e-9)
        merged = merged.drop(columns=["funding_rate"])
    else:
        merged = out.copy()
        merged["funding"] = 0.0
        merged["funding_z"] = 0.0
    if os.path.exists(FG_CSV):
        fg = pd.read_csv(FG_CSV)
        fg["date"] = pd.to_datetime(fg["date"], unit="s", utc=True).dt.tz_convert("UTC").dt.tz_localize(None)
        fg = fg.sort_values("date").rename(columns={"value": "fg"})
        merged = pd.merge_asof(merged.sort_values("date"), fg, on="date", direction="backward")
        merged["fg"] = merged["fg"].ffill().fillna(50)
        merged["fg_chg7"] = merged["fg"] - merged["fg"].shift(168)
    else:
        merged["fg"] = 50.0
        merged["fg_chg7"] = 0.0
    merged = merged.sort_index()
    return merged[["funding", "funding_z", "fg", "fg_chg7"]].reset_index(drop=True)


def feature_cols(cfg):
    cols = list(ABS_F)
    if cfg.get("mkt"):
        cols += ["funding", "funding_z", "fg", "fg_chg7"]
    return cols


def train_or_load(vid, cfg, feat, today, coin):
    from lightgbm import LGBMClassifier

    path = os.path.join(MODELS, f"{vid}-{coin}-{today}.pkl")
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    fcols = feature_cols(cfg)
    tr = feat.dropna(subset=fcols + ["label"])
    if len(tr) < 1500:
        return None
    m = LGBMClassifier(
        objective="multiclass", num_class=3, n_estimators=300, learning_rate=0.05,
        num_leaves=int(cfg.get("leaves", 31)), min_child_samples=50, subsample=0.8,
        colsample_bytree=0.8, random_state=7, verbose=-1,
    )
    m.fit(tr[fcols], tr["label"])
    with open(path, "wb") as f:
        pickle.dump(m, f)
    return m


def tier(st):
    dd = (st["peak"] - st["equity"]) / st["peak"] if st["peak"] > 0 else 0.0
    mult = 1.0
    for limit, m in ((0.05, 0.5), (0.10, 0.25), (0.20, 0.0)):
        if dd >= limit:
            mult = m
    return dd, mult


def expand():
    vs = load_variants()
    grid = [
        {"threshold": 0.50, "mkt": False, "leaves": 31, "sl": 0.04, "tp": 0.10},
        {"threshold": 0.55, "mkt": False, "leaves": 31, "sl": 0.04, "tp": 0.10},
        {"threshold": 0.55, "mkt": True, "leaves": 31, "sl": 0.04, "tp": 0.10},
        {"threshold": 0.60, "mkt": True, "leaves": 15, "sl": 0.04, "tp": 0.10},
        {"threshold": 0.50, "mkt": True, "leaves": 15, "sl": 0.03, "tp": 0.08},
        {"threshold": 0.55, "mkt": True, "leaves": 31, "sl": 0.03, "tp": 0.12},
        {"threshold": 0.45, "mkt": False, "leaves": 63, "sl": 0.05, "tp": 0.12},
        {"threshold": 0.60, "mkt": False, "leaves": 15, "sl": 0.05, "tp": 0.08},
        {"threshold": 0.50, "mkt": True, "leaves": 63, "sl": 0.04, "tp": 0.12},
        {"threshold": 0.65, "mkt": True, "leaves": 31, "sl": 0.03, "tp": 0.10},
    ]
    n_active = len([v for v in vs if v["status"] == "active"])
    next_num = max((int(v["id"][1:]) for v in vs if v["id"][1:].isdigit()), default=0) + 1
    ts = str(pd.Timestamp.now(tz="UTC").floor("h"))
    added = 0
    for cfg in grid:
        if n_active >= MAX_ACTIVE:
            break
        if any((v["threshold"], v["mkt"], v["leaves"]) == (cfg["threshold"], cfg["mkt"], cfg["leaves"]) for v in vs):
            continue
        vs.append({"id": f"v{next_num}", "status": "active", "born": ts, "gen": 0, **cfg})
        next_num += 1
        n_active += 1
        added += 1
    save_variants(vs)
    print(f"expanded by {added}, active now {n_active}")


def cycle():
    ensure_dirs()
    import time as _time
    cutoff = _time.time() - 36 * 3600
    for f in glob.glob(os.path.join(MODELS, "*.pkl")):
        try:
            if os.path.getmtime(f) < cutoff:
                os.remove(f)
        except OSError:
            pass
    variants = load_variants()
    active = [v for v in variants if v["status"] == "active"]
    if not active:
        print("no active variants")
        return
    now = pd.Timestamp.now(tz="UTC").floor("h")
    today = str(now)[:10]
    candles = {}
    for coin in UNIVERSE:
        try:
            df = fetch_klines(coin)
            candles[coin] = df[df["date"] < now].reset_index(drop=True)
        except Exception as e:
            print(f"{coin}: fetch ERR {type(e).__name__}")
    for v in active:
        vid = v["id"]
        st = load_vstate(vid)
        dd, mult = tier(st)
        fcols = feature_cols(v)
        events = []
        for coin, df in candles.items():
            if len(df) < 3000:
                continue
            feat = features(df)
            mk = market_feats(coin, df["date"])
            feat = pd.concat([feat, mk], axis=1)
            feat["fwd"] = df["close"].shift(-LABEL_H) / df["close"] - 1
            feat["label"] = np.where(feat["fwd"] > 0.008, "up", np.where(feat["fwd"] < -0.008, "down", "neutral"))
            m = train_or_load(vid, v, feat, today, coin)
            if m is None:
                continue
            last = feat.iloc[[-1]].dropna(subset=fcols)
            if len(last) == 0:
                continue
            cls = list(m.classes_)
            proba = m.predict_proba(last[fcols])[0]
            p_down = float(proba[cls.index("down")]) if "down" in cls else 0.0
            p_up = float(proba[cls.index("up")]) if "up" in cls else 0.0
            close = float(df["close"].iloc[-1])
            ema200 = float(df["close"].ewm(span=200, adjust=False).mean().iloc[-1])
            hi, lo = float(df["high"].iloc[-1]), float(df["low"].iloc[-1])
            pos = st["positions"].get(coin)
            sl = float(v.get("sl", 0.04))
            tp = float(v.get("tp", 0.10))
            if pos:
                side = pos.get("side", "short")
                if side == "short":
                    stop = pos["entry"] * (1 + sl)
                    take = pos["entry"] * (1 - tp)
                else:
                    stop = pos["entry"] * (1 - sl)
                    take = pos["entry"] * (1 + tp)
                held = (now - pd.Timestamp(pos["opened"])).total_seconds() / 3600
                exit_price, reason = None, None
                if side == "short":
                    if hi >= stop:
                        exit_price, reason = stop, "stop"
                    elif lo <= take:
                        exit_price, reason = take, "take"
                    elif p_down < THR_EXIT:
                        exit_price, reason = close, "prob"
                else:
                    if lo <= stop:
                        exit_price, reason = stop, "stop"
                    elif hi >= take:
                        exit_price, reason = take, "take"
                    elif p_up < THR_EXIT:
                        exit_price, reason = close, "prob"
                if exit_price is None and held >= LABEL_H:
                    exit_price, reason = close, "time"
                if exit_price is not None:
                    if side == "short":
                        ret = (pos["entry"] - exit_price) / pos["entry"] - 2 * FEE
                    else:
                        ret = (exit_price - pos["entry"]) / pos["entry"] - 2 * FEE
                    pnl = pos["notional"] * ret
                    st["equity"] += pnl
                    st["peak"] = max(st["peak"], st["equity"])
                    st["trades"].append({"symbol": coin, "side": side, "ret": ret, "pnl": pnl, "reason": reason, "closed": str(now)})
                    events.append(f"CLOSE {coin} {side} {reason} {ret*100:+.2f}%")
                    del st["positions"][coin]
            else:
                used = sum(p["notional"] / 2.0 for p in st["positions"].values())
                sides = v.get("sides", "short")
                side = None
                if p_down >= v["threshold"] and close < ema200 and sides in ("short", "both"):
                    side = "short"
                elif p_up >= v["threshold"] and close > ema200 and sides in ("long", "both"):
                    side = "long"
                if side and mult > 0 and len(st["positions"]) < 5:
                    risk = st["equity"] * 0.005 * mult
                    margin = min(risk / sl, st["equity"] * 0.25)
                    if used + margin <= st["equity"] * 0.75:
                        st["positions"][coin] = {"entry": close, "notional": margin * LEVERAGE, "side": side, "opened": str(now)}
                        events.append(f"OPEN {coin} {side} @{close:.4f}")
        save_vstate(vid, st)
        print(f"{vid} thr={v['threshold']} mkt={v['mkt']} leaves={v['leaves']}: equity={st['equity']:.2f} open={len(st['positions'])} trades={len(st['trades'])} {events}")
    evolve(variants)
    board()


def board():
    variants = load_variants()
    rows = []
    for v in variants:
        st = load_vstate(v["id"])
        tr = st["trades"]
        n = len(tr)
        win = (sum(1 for t in tr if t["pnl"] > 0) / n * 100) if n else float("nan")
        exp = (sum(t["ret"] for t in tr) / n * 100) if n else float("nan")
        dd, _ = tier(st)
        rr = (v["threshold"], v["mkt"], v["leaves"], v.get("sl", 0.04), v.get("tp", 0.10))
        rows.append((v["id"], v["status"], rr[0], rr[1], rr[2], rr[3], rr[4], n, win, exp, st["equity"], dd * 100))
    rows.sort(key=lambda r: -r[10])
    print(f"\n{'id':<5}{'status':<8}{'thr':<6}{'mkt':<6}{'leaves':<7}{'sl':<6}{'tp':<6}{'trades':<7}{'win%':<7}{'exp%':<8}{'equity':<9}{'dd%':<6}")
    for r in rows:
        print(f"{r[0]:<5}{r[1]:<8}{r[2]:<6.2f}{str(r[3]):<6}{r[4]:<7}{r[5]:<6.2f}{r[6]:<6.2f}{r[7]:<7}{r[8]:<7.1f}{r[9]:<8.3f}{r[10]:<9.2f}{r[11]:<6.1f}")


def evolve(variants):
    active = [v for v in variants if v["status"] == "active"]
    stats = {}
    for v in active:
        st = load_vstate(v["id"])
        tr = st["trades"]
        n = len(tr)
        exp = (sum(t["ret"] for t in tr) / n) if n else 0.0
        stats[v["id"]] = (n, exp, st["equity"])
    judged = [(vid, s) for vid, s in stats.items() if s[0] >= MIN_TRADES_TO_JUDGE]
    if not judged:
        return
    worst = min(judged, key=lambda kv: kv[1][2])
    best = max(judged, key=lambda kv: kv[1][2])
    changed = False
    if worst[1][1] < 0 and worst[1][2] < START_EQUITY * 0.98:
        for v in variants:
            if v["id"] == worst[0]:
                v["status"] = "retired"
        print(f"retired {worst[0]} (exp={worst[1][1]*100:+.3f}% equity={worst[1][2]:.2f})")
        changed = True
    if len([v for v in variants if v["status"] == "active"]) < MAX_ACTIVE:
        parent = next(v for v in variants if v["id"] == best[0])
        child = {k: parent.get(k) for k in ("threshold", "mkt", "leaves", "sl", "tp", "sides")}
        rng = random.Random(int(time.time()))
        knob = rng.choice(["threshold", "mkt", "leaves", "sl", "tp", "sides"])
        if knob == "threshold":
            child["threshold"] = round(min(0.75, max(0.45, child["threshold"] + rng.choice([-0.05, 0.05]))), 2)
        elif knob == "mkt":
            child["mkt"] = not child["mkt"]
        elif knob == "leaves":
            child["leaves"] = rng.choice([15, 31, 63])
        elif knob == "sl":
            child["sl"] = rng.choice([0.03, 0.04, 0.05])
        elif knob == "tp":
            child["tp"] = rng.choice([0.08, 0.10, 0.12])
        else:
            child["sides"] = rng.choice(["short", "long", "both"])
        new_id = f"v{len(variants)+1}"
        variants.append({"id": new_id, "status": "active", "born": str(pd.Timestamp.now(tz="UTC").floor("h")),
                         "gen": parent["gen"] + 1, "parent": parent["id"], "mutated": knob, **child})
        print(f"spawned {new_id} from {parent['id']} (mutated {knob}): {child}")
        changed = True
    if changed:
        save_variants(variants)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "cycle"
    if cmd == "init":
        init_variants()
    elif cmd == "expand":
        expand()
    elif cmd == "board":
        board()
    elif cmd == "cycle":
        cycle()
    else:
        print("usage: ml_lab.py [init|cycle|board]")
