"""ml_live.py - 紙上交易（paper）引擎：per-coin 模型 + 資金層。

用法：
  python ml_live.py once        跑一輪（抓資料、訓練或載入模型、更新紙上帳戶）
  python ml_live.py state       顯示目前狀態

架構（與 ml_engine.py 實驗一致）：
- 幣種池：UNIVERSE（23 幣，可改）
- 每幣一個 LightGBM 模型，用該幣自己的歷史訓練（每日重訓一次，模型存檔）
- 做空條件：p_down >= 0.55 且 close < 200h EMA
- 出場：停損 +4%、停利 -10%、p_down < 0.4、最長 72 小時
- 資金層：風險 0.5% 權益 × 回撤分級（1.0/0.5/0.25/0），2x 槓桿，單筆保證金上限 25% 權益
"""

import json
import os
import sys
import time
import urllib.request

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE = r"C:\ml-trading-work\ml_live"
CACHE = os.path.join(BASE, "cache")
MODELS = os.path.join(BASE, "models")
STATE = os.path.join(BASE, "state.json")
UNIVERSE = [
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT", "DOGEUSDT", "ADAUSDT", "LINKUSDT",
    "AVAXUSDT", "LTCUSDT", "AAVEUSDT", "DOTUSDT", "ATOMUSDT", "NEARUSDT", "ARBUSDT", "SUIUSDT",
    "APTUSDT", "SEIUSDT", "INJUSDT", "OPUSDT", "FILUSDT", "TIAUSDT", "WLDUSDT",
]
HISTORY_HOURS = 20000
LABEL_H = 72
THR_ENTRY = 0.55
THR_EXIT = 0.40
STOP = 0.05
TAKE = 0.08
FEE = 0.0005
START_EQUITY = 1000.0

ABS_F = ["rsi", "mfi", "roc10", "adx", "atr_pct", "ema_fast", "ema_slow", "vol_rel",
         "ret1", "ret4", "ret24", "ret72", "vol24", "vol72", "dist_hi168", "dist_lo168", "body"]


def ensure_dirs():
    for d in (BASE, CACHE, MODELS):
        os.makedirs(d, exist_ok=True)


def fetch_klines(symbol: str) -> pd.DataFrame:
    """Binance 公開 K 線（免金鑰），增量寫入快取 feather：只抓缺少的最新段落。"""
    path = os.path.join(CACHE, f"{symbol}-1h.feather")
    old = None
    if os.path.exists(path):
        old = pd.read_feather(path)
    url = "https://api.binance.com/api/v3/klines"
    rows = []
    start_time = None
    if old is not None and len(old):
        start_time = int(old["date"].max().timestamp() * 1000) + 1
    else:
        start_time = int((pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=HISTORY_HOURS)).timestamp() * 1000)
    while True:
        q = f"{url}?symbol={symbol}&interval=1h&limit=1000&startTime={start_time}"
        batch = None
        for attempt in range(3):
            try:
                with urllib.request.urlopen(q, timeout=60) as r:
                    batch = json.loads(r.read().decode())
                break
            except Exception:
                time.sleep(2 * (attempt + 1))
        if batch is None:
            raise TimeoutError(f"{symbol} klines fetch failed after retries")
        if not batch:
            break
        rows += batch
        start_time = batch[-1][0] + 1
        if len(batch) < 1000:
            break
        time.sleep(0.15)
    df = pd.DataFrame(rows, columns=["t", "open", "high", "low", "close", "volume", "ct", "qv", "n", "tb", "tq", "ig"])
    df["date"] = pd.to_datetime(df["t"], unit="ms", utc=True)
    for c in ("open", "high", "low", "close", "volume"):
        df[c] = df[c].astype(float)
    df = df[["date", "open", "high", "low", "close", "volume"]].drop_duplicates("date").sort_values("date")
    if old is not None and len(old):
        df = pd.concat([old, df]).drop_duplicates("date").sort_values("date").reset_index(drop=True)
        df = df[df["date"] > df["date"].max() - pd.Timedelta(hours=HISTORY_HOURS)]
    df.reset_index(drop=True).to_feather(path)
    return df.reset_index(drop=True)


def features(df: pd.DataFrame) -> pd.DataFrame:
    c, v = df["close"], df["volume"]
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
    out["adx"] = ((up_m - dn_m).abs() / (up_m + dn_m + 1e-12) * 100).rolling(14).mean()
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


def model_path(symbol):
    return os.path.join(MODELS, f"{symbol}.pkl")


def train_or_load(symbol, df):
    import pickle
    from lightgbm import LGBMClassifier

    path = model_path(symbol)
    if os.path.exists(path) and time.time() - os.path.getmtime(path) < 86400:
        with open(path, "rb") as f:
            return pickle.load(f)
    feat = features(df)
    feat["fwd"] = df["close"].shift(-LABEL_H) / df["close"] - 1
    feat["label"] = np.where(feat["fwd"] > 0.008, "up", np.where(feat["fwd"] < -0.008, "down", "neutral"))
    tr = feat.dropna(subset=ABS_F + ["label"])
    if len(tr) < 1500:
        return None
    m = LGBMClassifier(
        objective="multiclass", num_class=3, n_estimators=300, learning_rate=0.05,
        num_leaves=31, min_child_samples=50, subsample=0.8, colsample_bytree=0.8, random_state=7, verbose=-1,
    )
    m.fit(tr[ABS_F], tr["label"])
    with open(path, "wb") as f:
        pickle.dump(m, f)
    return m


def load_state():
    if os.path.exists(STATE):
        with open(STATE, encoding="utf-8") as f:
            return json.load(f)
    return {"equity": START_EQUITY, "peak": START_EQUITY, "positions": {}, "trades": [],
            "last_run": None, "history": []}


def save_state(st):
    with open(STATE, "w", encoding="utf-8") as f:
        json.dump(st, f, ensure_ascii=False, indent=1)


def tier_mult(st):
    dd = (st["peak"] - st["equity"]) / st["peak"] if st["peak"] > 0 else 0.0
    mult = 1.0
    for limit, m in ((0.05, 0.5), (0.10, 0.25), (0.20, 0.0)):
        if dd >= limit:
            mult = m
    return dd, mult


def run_once():
    ensure_dirs()
    st = load_state()
    dd, mult = tier_mult(st)
    now = pd.Timestamp.now(tz="UTC").floor("h")
    print(f"[{now}] equity={st['equity']:.2f} peak={st['peak']:.2f} dd={dd*100:.1f}% tier={mult} open={len(st['positions'])}")
    events = []
    for symbol in UNIVERSE:
        try:
            df = fetch_klines(symbol)
        except Exception as e:
            print(f"{symbol}: fetch ERR {type(e).__name__} {str(e)[:80]}")
            continue
        df = df[df["date"] < now].reset_index(drop=True)  # 只用已收盤 K 線
        if len(df) < 3000:
            print(f"{symbol}: history short {len(df)}")
            continue
        m = train_or_load(symbol, df)
        if m is None:
            continue
        feat = features(df)
        last = feat.iloc[[-1]].dropna(subset=ABS_F)
        if len(last) == 0:
            continue
        cls = list(m.classes_)
        p = m.predict_proba(last[ABS_F])[0]
        p_down = float(p[cls.index("down")]) if "down" in cls else 0.0
        p_up = float(p[cls.index("up")]) if "up" in cls else 0.0
        close = float(df["close"].iloc[-1])
        ema200 = float(df["close"].ewm(span=200, adjust=False).mean().iloc[-1])
        hi = float(df["high"].iloc[-1])
        lo = float(df["low"].iloc[-1])
        pos = st["positions"].get(symbol)
        if pos:
            side = pos.get("side", "short")
            if side == "short":
                stop = pos["entry"] * (1 + STOP)
                take = pos["entry"] * (1 - TAKE)
            else:
                stop = pos["entry"] * (1 - STOP)
                take = pos["entry"] * (1 + TAKE)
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
                st["trades"].append({"symbol": symbol, "side": side, "entry": pos["entry"], "exit": exit_price,
                                     "ret": ret, "pnl": pnl, "reason": reason, "closed": str(now)})
                events.append(f"CLOSE {symbol} {side} {reason} ret={ret*100:+.2f}% pnl={pnl:+.2f}")
                del st["positions"][symbol]
        else:
            used_margin = sum(p["notional"] / 2.0 for p in st["positions"].values())
            side = None
            if p_down >= THR_ENTRY and close < ema200:
                side = "short"
            elif p_up >= THR_ENTRY and close > ema200:
                side = "long"
            if side and mult > 0 and len(st["positions"]) < 10:
                risk = st["equity"] * 0.005 * mult
                margin = min(risk / STOP, st["equity"] * 0.25)
                if used_margin + margin <= st["equity"] * 0.75:
                    notional = margin * 3.0
                    if notional > 1.0:
                        st["positions"][symbol] = {"entry": close, "notional": notional, "side": side,
                                                   "p_down": p_down, "p_up": p_up, "opened": str(now)}
                        events.append(f"OPEN  {symbol} {side} @{close:.4f} notional={notional:.1f} p_down={p_down:.3f} p_up={p_up:.3f}")
    st["last_run"] = str(now)
    st["history"].append({"t": str(now), "equity": st["equity"], "open": len(st["positions"])})
    st["history"] = st["history"][-500:]
    save_state(st)
    with open(os.path.join(BASE, "round.log"), "a", encoding="utf-8") as f:
        f.write(f"[{now}] equity={st['equity']:.2f} open={len(st['positions'])} events={events}\n")
    for e in events:
        print(e)
    if not events:
        print("no events this round")
    print(f"done: equity={st['equity']:.2f} trades={len(st['trades'])}")


def show_state():
    st = load_state()
    dd, mult = tier_mult(st)
    print(f"equity={st['equity']:.2f} peak={st['peak']:.2f} dd={dd*100:.1f}% tier={mult}")
    print(f"open positions: {json.dumps(st['positions'], ensure_ascii=False)[:800]}")
    trades = st["trades"]
    print(f"closed trades: {len(trades)}")
    if trades:
        wins = [t for t in trades if t["pnl"] > 0]
        print(f"win rate {len(wins)/len(trades)*100:.1f}% total pnl {sum(t['pnl'] for t in trades):+.2f}")
        for t in trades[-5:]:
            print(" ", t["symbol"], t["reason"], f"{t['ret']*100:+.2f}%", f"{t['pnl']:+.2f}", t["closed"])


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "once"
    if cmd == "once":
        run_once()
    elif cmd == "state":
        show_state()
    else:
        print("usage: ml_live.py [once|state]")
