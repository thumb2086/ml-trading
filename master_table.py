import glob
import json
import os
import zipfile

import pandas as pd

RES = r"C:\ml-trading-work\freqtrade\user_data\backtest_results"
rows = []
for z in sorted(glob.glob(os.path.join(RES, "backtest-result-*.zip")), key=os.path.getmtime):
    try:
        with zipfile.ZipFile(z) as zf:
            name = [n for n in zf.namelist() if n.endswith(".json") and "config" not in n][0]
            d = json.loads(zf.read(name).decode("utf-8"))
    except Exception as e:
        print(f"{os.path.basename(z)}: ERR {type(e).__name__} {str(e)[:100]}")
        continue
    meta = {}
    mp = z.replace(".zip", ".meta.json")
    if os.path.exists(mp):
        try:
            meta_all = json.load(open(mp, encoding="utf-8"))
            meta = next(iter(meta_all.values()))
        except Exception:
            meta = {}
    rng = ""
    if meta.get("backtest_start_ts"):
        rng = (pd.to_datetime(meta["backtest_start_ts"], unit="s").strftime("%y%m%d") + "~"
               + pd.to_datetime(meta.get("backtest_end_ts", 0), unit="s").strftime("%y%m%d"))
    for item in d.get("strategy_comparison", []):
        rows.append({
            "strategy": item.get("key"),
            "tf": meta.get("timeframe", ""),
            "range": rng,
            "trades": item.get("trades"),
            "profit%": round(float(item.get("profit_total", 0)) * 100, 2),
            "win%": round(float(item.get("winrate", 0) or 0) * 100, 1),
            "maxDD%": round(float(item.get("max_drawdown_account", 0) or 0) * 100, 1),
            "sharpe": round(float(item.get("sharpe") or 0), 2),
            "file": os.path.basename(z)[15:34],
        })
df = pd.DataFrame(rows)
if len(df):
    df = df.sort_values(["strategy", "profit%"], ascending=[True, False]).drop_duplicates(subset=["strategy", "range"], keep="first")
    df = df.sort_values("profit%", ascending=False)
    print(df.to_string(index=False))
else:
    print("no results found")
