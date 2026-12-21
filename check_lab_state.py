import json

for vid in ("v15", "v16", "v19", "v20"):
    try:
        st = json.load(open(rf"C:\ml-trading-work\ml_lab\state_{vid}.json", encoding="utf-8"))
    except FileNotFoundError:
        print(vid, "no state file")
        continue
    tr = st["trades"]
    n = len(tr)
    win = sum(1 for t in tr if t["pnl"] > 0) / n * 100 if n else 0
    exp = sum(t["ret"] for t in tr) / n * 100 if n else 0
    print(vid, f"equity={st['equity']:.2f}", f"trades={n}", f"win={win:.1f}%", f"exp={exp:+.3f}%",
          "last_closed=", tr[-1]["closed"] if tr else "-")
