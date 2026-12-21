"""ml_evolve_bt.py - 回測驅動的大規模進化：每輪 120 個變異，只有 top 3 晉級。

流程：
1. 對所有現役變體回測（防作弊協定：訓練只看切點前、測試幣未見過、3 個時間窗口）
2. 低於 20% 的退役；找出當前最強（含 CHAMPION）
3. 以最強為中心隨機變異 120 個候選（擴張參數空間：特徵組 4 × 門檻 6 × 停損 4 × 停利 5 × 方向 3 × 倉位 3 × 出場機率 3）
4. 候選全部回測；平均超過最強 5 個百分點以上、且最差窗口為正者，取 top 3 晉級實跑比賽
   （只有 abs/g 特徵組的贏家能晉級：實驗室目前只支援這兩組）

用法：python ml_evolve_bt.py
"""

import random
import sys

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from cross_coin2 import ABS_F, CS_F, CS_F2, G_F, SPLITS, TEST_COINS, TRAIN_COINS  # noqa: E402
from ml_engine import build_panel, pooled_sim  # noqa: E402
from ml_lab import load_variants, save_variants  # noqa: E402

FEATSETS = {"abs": ABS_F, "cs": CS_F, "cs2": CS_F2, "g": G_F}
CHAMPION = {"threshold": 0.55, "fset": "abs", "sl": 0.05, "tp": 0.08, "sides": "both", "max_pos": 10, "exit_prob": 0.40}
N_CANDIDATES = 120
MAX_PROMOTE = 3
PROMOTE_MARGIN = 5.0
RETIRE_BELOW = 20.0
GRID = {
    "threshold": [0.45, 0.50, 0.55, 0.60, 0.65, 0.70],
    "fset": ["abs", "cs", "cs2", "g"],
    "sl": [0.03, 0.04, 0.05, 0.055, 0.06],
    "tp": [0.04, 0.05, 0.06, 0.08, 0.10, 0.12, 0.14],
    "sides": ["short", "long", "both"],
    "max_pos": [5, 10, 14],
    "exit_prob": [0.30, 0.40, 0.50],
}


def score(panel, cfg):
    comps = []
    for split_str in SPLITS:
        r = pooled_sim(
            panel, split_str, thr=cfg["threshold"], sl=cfg["sl"], tp=cfg["tp"],
            leverage=3.0, sides=cfg["sides"], max_pos=cfg["max_pos"],
            exit_prob=cfg["exit_prob"], fcols=FEATSETS[cfg["fset"]],
        )
        if r:
            comps.append(r["comp%"])
    if not comps:
        return None
    avg = float(np.mean(comps))
    return {"avg": avg, "worst": float(min(comps)), "monthly": ((1 + avg / 100) ** (1 / 6) - 1) * 100}


def cfg_key(cfg):
    return (cfg["threshold"], cfg["fset"], cfg["sl"], cfg["tp"], cfg["sides"], cfg["max_pos"], cfg["exit_prob"])


def main():
    print("building panel ...")
    panel = build_panel(TRAIN_COINS + TEST_COINS)
    rng = random.Random(int(pd.Timestamp.now().timestamp()))

    base = score(panel, CHAMPION)
    print(f"CHAMPION: 平均 {base['avg']:+.1f}%（月化 {base['monthly']:.1f}%、最差 {base['worst']:+.1f}%）")

    vs = load_variants()
    seen = {cfg_key(CHAMPION)}
    best_cfg, best = CHAMPION, base
    retired = 0
    for v in vs:
        if v["status"] != "active":
            continue
        cfg = {"threshold": v["threshold"], "fset": "g" if v.get("mkt") else "abs",
               "sl": v.get("sl", 0.04), "tp": v.get("tp", 0.10),
               "sides": v.get("sides", "short"), "max_pos": 10, "exit_prob": 0.40}
        seen.add(cfg_key(cfg))
        r = score(panel, cfg)
        if not r:
            continue
        keep = r["avg"] >= RETIRE_BELOW
        if not keep:
            v["status"] = "retired"
            retired += 1
        elif r["avg"] > best["avg"]:
            best_cfg, best = cfg, r
        print(f"  {v['id']:<5} avg={r['avg']:+8.1f}%  worst={r['worst']:+8.1f}%  {'保留' if keep else '退役'}")
    print(f"當前最強: {best_cfg} 平均 {best['avg']:+.1f}%")

    cands = []
    tries = 0
    while len(cands) < N_CANDIDATES and tries < N_CANDIDATES * 30:
        tries += 1
        cfg = {k: rng.choice(v) for k, v in GRID.items()}
        k = cfg_key(cfg)
        if k in seen:
            continue
        seen.add(k)
        cands.append(cfg)

    winners = []
    print(f"\n回測 {len(cands)} 個候選 ...")
    for cfg in cands:
        r = score(panel, cfg)
        if not r:
            continue
        if r["avg"] > best["avg"] + PROMOTE_MARGIN and r["worst"] > 0:
            winners.append((cfg, r))
    winners.sort(key=lambda w: -w[1]["avg"])
    print(f"\n超越當前最強 {PROMOTE_MARGIN:.0f} 個百分點以上的候選: {len(winners)} 個")
    for cfg, r in winners[:10]:
        print(f"  thr={cfg['threshold']} fset={cfg['fset']} sl={cfg['sl']} tp={cfg['tp']} sides={cfg['sides']} mp={cfg['max_pos']} xp={cfg['exit_prob']} -> 平均 {r['avg']:+.1f}% 月化 {r['monthly']:.1f}% 最差 {r['worst']:+.1f}%")

    promotable = [(cfg, r) for cfg, r in winners if cfg["fset"] in ("abs", "g")]
    skipped = len(winners) - len(promotable)
    if skipped:
        print(f"（{skipped} 個 cs/cs2 特徵組贏家無法晉級：實驗室目前只支援 abs/g，需升級實驗室才能實跑）")
    ts = str(pd.Timestamp.now(tz="UTC").floor("h"))
    next_num = max((int(v["id"][1:]) for v in vs if v["id"][1:].isdigit()), default=0) + 1
    added = 0
    for cfg, r in promotable[:MAX_PROMOTE]:
        vs.append({"id": f"v{next_num}", "status": "active", "born": ts, "gen": 1, "source": "bt-evolved",
                   "threshold": cfg["threshold"], "mkt": cfg["fset"] == "g", "leaves": 31, "sl": cfg["sl"],
                   "tp": cfg["tp"], "sides": cfg["sides"]})
        print(f"晉級 v{next_num}（回測 {r['avg']:+.1f}%）")
        next_num += 1
        added += 1
    save_variants(vs)
    print(f"\n完成：退役 {retired}、晉級 {added}；現役 {len([v for v in vs if v['status'] == 'active'])} 個")


if __name__ == "__main__":
    main()
