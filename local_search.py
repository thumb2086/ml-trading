"""v17 鄰域聚焦搜尋：確認 +513% 是高原還是尖峰。"""

import sys

sys.path.insert(0, r"C:\ml-trading-work")

import numpy as np  # noqa: E402

from cross_coin2 import ABS_F, SPLITS, TEST_COINS, TRAIN_COINS, build_panel  # noqa: E402
from ml_engine import pooled_sim  # noqa: E402

panel = build_panel(TRAIN_COINS + TEST_COINS)
results = []
for thr in (0.50, 0.55, 0.60):
    for sl in (0.045, 0.05, 0.055):
        for tp in (0.04, 0.05, 0.06, 0.07):
            for mp in (10, 14):
                for xp in (0.30, 0.40):
                    comps = []
                    for sp in SPLITS:
                        r = pooled_sim(panel, sp, thr=thr, sl=sl, tp=tp, leverage=3.0, sides="both",
                                       max_pos=mp, exit_prob=xp, fcols=ABS_F)
                        if r:
                            comps.append(r["comp%"])
                    if comps:
                        results.append((float(np.mean(comps)), float(min(comps)), thr, sl, tp, mp, xp))
results.sort(reverse=True)
print(f"combos tested: {len(results)}")
for r in results[:15]:
    print(f"avg={r[0]:+.1f}% worst={r[1]:+.1f}% thr={r[2]} sl={r[3]} tp={r[4]} mp={r[5]} xp={r[6]}")
