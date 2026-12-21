import sys

sys.path.insert(0, r"C:\ml-trading-work")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from cross_coin2 import SPLITS, TEST_COINS, TRAIN_COINS, build_panel  # noqa: E402
from ml_engine import pooled_sim  # noqa: E402

panel = build_panel(TRAIN_COINS + TEST_COINS)
now = pd.Timestamp.now(tz="UTC").floor("h")
recent = str(now - pd.DateOffset(months=12))

configs = {
    "CHAMPION": dict(thr=0.55, sl=0.05, tp=0.08),
    "v17": dict(thr=0.55, sl=0.05, tp=0.06),
}
print(f"最近 12 個月：{recent[:10]} → 現在（未見過的幣、多空、0.5%、3x、10 倉）")
for name, cfg in configs.items():
    r12 = pooled_sim(panel, recent, months=12, leverage=3.0, sides="both", max_pos=10,
                     thr=cfg["thr"], sl=cfg["sl"], tp=cfg["tp"])
    comps = []
    for sp in SPLITS:
        r = pooled_sim(panel, sp, leverage=3.0, sides="both", max_pos=10,
                       thr=cfg["thr"], sl=cfg["sl"], tp=cfg["tp"])
        if r:
            comps.append(r["comp%"])
    if r12:
        print(f"{name:<9} 最近一年: comp={r12['comp%']:+.1f}%  DD={r12['dd%']:.1f}%  交易={r12['n']}  勝率={r12['win']:.1f}%  |  3窗口平均={np.mean(comps):+.1f}%  最差={min(comps):+.1f}%")
