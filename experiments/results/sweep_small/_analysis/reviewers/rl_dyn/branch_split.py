import json, sys
from collections import Counter
import numpy as np
for f in sys.argv[1:]:
    d = json.load(open(f))
    b = d["branch_rows"]
    print(f"== {d['run']} {d['ckpt']}: {len(b)} greedy RETURN_DOCK decisions on {d['episodes']} valid maps")
    for name, sel in (("spare <= 0.15 (shield zone)", [x for x in b if x["spare"] <= 0.15]),
                      ("spare  > 0.15 (early return)", [x for x in b if x["spare"] > 0.15])):
        if not sel:
            continue
        g1 = np.array([x["g_fol"] for x in sel]); g2 = np.array([x["g_fol_ret"] for x in sel])
        qf = np.array([x["q_fol"] for x in sel]); qr = np.array([x["q_ret"] for x in sel])
        se = lambda v: v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else float('nan')
        print(f"  {name}: n={len(sel)} spare med {np.median([x['spare'] for x in sel]):.3f} | net Q(FOLLOW) {qf.mean():.2f} Q(RETURN) {qr.mean():.2f} | "
              f"realised FOLLOW->greedy {g1.mean():.2f}+-{se(g1):.2f} {dict(Counter(x['outcome'] for x in sel))} | "
              f"FOLLOW->RETURN {g2.mean():.2f}+-{se(g2):.2f} {dict(Counter(x['outcome_fol_ret'] for x in sel))}")
