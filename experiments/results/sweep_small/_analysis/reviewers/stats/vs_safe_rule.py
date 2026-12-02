import json, math
from pathlib import Path
import numpy as np
D = Path(__file__).resolve().parent
ck = json.loads((D / "ckpt_eval.json").read_text())
rules = json.loads((D / "rules_seeds.json").read_text())
cfgs = ("base", "energy", "home4", "shield2")
succ = lambda lst: np.array([o == "success" for o in lst], dtype=float)
R = {s: succ(rules[f"AskWhenClear+return/seed{s}"]["per_episode"]) for s in range(3)}
rng = np.random.default_rng(2)
for lab in ("final.pt", "best.pt"):
    M = {(c, s): succ(ck[f"10k_{c}_seed{s}/{lab}"]["per_episode"]) for c in cfgs for s in range(3)}
    diffs = [M[(c, s)].mean() - R[s].mean() for c in cfgs for s in range(3)]
    disc = [(M[(c, s)] != R[s]).mean() for c in cfgs for s in range(3)]
    bs = []
    for _ in range(20000):
        tot = []
        for s in range(3):
            idx = rng.integers(0, 100, 100)
            for j in rng.integers(0, 4, 4):
                tot.append(M[(cfgs[j], s)][idx].mean() - R[s][idx].mean())
        bs.append(np.mean(tot))
    bs = np.array(bs)
    print(f"{lab} - AskWhenClear+return: mean {np.mean(diffs):+.4f} 95% CI [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]; "
          f"runs above/below {sum(d > 0 for d in diffs)}/{sum(d < 0 for d in diffs)}; discordance {np.mean(disc):.3f}")
