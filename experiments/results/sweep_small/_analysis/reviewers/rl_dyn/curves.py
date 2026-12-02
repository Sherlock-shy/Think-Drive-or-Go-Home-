"""Learning curves from episodes.csv / evals.csv of the sweep runs (read-only)."""
import csv, json, sys
from pathlib import Path
import numpy as np

ROOT = Path("F:/BHAMUNI/Intelligence robotics/experiments/results")
runs = sorted((ROOT / "sweep_small").glob("[0-9]*k_*_seed*")) + [ROOT / "dqn_tdgh_4a_small_seed0_20261126-155142"]
CAP = 1.1
out = {}
for run in runs:
    eps = list(csv.DictReader(open(run / "episodes.csv", encoding="utf-8")))
    n = len(eps)
    outc = np.array([e["outcome"] for e in eps])
    ewh = np.array([float(e["energy_wh"]) for e in eps])
    length = np.array([int(e["length"]) for e in eps])
    epsv = np.array([float(e["epsilon"]) for e in eps])
    steps = np.array([int(e["steps"]) for e in eps])
    loss = np.array([float(e["mean_loss"]) if e["mean_loss"] not in ("", None) else np.nan for e in eps])
    calls = np.array([int(e["llm_calls"]) for e in eps])
    ep_eps_end = int(np.argmax(epsv <= 0.0500001)) if (epsv <= 0.0500001).any() else None
    blocks = []
    B = 1000
    for s in range(0, n, B):
        sl = slice(s, min(n, s + B))
        o = outc[sl]
        home = o == "home_no_object"
        spare = CAP - ewh[sl][home]
        blocks.append(dict(
            start=s, succ=float((o == "success").mean()), home=float(home.mean()),
            shield=float((o == "shield").mean()), dead=float((o == "battery_dead").mean()),
            spare_med=float(np.median(spare)) if len(spare) else None,
            spare_p25=float(np.percentile(spare, 25)) if len(spare) else None,
            spare_lt_030=float(((spare > 0.0) & (spare < 0.30)).mean()) if len(spare) else None,
            len=float(length[sl].mean()), calls=float(calls[sl].mean()),
            loss=float(np.nanmean(loss[sl])) if np.isfinite(loss[sl]).any() else None,
            eps=float(epsv[sl][-1])))
    ev = list(csv.DictReader(open(run / "evals.csv", encoding="utf-8")))
    valid = [(int(e["episode"]), float(e["success_rate"]), float(e["mean_return"]),
              int(e["n_home_no_object"]), int(e["n_shield"])) for e in ev if e["split"] == "valid"]
    test = [e for e in ev if e["split"] == "test"]
    out[run.name] = dict(n=n, steps=int(steps[-1]), ep_eps_end=ep_eps_end, blocks=blocks, valid=valid,
                         test_succ=float(test[0]["success_rate"]) if test else None)

for name, r in out.items():
    print(f"== {name}: {r['n']} episodes, {r['steps']} steps ({r['steps']/r['n']:.1f}/ep), eps hits 0.05 at episode {r['ep_eps_end']}")
    for b in r["blocks"]:
        print(f"   ep {b['start']:5d}+ succ {b['succ']:.3f} home {b['home']:.3f} shield {b['shield']:.3f} dead {b['dead']:.3f} | "
              f"spare@home med {b['spare_med']:.3f} p25 {b['spare_p25']:.3f} | len {b['len']:.1f} calls {b['calls']:.2f} "
              f"loss {b['loss'] if b['loss'] is None else round(b['loss'],3)} eps {b['eps']:.3f}")
    v = np.array([x[1] for x in r["valid"]])
    print(f"   valid success: first {v[:4]}, last 8 {v[-8:]}, max {v.max():.2f} at ep {r['valid'][int(v.argmax())][0]}")
    if len(v) >= 16:
        last = v[len(v)//2:]
        d = np.diff(last)
        print(f"   valid 2nd half: mean {last.mean():.3f} sd {last.std(ddof=1):.3f} | sd of consecutive diffs {d.std(ddof=1):.3f} | test {r['test_succ']}")
json.dump(out, open(Path(sys.argv[0]).with_name("curves.json"), "w"), indent=1)
