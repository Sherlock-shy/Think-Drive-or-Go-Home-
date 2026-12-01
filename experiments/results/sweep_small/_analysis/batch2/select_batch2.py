"""Batch-2 checkpoint selection on the shared valid set, the convergence check, and the fresh-map spec.

Run from the repo root:
  python select_batch2.py spec <out_spec.json>             second-half checkpoints (10,500-20,000, every 500)
                                                          of huber10 seeds 0-7, for the shared valid scoring
  python select_batch2.py pick <eval_valid.json> <out_fresh_spec.json>
      per seed: the checkpoint with the highest shared-valid success (ties: the later one); convergence =
      mean shared-valid success of the last 2k episodes' checkpoints (18,500-20,000) vs the previous 2k
      (16,500-18,000); then writes the fresh-map spec: @sel, @final, @best per seed, the rules and the
      old reference.
"""
import json
import statistics as st
import sys
from pathlib import Path

R = Path("experiments/results/sweep_small")
SEEDS = range(8)
EPISODES = range(10500, 20001, 500)


def ckpt_path(seed, ep):
    run = R / f"huber10_seed{seed}"
    p = run / "checkpoints" / f"episode_{ep:06d}.pt"
    return p if p.exists() else (run / "final.pt" if ep == 20000 else None)


if sys.argv[1] == "spec":
    spec = [{"label": f"huber10_seed{s}@{ep}", "ckpt": str(ckpt_path(s, ep))}
            for s in SEEDS for ep in EPISODES if ckpt_path(s, ep)]
    Path(sys.argv[2]).write_text(json.dumps(spec, indent=1), encoding="utf-8")
    print(len(spec), "checkpoints")
else:
    rows = json.load(open(sys.argv[2], encoding="utf-8"))
    cv = {}
    for r in rows:
        run, ep = r["label"].split("@")
        cv.setdefault(int(run.rsplit("_seed", 1)[1]), {})[int(ep)] = r
    fresh, last, prev = [], [], []
    for s in sorted(cv):
        eps = cv[s]
        best = max(eps, key=lambda e: (eps[e]["success"], e))
        last.append(st.mean(eps[e]["success"] for e in eps if e >= 18500))
        prev.append(st.mean(eps[e]["success"] for e in eps if 16500 <= e <= 18000))
        print(f"seed {s}: selected episode {best:5d}, shared-valid success {eps[best]['success']:.3f}")
        run = R / f"huber10_seed{s}"
        fresh += [{"label": f"huber10_seed{s}@sel", "ckpt": eps[best]["ckpt"]},
                  {"label": f"huber10_seed{s}@final", "ckpt": str(run / "final.pt")},
                  {"label": f"huber10_seed{s}@best", "ckpt": str(run / "best.pt")}]
    diff = st.mean(last) - st.mean(prev)
    print(f"convergence: last 2k mean {st.mean(last):.3f} vs previous 2k {st.mean(prev):.3f} -> {diff:+.3f} "
          f"({'converged' if abs(diff) <= 0.01 else 'NOT converged by the 1-point rule'})")
    fresh += [{"label": n, "ckpt": n} for n in ("NeverAsk", "AskWhenClear", "AskWhenClear+home0m", "AskWhenClear+ideal")]
    fresh += [{"label": f"baseline:{n}", "ckpt": f"baseline:{n}"} for n in
              ("AlwaysAskWait", "PeriodicAsk3", "ConfidenceThreshold0.5", "HandTunedRule", "AlwaysAskDrive")]
    fresh += [{"label": f"10k_energy_seed{s}@final", "ckpt": str(R / f"10k_energy_seed{s}" / "final.pt")} for s in range(3)]
    Path(sys.argv[3]).write_text(json.dumps(fresh, indent=1), encoding="utf-8")
    print(len(fresh), "entries for the one-time fresh-map scoring")
