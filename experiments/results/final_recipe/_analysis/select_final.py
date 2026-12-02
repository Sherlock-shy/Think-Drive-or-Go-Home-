"""Selection, rule-buffer tuning and the fresh-map spec for every battery size (plan: REPORT_NOTES.md, section 4,
"All battery sizes, the battery-blind ablation and 3 actions").

Run from the repo root:
  python select_final.py valid_spec <out.json>
      second-half checkpoints (10,500-20,000, every 500) of every run in final_recipe/, plus the rule variants
      for tuning the go-home buffer, all for the shared valid set (seed-0 valid maps 0-299)
  python select_final.py pick <eval_valid.json> <out_fresh_spec.json>
      per run: the checkpoint with the highest shared-valid success (ties: the later one); per battery size
      and rule: the go-home buffer with the highest valid success (ties: higher reward, then the smaller buffer);
      convergence per group; then the one-time fresh-map spec.
Small full = sweep_small/huber10_seed0-7; their selection is reused from sweep_small/_analysis/batch2 (same rule).
"""
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path("experiments/results")
F = ROOT / "final_recipe"
EPISODES = range(10500, 20001, 500)
SIZES = ("small", "medium", "large")
BUFFERS = ("0", "2.5", "5", "10")
BASELINES = ("AlwaysAskWait", "PeriodicAsk3", "ConfidenceThreshold0.5", "HandTunedRule", "AlwaysAskDrive")


def runs():
    for d in sorted(F.iterdir()):
        if d.is_dir() and not d.name.startswith("_") and (d / "final.pt").exists():
            yield d.name, d.name.split("_")[0], d


def ckpt(run_dir, ep):
    p = run_dir / "checkpoints" / f"episode_{ep:06d}.pt"
    return p if p.exists() else (run_dir / "final.pt" if ep == 20000 else None)


if sys.argv[1] == "valid_spec":
    spec = [{"label": f"{name}@{ep}", "ckpt": str(ckpt(d, ep)), "battery": size}
            for name, size, d in runs() for ep in EPISODES if ckpt(d, ep)]
    for size in SIZES:
        for rule in ("NeverAsk", "AskWhenClear"):
            spec.append({"label": f"{size}:{rule}", "ckpt": rule, "battery": size})
            spec += [{"label": f"{size}:{rule}+home{b}m", "ckpt": f"{rule}+home{b}m", "battery": size} for b in BUFFERS]
    Path(sys.argv[2]).write_text(json.dumps(spec, indent=1), encoding="utf-8")
    print(len(spec), "entries")
    sys.exit()

rows = json.load(open(sys.argv[2], encoding="utf-8"))
cv, rules = defaultdict(dict), {}
for r in rows:
    if "@" in r["label"]:
        name, ep = r["label"].split("@")
        cv[name][int(ep)] = r
    else:
        rules[r["label"]] = r
fresh, groups = [], defaultdict(lambda: ([], []))
for name in sorted(cv):
    eps, size = cv[name], name.split("_")[0]
    best = max(eps, key=lambda e: (eps[e]["success"], e))
    g = groups[name.rsplit("_seed", 1)[0]]
    g[0].append(st.mean(eps[e]["success"] for e in eps if e >= 18500))
    g[1].append(st.mean(eps[e]["success"] for e in eps if 16500 <= e <= 18000))
    print(f"{name:22s} selected episode {best:5d}  shared-valid success {eps[best]['success']:.3f}")
    fresh += [{"label": f"{name}@sel", "ckpt": eps[best]["ckpt"], "battery": size},
              {"label": f"{name}@final", "ckpt": str(F / name / "final.pt"), "battery": size}]
# small full: reuse the batch-2 selection (same rule, same shared valid set)
small_sel = json.load(open(ROOT / "sweep_small/_analysis/batch2/spec_fresh.json", encoding="utf-8"))
for s in small_sel:
    if s["label"].endswith("@sel"):
        seed = s["label"].split("_seed")[1].split("@")[0]
        fresh.append({"label": f"small_full_seed{seed}@sel", "ckpt": s["ckpt"], "battery": "small"})
print("\nconvergence (mean shared-valid success, last 2k vs previous 2k):")
for g, (last, prev) in sorted(groups.items()):
    d = st.mean(last) - st.mean(prev)
    print(f"  {g:14s} {st.mean(last):.3f} vs {st.mean(prev):.3f} -> {d:+.3f} {'(converged)' if abs(d) <= 0.01 else '(NOT converged by the 1-point rule)'}")
print("\ngo-home buffer per battery size (valid):")
for size in SIZES:
    for rule in ("NeverAsk", "AskWhenClear"):
        cands = [(rules[f"{size}:{rule}+home{b}m"]["success"], rules[f"{size}:{rule}+home{b}m"]["reward"], -float(b), b)
                 for b in BUFFERS]
        succ, rew, _, b = max(cands)
        plain = rules[f"{size}:{rule}"]["success"]
        print(f"  {size:6s} {rule:12s} best buffer {b} m (valid success {succ:.3f}, plain rule {plain:.3f})")
        if rule == "AskWhenClear":
            fresh.append({"label": f"{size}:AskWhenClear+home", "ckpt": f"AskWhenClear+home{b}m", "battery": size})
    fresh += [{"label": f"{size}:NeverAsk", "ckpt": "NeverAsk", "battery": size},
              {"label": f"{size}:AskWhenClear", "ckpt": "AskWhenClear", "battery": size},
              {"label": f"{size}:AskWhenClear+ideal", "ckpt": "AskWhenClear+ideal", "battery": size}]
    fresh += [{"label": f"{size}:{b}", "ckpt": f"baseline:{b}", "battery": size} for b in BASELINES]
Path(sys.argv[3]).write_text(json.dumps(fresh, indent=1), encoding="utf-8")
print(f"\n{len(fresh)} entries for the one-time fresh-map scoring")
