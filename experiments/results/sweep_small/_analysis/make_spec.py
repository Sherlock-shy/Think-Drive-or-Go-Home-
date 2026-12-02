"""Build an eval_ckpts.py spec: final, 10k and valid-selected checkpoints for each run.

python make_spec.py <out_spec.json> <run_name_prefix> ... [--rules]
For a run folder experiments/results/sweep_small/<name>_seed<k>:
  <name>_seed<k>@final  final.pt
  <name>_seed<k>@10k    checkpoints/episode_010000.pt (20k runs only)
  <name>_seed<k>@sel    the checkpoint with the best valid success in evals.csv (ties: higher valid
                        mean return, then the later episode); only episodes that have a checkpoint.
--rules adds NeverAsk and AskWhenClear.
"""
import csv
import json
import sys
from pathlib import Path

ROOT = Path("experiments/results/sweep_small")


def selected(run: Path):
    best = None
    for row in csv.DictReader(open(run / "evals.csv", encoding="utf-8")):
        if row["split"] != "valid":
            continue
        ep = int(row["episode"])
        ckpt = run / "checkpoints" / f"episode_{ep:06d}.pt"
        if not ckpt.exists():
            continue
        key = (float(row["success_rate"]), float(row["mean_return"]), ep)
        if best is None or key > best[0]:
            best = (key, ckpt)
    return best


args = sys.argv[1:]
out, rules = Path(args[0]), "--rules" in args
prefixes = [a for a in args[1:] if a != "--rules"]
spec = []
for prefix in prefixes:
    for run in sorted(ROOT.glob(f"{prefix}_seed*")):
        if not (run / "final.pt").exists():
            continue
        spec.append({"label": f"{run.name}@final", "ckpt": str(run / "final.pt")})
        ten_k = run / "checkpoints" / "episode_010000.pt"
        summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
        if summary.get("episodes", 0) > 10000 and ten_k.exists():
            spec.append({"label": f"{run.name}@10k", "ckpt": str(ten_k)})
        sel = selected(run)
        if sel:
            (succ, ret, ep), ckpt = sel
            spec.append({"label": f"{run.name}@sel", "ckpt": str(ckpt), "valid_success": succ, "episode": ep})
if rules:
    spec += [{"label": "NeverAsk", "ckpt": "NeverAsk"}, {"label": "AskWhenClear", "ckpt": "AskWhenClear"}]
out.write_text(json.dumps(spec, indent=1), encoding="utf-8")
print(f"{len(spec)} entries -> {out}")
for s in spec:
    extra = f"  (valid success {s['valid_success']:.3f} at episode {s['episode']})" if "episode" in s else ""
    print(f"  {s['label']}{extra}")
