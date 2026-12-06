"""Selection, rule-buffer tuning and the one-time test spec for the measured-LLM runs on the medium and large battery
(4 Dec, written by Claude from real_llm_small/_analysis/select_real.py, with the same rules).

Plan: REPORT_NOTES.md, section 4, "The measured LLM numbers on the medium and large battery". Run from the repo root:
  python select_ml.py valid_spec <out.json>
  python select_ml.py pick <eval_valid.json> <out_test_spec.json> <folder for ckc_<battery>.txt>
"""
import json
import statistics as st
import sys
from pathlib import Path

F = Path("experiments/results/real_llm_ml")
A = F / "_analysis"
REAL = json.load(open(A / "sim_overrides.json", encoding="utf-8"))
EPISODES, SEEDS, BATTERIES = range(10500, 20001, 500), range(5), ("medium", "large")
BUFFERS = ("0", "2.5", "5", "10")
BASELINES = ("AlwaysAskWait", "PeriodicAsk3", "ConfidenceThreshold0.5", "HandTunedRule", "AlwaysAskDrive")


def ckpt(d, ep):
    p = d / "checkpoints" / f"episode_{ep:06d}.pt"
    return p if p.exists() else (d / "final.pt" if ep == 20000 else None)


if sys.argv[1] == "valid_spec":
    spec = []
    for b in BATTERIES:
        for s in SEEDS:
            d = F / f"{b}_real_seed{s}"
            assert (d / "final.pt").exists(), f"{d} has no final.pt: the run did not finish"
            for ep in EPISODES:
                p = ckpt(d, ep)
                assert p is not None, f"missing checkpoint {d} @ {ep}"
                spec.append({"label": f"{b}_real_seed{s}@{ep}", "ckpt": str(p), "battery": b, "sim": REAL})
        for rule in ("NeverAsk", "AskWhenClear"):
            spec.append({"label": f"{b}:{rule}", "ckpt": rule, "battery": b, "sim": REAL})
            spec += [{"label": f"{b}:{rule}+home{x}m", "ckpt": f"{rule}+home{x}m", "battery": b, "sim": REAL}
                     for x in BUFFERS]
    Path(sys.argv[2]).write_text(json.dumps(spec, indent=1), encoding="utf-8")
    print(len(spec), "entries")
    sys.exit()

assert sys.argv[1] == "pick", sys.argv
rows = {r["label"]: r for r in json.load(open(sys.argv[2], encoding="utf-8"))}
assert all(r["split"] == "valid" and r["first_map"] == 0 and r["n_maps"] == 300 and r["world"] == REAL
           for r in rows.values())
test, sel = [], {"runs": {}, "buffers": {}, "gazebo": {}, "convergence": {}}
for b in BATTERIES:
    last, prev, best_of = [], [], []
    for s in SEEDS:
        eps = {ep: rows[f"{b}_real_seed{s}@{ep}"] for ep in EPISODES}
        best = max(eps, key=lambda e: (eps[e]["success"], e))
        last.append(st.mean(eps[e]["success"] for e in eps if e >= 18500))
        prev.append(st.mean(eps[e]["success"] for e in eps if 16500 <= e <= 18000))
        sel["runs"][f"{b}_real_seed{s}"] = {"episode": best, "valid_success": eps[best]["success"],
                                            "ckpt": eps[best]["ckpt"]}
        best_of.append((eps[best]["success"], best, -s, eps[best]["ckpt"]))
        print(f"{b}_real_seed{s}  selected episode {best:5d}  shared-valid success {eps[best]['success']:.3f}")
        test.append({"label": f"{b}|real_seed{s}@sel", "ckpt": eps[best]["ckpt"], "battery": b, "sim": REAL})
    d = st.mean(last) - st.mean(prev)
    sel["convergence"][b] = {"last_2k": st.mean(last), "previous_2k": st.mean(prev), "change": d,
                             "converged": abs(d) <= 0.01 + 1e-9}
    print(f"{b}: convergence {st.mean(last):.3f} vs {st.mean(prev):.3f} -> {d:+.4f}")
    g = max(best_of)  # highest valid success; ties: the later checkpoint, then the lower seed
    rel = Path(g[3]).as_posix().split("experiments/results/")[1]
    sel["gazebo"][b] = {"ckpt": rel, "valid_success": g[0], "episode": g[1], "seed": -g[2]}
    Path(sys.argv[4], f"ckc_{b}.txt").write_text(rel + "\n", encoding="utf-8", newline="\n")
    print(f"{b}: network for Gazebo: {rel}")
    for rule in ("NeverAsk", "AskWhenClear"):
        c = [(rows[f"{b}:{rule}+home{x}m"]["success"], rows[f"{b}:{rule}+home{x}m"]["reward"], -float(x), x)
             for x in BUFFERS]
        succ, _, _, x = max(c)
        sel["buffers"][f"{b}:{rule}"] = {"buffer_m": x, "valid_success": succ,
                                         "plain_valid_success": rows[f"{b}:{rule}"]["success"]}
        print(f"  {rule:12s} best buffer {x} m (valid success {succ:.3f}, plain rule {rows[f'{b}:{rule}']['success']:.3f})")
        test.append({"label": f"{b}|{rule}", "ckpt": rule, "battery": b, "sim": REAL})
        test.append({"label": f"{b}|{rule}+home", "ckpt": f"{rule}+home{x}m", "battery": b, "sim": REAL})
    test.append({"label": f"{b}|AskWhenClear+ideal", "ckpt": "AskWhenClear+ideal", "battery": b, "sim": REAL})
    test += [{"label": f"{b}|{x}", "ckpt": f"baseline:{x}", "battery": b, "sim": REAL} for x in BASELINES]
Path(sys.argv[3]).write_text(json.dumps(test, indent=1), encoding="utf-8")
(A / "selection.json").write_text(json.dumps(sel, indent=1), encoding="utf-8")
print(len(test), "entries for the one-time test")
