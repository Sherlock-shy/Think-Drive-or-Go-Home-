"""Selection, rule-buffer tuning and the one-time fresh-map spec for the measured-LLM small-battery runs
(plan: REPORT_NOTES.md, section 4, "The measured LLM numbers on the small battery"). Same rules as
final_recipe/_analysis/select_final.py, in the measured world.

Run from the repo root:
  python select_real.py valid_spec <out.json>
      second-half checkpoints (10,500-20,000, every 500) of the 8 runs real_llm_small/small_real_seed0-7, plus the
      rule variants for tuning the go-home buffer, all in the measured world (sim_overrides.json), for the shared
      valid set (seed-0 valid maps 0-299)
  python select_real.py pick <eval_valid.json> <out_fresh_spec.json>
      per run: the checkpoint with the highest shared-valid success (ties: the later one); per rule: the go-home
      buffer with the highest valid success (ties: higher reward, then the smaller buffer); convergence of the
      group; then the one-time fresh-map spec for both worlds. Also writes selection.json next to the spec.

Fresh-spec labels: "<world>|<group>_seed<k>@<sel|final>" for networks and "<world>|<rule>" for rules, where world is
"real" (the measured LLM) or "ph" (the placeholder LLM, the default world), and group is "real" (trained in the
measured world) or "ph" (the main result's placeholder-trained small networks, sweep_small/huber10_seed0-7).
Two rule rows were added before the fresh scoring, after the review: "acc|AskWhenClear" (only acc_clear measured)
and "cost|AskWhenClear" (only the four cost and latency settings measured).
"""
import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path("experiments/results")
F = ROOT / "real_llm_small"
A = F / "_analysis"
REAL = json.load(open(A / "sim_overrides.json", encoding="utf-8"))
EPISODES = range(10500, 20001, 500)
SEEDS = range(8)
BUFFERS = ("0", "2.5", "5", "10")
BASELINES = ("AlwaysAskWait", "PeriodicAsk3", "ConfidenceThreshold0.5", "HandTunedRule", "AlwaysAskDrive")
assert set(REAL) == {"llm_latency_base_s", "llm_latency_per_frontier_s", "llm_latency_jitter", "llm_call_wh",
                     "acc_clear"}, REAL


def ckpt(run_dir, ep):
    p = run_dir / "checkpoints" / f"episode_{ep:06d}.pt"
    return p if p.exists() else (run_dir / "final.pt" if ep == 20000 else None)


def best_buffer(rows, prefix):
    """(buffer, success, reward) with the highest valid success; ties: higher reward, then the smaller buffer."""
    cands = [(rows[f"{prefix}+home{b}m"]["success"], rows[f"{prefix}+home{b}m"]["reward"], -float(b), b)
             for b in BUFFERS]
    succ, rew, _, b = max(cands)
    return b, succ, rew


if sys.argv[1] == "valid_spec":
    spec = []
    for s in SEEDS:
        d = F / f"small_real_seed{s}"
        assert (d / "final.pt").exists(), f"{d} has no final.pt: the run did not finish"
        for ep in EPISODES:
            p = ckpt(d, ep)
            assert p is not None, f"missing checkpoint {d} @ {ep}"
            spec.append({"label": f"small_real_seed{s}@{ep}", "ckpt": str(p), "battery": "small", "sim": REAL})
    for rule in ("NeverAsk", "AskWhenClear"):
        spec.append({"label": f"real:{rule}", "ckpt": rule, "battery": "small", "sim": REAL})
        spec += [{"label": f"real:{rule}+home{b}m", "ckpt": f"{rule}+home{b}m", "battery": "small", "sim": REAL}
                 for b in BUFFERS]
    Path(sys.argv[2]).write_text(json.dumps(spec, indent=1), encoding="utf-8")
    print(len(spec), "entries")
    sys.exit()

assert sys.argv[1] == "pick", sys.argv
rows = json.load(open(sys.argv[2], encoding="utf-8"))
assert all(r["split"] == "valid" and r["first_map"] == 0 and r["n_maps"] == 300 for r in rows)
assert all(r["world"] == REAL for r in rows), "every valid entry must be scored in the measured world"
cv, rules = {s: {} for s in SEEDS}, {}
for r in rows:
    if "@" in r["label"]:
        name, ep = r["label"].split("@")
        cv[int(name.rsplit("_seed", 1)[1])][int(ep)] = r
    else:
        rules[r["label"]] = r
fresh, sel = [], {"runs": {}, "buffers": {}}
last, prev = [], []
for s in SEEDS:
    eps = cv[s]
    assert sorted(eps) == list(EPISODES), (s, sorted(eps))
    best = max(eps, key=lambda e: (eps[e]["success"], e))
    last.append(st.mean(eps[e]["success"] for e in eps if e >= 18500))
    prev.append(st.mean(eps[e]["success"] for e in eps if 16500 <= e <= 18000))
    sel["runs"][f"small_real_seed{s}"] = {"episode": best, "valid_success": eps[best]["success"],
                                          "ckpt": eps[best]["ckpt"]}
    print(f"small_real_seed{s}  selected episode {best:5d}  shared-valid success {eps[best]['success']:.3f}")
    fresh += [{"label": f"real|real_seed{s}@sel", "ckpt": eps[best]["ckpt"], "battery": "small", "sim": REAL},
              {"label": f"real|real_seed{s}@final", "ckpt": str(F / f"small_real_seed{s}" / "final.pt"),
               "battery": "small", "sim": REAL}]
d = st.mean(last) - st.mean(prev)
# "within 1 point" includes exactly 1 point; the tolerance only absorbs float rounding of k/300 means (review, 30 Nov)
converged = abs(d) <= 0.01 + 1e-9
sel["convergence"] = {"last_2k": st.mean(last), "previous_2k": st.mean(prev), "change": d, "converged": converged}
print(f"\nconvergence (mean shared-valid success, last 2k vs previous 2k): {st.mean(last):.3f} vs "
      f"{st.mean(prev):.3f} -> {d:+.4f} {'(converged)' if converged else '(NOT converged by the 1-point rule)'}")

print("\ngo-home buffer (measured world, valid):")
for rule in ("NeverAsk", "AskWhenClear"):
    b, succ, rew = best_buffer(rules, f"real:{rule}")
    sel["buffers"][f"real:{rule}"] = {"buffer_m": b, "valid_success": succ, "valid_reward": rew,
                                      "plain_valid_success": rules[f"real:{rule}"]["success"]}
    print(f"  {rule:12s} best buffer {b} m (valid success {succ:.3f}, plain rule {rules[f'real:{rule}']['success']:.3f})")
b_real = sel["buffers"]["real:AskWhenClear"]["buffer_m"]

# The placeholder world's buffer for AskWhenClear on the small battery, recomputed from the main result's valid
# scoring with the same rule (documented there as 0 m).
main_valid = {r["label"]: r for r in json.load(open(ROOT / "final_recipe/_analysis/eval_valid300.json", encoding="utf-8"))}
b_ph, _, _ = best_buffer(main_valid, "small:AskWhenClear")
assert b_ph == "0", b_ph
sel["buffers"]["ph:AskWhenClear"] = {"buffer_m": b_ph, "from": "final_recipe/_analysis/eval_valid300.json"}

fresh += [{"label": "real|NeverAsk", "ckpt": "NeverAsk", "battery": "small", "sim": REAL},
          {"label": "real|AskWhenClear", "ckpt": "AskWhenClear", "battery": "small", "sim": REAL},
          {"label": "real|AskWhenClear+home", "ckpt": f"AskWhenClear+home{b_real}m", "battery": "small", "sim": REAL},
          {"label": "real|AskWhenClear+ideal", "ckpt": "AskWhenClear+ideal", "battery": "small", "sim": REAL}]
fresh += [{"label": f"real|{b}", "ckpt": f"baseline:{b}", "battery": "small", "sim": REAL} for b in BASELINES]
# Added before the fresh scoring, after the review (REPORT_NOTES amendment, 30 Nov): AskWhenClear with only the
# accuracy changed ("acc") and with only the four cost and latency settings changed ("cost"), to split the
# measured LLM's net effect on the value of asking into its two parts. Descriptive only.
fresh += [{"label": "acc|AskWhenClear", "ckpt": "AskWhenClear", "battery": "small",
           "sim": {"acc_clear": REAL["acc_clear"]}},
          {"label": "cost|AskWhenClear", "ckpt": "AskWhenClear", "battery": "small",
           "sim": {k: v for k, v in REAL.items() if k != "acc_clear"}}]

# The main result's placeholder-trained small networks (their selected checkpoints): transfer into the measured
# world, and the same-map reference in their own (default) world.
ph = {}
for s in json.load(open(ROOT / "sweep_small/_analysis/batch2/spec_fresh.json", encoding="utf-8")):
    if s["label"].endswith("@sel"):
        ph[int(s["label"].split("_seed")[1].split("@")[0])] = s["ckpt"]
assert sorted(ph) == list(SEEDS), sorted(ph)
for s in SEEDS:
    fresh += [{"label": f"real|ph_seed{s}@sel", "ckpt": ph[s], "battery": "small", "sim": REAL, "transfer": True},
              {"label": f"ph|ph_seed{s}@sel", "ckpt": ph[s], "battery": "small", "sim": {}}]
fresh += [{"label": "ph|NeverAsk", "ckpt": "NeverAsk", "battery": "small", "sim": {}},
          {"label": "ph|AskWhenClear", "ckpt": "AskWhenClear", "battery": "small", "sim": {}},
          {"label": "ph|AskWhenClear+home", "ckpt": f"AskWhenClear+home{b_ph}m", "battery": "small", "sim": {}}]
fresh += [{"label": f"ph|{b}", "ckpt": f"baseline:{b}", "battery": "small", "sim": {}} for b in BASELINES]
Path(sys.argv[3]).write_text(json.dumps(fresh, indent=1), encoding="utf-8")
(Path(sys.argv[3]).parent / "selection.json").write_text(json.dumps(sel, indent=1), encoding="utf-8")
print(f"\n{len(fresh)} entries for the one-time fresh-map scoring")
