"""Summarise one training run folder: train curve, valid evals, final test."""
import csv
import json
import sys
from pathlib import Path

run = Path(sys.argv[1])
eps = list(csv.DictReader(open(run / "episodes.csv", encoding="utf-8")))
print(f"{len(eps)} training episodes")
for start in range(0, len(eps), 1000):
    chunk = eps[start:start + 1000]
    succ = sum(int(r["success"]) for r in chunk) / len(chunk)
    ret = sum(float(r["return"]) for r in chunk) / len(chunk)
    calls = sum(float(r["llm_calls"]) for r in chunk) / len(chunk)
    length = sum(float(r["length"]) for r in chunk) / len(chunk)
    print(f"  train {start:4d}-{start + len(chunk) - 1:4d}: success {succ:.2f}  return {ret:5.2f}  "
          f"calls {calls:.2f}  decisions {length:.1f}  eps {float(chunk[-1]['epsilon']):.2f}")

evals = list(csv.DictReader(open(run / "evals.csv", encoding="utf-8")))
print("valid evals (100 episodes each):")
for e in evals:
    if e["split"] != "valid":
        continue
    print(f"  ep {int(e['episode']):5d}: success {float(e['success_rate']):.2f}  return {float(e['mean_return']):5.2f}  "
          f"calls {float(e['mean_llm_calls']):.2f}  shield {e['n_shield']:>3}  home_no_obj {e['n_home_no_object']:>3}  "
          f"dead {e['n_battery_dead']:>2}")

for e in evals:
    if e["split"] == "test":
        print(f"FINAL TEST: success {float(e['success_rate']):.2f}  return {float(e['mean_return']):.2f}  "
              f"calls {float(e['mean_llm_calls']):.2f}  agree {e['llm_agreement_rate'] or '-'}  "
              f"Wh {float(e['mean_energy_wh']):.3f}  spl {float(e['mean_spl']):.3f}  wasted {float(e['mean_wasted_distance_m']):.2f} m")
        print(f"  outcomes: success {e['n_success']}, home_no_object {e['n_home_no_object']}, shield {e['n_shield']}, "
              f"battery_dead {e['n_battery_dead']}, collision {e['n_collision']}, timeout {e['n_timeout']}")

summary_path = run / "summary.json"
if summary_path.exists():
    s = json.loads(summary_path.read_text(encoding="utf-8"))
    keep = {k: s[k] for k in ("status", "episodes", "steps", "updates", "seconds", "best_valid_return",
                             "best_episode", "capacity_wh", "llm_call_wh") if k in s}
    print("summary:", keep)
