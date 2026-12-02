"""Comparisons added AFTER the one-time scoring results were seen (30 Nov), so they are descriptive only and are
labelled as post hoc in REPORT_NOTES.md. Same data (eval_fresh3000.json) and the same crossed bootstrap as
verdict_real.py. python posthoc_real.py <eval_fresh3000.json>"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "final_recipe" / "_analysis"))
from crossed_boot import Crossed, cautious  # noqa: E402

rows = {r["label"]: r for r in json.load(open(sys.argv[1], encoding="utf-8"))}
N = 3000
CB = Crossed(N)


def arr(labels):
    return np.array([rows[lab]["per_map_success"] for lab in labels], dtype=np.float64)


def gap(a, b):
    A, B = arr(a), arr(b)
    if A.shape[0] != B.shape[0]:
        B = np.repeat(B, A.shape[0], axis=0)
    p, lo, hi = CB.interval(A - B)
    _, clo, chi = cautious(A - B)
    return f"{p * 100:+.1f} [{lo * 100:+.1f}, {hi * 100:+.1f}] points (most cautious [{clo * 100:+.1f}, {chi * 100:+.1f}])"


SEEDS = range(8)
print("Post hoc, added after the results were seen (descriptive only). Success, paired by map:")
for world in ("real", "ph"):
    for rule in ("AlwaysAskWait", "AlwaysAskDrive", "PeriodicAsk3", "ConfidenceThreshold0.5", "HandTunedRule"):
        print(f"  [{world}] {rule:24s} minus NeverAsk: {gap([f'{world}|{rule}'], [f'{world}|NeverAsk'])}")
print(f"  [real] DQN final.pt (8) minus NeverAsk: {gap([f'real|real_seed{s}@final' for s in SEEDS], ['real|NeverAsk'])}")
print(f"  [real] AskWhenClear+home minus NeverAsk: {gap(['real|AskWhenClear+home'], ['real|NeverAsk'])}")
print(f"  [real] AskWhenClear+ideal minus AskWhenClear: {gap(['real|AskWhenClear+ideal'], ['real|AskWhenClear'])}")
for lab in ("real|AlwaysAskWait", "ph|AlwaysAskWait", "real|NeverAsk", "real|ConfidenceThreshold0.5"):
    e = np.array(rows[lab]["per_map_energy_wh"])
    print(f"  {lab:28s} mean energy {e.mean() * 1000:.1f} mWh, mean calls {np.mean(rows[lab]['per_map_calls']):.2f}")


# Added after the write-up check (30 Nov): the transfer row against the retrained networks, beyond success, and the
# unselected final.pt on both map sets (for the selection-optimism caveat).
def gap_key(a, b, key=None, names=None):
    def get(labels):
        if names:
            return np.array([[o in names for o in rows[lab]["per_map_outcome"]] for lab in labels], dtype=np.float64)
        return np.array([rows[lab][key] for lab in labels], dtype=np.float64)
    D = get(a) - get(b)
    p, lo, hi = CB.interval(D)
    _, clo, chi = cautious(D)
    return p, lo, hi, clo, chi


NEW = [f"real|real_seed{s}@sel" for s in SEEDS]
TRA = [f"real|ph_seed{s}@sel" for s in SEEDS]
print("\nRetrained minus transfer networks, both with the measured LLM, paired by seed number:")
for name, kw, scale, unit in (("unsafe", {"names": ("shield", "battery_dead")}, 100, "points"),
                              ("shield", {"names": ("shield",)}, 100, "points"),
                              ("home without object", {"names": ("home_no_object",)}, 100, "points"),
                              ("energy", {"key": "per_map_energy_wh"}, 1000, "mWh"),
                              ("calls", {"key": "per_map_calls"}, 1, "calls")):
    p, lo, hi, clo, chi = gap_key(NEW, TRA, **kw)
    print(f"  {name:20s} {p * scale:+.2f} [{lo * scale:+.2f}, {hi * scale:+.2f}] {unit} (most cautious [{clo * scale:+.2f}, {chi * scale:+.2f}])")
valid = {r["label"]: r for r in json.load(open(HERE / "eval_valid300.json", encoding="utf-8"))}
import torch  # noqa: E402
for s in SEEDS:  # the valid @20000 entry is episode_020000.pt: check it holds exactly final.pt's network
    d = HERE.parent / f"small_real_seed{s}"
    a = torch.load(d / "checkpoints" / "episode_020000.pt", map_location="cpu", weights_only=False)["online"]
    b = torch.load(d / "final.pt", map_location="cpu", weights_only=False)["online"]
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a), s
print()
print("(checked: episode_020000.pt and final.pt hold the same network weights in all 8 runs)")
fv = [valid[f"small_real_seed{s}@20000"]["success"] for s in SEEDS]
ff = [rows[f"real|real_seed{s}@final"]["success"] for s in SEEDS]
sv = [max(r["success"] for k, r in valid.items() if k.startswith(f"small_real_seed{s}@")) for s in SEEDS]
sf = [rows[f"real|real_seed{s}@sel"]["success"] for s in SEEDS]
print(f"Unselected final.pt (= episode 20,000): valid {np.mean(fv):.3f} (range {min(fv):.3f}-{max(fv):.3f}), fresh {np.mean(ff):.3f} "
      f"(range {min(ff):.3f}-{max(ff):.3f})")
print(f"Selected checkpoints: valid {np.mean(sv):.3f}, fresh {np.mean(sf):.3f}")
