"""LLM-planner agreement: how often the LLM's chosen frontier was the planner's own choice, per LLM call.

Added on 1 Dec, after all results were seen, so it is descriptive only. It reads the saved wait-or-drive runs
(seed-0 test maps 4000-6999, placeholder LLM), which record every map's calls and agreements; nothing is re-run.
Only the unedited networks ("trained") and the rules are used, not the edited "wait", "drive" and "flip" variants.

    python experiments/results/final_recipe/_analysis/agreement.py experiments/results/final_recipe/_analysis/wait_drive_4000.jsonl
"""
import json
import statistics as st
import sys

rows = [json.loads(line) for line in open(sys.argv[1], encoding="utf-8") if line.strip()]
assert all(r["first_map"] == 4000 and r["n_maps"] == 3000 for r in rows)


def totals(r):
    calls = sum(r["calls_wait"]) + sum(r["calls_drive"])
    agreed = sum(r["agreed_wait"]) + sum(r["agreed_drive"])
    return calls, agreed, sum(r["calls_wait"]), sum(r["agreed_wait"]), sum(r["calls_drive"]), sum(r["agreed_drive"])


def share(a, b):
    return a / b if b else float("nan")


print("LLM-planner agreement per LLM call, seed-0 test maps 4000-6999, placeholder LLM (descriptive, added 1 Dec)")
for size in ("small", "medium", "large"):
    nets = sorted((r for r in rows if r["battery"] == size and r["variant"] == "trained"), key=lambda r: r["key"])
    per = []
    sums = [0] * 6
    for r in nets:
        t = totals(r)
        sums = [s + x for s, x in zip(sums, t)]
        per.append(share(t[1], t[0]))
    calls, agreed, cw, aw, cd, ad = sums
    print(f"\n{size}: DQN, {len(nets)} unedited networks")
    print(f"  all calls      {agreed}/{calls} = {share(agreed, calls):.3f} pooled; mean over networks {st.mean(per):.3f} "
          f"(range {min(per):.3f}-{max(per):.3f})")
    print(f"  ask-and-wait   {aw}/{cw} = {share(aw, cw):.3f}")
    print(f"  ask-and-drive  {ad}/{cd} = {share(ad, cd):.3f}")
    for rule in ("AskWhenClear-wait", "AskWhenClear-drive"):
        r = next(x for x in rows if x["battery"] == size and x["variant"] == rule)
        t = totals(r)
        print(f"  {rule:18s} {t[1]}/{t[0]} = {share(t[1], t[0]):.3f}")
