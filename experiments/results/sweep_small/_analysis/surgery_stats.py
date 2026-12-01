"""Paired bootstrap intervals for the policy-surgery results (surgery_500.json).

python surgery_stats.py surgery_500.json
For each DQN group (runs sharing a name before _seed), the success difference of each variant vs
as_is, and vs the NeverAsk / AskWhenClear baselines, pooled over seeds and maps (paired by map).
"""
import json
import random
import sys
from collections import defaultdict

rows = json.load(open(sys.argv[1], encoding="utf-8"))
succ = {}  # (policy, variant) -> list of 0/1 by map index
for r in rows:
    succ[(r["policy"], r["variant"])] = [int(e["outcome"] == "success") for e in r["episodes"]]


def name_of(policy):
    return policy.replace("\\", "/").split("/")[-2] if "/" in policy.replace("\\", "/") else policy


groups = defaultdict(list)
for (policy, variant) in succ:
    if variant == "as_is" and policy not in ("NeverAsk", "AskWhenClear"):
        groups[name_of(policy).rsplit("_seed", 1)[0]].append(policy)

rng = random.Random(0)


def paired_ci(pairs, n_boot=4000):
    """pairs: list of (a, b) 0/1 outcomes; returns mean(a - b) and a 95% bootstrap interval."""
    diffs = [a - b for a, b in pairs]
    n = len(diffs)
    mean = sum(diffs) / n
    boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return mean, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)]


print("success differences, paired by test map, pooled over the 3 seeds (95% bootstrap interval)")
for group, policies in sorted(groups.items()):
    print(f"\n{group}: as_is success {sum(sum(succ[(p, 'as_is')]) for p in policies) / sum(len(succ[(p, 'as_is')]) for p in policies):.3f}")
    for variant in ("no_noclue_asks", "no_own_return", "both", "rule_0m", "rule_2.5m", "rule_5m", "rule_10m"):
        pairs = [pair for p in policies for pair in zip(succ[(p, variant)], succ[(p, "as_is")])]
        m, lo, hi = paired_ci(pairs)
        print(f"  {variant:15s} vs as_is: {m:+.3f}  [{lo:+.3f}, {hi:+.3f}]")
    for base in ("NeverAsk", "AskWhenClear"):
        for variant in ("as_is", "both"):
            pairs = [pair for p in policies for pair in zip(succ[(p, variant)], succ[(base, "as_is")])]
            m, lo, hi = paired_ci(pairs)
            print(f"  DQN {variant:6s} vs {base:12s}: {m:+.3f}  [{lo:+.3f}, {hi:+.3f}]")
m, lo, hi = paired_ci(list(zip(succ[("AskWhenClear", "as_is")], succ[("NeverAsk", "as_is")])))
print(f"\nAskWhenClear vs NeverAsk: {m:+.3f}  [{lo:+.3f}, {hi:+.3f}]")
