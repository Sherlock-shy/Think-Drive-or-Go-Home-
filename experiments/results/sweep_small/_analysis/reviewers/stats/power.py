"""Power for success differences, from variance components measured on 3 x 100 paired test maps.
Var(diff) = a * s2_true / k + a * s2_int / (k n) + s2_D / n
  a = 1 for DQN-vs-rule (the rule is deterministic), 2 for config-vs-config (k seeds each; s2_D ~ 0).
Power uses a t critical value with k-1 (rule) or 2k-2 (configs) degrees of freedom."""
import math

# t quantiles (two-sided 0.05 -> 0.975; power 0.8 -> 0.8) by df, enough for this table
T975 = {2: 4.303, 4: 2.776, 7: 2.365, 8: 2.306, 9: 2.262, 14: 2.145, 18: 2.101, 19: 2.093, 28: 2.048, 29: 2.045,
        38: 2.024, 58: 2.002, 4.0: 2.776, 10: 2.228, 16: 2.120}
T80 = {2: 1.061, 4: 0.941, 7: 0.896, 8: 0.889, 9: 0.883, 14: 0.868, 18: 0.862, 19: 0.861, 28: 0.855, 29: 0.854,
       38: 0.851, 58: 0.848, 10: 0.879, 16: 0.865}


def phi(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def power(delta, var, df):
    se = math.sqrt(var)
    t = T975.get(df, 1.96)
    return phi(delta / se - t)


SC = {
    "final.pt vs NeverAsk": (1, 0.0011, 0.084, 0.158),
    "final.pt vs AskWhenClear": (1, 0.0011, 0.084, 0.078),
    "selected vs NeverAsk": (1, 0.0002, 0.049, 0.132),
    "selected vs AskWhenClear": (1, 0.0002, 0.049, 0.034),
    "config vs config, final.pt": (2, 0.0011, 0.084, 0.0),
    "config vs config, selected": (2, 0.0002, 0.049, 0.0),
}
ks = (3, 5, 8, 10, 15, 20, 30)
ns = (300, 1000, 3000)
for name, (a, s2t, s2i, s2d) in SC.items():
    print(f"\n{name}: power to detect 3 / 5 points (alpha 0.05 two-sided)")
    print("   seeds " + "".join(f"| n={n:<5d} 3pt  5pt " for n in ns))
    for k in ks:
        df = k - 1 if a == 1 else 2 * k - 2
        row = f"   {k:5d} "
        for n in ns:
            var = a * s2t / k + a * s2i / (k * n) + s2d / n
            row += f"|        {power(0.03, var, df):.2f} {power(0.05, var, df):.2f} "
        print(row)
