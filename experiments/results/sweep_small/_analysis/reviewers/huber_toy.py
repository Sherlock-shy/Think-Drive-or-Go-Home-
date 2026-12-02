"""Toy chain: T legs, each finds the target w.p. p (terminal +S), else next leg; after T legs RETURN (H).
Backward solve: mean (MSE) value vs the Huber(delta) fixed point E[clip(target - q, -d, d)] = 0."""
import numpy as np

def huber_q(targets, probs, d):
    lo, hi = min(targets) - d, max(targets) + d
    for _ in range(200):  # bisection on the monotone psi-sum
        q = 0.5 * (lo + hi)
        s = sum(pr * np.clip(t - q, -d, d) for t, pr in zip(targets, probs))
        lo, hi = (q, hi) if s > 0 else (lo, q)
    return q

def chain(S, H, p=0.1, T=10, g=0.99, d=1.0):
    vm = vh = H
    for _ in range(T):
        vm = p * S + (1 - p) * g * vm
        vh = huber_q([S, g * vh], [p, 1 - p], d)
    return vm, vh

for S, H, d, label in ((10, -1, 1, "current (+10/-1), delta 1"), (20, -1, 1, "success 20, delta 1"),
                       (10, -4, 1, "home -4, delta 1"), (10, -1, 20, "current, delta 20 (MSE)"),
                       (1, -0.1, 1, "rewards x0.1, delta 1")):
    vm, vh = chain(S, H, d=d)
    last_m = 0.1 * S + 0.9 * 0.99 * H - H          # advantage of one more leg over returning, mean
    last_h = huber_q([S, 0.99 * H], [0.1, 0.9], d) - H
    print(f"{label:28s} start value: mean {vm:6.2f}  learned(Huber fixed point) {vh:6.2f} | "
          f"last-leg advantage over RETURN: mean {last_m:5.2f}  Huber {last_h:5.2f}")
