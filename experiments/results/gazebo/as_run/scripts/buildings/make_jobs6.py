"""The shared list: the house runs that are left, and 4 rounds of runs in the 10 new buildings.

Order, so that both sets are complete up to some repeat whenever somebody stops:
  house repeat 2 (without the robots whose networks are still being trained) | buildings round 1 |
  the house runs with the new networks, repeats 1 and 2 | house repeat 3 | buildings rounds 2, 3, 4 | house repeats 4 and 5
"""
from pathlib import Path

SP = Path("<scratch>")
taken = int((SP / "bat/jobs4.txt.n").read_text().strip())
left = (SP / "bat/jobs4.txt").read_text(encoding="utf-8").splitlines()[taken:]
rep = lambda line: int(line.split()[0].rsplit("_r", 1)[1])
new_net = lambda line: line.startswith("c") and line.split()[-1] in ("medium", "large")


def buildings(r):
    return [f"building {x}_b{m}_small_r{r} {x} {m} small" for m in range(1000, 1010) for x in "abc"]


house = lambda keep: ["house " + line for line in left if keep(line)]
jobs = (house(lambda l: rep(l) <= 2 and not new_net(l)) + buildings(1)
        + house(lambda l: rep(l) <= 2 and new_net(l)) + house(lambda l: rep(l) == 3)
        + buildings(2) + buildings(3) + buildings(4) + house(lambda l: rep(l) >= 4))
assert len(jobs) == len(set(jobs)) == len(left) + 120 and all(line for line in left)
(SP / "bld/jobs6.txt").write_text("\n".join(jobs) + "\n", encoding="utf-8", newline="\n")
print(f"{taken} house runs taken from the old list, {len(left)} left, {len(jobs)} runs in the new list")
