"""Kidnapped on the way home: does the robot still reach its dock, and at what battery cost?

experiments/kidnapping.py tests recovery with the robot standing still on a demo
map. Here the particle filter steers the mission's return to the dock in sim2d
buildings, so a kidnap costs driving, time and battery, and can leave the robot
stopped in the wrong place. Run from the repo root:

    python -m experiments.kidnap_return --plots             # the committed results: 100 buildings x 5
                                                            # repeats, about 1.5 hours of CPU time
    python -m experiments.kidnap_return --buildings 3 --repeats 1 --particles 300 --out /tmp/kr   # quick check
    python -m experiments.kidnap_return --range-noise 0.02 --out experiments/results/kidnap_return_noise002
                                                            # a sensor with a constant 0.02 m noise

One return per building (test-split sim2d episodes from map --first-episode,
10000 by default, where none of the DQN results' maps are, as
experiments/results/README.md asks of a new test; medium battery):
  1. sim2d runs the mission with the planner's actions until the robot sees the
     target. Its map, position and battery at that moment start the return. A
     return the robot could not finish even knowing its pose (too little
     battery left, or no way to the dock on its map) is left out and counted.
  2. The robot drives home on its own map, steering by its filter's estimate:
     A* from the estimate's cell, a turn toward the next cell, then up to
     0.25 m forward, stopping at a wall (a bump). After each step the filter
     gets odometry (the motion made, with noise) and a 72-beam, 3.5 m scan (as
     sim2d's sensor) ray-cast in the real building, with the LDS-01's range
     noise (or --range-noise). The filter works on the map at 0.25 m cells.
  3. Halfway home (half the planned path's length) the robot is moved to a
     random free cell of its map at least 3 m from the path's halfway cell,
     facing a random way. Nothing tells the robot or the filter.
  4. The robot stops once its estimate is within 0.25 m of the dock. It has
     docked if it really is within 0.5 m.

Every building is run --repeats times (5 by default), each repeat with its own
kidnap, starting particles and noise. Within a repeat every method is run,
kidnapped and not (control), with the same kidnap, starting particles and noise
seeds, so the runs are paired:
  none            ParticleFilter, random_injection=False (plain MCL)
  fixed           ParticleFilter, 5 % random particles after every update
  augmented       AugmentedParticleFilter (core/augmented_mcl.py): Augmented
                  MCL as in Probabilistic Robotics, Table 8.3
  augmented_excl  the same with exclude_injected=True, our variant: the
                  particles injected after a scan are left out of the next
                  scan's average likelihood
  reset           augmented told of the kidnap: reset_global() the moment it
                  happens (kidnapped runs only), which spreads the particles
                  over the whole map and restarts the injection averages at
                  that spread belief's poor fit, so it injects almost nothing
                  afterwards (its "injected after the kidnap"). One informed
                  global reset: a reference, not a recovery method, as a real
                  robot is not told it was moved. Not an upper bound either:
                  particles spread over the whole map can settle on a place
                  that looks the same.
A robot that always knows its pose drives the same kidnapped return. What it
uses after the kidnap is the reference for the extra energy and time a kidnap
costs, and the kidnap is survivable if its whole return fits the battery left.

Outcomes: docked; false_dock (stopped where it thought the dock was, more than
0.5 m away); battery_dead (used more than the battery had left); filter_failed
(no particle left, which plain MCL cannot repair); timeout (still going after
800 steps). A kidnapped run that ends before the kidnap comes (for example a
false dock on the way) is counted apart, as ended before the kidnap: the kidnap
outcomes, rates and paired tests use only the runs the kidnap happened to.
Relocalised: position error <= 0.3 m and heading error <= 15 degrees for 5
scans in a row after the kidnap, as in experiments/kidnapping.py, or for every
scan until the robot docked. Lost without a kidnap: a control run whose
position error was above LOST_M (1 m) at some scan, whatever its outcome.

Statistics. The repeats of a building are not independent, so the buildings
are the units: a rate's 95 % interval is Wilson's with the number of buildings
as n, a median's is a bootstrap that resamples whole buildings, and a paired
test takes each building's mean difference over its repeats, then an exact
sign test over the buildings (with one repeat, the exact McNemar test), and
Holm's adjustment over the family of paired tests. A comparison with no paired
runs (extra energy against plain MCL, which never docks after a kidnap) is
listed but is not a test, so it is left out of the family.

Energy, as in sim2d: driving costs drive_wh_per_m. Turning on the spot
(|angle| / 1 rad/s) and the rest of a step stopped at a wall cost idle_w for
their time (assumptions: sim2d never turns on the spot or bumps).

Limits: the robot is a point with no obstacle avoidance or recovery behaviour,
so a lost robot that believes a wall is open floor bumps into it until its
battery runs out. Odometry noise is a fixed amount per step (steps are at most
0.25 m) on the motion made, so wheels never slip. Kidnaps land only on the
robot's own map, where the random particles are drawn (an unmapped place could
never be found). The energy rates are sim2d's.

Writes to --out (default experiments/results/kidnap_return/):
  trials.csv   one row per building, repeat, method and condition
  summary.csv  per method and condition: outcome rates with 95 % intervals,
               also among survivable kidnaps; when kidnapped, the runs that
               ended before the kidnap, the relocalised rate, median scans to
               relocalise, median extra energy and time of the docked runs (95 %
               intervals) and how many of them needed more extra energy than
               the safety shield's margin (sim2d shield_margin_wh); the
               particle spread when the robot stopped at what it took for the
               dock; without a kidnap, the runs that lost track (lost_without_kidnap)
               with 95 % intervals
  summary.md   the same as tables, plus the paired tests (paired_tests)
  config.json  the settings, versions, platform and paired tests, so the run can
               be repeated exactly (the sim's floating-point maths can differ a
               little between platforms)
  with --plots (needs matplotlib): outcomes.png (outcome shares), relocalised.png
  (share relocalised within k scans of the kidnap), error.png (position error
  over time in the first building and repeat that the kidnap happened in, the
  kidnap marked) and extra_energy.png

Results do not depend on --workers: every repeat of every building has its own seeds.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing
import os
import platform
import subprocess
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np

from core.augmented_mcl import AugmentedParticleFilter
from core.grid import FREE, OCCUPIED, OccupancyGrid
from core.particle_filter import ParticleFilter
from core.planner import astar, path_length
from core.types import Action
from experiments.harness import episode_seed
from experiments.kidnapping import (CONFIRM, HEADING_TOL_DEG, POSITION_TOL_M, bootstrap_median,
                                    cluster_bootstrap_median, git_commit, mcnemar_exact, wilson)
from sim2d.config import Sim2DConfig
from sim2d.env import TDGHEnv

Cell = tuple[int, int]

METHODS = ("none", "fixed", "augmented", "augmented_excl", "reset")
EXCL = "augmented_excl"            # augmented MCL with exclude_injected=True: our variant, not Table 8.3
RESET = "reset"                    # kidnapped runs only: its control run would be augmented's
CONDITIONS = ("kidnapped", "control")
OUTCOMES = ("docked", "false_dock", "battery_dead", "filter_failed", "timeout")
SIM = Sim2DConfig()
REFINE = 2                         # the filter's and the LiDAR's cells: sim2d's 0.5 m cells split 2 x 2
N_BEAMS = SIM.n_rays               # 72, as sim2d's sensor
MAX_RANGE = SIM.sensor_range_m     # 3.5 m, as sim2d's sensor
ANGLES = np.linspace(-np.pi, np.pi, N_BEAMS, endpoint=False)
# The TurtleBot3 LDS-01's range noise, its distance precision taken as one standard deviation:
# 10 mm below 0.5 m, 3.5 % of the range from 0.5 m to 3.5 m (ROBOTIS e-manual, LDS-01 specifications).
# Gazebo's TurtleBot3 model uses a constant 0.01 m (turtlebot3_gazebo, models/turtlebot3_burger/model.sdf).
NOISE_NEAR_M = 0.010
NOISE_SHARE = 0.035
NOISE_SPLIT_M = 0.5
STEP_M = 0.25                      # forward motion per step; one scan per step
TURN_RATE = 1.0                    # rad/s, turning on the spot
ODOM_NOISE = (0.01, 0.005, 0.01)   # odometry noise per step: forward (m), sideways (m), turn (rad)
ARRIVE_M = 0.25                    # the robot stops when its estimate is this close to the dock
DOCK_TOL_M = 0.5                   # and has docked if it really is this close
SPREAD_GATE_M = 0.2                # a check a robot could make before docking: particle spread at most this
KIDNAP_AT = 0.5                    # share of the planned path's length driven before the kidnap
MIN_JUMP_M = 3.0                   # the kidnap drops the robot at least this far from the halfway cell
MAX_STEPS = 800
LOST_M = 1.0                       # a run without a kidnap lost track if its position error ever went above this
PARTICLES = 2000
REPEATS = 5                        # kidnaps per building, each with its own particles and noise
FIRST_EPISODE = 10000              # the first test-split map; the DQN results use none from here on
COMPARISONS = (("augmented", "fixed"), (EXCL, "augmented"), ("fixed", "none"), ("augmented", "none"),
               (RESET, "augmented"))
PAIRED_MEASURES = ("docked", "relocalised", "extra_wh")
DEFAULT_OUT = Path("experiments/results/kidnap_return")


@dataclass(frozen=True, eq=False)
class HomeRun:
    """The start of one return: the building, the robot's map, where it is, and the battery left."""
    world: np.ndarray     # sim2d's true grid (0.5 m cells)
    known: np.ndarray     # the robot's map when it saw the target
    start: Cell
    dock: Cell
    energy_wh: float
    episode: int = -1
    target: Cell | None = None   # the cell of the object the robot found (for reference only)


@dataclass(frozen=True)
class Kidnap:
    after_m: float                     # move the robot once it has driven this far
    pose: tuple[float, float, float]   # to here (x m, y m, heading rad)


def wrap(angle):
    """Angle(s) in [-pi, pi)."""
    return (angle + np.pi) % (2 * np.pi) - np.pi


def refine(data: np.ndarray, factor: int = REFINE) -> np.ndarray:
    """Split every cell into factor x factor cells of the same value (the same building)."""
    data = np.asarray(data)
    return np.kron(data, np.ones((factor, factor), dtype=data.dtype))


# ------------------------------------------------------------------ sensing and motion

def range_noise_std(ranges) -> np.ndarray:
    """The LDS-01's range noise (standard deviation, m) at true ranges (m)."""
    ranges = np.asarray(ranges, float)
    return np.where(ranges < NOISE_SPLIT_M, NOISE_NEAR_M, NOISE_SHARE * ranges)


def simulate_scan(grid: OccupancyGrid, pose, rng, *, angles=ANGLES, max_range=MAX_RANGE, noise=None) -> np.ndarray:
    """Ranges from pose to the first OCCUPIED cell along each beam, with noise; max_range if none.

    noise is a standard deviation in m, or None for the LDS-01's (range_noise_std).
    Each beam is checked every eighth of a cell, so a range is at most that much too long.
    """
    step = grid.resolution / 8
    distances = np.arange(step, max_range, step)
    bearings = pose[2] + np.asarray(angles, float)[:, None]
    cols = np.floor((pose[0] + np.cos(bearings) * distances - grid.origin[0]) / grid.resolution).astype(int)
    rows = np.floor((pose[1] + np.sin(bearings) * distances - grid.origin[1]) / grid.resolution).astype(int)
    inside = (rows >= 0) & (rows < grid.data.shape[0]) & (cols >= 0) & (cols < grid.data.shape[1])
    hits = np.zeros_like(inside)
    hits[inside] = grid.data[rows[inside], cols[inside]] == OCCUPIED
    ranges = np.where(hits.any(axis=1), distances[hits.argmax(axis=1)], max_range)
    sigma = range_noise_std(ranges) if noise is None else noise
    noisy = np.clip(ranges + rng.normal(0.0, sigma, len(ranges)), 0.001, max_range)
    return np.where(ranges < max_range, noisy, max_range)


def move(world: OccupancyGrid, pose, turn: float, forward: float, checks: int = 8):
    """Turn on the spot, then drive up to `forward` m, stopping before an OCCUPIED cell (a bump).

    Returns the new pose and the metres actually driven.
    """
    heading = float(wrap(pose[2] + turn))
    dx, dy = math.cos(heading), math.sin(heading)
    rows, cols = world.data.shape
    moved = 0.0
    for d in np.linspace(0.0, forward, checks + 1)[1:]:
        row, col = world.world_to_cell(pose[0] + d * dx, pose[1] + d * dy)
        if not (0 <= row < rows and 0 <= col < cols) or world.data[row, col] == OCCUPIED:
            break
        moved = float(d)
    return (pose[0] + moved * dx, pose[1] + moved * dy, heading), moved


def odometry(turn: float, moved: float, rng=None) -> tuple[float, float, float]:
    """The team filters' odometry (forward, left, turn) for a turn on the spot then a drive.

    ParticleFilter.predict moves in the previous heading's frame and then turns,
    so the drive shows up as (moved cos turn, moved sin turn). With rng, noise
    of ODOM_NOISE is added.
    """
    delta = (moved * math.cos(turn), moved * math.sin(turn), turn)
    if rng is None:
        return delta
    return tuple(float(v + rng.normal(0.0, s)) for v, s in zip(delta, ODOM_NOISE))


def nearest_free(plan: OccupancyGrid, x: float, y: float) -> Cell:
    """The FREE cell of plan whose centre is nearest to (x, y): its own cell when that is FREE."""
    free = np.argwhere(plan.data == FREE)
    cx = plan.origin[0] + (free[:, 1] + 0.5) * plan.resolution
    cy = plan.origin[1] + (free[:, 0] + 0.5) * plan.resolution
    i = int(np.argmin((cx - x) ** 2 + (cy - y) ** 2))
    return int(free[i, 0]), int(free[i, 1])


def steer(plan: OccupancyGrid, dock: Cell, estimate) -> tuple[float, float]:
    """Turn and forward distance toward the next cell of the A* path from the estimate to the dock."""
    x, y, theta = estimate
    path = astar(plan, nearest_free(plan, x, y), dock)
    tx, ty = plan.cell_to_world(path[1] if path and len(path) >= 2 else dock)
    return float(wrap(math.atan2(ty - y, tx - x) - theta)), min(STEP_M, math.hypot(tx - x, ty - y))


def initial_pose(home: HomeRun) -> tuple[float, float, float]:
    """The start cell's centre, facing the first cell of the path home."""
    plan = OccupancyGrid(home.known, SIM.resolution_m)
    x, y = plan.cell_to_world(home.start)
    path = astar(plan, home.start, home.dock)
    if not path or len(path) < 2:
        return x, y, 0.0
    tx, ty = plan.cell_to_world(path[1])
    return x, y, math.atan2(ty - y, tx - x)


# ------------------------------------------------------------------ one drive home

def drive_home(home: HomeRun, localiser=None, *, rng, start_pose=None, kidnap: Kidnap | None = None,
               tell: bool = False, budget_wh: float | None = None, max_steps: int = MAX_STEPS,
               noise: float | None = None) -> dict:
    """Drive from start_pose (default initial_pose(home)) to the dock; see the module docstring.

    localiser has the team filters' predict(odom_delta), update(scan_ranges,
    scan_angles) and estimate(); None means a robot that always knows its pose
    (no scans). The kidnap is never reported to the localiser, unless tell: then
    its reset_global() is called the moment the kidnap happens. budget_wh
    defaults to the battery left (home.energy_wh). noise is simulate_scan's.
    spread_at_stop_m is the localiser's position spread (from get_spread(), if
    it has one) when the robot stopped at what it took for the dock, else None.
    """
    world = OccupancyGrid(refine(home.world), SIM.resolution_m / REFINE)
    plan = OccupancyGrid(home.known, SIM.resolution_m)
    dock_x, dock_y = plan.cell_to_world(home.dock)
    pose = tuple(start_pose) if start_pose is not None else initial_pose(home)
    budget = home.energy_wh if budget_wh is None else budget_wh
    moves = bumps = 0
    metres = seconds = energy = 0.0
    errors, injected = [], []
    kidnap_scan = jump_m = at_kidnap = spread = None
    outcome = "timeout"
    for _ in range(max_steps):
        if kidnap is not None and kidnap_scan is None and metres >= kidnap.after_m:
            jump_m = math.dist(pose[:2], kidnap.pose[:2])
            pose = tuple(kidnap.pose)
            kidnap_scan, at_kidnap = len(errors), (metres, seconds, energy)
            if tell:
                localiser.reset_global()
        estimate = pose if localiser is None else localiser.estimate()
        if math.hypot(estimate[0] - dock_x, estimate[1] - dock_y) <= ARRIVE_M:
            outcome = "docked" if math.hypot(pose[0] - dock_x, pose[1] - dock_y) <= DOCK_TOL_M else "false_dock"
            if hasattr(localiser, "get_spread"):
                spread = math.hypot(*localiser.get_spread()[:2])
            break
        turn, forward = steer(plan, home.dock, estimate)
        pose, moved = move(world, pose, turn, forward)
        moves += 1
        metres += moved
        bumps += moved < forward - 1e-9
        turn_s, stalled_s = abs(turn) / TURN_RATE, (forward - moved) / SIM.speed_mps
        seconds += turn_s + forward / SIM.speed_mps
        # driving pays per metre; turning, and standing at a wall for the rest of a step, pay idle power
        energy += SIM.drive_wh_per_m * moved + SIM.idle_w * (turn_s + stalled_s) / 3600.0
        if energy > budget + 1e-12:
            outcome = "battery_dead"
            break
        if localiser is not None:
            try:
                localiser.predict(odometry(turn, moved, rng))
                localiser.update(simulate_scan(world, pose, rng, noise=noise), ANGLES)
            except ValueError as error:
                if not str(error).startswith("all hypotheses lost"):
                    raise
                outcome = "filter_failed"
                break
            x, y, theta = localiser.estimate()
            errors.append((math.hypot(x - pose[0], y - pose[1]), math.degrees(abs(wrap(theta - pose[2])))))
            injected.append(int(getattr(localiser, "injected_total", 0)))
    after = None if at_kidnap is None else (metres - at_kidnap[0], seconds - at_kidnap[1], energy - at_kidnap[2])
    return {
        "outcome": outcome, "moves": moves, "bumps": bumps, "metres": metres, "seconds": seconds,
        "energy_wh": energy, "battery_left_wh": budget - energy, "spread_at_stop_m": spread,
        "kidnap_scan": kidnap_scan, "jump_m": jump_m,
        "metres_after_kidnap": None if after is None else after[0],
        "seconds_after_kidnap": None if after is None else after[1],
        "energy_after_kidnap_wh": None if after is None else after[2],
        "errors": errors, "injected": injected,
    }


# ------------------------------------------------------------------ kidnap and recovery

def choose_kidnap(home: HomeRun, rng) -> Kidnap:
    """Halfway along the planned path, to a random FREE cell of the map at least MIN_JUMP_M from the
    path's halfway cell, facing a random way. The same for every method, so runs can be paired."""
    plan = OccupancyGrid(home.known, SIM.resolution_m)
    path = astar(plan, home.start, home.dock)
    hx, hy = plan.cell_to_world(path[(len(path) - 1) // 2])
    free = np.argwhere(home.known == FREE)
    cx = plan.origin[0] + (free[:, 1] + 0.5) * plan.resolution
    cy = plan.origin[1] + (free[:, 0] + 0.5) * plan.resolution
    far = np.flatnonzero(np.hypot(cx - hx, cy - hy) >= MIN_JUMP_M)
    if far.size == 0:
        raise ValueError(f"no FREE cell of the map is MIN_JUMP_M ({MIN_JUMP_M} m) from the halfway cell")
    i = int(far[rng.integers(far.size)])
    heading = float(rng.uniform(-np.pi, np.pi))
    return Kidnap(after_m=KIDNAP_AT * path_length(path, plan.resolution),
                  pose=(float(cx[i]), float(cy[i]), heading))


def relocalised_after(errors, start: int, docked: bool) -> int | None:
    """Scans after the kidnap (errors[start] is the first) until relocalised, or None.

    Relocalised: CONFIRM scans in a row with position error <= POSITION_TOL_M
    and heading error <= HEADING_TOL_DEG, or right for every scan until the run
    ended docked. The count includes those scans, as in experiments/kidnapping.py.
    """
    right = [e <= POSITION_TOL_M and h <= HEADING_TOL_DEG for e, h in errors[start:]]
    for i in range(len(right)):
        window = right[i:i + CONFIRM]
        if all(window) and (len(window) == CONFIRM or docked):
            return i + len(window)
    return None


def lost_track(errors) -> bool:
    """Whether the position error was above LOST_M at any scan (errors: (position m, heading deg) per scan)."""
    return any(e > LOST_M for e, _ in errors)


class CountingParticleFilter(ParticleFilter):
    """The team's ParticleFilter, also counting the random particles it injects
    (AugmentedParticleFilter keeps the same count, injected_total)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.injected_total = 0

    def inject_random(self, fraction):
        count = super().inject_random(fraction)
        self.injected_total += count
        return count


def make_filter(method: str, grid: OccupancyGrid, pose, particles: int, seed: int):
    """The method's filter on grid, with particles around pose (as experiments/kidnapping.py)."""
    if method in ("augmented", EXCL, RESET):
        pf = AugmentedParticleFilter(grid, n_particles=particles, seed=seed, exclude_injected=method == EXCL)
    elif method in ("none", "fixed"):
        pf = CountingParticleFilter(grid, n_particles=particles, random_injection=method == "fixed", seed=seed)
    else:
        raise ValueError(f"unknown method {method!r}")
    pf.max_range = MAX_RANGE
    start = np.asarray(pose, float) + np.random.default_rng([seed, 1]).normal(
        0.0, [0.05, 0.05, 0.03], (particles, 3))
    start[:, 2] = wrap(start[:, 2])
    pf.particles[:] = start
    pf.weights[:] = 1.0 / particles
    return pf


# ------------------------------------------------------------------ buildings

class _ReturnRecorder(TDGHEnv):
    """TDGHEnv that remembers the moment the robot sets off home having seen the target."""

    def reset(self, *, seed=None, options=None):
        self.home_run = None
        return super().reset(seed=seed, options=options)

    def _go_home(self, found):
        if found and self.home_run is None:
            self.home_run = (self.plan.grid.copy(), self.known.data.copy(), self.pos, self.dock,
                             float(self.battery.remaining_wh), self.plan.target_cell)
        return super()._go_home(found)


def can_get_home(home: HomeRun, max_steps: int = MAX_STEPS) -> bool:
    """Whether a robot that always knows its pose docks within max_steps, on the battery left."""
    run = drive_home(home, rng=np.random.default_rng(0), budget_wh=math.inf, max_steps=max_steps)
    return run["outcome"] == "docked" and run["energy_wh"] <= home.energy_wh


def capture_returns(count: int, *, seed: int = 0, split: str = "test", battery_size: str = "medium",
                    max_episodes: int | None = None, first_episode: int = 0,
                    max_steps: int = MAX_STEPS) -> tuple[list[HomeRun], int, int]:
    """The first `count` returns with the target found, from sim2d episodes of `split` (from
    first_episode on) in which the robot always follows the planner. Returns (returns, episodes
    tried, returns left out).

    An episode in which the robot never sees the target (battery, shield or time
    limit) gives no return. A return it could not finish even knowing its pose
    (can_get_home, within max_steps) is left out and counted.
    """
    env = _ReturnRecorder(Sim2DConfig(), n_actions=4, battery_size=battery_size)
    follow = env.actions.index(Action.FOLLOW_PLANNER)
    limit = 4 * count if max_episodes is None else max_episodes
    homes, tried, left_out = [], 0, 0
    while len(homes) < count and tried < limit:
        index = first_episode + tried
        tried += 1
        env.reset(seed=episode_seed(seed, index, split))
        done = False
        while not done and env.home_run is None:
            _, _, terminated, truncated, _ = env.step(follow)
            done = terminated or truncated
        if env.home_run is not None:
            world, known, start, dock, energy, target = env.home_run
            home = HomeRun(world, known, (int(start[0]), int(start[1])), (int(dock[0]), int(dock[1])),
                           energy, episode=index, target=(int(target[0]), int(target[1])))
            if can_get_home(home, max_steps=max_steps):
                homes.append(home)
            else:
                left_out += 1
    if len(homes) < count:
        raise RuntimeError(f"only {len(homes)} of {tried} episodes found the target with enough battery to "
                           f"get home; {count} were needed")
    return homes, tried, left_out


@dataclass(frozen=True)
class Task:
    home: HomeRun
    index: int
    seed: int
    particles: int = PARTICLES
    max_steps: int = MAX_STEPS
    range_noise: float | None = None   # None: the LDS-01's (simulate_scan)
    repeat: int = 0                    # which kidnap of this building: its own kidnap, particles and noise


def run_building(task: Task) -> list[dict]:
    """Every method, kidnapped and control, on one repeat of one building: one row each (see trials.csv).

    survivable: whether a robot that always knows its pose gets home through the
    same kidnap on the battery left ("" if the kidnap never happened to it).
    """
    home = task.home
    # independent streams for the kidnap, the filters' particles and the noise of this repeat
    kidnap_seed, particle_seed, noise_seed = np.random.SeedSequence(
        [task.seed, task.index, task.repeat]).spawn(3)
    grid = OccupancyGrid(refine(home.known), SIM.resolution_m / REFINE)
    kidnap = choose_kidnap(home, np.random.default_rng(kidnap_seed))
    ideal = drive_home(home, rng=np.random.default_rng(0), kidnap=kidnap, budget_wh=math.inf,
                       max_steps=task.max_steps)
    ideal_kidnapped = ideal["jump_m"] is not None
    oracle_ok = ideal_kidnapped and ideal["outcome"] == "docked"
    survivable = (oracle_ok and ideal["energy_wh"] <= home.energy_wh) if ideal_kidnapped else ""
    filter_seed = int(particle_seed.generate_state(1)[0])
    start = initial_pose(home)
    rows = []
    for method in METHODS:
        for condition in CONDITIONS:
            if method == RESET and condition == "control":
                continue  # the same run as augmented's control
            kidnapped = condition == "kidnapped"
            pf = make_filter(method, grid, start, task.particles, filter_seed)
            run = drive_home(home, pf, rng=np.random.default_rng(noise_seed),
                             kidnap=kidnap if kidnapped else None, tell=method == RESET, max_steps=task.max_steps,
                             noise=task.range_noise)
            docked = run["outcome"] == "docked"
            k = run["kidnap_scan"]
            errors, injected = run["errors"], run["injected"]
            before = [e for e, _ in (errors if k is None else errors[:k])]
            total = injected[-1] if injected else 0
            injected_before = total if k is None else (injected[k - 1] if k > 0 else 0)
            measured = kidnapped and k is not None
            scans = relocalised_after(errors, k, docked) if measured else None
            extra = measured and docked and oracle_ok
            rows.append({
                "building": task.index, "repeat": task.repeat, "episode": home.episode, "method": method,
                "condition": condition,
                "outcome": run["outcome"], "docked": docked,
                "spread_at_stop_m": "" if run["spread_at_stop_m"] is None else run["spread_at_stop_m"],
                "moves": run["moves"], "bumps": run["bumps"], "metres": run["metres"], "seconds": run["seconds"],
                "energy_wh": run["energy_wh"], "start_energy_wh": home.energy_wh,
                "battery_left_wh": run["battery_left_wh"],
                "kidnap_after_m": kidnap.after_m if kidnapped else "",
                "kidnap_x": kidnap.pose[0] if kidnapped else "", "kidnap_y": kidnap.pose[1] if kidnapped else "",
                "kidnap_happened": measured if kidnapped else "",
                "survivable": survivable if kidnapped else "",
                "jump_m": run["jump_m"] if measured else "",
                "relocalised": scans is not None if measured else "",
                "scans_to_relocalise": "" if scans is None else scans,
                "energy_after_kidnap_wh": run["energy_after_kidnap_wh"] if measured else "",
                "oracle_wh": ideal["energy_after_kidnap_wh"] if kidnapped and oracle_ok else "",
                "extra_wh": run["energy_after_kidnap_wh"] - ideal["energy_after_kidnap_wh"] if extra else "",
                "extra_s": run["seconds_after_kidnap"] - ideal["seconds_after_kidnap"] if extra else "",
                "mean_error_m": float(np.mean(before)) if before else "",
                "max_error_m": max(e for e, _ in errors) if errors else "",
                "lost": "" if kidnapped else lost_track(errors),
                "injected_before": injected_before, "injected_after": total - injected_before,
                "_errors": [e for e, _ in errors], "_kidnap_scan": k,  # for the figures, not trials.csv
            })
    return rows


# ------------------------------------------------------------------ results

SUMMARY_FIELDS = ("method", "condition", "runs", "buildings", "before_kidnap", "before_kidnap_outcomes",
                  "kidnaps", *OUTCOMES,
                  "docked_rate", "docked_ci_low", "docked_ci_high",
                  "survivable", "docked_survivable", "docked_survivable_rate", "docked_survivable_ci_low",
                  "docked_survivable_ci_high",
                  "relocalised", "relocalised_rate", "relocalised_ci_low", "relocalised_ci_high",
                  "median_scans_to_relocalise", "scans_ci_low", "scans_ci_high",
                  "median_extra_wh", "extra_wh_ci_low", "extra_wh_ci_high", "median_extra_s",
                  "over_shield_margin", "docked_with_extra",
                  "median_spread_docked_m", "docked_over_gate", "median_spread_false_dock_m", "false_docks_over_gate",
                  "median_bumps", "median_error_m", "mean_injected_before", "mean_injected_after",
                  "lost_without_kidnap", "lost_rate", "lost_ci_low", "lost_ci_high")


def rate_with_interval(rows: list[dict], hit) -> tuple:
    """(share of rows with hit(row), 95 % interval low, high); ("", "", "") without rows.

    The repeats of a building are not independent, so the interval is Wilson's
    with the number of buildings as n (the share unchanged): a wider interval
    than the runs would give, and the same when every building has one run.
    """
    if not rows:
        return "", "", ""
    rate = sum(bool(hit(r)) for r in rows) / len(rows)
    buildings = len({r["building"] for r in rows})
    return (rate, *wilson(rate * buildings, buildings))


def by_building(rows: list[dict], field: str) -> list[list]:
    """The values of field ("" left out), one list per building, in building order."""
    groups: dict = {}
    for r in sorted(rows, key=lambda r: (r["building"], r["repeat"])):
        if r[field] != "":
            groups.setdefault(r["building"], []).append(r[field])
    return list(groups.values())


def summarise(rows: list[dict]) -> list[dict]:
    """One summary per method and condition (SUMMARY_FIELDS); "" where a value does not apply.

    A kidnapped run that ended before the kidnap counts only in before_kidnap
    and before_kidnap_outcomes (how those runs ended; the same run is in the
    control row, as both are the same until the kidnap). Every other kidnapped
    figure is over the runs the kidnap happened to (kidnaps), except runs,
    buildings and median_error_m, which take every run. Intervals take the
    buildings as the units (rate_with_interval, cluster_bootstrap_median).
    """
    out = []
    for method in METHODS:
        for condition in CONDITIONS:
            group = [r for r in rows if r["method"] == method and r["condition"] == condition]
            if not group:
                continue
            s = dict.fromkeys(SUMMARY_FIELDS, "")
            s.update(method=method, condition=condition, runs=len(group),
                     buildings=len({r["building"] for r in group}))
            counted = group
            if condition == "kidnapped":
                counted = [r for r in group if r["kidnap_happened"] is True]
                early = [r["outcome"] for r in group if r["kidnap_happened"] is not True]
                s["before_kidnap"] = len(early)
                s["before_kidnap_outcomes"] = ", ".join(
                    f"{outcome} {early.count(outcome)}" for outcome in OUTCOMES if outcome in early)
                s["kidnaps"] = len(counted)
            for outcome in OUTCOMES:
                s[outcome] = sum(r["outcome"] == outcome for r in counted)
            s["docked_rate"], s["docked_ci_low"], s["docked_ci_high"] = rate_with_interval(
                counted, lambda r: r["docked"])
            if condition == "kidnapped":
                survivable = [r for r in counted if r["survivable"] is True]
                s["survivable"] = len(survivable)
                if survivable:
                    s["docked_survivable"] = sum(r["docked"] for r in survivable)
                    s["docked_survivable_rate"], s["docked_survivable_ci_low"], s["docked_survivable_ci_high"] = (
                        rate_with_interval(survivable, lambda r: r["docked"]))
                measured = [r for r in counted if r["relocalised"] != ""]
                found = [r for r in measured if r["relocalised"] is True]
                s["relocalised"] = len(found)
                if measured:
                    s["relocalised_rate"], s["relocalised_ci_low"], s["relocalised_ci_high"] = rate_with_interval(
                        measured, lambda r: r["relocalised"] is True)
                if found:
                    s["median_scans_to_relocalise"] = float(np.median([r["scans_to_relocalise"] for r in found]))
                    s["scans_ci_low"], s["scans_ci_high"] = cluster_bootstrap_median(
                        by_building(found, "scans_to_relocalise"))
                extra = [r for r in counted if r["extra_wh"] != ""]
                s["docked_with_extra"] = len(extra)
                if extra:
                    s["median_extra_wh"] = float(np.median([r["extra_wh"] for r in extra]))
                    s["extra_wh_ci_low"], s["extra_wh_ci_high"] = cluster_bootstrap_median(
                        by_building(extra, "extra_wh"))
                    s["median_extra_s"] = float(np.median([r["extra_s"] for r in extra]))
                    s["over_shield_margin"] = sum(r["extra_wh"] > SIM.shield_margin_wh for r in extra)
            for outcome, key in (("docked", "docked"), ("false_dock", "false_docks")):
                spreads = [r["spread_at_stop_m"] for r in counted
                           if r["outcome"] == outcome and r["spread_at_stop_m"] != ""]
                if spreads:
                    s[f"median_spread_{outcome}_m"] = float(np.median(spreads))
                    s[f"{key}_over_gate"] = sum(v > SPREAD_GATE_M for v in spreads)
            if counted:
                s["median_bumps"] = float(np.median([r["bumps"] for r in counted]))
                s["mean_injected_before"] = float(np.mean([r["injected_before"] for r in counted]))
                s["mean_injected_after"] = float(np.mean([r["injected_after"] for r in counted]))
            # per run: the mean position error while localised (all of a control run, a kidnapped run
            # until the kidnap); the median over runs, because a run that loses track dominates a mean
            errors = [r["mean_error_m"] for r in group if r["mean_error_m"] != ""]
            s["median_error_m"] = float(np.median(errors)) if errors else ""
            if condition == "control":
                s["lost_without_kidnap"] = sum(r["lost"] is True for r in group)
                s["lost_rate"], s["lost_ci_low"], s["lost_ci_high"] = rate_with_interval(
                    group, lambda r: r["lost"] is True)
            out.append(s)
    return out


def bootstrap_mean(values, resamples: int = 5000, seed: int = 0) -> tuple[float, float]:
    """95 % percentile bootstrap interval for the mean."""
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return (math.nan, math.nan)
    rng = np.random.default_rng(seed)
    means = rng.choice(values, (resamples, len(values))).mean(axis=1)
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def holm(p_values) -> list[float]:
    """Holm's step-down adjustment of p-values, returned in their order."""
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    adjusted, running = [0.0] * len(p_values), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[i]))
        adjusted[i] = running
    return adjusted


def paired_tests(rows: list[dict]) -> dict:
    """The kidnapped runs of two methods on the same repeats of the same buildings (COMPARISONS),
    first minus second, on the runs the kidnap happened to in both.

    The buildings are the units: each gives the mean difference over its repeats
    where both runs count (relocalised: both measured; extra_wh: both docked).
    docked, relocalised: effect = the mean of those over buildings (the
    difference in rates), with a 95 % bootstrap interval over buildings.
    extra_wh: effect = their median (Wh; negative: the first used less), with a
    95 % bootstrap interval. first_better / second_better count the buildings
    that favour each, and p_value is an exact sign test on them (with one repeat
    per building, the exact McNemar test). pairs counts the paired runs,
    buildings the buildings with at least one. A comparison without paired runs
    is returned with p_value and p_holm "" (no test). p_holm: Holm's adjustment
    over the tests with paired runs.
    """
    runs: dict = {}
    for r in rows:
        if r["condition"] == "kidnapped" and r["kidnap_happened"] is True:
            runs.setdefault((r["building"], r["repeat"]), {})[r["method"]] = r
    tests = {}
    for a, b in COMPARISONS:
        both = [(building, v[a], v[b]) for (building, _), v in sorted(runs.items()) if a in v and b in v]
        for measure in PAIRED_MEASURES:
            per_building: dict = {}
            for building, x, y in both:
                if x[measure] != "" and y[measure] != "":
                    d = (x[measure] - y[measure] if measure == "extra_wh"
                         else int(x[measure] is True) - int(y[measure] is True))
                    per_building.setdefault(building, []).append(d)
            values = [float(np.mean(d)) for d in per_building.values()]
            if measure == "extra_wh":
                first, second = sum(v < 0 for v in values), sum(v > 0 for v in values)
                effect = float(np.median(values)) if values else ""
                low, high = bootstrap_median(values) if values else ("", "")
            else:
                first, second = sum(v > 0 for v in values), sum(v < 0 for v in values)
                effect = float(np.mean(values)) if values else ""
                low, high = bootstrap_mean(values) if values else ("", "")
            tests[f"{a} vs {b}, {measure}"] = {"buildings": len(values),
                                               "pairs": sum(len(d) for d in per_building.values()),
                                               "first_better": first, "second_better": second,
                                               "effect": effect, "effect_ci_low": low, "effect_ci_high": high,
                                               "p_value": mcnemar_exact(first, second) if values else ""}
    tested = [t for t in tests.values() if t["p_value"] != ""]
    for test in tests.values():
        test["p_holm"] = ""
    for test, adjusted in zip(tested, holm([t["p_value"] for t in tested])):
        test["p_holm"] = adjusted
    return tests


def _f(value, digits=2):
    return "-" if value == "" else f"{value:.{digits}f}"


def _ci(low, high, digits=2):
    return "" if low == "" else f" [{low:.{digits}f}, {high:.{digits}f}]"


def _p(value):
    return "-" if value == "" else f"{value:.3g}"


def _count(part, whole):
    return "-" if whole in ("", 0) else f"{part}/{whole}"


def _rate(part, whole, rate, low, high):
    """'part/whole rate [low, high]', or '-' when there is nothing to count."""
    return "-" if whole in ("", 0) else f"{part}/{whole} {_f(rate)}{_ci(low, high)}"


LABELS = {RESET: "reset (told of the kidnap)"}


def label(text: str) -> str:
    """A method name, or a comparison naming one, as the tables show it."""
    for method, shown in LABELS.items():
        text = text.replace(method, shown)
    return text


def write_markdown(path: Path, summary: list[dict], tests: dict, config: dict) -> None:
    kidnapped = [s for s in summary if s["condition"] == "kidnapped"]
    noise = config["range_noise"]
    noise = "LDS-01 range noise" if noise["model"] == "LDS-01" else f"range noise {noise['std_m']} m"
    repeats = f"{config['repeats']} repeat{'s' if config['repeats'] != 1 else ''}"
    lines = ["# Kidnapped on the way home", "",
             f"{config['buildings']} sim2d buildings, {repeats} each (test split from map "
             f"{config['first_episode']}, medium battery; {config['episodes_tried']} episodes run to find them; "
             f"returns left out because the robot could not have got home even knowing its pose: "
             f"{config['returns_left_out']}). Every repeat of a building has its own kidnap, starting particles "
             f"and noise. {config['particles']} particles, {config['n_beams']} beams, {config['max_range_m']} m "
             f"range, {noise}, filter cells {config['filter_resolution_m']} m. Kidnapped after "
             f"{config['kidnap_at']:.0%} of the planned path, to a free cell at least {config['min_jump_m']} m from "
             f"its halfway cell. Git commit {config['git_commit']}"
             f"{' (with uncommitted changes)' if config['git_dirty'] else ''}; Python {config['python']}, numpy "
             f"{config['numpy']}, {config['platform']}.", "",
             f"{RESET}: told of the kidnap the moment it happens, the augmented filter calls reset_global(), "
             f"which spreads its particles over the whole map and restarts its injection averages at that "
             f"belief's poor fit, so it injects almost nothing afterwards (see the particles injected after the "
             f"kidnap). It is one informed global reset, a reference rather than a recovery method: a real robot "
             f"is not told it was moved.", "",
             f"augmented is Augmented MCL as in Probabilistic Robotics, Table 8.3. {EXCL} is our variant: the "
             f"particles injected after a scan are left out of the next scan's average likelihood "
             f"(exclude_injected=True), which shortens the injection after a recovery.", "",
             "Intervals are 95 %. The repeats of a building are not independent, so the buildings are the units: "
             "a rate's interval is Wilson's with the number of buildings as n, and a median's is a bootstrap "
             "that resamples whole buildings.", "",
             "## Outcomes", "",
             "A kidnapped run that ended before the kidnap came is counted apart, with how it ended; it is the "
             "same as its control run up to there (augmented's for reset), so a control row counts it too. "
             "Every other kidnapped figure is over the runs the kidnap happened to. Survivable: a robot that "
             "knows its pose gets home through the same kidnap on the battery left. Bumps: steps stopped by a "
             "wall.", "",
             "| Method | Condition | Runs | Ended before the kidnap | Docked [95 % CI] "
             "| Docked, survivable kidnaps [95 % CI] | False dock | Battery dead | Filter failed | Timeout "
             "| Median bumps |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in summary:
        counted = s["kidnaps"] if s["condition"] == "kidnapped" else s["runs"]
        docked = _rate(s["docked"], counted, s["docked_rate"], s["docked_ci_low"], s["docked_ci_high"])
        survivable = _rate(s["docked_survivable"], s["survivable"], s["docked_survivable_rate"],
                           s["docked_survivable_ci_low"], s["docked_survivable_ci_high"])
        before = ("-" if s["before_kidnap"] == "" else
                  f"{s['before_kidnap']} ({s['before_kidnap_outcomes']})" if s["before_kidnap"] else "0")
        lines.append(f"| {label(s['method'])} | {s['condition']} | {s['runs']} | {before} | {docked} "
                     f"| {survivable} | {s['false_dock']} | {s['battery_dead']} | {s['filter_failed']} "
                     f"| {s['timeout']} | {_f(s['median_bumps'], 0)} |")
    lines += ["", "## After the kidnap", "",
              f"Relocalised: of the runs the kidnap happened to. Median scans: of the relocalised runs. Extra "
              f"energy and time: what the robot used after the kidnap minus what a robot that knows its pose "
              f"needs from the same place, docked runs only, so each method's median is over different "
              f"runs (the paired tests compare the same ones). Shield margin: {config['shield_margin_wh']} Wh.",
              "",
              "| Method | Relocalised [95 % CI] | Median scans to relocalise [95 % CI] "
              "| Median extra energy, Wh [95 % CI] | Median extra time, s | Extra energy > shield margin "
              "| Particles injected before / after the kidnap (mean) |",
              "|---|---|---|---|---|---|---|"]
    for s in kidnapped:
        relocalised = _rate(s["relocalised"], s["kidnaps"], s["relocalised_rate"], s["relocalised_ci_low"],
                            s["relocalised_ci_high"])
        lines.append(f"| {label(s['method'])} | {relocalised} "
                     f"| {_f(s['median_scans_to_relocalise'], 1)}{_ci(s['scans_ci_low'], s['scans_ci_high'], 1)} "
                     f"| {_f(s['median_extra_wh'], 3)}{_ci(s['extra_wh_ci_low'], s['extra_wh_ci_high'], 3)} "
                     f"| {_f(s['median_extra_s'], 0)} | {_count(s['over_shield_margin'], s['docked_with_extra'])} "
                     f"| {_f(s['mean_injected_before'], 0)} / {_f(s['mean_injected_after'], 0)} |")
    lines += ["", "## Stopping at the dock", "",
              f"Particle spread (position standard deviation, m) when the robot stopped where it believed the "
              f"dock was. A robot could refuse to dock above {config['spread_gate_m']} m (an assumption); the "
              f"counts are the stops it would have refused.", "",
              "| Method | Condition | Median spread, docked | Docks above | Median spread, false docks "
              "| False docks above |", "|---|---|---|---|---|---|"]
    for s in summary:
        lines.append(f"| {label(s['method'])} | {s['condition']} | {_f(s['median_spread_docked_m'], 3)} "
                     f"| {_count(s['docked_over_gate'], s['docked'])} | {_f(s['median_spread_false_dock_m'], 3)} "
                     f"| {_count(s['false_docks_over_gate'], s['false_dock'])} |")
    lines += ["", "## Without a kidnap", "",
              f"Position error: each run's mean, then the median over runs. Lost track: runs whose position "
              f"error went above {config['lost_m']} m at some scan, though the robot was never moved (95 % "
              f"interval: Wilson's with the buildings as n).", "",
              "| Method | Median position error, m | Lost track [95 % CI] | Particles injected per run (mean) |",
              "|---|---|---|---|"]
    for s in summary:
        if s["condition"] == "control":
            lost = _rate(s["lost_without_kidnap"], s["runs"], s["lost_rate"], s["lost_ci_low"], s["lost_ci_high"])
            lines.append(f"| {label(s['method'])} | {_f(s['median_error_m'], 3)} | {lost} "
                         f"| {_f(s['mean_injected_before'], 0)} |")
    lines += ["", "## Paired tests (kidnapped runs, same repeats of the same buildings)", "",
              f"First minus second, on the repeats where the kidnap happened to both runs. Each building counts "
              f"once, with its mean difference over its repeats. Docked and relocalised: the difference in rates. "
              f"Extra energy: runs where both docked, the median over buildings of the difference in Wh "
              f"(negative: the first used less). Exact sign test over the buildings that favour one method; "
              f"95 % bootstrap intervals over buildings; Holm's adjustment over the "
              f"{sum(t['p_value'] != '' for t in tests.values())} tests with paired runs (a comparison without "
              f"any, shown with -, is not a test).", "",
              "| Comparison | Buildings | Run pairs | Buildings favouring the first | Buildings favouring the second "
              "| Effect [95 % CI] | Exact p | Holm p |",
              "|---|---|---|---|---|---|---|---|"]
    for name, t in tests.items():
        digits = 3 if name.endswith("extra_wh") else 2
        lines.append(f"| {label(name)} | {t['buildings']} | {t['pairs']} | {t['first_better']} "
                     f"| {t['second_better']} "
                     f"| {_f(t['effect'], digits)}{_ci(t['effect_ci_low'], t['effect_ci_high'], digits)} "
                     f"| {_p(t['p_value'])} | {_p(t['p_holm'])} |")
    path.write_text("\n".join(lines) + "\n")


def plot(out: Path, rows: list[dict], span: int = 100) -> bool:
    """outcomes.png, relocalised.png, error.png and extra_energy.png; False without matplotlib."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    # as in the summary: the kidnapped runs the kidnap happened to
    kidnapped = [r for r in rows if r["condition"] == "kidnapped" and r["kidnap_happened"] is True]
    methods = [m for m in METHODS if any(r["method"] == m for r in kidnapped)]

    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    left = np.zeros(len(methods))
    for outcome in OUTCOMES:
        share = np.array([np.mean([r["outcome"] == outcome for r in kidnapped if r["method"] == m])
                          for m in methods])
        ax.barh([label(m) for m in methods], share, left=left, label=outcome.replace("_", " "))
        left += share
    ax.set_xlabel("Share of kidnapped returns")
    ax.set_xlim(0, 1)
    ax.invert_yaxis()
    ax.legend(frameon=False, fontsize=6, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.3))
    fig.tight_layout()
    fig.savefig(out / "outcomes.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    k = np.arange(1, span + 1)
    for method in methods:
        group = [r for r in kidnapped if r["method"] == method and r["relocalised"] != ""]
        if not group:
            continue
        scans = np.array([r["scans_to_relocalise"] for r in group if r["relocalised"] is True])
        ax.step(k, [(scans <= i).sum() / len(group) for i in k], where="post", label=label(method),
                linestyle="--" if method == RESET else "-")
    ax.set_xlabel("Scans after the kidnap")
    ax.set_ylabel("Share relocalised")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "relocalised.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    if kidnapped:
        first = min((r["building"], r["repeat"]) for r in kidnapped)
        shown = [r for r in kidnapped if (r["building"], r["repeat"]) == first]
        for r in shown:
            ax.plot(np.arange(1, len(r["_errors"]) + 1), r["_errors"],
                    label=f"{label(r['method'])} ({r['outcome']})", linestyle="--" if r["method"] == RESET else "-")
        ax.axvline(shown[0]["_kidnap_scan"] + 0.5, color="grey", linestyle="--", linewidth=1)
        ax.annotate("kidnap", (shown[0]["_kidnap_scan"] + 0.5, ax.get_ylim()[1]), fontsize=7, ha="left",
                    va="top")
        ax.set_xlabel(f"Scan (building {first[0]}, repeat {first[1]})")
    ax.set_ylabel("Position error, m")
    ax.legend(frameon=False, fontsize=6)
    fig.tight_layout()
    fig.savefig(out / "error.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    data = [[r["extra_wh"] for r in kidnapped if r["method"] == m and r["extra_wh"] != ""] for m in methods]
    ax.boxplot([d if d else [np.nan] for d in data])
    ax.set_xticks(range(1, len(methods) + 1), [label(m) for m in methods], fontsize=6)
    ax.axhline(SIM.shield_margin_wh, color="grey", linestyle="--", linewidth=1, label="shield margin")
    ax.set_ylabel("Extra energy after the kidnap, Wh")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "extra_energy.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return True


def git_dirty() -> bool | None:
    """Whether tracked files differ from the commit (None outside a git checkout)."""
    try:
        status = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True,
                                text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    return bool(status.strip())


def package_version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "not installed"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m experiments.kidnap_return", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--buildings", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=REPEATS,
                        help="kidnaps per building, each with its own particles and noise")
    parser.add_argument("--first-episode", type=int, default=FIRST_EPISODE, metavar="MAP",
                        help="the first test-split map to look for buildings in")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--particles", type=int, default=PARTICLES)
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1,
                        help="processes (default: one per CPU); the results are the same for any number")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--range-noise", type=float, default=None, metavar="M",
                        help="a constant range noise (standard deviation, m) instead of the LDS-01's")
    parser.add_argument("--plots", action="store_true", help="also save the figures (needs matplotlib)")
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.range_noise is not None and not args.range_noise >= 0:
        parser.error("--range-noise must be 0 or more")
    if args.buildings < 1 or args.repeats < 1:
        parser.error("--buildings and --repeats must be 1 or more")
    if args.first_episode < 0:
        parser.error("--first-episode must be 0 or more")

    homes, tried, left_out = capture_returns(args.buildings, seed=args.seed, first_episode=args.first_episode,
                                             max_steps=args.max_steps)
    tasks = [Task(home, i, args.seed, args.particles, args.max_steps, args.range_noise, repeat)
             for i, home in enumerate(homes) for repeat in range(args.repeats)]
    if args.workers > 1:
        # spawn, not fork: forking a process that already runs threads (numpy's, torch's) can deadlock,
        # and spawn is what macOS uses anyway, so every platform runs the work the same way
        with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            rows = [row for rows in pool.map(run_building, tasks) for row in rows]
    else:
        rows = [row for task in tasks for row in run_building(task)]

    config = {"buildings": args.buildings, "repeats": args.repeats, "first_episode": args.first_episode,
              "episodes_tried": tried, "returns_left_out": left_out, "seed": args.seed, "split": "test",
              "battery_size": "medium", "particles": args.particles, "max_steps": args.max_steps,
              "methods": METHODS, "refine": REFINE, "filter_resolution_m": SIM.resolution_m / REFINE,
              "n_beams": N_BEAMS, "max_range_m": MAX_RANGE,
              "range_noise": ({"model": "LDS-01", "near_m": NOISE_NEAR_M, "share": NOISE_SHARE,
                               "split_m": NOISE_SPLIT_M} if args.range_noise is None
                              else {"model": "constant", "std_m": args.range_noise}),
              "step_m": STEP_M, "turn_rate_rad_s": TURN_RATE, "odom_noise": ODOM_NOISE, "arrive_m": ARRIVE_M,
              "dock_tol_m": DOCK_TOL_M, "spread_gate_m": SPREAD_GATE_M, "kidnap_at": KIDNAP_AT,
              "min_jump_m": MIN_JUMP_M, "position_tol_m": POSITION_TOL_M, "heading_tol_deg": HEADING_TOL_DEG,
              "confirm": CONFIRM, "lost_m": LOST_M, "drive_wh_per_m": SIM.drive_wh_per_m, "idle_w": SIM.idle_w,
              "speed_mps": SIM.speed_mps, "shield_margin_wh": SIM.shield_margin_wh, "sim2d": SIM.to_dict(),
              "python": platform.python_version(), "numpy": np.__version__,
              "gymnasium": package_version("gymnasium"), "platform": platform.platform(),
              "machine": platform.machine(), "git_commit": git_commit(), "git_dirty": git_dirty()}
    summary = summarise(rows)
    tests = paired_tests(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    trial_fields = [k for k in rows[0] if not k.startswith("_")]
    with open(args.out / "trials.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=trial_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    with open(args.out / "summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(SUMMARY_FIELDS))
        writer.writeheader()
        writer.writerows(summary)
    (args.out / "config.json").write_text(json.dumps({**config, "paired_tests": tests}, indent=2))
    write_markdown(args.out / "summary.md", summary, tests, config)
    if args.plots and not plot(args.out, rows):
        print("matplotlib is not installed, so the figures were not made")

    for s in summary:
        if s["condition"] == "kidnapped":
            print(f"{s['method']:>9}: docked {_count(s['docked'], s['kidnaps'])} "
                  f"({_count(s['docked_survivable'], s['survivable'])} survivable), false dock {s['false_dock']}, "
                  f"battery dead {s['battery_dead']}, relocalised {_count(s['relocalised'], s['kidnaps'])}, "
                  f"median extra {_f(s['median_extra_wh'], 3)} Wh, ended before the kidnap {s['before_kidnap']}")
    t = tests["augmented vs fixed, docked"]
    print(f"augmented vs fixed, docked: {t['first_better']} vs {t['second_better']} buildings, "
          f"p = {_p(t['p_value'])} (Holm {_p(t['p_holm'])})")
    print(f"results in {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
