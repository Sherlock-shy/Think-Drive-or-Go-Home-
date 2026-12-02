"""Kidnapped on the way home: does the robot still reach its dock, and at what battery cost?

experiments/kidnapping.py tests recovery with the robot standing still on a demo
map. Here the particle filter steers the mission's return to the dock in sim2d
buildings, so a kidnap costs driving, time and battery, and can leave the robot
stopped in the wrong place. Run from the repo root:

    python -m experiments.kidnap_return                     # 100 buildings, a few minutes
    python -m experiments.kidnap_return --buildings 3 --particles 300   # quick check
    python -m experiments.kidnap_return --plots             # also the figures
    python -m experiments.kidnap_return --range-noise 0.02 --out experiments/results/kidnap_return_noise002
                                                            # a sensor with a constant 0.02 m noise

One return per building (test-split sim2d episodes, medium battery):
  1. sim2d runs the mission with the planner's actions until the robot sees the
     target. Its map, position and battery at that moment start the return. A
     return the robot could not finish even knowing its pose (too little
     battery left) is left out and counted.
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

Every building is run with every method, kidnapped and not (control), with the
same kidnap, starting particles and noise seeds, so the runs are paired:
  none       ParticleFilter, random_injection=False (plain MCL)
  fixed      ParticleFilter, 5 % random particles after every update
  augmented  AugmentedParticleFilter (core/augmented_mcl.py)
  reset      AugmentedParticleFilter told of the kidnap: reset_global() the
             moment it happens (kidnapped runs only), as a robot that noticed
             the kidnap at once could do. Not an upper bound: particles spread
             over the whole map can still settle on a place that looks the same
A robot that always knows its pose drives the same kidnapped return. What it
uses after the kidnap is the reference for the extra energy and time a kidnap
costs, and the kidnap is survivable if its whole return fits the battery left.

Outcomes: docked; false_dock (stopped where it thought the dock was, more than
0.5 m away); battery_dead (used more than the battery had left); filter_failed
(no particle left, which plain MCL cannot repair); timeout (still going after
800 steps). Relocalised: position error <= 0.3 m and heading error <= 15
degrees for 5 scans in a row after the kidnap, as in experiments/kidnapping.py,
or for every scan until the robot docked.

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
  trials.csv   one row per building, method and condition
  summary.csv  per method and condition: outcome rates with 95 % Wilson
               intervals, also among survivable kidnaps; when kidnapped, the
               relocalised rate, median scans to relocalise, median extra
               energy and time of the docked runs (95 % bootstrap intervals) and
               how many of them needed more extra energy than the safety
               shield's margin (sim2d shield_margin_wh); the particle spread
               when the robot stopped at what it took for the dock
  summary.md   the same as tables, plus the paired tests (paired_tests)
  config.json  the settings, versions and paired tests, so the run can be repeated exactly
  with --plots (needs matplotlib): outcomes.png (outcome shares), relocalised.png
  (share relocalised within k scans of the kidnap), error.png (position error
  over time in the first building, the kidnap marked) and extra_energy.png

Results do not depend on --workers: every building has its own seeds.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import subprocess
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from core.augmented_mcl import AugmentedParticleFilter
from core.grid import FREE, OCCUPIED, OccupancyGrid
from core.particle_filter import ParticleFilter
from core.planner import astar, path_length
from core.types import Action
from experiments.harness import episode_seed
from experiments.kidnapping import (CONFIRM, HEADING_TOL_DEG, POSITION_TOL_M, bootstrap_median, git_commit,
                                    mcnemar_exact, wilson)
from sim2d.config import Sim2DConfig
from sim2d.env import TDGHEnv

Cell = tuple[int, int]

METHODS = ("none", "fixed", "augmented", "reset")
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
PARTICLES = 2000
COMPARISONS = (("augmented", "fixed"), ("fixed", "none"), ("augmented", "none"), (RESET, "augmented"))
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
    if method in ("augmented", RESET):
        pf = AugmentedParticleFilter(grid, n_particles=particles, seed=seed)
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


def can_get_home(home: HomeRun) -> bool:
    """Whether the battery left covers the drive home for a robot that always knows its pose."""
    return drive_home(home, rng=np.random.default_rng(0), budget_wh=math.inf)["energy_wh"] <= home.energy_wh


def capture_returns(count: int, *, seed: int = 0, split: str = "test", battery_size: str = "medium",
                    max_episodes: int | None = None) -> tuple[list[HomeRun], int, int]:
    """The first `count` returns with the target found, from sim2d episodes of `split` in which the
    robot always follows the planner. Returns (returns, episodes tried, returns left out).

    An episode in which the robot never sees the target (battery, shield or time
    limit) gives no return. A return it could not finish even knowing its pose
    (can_get_home) is left out and counted.
    """
    env = _ReturnRecorder(Sim2DConfig(), n_actions=4, battery_size=battery_size)
    follow = env.actions.index(Action.FOLLOW_PLANNER)
    limit = 4 * count if max_episodes is None else max_episodes
    homes, tried, left_out = [], 0, 0
    while len(homes) < count and tried < limit:
        index = tried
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
            if can_get_home(home):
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


def run_building(task: Task) -> list[dict]:
    """Every method, kidnapped and control, on one building: one row each (see trials.csv).

    survivable: whether a robot that always knows its pose gets home through the
    same kidnap on the battery left ("" if the kidnap never happened to it).
    """
    home = task.home
    grid = OccupancyGrid(refine(home.known), SIM.resolution_m / REFINE)
    kidnap = choose_kidnap(home, np.random.default_rng([task.seed, task.index, 0]))
    ideal = drive_home(home, rng=np.random.default_rng(0), kidnap=kidnap, budget_wh=math.inf,
                       max_steps=task.max_steps)
    ideal_kidnapped = ideal["jump_m"] is not None
    oracle_ok = ideal_kidnapped and ideal["outcome"] == "docked"
    survivable = (oracle_ok and ideal["energy_wh"] <= home.energy_wh) if ideal_kidnapped else ""
    filter_seed = int(np.random.SeedSequence([task.seed, task.index]).generate_state(1)[0])
    start = initial_pose(home)
    rows = []
    for method in METHODS:
        for condition in CONDITIONS:
            if method == RESET and condition == "control":
                continue  # the same run as augmented's control
            kidnapped = condition == "kidnapped"
            pf = make_filter(method, grid, start, task.particles, filter_seed)
            run = drive_home(home, pf, rng=np.random.default_rng([task.seed, task.index, 1]),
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
                "building": task.index, "episode": home.episode, "method": method, "condition": condition,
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
                "injected_before": injected_before, "injected_after": total - injected_before,
                "_errors": [e for e, _ in errors], "_kidnap_scan": k,  # for the figures, not trials.csv
            })
    return rows


# ------------------------------------------------------------------ results

SUMMARY_FIELDS = ("method", "condition", "runs", *OUTCOMES, "docked_rate", "docked_ci_low", "docked_ci_high",
                  "survivable", "docked_survivable", "docked_survivable_rate", "docked_survivable_ci_low",
                  "docked_survivable_ci_high", "kidnaps",
                  "relocalised", "relocalised_rate", "relocalised_ci_low", "relocalised_ci_high",
                  "median_scans_to_relocalise", "scans_ci_low", "scans_ci_high",
                  "median_extra_wh", "extra_wh_ci_low", "extra_wh_ci_high", "median_extra_s",
                  "over_shield_margin", "docked_with_extra",
                  "median_spread_docked_m", "docked_over_gate", "median_spread_false_dock_m", "false_docks_over_gate",
                  "median_bumps", "median_error_m", "mean_injected_before", "mean_injected_after")


def summarise(rows: list[dict]) -> list[dict]:
    """One summary per method and condition (SUMMARY_FIELDS); "" where a value does not apply."""
    out = []
    for method in METHODS:
        for condition in CONDITIONS:
            group = [r for r in rows if r["method"] == method and r["condition"] == condition]
            if not group:
                continue
            n = len(group)
            s = dict.fromkeys(SUMMARY_FIELDS, "")
            s.update(method=method, condition=condition, runs=n)
            for outcome in OUTCOMES:
                s[outcome] = sum(r["outcome"] == outcome for r in group)
            s["docked_rate"] = s["docked"] / n
            s["docked_ci_low"], s["docked_ci_high"] = wilson(s["docked"], n)
            if condition == "kidnapped":
                s["kidnaps"] = sum(r["kidnap_happened"] is True for r in group)
                survivable = [r for r in group if r["survivable"] is True]
                s["survivable"] = len(survivable)
                if survivable:
                    s["docked_survivable"] = sum(r["docked"] for r in survivable)
                    s["docked_survivable_rate"] = s["docked_survivable"] / len(survivable)
                    s["docked_survivable_ci_low"], s["docked_survivable_ci_high"] = wilson(
                        s["docked_survivable"], len(survivable))
                measured = [r for r in group if r["relocalised"] != ""]
                found = [r for r in measured if r["relocalised"] is True]
                s["relocalised"] = len(found)
                if measured:
                    s["relocalised_rate"] = len(found) / len(measured)
                    s["relocalised_ci_low"], s["relocalised_ci_high"] = wilson(len(found), len(measured))
                scans = [r["scans_to_relocalise"] for r in found]
                if scans:
                    s["median_scans_to_relocalise"] = float(np.median(scans))
                    s["scans_ci_low"], s["scans_ci_high"] = bootstrap_median(scans)
                extra = [r["extra_wh"] for r in group if r["extra_wh"] != ""]
                s["docked_with_extra"] = len(extra)
                if extra:
                    s["median_extra_wh"] = float(np.median(extra))
                    s["extra_wh_ci_low"], s["extra_wh_ci_high"] = bootstrap_median(extra)
                    s["median_extra_s"] = float(np.median([r["extra_s"] for r in group if r["extra_s"] != ""]))
                    s["over_shield_margin"] = sum(e > SIM.shield_margin_wh for e in extra)
            for outcome, key in (("docked", "docked"), ("false_dock", "false_docks")):
                spreads = [r["spread_at_stop_m"] for r in group
                           if r["outcome"] == outcome and r["spread_at_stop_m"] != ""]
                if spreads:
                    s[f"median_spread_{outcome}_m"] = float(np.median(spreads))
                    s[f"{key}_over_gate"] = sum(v > SPREAD_GATE_M for v in spreads)
            s["median_bumps"] = float(np.median([r["bumps"] for r in group]))
            # per run: the mean position error while localised (all of a control run, a kidnapped run
            # until the kidnap); the median over runs, because a run that loses track dominates a mean
            errors = [r["mean_error_m"] for r in group if r["mean_error_m"] != ""]
            s["median_error_m"] = float(np.median(errors)) if errors else ""
            s["mean_injected_before"] = float(np.mean([r["injected_before"] for r in group]))
            s["mean_injected_after"] = float(np.mean([r["injected_after"] for r in group]))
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
    """The kidnapped runs of two methods on the same buildings (COMPARISONS), first minus second.

    docked, relocalised: exact McNemar test on the buildings where both runs
    count (relocalised: both were kidnapped); effect = the difference in rates
    with a 95 % bootstrap interval over buildings. extra_wh: the buildings where
    both docked; effect = the median difference in extra energy (Wh; negative:
    the first used less) with a 95 % bootstrap interval, and an exact sign test.
    first_better / second_better count the buildings that favour each.
    p_holm: Holm's adjustment over every test returned.
    """
    by_building: dict = {}
    for r in rows:
        if r["condition"] == "kidnapped":
            by_building.setdefault(r["building"], {})[r["method"]] = r
    tests = {}
    for a, b in COMPARISONS:
        both = [(v[a], v[b]) for _, v in sorted(by_building.items()) if a in v and b in v]
        for measure in PAIRED_MEASURES:
            if measure == "extra_wh":
                diffs = [x[measure] - y[measure] for x, y in both if x[measure] != "" and y[measure] != ""]
                first, second = sum(d < 0 for d in diffs), sum(d > 0 for d in diffs)
                effect = float(np.median(diffs)) if diffs else ""
                low, high = bootstrap_median(diffs) if diffs else ("", "")
            else:
                diffs = [int(x[measure] is True) - int(y[measure] is True)
                         for x, y in both if x[measure] != "" and y[measure] != ""]
                first, second = sum(d > 0 for d in diffs), sum(d < 0 for d in diffs)
                effect = float(np.mean(diffs)) if diffs else ""
                low, high = bootstrap_mean(diffs) if diffs else ("", "")
            tests[f"{a} vs {b}, {measure}"] = {"pairs": len(diffs), "first_better": first, "second_better": second,
                                               "effect": effect, "effect_ci_low": low, "effect_ci_high": high,
                                               "p_value": mcnemar_exact(first, second)}
    for test, adjusted in zip(tests.values(), holm([t["p_value"] for t in tests.values()])):
        test["p_holm"] = adjusted
    return tests


def _f(value, digits=2):
    return "-" if value == "" else f"{value:.{digits}f}"


def _ci(low, high, digits=2):
    return "" if low == "" else f" [{low:.{digits}f}, {high:.{digits}f}]"


def _count(part, whole):
    return "-" if whole in ("", 0) else f"{part}/{whole}"


def write_markdown(path: Path, summary: list[dict], tests: dict, config: dict) -> None:
    kidnapped = [s for s in summary if s["condition"] == "kidnapped"]
    survivable = kidnapped[0]["survivable"] if kidnapped else ""
    noise = config["range_noise"]
    noise = "LDS-01 range noise" if noise["model"] == "LDS-01" else f"range noise {noise['std_m']} m"
    lines = ["# Kidnapped on the way home", "",
             f"{config['buildings']} sim2d buildings (test split, medium battery; {config['episodes_tried']} "
             f"episodes run to find them; returns left out because the battery could not have got the robot "
             f"home even knowing its pose: {config['returns_left_out']}). {config['particles']} particles, "
             f"{config['n_beams']} beams, {config['max_range_m']} m range, {noise}, filter cells "
             f"{config['filter_resolution_m']} m. Kidnapped after {config['kidnap_at']:.0%} of the planned "
             f"path, to a free cell at least {config['min_jump_m']} m from its halfway cell. "
             f"Git commit {config['git_commit']}{' (with uncommitted changes)' if config['git_dirty'] else ''}.", "",
             "## Outcomes", "",
             f"Survivable: a robot that knows its pose gets home through the same kidnap on the battery left "
             f"({_count(survivable, config['buildings'])} kidnaps). Bumps: steps stopped by a wall.", "",
             "| Method | Condition | Docked [95 % CI] | Docked, survivable kidnaps [95 % CI] | False dock "
             "| Battery dead | Filter failed | Timeout | Median bumps |",
             "|---|---|---|---|---|---|---|---|---|"]
    for s in summary:
        lines.append(f"| {s['method']} | {s['condition']} | {s['docked']}/{s['runs']} {_f(s['docked_rate'])}"
                     f"{_ci(s['docked_ci_low'], s['docked_ci_high'])} "
                     f"| {_count(s['docked_survivable'], s['survivable'])} {_f(s['docked_survivable_rate'])}"
                     f"{_ci(s['docked_survivable_ci_low'], s['docked_survivable_ci_high'])} "
                     f"| {s['false_dock']} | {s['battery_dead']} | {s['filter_failed']} | {s['timeout']} "
                     f"| {s['median_bumps']:.0f} |")
    lines += ["", "## After the kidnap", "",
              f"Relocalised: of the runs the kidnap happened to. Median scans: of the relocalised runs. Extra "
              f"energy and time: what the robot used after the kidnap minus what a robot that knows its pose "
              f"needs from the same place, docked runs only, so each method's median is over different "
              f"buildings (the paired tests compare the same ones). Shield margin: {config['shield_margin_wh']} Wh.",
              "",
              "| Method | Relocalised [95 % CI] | Median scans to relocalise [95 % CI] "
              "| Median extra energy, Wh [95 % CI] | Median extra time, s | Extra energy > shield margin "
              "| Particles injected before / after the kidnap |",
              "|---|---|---|---|---|---|---|"]
    for s in kidnapped:
        lines.append(f"| {s['method']} | {_count(s['relocalised'], s['kidnaps'])} {_f(s['relocalised_rate'])}"
                     f"{_ci(s['relocalised_ci_low'], s['relocalised_ci_high'])} "
                     f"| {_f(s['median_scans_to_relocalise'], 1)}{_ci(s['scans_ci_low'], s['scans_ci_high'], 1)} "
                     f"| {_f(s['median_extra_wh'], 3)}{_ci(s['extra_wh_ci_low'], s['extra_wh_ci_high'], 3)} "
                     f"| {_f(s['median_extra_s'], 0)} | {_count(s['over_shield_margin'], s['docked_with_extra'])} "
                     f"| {s['mean_injected_before']:.0f} / {s['mean_injected_after']:.0f} |")
    lines += ["", "## Stopping at the dock", "",
              f"Particle spread (position standard deviation, m) when the robot stopped where it believed the "
              f"dock was. A robot could refuse to dock above {config['spread_gate_m']} m (an assumption); the "
              f"counts are the stops it would have refused.", "",
              "| Method | Condition | Median spread, docked | Docks above | Median spread, false docks "
              "| False docks above |", "|---|---|---|---|---|---|"]
    for s in summary:
        lines.append(f"| {s['method']} | {s['condition']} | {_f(s['median_spread_docked_m'], 3)} "
                     f"| {_count(s['docked_over_gate'], s['docked'])} | {_f(s['median_spread_false_dock_m'], 3)} "
                     f"| {_count(s['false_docks_over_gate'], s['false_dock'])} |")
    lines += ["", "## Without a kidnap", "",
              "Position error: each run's mean, then the median over runs.", "",
              "| Method | Median position error, m | Particles injected per run (mean) |", "|---|---|---|"]
    for s in summary:
        if s["condition"] == "control":
            lines.append(f"| {s['method']} | {_f(s['median_error_m'], 3)} | {s['mean_injected_before']:.0f} |")
    lines += ["", "## Paired tests (kidnapped runs, same buildings)", "",
              f"First minus second. Docked and relocalised: the difference in rates, exact McNemar test. "
              f"Extra energy: buildings where both docked, the median difference in Wh (negative: the first "
              f"used less), exact sign test. 95 % bootstrap intervals over buildings; Holm's adjustment over "
              f"the {len(tests)} tests.", "",
              "| Comparison | Pairs | Favour the first | Favour the second | Effect [95 % CI] | Exact p | Holm p |",
              "|---|---|---|---|---|---|---|"]
    for name, t in tests.items():
        digits = 3 if name.endswith("extra_wh") else 2
        lines.append(f"| {name} | {t['pairs']} | {t['first_better']} | {t['second_better']} "
                     f"| {_f(t['effect'], digits)}{_ci(t['effect_ci_low'], t['effect_ci_high'], digits)} "
                     f"| {t['p_value']:.3g} | {t['p_holm']:.3g} |")
    path.write_text("\n".join(lines) + "\n")


def plot(out: Path, rows: list[dict], span: int = 100) -> bool:
    """outcomes.png, relocalised.png, error.png and extra_energy.png; False without matplotlib."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    kidnapped = [r for r in rows if r["condition"] == "kidnapped"]
    methods = [m for m in METHODS if any(r["method"] == m for r in kidnapped)]

    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    left = np.zeros(len(methods))
    for outcome in OUTCOMES:
        share = np.array([np.mean([r["outcome"] == outcome for r in kidnapped if r["method"] == m])
                          for m in methods])
        ax.barh(methods, share, left=left, label=outcome.replace("_", " "))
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
        ax.step(k, [(scans <= i).sum() / len(group) for i in k], where="post", label=method,
                linestyle="--" if method == RESET else "-")
    ax.set_xlabel("Scans after the kidnap")
    ax.set_ylabel("Share relocalised")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "relocalised.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    first = min(r["building"] for r in kidnapped)
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    for r in (r for r in kidnapped if r["building"] == first):
        ax.plot(np.arange(1, len(r["_errors"]) + 1), r["_errors"], label=f"{r['method']} ({r['outcome']})",
                linestyle="--" if r["method"] == RESET else "-")
    kidnap_scans = [r["_kidnap_scan"] for r in kidnapped
                    if r["building"] == first and r["_kidnap_scan"] is not None]
    if kidnap_scans:
        ax.axvline(kidnap_scans[0] + 0.5, color="grey", linestyle="--", linewidth=1)
        ax.annotate("kidnap", (kidnap_scans[0] + 0.5, ax.get_ylim()[1]), fontsize=7, ha="left", va="top")
    ax.set_xlabel(f"Scan (building {first})")
    ax.set_ylabel("Position error, m")
    ax.legend(frameon=False, fontsize=6)
    fig.tight_layout()
    fig.savefig(out / "error.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    data = [[r["extra_wh"] for r in kidnapped if r["method"] == m and r["extra_wh"] != ""] for m in methods]
    ax.boxplot([d if d else [np.nan] for d in data])
    ax.set_xticks(range(1, len(methods) + 1), methods)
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


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m experiments.kidnap_return", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--buildings", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--particles", type=int, default=PARTICLES)
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1,
                        help="processes (default: one per CPU); the results are the same for any number")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--range-noise", type=float, default=None, metavar="M",
                        help="a constant range noise (standard deviation, m) instead of the LDS-01's")
    parser.add_argument("--plots", action="store_true", help="also save the figures (needs matplotlib)")
    args = parser.parse_args(argv)
    if args.range_noise is not None and not args.range_noise >= 0:
        parser.error("--range-noise must be 0 or more")

    homes, tried, left_out = capture_returns(args.buildings, seed=args.seed)
    tasks = [Task(home, i, args.seed, args.particles, args.max_steps, args.range_noise)
             for i, home in enumerate(homes)]
    if args.workers > 1:
        with ProcessPoolExecutor(args.workers) as pool:
            rows = [row for rows in pool.map(run_building, tasks) for row in rows]
    else:
        rows = [row for task in tasks for row in run_building(task)]

    config = {"buildings": args.buildings, "episodes_tried": tried, "returns_left_out": left_out,
              "seed": args.seed, "split": "test",
              "battery_size": "medium", "particles": args.particles, "max_steps": args.max_steps,
              "methods": METHODS, "refine": REFINE, "filter_resolution_m": SIM.resolution_m / REFINE,
              "n_beams": N_BEAMS, "max_range_m": MAX_RANGE,
              "range_noise": ({"model": "LDS-01", "near_m": NOISE_NEAR_M, "share": NOISE_SHARE,
                               "split_m": NOISE_SPLIT_M} if args.range_noise is None
                              else {"model": "constant", "std_m": args.range_noise}),
              "step_m": STEP_M, "turn_rate_rad_s": TURN_RATE, "odom_noise": ODOM_NOISE, "arrive_m": ARRIVE_M,
              "dock_tol_m": DOCK_TOL_M, "spread_gate_m": SPREAD_GATE_M, "kidnap_at": KIDNAP_AT,
              "min_jump_m": MIN_JUMP_M, "position_tol_m": POSITION_TOL_M, "heading_tol_deg": HEADING_TOL_DEG,
              "confirm": CONFIRM, "drive_wh_per_m": SIM.drive_wh_per_m, "idle_w": SIM.idle_w,
              "speed_mps": SIM.speed_mps, "shield_margin_wh": SIM.shield_margin_wh, "sim2d": SIM.to_dict(),
              "python": platform.python_version(), "numpy": np.__version__,
              "git_commit": git_commit(), "git_dirty": git_dirty()}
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
            print(f"{s['method']:>9}: docked {s['docked']}/{s['runs']} "
                  f"({_count(s['docked_survivable'], s['survivable'])} survivable), false dock {s['false_dock']}, "
                  f"battery dead {s['battery_dead']}, relocalised {_count(s['relocalised'], s['kidnaps'])}, "
                  f"median extra {_f(s['median_extra_wh'], 3)} Wh")
    t = tests["augmented vs fixed, docked"]
    print(f"augmented vs fixed, docked: {t['first_better']} vs {t['second_better']} buildings, "
          f"p = {t['p_value']:.3g} (Holm {t['p_holm']:.3g})")
    print(f"results in {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
