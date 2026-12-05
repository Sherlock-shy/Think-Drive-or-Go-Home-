"""Tests for experiments/kidnap_return.py (kidnapped on the way home to the dock).

Most tests use small hand-made buildings with sim2d's 0.5 m cells, where the
right numbers can be worked out by hand, and fake localisers that stand in for
the particle filter. A few run the team's filters and real sim2d episodes.
"""
import csv
import json
import math
import platform
import shutil
import subprocess

import numpy as np
import pytest

from core.augmented_mcl import AugmentedParticleFilter
from core.grid import FREE, OCCUPIED, UNKNOWN, OccupancyGrid
from core.particle_filter import GridParticleFilter, ParticleFilter
from experiments import kidnap_return as kr
from experiments.kidnap_return import (HomeRun, Kidnap, capture_returns, choose_kidnap, drive_home,
                                       initial_pose, make_filter, move, nearest_free, odometry, refine,
                                       relocalised_after, run_building, simulate_scan, steer, summarise)

RES = 0.5  # sim2d's cells


def grid_from(text):
    """'#' wall, '.' free, '?' unknown; row 0 is the first line."""
    codes = {"#": OCCUPIED, ".": FREE, "?": UNKNOWN}
    return np.array([[codes[ch] for ch in line.strip()] for line in text.strip().splitlines()], dtype=np.int8)


CORRIDOR = grid_from("""
#########
#.......#
#########
""")

RING = grid_from("""
############
#..........#
#.########.#
#.########.#
#..........#
############
""")

HALL = grid_from("""
################
#..............#
#..............#
#..............#
#......##......#
#......##......#
#..............#
#..............#
#..............#
################
""")

# no two places look alike (HALL looks the same turned by 180 degrees)
ASYM = grid_from("""
################
#......#.......#
#......#.......#
#..............#
#..##......#...#
#..##......#...#
#..........#...#
#.....##.......#
#..............#
################
""")

LONG = grid_from("""
######################
#....................#
######################
""")


def corridor_home(energy_wh=1.0):
    # dock at the west end, start at the east end: 6 cells (3.0 m) apart
    return HomeRun(world=CORRIDOR, known=CORRIDOR.copy(), start=(1, 7), dock=(1, 1), energy_wh=energy_wh)


def centre(cell):
    return (cell[1] + 0.5) * RES, (cell[0] + 0.5) * RES


class DeadReckoning:
    """A fake localiser that only adds up odometry (and records it)."""

    def __init__(self, pose):
        self.pose = list(pose)
        self.odometry = []
        self.updates = 0

    def predict(self, odom):
        forward, left, turn = odom
        self.odometry.append(tuple(odom))
        x, y, theta = self.pose
        self.pose = [x + forward * math.cos(theta) - left * math.sin(theta),
                     y + forward * math.sin(theta) + left * math.cos(theta), kr.wrap(theta + turn)]

    def update(self, ranges, angles):
        assert len(ranges) == len(angles)
        self.updates += 1

    def estimate(self):
        return tuple(self.pose)


class Stuck(DeadReckoning):
    """Always believes it is at `where`."""

    def __init__(self, where):
        super().__init__(where)
        self.where = tuple(where)

    def estimate(self):
        return self.where


class Failing(DeadReckoning):
    def __init__(self, pose, message):
        super().__init__(pose)
        self.message = message

    def update(self, ranges, angles):
        raise ValueError(self.message)


class Resettable(DeadReckoning):
    """Records after how many scans reset_global() was called."""

    def __init__(self, pose):
        super().__init__(pose)
        self.resets = []

    def reset_global(self):
        self.resets.append(self.updates)


class Spread(Stuck):
    """Stuck, with a particle spread of 0.3 m in x and 0.4 m in y."""

    def get_spread(self):
        return (0.3, 0.4, 0.1)


# ------------------------------------------------------------------ geometry and sensing

def test_refine_splits_each_cell_and_keeps_the_geometry():
    fine = refine(CORRIDOR, 2)
    assert fine.shape == (6, 18) and fine.dtype == CORRIDOR.dtype
    assert (fine[::2, ::2] == CORRIDOR).all() and (fine[1::2, 1::2] == CORRIDOR).all()
    # the same point lies in matching cells: (1.3, 0.8) m is coarse (1, 2) and fine (3, 5)
    coarse, finer = OccupancyGrid(CORRIDOR, RES), OccupancyGrid(fine, RES / 2)
    assert coarse.world_to_cell(1.3, 0.8) == (1, 2) and finer.world_to_cell(1.3, 0.8) == (3, 5)
    assert fine[finer.world_to_cell(1.3, 0.8)] == CORRIDOR[coarse.world_to_cell(1.3, 0.8)]


def test_a_scan_measures_the_distance_to_the_first_wall():
    world = OccupancyGrid(refine(CORRIDOR, 2), RES / 2)
    rng = np.random.default_rng(0)
    pose = (2.0, 0.75, 0.0)  # in the corridor, facing +x (east)
    angles = np.array([0.0, math.pi, math.pi / 2, -math.pi / 2])
    ranges = simulate_scan(world, pose, rng, angles=angles, max_range=3.5, noise=0.0)
    # east wall at x = 4.0, west wall at x = 0.5, corridor walls at y = 1.0 and y = 0.5
    step = world.resolution / 8
    assert ranges == pytest.approx([2.0, 1.5, 0.25, 0.25], abs=step)
    # the beams turn with the robot: facing north, beam 0 is the north wall
    turned = simulate_scan(world, (2.0, 0.75, math.pi / 2), rng, angles=angles, max_range=3.5, noise=0.0)
    assert turned == pytest.approx([0.25, 0.25, 1.5, 2.0], abs=step)


def test_a_beam_that_hits_nothing_in_range_reads_max_range_and_noise_never_moves_it():
    # every wall is at least 0.25 m from (0.75, 0.75), so with a 0.2 m range no beam hits anything
    world = OccupancyGrid(refine(CORRIDOR, 2), RES / 2)
    angles = np.linspace(-np.pi, np.pi, 20, endpoint=False)
    ranges = simulate_scan(world, (0.75, 0.75, 0.0), np.random.default_rng(1), angles=angles,
                           max_range=0.2, noise=0.5)
    assert ranges.tolist() == [0.2] * 20


def test_scan_noise_follows_the_lds01_distance_precision():
    # ROBOTIS LDS-01: +-10 mm below 0.5 m, +-3.5 % of the range from 0.5 m to 3.5 m, as one standard deviation
    assert kr.range_noise_std([0.12, 0.49, 0.5, 2.0, 3.5]) == pytest.approx([0.01, 0.01, 0.0175, 0.07, 0.1225])
    world = OccupancyGrid(refine(CORRIDOR, 2), RES / 2)
    beams = np.zeros(4000)  # every beam at the east wall, exactly 2.0 m away
    ranges = simulate_scan(world, (2.0, 0.75, 0.0), np.random.default_rng(5), angles=beams, max_range=3.5)
    assert np.std(ranges) == pytest.approx(0.07, rel=0.05)
    assert np.mean(ranges) == pytest.approx(2.0, abs=0.01)


def test_move_turns_then_drives_and_stops_before_a_wall():
    world = OccupancyGrid(refine(CORRIDOR, 2), RES / 2)
    pose, moved = move(world, (2.0, 0.75, 0.0), 0.0, 0.25)
    assert moved == pytest.approx(0.25) and pose == pytest.approx((2.25, 0.75, 0.0))
    pose, moved = move(world, (2.0, 0.75, math.pi), math.pi / 2, 0.3)  # turn to face -y: the wall 0.25 m away
    assert 0.2 < moved < 0.25 and pose[1] >= 0.5
    assert pose[2] == pytest.approx(-math.pi / 2)
    pose, moved = move(world, (3.9, 0.75, 0.0), 0.0, 0.25)  # the east wall starts at x = 4.0
    assert moved < 0.1 and pose[0] < 4.0


def test_odometry_matches_the_team_motion_model():
    # turn first, then drive: the team's predict (translate in the old heading's frame, then turn)
    # must land exactly where the robot went
    world = OccupancyGrid(refine(HALL, 2), RES / 2)
    start = (2.0, 2.0, 0.3)
    end, moved = move(world, start, 0.7, 0.25)
    pf = GridParticleFilter(world.data, world.resolution, count=1, seed=0)
    pf.particles[:] = [start]
    pf.predict(*odometry(0.7, moved), 0.0, 0.0)
    assert pf.particles[0] == pytest.approx(end)


def test_odometry_noise_is_added_only_with_a_generator():
    assert odometry(0.0, 0.25) == (0.25, 0.0, 0.0)
    noisy = odometry(0.0, 0.25, np.random.default_rng(0))
    assert noisy != (0.25, 0.0, 0.0) and noisy[0] == pytest.approx(0.25, abs=0.05)


# ------------------------------------------------------------------ steering

def test_nearest_free_is_the_cell_under_the_point_or_the_closest_free_one():
    plan = OccupancyGrid(CORRIDOR, RES)
    assert nearest_free(plan, 2.2, 0.7) == (1, 4)
    assert nearest_free(plan, 2.2, 0.2) == (1, 4)  # in the wall below: snaps up
    assert nearest_free(plan, 9.0, 0.75) == (1, 7)  # off the map


def test_steer_heads_for_the_next_cell_of_the_path_home():
    plan = OccupancyGrid(RING, RES)
    # in the top corridor at (1, 6), facing east: the dock (4, 1) is shorter via the west
    turn, forward = steer(plan, (4, 1), (3.25, 0.75, 0.0))
    assert abs(turn) == pytest.approx(math.pi) and forward == pytest.approx(0.25)
    # never more than one step, and straight at the dock once in its cell
    turn, forward = steer(plan, (1, 1), (0.85, 0.75, math.pi))
    assert forward == pytest.approx(0.1) and turn == pytest.approx(0.0, abs=1e-12)


def test_initial_pose_faces_the_first_cell_of_the_path():
    assert initial_pose(corridor_home()) == pytest.approx((3.75, 0.75, math.pi))
    home = HomeRun(world=CORRIDOR, known=CORRIDOR.copy(), start=(1, 1), dock=(1, 1), energy_wh=1.0)
    assert initial_pose(home) == pytest.approx((0.75, 0.75, 0.0))


# ------------------------------------------------------------------ one drive home

def test_knowing_its_pose_the_robot_drives_straight_home_and_pays_for_every_metre():
    home = corridor_home()
    run = drive_home(home, rng=np.random.default_rng(0))
    # 3.75 m -> stops at 1.0 m, within ARRIVE_M of the dock centre at 0.75 m: 11 steps of 0.25 m
    assert run["outcome"] == "docked"
    assert run["moves"] == 11 and run["metres"] == pytest.approx(2.75)
    assert run["energy_wh"] == pytest.approx(2.75 * kr.SIM.drive_wh_per_m)
    assert run["seconds"] == pytest.approx(2.75 / kr.SIM.speed_mps)
    assert run["battery_left_wh"] == pytest.approx(1.0 - 2.75 * kr.SIM.drive_wh_per_m)
    assert run["errors"] == [] and run["kidnap_scan"] is None
    assert run["bumps"] == 0 and run["spread_at_stop_m"] is None  # no localiser, so no spread


def test_turning_on_the_spot_costs_idle_power_for_its_time():
    home = corridor_home()
    start = (3.75, 0.75, 0.0)  # facing away from the dock: the first step turns by pi
    run = drive_home(home, rng=np.random.default_rng(0), start_pose=start)
    turn_wh = kr.SIM.idle_w * math.pi / kr.TURN_RATE / 3600.0
    assert run["energy_wh"] == pytest.approx(2.75 * kr.SIM.drive_wh_per_m + turn_wh)
    assert run["seconds"] == pytest.approx(2.75 / kr.SIM.speed_mps + math.pi / kr.TURN_RATE)


def test_a_robot_that_runs_out_of_energy_is_battery_dead():
    run = drive_home(corridor_home(energy_wh=0.01), rng=np.random.default_rng(0))
    assert run["outcome"] == "battery_dead"
    assert run["metres"] == pytest.approx(1.25)  # 5 steps: 0.0125 Wh > 0.01 Wh
    assert run["battery_left_wh"] < 0


def test_a_run_that_takes_too_many_steps_times_out():
    run = drive_home(corridor_home(), rng=np.random.default_rng(0), max_steps=3)
    assert run["outcome"] == "timeout" and run["moves"] == 3


# it believes it is at the east end, so it keeps driving west, into the west wall at x = 0.5
LOST_AT_EAST_END = (3.75, 0.75, math.pi)


def test_a_robot_pushing_against_a_wall_pays_for_the_time_it_spends_there():
    run = drive_home(corridor_home(), Stuck(LOST_AT_EAST_END), rng=np.random.default_rng(0),
                     start_pose=(1.0, 0.75, math.pi), max_steps=10)
    # two steps reach the wall; the other eight are bumps, each 0.25 m / 0.2 m/s spent at idle power
    assert run["outcome"] == "timeout" and run["moves"] == 10 and run["bumps"] == 8
    assert run["metres"] == pytest.approx(0.5)
    assert run["seconds"] == pytest.approx(10 * 0.25 / kr.SIM.speed_mps)
    bump_wh = kr.SIM.idle_w * 0.25 / kr.SIM.speed_mps / 3600.0
    assert run["energy_wh"] == pytest.approx(0.5 * kr.SIM.drive_wh_per_m + 8 * bump_wh)


def test_a_robot_stuck_against_a_wall_runs_its_battery_flat():
    run = drive_home(corridor_home(energy_wh=0.01), Stuck(LOST_AT_EAST_END), rng=np.random.default_rng(0),
                     start_pose=(1.0, 0.75, math.pi))
    # 0.005 Wh to reach the wall, then 1/720 Wh a bump: the fourth bump passes 0.01 Wh
    assert run["outcome"] == "battery_dead" and run["moves"] == 6 and run["bumps"] == 4


def test_stopping_where_it_wrongly_thinks_the_dock_is_is_a_false_dock():
    home = corridor_home()
    run = drive_home(home, Stuck((0.75, 0.75, math.pi)), rng=np.random.default_rng(0))
    assert run["outcome"] == "false_dock" and run["moves"] == 0
    assert run["spread_at_stop_m"] is None  # this localiser has no get_spread


def test_the_particle_spread_is_recorded_when_the_robot_stops_at_what_it_takes_for_the_dock():
    run = drive_home(corridor_home(), Spread((0.75, 0.75, math.pi)), rng=np.random.default_rng(0))
    assert run["outcome"] == "false_dock" and run["spread_at_stop_m"] == pytest.approx(0.5)  # hypot(0.3, 0.4)
    lost = drive_home(corridor_home(energy_wh=0.01), Spread(LOST_AT_EAST_END), rng=np.random.default_rng(0),
                      start_pose=(1.0, 0.75, math.pi))
    assert lost["outcome"] == "battery_dead" and lost["spread_at_stop_m"] is None  # it never stopped at a dock


def test_a_filter_that_lost_every_particle_ends_the_run():
    home = corridor_home()
    pf = Failing(initial_pose(home), "all hypotheses lost; inject particles before retrying")
    run = drive_home(home, pf, rng=np.random.default_rng(0))
    assert run["outcome"] == "filter_failed" and run["moves"] == 1


def test_any_other_filter_error_is_not_hidden():
    home = corridor_home()
    with pytest.raises(ValueError, match="something else"):
        drive_home(home, Failing(initial_pose(home), "something else"), rng=np.random.default_rng(0))


def test_the_kidnap_moves_the_robot_but_is_never_reported_as_odometry():
    home = HomeRun(world=LONG, known=LONG.copy(), start=(1, 19), dock=(1, 1), energy_wh=5.0)
    pf = DeadReckoning(initial_pose(home))
    kidnap = Kidnap(after_m=1.0, pose=(6.25, 0.75, math.pi))
    run = drive_home(home, pf, rng=np.random.default_rng(0), kidnap=kidnap, max_steps=12)
    assert run["kidnap_scan"] == 4  # after 4 steps of 0.25 m
    assert run["jump_m"] == pytest.approx(9.75 - 1.0 - 6.25, abs=0.01)  # steering by a noisy estimate
    assert max(abs(f) for f, _, _ in pf.odometry) < 0.3  # no 2.5 m jump in the odometry
    # dead reckoning still believes it is where it was before the kidnap, 2.5 m further east
    assert run["errors"][-1][0] == pytest.approx(2.5, abs=0.2)
    assert run["metres_after_kidnap"] == pytest.approx(run["metres"] - 1.0)
    # driving, plus the small turns that correct the odometry noise
    drive_wh = run["metres_after_kidnap"] * kr.SIM.drive_wh_per_m
    assert drive_wh <= run["energy_after_kidnap_wh"] <= 1.02 * drive_wh


def test_only_a_robot_told_of_the_kidnap_resets_its_filter_once_when_it_happens():
    home = HomeRun(world=LONG, known=LONG.copy(), start=(1, 19), dock=(1, 1), energy_wh=5.0)
    kidnap = Kidnap(after_m=1.0, pose=(6.25, 0.75, math.pi))
    for tell, resets in ((True, [4]), (False, [])):
        pf = Resettable(initial_pose(home))
        run = drive_home(home, pf, rng=np.random.default_rng(0), kidnap=kidnap, tell=tell, max_steps=12)
        assert pf.resets == resets and run["kidnap_scan"] == 4
    pf = Resettable(initial_pose(home))
    drive_home(home, pf, rng=np.random.default_rng(0), tell=True, max_steps=12)  # no kidnap: nothing to tell
    assert pf.resets == []


def test_with_a_localiser_every_step_gets_one_scan_and_records_its_error():
    home = corridor_home()
    pf = DeadReckoning(initial_pose(home))
    run = drive_home(home, pf, rng=np.random.default_rng(0))
    assert pf.updates == run["moves"] == len(run["errors"]) == len(run["injected"])
    assert run["outcome"] == "docked"


# ------------------------------------------------------------------ kidnap and recovery

def test_choose_kidnap_drops_the_robot_on_free_floor_far_from_the_halfway_point():
    home = HomeRun(world=HALL, known=HALL.copy(), start=(8, 14), dock=(1, 1), energy_wh=1.0)
    plan = OccupancyGrid(HALL, RES)
    length = (len(kr.astar(plan, home.start, home.dock)) - 1) * RES
    kidnap = choose_kidnap(home, np.random.default_rng(3))
    assert kidnap.after_m == pytest.approx(kr.KIDNAP_AT * length)
    cell = plan.world_to_cell(kidnap.pose[0], kidnap.pose[1])
    assert HALL[cell] == FREE and kidnap.pose[:2] == pytest.approx(centre(cell))
    path = kr.astar(plan, home.start, home.dock)
    half = centre(path[(len(path) - 1) // 2])
    assert math.dist(kidnap.pose[:2], half) >= kr.MIN_JUMP_M
    assert -math.pi <= kidnap.pose[2] < math.pi
    assert choose_kidnap(home, np.random.default_rng(3)) == kidnap
    assert len({choose_kidnap(home, np.random.default_rng(s)).pose for s in range(10)}) > 1


def test_choose_kidnap_refuses_a_map_with_nowhere_far_enough():
    with pytest.raises(ValueError, match="MIN_JUMP_M"):
        choose_kidnap(HomeRun(world=CORRIDOR, known=CORRIDOR.copy(), start=(1, 7), dock=(1, 1), energy_wh=1.0),
                      np.random.default_rng(0))


@pytest.mark.parametrize("errors, docked, expected", [
    ([(1.0, 90.0)] * 3 + [(0.1, 5.0)] * 5, False, 8),      # 3 bad scans, then 5 good: counted to the 5th
    ([(0.1, 5.0)] * 4, False, None),                        # only 4 good scans and the run did not dock
    ([(0.1, 5.0)] * 4, True, 4),                            # docked before a 5th scan
    ([(0.1, 5.0), (0.4, 5.0)] * 5, True, None),             # never 5 in a row, and the last is bad
    ([(0.3, 15.0)] * 5, False, 5),                          # the limits count as right
    ([(0.1, 16.0)] * 6, True, None),                        # heading off
])
def test_relocalised_after_counts_scans_from_the_kidnap(errors, docked, expected):
    before = [(0.05, 1.0)] * 7
    assert relocalised_after(before + errors, len(before), docked) == expected


@pytest.mark.parametrize("errors, lost", [
    ([], False),                                            # no scan at all
    ([(0.1, 5.0), (1.0, 90.0), (0.2, 5.0)], False),         # 1 m is not more than LOST_M
    ([(0.1, 5.0), (1.01, 5.0), (0.2, 5.0)], True),          # once above 1 m is enough, even if it comes back
])
def test_lost_track_is_a_position_error_above_lost_m_at_any_scan(errors, lost):
    assert kr.LOST_M == 1.0 and kr.lost_track(errors) is lost


# ------------------------------------------------------------------ the team's filters in the loop

def test_make_filter_uses_the_team_filters_around_the_start_pose():
    grid = OccupancyGrid(refine(HALL, 2), RES / 2)
    pose = (2.0, 2.0, 0.5)
    filters = {m: make_filter(m, grid, pose, 200, seed=4) for m in kr.METHODS}
    assert isinstance(filters["none"], ParticleFilter) and filters["none"].random_injection is False
    assert isinstance(filters["fixed"], ParticleFilter) and filters["fixed"].random_injection is True
    assert isinstance(filters["augmented"], AugmentedParticleFilter)
    assert isinstance(filters[kr.EXCL], AugmentedParticleFilter)
    assert isinstance(filters[kr.RESET], AugmentedParticleFilter)  # augmented MCL, told of the kidnap
    # augmented and reset are Table 8.3; augmented_excl is the variant that leaves fresh particles out of w_avg
    assert filters["augmented"].exclude_injected is False and filters[kr.RESET].exclude_injected is False
    assert filters[kr.EXCL].exclude_injected is True
    for pf in filters.values():
        assert pf.max_range == kr.MAX_RANGE
        assert np.abs(pf.particles[:, :2] - pose[:2]).max() < 0.5
        assert (pf.particles == filters["none"].particles).all()  # the same start for every method
    with pytest.raises(ValueError, match="method"):
        make_filter("magic", grid, pose, 200, seed=4)


def test_the_counting_filter_counts_every_injected_particle():
    grid = OccupancyGrid(refine(HALL, 2), RES / 2)
    pf = make_filter("fixed", grid, (2.0, 2.0, 0.0), 200, seed=1)
    assert pf.inject_random(0.05) == 10 and pf.injected_total == 10
    pf.inject_random(1.0)
    assert pf.injected_total == 210


@pytest.mark.parametrize("method", kr.METHODS)
def test_without_a_kidnap_every_filter_steers_the_robot_home(method):
    home = HomeRun(world=RING, known=RING.copy(), start=(4, 10), dock=(1, 1), energy_wh=1.0)
    grid = OccupancyGrid(refine(RING, 2), RES / 2)
    pf = make_filter(method, grid, initial_pose(home), 300, seed=2)
    run = drive_home(home, pf, rng=np.random.default_rng(2))
    assert run["outcome"] == "docked"
    assert max(e for e, _ in run["errors"]) < 0.3


# ------------------------------------------------------------------ buildings and results

def test_capture_returns_takes_the_moment_the_robot_sets_off_home_with_the_target():
    homes, tried, left_out = capture_returns(3, seed=0)
    assert len(homes) == 3 and tried >= 3 + left_out
    capacity = kr.SIM.battery_wh["medium"]
    for home in homes:
        assert home.known[home.start] == FREE and home.known[home.dock] == FREE
        assert home.world[home.start] == FREE
        assert 0 < home.energy_wh <= capacity
        assert kr.can_get_home(home)
        assert home.known[home.target] != UNKNOWN  # the robot has seen the target
        assert (home.known == UNKNOWN).any()  # a partly explored building
        known = home.known != UNKNOWN
        assert (home.known[known] == home.world[known]).all()  # the map only holds what is true
    assert len({h.episode for h in homes}) == 3
    again, _, _ = capture_returns(3, seed=0)
    assert [(h.start, h.energy_wh) for h in again] == [(h.start, h.energy_wh) for h in homes]


def test_capture_returns_says_when_too_few_episodes_find_the_target():
    with pytest.raises(RuntimeError, match="found the target"):
        capture_returns(5, seed=0, max_episodes=2)


def test_a_return_the_battery_cannot_cover_even_knowing_the_pose_is_left_out():
    # the corridor home needs 2.75 m x 0.01 Wh/m = 0.0275 Wh
    assert kr.can_get_home(corridor_home(energy_wh=0.03))
    assert not kr.can_get_home(corridor_home(energy_wh=0.02))


def test_a_return_that_never_reaches_the_dock_is_left_out_whatever_the_battery():
    # a wall between the robot and the dock: knowing its pose, it pushes against the wall until the step
    # limit, which costs only idle power, far less than the battery left
    walled = grid_from("""
    #########
    #..#....#
    #########
    """)
    home = HomeRun(world=walled, known=walled.copy(), start=(1, 7), dock=(1, 1), energy_wh=100.0)
    run = drive_home(home, rng=np.random.default_rng(0), budget_wh=math.inf)
    assert run["outcome"] == "timeout" and run["energy_wh"] < home.energy_wh
    assert not kr.can_get_home(home)


def test_capture_returns_skips_and_counts_the_returns_left_out(monkeypatch):
    # the first three test-split episodes all find the target; pretend the first cannot get home
    monkeypatch.setattr(kr, "can_get_home", lambda home, max_steps: home.episode != 0)
    homes, tried, left_out = capture_returns(2, seed=0)
    assert [h.episode for h in homes] == [1, 2] and left_out == 1 and tried == 3


def test_capture_returns_can_start_at_a_later_map(monkeypatch):
    limits = []
    monkeypatch.setattr(kr, "can_get_home", lambda home, max_steps: limits.append(max_steps) or True)
    homes, tried, left_out = capture_returns(2, seed=0, first_episode=10, max_steps=120)
    assert all(h.episode >= 10 for h in homes) and left_out == 0
    assert tried == homes[-1].episode - 10 + 1  # every map from 10 up to the last one used was tried
    assert limits == [120, 120]  # a return is judged with the step limit the runs will have


def test_the_recorder_keeps_only_a_return_with_the_target_found():
    env = kr._ReturnRecorder(kr.Sim2DConfig(), n_actions=4)
    env.reset(seed=1)
    env._go_home(found=False)  # sent home without the target: not a return to test
    assert env.home_run is None
    env.reset(seed=1)
    env._go_home(found=True)
    assert env.home_run is not None


def test_run_building_pairs_every_method_on_the_same_kidnap():
    home = HomeRun(world=ASYM, known=ASYM.copy(), start=(8, 14), dock=(1, 1), energy_wh=1.0)
    rows = run_building(kr.Task(home=home, index=0, seed=0, particles=300, max_steps=300, repeat=1))
    assert [(r["method"], r["condition"]) for r in rows] == [
        (m, c) for m in kr.METHODS for c in kr.CONDITIONS if (m, c) != (kr.RESET, "control")]
    by = {(r["method"], r["condition"]): r for r in rows}
    kidnapped = [r for r in rows if r["condition"] == "kidnapped"]
    assert len({(r["kidnap_after_m"], r["kidnap_x"], r["kidnap_y"], r["oracle_wh"]) for r in kidnapped}) == 1
    assert all(r["kidnap_happened"] is True and r["survivable"] is True for r in kidnapped)
    assert all(r["outcome"] in kr.OUTCOMES for r in rows)
    for r in rows:
        if r["condition"] == "control":
            assert r["outcome"] == "docked"  # never kidnapped, so every filter gets home
            assert r["relocalised"] == "" and r["extra_wh"] == "" and r["kidnap_x"] == ""
            assert r["kidnap_happened"] == "" and r["survivable"] == ""
        elif r["outcome"] == "docked":
            assert r["extra_wh"] == pytest.approx(r["energy_after_kidnap_wh"] - r["oracle_wh"])
            assert r["relocalised"] is True and r["jump_m"] >= kr.MIN_JUMP_M - 0.5
        stopped = r["outcome"] in ("docked", "false_dock")
        assert (r["spread_at_stop_m"] != "") == stopped and (not stopped or r["spread_at_stop_m"] >= 0)
    # augmented MCL finds its way home here (in 8 of repeats 0-9, as does augmented_excl); plain MCL never
    # does. Fixed injection docks in 4 of them and the reset in 2, so their outcome is not checked
    assert by[("augmented", "kidnapped")]["docked"] and not by[("none", "kidnapped")]["docked"]
    # every pair of runs is the same until the kidnap: same particles, noise and steering
    for method in ("none", "fixed", "augmented", kr.EXCL):
        k = by[(method, "kidnapped")]["_kidnap_scan"]
        assert k > 0 and by[(method, "kidnapped")]["_errors"][:k] == by[(method, "control")]["_errors"][:k]
    k = by[(kr.RESET, "kidnapped")]["_kidnap_scan"]
    assert by[(kr.RESET, "kidnapped")]["_errors"][:k] == by[("augmented", "kidnapped")]["_errors"][:k]
    assert by[(kr.RESET, "kidnapped")]["_errors"][k:] != by[("augmented", "kidnapped")]["_errors"][k:]
    # plain MCL never injects; fixed injection never stops; augmented MCL injects only once lost
    assert by[("none", "kidnapped")]["injected_before"] == by[("none", "kidnapped")]["injected_after"] == 0
    assert by[("fixed", "control")]["injected_before"] > 0 and by[("fixed", "control")]["injected_after"] == 0
    assert by[("fixed", "kidnapped")]["injected_before"] > 0 and by[("fixed", "kidnapped")]["injected_after"] > 0
    assert by[("augmented", "control")]["injected_before"] == 0
    assert by[("augmented", "kidnapped")]["injected_before"] == 0
    assert by[("augmented", "kidnapped")]["injected_after"] > 0


def test_the_variant_runs_on_the_same_kidnap_particles_and_noise_as_augmented():
    home = HomeRun(world=ASYM, known=ASYM.copy(), start=(8, 14), dock=(1, 1), energy_wh=1.0)
    rows = run_building(kr.Task(home=home, index=0, seed=0, particles=300, max_steps=300, repeat=1))
    by = {(r["method"], r["condition"]): r for r in rows}
    assert (kr.EXCL, "kidnapped") in by and (kr.EXCL, "control") in by
    aug, excl = by[("augmented", "kidnapped")], by[(kr.EXCL, "kidnapped")]
    assert [aug[k] for k in ("kidnap_after_m", "kidnap_x", "kidnap_y", "oracle_wh", "survivable")] == [
        excl[k] for k in ("kidnap_after_m", "kidnap_x", "kidnap_y", "oracle_wh", "survivable")]
    # the two filters differ only once particles have been injected, and here none are before the kidnap
    k = aug["_kidnap_scan"]
    assert aug["injected_before"] == excl["injected_before"] == 0
    assert excl["_kidnap_scan"] == k and excl["_errors"][:k] == aug["_errors"][:k]
    assert excl["_errors"][k:] != aug["_errors"][k:] and excl["injected_after"] != aug["injected_after"]
    assert by[(kr.EXCL, "control")]["_errors"] == by[("augmented", "control")]["_errors"]


def test_a_run_without_a_kidnap_that_loses_track_is_counted(monkeypatch):
    # a localiser that always places the robot 1.5 m north of where it is: lost, though never kidnapped
    class OffBy(Resettable):
        def estimate(self):
            x, y, theta = self.pose
            return x, y + 1.5, theta

    monkeypatch.setattr(kr, "make_filter", lambda method, grid, pose, n, seed: OffBy(pose))
    monkeypatch.setattr(kr, "choose_kidnap", lambda home, rng: Kidnap(after_m=1.0, pose=(3.75, 0.75, math.pi)))
    rows = run_building(kr.Task(home=corridor_home(), index=0, seed=0, particles=50, max_steps=30))
    for r in rows:
        if r["condition"] == "control":
            assert r["lost"] is True and r["max_error_m"] == pytest.approx(1.5, abs=0.2)
        else:
            assert r["lost"] == ""  # only runs without a kidnap count
    monkeypatch.setattr(kr, "make_filter", lambda method, grid, pose, n, seed: Resettable(pose))
    rows = run_building(kr.Task(home=corridor_home(), index=0, seed=0, particles=50, max_steps=30))
    assert all(r["lost"] is False for r in rows if r["condition"] == "control")


def test_each_repeat_of_a_building_gets_its_own_kidnap_particles_and_noise():
    home = HomeRun(world=ASYM, known=ASYM.copy(), start=(8, 14), dock=(1, 1), energy_wh=1.0)
    runs = [run_building(kr.Task(home=home, index=3, seed=0, particles=100, max_steps=40, repeat=r))
            for r in (0, 1, 0)]
    for rows, repeat in zip(runs, (0, 1, 0)):
        assert all(row["building"] == 3 and row["repeat"] == repeat for row in rows)

    def kidnap(rows):
        return {(r["kidnap_x"], r["kidnap_y"]) for r in rows if r["condition"] == "kidnapped"}

    def control(rows):
        return next(r for r in rows if (r["method"], r["condition"]) == ("augmented", "control"))

    assert len(kidnap(runs[0])) == len(kidnap(runs[1])) == 1 and kidnap(runs[0]) != kidnap(runs[1])
    assert control(runs[0])["_errors"] != control(runs[1])["_errors"]  # other particles and noise
    assert [r["_errors"] for r in runs[0]] == [r["_errors"] for r in runs[2]]  # a repeat can be re-run


def test_each_repeat_draws_its_own_particles_and_its_own_noise(monkeypatch):
    home = HomeRun(world=ASYM, known=ASYM.copy(), start=(8, 14), dock=(1, 1), energy_wh=1.0)
    seeds, make = [], kr.make_filter
    monkeypatch.setattr(kr, "make_filter",
                        lambda method, grid, pose, n, seed: seeds.append(seed) or make(method, grid, pose, n, seed))
    for repeat in (0, 1):
        run_building(kr.Task(home=home, index=3, seed=0, particles=50, max_steps=5, repeat=repeat))
    half = len(seeds) // 2
    assert len(set(seeds[:half])) == len(set(seeds[half:])) == 1  # within a repeat, every method: the same
    assert seeds[0] != seeds[half]
    # a localiser that ignores its seed: a control run then changes from repeat to repeat only by its noise
    monkeypatch.setattr(kr, "make_filter", lambda method, grid, pose, n, seed: DeadReckoning(pose))
    errors = [next(r["_errors"] for r in run_building(kr.Task(home=home, index=3, seed=0, particles=50,
                                                                max_steps=20, repeat=repeat))
                   if r["condition"] == "control") for repeat in (0, 1)]
    assert errors[0] and errors[0] != errors[1]


def test_the_range_noise_setting_reaches_every_scan(monkeypatch):
    noises = []
    scan = kr.simulate_scan
    monkeypatch.setattr(kr, "simulate_scan", lambda *a, **k: noises.append(k["noise"]) or scan(*a, **k))
    home = corridor_home()
    drive_home(home, DeadReckoning(initial_pose(home)), rng=np.random.default_rng(0))
    assert noises and set(noises) == {None}  # None: the LDS-01's
    monkeypatch.setattr(kr, "choose_kidnap", lambda h, rng: Kidnap(after_m=100.0, pose=(3.75, 0.75, 0.0)))
    for noise in (0.0, 0.02):
        noises.clear()
        run_building(kr.Task(home=home, index=0, seed=0, particles=50, max_steps=5, range_noise=noise))
        assert noises and set(noises) == {noise}


def test_a_kidnap_the_battery_could_not_survive_even_knowing_the_pose_is_marked(monkeypatch):
    # 2.25 m west, then dropped at the far east end: 2.25 + 9.25 m = 0.115 Wh for a robot that knows its pose
    monkeypatch.setattr(kr, "choose_kidnap", lambda home, rng: Kidnap(after_m=2.25, pose=(10.25, 0.75, math.pi)))
    for energy_wh, survivable in ((0.06, False), (0.2, True)):
        home = HomeRun(world=LONG, known=LONG.copy(), start=(1, 10), dock=(1, 1), energy_wh=energy_wh)
        rows = run_building(kr.Task(home=home, index=0, seed=0, particles=100, max_steps=80))
        for r in rows:
            if r["condition"] == "kidnapped":
                assert r["survivable"] is survivable and r["kidnap_happened"] is True
                assert r["oracle_wh"] == pytest.approx(9.25 * kr.SIM.drive_wh_per_m)
            else:
                assert r["survivable"] == "" and r["oracle_wh"] == ""


def test_a_kidnapped_run_that_ends_before_the_kidnap_is_not_counted_as_a_recovery(monkeypatch):
    monkeypatch.setattr(kr, "choose_kidnap", lambda home, rng: Kidnap(after_m=100.0, pose=(3.75, 0.75, 0.0)))
    rows = run_building(kr.Task(home=corridor_home(), index=0, seed=0, particles=100, max_steps=60))
    for r in (r for r in rows if r["condition"] == "kidnapped"):
        assert r["kidnap_happened"] is False and r["survivable"] == "" and r["jump_m"] == ""
        assert r["relocalised"] == "" and r["extra_wh"] == "" and r["oracle_wh"] == ""
    summary = {(s["method"], s["condition"]): s for s in summarise(rows)}
    assert summary[("augmented", "kidnapped")]["kidnaps"] == 0
    assert summary[("augmented", "kidnapped")]["relocalised_rate"] == ""
    assert summary[("augmented", "kidnapped")]["survivable"] == 0
    assert summary[("augmented", "kidnapped")]["docked_survivable_rate"] == ""
    assert kr.paired_tests(rows)["augmented vs fixed, relocalised"]["pairs"] == 0
    # it docked before the kidnap came: reported apart, not as a kidnap outcome
    for method in kr.METHODS:
        s = summary[(method, "kidnapped")]
        assert s["runs"] == s["before_kidnap"] == 1
        assert s["docked"] == 0 and s["docked_rate"] == "" and s["docked_ci_low"] == ""
    control = summary[("augmented", "control")]
    assert control["docked"] == 1 and control["before_kidnap"] == ""
    assert kr.paired_tests(rows)["augmented vs fixed, docked"]["pairs"] == 0


def test_kidnap_outcomes_count_only_the_runs_the_kidnap_happened_to():
    # in building 0 every kidnapped run stopped at a wrong place before the kidnap came. Its kidnap was
    # survivable for a robot that knows its pose, which drives without the filter's mistakes
    early = {"kidnap_happened": False, "outcome": "false_dock", "docked": False, "survivable": True,
             "spread_at_stop_m": 0.9, "bumps": 1000, "injected_before": 7777, "injected_after": 0,
             "relocalised": "", "extra_wh": "", "extra_s": "", "scans_to_relocalise": ""}
    rows = [dict(r, **early) if r["condition"] == "kidnapped" and r["building"] == 0 else r
            for r in synthetic_rows()]
    summary = {(s["method"], s["condition"]): s for s in summarise(rows)}
    aug = summary[("augmented", "kidnapped")]
    assert aug["runs"] == 10 and aug["buildings"] == 10 and aug["kidnaps"] == 9
    assert aug["before_kidnap"] == 1 and aug["before_kidnap_outcomes"] == "false_dock 1"
    # buildings 1-9 only: docked in 1-7, a battery_dead (8) and a false dock (9, spread 0.5 m)
    assert aug["docked"] == 7 and aug["docked_rate"] == pytest.approx(7 / 9)
    assert (aug["false_dock"], aug["battery_dead"]) == (1, 1)
    assert aug["median_spread_false_dock_m"] == pytest.approx(0.5) and aug["false_docks_over_gate"] == 1
    assert aug["median_bumps"] == pytest.approx(25.0)  # median of 1, 4 ... 81
    assert aug["mean_injected_before"] == 0.0
    assert aug["survivable"] == 8 and aug["docked_survivable"] == 7  # buildings 1-8
    assert summary[("augmented", "control")]["docked"] == 10
    assert summary[("augmented", "control")]["before_kidnap_outcomes"] == ""
    docked = kr.paired_tests(rows)["augmented vs fixed, docked"]
    assert (docked["buildings"], docked["pairs"]) == (9, 9)


def test_intervals_treat_buildings_not_repeats_as_independent(monkeypatch):
    rows = [dict(r, repeat=k) for k in range(3) for r in synthetic_rows()]
    calls = []
    monkeypatch.setattr(kr, "cluster_bootstrap_median",
                        lambda groups: calls.append(sorted(len(g) for g in groups)) or (0.0, 1.0))
    summary = {(s["method"], s["condition"]): s for s in summarise(rows)}
    aug = summary[("augmented", "kidnapped")]
    assert aug["runs"] == 30 and aug["docked"] == 24 and aug["docked_rate"] == pytest.approx(0.8)
    # n is the 10 buildings, not the 30 runs
    assert (aug["docked_ci_low"], aug["docked_ci_high"]) == pytest.approx(kr.wilson(8, 10))
    assert (aug["relocalised_ci_low"], aug["relocalised_ci_high"]) == pytest.approx(kr.wilson(8, 10))
    assert (aug["docked_survivable_ci_low"], aug["docked_survivable_ci_high"]) == pytest.approx(kr.wilson(8, 9))
    assert summary[("augmented", "control")]["docked_ci_low"] == pytest.approx(kr.wilson(10, 10)[0])
    fixed = summary[("fixed", "control")]
    assert fixed["lost_without_kidnap"] == 6 and (fixed["lost_ci_low"], fixed["lost_ci_high"]) == pytest.approx(
        kr.wilson(2, 10))
    # medians resample whole buildings, 3 runs each: scans to relocalise, then extra energy, for fixed
    # (6 buildings where it docked) and augmented (8)
    assert calls == [[3] * 6, [3] * 6, [3] * 8, [3] * 8]


def test_median_intervals_resample_whole_buildings():
    # a run-level bootstrap almost never draws the one 100 five times in ten; resampling buildings
    # draws the second building alone in a quarter of the resamples
    assert kr.bootstrap_median([1.0] * 9 + [100.0]) == (1.0, 1.0)
    assert kr.cluster_bootstrap_median([[1.0] * 9, [100.0]]) == (1.0, 100.0)
    one_each = kr.cluster_bootstrap_median([[v] for v in range(20)])
    assert 5 <= one_each[0] < 9.5 < one_each[1] <= 14  # one run per building: the usual bootstrap
    assert all(math.isnan(v) for v in kr.cluster_bootstrap_median([]))


def test_paired_tests_count_buildings_not_runs():
    # two repeats in each of four buildings. Docked: augmented in both runs of buildings 0, 1 and 3 and
    # once in building 2; fixed once in building 0, never in building 1, twice in buildings 2 and 3
    docked = {0: ((True, True), (True, False)), 1: ((True, True), (False, False)),
              2: ((False, True), (True, True)), 3: ((True, True), (True, True))}
    # extra energy of the runs where both docked: (augmented, fixed)
    extra = {(0, 0): (0.1, 0.3), (2, 1): (0.5, 0.2), (3, 0): (0.1, 0.2), (3, 1): (0.1, 0.6)}
    rows = []
    for b, (aug, fixed) in docked.items():
        for k in range(2):
            for i, (method, ok) in enumerate((("augmented", aug[k]), ("fixed", fixed[k]))):
                rows.append({"building": b, "repeat": k, "method": method, "condition": "kidnapped",
                             "docked": ok, "relocalised": ok, "kidnap_happened": True,
                             "extra_wh": extra[(b, k)][i] if (b, k) in extra else ""})
    tests = kr.paired_tests(rows)
    t = tests["augmented vs fixed, docked"]
    assert (t["buildings"], t["pairs"], t["first_better"], t["second_better"]) == (4, 8, 2, 1)
    assert t["effect"] == pytest.approx((0.5 + 1.0 - 0.5 + 0.0) / 4)  # the mean over buildings of each one's mean
    assert t["p_value"] == pytest.approx(1.0)  # sign test: 2 buildings against 1
    e = tests["augmented vs fixed, extra_wh"]
    assert (e["buildings"], e["pairs"], e["first_better"], e["second_better"]) == (3, 4, 2, 1)
    # building 3's two runs give one value, their mean -0.3: the median of -0.2, +0.3 and -0.3 is -0.2
    # (over the four runs it would be -0.15)
    assert e["effect"] == pytest.approx(-0.2)


def synthetic_rows():
    """10 buildings: augmented docks in 0-7, fixed in 0-5, none never; building 9's kidnap is not survivable."""
    rows = []
    for b in range(10):
        for method, docked_until in (("none", 0), ("fixed", 6), ("augmented", 8)):
            for condition in kr.CONDITIONS:
                docked = condition == "control" or b < docked_until
                outcome = "docked" if docked else ("false_dock" if b % 2 else "battery_dead")
                # one large extra energy (building 7), so a mean and a median differ; fixed uses 0.01 Wh more,
                # 0.5 Wh more in building 0
                extra = (2.0 if b == 7 else (b + 1) / 20) + (0.0 if method != "fixed" else 0.5 if b == 0 else 0.01)
                rows.append({
                    "building": b, "repeat": 0, "method": method, "condition": condition, "outcome": outcome,
                    "docked": docked, "relocalised": "" if condition == "control" else docked,
                    "kidnap_happened": "" if condition == "control" else True,
                    "survivable": "" if condition == "control" else b < 9,
                    "spread_at_stop_m": (0.05 if outcome == "docked" else
                                         (0.5 if b % 4 == 1 else 0.1) if outcome == "false_dock" else ""),
                    "bumps": b * b,
                    "scans_to_relocalise": "" if condition == "control" or not docked else 10 + b,
                    "extra_wh": "" if condition == "control" or not docked else extra,
                    "extra_s": "" if condition == "control" or not docked else 20.0 * (b + 1),
                    "mean_error_m": 0.03 + 0.01 * b, "injected_before": 0, "injected_after": 5 * b,
                    "lost": "" if condition == "kidnapped" else method == "fixed" and b < 2,
                })
    return rows


def test_summarise_counts_the_runs_lost_without_a_kidnap():
    summary = {(s["method"], s["condition"]): s for s in summarise(synthetic_rows())}
    fixed = summary[("fixed", "control")]
    assert fixed["lost_without_kidnap"] == 2 and fixed["lost_rate"] == pytest.approx(0.2)
    assert (fixed["lost_ci_low"], fixed["lost_ci_high"]) == pytest.approx(kr.wilson(2, 10))
    assert summary[("augmented", "control")]["lost_without_kidnap"] == 0
    assert summary[("augmented", "control")]["lost_ci_low"] == 0.0
    assert summary[("augmented", "kidnapped")]["lost_without_kidnap"] == ""  # kidnapped runs: not counted


def test_summarise_counts_outcomes_with_intervals():
    summary = {(s["method"], s["condition"]): s for s in summarise(synthetic_rows())}
    aug = summary[("augmented", "kidnapped")]
    assert aug["runs"] == 10 and aug["docked"] == 8 and aug["docked_rate"] == pytest.approx(0.8)
    assert aug["docked_ci_low"] < 0.8 < aug["docked_ci_high"]
    assert aug["false_dock"] + aug["battery_dead"] == 2
    assert aug["kidnaps"] == 10 and aug["relocalised_rate"] == pytest.approx(0.8)
    # building 9's kidnap is not survivable, so among the survivable ones augmented docked 8 of 9
    assert aug["survivable"] == 9 and aug["docked_survivable"] == 8
    assert aug["docked_survivable_rate"] == pytest.approx(8 / 9)
    assert aug["docked_survivable_ci_low"] < 8 / 9 < aug["docked_survivable_ci_high"]
    assert aug["median_extra_wh"] == pytest.approx(0.225)  # median of 0.05 ... 0.35 and 2.0
    # extra energy above sim2d's 0.15 Wh shield margin: 0.20 ... 0.35 and 2.0 of the 8 docked runs
    assert aug["over_shield_margin"] == 5 and aug["docked_with_extra"] == 8
    assert aug["median_bumps"] == pytest.approx(20.5)  # median of 0, 1, 4 ... 81
    # the spread when it stopped: false docks of fixed in buildings 7 (0.1 m) and 9 (0.5 m)
    fixed = summary[("fixed", "kidnapped")]
    assert fixed["median_spread_false_dock_m"] == pytest.approx(0.3) and fixed["false_docks_over_gate"] == 1
    assert fixed["median_spread_docked_m"] == pytest.approx(0.05) and fixed["docked_over_gate"] == 0
    assert summary[("none", "kidnapped")]["median_extra_wh"] == ""
    assert summary[("none", "kidnapped")]["median_spread_docked_m"] == ""  # it never docked
    control = summary[("fixed", "control")]
    assert control["docked"] == 10
    assert control["median_error_m"] == pytest.approx(0.075)  # 0.03 ... 0.12
    assert control["relocalised"] == "" and control["survivable"] == ""  # only for kidnapped runs


def test_holm_adjusts_p_values_step_down_in_their_order():
    # sorted 0.01, 0.03, 0.04: x3 = 0.03, x2 = 0.06, x1 = 0.04 -> raised to 0.06
    assert kr.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert kr.holm([0.6, 0.6]) == [1.0, 1.0] and kr.holm([]) == []


def test_paired_tests_compare_methods_on_the_same_buildings():
    tests = kr.paired_tests(synthetic_rows())
    assert set(tests) == {f"{a} vs {b}, {m}" for a, b in kr.COMPARISONS for m in kr.PAIRED_MEASURES}
    docked = tests["augmented vs fixed, docked"]
    assert (docked["buildings"], docked["pairs"], docked["first_better"], docked["second_better"]) == (10, 10, 2, 0)
    assert docked["p_value"] == pytest.approx(0.5)
    assert docked["effect"] == pytest.approx(0.2)  # docking rate 0.8 - 0.6
    assert docked["effect_ci_low"] <= 0.2 <= docked["effect_ci_high"]
    # extra energy, on the 6 buildings where both docked: augmented used less in every one, 0.01 Wh less in 5
    extra = tests["augmented vs fixed, extra_wh"]
    assert (extra["pairs"], extra["first_better"], extra["second_better"]) == (6, 6, 0)
    assert extra["effect"] == pytest.approx(-0.01) and extra["p_value"] == pytest.approx(2 / 2 ** 6)
    assert extra["effect_ci_low"] - 1e-12 <= extra["effect"] <= extra["effect_ci_high"] + 1e-12
    assert tests["augmented vs none, docked"]["p_value"] == pytest.approx(2 / 2 ** 8)
    assert (kr.EXCL, "augmented") in kr.COMPARISONS and ("augmented", "fixed") in kr.COMPARISONS
    # a comparison without paired runs is no test: plain MCL never docked when kidnapped, and these rows
    # have no reset or augmented_excl runs
    for name in ("fixed vs none, extra_wh", f"{kr.RESET} vs augmented, docked", f"{kr.EXCL} vs augmented, docked"):
        absent = tests[name]
        assert absent["pairs"] == 0 and absent["effect"] == ""
        assert absent["p_value"] == "" and absent["p_holm"] == ""
    # Holm over the 7 tests with paired runs only: the smallest p (2/256, twice) is multiplied by 7
    tested = [t for t in tests.values() if t["p_value"] != ""]
    assert len(tested) == 7
    assert [t["p_holm"] for t in tested] == pytest.approx(kr.holm([t["p_value"] for t in tested]))
    assert tests["augmented vs none, docked"]["p_holm"] == pytest.approx(7 * 2 / 2 ** 8)
    assert all(t["p_holm"] >= t["p_value"] for t in tested)


SMALL = ["--buildings", "2", "--repeats", "2", "--particles", "120", "--max-steps", "80"]


def test_main_writes_every_result_file(tmp_path):
    out = tmp_path / "results"
    assert kr.main([*SMALL, "--workers", "1", "--out", str(out)]) == 0
    with open(out / "trials.csv") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2 * 2 * (len(kr.METHODS) * len(kr.CONDITIONS) - 1)  # no control run for reset
    assert {(r["building"], r["repeat"]) for r in rows} == {("0", "0"), ("0", "1"), ("1", "0"), ("1", "1")}
    assert all(int(r["episode"]) >= kr.FIRST_EPISODE for r in rows)  # maps no other experiment has used
    assert not any(name.startswith("_") for name in rows[0])
    config = json.loads((out / "config.json").read_text())
    assert config["buildings"] == 2 and config["repeats"] == 2 and config["particles"] == 120
    assert config["first_episode"] == kr.FIRST_EPISODE and "git_commit" in config
    assert config["kidnap_at"] == kr.KIDNAP_AT and config["n_beams"] == kr.N_BEAMS
    assert config["returns_left_out"] >= 0 and "paired_tests" in config
    # everything needed to repeat the run: versions, platform, every sim2d setting, uncommitted changes
    assert config["numpy"] == np.__version__ and config["python"].count(".") == 2
    assert config["platform"] == platform.platform() and config["machine"] == platform.machine()
    assert config["sim2d"] == kr.SIM.to_dict() and "git_dirty" in config
    assert config["range_noise"]["model"] == "LDS-01" and "LDS-01 range noise" in (out / "summary.md").read_text()
    summary = (out / "summary.md").read_text()
    assert "# Kidnapped on the way home" in summary and "augmented" in summary
    assert "2 repeats" in summary and "told of the kidnap" in summary and "before the kidnap" in summary
    assert platform.platform() in summary
    assert kr.EXCL in summary and "Lost track" in summary and "tests with paired runs" in summary
    with open(out / "summary.csv") as f:
        table = list(csv.DictReader(f))
    assert {"lost_without_kidnap", "lost_rate", "lost_ci_low", "lost_ci_high"} <= set(table[0])
    assert {(s["method"], s["condition"]) for s in table} == {
        (m, c) for m in kr.METHODS for c in kr.CONDITIONS if (m, c) != (kr.RESET, "control")}
    assert {"lost", "max_error_m"} <= set(rows[0])
    assert config["lost_m"] == kr.LOST_M


@pytest.mark.parametrize("flag, value", [("--buildings", "0"), ("--repeats", "0"), ("--first-episode", "-1")])
def test_main_refuses_settings_that_make_no_runs(tmp_path, flag, value):
    with pytest.raises(SystemExit):
        kr.main([*SMALL, flag, value, "--out", str(tmp_path / "results")])


def test_the_default_command_is_the_documented_run():
    # the committed results' README gives "python -m experiments.kidnap_return --plots"
    args = kr.build_parser().parse_args(["--plots"])
    assert (args.buildings, args.repeats, args.first_episode, args.seed) == (100, 5, kr.FIRST_EPISODE, 0)
    assert (args.particles, args.max_steps, args.range_noise, args.out) == (
        kr.PARTICLES, kr.MAX_STEPS, None, kr.DEFAULT_OUT)
    assert kr.FIRST_EPISODE == 10000  # experiments/results/README.md: a new test uses maps from 10000 on


def test_main_can_use_a_constant_range_noise_and_refuses_a_negative_one(tmp_path):
    out = tmp_path / "results"
    assert kr.main([*SMALL, "--workers", "1", "--range-noise", "0.02", "--out", str(out)]) == 0
    assert json.loads((out / "config.json").read_text())["range_noise"] == {"model": "constant", "std_m": 0.02}
    assert "range noise 0.02 m" in (out / "summary.md").read_text()
    with pytest.raises(SystemExit):
        kr.main([*SMALL, "--range-noise", "-0.01", "--out", str(out)])


def test_git_dirty_sees_changed_tracked_files_but_not_new_ones(tmp_path, monkeypatch):
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    monkeypatch.chdir(tmp_path)
    assert kr.git_dirty() is None  # not a git checkout
    git = ["git", "-c", "user.name=test", "-c", "user.email=test@example.com"]
    subprocess.run([*git, "init", "-q"], check=True)
    (tmp_path / "a.txt").write_text("1")
    subprocess.run([*git, "add", "a.txt"], check=True)
    subprocess.run([*git, "commit", "-q", "-m", "first"], check=True)
    (tmp_path / "trials.csv").write_text("new")  # a new, untracked file (like the results): not a change
    assert kr.git_dirty() is False
    (tmp_path / "a.txt").write_text("2")
    assert kr.git_dirty() is True


def test_the_results_do_not_depend_on_the_number_of_workers(tmp_path):
    for workers in ("1", "2"):
        assert kr.main([*SMALL, "--workers", workers, "--out", str(tmp_path / workers)]) == 0
    assert (tmp_path / "1" / "trials.csv").read_text() == (tmp_path / "2" / "trials.csv").read_text()


class RecordingPool:
    """Stands in for ProcessPoolExecutor: records its context and runs the work in this process."""
    contexts = []

    def __init__(self, max_workers=None, mp_context=None):
        RecordingPool.contexts.append(mp_context)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def map(self, fn, *iterables, **kwargs):
        return map(fn, *iterables)


def test_workers_are_spawned_not_forked(tmp_path, monkeypatch):
    # fork() copies a process that may already run threads (numpy's, torch's) and can deadlock; spawn is
    # also what macOS uses, so every platform runs the work the same way
    RecordingPool.contexts.clear()
    monkeypatch.setattr(kr, "ProcessPoolExecutor", RecordingPool)
    assert kr.main([*SMALL, "--buildings", "1", "--repeats", "1", "--workers", "2",
                    "--out", str(tmp_path / "results")]) == 0
    assert len(RecordingPool.contexts) == 1 and RecordingPool.contexts[0].get_start_method() == "spawn"


def test_plot_draws_every_figure(tmp_path):
    pytest.importorskip("matplotlib")
    home = HomeRun(world=HALL, known=HALL.copy(), start=(8, 14), dock=(1, 1), energy_wh=1.0)
    rows = run_building(kr.Task(home=home, index=0, seed=0, particles=150, max_steps=60))
    assert kr.plot(tmp_path, rows)
    for name in ("outcomes.png", "relocalised.png", "error.png", "extra_energy.png"):
        assert (tmp_path / name).stat().st_size > 0


def test_every_filter_is_built_on_the_robots_own_map_not_the_true_building(monkeypatch):
    known = ASYM.copy()
    known[1:3, 8:15] = UNKNOWN  # a room the robot has not seen, away from its way home
    home = HomeRun(world=ASYM, known=known, start=(8, 14), dock=(1, 1), energy_wh=1.0)
    grids, make = [], kr.make_filter
    monkeypatch.setattr(kr, "make_filter",
                        lambda method, grid, pose, n, seed: grids.append(grid) or make(method, grid, pose, n, seed))
    run_building(kr.Task(home=home, index=0, seed=0, particles=50, max_steps=5))
    assert grids and all((g.data == refine(known)).all() for g in grids)
    assert not (refine(known) == refine(ASYM)).all()
