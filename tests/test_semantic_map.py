"""Tests for core/semantic_map.py (which objects the robot has seen, for Gazebo frontiers).

Most maps here use Gazebo's 0.05 m cells with the origin at (0, 0), so cell
(row, col) has its centre at x = (col + 0.5) * 0.05, y = (row + 0.5) * 0.05.
The last test runs real sim2d episodes and checks that SemanticMap gives the
same frontier labels and the same found flag as the simulator the DQN is
trained in.
"""
import dataclasses
import inspect
import math
import warnings

import numpy as np
import pytest

from core.grid import FREE, OCCUPIED, UNKNOWN, OccupancyGrid
from core.features import ROOM_CUES
from core.llm.base import FrontierRanker, LLMAnswer
from core.llm.prompt import NOTHING_SEEN, build_prompt
from core.semantic_map import (MapObject, SemanticMap, _slab_times, label_frontiers, parse_objects,
                               world_to_map)
from core.types import ACTION_SETS, Action, Frontier
from sim2d.config import Sim2DConfig
from sim2d.env import TDGHEnv

RES = 0.05


def centre(row, col, res=RES):
    return (col + 0.5) * res, (row + 0.5) * res


def unknown_map(rows=60, cols=60, origin=(0.0, 0.0), res=RES):
    return OccupancyGrid(np.full((rows, cols), UNKNOWN, dtype=np.int8), res, origin)


def at(name, row, col):
    return MapObject(name, *centre(row, col))


def semantic(cues, target=None, **kwargs):
    return SemanticMap(cues, target or at("mug", 55, 55), **kwargs)


def frontier(row, col, size=5):
    return Frontier((row, col), size)


def names(objects):
    return [o.name for o in objects]


# ------------------------------------------------------------------ frames

def test_world_to_map_moves_the_origin_to_the_spawn_pose():
    # sim.launch.py spawns the robot at (-2.0, -0.5) facing world +x
    assert world_to_map(1.0, 2.0, (-2.0, -0.5, 0.0)) == pytest.approx((3.0, 2.5))
    assert world_to_map(-2.0, -0.5, (-2.0, -0.5, 0.0)) == pytest.approx((0.0, 0.0))


def test_world_to_map_turns_by_the_spawn_heading():
    spawn = (1.0, 1.0, math.pi / 2)  # facing world +y
    # 2 m further along world +y is 2 m straight ahead (map +x)
    assert world_to_map(1.0, 3.0, spawn) == pytest.approx((2.0, 0.0), abs=1e-12)
    # 1 m along world -x is 1 m to the robot's left (map +y)
    assert world_to_map(0.0, 1.0, spawn) == pytest.approx((0.0, 1.0), abs=1e-12)


@pytest.mark.parametrize("x, y, spawn", [(math.nan, 0.0, (0.0, 0.0, 0.0)),
                                         (0.0, math.inf, (0.0, 0.0, 0.0)),
                                         (0.0, 0.0, (0.0, math.nan, 0.0)),
                                         (0.0, 0.0, (0.0, 0.0, math.inf))])
def test_world_to_map_rejects_values_that_are_not_finite(x, y, spawn):
    with pytest.raises(ValueError, match="finite"):
        world_to_map(x, y, spawn)


def test_world_to_map_needs_a_full_spawn_pose():
    with pytest.raises(ValueError, match="x, y, yaw"):
        world_to_map(0.0, 0.0, (0.0, 0.0))


# ------------------------------------------------------------------ objects and set-up

def test_object_names_are_normalised_like_the_prompt_does():
    sm = SemanticMap([MapObject("Fridge_2", 0.1, 0.1)], MapObject("Mug_1", 1.0, 1.0))
    assert names(sm.cues) == ["fridge"]
    assert sm.target.name == "mug"


def test_an_object_needs_a_name():
    with pytest.raises(ValueError, match="name"):
        MapObject("  _3 ", 0.0, 0.0)


@pytest.mark.parametrize("x, y", [(math.nan, 0.0), (0.0, -math.inf)])
def test_an_object_needs_a_finite_position(x, y):
    with pytest.raises(ValueError, match="finite"):
        MapObject("fridge", x, y)


@pytest.mark.parametrize("name", ["refrigerator", "mug"])
def test_cue_objects_must_use_the_sim2d_cue_names(name):
    # "mug" is a target object, so it can never be a cue
    with pytest.raises(ValueError, match="ROOM_CUES"):
        SemanticMap([MapObject(name, 0.1, 0.1)], MapObject("mug", 1.0, 1.0))


def test_the_target_must_be_a_target_object():
    with pytest.raises(ValueError, match="unknown target object"):
        SemanticMap([], MapObject("fridge", 1.0, 1.0))


def test_objects_must_be_map_objects():
    with pytest.raises(TypeError, match="MapObject"):
        SemanticMap([("fridge", 0.1, 0.1)], MapObject("mug", 1.0, 1.0))
    with pytest.raises(TypeError, match="MapObject"):
        SemanticMap([], ("mug", 1.0, 1.0))


@pytest.mark.parametrize("radius", [-0.01, math.nan, math.inf])
def test_the_seen_radius_must_be_finite_and_not_negative(radius):
    with pytest.raises(ValueError, match="seen_radius_m"):
        semantic([], seen_radius_m=radius)


# ------------------------------------------------------------------ a world's object list

def test_parse_objects_reads_name_x_y_lines_and_names_may_have_spaces():
    lines = ["fridge 6.2 -0.7", "  washing machine\t1.75  4.6 ", "Remote_Control_1 -1 2e0"]
    assert parse_objects(lines) == [("fridge", 6.2, -0.7), ("washing machine", 1.75, 4.6),
                                    ("Remote_Control_1", -1.0, 2.0)]
    assert parse_objects([]) == []


@pytest.mark.parametrize("line", ["fridge 1.0", "", "fridge x 1.0", "fridge 1.0 nan", "fridge inf 1.0"])
def test_parse_objects_rejects_a_line_that_is_not_name_x_y(line):
    with pytest.raises(ValueError, match="name x y") as err:
        parse_objects(["sofa 0 0", line])
    assert repr(line) in str(err.value)


def test_parse_objects_needs_strings():
    with pytest.raises(TypeError, match="str"):
        parse_objects([("fridge", 1.0, 2.0)])


def test_from_world_keeps_the_cues_and_this_missions_target_in_the_map_frame():
    world = [("fridge", 1.0, 2.0), ("Mug_1", 3.0, 4.0), ("laptop", 5.0, 6.0), ("Desk", -1.0, -0.5)]
    sm = SemanticMap.from_world(world, "mug", spawn=(-2.0, -0.5, 0.0), seen_radius_m=0.1)
    assert names(sm.cues) == ["fridge", "desk"]
    assert (sm.cues[0].x, sm.cues[0].y) == pytest.approx((3.0, 2.5))
    assert (sm.cues[1].x, sm.cues[1].y) == pytest.approx((1.0, 0.0))
    assert sm.target == MapObject("mug", 5.0, 4.5)
    assert sm.seen_radius_m == 0.1


def test_from_world_leaves_out_the_other_missions_targets():
    # a sim2d building holds one target, so the laptop of another mission is neither a cue nor found
    sm = SemanticMap.from_world([("laptop", 0.525, 0.525), ("mug", 2.525, 2.525)], "mug", (0.0, 0.0, 0.0))
    grid = unknown_map()
    grid.data[10, 10] = FREE
    assert sm.update(grid) == []
    assert sm.found is False
    assert build_prompt(sm.label([frontier(10, 12)], grid), "mug").count("laptop") == 0


def test_from_world_finds_the_target_by_its_normalised_name():
    sm = SemanticMap.from_world([("Alarm_Clock_2", 1.0, 1.0)], " alarm clock", (0.0, 0.0, 0.0))
    assert sm.target.name == "alarm clock"


def test_from_world_needs_the_target_listed_exactly_once():
    with pytest.raises(ValueError, match="'mug' is not in the object list"):
        SemanticMap.from_world([("fridge", 1.0, 1.0)], "mug", (0.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="'mug' is listed 2 times"):
        SemanticMap.from_world([("mug", 1.0, 1.0), ("mug", 2.0, 2.0)], "mug", (0.0, 0.0, 0.0))


def test_from_world_rejects_names_outside_the_sim2d_vocabulary():
    with pytest.raises(ValueError, match="unknown object 'refrigerator'"):
        SemanticMap.from_world([("refrigerator", 1.0, 1.0), ("mug", 2.0, 2.0)], "mug", (0.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="unknown target object"):
        SemanticMap.from_world([("chair", 1.0, 1.0)], "chair", (0.0, 0.0, 0.0))


def test_update_label_and_on_obstacles_need_an_occupancy_grid():
    sm = semantic([at("fridge", 10, 10)])
    with pytest.raises(TypeError, match="OccupancyGrid"):
        sm.update(np.zeros((5, 5)))
    with pytest.raises(TypeError, match="OccupancyGrid"):
        sm.label([frontier(1, 1)], np.zeros((5, 5)))
    with pytest.raises(TypeError, match="OccupancyGrid"):
        sm.on_obstacles(np.zeros((5, 5)))


# ------------------------------------------------------------------ what counts as seen

def test_an_object_over_unmapped_floor_is_not_seen():
    sm = semantic([at("fridge", 10, 10)])
    assert sm.update(unknown_map()) == []
    assert sm.seen == ()


def test_an_object_is_seen_once_its_own_cell_is_free_on_the_map():
    grid = unknown_map()
    sm = semantic([at("fridge", 10, 10)])
    sm.update(grid)
    grid.data[10, 10] = FREE
    assert sm.update(grid) == [sm.cues[0]]
    assert sm.seen == (sm.cues[0],)


@pytest.mark.parametrize("origin", [(0.0, 0.0), (-1.3, 2.1)])
@pytest.mark.parametrize("col, seen", [(15, True), (16, False), (5, True), (4, False)])
def test_free_floor_within_the_seen_radius_counts(origin, col, seen):
    # the centre of cell (10, col) is 0.05 * |col - 10| m from the fridge: 0.25 m counts, 0.30 m does not
    grid = unknown_map(origin=origin)
    grid.data[10, col] = FREE
    x, y = centre(10, 10)
    sm = semantic([MapObject("fridge", origin[0] + x, origin[1] + y)], seen_radius_m=0.25)
    assert names(sm.update(grid)) == (["fridge"] if seen else [])


@pytest.mark.parametrize("col, seen", [(15, True), (16, False), (5, True), (4, False)])
def test_distances_are_measured_from_the_object_to_cell_centres(col, seen):
    # (0.51, 0.51) is off its cell's centre and 0.28 m is not a whole number of cells:
    # cells 15 and 5 have centres 0.265 m and 0.235 m away in x, cells 16 and 4 0.315 m and 0.285 m
    grid = unknown_map()
    grid.data[10, col] = FREE
    sm = semantic([MapObject("fridge", 0.51, 0.51)], seen_radius_m=0.28)
    assert names(sm.update(grid)) == (["fridge"] if seen else [])


@pytest.mark.parametrize("col, seen", [(13, True), (14, False)])
def test_a_distance_equal_to_the_radius_counts_despite_rounding(col, seen):
    # at 0.1 m cells the centre of cell (10, 13) is 0.30000000000000004 m from (1.05, 1.05)
    grid = unknown_map(res=0.1)
    grid.data[10, col] = FREE
    sm = semantic([MapObject("fridge", 1.05, 1.05)], seen_radius_m=0.3)
    assert names(sm.update(grid)) == (["fridge"] if seen else [])


def test_with_a_zero_radius_only_the_objects_own_cell_counts():
    # (0.51, 0.51) lies in cell (10, 10) but not at its centre (0.525, 0.525)
    grid = unknown_map()
    grid.data[10, 11] = FREE
    sm = semantic([MapObject("fridge", 0.51, 0.51)], seen_radius_m=0.0)
    assert sm.update(grid) == []
    grid.data[10, 10] = FREE
    assert names(sm.update(grid)) == ["fridge"]


def test_a_wall_mapped_from_the_next_room_does_not_count():
    # The fridge stands 0.10 m left of a 0.20 m wall (x from 0.65 to 0.85 m).
    # The robot has mapped the wall and the room to its right, not the fridge's side.
    grid = unknown_map()
    grid.data[:, 13:17] = OCCUPIED
    grid.data[:, 17:40] = FREE
    sm = semantic([MapObject("fridge", 0.55, 0.525)])
    assert sm.update(grid) == []
    grid.data[:, 5:13] = FREE  # now the robot has seen the fridge's side too
    assert names(sm.update(grid)) == ["fridge"]


def test_a_thin_wall_hides_what_stands_close_behind_it():
    # A 0.10 m wall (x from 0.65 to 0.75 m) with the fridge 0.10 m behind it: the free floor
    # mapped on the other side is within 0.25 m of the fridge, but the wall is in between.
    grid = unknown_map()
    grid.data[:, 13:15] = OCCUPIED
    grid.data[:, 15:40] = FREE
    sm = semantic([MapObject("fridge", 0.55, 0.525)])
    assert sm.update(grid) == []
    assert build_prompt(sm.label([frontier(10, 30)], grid), "mug").count("fridge") == 0


@pytest.mark.parametrize("angle_deg", [3, 5, 30, 45, 60, 80, 120, 175])
def test_a_slanted_one_cell_wall_hides_what_stands_behind_it(angle_deg):
    # A one-cell wall through (2.5, 2.5) m at angle_deg, drawn as SLAM draws it: a staircase
    # of cells whose corners touch. The robot's side is FREE, the far side UNKNOWN.
    a = math.radians(angle_deg)
    grid = unknown_map(rows=100, cols=100)
    rows, cols = np.mgrid[0:100, 0:100]
    side = -((cols + 0.5) * RES - 2.5) * math.sin(a) + ((rows + 0.5) * RES - 2.5) * math.cos(a)
    grid.data[side < -RES / 2] = FREE
    grid.data[np.abs(side) <= RES / 2] = OCCUPIED
    along, normal = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
    spots = [2.5 + u * along + d * normal for u in np.linspace(-1.0, 1.0, 21) for d in (0.05, 0.1, 0.15)]
    behind = SemanticMap([MapObject("sofa", *p) for p in spots], at("mug", 0, 0))
    assert behind.update(grid) == []
    # the same kind of spots on the robot's side are seen, so the wall is what hides the others
    front = [2.5 + u * along - 0.15 * normal for u in np.linspace(-1.0, 1.0, 21)]
    in_front = SemanticMap([MapObject("sofa", *p) for p in front], at("mug", 0, 0))
    assert len(in_front.update(grid)) == 21


@pytest.mark.parametrize("origin", [(0.0, 0.0), (-1.3, 2.1)])
def test_a_line_through_the_corner_where_two_wall_cells_meet_is_blocked(origin):
    # Wall cells (10, 11) and (11, 10) touch at one corner. The only mapped floor is cell (11, 11),
    # and the line from its centre to the fridge at the centre of (10, 10) passes exactly through
    # that corner. (Origin (-1.3, 2.1) needs TOLERANCE_M: rounding there would let the line slip.)
    grid = unknown_map(origin=origin)
    grid.data[10, 11] = grid.data[11, 10] = OCCUPIED
    grid.data[11, 11] = FREE
    x, y = centre(10, 10)
    sm = semantic([MapObject("fridge", origin[0] + x, origin[1] + y)])
    assert sm.update(grid) == []


def test_obstacles_off_the_line_do_not_block_it():
    # The line runs from the centre of (10, 13) to the fridge at the centre of (10, 10).
    # Obstacles behind its start, beyond the fridge and beside it must not block it.
    grid = unknown_map()
    grid.data[10, 13] = FREE
    grid.data[10, 15] = grid.data[10, 7] = grid.data[14, 11] = OCCUPIED
    sm = semantic([at("fridge", 10, 10)])
    assert names(sm.update(grid)) == ["fridge"]


def test_a_diagonal_line_passing_beside_an_obstacle_is_not_blocked():
    # The line from the centre of (12, 13) to the fridge at the centre of (10, 10) is level with
    # cell (10, 12) in x for part of the way and in y for another part, but passes 0.5 cell above it.
    grid = unknown_map()
    grid.data[12, 13] = FREE
    grid.data[10, 12] = OCCUPIED
    sm = semantic([at("fridge", 10, 10)])
    assert names(sm.update(grid)) == ["fridge"]


def test_slab_times_handle_still_lines_and_tiny_steps_without_warnings():
    starts, steps = np.array([0.0, 0.0, 1.5]), np.array([1e-310, 0.0, 0.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        t_in, t_out = _slab_times(starts, steps, np.array([1.0]), np.array([2.0]))
    # a tiny step never reaches the slab in time; a still line is outside it or inside it for ever
    assert t_in[:, 0].tolist() == [math.inf, math.inf, -math.inf]
    assert t_out[:, 0].tolist() == [math.inf, -math.inf, math.inf]


def test_one_clear_line_is_enough_when_another_is_blocked():
    # a chair leg (OCCUPIED) between the fridge and the floor on its right; open floor below it
    grid = unknown_map()
    grid.data[10, 11] = OCCUPIED
    grid.data[10, 13] = FREE  # 0.15 m away, but the line crosses the chair leg
    sm = semantic([at("fridge", 10, 10)])
    assert sm.update(grid) == []
    grid.data[12, 10] = FREE  # 0.10 m away, nothing in between
    assert names(sm.update(grid)) == ["fridge"]


def test_an_object_standing_on_an_obstacle_is_never_seen_and_is_reported():
    grid = unknown_map()
    grid.data[5:16, 5:16] = FREE
    grid.data[10, 10] = OCCUPIED  # the fridge's point is solid on the map
    grid.data[40, 40] = OCCUPIED  # and so is the mug's
    sm = SemanticMap([at("fridge", 10, 10), at("sink", 12, 12)], at("mug", 40, 40))
    assert names(sm.update(grid)) == ["sink"]
    assert sm.found is False
    assert names(sm.on_obstacles(grid)) == ["fridge", "mug"]
    assert sm.on_obstacles(unknown_map(rows=5, cols=5)) == []  # off the map is not on an obstacle


def test_an_object_on_the_edge_of_an_obstacle_is_never_seen_and_is_reported():
    # at 0.5 m cells, x = 5.0 is the edge between cell 9 (OCCUPIED) and cell 10, the fridge's own cell
    grid = OccupancyGrid(np.full((20, 20), FREE, dtype=np.int8), 0.5)
    grid.data[10, 9] = OCCUPIED
    sm = semantic([MapObject("fridge", 5.0, 5.25)])
    assert sm.update(grid) == []
    assert names(sm.on_obstacles(grid)) == ["fridge"]


def test_on_obstacles_does_not_wrap_round_for_objects_below_or_left_of_the_map():
    grid = unknown_map(rows=5, cols=5)
    grid.data[4, 4] = OCCUPIED  # numpy's index (-1, -1)
    sm = SemanticMap([MapObject("fridge", -0.025, -0.025)], MapObject("mug", -0.025, 0.225))
    assert sm.on_obstacles(grid) == []  # their cells are (-1, -1) and (4, -1), both off the map


def test_mapped_floor_counts_even_when_the_object_is_just_off_the_map():
    grid = unknown_map(rows=20, cols=20)  # x and y from 0 to 1 m
    grid.data[:] = FREE
    sm = semantic([MapObject("fridge", 1.05, 0.5), MapObject("sofa", 1.4, 0.5), MapObject("bed", -5.0, -5.0),
                   MapObject("lamp", 0.5, -0.6), MapObject("desk", -0.6, 0.5)])
    # the fridge is 0.075 m from the last column's centres; the others are too far off the map
    assert names(sm.update(grid)) == ["fridge"]


def test_an_object_off_the_map_is_seen_once_the_map_grows_to_cover_it():
    sm = semantic([MapObject("fridge", 1.525, 0.525)])
    small = unknown_map(rows=20, cols=20)
    small.data[:] = FREE
    assert sm.update(small) == []
    # SLAM grows the map to the left as well, which moves its origin
    grown = unknown_map(rows=20, cols=60, origin=(-1.0, 0.0))
    grown.data[10, 50] = FREE  # the cell that holds (1.525, 0.525) now
    assert names(sm.update(grown)) == ["fridge"]


def test_a_seen_object_stays_seen_when_slam_redraws_its_cells():
    grid = unknown_map()
    grid.data[10, 10] = FREE
    sm = semantic([at("fridge", 10, 10)])
    sm.update(grid)
    grid.data[10, 10] = UNKNOWN
    assert sm.update(grid) == []
    assert names(sm.seen) == ["fridge"]


def test_update_reports_each_object_once_and_seen_keeps_the_first_seen_order():
    sm = semantic([at("sink", 20, 20), at("oven", 30, 30)])
    grid = unknown_map()
    grid.data[30, 30] = FREE
    assert names(sm.update(grid)) == ["oven"]
    grid.data[20, 20] = FREE
    assert names(sm.update(grid)) == ["sink"]
    assert sm.update(grid) == []
    assert names(sm.seen) == ["oven", "sink"]


def test_two_objects_with_the_same_name_are_tracked_separately():
    sm = semantic([at("sink", 20, 20), at("sink", 40, 40)])
    grid = unknown_map()
    grid.data[20, 20] = FREE
    assert len(sm.update(grid)) == 1
    grid.data[40, 40] = FREE
    assert len(sm.update(grid)) == 1
    assert names(sm.seen) == ["sink", "sink"]


def test_the_target_is_found_by_the_same_rule_and_never_listed_as_seen():
    grid = unknown_map()
    sm = SemanticMap([at("fridge", 10, 10)], at("mug", 40, 40))
    sm.update(grid)
    assert sm.found is False
    grid.data[40, 40] = FREE
    assert sm.update(grid) == []
    assert sm.found is True
    assert sm.seen == ()
    grid.data[40, 40] = UNKNOWN
    sm.update(grid)
    assert sm.found is True


def test_a_target_behind_a_mapped_wall_is_not_found():
    grid = unknown_map()
    grid.data[:, 13:17] = OCCUPIED
    grid.data[:, 17:40] = FREE
    sm = SemanticMap([], MapObject("mug", 0.55, 0.525))
    sm.update(grid)
    assert sm.found is False


# ------------------------------------------------------------------ frontier labels

def test_label_names_the_seen_objects_near_each_frontier():
    grid = OccupancyGrid(np.full((200, 200), UNKNOWN, dtype=np.int8), RES)
    sm = semantic([at("fridge", 100, 100), at("sofa", 100, 20)])
    grid.data[100, 100] = grid.data[100, 20] = FREE
    sm.update(grid)
    # the fridge is 2.0 m from the first frontier and 4.95 m from the second;
    # the sofa is 6.0 m from the first and 8.95 m from the second
    out = sm.label([frontier(100, 140), frontier(100, 199)], grid)
    assert [f.nearby_objects for f in out] == [["fridge"], []]


@pytest.mark.parametrize("cols, attached", [(60, True), (61, False)])
def test_the_label_radius_is_in_metres(cols, attached):
    # 60 cells of 0.05 m are 3.0 m, sim2d's nearby_radius_m; 61 cells are 3.05 m
    grid = OccupancyGrid(np.full((10, 100), UNKNOWN, dtype=np.int8), RES)
    grid.data[5, 10] = FREE
    sm = semantic([at("fridge", 5, 10)])
    sm.update(grid)
    out = sm.label([frontier(5, 10 + cols)], grid, radius_m=3.0)
    assert out[0].nearby_objects == (["fridge"] if attached else [])


@pytest.mark.parametrize("cols, attached", [(3, True), (4, False)])
def test_a_label_radius_equal_to_the_distance_counts_despite_rounding(cols, attached):
    # 0.3 m / 0.1 m is 2.9999999999999996 in floating point, but 3 cells must still count
    grid = unknown_map(res=0.1)
    grid.data[5, 10] = FREE
    sm = semantic([MapObject("fridge", 1.05, 0.55)])
    sm.update(grid)
    out = sm.label([frontier(5, 10 + cols)], grid, radius_m=0.3)
    assert out[0].nearby_objects == (["fridge"] if attached else [])


def test_label_keeps_at_most_max_per_frontier_names_nearest_first():
    grid = unknown_map()
    cues = [at("sofa", 30, 34), at("oven", 30, 32), at("sink", 30, 31), at("fridge", 30, 33)]
    for c in (31, 32, 33, 34):
        grid.data[30, c] = FREE
    sm = semantic(cues, seen_radius_m=0.0)
    sm.update(grid)
    out = sm.label([frontier(30, 30)], grid, max_per_frontier=2)
    assert out[0].nearby_objects == ["sink", "oven"]


def test_label_never_attaches_unseen_objects_or_the_target():
    grid = unknown_map(rows=100, cols=100)
    sm = SemanticMap([at("fridge", 50, 50), at("bathtub", 50, 70)], at("mug", 50, 60))
    grid.data[50, 50] = grid.data[50, 60] = FREE  # fridge seen, mug found, bathtub not seen
    sm.update(grid)
    assert sm.found is True
    out = sm.label([frontier(50, 65)], grid)
    assert out[0].nearby_objects == ["fridge"]


def test_label_does_not_change_its_input():
    grid = unknown_map()
    grid.data[10, 10] = FREE
    sm = semantic([at("fridge", 10, 10)])
    sm.update(grid)
    given = [frontier(10, 20)]
    out = sm.label(given, grid)
    assert given[0].nearby_objects == [] and out[0].nearby_objects == ["fridge"]
    assert sm.label([], grid) == []


@pytest.mark.parametrize("kwargs, match", [({"radius_m": -1.0}, "radius_m"), ({"radius_m": math.nan}, "radius_m"),
                                           ({"max_per_frontier": -1}, "max_per_frontier"),
                                           ({"max_per_frontier": 2.5}, "max_per_frontier"),
                                           ({"max_per_frontier": True}, "max_per_frontier")])
def test_label_rejects_bad_settings(kwargs, match):
    sm = semantic([at("fridge", 10, 10)])
    with pytest.raises(ValueError, match=match):
        sm.label([frontier(1, 1)], unknown_map(), **kwargs)


@pytest.mark.parametrize("function", [SemanticMap.label, label_frontiers])
def test_label_defaults_are_the_sim2d_settings(function):
    params = inspect.signature(function).parameters
    cfg = Sim2DConfig()
    assert params["radius_m"].default == cfg.nearby_radius_m
    assert params["max_per_frontier"].default == cfg.max_objects_per_frontier


def test_label_frontiers_labels_with_a_list_of_seen_objects_as_label_does():
    # frontier_node gets the seen objects from object_node as a list, not as a SemanticMap
    grid = OccupancyGrid(np.full((200, 200), UNKNOWN, dtype=np.int8), RES)
    sm = semantic([at("fridge", 100, 100), at("sofa", 100, 20), at("bed", 100, 150)])
    grid.data[100, 100] = grid.data[100, 20] = FREE
    sm.update(grid)
    frontiers = [frontier(100, 140), frontier(100, 40), frontier(100, 199)]
    out = label_frontiers(frontiers, grid, sm.seen)
    assert out == sm.label(frontiers, grid)
    assert [f.nearby_objects for f in out] == [["fridge"], ["sofa"], []]


def test_label_frontiers_needs_map_objects_and_an_occupancy_grid():
    with pytest.raises(TypeError, match="MapObject"):
        label_frontiers([frontier(1, 1)], unknown_map(), [("fridge", 0.1, 0.1)])
    with pytest.raises(TypeError, match="OccupancyGrid"):
        label_frontiers([frontier(1, 1)], np.zeros((5, 5)), [])


# ------------------------------------------------------------------ privacy

def test_labels_and_prompt_do_not_depend_on_where_unseen_things_are():
    grid = unknown_map(rows=100, cols=100)
    grid.data[50, 50] = FREE
    frontiers = [frontier(50, 70), frontier(20, 20)]
    a = SemanticMap([at("fridge", 50, 50), at("bathtub", 50, 72)], at("mug", 50, 75))
    b = SemanticMap([at("fridge", 50, 50), at("bathtub", 10, 10)], at("mug", 25, 25))
    a.update(grid)
    b.update(grid)
    assert a.label(frontiers, grid) == b.label(frontiers, grid)
    assert build_prompt(a.label(frontiers, grid), "mug") == build_prompt(b.label(frontiers, grid), "mug")


def test_the_prompt_names_only_objects_the_robot_has_seen():
    unseen = ["bathtub", "toilet", "wardrobe", "bookshelf"]
    grid = unknown_map(rows=100, cols=100)
    grid.data[50, 50] = FREE
    sm = SemanticMap([at("fridge", 50, 50)] + [at(n, 80, 30 + 5 * i) for i, n in enumerate(unseen)],
                     at("mug", 85, 85))
    sm.update(grid)
    prompt = build_prompt(sm.label([frontier(50, 60), frontier(80, 40)], grid), "mug")
    assert "fridge" in prompt
    for name in unseen:
        assert name not in prompt


# ------------------------------------------------------------------ same as sim2d

def test_matches_sim2d_labels_and_found_flag_on_real_episodes():
    """At sim2d's 0.5 m cells, with seen_radius_m=0, SemanticMap reproduces
    sim2d/env.py exactly: the same objects on the same frontiers, and the same
    found flag, at every decision point of real episodes."""
    cfg = Sim2DConfig()
    rng = np.random.default_rng(0)
    checked = labelled = found = 0
    for seed in range(8):
        env = TDGHEnv(cfg, n_actions=4)
        env.reset(seed=seed)
        cell_xy = env.known.cell_to_world
        sm = SemanticMap([MapObject(name, *cell_xy(cell)) for name, cell in env.plan.objects],
                         MapObject(env.plan.target_name, *cell_xy(env.plan.target_cell)), seen_radius_m=0.0)
        for _ in range(60):
            sm.update(env.known)
            assert sm.found == env.object_found
            bare = [dataclasses.replace(f, nearby_objects=[]) for f in env.frontiers]
            got = sm.label(bare, env.known, cfg.nearby_radius_m, cfg.max_objects_per_frontier)
            assert [f.nearby_objects for f in got] == [f.nearby_objects for f in env.frontiers]
            checked += 1
            labelled += any(f.nearby_objects for f in got)
            # follow the planner, ask and wait, or ask while driving
            _, _, terminated, truncated, _ = env.step(int(rng.integers(3)))
            if terminated or truncated:
                sm.update(env.known)
                assert sm.found == env.object_found
                found += sm.found
                break
    # not a vacuous check: many labelled decision points, and at least one target found
    assert checked >= 30 and labelled >= 10 and found >= 1


class _PromptSpy(FrontierRanker):
    """Stands in for the LLM in sim2d and checks, at every call, what the robot is about to send."""

    def __init__(self):
        self.env, self.calls, self.names, self.calls_with_unseen_objects = None, 0, 0, 0

    def rank(self, frontiers, target_object, map_key=""):
        env, plan = self.env, self.env.plan
        cues = {name for names in ROOM_CUES.values() for name in names}
        seen = {name for name, cell in plan.objects if env.known.data[cell] != UNKNOWN}
        assert env.known.data[plan.target_cell] == UNKNOWN  # asked only while the target is unseen
        prompt = build_prompt(frontiers, target_object)
        for line in prompt.splitlines():
            head, _, body = line.partition(": ")
            if not head.isdigit():
                continue
            for name in ([] if body == NOTHING_SEEN else body.split(", ")):
                self.names += 1
                assert name in cues and name in seen and name != target_object, (name, seen)
        self.calls += 1
        self.calls_with_unseen_objects += bool({name for name, _ in plan.objects} - seen)
        return LLMAnswer(list(range(len(frontiers)))[::-1], 1.0, 0.003)


def test_sim2d_sends_the_ranker_only_objects_the_robot_has_seen_and_never_the_target():
    spy = _PromptSpy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        env = TDGHEnv(Sim2DConfig(), n_actions=4, ranker=spy)
        spy.env = env
        rng = np.random.default_rng(0)
        asks = [i for i, a in enumerate(ACTION_SETS[4]) if a in (Action.ASK_WAIT, Action.ASK_DRIVE)]
        follow = [i for i, a in enumerate(ACTION_SETS[4]) if a is Action.FOLLOW_PLANNER]
        for seed in range(40):
            env.reset(seed=seed)
            done = False
            while not done:
                _, _, terminated, truncated, _ = env.step(int(rng.choice(asks * 3 + follow)))
                done = terminated or truncated
    # not a vacuous check: many questions, many names, and objects were still unseen when they were asked
    assert spy.calls > 100 and spy.names > 100 and spy.calls_with_unseen_objects > 30
