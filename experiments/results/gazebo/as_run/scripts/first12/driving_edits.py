"""The driving fixes found on 4 Dec, as text edits on top of the repo's working tree (main e017267 + fixes A, B, C, D, G).
Used by make_overlay.py (the scratch copy for one Gazebo run) and make_patch.py (the patch for the repo)."""

PLANNER = [
    ("from core.grid import FREE, OCCUPIED, OccupancyGrid as CoreGrid\n",
     "from core.grid import FREE, OCCUPIED, UNKNOWN, OccupancyGrid as CoreGrid\n"),
    ('''def inflate_walls(data: np.ndarray, radius_cells: int) -> np.ndarray:
    """Copy of the map where free cells within radius_cells of a wall become occupied."""
    walls = data == OCCUPIED
    grown = walls.copy()
    h, w = walls.shape
''', '''def grow(mask: np.ndarray, radius_cells: int) -> np.ndarray:
    """Copy of the mask with every True cell grown to a disk of radius_cells."""
    grown = mask.copy()
    h, w = mask.shape
'''),
    ('''            grown[dst] |= walls[src]
    out = data.copy()
    out[grown & (data == FREE)] = OCCUPIED
    return out
''', '''            grown[dst] |= mask[src]
    return grown


def inflate_walls(data: np.ndarray, radius_cells: int) -> np.ndarray:
    """Copy of the map where free cells within radius_cells of a wall become occupied."""
    out = data.copy()
    out[grow(data == OCCUPIED, radius_cells) & (data == FREE)] = OCCUPIED
    return out


def fill_gaps(data: np.ndarray, radius_cells: int) -> np.ndarray:
    """Copy of the map where unmapped cells within radius_cells of mapped free floor count as free.

    slam_toolbox ignores laser beams that hit nothing in range, so thin unmapped strips stay between the
    beams, even across an open doorway, and A* would find no way through. Walls are grown after this.
    """
    out = data.copy()
    out[grow(data == FREE, radius_cells) & (data == UNKNOWN)] = FREE
    return out
'''),
    ('''    """The robot stands on free space: clear grown and unknown cells within its radius (real walls stay)."""
    out = inflated.copy()
    rows, cols = np.ogrid[:out.shape[0], :out.shape[1]]
    disk = (rows - start[0]) ** 2 + (cols - start[1]) ** 2 <= radius_cells ** 2
    out[disk & (raw != OCCUPIED)] = FREE
    return out
''', '''    """The robot stands on free space: clear grown and unknown cells around it (real walls stay).

    Only as far as the nearest floor where the robot fits, at most radius_cells: clearing more would
    let the path leave too close past a table leg.
    """
    out = inflated.copy()
    rows, cols = np.ogrid[:out.shape[0], :out.shape[1]]
    dist2 = (rows - start[0]) ** 2 + (cols - start[1]) ** 2
    fits = dist2[inflated == FREE]
    limit = min(fits.min(), radius_cells ** 2) if fits.size else radius_cells ** 2
    out[(dist2 <= limit) & (raw != OCCUPIED)] = FREE
    return out


def reachable(plan, start):
    """Copy of plan where only the free cells that can be reached from start stay FREE."""
    h, w = plan.shape
    out = np.full_like(plan, OCCUPIED)
    if not (0 <= start[0] < h and 0 <= start[1] < w):
        return out
    out[start] = FREE
    queue = deque([start])
    while queue:
        r, c = queue.popleft()
        for nb in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
            if 0 <= nb[0] < h and 0 <= nb[1] < w and plan[nb] == FREE and out[nb] != FREE:
                out[nb] = FREE
                queue.append(nb)
    return out
'''),
    ('''        self.robot_radius_m = self.declare_parameter("robot_radius_m", 0.22).value
''', '''        self.robot_radius_m = self.declare_parameter("robot_radius_m", 0.26).value
        self.gap_m = self.declare_parameter("gap_m", 0.15).value  # unmapped gaps this close to free floor are crossed
'''),
    ('''        data, res, origin = common.grid_from_msg(msg)
        self.grid = (data, res, origin)
''', '''        data, res, origin = common.grid_from_msg(msg)
        data = fill_gaps(data, int(round(self.gap_m / res)))
        self.grid = (data, res, origin)
'''),
    ('''        radius = int(np.ceil(self.robot_radius_m / res))
        s = fallbacks.world_to_cell(*start_xy, res, origin)
        cells_data = free_start(self.inflated, data, s, radius)
        g = nearest_free(cells_data, data, fallbacks.world_to_cell(*goal_xy, res, origin), 2 * radius)
        if g is None:
            return None  # nowhere within 2 robot radii of the goal fits the robot: unreachable
        cells = astar(CoreGrid(cells_data, res, origin), s, g)
        return None if cells is None else [fallbacks.cell_to_world(c, res, origin) for c in cells]
''', '''        s = fallbacks.world_to_cell(*start_xy, res, origin)
        goal = fallbacks.world_to_cell(*goal_xy, res, origin)
        full = int(np.ceil(self.robot_radius_m / res))
        for radius in (full, full - 1):  # second try one cell closer to the walls, for narrow ways through
            inflated = self.inflated if radius == full else inflate_walls(data, radius)
            plan = free_start(inflated, data, s, radius)
            g = nearest_free(reachable(plan, s), data, goal, 2 * radius)
            if g is not None:
                cells = astar(CoreGrid(plan, res, origin), s, g)
                return None if cells is None else [fallbacks.cell_to_world(c, res, origin) for c in cells]
        return None  # nowhere within 2 robot radii of the goal can be reached
'''),
]

SLAM = [
    ("transform_timeout: 1.0\n", "transform_timeout: 3.0  # tdgh: was 0.2; Docker's clock steps back on this PC and Nav2 then aborted goals\n"),
    # loop closing searched 4 m around the robot and joined two rooms through their shared wall; now it searches 0.75 m
    # around it and asks for a better match
    ("loop_match_minimum_response_coarse: 0.35    \n", "loop_match_minimum_response_coarse: 0.5  # tdgh: was 0.35\n"),
    ("loop_match_minimum_response_fine: 0.45\n", "loop_match_minimum_response_fine: 0.65  # tdgh: was 0.45\n"),
    ("loop_search_space_dimension: 8.0\n", "loop_search_space_dimension: 1.5  # tdgh: was 8.0; it joined two rooms through their wall\n"),
]

DWB_START = '    FollowPath:\n      plugin: "dwb_core::DWBLocalPlanner"\n'
DWB_END = "      RotateToGoal.lookahead_time: -1.0\n"
PURE_PURSUIT = '''    FollowPath:  # tdgh: pure pursuit; upstream's DWB stood still when the path began behind the robot
      plugin: "nav2_regulated_pure_pursuit_controller::RegulatedPurePursuitController"
      desired_linear_vel: 0.3
      lookahead_dist: 0.3  # keep above xy_goal_tolerance (0.25), or the robot never drives
      use_velocity_scaled_lookahead_dist: false
      transform_tolerance: 0.5
      use_rotate_to_heading: true
      rotate_to_heading_min_angle: 0.6
      rotate_to_heading_angular_vel: 0.8
      max_angular_accel: 2.0
      allow_reversing: false
      use_collision_detection: true
      max_allowed_time_to_collision_up_to_carrot: 1.0
      use_regulated_linear_velocity_scaling: true
      regulated_linear_scaling_min_radius: 0.5
      regulated_linear_scaling_min_speed: 0.1
      use_cost_regulated_linear_velocity_scaling: false
      min_approach_linear_velocity: 0.05
      approach_velocity_scaling_dist: 0.3
'''
NAV2 = [
    ('''      xy_goal_tolerance: 0.25
      yaw_goal_tolerance: 0.25
''', '''      xy_goal_tolerance: 0.25
      yaw_goal_tolerance: 6.28  # tdgh: was 0.25; the final heading does not matter here
'''),
    # local costmap only (the global one has no "rolling_window: true" in front of a 3 m width)
    ('''      rolling_window: true
      width: 3
      height: 3
      resolution: 0.05
''', '''      rolling_window: true
      width: 3
      height: 3
      resolution: 0.025  # tdgh: was 0.05; with bigger cells pure pursuit refused to drive past corners
'''),
]


def nav2_text(text):
    """nav2_params.yaml with the controller block replaced and the two small edits made."""
    i, j = text.index(DWB_START), text.index(DWB_END) + len(DWB_END)
    assert text.count(DWB_START) == 1 and text.count(DWB_END) == 1
    text = text[:i] + PURE_PURSUIT + text[j:]
    return edit(text, NAV2, "nav2_params.yaml")


def edit(text, edits, name=""):
    for old, new in edits:
        assert text.count(old) == 1, (name, text.count(old), old[:70])
        text = text.replace(old, new)
    return text


CHANGES = {
    "tdgh_ros/planner_node.py": lambda t: edit(t, PLANNER, "planner_node.py"),
    "config/nav2_params.yaml": nav2_text,
    "config/slam_params.yaml": lambda t: edit(t, SLAM, "slam_params.yaml"),
}
