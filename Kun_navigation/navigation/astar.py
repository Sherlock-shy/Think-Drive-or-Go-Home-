from core.grid import OccupancyGrid
from core.planner import astar as plan


def astar(grid, start, goal):
    return plan(OccupancyGrid(grid, 1.0), start, goal)
