import unittest
from collections import deque
import numpy as np
from navigation.astar import astar
from navigation.frontier import frontier_groups, select_target
from navigation.baselines import should_ask


class AStarTests(unittest.TestCase):
    def test_detour(self):
        g = np.zeros((5, 5), int)
        g[:4, 2] = 100
        p = astar(g, (0, 0), (0, 4))
        self.assertEqual(len(p)-1, 12)
        self.assertTrue(all(g[x] == 0 for x in p))
        self.assertTrue(all(abs(a[0]-b[0])+abs(a[1]-b[1]) == 1 for a, b in zip(p, p[1:])))

    def test_no_solution_unknown_diagonal(self):
        for obstacle in (-1, 100):
            g = np.array([[0, obstacle], [obstacle, 0]])
            self.assertIsNone(astar(g, (0, 0), (1, 1)))

    def test_endpoints(self):
        g = np.array([[0, 100, -1]])
        self.assertEqual(astar(g, (0, 0), (0, 0)), [(0, 0)])
        for p in [(-1, 0), (1, 0), (0, 1), (0, 2), (0.5, 0), None]:
            self.assertIsNone(astar(g, (0, 0), p))
            self.assertIsNone(astar(g, p, (0, 0)))

    def test_map_validation(self):
        for g in [[], [0, 0], [[42]], [[float('nan')]]]:
            with self.assertRaises(ValueError):
                astar(g, (0, 0), (0, 0))

    def test_random_optimality_against_bfs(self):
        rng = np.random.default_rng(20)
        for _ in range(100):
            g = rng.choice([0, 100, -1], (8, 9), p=[.7, .2, .1])
            g[0, 0] = g[7, 8] = 0
            queue, distances = deque([(0, 0)]), {(0, 0): 0}
            while queue:
                r, c = queue.popleft()
                for n in [(r-1, c), (r+1, c), (r, c-1), (r, c+1)]:
                    if 0 <= n[0] < 8 and 0 <= n[1] < 9 and g[n] == 0 and n not in distances:
                        distances[n] = distances[(r, c)] + 1
                        queue.append(n)
            p = astar(g, (0, 0), (7, 8))
            self.assertEqual(None if p is None else len(p)-1, distances.get((7, 8)))


class FrontierTests(unittest.TestCase):
    def test_definition_grouping(self):
        g = np.array([[0, 0, -1], [0, 0, -1], [100, 100, -1]])
        self.assertEqual(frontier_groups(g), [[(0, 1), (1, 1)]])
        self.assertEqual(frontier_groups(g, 3), [])

    def test_no_frontier(self):
        for value in (0, -1, 100):
            g = np.full((3, 3), value)
            self.assertEqual(frontier_groups(g), [])
            self.assertIsNone(select_target(g, (0, 0)))

    def test_unreachable_group(self):
        g = np.array([[0, 0, 100, 0, -1], [0, 0, 100, 0, -1]])
        self.assertTrue(frontier_groups(g))
        self.assertIsNone(select_target(g, (0, 0)))

    def test_reachable_goal_and_start_frontier(self):
        g = np.array([[0, 0, 0, -1], [0, 0, 0, -1]])
        t = select_target(g, (0, 0))
        self.assertEqual(t.goal, (0, 2))
        self.assertEqual(t.path, astar(g, (0, 0), t.goal))
        self.assertEqual(select_target(g, (0, 2)).path, [(0, 2)])
        self.assertIsNone(select_target(g, (-1, 0)))

    def test_diagonal_not_grouped(self):
        g = np.array([[0, -1], [100, 0]])
        self.assertEqual(len(frontier_groups(g)), 2)
        with self.assertRaises(ValueError):
            frontier_groups(g, 0)


class BaselineTests(unittest.TestCase):
    def test_constant(self):
        for step in range(10):
            self.assertFalse(should_ask('never', step))
            self.assertTrue(should_ask('always', step))

    def test_periodic(self):
        self.assertEqual([i for i in range(10) if should_ask('periodic', i, period=3)], [0, 3, 6, 9])

    def test_threshold(self):
        for scores, expected in [((), False), ((1,), False), ((1, 1), True), ((1, 0), False), ((.25, 0), True)]:
            self.assertEqual(should_ask('threshold', 0, scores, threshold=.25), expected)

    def test_invalid(self):
        for kwargs in [dict(policy='bad', step=0), dict(policy='never', step=-1),
                       dict(policy='periodic', step=0, period=0),
                       dict(policy='threshold', step=0, scores=[float('nan')]),
                       dict(policy='threshold', step=0, threshold=-1)]:
            with self.assertRaises(ValueError):
                should_ask(**kwargs)


if __name__ == '__main__':
    unittest.main()
