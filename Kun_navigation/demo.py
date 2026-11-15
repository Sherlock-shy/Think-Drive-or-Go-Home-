"""Run with --stage astar/frontier/baselines/all; --show opens the figure."""
import argparse
import csv
from pathlib import Path
import numpy as np
from navigation.astar import astar
from navigation.frontier import frontier_groups, select_target
from navigation.baselines import should_ask


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['astar', 'frontier', 'baselines', 'all'], default='all')
    parser.add_argument('--show', action='store_true')
    args = parser.parse_args()
    import matplotlib
    if not args.show:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, BoundaryNorm
    from matplotlib.patches import Patch
    out = Path(__file__).resolve().parent / 'results'
    out.mkdir(exist_ok=True)
    if args.stage in ('astar', 'frontier', 'all'):
        stages = ['astar', 'frontier'] if args.stage == 'all' else [args.stage]
        fig, axes = plt.subplots(1, len(stages), figsize=(7*len(stages), 6), squeeze=False)
        for ax, stage in zip(axes[0], stages):
            grid = np.zeros((15, 20), dtype=int)
            grid[1:13, 9] = 100
            grid[10, 9] = 0
            grid[5, 2:7] = 100
            start = (2, 2)
            if stage == 'astar':
                goal = (2, 17)
                path = astar(grid, start, goal)
                title = 'A*: obstacle avoidance'
            else:
                grid[:, 15:] = -1
                grid[7:12, 11:14] = -1
                groups = frontier_groups(grid)
                target = select_target(grid, start)
                goal, path = (target.goal, astar(grid, start, target.goal)) if target else (None, None)
                for i, group in enumerate(groups):
                    rr, cc = zip(*group)
                    ax.scatter(cc, rr, s=40, label=f'Frontier group {i+1}', zorder=3)
                title = f'Frontier: {len(groups)} groups, nearest reachable goal'
            ax.imshow(grid, cmap=ListedColormap(['#b0b8c4', 'white', '#28323d']),
                      norm=BoundaryNorm([-1.5, -0.5, 50, 101], 3), origin='upper')
            ax.scatter(start[1], start[0], c='green', marker='s', s=85, label='Start', zorder=5)
            if goal is not None:
                ax.scatter(goal[1], goal[0], c='red', marker='*', s=180, label='Goal', zorder=6)
            if path:
                rr, cc = zip(*path)
                ax.plot(cc, rr, color='#0072b2', linewidth=2, label=f'Path: {len(path)-1} moves', zorder=4)
            ax.set(title=title, xlabel='Column (x)', ylabel='Row (y)')
            handles, labels = ax.get_legend_handles_labels()
            handles += [Patch(color='#b0b8c4', label='Unknown (-1)'), Patch(color='#28323d', label='Obstacle (100)')]
            ax.legend(handles=handles, fontsize=8, loc='lower left')
            print(f'{stage}: goal={goal}, path_moves={len(path)-1 if path else None}')
        fig.tight_layout()
        image_path = out / f'{args.stage}_demo.png'
        fig.savefig(image_path, dpi=160)
        print(f'Saved {image_path}')
        if args.show:
            plt.show()
        plt.close(fig)
    if args.stage in ('baselines', 'all'):
        rows = []
        for step in range(12):
            # Fixed synthetic inputs: same scores for every policy, no real LLM.
            scores = (1.0, 0.96 if step % 2 == 0 else 0.4)
            rows.append(dict(step=step, best=scores[0], second=scores[1],
                             **{p: should_ask(p, step, scores) for p in ['never', 'always', 'periodic', 'threshold']}))
        with (out / 'baseline_decisions.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        for p in ['never', 'always', 'periodic', 'threshold']:
            print(f'{p}: {sum(r[p] for r in rows)}/12 ask decisions (synthetic, no LLM calls)')


if __name__ == '__main__':
    main()
