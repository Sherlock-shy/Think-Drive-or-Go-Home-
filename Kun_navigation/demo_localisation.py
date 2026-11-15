"""Seeded synthetic lidar and odometry example for the standalone particle filter."""
import argparse
from pathlib import Path

import numpy as np

from navigation.particle_filter import ParticleFilter


def scan(grid, resolution, pose, angles, limit):
    distances = np.arange(resolution/8, limit, resolution/8)
    bearings = pose[2] + angles[:, None]
    cols = np.floor((pose[0] + np.cos(bearings)*distances)/resolution).astype(int)
    rows = np.floor((pose[1] + np.sin(bearings)*distances)/resolution).astype(int)
    rows = rows.clip(0, grid.shape[0]-1)
    cols = cols.clip(0, grid.shape[1]-1)
    hits = grid[rows, cols] == 100
    return np.where(hits.any(axis=1), distances[hits.argmax(axis=1)], limit)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--show', action='store_true')
    args = parser.parse_args()
    import matplotlib
    if not args.show:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    resolution = 0.25
    grid = np.zeros((22, 32), dtype=int)
    grid[[0, -1], :] = 100
    grid[:, [0, -1]] = 100
    grid[12:18, 5:10] = 100
    grid[2:10, 23:26] = 100
    grid[16:, 20:22] = 100
    pf = ParticleFilter(grid, resolution, count=5000, seed=42)
    rng = np.random.default_rng(19)
    angles = np.linspace(-np.pi, np.pi, 32, endpoint=False)
    pose = np.array([1.4, 1.3, 0.08])
    truth, estimates = [], []
    for step in range(31):
        if step:
            turn = 0.07 if 15 <= step <= 28 else 0.0
            pose[:2] += 0.13*np.array([np.cos(pose[2]), np.sin(pose[2])])
            pose[2] += turn
            pf.predict(0.13 + rng.normal(0, 0.015), 0, turn + rng.normal(0, 0.012))
        ranges = scan(grid, resolution, pose, angles, 9.0)
        ranges = np.where(ranges < 9, ranges + rng.normal(0, 0.02, len(angles)), 9)
        pf.update(angles, ranges, 9.0)
        estimates.append(pf.estimate())
        truth.append(pose.copy())
        pf.resample()
    truth, estimates = np.array(truth), np.array(estimates)
    errors = np.linalg.norm(truth[:, :2]-estimates[:, :2], axis=1)
    print(f'Position RMSE: {np.sqrt(np.mean(errors**2)):.3f} m')
    print(f'Final position error: {errors[-1]:.3f} m')
    fig, ax = plt.subplots()
    ax.imshow(grid, cmap='Greys', origin='lower', interpolation='nearest',
              extent=(0, grid.shape[1]*resolution, 0, grid.shape[0]*resolution))
    ax.plot(*truth[:, :2].T, label='Ground truth', linewidth=3)
    ax.plot(*estimates[:, :2].T, '.--', label='Particle filter')
    ax.set(xlabel='x (m)', ylabel='y (m)', title='Localisation on a known 2D map')
    ax.legend()
    out = Path(__file__).resolve().parent / 'results' / 'localisation_demo.png'
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches='tight')
    print(f'Saved {out}')
    if args.show:
        plt.show()
    plt.close(fig)


if __name__ == '__main__':
    main()
