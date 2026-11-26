"""Compare localisation recovery with and without random particle injection."""
from pathlib import Path
import sys
import argparse

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.grid import OccupancyGrid
from core.particle_filter import ParticleFilter


def simulate_scan(grid, pose, angles, max_range):
    distances = np.arange(
        grid.resolution / 8, max_range, grid.resolution / 8
    )
    bearings = pose[2] + angles[:, None]
    x = pose[0] + np.cos(bearings) * distances
    y = pose[1] + np.sin(bearings) * distances

    cols = np.floor((x - grid.origin[0]) / grid.resolution).astype(int)
    rows = np.floor((y - grid.origin[1]) / grid.resolution).astype(int)

    inside = (
        (rows >= 0) & (rows < grid.data.shape[0])
        & (cols >= 0) & (cols < grid.data.shape[1])
    )
    hits = np.zeros_like(inside)
    hits[inside] = grid.data[rows[inside], cols[inside]] == 100

    return np.where(
        hits.any(axis=1),
        distances[hits.argmax(axis=1)],
        max_range,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--show", action="store_true")
    parser.add_argument(
        "--teleport-pose", type=float, nargs=3,
        default=[4.4, 3.4, 1.2],
        metavar=("X", "Y", "YAW"),
    )
    parser.add_argument("--sensor-noise", type=float, default=0.02)
    args = parser.parse_args()
    seed = args.seed
    data = np.zeros((22, 32), dtype=int)
    data[[0, -1], :] = 100
    data[:, [0, -1]] = 100
    data[12:18, 5:10] = 100
    data[2:10, 23:26] = 100
    data[16:, 20:22] = 100
    grid = OccupancyGrid(data, resolution=0.25)
    if seed < 0:
        parser.error("--seed must be non-negative")

    teleport_pose = np.asarray(args.teleport_pose, dtype=float)
    if not np.all(np.isfinite(teleport_pose)):
        parser.error("--teleport-pose must contain finite values")

    if not grid.is_free(grid.world_to_cell(*teleport_pose[:2])):
        parser.error("--teleport-pose must be inside a free map cell")

    if not np.isfinite(args.sensor_noise) or args.sensor_noise < 0:
        parser.error("--sensor-noise must be finite and non-negative")
    angles = np.linspace(-np.pi, np.pi, 32, endpoint=False)
    max_range = 9.0
    teleport_step = 20
    steps = 100

    filters = {
        "Injection OFF": ParticleFilter(
            grid, n_particles=2000, random_injection=False, seed=seed
        ),
        "Injection ON": ParticleFilter(
            grid, n_particles=2000, random_injection=True, seed=seed
        ),
    }
    # Start both filters near the same known initial pose.
    # This initial pose is supplied only before the experiment.
    initial_pose = np.array([1.4, 1.3, 0.08])
    initial_rng = np.random.default_rng(seed + 1000)
    initial_particles = initial_pose + initial_rng.normal(
        loc=0.0,
        scale=[0.05, 0.05, 0.03],
        size=(2000, 3),
    )
    initial_particles[:, 2] = (
        initial_particles[:, 2] + np.pi
    ) % (2 * np.pi) - np.pi

    for pf in filters.values():
        pf.max_range = max_range
        pf.particles[:] = initial_particles.copy()
        pf.weights[:] = 1.0 / len(pf.weights)

    position_errors = {name: [] for name in filters}
    angle_errors = {name: [] for name in filters}
    sensor_rng = np.random.default_rng(seed + 2000)

    for step in range(steps):
        if step < teleport_step:
            truth = np.array([1.4, 1.3, 0.08])
        else:
            truth = teleport_pose.copy()

        ranges = simulate_scan(grid, truth, angles, max_range)
        noise = sensor_rng.normal(0, args.sensor_noise, len(angles))
        ranges = np.where(
            ranges < max_range,
            np.clip(ranges + noise, 0.001, max_range),
            max_range,
        )

        for name, pf in filters.items():
            # Teleportation is not reported as an odometry displacement.
            pf.predict((0.0, 0.0, 0.0))
            pf.update(ranges, angles)
            estimate = np.asarray(pf.estimate())

            position_error = np.linalg.norm(estimate[:2] - truth[:2])
            angle_error = abs(
                (estimate[2] - truth[2] + np.pi) % (2 * np.pi) - np.pi
            )
            position_errors[name].append(position_error)
            angle_errors[name].append(np.degrees(angle_error))

    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)

    for name in filters:
        position = np.asarray(position_errors[name])
        heading = np.asarray(angle_errors[name])
        axes[0].plot(position, label=name)
        axes[1].plot(heading, label=name)

        # Initial evaluation criterion: five consecutive accurate observations.
        accurate = (position <= 0.3) & (heading <= 15)
        recovery_count = None
        for end in range(teleport_step + 4, steps):
            if accurate[end - 4:end + 1].all():
                recovery_count = end - teleport_step + 1
                break

        before_position = position[teleport_step - 5:teleport_step].mean()
        print(f"{name}: mean position error before teleport = "
              f"{before_position:.3f} m")
        if recovery_count is None:
            print(f"{name}: recovery criterion not reached")
        else:
            print(f"{name}: recovery confirmed after "
                  f"{recovery_count} post-teleport observations")

    for ax in axes:
        ax.axvline(teleport_step, color="black", linestyle=":",
                   label="Robot teleported")
        ax.legend()
        ax.grid(alpha=0.3)

    axes[0].axhline(0.3, color="grey", linestyle="--")
    axes[1].axhline(15, color="grey", linestyle="--")
    axes[0].set_ylabel("Position error (m)")
    axes[1].set_ylabel("Heading error (degrees)")
    axes[1].set_xlabel("Observation index")
    axes[0].set_title(f"2D localisation recovery — seed {seed}")
    fig.tight_layout()

    output = Path(__file__).resolve().parent / "results"
    default_scenario = (
        np.array_equal(teleport_pose, [4.4, 3.4, 1.2])
        and args.sensor_noise == 0.02
    )
    if not default_scenario:
        pose_label = "_".join(str(float(value)) for value in teleport_pose)
        output = output / (
            f"pose_{pose_label}_noise_{args.sensor_noise}"
        )
    output.mkdir(parents=True, exist_ok=True)

    print(
        f"Scenario: teleport_pose={teleport_pose.tolist()}, "
        f"sensor_noise={args.sensor_noise}"
    )
    print(f"Output directory: {output}")
    fig.savefig(output / f"recovery_seed_{seed}.png", dpi=150)
    if args.show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()