"""Run recovery experiments and summarise their printed results."""
import argparse
import csv
from pathlib import Path
import re
import statistics
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4]
    )
    args = parser.parse_args()

    if any(seed < 0 for seed in args.seeds):
        parser.error("Seeds must be non-negative.")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Seeds must not contain duplicates.")

    folder = Path(__file__).resolve().parent
    output = folder / "results"
    output.mkdir(exist_ok=True)

    rows = []
    for seed in args.seeds:
        print(f"Running seed {seed}...", flush=True)
        run = subprocess.run(
            [
                sys.executable,
                "-u",
                str(folder / "demo_recovery.py"),
                "--seed",
                str(seed),
            ],
            cwd=folder,
            capture_output=True,
            text=True,
        )

        log = run.stdout
        if run.stderr:
            log += "\nSTDERR:\n" + run.stderr
        (output / f"recovery_seed_{seed}.txt").write_text(
            log, encoding="utf-8"
        )

        if run.returncode != 0:
            raise RuntimeError(
                f"Seed {seed} failed. See its saved log."
            )

        for mode in ("OFF", "ON"):
            pattern = (
                rf"^Injection {mode}: "
                r"(?:recovery confirmed after (\d+) "
                r"post-teleport observations"
                r"|recovery criterion not reached)$"
            )
            matches = list(
                re.finditer(pattern, run.stdout, re.MULTILINE)
            )
            if len(matches) != 1:
                raise RuntimeError(
                    f"Cannot read seed {seed}, injection {mode}. "
                    "Check its saved log."
                )

            count = matches[0].group(1)
            rows.append({
                "seed": seed,
                "injection": mode,
                "recovered": count is not None,
                "observations_to_confirm": (
                    int(count) if count is not None else ""
                ),
            })

    seed_label = "_".join(str(seed) for seed in args.seeds)
    summary = output / f"recovery_summary_seeds_{seed_label}.csv"
    with summary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print("\nSeed | Injection | Recovery observations")
    for row in rows:
        result = (
            row["observations_to_confirm"]
            if row["recovered"]
            else "Not recovered"
        )
        print(f'{row["seed"]:4} | {row["injection"]:9} | {result}')

    for mode in ("OFF", "ON"):
        selected = [row for row in rows if row["injection"] == mode]
        counts = [
            row["observations_to_confirm"]
            for row in selected if row["recovered"]
        ]
        print(f"\nInjection {mode}: {len(counts)}/{len(selected)} recovered")
        if counts:
            print(
                "Successful runs only: "
                f"mean={statistics.mean(counts):.2f}, "
                f"median={statistics.median(counts):g} observations"
            )

    print(f"\nSummary saved to: {summary}")


if __name__ == "__main__":
    main()