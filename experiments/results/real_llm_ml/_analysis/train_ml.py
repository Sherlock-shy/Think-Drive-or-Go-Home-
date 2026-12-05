"""Train the DQN with the measured LLM numbers on the medium and the large battery (4 Dec, written by Claude).

Plan: REPORT_NOTES.md, section 4, "The measured LLM numbers on the medium and large battery".
It waits until the game on this PC is closed (or until the time given), then trains at the lowest priority.
    python train_ml.py [latest start, HH:MM, default 02:00] [runs at a time, default 4]
"""
import datetime as dt
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
F = ROOT / "experiments/results/real_llm_ml"
GAME = "AOT3_Demo.exe"
IDLE = 0x40  # IDLE_PRIORITY_CLASS
latest = sys.argv[1] if len(sys.argv) > 1 else "02:00"
at_once = int(sys.argv[2]) if len(sys.argv) > 2 else 4


def say(*a):
    print(dt.datetime.now().strftime("%H:%M:%S"), *a, flush=True)


def game_is_on():
    r = subprocess.run(["tasklist", "/FI", f"IMAGENAME eq {GAME}", "/NH"], capture_output=True, text=True)
    return GAME.lower() in r.stdout.lower()


h, m = map(int, latest.split(":"))
end = dt.datetime.now().replace(hour=h, minute=m, second=0)
if end < dt.datetime.now():
    end += dt.timedelta(days=1)
say("waiting until the game is closed, or until", end.strftime("%H:%M"))
gone = 0
while dt.datetime.now() < end and gone < 3:  # closed for 3 minutes in a row
    gone = 0 if game_is_on() else gone + 1
    time.sleep(60)
say("starting; game still on:", game_is_on())

env = dict(os.environ, PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1")
jobs = [(b, s) for s in range(5) for b in ("medium", "large")]
running = []
while jobs or running:
    for job in [j for j in running if j[0].poll() is not None]:
        running.remove(job)
        say("done", job[1], "exit code", job[0].returncode)
    while jobs and len(running) < at_once:
        b, s = jobs.pop(0)
        name = f"{b}_real_seed{s}"
        log = open(F / "_analysis/logs" / f"{name}.log", "w", encoding="utf-8")
        p = subprocess.Popen([sys.executable, "-s", "-m", "experiments.train_dqn", "--config",
                              str(F / "_analysis/cfg_real_llm.json"), "--battery", b, "--seed", str(s),
                              "--out", str(F / name)], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                             creationflags=IDLE)
        running.append((p, name))
        say("started", name)
    time.sleep(5)
say("all runs finished")
