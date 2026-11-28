"""Training and evaluation harness for the DQN controller.

Works with any Gymnasium env that has a 1-D Box observation and a Discrete
action space: the mock task env (experiments/mock_env.py), CartPole-v1 (a
check of the learning step) and the 2D simulator (sim2d/env.py, env "tdgh").

Episode seeds: episode i of a split ("train", "valid", "test") is reset with
a seed that depends only on (seed, split, i). So every policy evaluated with
the same seed sees the same episodes, and training never sees the valid or
test episodes. Periodic evals during training use "valid"; the final eval and
experiments/evaluate.py use "test".
"""
import csv
import dataclasses
import json
import math
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
import numpy as np

from core.policies.base import Policy
from core.policies.dqn import DQNAgent, feature_indices, make_features
from core.reward import Outcome
from core.types import ACTION_SETS, Observation
from experiments.config import ENV_NAMES, TASK_ENVS, TrainConfig, config_to_dict, resolve_sim
from experiments.mock_env import MockEnvConfig, MockTDGHEnv

RESULTS_DIR = Path(__file__).resolve().parent / "results"
SPLITS = {"train": 0, "valid": 1, "test": 2}
TASK_OUTCOMES = tuple(o.value for o in Outcome)
# Outcomes for envs that report none in info (CartPole): pole fell, or time limit reached.
OTHER_OUTCOMES = ("terminated", "time_limit")

LEARNING_STEP_MESSAGE = (
    "the DQN learning step is not implemented yet. Write DQNAgent.compute_td_loss and "
    "DQNAgent.train_step in core/policies/dqn.py (see their docstrings), check them with "
    "'python -m pytest tests/test_dqn.py' and 'python -m experiments.cartpole_check', "
    "then train again.")
TDGH_STUB_MESSAGE = (
    "sim2d.env.TDGHEnv (the 2D simulator) raised NotImplementedError while it was being built: "
    "part of it is still a stub (see the error above). Use env 'mock' until it exists, "
    "or finish that part first.")


class LearningStepNotImplemented(NotImplementedError):
    """DQNAgent.train_step or compute_td_loss is still the stub."""


# ------------------------------------------------------------------ envs and seeds

def make_env(name: str, n_actions: int = 4, battery_size: str = "medium",
             mock_overrides: dict | None = None, sim_overrides: dict | None = None) -> gym.Env:
    """Env by name: "mock" (MockTDGHEnv), "cartpole" (CartPole-v1) or "tdgh" (sim2d.env.TDGHEnv).

    mock_overrides are MockEnvConfig fields, sim_overrides Sim2DConfig fields.
    """
    if name == "cartpole":
        return gym.make("CartPole-v1")
    if name == "mock":
        return MockTDGHEnv(MockEnvConfig.from_dict(mock_overrides or {}), n_actions=n_actions,
                           battery_size=battery_size)
    if name == "tdgh":
        from sim2d.config import Sim2DConfig  # imported here: the simulator is a separate module
        from sim2d.env import TDGHEnv
        try:
            return TDGHEnv(Sim2DConfig.from_dict(sim_overrides or {}), n_actions=n_actions,
                           battery_size=battery_size)
        except NotImplementedError as e:
            raise NotImplementedError(TDGH_STUB_MESSAGE) from e
    raise ValueError(f"unknown env {name!r}, expected one of {ENV_NAMES}")


def energy_settings(env: gym.Env) -> dict:
    """capacity_wh and llm_call_wh of a task env, for run summaries and eval headers ({} otherwise).

    capacity_wh is a dict of every size when the env draws one per episode ("mixed").
    """
    env = getattr(env, "unwrapped", env)  # no attribute look-ups through gymnasium wrappers
    cfg, size = getattr(env, "cfg", None), getattr(env, "battery_size", None)
    if cfg is None or not hasattr(cfg, "battery_wh") or not hasattr(cfg, "llm_call_wh"):
        return {}
    capacity = cfg.battery_wh[size] if size in cfg.battery_wh else dict(cfg.battery_wh)
    return {"capacity_wh": capacity, "llm_call_wh": cfg.llm_call_wh}


def episode_seed(seed: int | None, index: int, split: str = "test") -> int | None:
    """Reset seed of episode `index` in a split; None when seed is None (unseeded)."""
    if seed is None:
        return None
    if split not in SPLITS:
        raise ValueError(f"split must be one of {sorted(SPLITS)}, got {split!r}")
    entropy = (int(seed), SPLITS[split], int(index))
    return int(np.random.SeedSequence(entropy).generate_state(1)[0])


# ------------------------------------------------------------------ episodes

EPISODE_COLUMNS = ("episode", "seed", "return", "length", "outcome", "success", "energy_wh",
                   "time_s", "llm_calls", "llm_agreements", "shield_interventions",
                   "wasted_distance_m", "path_length_m", "optimal_path_m", "spl", "epsilon",
                   "mean_loss", "steps")


@dataclass
class EpisodeRecord:
    """Totals for one episode. epsilon, mean_loss and steps are only set in training."""
    episode: int
    seed: int | None
    episode_return: float
    length: int
    outcome: str                 # an Outcome value, or "terminated" / "time_limit"
    success: bool
    energy_wh: float = 0.0
    time_s: float = 0.0                  # sum of info["elapsed_s"]
    llm_calls: int = 0
    llm_agreements: int | None = None    # LLM answers that matched the planner; None if not reported
    shield_interventions: int = 0
    wasted_distance_m: float = 0.0
    path_length_m: float | None = None   # task envs only
    optimal_path_m: float | None = None  # task envs only
    epsilon: float | None = None         # at the end of the episode
    mean_loss: float | None = None       # mean train_step loss during the episode
    steps: int | None = None             # agent.steps at the end of the episode

    @property
    def spl(self) -> float | None:
        """Success weighted by path length, S * optimal / max(path, optimal). None without paths."""
        if self.path_length_m is None or self.optimal_path_m is None:
            return None
        if not self.success:
            return 0.0
        longest = max(self.path_length_m, self.optimal_path_m)
        return 1.0 if longest <= 0.0 else self.optimal_path_m / longest

    def to_row(self) -> dict:
        """Row for episodes.csv (EPISODE_COLUMNS)."""
        return {
            "episode": self.episode, "seed": self.seed, "return": self.episode_return,
            "length": self.length, "outcome": self.outcome, "success": int(self.success),
            "energy_wh": self.energy_wh, "time_s": self.time_s, "llm_calls": self.llm_calls,
            "llm_agreements": self.llm_agreements, "shield_interventions": self.shield_interventions,
            "wasted_distance_m": self.wasted_distance_m, "path_length_m": self.path_length_m,
            "optimal_path_m": self.optimal_path_m, "spl": self.spl, "epsilon": self.epsilon,
            "mean_loss": self.mean_loss, "steps": self.steps,
        }


def _outcome_name(value) -> str:
    try:
        return Outcome(value).value
    except ValueError:
        return str(value)


def run_episode(env: gym.Env, select_action, *, seed: int | None = None, options: dict | None = None,
                on_step=None, episode: int = 0) -> EpisodeRecord:
    """Roll out one episode; shared by training and evaluation.

    select_action(obs) -> action index, given the env observation.
    on_step(obs, action, reward, next_obs, terminated, truncated, info) runs
    after every step (training stores the transition there). Observations
    are copied, so an env may refill one array in place.
    Envs without info["outcome"] (CartPole) get "time_limit" when truncated,
    which counts as a success, else "terminated". A step that reports an
    outcome must have terminated=True (core/reward.py); else ValueError.
    """
    obs, _ = env.reset(seed=seed, options=options)
    obs = np.array(obs, copy=True)
    total = energy = time_s = wasted = 0.0
    length = llm_calls = agreements = shield = 0
    agreements_reported = False
    terminated = truncated = False
    info: dict = {}
    while not (terminated or truncated):
        action = int(select_action(obs))
        next_obs, reward, terminated, truncated, info = env.step(action)
        next_obs = np.array(next_obs, copy=True)
        terminated, truncated, reward = bool(terminated), bool(truncated), float(reward)
        if "outcome" in info and not terminated:
            raise ValueError(
                f"the env reported outcome {info['outcome']!r} with terminated=False "
                f"(truncated={truncated}). Every Outcome must end the episode with terminated=True, "
                "so its terminal reward is not bootstrapped (see core/reward.py).")
        if on_step is not None:
            on_step(obs, action, reward, next_obs, terminated, truncated, info)
        total += reward
        length += 1
        energy += float(info.get("energy_wh", 0.0))
        time_s += float(info.get("elapsed_s", 0.0))
        wasted += float(info.get("wasted_distance_m", 0.0))
        llm_calls += bool(info.get("llm_called", False))
        if "llm_agreed" in info:
            agreements_reported = True
            agreements += bool(info["llm_agreed"])
        shield += bool(info.get("shield_intervened", False))
        obs = next_obs
    if "outcome" in info:
        outcome = _outcome_name(info["outcome"])
        success = outcome == Outcome.SUCCESS.value
    else:
        outcome = "terminated" if terminated else "time_limit"
        success = not terminated
    path = info.get("path_length_m")
    optimal = info.get("optimal_path_m")
    return EpisodeRecord(
        episode=episode, seed=seed, episode_return=total, length=length, outcome=outcome,
        success=success, energy_wh=energy, time_s=time_s, llm_calls=llm_calls,
        llm_agreements=agreements if agreements_reported else None, shield_interventions=shield,
        wasted_distance_m=wasted, path_length_m=None if path is None else float(path),
        optimal_path_m=None if optimal is None else float(optimal))


# ------------------------------------------------------------------ evaluation

def evaluate_agent(agent: DQNAgent, env: gym.Env, episodes: int, *, seed: int | None = 0,
                   split: str = "test", battery_blind: bool | None = None,
                   options: dict | None = None) -> list[EpisodeRecord]:
    """Greedy rollouts of a DQNAgent. battery_blind defaults to agent.metadata (else False)."""
    if battery_blind is None:
        battery_blind = bool(agent.metadata.get("battery_blind", False))

    def select(obs):
        return agent.act(make_features(obs, battery_blind), explore=False)

    return [run_episode(env, select, seed=episode_seed(seed, i, split), options=options, episode=i)
            for i in range(int(episodes))]


def evaluate_policy(policy: Policy, env: gym.Env, episodes: int, *, seed: int | None = 0,
                    split: str = "test", options: dict | None = None) -> list[EpisodeRecord]:
    """Rollouts of a Policy (baselines, DQNPolicy) on a task env.

    env vector -> Observation.from_array -> policy.act -> index in ACTION_SETS[n].
    policy.reset() runs before every episode.
    """
    n = int(env.action_space.n)
    if n not in ACTION_SETS:
        raise ValueError(f"evaluate_policy needs a task env with {sorted(ACTION_SETS)} actions, got {n}")
    actions = ACTION_SETS[n]

    def select(obs):
        action = policy.act(Observation.from_array(obs))
        try:
            return actions.index(action)
        except ValueError:
            names = [a.name for a in actions]
            raise ValueError(f"{type(policy).__name__} chose {action!r}, which is not in the "
                             f"{n}-action set {names}") from None

    records = []
    for i in range(int(episodes)):
        policy.reset()
        records.append(run_episode(env, select, seed=episode_seed(seed, i, split),
                                   options=options, episode=i))
    return records


def summarise(records) -> dict:
    """Metrics over episodes. std_return is the population std over episodes.

    outcomes counts every outcome seen (all Outcome values, with zeros, for
    task envs). mean_spl is None when no record has path lengths.
    llm_agreement_rate: share of LLM calls whose answer was the planner's
    frontier; None without calls or when the env does not report llm_agreed.
    """
    records = list(records)
    if not records:
        raise ValueError("summarise needs at least one record")
    returns = np.array([r.episode_return for r in records], dtype=np.float64)
    outcomes = dict.fromkeys(TASK_OUTCOMES, 0) if any(r.outcome in TASK_OUTCOMES for r in records) else {}
    for r in records:
        outcomes[r.outcome] = outcomes.get(r.outcome, 0) + 1
    spls = [r.spl for r in records if r.spl is not None]
    reported = [r for r in records if r.llm_agreements is not None]
    calls = sum(r.llm_calls for r in reported)

    def mean(values):
        return float(np.mean(np.asarray(list(values), dtype=np.float64)))

    return {
        "episodes": len(records),
        "success_rate": mean(r.success for r in records),
        "mean_return": float(returns.mean()),
        "std_return": float(returns.std()),
        "mean_length": mean(r.length for r in records),
        "mean_energy_wh": mean(r.energy_wh for r in records),
        "mean_time_s": mean(r.time_s for r in records),
        "mean_llm_calls": mean(r.llm_calls for r in records),
        "llm_agreement_rate": sum(r.llm_agreements for r in reported) / calls if calls else None,
        "shield_interventions": int(sum(r.shield_interventions for r in records)),
        "mean_wasted_distance_m": mean(r.wasted_distance_m for r in records),
        "mean_spl": mean(spls) if spls else None,
        "outcomes": outcomes,
    }


def aggregate_seeds(summaries: list[dict]) -> dict:
    """Mean and std across seeds of each summarise() metric (sample std, ddof=1; 0 for one seed).

    Outcome counts become rates (count / episodes) first.
    """
    if not summaries:
        raise ValueError("aggregate_seeds needs at least one summary")

    def stats(values):
        values = [float(v) for v in values if v is not None]
        if not values:
            return None
        arr = np.asarray(values)
        return {"mean": float(arr.mean()), "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0}

    metrics = [k for k, v in summaries[0].items()
               if k not in ("episodes", "outcomes") and (v is None or isinstance(v, (int, float)))]
    out = {k: stats(s.get(k) for s in summaries) for k in metrics}
    names = sorted({name for s in summaries for name in s["outcomes"]},
                   key=lambda n: (n not in TASK_OUTCOMES, n))
    out["outcome_rates"] = {n: stats(s["outcomes"].get(n, 0) / s["episodes"] for s in summaries)
                            for n in names}
    out["seeds"] = len(summaries)
    return out


# ------------------------------------------------------------------ training

EVAL_COLUMNS = ("split", "episode", "steps", "updates", "epsilon", "episodes", "success_rate",
                "mean_return", "std_return", "mean_length", "mean_energy_wh", "mean_time_s",
                "mean_llm_calls", "llm_agreement_rate", "shield_interventions",
                "mean_wasted_distance_m", "mean_spl",
                *(f"n_{o}" for o in TASK_OUTCOMES + OTHER_OUTCOMES))


def _eval_row(split: str, episode: int, agent: DQNAgent, s: dict) -> dict:
    row = {"split": split, "episode": episode, "steps": agent.steps, "updates": agent.updates,
           "epsilon": agent.epsilon.value(agent.steps)}
    row.update({k: v for k, v in s.items() if k != "outcomes"})
    row.update({f"n_{o}": n for o, n in s["outcomes"].items()})
    return row


def _train_step(agent: DQNAgent) -> float:
    try:
        loss = agent.train_step()
    except NotImplementedError as e:
        raise LearningStepNotImplemented(LEARNING_STEP_MESSAGE) from e
    return math.nan if loss is None else float(loss)


def _save(agent: DQNAgent, path: Path, episodes: int) -> None:
    agent.metadata["episodes"] = episodes
    agent.save(path)


RUN_FILES = ("config.json", "episodes.csv", "evals.csv", "summary.json", "best.pt", "final.pt")


def run_outputs(out_dir) -> list[Path]:
    """Files an earlier run left in out_dir: RUN_FILES and checkpoints/*.pt."""
    out_dir = Path(out_dir)
    found = [out_dir / name for name in RUN_FILES if (out_dir / name).is_file()]
    return found + sorted((out_dir / "checkpoints").glob("*.pt"))


def default_out_dir(name: str) -> Path:
    """A new folder experiments/results/<name>_<timestamp>[_k] (not created)."""
    base = RESULTS_DIR / f"{name}_{time.strftime('%Y%m%d-%H%M%S')}"
    out, k = base, 1
    while out.exists():
        out, k = base.with_name(f"{base.name}_{k}"), k + 1
    return out


def run_name(cfg: TrainConfig) -> str:
    """Short folder name for a run, e.g. mock_4a_small_blind_seed0."""
    if cfg.env not in TASK_ENVS:
        return f"{cfg.env}_seed{cfg.seed}"
    blind = "_blind" if cfg.battery_blind else ""
    return f"{cfg.env}_{cfg.n_actions}a_{cfg.battery_size}{blind}_seed{cfg.seed}"


def train(cfg: TrainConfig, out_dir, *, env: gym.Env | None = None, eval_env: gym.Env | None = None,
          log=print, overwrite: bool = False) -> dict:
    """Train a DQNAgent as cfg says; write the run to out_dir and return its summary.

    Writes config.json, episodes.csv, evals.csv, checkpoints/ (every
    cfg.checkpoint_every episodes), best.pt (best valid eval after the first
    gradient update), final.pt and summary.json. An out_dir that already
    holds a run raises FileExistsError, unless overwrite=True, which deletes
    that run's files first. env / eval_env replace the envs built from cfg
    (for tests). log=None is silent. Raises LearningStepNotImplemented while
    DQNAgent.train_step is the stub. For env "tdgh", cfg.sim is first resolved
    to every Sim2DConfig setting (config.resolve_sim), so config.json and the
    checkpoints record the whole world the policy was trained in.
    """
    log = log or (lambda *args, **kwargs: None)
    if cfg.env == "tdgh":
        # Record (and train in) the whole world, not just the overrides: see config.resolve_sim.
        cfg = dataclasses.replace(cfg, sim=resolve_sim(cfg.sim))
    out_dir = Path(out_dir)
    old = run_outputs(out_dir)
    if old and not overwrite:
        raise FileExistsError(f"{out_dir} already holds a run ({', '.join(p.name for p in old[:3])}"
                              f"{', ...' if len(old) > 3 else ''}); use a new folder or overwrite it")
    for path in old:
        path.unlink()
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(config_to_dict(cfg), indent=2) + "\n",
                                         encoding="utf-8")
    owned = []  # envs built here, closed at the end
    if env is None:
        env = make_env(cfg.env, cfg.n_actions, cfg.battery_size, cfg.mock, cfg.sim)
        owned.append(env)
    if eval_env is None and cfg.eval_episodes > 0:
        eval_env = make_env(cfg.env, cfg.n_actions, cfg.battery_size, cfg.mock, cfg.sim)
        owned.append(eval_env)
    try:
        return _train(cfg, out_dir, ckpt_dir, env, eval_env, log)
    finally:
        for e in owned:
            e.close()


def _train(cfg, out_dir, ckpt_dir, env, eval_env, log) -> dict:
    shape = env.observation_space.shape
    if shape is None or len(shape) != 1:
        raise ValueError(f"train needs a 1-D Box observation, got shape {shape}")
    n_actions = int(env.action_space.n)
    if cfg.env in TASK_ENVS and n_actions != cfg.n_actions:
        raise ValueError(f"cfg.n_actions is {cfg.n_actions} but the env has {n_actions} actions")
    blind, dqn = cfg.battery_blind, cfg.dqn
    n_features = len(feature_indices(blind, int(shape[0])))
    agent = DQNAgent(n_features, n_actions, dqn, seed=cfg.seed)
    agent.metadata.update(env=cfg.env, n_actions=n_actions, battery_blind=blind,
                          battery_size=cfg.battery_size, seed=cfg.seed, mock=dict(cfg.mock),
                          sim=dict(cfg.sim), episodes=0)
    losses: list[float] = []  # this episode's train_step losses
    train_calls = 0

    def select(obs):
        return agent.act(make_features(obs, blind), explore=True)

    def on_step(obs, action, reward, next_obs, terminated, truncated, info):
        nonlocal train_calls
        # Terminal flag = terminated only: a time-limit truncation still bootstraps.
        agent.observe(make_features(obs, blind), action, reward, make_features(next_obs, blind),
                      terminated, agent.discount(info.get("elapsed_s")))
        if agent.steps % dqn.train_every == 0 and agent.ready_to_train():
            train_calls += 1
            losses.append(_train_step(agent))
        if agent.steps % dqn.target_update_every == 0:
            agent.sync_target()

    def evaluate(split):
        return summarise(evaluate_agent(agent, eval_env, cfg.eval_episodes, seed=cfg.seed,
                                        split=split, battery_blind=blind))

    log_every = cfg.eval_every or max(1, cfg.episodes // 10)
    history: deque[EpisodeRecord] = deque(maxlen=max(100, log_every))  # recent episodes
    best = solved_at = final = None
    done = 0
    t0 = time.perf_counter()
    with open(out_dir / "episodes.csv", "w", newline="", encoding="utf-8") as ep_file, \
            open(out_dir / "evals.csv", "w", newline="", encoding="utf-8") as ev_file:
        episodes_csv = csv.DictWriter(ep_file, fieldnames=EPISODE_COLUMNS)
        evals_csv = csv.DictWriter(ev_file, fieldnames=EVAL_COLUMNS, extrasaction="ignore")
        episodes_csv.writeheader()
        evals_csv.writeheader()
        for ep in range(cfg.episodes):
            losses.clear()
            record = run_episode(env, select, seed=episode_seed(cfg.seed, ep, "train"),
                                 on_step=on_step, episode=ep)
            record.epsilon = agent.epsilon.value(agent.steps)
            record.mean_loss = float(np.mean(losses)) if losses else None
            record.steps = agent.steps
            history.append(record)
            episodes_csv.writerow(record.to_row())
            done = ep + 1
            if cfg.checkpoint_every and done % cfg.checkpoint_every == 0:
                _save(agent, ckpt_dir / f"episode_{done:06d}.pt", done)
            ev = None
            if cfg.eval_every and done % cfg.eval_every == 0:
                ev = evaluate("valid")
                evals_csv.writerow(_eval_row("valid", done, agent, ev))
                # best.pt and the solved check only count a network that has been trained:
                # during the warmup the eval just scores the random initial weights.
                trained = agent.updates > 0
                if trained and (best is None or ev["mean_return"] >= best["mean_return"]):
                    best = {"episode": done, "steps": agent.steps, "updates": agent.updates,
                            "mean_return": ev["mean_return"], "success_rate": ev["success_rate"]}
                    _save(agent, out_dir / "best.pt", done)  # ties go to the later, more trained net
                if (trained and cfg.solved_mean_return is not None
                        and ev["mean_return"] >= cfg.solved_mean_return):
                    solved_at = done
            if done % log_every == 0 or solved_at:
                ep_file.flush()
                ev_file.flush()
                recent = summarise(list(history)[-log_every:])
                line = (f"episode {done}/{cfg.episodes} | steps {agent.steps} | updates {agent.updates}"
                        f" | eps {agent.epsilon.value(agent.steps):.3f} | train return "
                        f"{recent['mean_return']:.2f} success {recent['success_rate']:.2f}")
                if ev is not None:
                    line += f" | valid return {ev['mean_return']:.2f} success {ev['success_rate']:.2f}"
                log(f"{line} | {time.perf_counter() - t0:.0f} s")
            if solved_at:
                log(f"solved: valid mean return {ev['mean_return']:.2f} >= {cfg.solved_mean_return}")
                break
        _save(agent, out_dir / "final.pt", done)
        if cfg.eval_episodes > 0:
            final = evaluate("test")
            evals_csv.writerow(_eval_row("test", done, agent, final))
            log(f"final eval (test split, {final['episodes']} episodes): mean return "
                f"{final['mean_return']:.2f} +- {final['std_return']:.2f}, success "
                f"{final['success_rate']:.2f}")

    warnings = []
    if train_calls == 0:
        need = max(dqn.batch_size, dqn.warmup_steps)
        warnings.append(f"no gradient updates were done: training starts once the buffer holds "
                        f"max(batch_size, warmup_steps) = {need} transitions, and this run stored "
                        f"{agent.steps}. Run more episodes or lower dqn.warmup_steps.")
    elif agent.updates == 0:
        warnings.append(f"train_step was called {train_calls} times but agent.updates is still 0 "
                        f"(train_step should do self.updates += 1).")
    summary = {
        "status": "solved" if solved_at else "completed",
        "env": cfg.env, "n_actions": n_actions, "battery_size": cfg.battery_size,
        **energy_settings(env),
        "battery_blind": blind, "seed": cfg.seed, "n_features": n_features,
        "episodes": done, "steps": agent.steps, "updates": agent.updates,
        "train_step_calls": train_calls, "seconds": round(time.perf_counter() - t0, 3),
        "solved_at_episode": solved_at,
        "best_eval": best,
        "final_eval": final,
        "train_last_100": summarise(list(history)[-100:]),
        "warnings": warnings,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
