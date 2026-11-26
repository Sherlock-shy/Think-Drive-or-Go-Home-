"""Tests for the training harness: experiments/config.py, harness.py and the CLIs.

The learning step is the RL owner's part, so most runs replace
DQNAgent.train_step with a no-op (or a fake that nudges the weights). Runs are
tiny and write only to pytest's tmp_path.
"""
import csv
import json
import math

import gymnasium as gym
import numpy as np
import pytest
import torch

from core.policies.base import Policy
from core.policies.dqn import DQNAgent, DQNConfig, DQNPolicy, EpsilonSchedule, make_features
from core.reward import Outcome, RewardConfig
from core.types import ACTION_SETS, BATTERY_FIELDS, OBS_DIM, OBS_FIELDS, Action, Observation
from experiments import cartpole_check, evaluate, train_dqn
from experiments.config import TrainConfig, config_to_dict, load_config
from experiments.harness import (EPISODE_COLUMNS, EVAL_COLUMNS, EpisodeRecord,
                                 LearningStepNotImplemented, aggregate_seeds, episode_seed,
                                 evaluate_agent, evaluate_policy, make_env, run_episode, summarise,
                                 train)
from experiments.mock_env import MockTDGHEnv

TASK_OUTCOMES = {o.value for o in Outcome}
KEEP = [i for i, name in enumerate(OBS_FIELDS) if name not in BATTERY_FIELDS]  # battery-blind features
SMALL_DQN = dict(hidden_sizes=[16], batch_size=8, buffer_size=500, warmup_steps=16,
                 eps_decay_steps=100, target_update_every=20)


def small_config(**overrides) -> TrainConfig:
    """A tiny mock run: 12 episodes, evals every 4, checkpoints every 6."""
    dqn = {**SMALL_DQN, **overrides.pop("dqn", {})}
    settings = dict(env="mock", episodes=12, eval_every=4, eval_episodes=3, checkpoint_every=6, dqn=dqn)
    settings.update(overrides)
    return TrainConfig(**settings)


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def run_files(out):
    return {p.name for p in out.iterdir()}


@pytest.fixture
def noop_train_step(monkeypatch):
    """train_step -> 0.0: counts an update but leaves the weights alone. Returns agent.steps at each call."""
    calls = []

    def fake(self):
        calls.append(self.steps)
        self.updates += 1
        return 0.0

    monkeypatch.setattr(DQNAgent, "train_step", fake)
    return calls


@pytest.fixture
def fake_learning(monkeypatch):
    """train_step that nudges the online net (seeded by agent.steps), so the weights change."""
    def fake(self):
        g = torch.Generator().manual_seed(self.steps)
        with torch.no_grad():
            for p in self.online.parameters():
                p.add_(0.1 * torch.randn(p.shape, generator=g))
        self.updates += 1
        return 0.5

    monkeypatch.setattr(DQNAgent, "train_step", fake)


@pytest.fixture
def stub_train_step(monkeypatch):
    """train_step that raises like the stub in core/policies/dqn.py."""
    def stub(self):
        raise NotImplementedError("Your part: implement the update step (see the docstring).")

    monkeypatch.setattr(DQNAgent, "train_step", stub)


@pytest.fixture
def observed(monkeypatch):
    """Every DQNAgent.observe call, as dicts."""
    calls = []
    original = DQNAgent.observe

    def spy(self, obs, action, reward, next_obs, terminated, discount):
        calls.append(dict(obs=np.array(obs), action=action, reward=reward,
                          next_obs=np.array(next_obs), terminated=terminated, discount=discount))
        original(self, obs, action, reward, next_obs, terminated, discount)

    monkeypatch.setattr(DQNAgent, "observe", spy)
    return calls


class Recorder(gym.Wrapper):
    """Keeps every (obs, action, reward, next_obs, terminated, truncated, info) of the env."""

    def __init__(self, env):
        super().__init__(env)
        self.steps, self._obs = [], None

    def reset(self, **kwargs):
        self._obs, info = self.env.reset(**kwargs)
        return self._obs, info

    def step(self, action):
        next_obs, reward, terminated, truncated, info = self.env.step(action)
        self.steps.append((self._obs, action, reward, next_obs, terminated, truncated, info))
        self._obs = next_obs
        return next_obs, reward, terminated, truncated, info


class Always(Policy):
    """Trivial policy: always the same action. Counts resets and keeps the observations."""

    def __init__(self, action):
        self.action, self.resets, self.seen = action, 0, []

    def act(self, obs):
        assert isinstance(obs, Observation)
        self.seen.append(obs)
        return self.action

    def reset(self):
        self.resets += 1


# ------------------------------------------------------------------ training runs

def test_mock_run_writes_all_outputs(tmp_path, noop_train_step, monkeypatch):
    synced = []
    original_sync = DQNAgent.sync_target
    monkeypatch.setattr(DQNAgent, "sync_target", lambda self: (synced.append(self.steps), original_sync(self)))
    cfg = small_config()
    out = tmp_path / "run"
    summary = train(cfg, out, log=None)

    assert {"config.json", "episodes.csv", "evals.csv", "checkpoints", "best.pt", "final.pt",
            "summary.json"} <= run_files(out)
    assert load_config(out / "config.json") == cfg
    assert json.loads((out / "summary.json").read_text(encoding="utf-8")) == summary
    assert sorted(p.name for p in (out / "checkpoints").iterdir()) == [
        "episode_000006.pt", "episode_000012.pt"]

    rows = read_csv(out / "episodes.csv")
    assert list(rows[0]) == list(EPISODE_COLUMNS)
    assert [int(r["episode"]) for r in rows] == list(range(12))
    assert all(r["outcome"] in TASK_OUTCOMES for r in rows)
    steps = [int(r["steps"]) for r in rows]
    assert np.cumsum([int(r["length"]) for r in rows]).tolist() == steps
    assert steps[-1] == summary["steps"] == DQNAgent.load(out / "final.pt").steps
    eps = EpsilonSchedule(cfg.dqn.eps_start, cfg.dqn.eps_end, cfg.dqn.eps_decay_steps)
    assert [float(r["epsilon"]) for r in rows] == pytest.approx([eps.value(s) for s in steps])

    # train_step every env step once the buffer holds max(batch_size, warmup_steps) = 16.
    assert noop_train_step == list(range(16, steps[-1] + 1))
    assert summary["train_step_calls"] == len(noop_train_step)
    for row in rows:  # mean_loss is empty until the first train_step
        assert row["mean_loss"] == ("" if int(row["steps"]) < 16 else "0.0")
    # Hard target syncs every target_update_every env steps.
    assert synced == list(range(20, steps[-1] + 1, 20))

    evals = read_csv(out / "evals.csv")
    assert list(evals[0]) == list(EVAL_COLUMNS)
    assert [(r["split"], int(r["episode"])) for r in evals] == [
        ("valid", 4), ("valid", 8), ("valid", 12), ("test", 12)]
    assert all(int(r["episodes"]) == 3 for r in evals)
    assert summary["status"] == "completed" and summary["episodes"] == 12
    assert summary["final_eval"]["episodes"] == 3
    assert float(evals[-1]["mean_return"]) == pytest.approx(summary["final_eval"]["mean_return"])

    meta = DQNAgent.load(out / "final.pt").metadata
    assert meta == {"env": "mock", "n_actions": 4, "battery_blind": False, "battery_size": "medium",
                    "seed": 0, "mock": {}, "sim": {}, "episodes": 12}
    assert DQNAgent.load(out / "checkpoints" / "episode_000006.pt").metadata["episodes"] == 6


def test_cartpole_run_writes_all_outputs(tmp_path, noop_train_step):
    cfg = TrainConfig(env="cartpole", episodes=4, eval_every=2, eval_episodes=2, checkpoint_every=2,
                      dqn=SMALL_DQN)
    summary = train(cfg, tmp_path, log=None)
    assert {"config.json", "episodes.csv", "evals.csv", "checkpoints", "final.pt",
            "summary.json"} <= run_files(tmp_path)
    assert len(list((tmp_path / "checkpoints").glob("*.pt"))) == 2
    rows = read_csv(tmp_path / "episodes.csv")
    assert len(rows) == 4 and all(r["outcome"] in {"terminated", "time_limit"} for r in rows)
    assert all(r["spl"] == "" and float(r["return"]) == int(r["length"]) for r in rows)  # reward 1 per step
    assert [r["split"] for r in read_csv(tmp_path / "evals.csv")] == ["valid", "valid", "test"]
    agent = DQNAgent.load(tmp_path / "final.pt")
    assert (agent.obs_dim, agent.n_actions) == (4, 2)
    assert summary["n_features"] == 4 and summary["final_eval"]["mean_spl"] is None


def test_battery_blind_agent_sees_six_features(tmp_path, noop_train_step, observed):
    env = Recorder(MockTDGHEnv())
    summary = train(small_config(battery_blind=True), tmp_path, env=env, log=None)
    agent = DQNAgent.load(tmp_path / "final.pt")
    assert agent.obs_dim == OBS_DIM - len(BATTERY_FIELDS) == 6 == summary["n_features"]
    assert agent.metadata["battery_blind"] is True
    assert len(observed) == len(env.steps) > 0
    for (obs, _, _, next_obs, *_), call in zip(env.steps, observed):
        assert call["obs"].shape == call["next_obs"].shape == (6,)
        np.testing.assert_array_equal(call["obs"], obs[KEEP])
        np.testing.assert_array_equal(call["next_obs"], next_obs[KEEP])
    assert DQNPolicy.from_checkpoint(tmp_path / "final.pt").battery_blind is True


def test_three_action_run(tmp_path, noop_train_step, observed):
    summary = train(small_config(n_actions=3), tmp_path, log=None)
    agent = DQNAgent.load(tmp_path / "final.pt")
    assert agent.n_actions == 3 == summary["n_actions"] == agent.metadata["n_actions"]
    assert {c["action"] for c in observed} <= {0, 1, 2}
    rows = read_csv(tmp_path / "episodes.csv")
    assert all(r["outcome"] in TASK_OUTCOMES and int(r["shield_interventions"]) <= 1 for r in rows)
    assert DQNPolicy.from_checkpoint(tmp_path / "final.pt").actions == ACTION_SETS[3]
    with pytest.raises(ValueError, match="n_actions"):
        train(small_config(n_actions=4), tmp_path / "bad", env=MockTDGHEnv(n_actions=3), log=None)


def test_time_limit_truncation_is_stored_as_non_terminal(tmp_path, noop_train_step, observed):
    env = Recorder(gym.make("CartPole-v1", max_episode_steps=20))  # random play often lasts 20 steps
    cfg = TrainConfig(env="cartpole", episodes=30, eval_every=0, eval_episodes=0, checkpoint_every=0,
                      dqn=SMALL_DQN)
    train(cfg, tmp_path, env=env, log=None)
    flags = [(te, tr) for *_, te, tr, _ in env.steps]
    assert any(tr and not te for te, tr in flags), "no episode hit the time limit"
    assert any(te for te, _ in flags), "no episode terminated"
    assert len(observed) == len(env.steps)
    for (obs, action, reward, next_obs, te, tr, _), call in zip(env.steps, observed):
        assert call["terminated"] == te  # True only for a real terminal state, never for truncation
        assert call["action"] == action and call["reward"] == reward
        np.testing.assert_array_equal(call["obs"], obs)
        np.testing.assert_array_equal(call["next_obs"], next_obs)  # the real s', not a reset obs
        assert call["discount"] == pytest.approx(cfg.dqn.gamma)
    outcomes = [r["outcome"] for r in read_csv(tmp_path / "episodes.csv")]
    assert outcomes.count("time_limit") == sum(tr and not te for te, tr in flags)


@pytest.mark.parametrize("time_scale_s", [None, 30.0])
def test_discount_uses_elapsed_s_when_time_scale_is_set(tmp_path, noop_train_step, observed, time_scale_s):
    env = Recorder(MockTDGHEnv())
    cfg = small_config(episodes=10, eval_every=0, eval_episodes=0,
                       dqn={"gamma": 0.9, "time_scale_s": time_scale_s})
    train(cfg, tmp_path, env=env, log=None)
    elapsed = [info["elapsed_s"] for *_, info in env.steps]
    assert len(observed) == len(elapsed) and len(set(elapsed)) > 1
    for (*_, terminated, _, _), e, call in zip(env.steps, elapsed, observed):
        expected = 0.9 if time_scale_s is None else 0.9 ** (e / time_scale_s)
        assert call["discount"] == pytest.approx(expected)
        assert call["terminated"] == terminated


def test_evals_do_not_change_training(tmp_path, fake_learning):
    with_evals = train(small_config(eval_every=2, eval_episodes=4), tmp_path / "a", log=None)
    without = train(small_config(eval_every=0, eval_episodes=0), tmp_path / "b", log=None)
    assert read_csv(tmp_path / "a" / "episodes.csv") == read_csv(tmp_path / "b" / "episodes.csv")
    assert with_evals["steps"] == without["steps"] and without["final_eval"] is None
    assert read_csv(tmp_path / "b" / "evals.csv") == []


def test_solved_mean_return_stops_early(tmp_path, noop_train_step):
    summary = train(small_config(episodes=100, eval_every=2, solved_mean_return=-1000.0), tmp_path,
                    log=None)
    evals = read_csv(tmp_path / "evals.csv")
    valid = [r for r in evals if r["split"] == "valid"]
    first_trained = next(int(r["episode"]) for r in valid if int(r["updates"]) > 0)
    assert all(int(r["updates"]) == 0 for r in valid[:-1])  # earlier evals were still in the warmup
    assert summary["status"] == "solved" and summary["solved_at_episode"] == first_trained
    assert summary["episodes"] == first_trained == len(read_csv(tmp_path / "episodes.csv"))
    assert [r["split"] for r in evals][-2:] == ["valid", "test"]
    assert summary["best_eval"]["episode"] == first_trained and summary["best_eval"]["updates"] > 0


def test_warmup_evals_never_make_best_pt_or_a_solved_run(tmp_path, noop_train_step):
    # Warmup longer than the run: the evals only ever see the untrained network.
    cfg = small_config(episodes=12, eval_every=2, solved_mean_return=-1000.0,
                       dqn={"warmup_steps": 400})
    summary = train(cfg, tmp_path, log=None)
    valid = [r for r in read_csv(tmp_path / "evals.csv") if r["split"] == "valid"]
    assert len(valid) == 6 and all(int(r["updates"]) == 0 for r in valid)
    assert summary["status"] == "completed" and summary["solved_at_episode"] is None
    assert summary["best_eval"] is None and not (tmp_path / "best.pt").exists()
    assert noop_train_step == []


def test_stub_run_leaves_no_best_pt(tmp_path, stub_train_step):
    with pytest.raises(LearningStepNotImplemented):
        train(small_config(episodes=50, eval_every=1, solved_mean_return=-1000.0), tmp_path, log=None)
    assert len(read_csv(tmp_path / "evals.csv")) >= 1  # warmup evals ran (and were logged)
    assert not (tmp_path / "best.pt").exists() and not (tmp_path / "summary.json").exists()


def test_train_stops_with_a_clear_message_when_the_learning_step_is_missing(tmp_path, stub_train_step):
    with pytest.raises(LearningStepNotImplemented, match=r"core/policies/dqn\.py") as err:
        train(small_config(), tmp_path, log=None)
    assert isinstance(err.value, NotImplementedError)
    assert "compute_td_loss" in str(err.value) and "train_step" in str(err.value)
    assert (tmp_path / "config.json").is_file() and not (tmp_path / "summary.json").exists()


def learning_step_is_stub() -> bool:
    probe = DQNAgent(2, 2, DQNConfig(hidden_sizes=(4,), batch_size=1, buffer_size=4, warmup_steps=0))
    probe.observe([0.0, 0.0], 0, 0.0, [0.0, 0.0], True, 0.9)
    try:
        probe.train_step()
    except NotImplementedError:
        return True
    except Exception:  # implemented but failing: tests/test_dqn.py reports that
        return False
    return False


def test_train_with_the_real_stub_stops_with_the_clear_message(tmp_path):
    if not learning_step_is_stub():
        pytest.skip("the learning step is implemented; nothing to check here")
    with pytest.raises(NotImplementedError, match=r"core/policies/dqn\.py"):
        train(small_config(), tmp_path, log=None)


def test_reusing_an_output_folder_needs_overwrite(tmp_path, noop_train_step):
    out = tmp_path / "run"
    train(small_config(episodes=12, checkpoint_every=3), out, log=None)
    assert len(list((out / "checkpoints").glob("*.pt"))) == 4
    with pytest.raises(FileExistsError, match="already holds a run"):
        train(small_config(episodes=4), out, log=None)
    assert DQNAgent.load(out / "final.pt").metadata["episodes"] == 12  # the old run is untouched

    summary = train(small_config(episodes=4, checkpoint_every=0, battery_size="small"), out,
                    log=None, overwrite=True)
    assert sorted((out / "checkpoints").glob("*.pt")) == []  # stale checkpoints are gone
    assert len(read_csv(out / "episodes.csv")) == 4 == summary["episodes"]
    assert DQNAgent.load(out / "final.pt").metadata["battery_size"] == "small"
    assert json.loads((out / "summary.json").read_text(encoding="utf-8"))["battery_size"] == "small"
    assert (out / "best.pt").exists() == (summary["best_eval"] is not None)  # no stale best.pt


def test_no_update_warning(tmp_path, noop_train_step):
    summary = train(small_config(episodes=2, dqn={"warmup_steps": 400}), tmp_path, log=None)
    assert summary["updates"] == 0 and summary["train_step_calls"] == 0
    assert "no gradient updates" in summary["warnings"][0]


# ------------------------------------------------------------------ evaluation

@pytest.mark.parametrize("n_actions", [3, 4])
def test_evaluate_policy_always_return_dock(n_actions):
    policy = Always(Action.RETURN_DOCK)
    records = evaluate_policy(policy, MockTDGHEnv(n_actions=n_actions), 20, seed=0)
    assert len(records) == 20 and policy.resets == 20 and len(policy.seen) == 20
    assert all(r.outcome == Outcome.HOME_NO_OBJECT.value and not r.success for r in records)
    s = summarise(records)
    assert s["outcomes"] == {**dict.fromkeys(TASK_OUTCOMES, 0), Outcome.HOME_NO_OBJECT.value: 20}
    assert s["success_rate"] == 0.0 and s["mean_spl"] == 0.0 and s["mean_length"] == 1.0
    assert s["mean_return"] == RewardConfig().home_no_object and s["std_return"] == 0.0
    assert s["mean_llm_calls"] == 0.0 and s["mean_energy_wh"] == 0.0  # it never leaves the dock


def test_evaluate_policy_rejects_actions_outside_the_set():
    with pytest.raises(ValueError, match="ASK_DRIVE"):
        evaluate_policy(Always(Action.ASK_DRIVE), MockTDGHEnv(n_actions=3), 1)


def test_every_policy_sees_the_same_episodes():
    env = MockTDGHEnv()
    home, follow = Always(Action.RETURN_DOCK), Always(Action.FOLLOW_PLANNER)
    evaluate_policy(home, env, 5, seed=3)
    follow_records = evaluate_policy(follow, env, 5, seed=3)
    firsts = [follow.seen[sum(r.length for r in follow_records[:i])] for i in range(5)]
    assert home.seen == firsts  # same first decision point in every episode
    assert [r.seed for r in follow_records] == [episode_seed(3, i, "test") for i in range(5)]
    other = Always(Action.RETURN_DOCK)
    evaluate_policy(other, env, 5, seed=4)
    assert other.seen != home.seen


def test_episode_seeds():
    assert episode_seed(None, 3, "train") is None
    assert episode_seed(0, 3, "test") == episode_seed(0, 3, "test")
    seeds = {episode_seed(s, i, split) for s in (0, 1) for i in range(50)
             for split in ("train", "valid", "test")}
    assert len(seeds) == 300  # no overlap between seeds, splits or episodes
    with pytest.raises(ValueError):
        episode_seed(0, 0, "holdout")


def test_policy_from_checkpoint_reproduces_the_greedy_actions(tmp_path, fake_learning):
    cfg = small_config(battery_blind=True, n_actions=3, eval_episodes=8)
    summary = train(cfg, tmp_path, log=None)
    path = tmp_path / "final.pt"
    agent = DQNAgent.load(path)
    untrained = DQNAgent(6, 3, cfg.dqn, seed=cfg.seed)
    assert not all(torch.equal(a, b) for a, b in zip(agent.online.parameters(), untrained.online.parameters()))

    policy = DQNPolicy.from_checkpoint(path)
    assert (policy.n_actions, policy.battery_blind) == (3, True)
    records = evaluate_policy(policy, make_env("mock", n_actions=3), cfg.eval_episodes, seed=cfg.seed)
    assert summarise(records) == summary["final_eval"]  # same greedy behaviour as the in-memory agent
    env = MockTDGHEnv(n_actions=3)
    for seed in range(20):
        obs, _ = env.reset(seed=seed)
        greedy = ACTION_SETS[3][agent.act(make_features(obs, True), explore=False)]
        assert policy.act(Observation.from_array(obs)) is greedy


def test_evaluate_agent_is_greedy_and_seeded():
    agent = DQNAgent(OBS_DIM, 4, DQNConfig(hidden_sizes=(8,), warmup_steps=0, batch_size=1), seed=1)
    env = MockTDGHEnv()
    first = evaluate_agent(agent, env, 6, seed=2)  # epsilon is 1.0, so exploring would be random
    assert first == evaluate_agent(agent, env, 6, seed=2)
    assert agent.steps == 0 and len(agent.buffer) == 0


# ------------------------------------------------------------------ summaries

def record(ret, length, outcome, **kw):
    return EpisodeRecord(episode=0, seed=None, episode_return=ret, length=length, outcome=outcome,
                         success=outcome in ("success", "time_limit"), **kw)


def test_summarise_math():
    records = [
        record(10.0, 3, "success", energy_wh=0.3, llm_calls=1, llm_agreements=1, time_s=100.0,
               path_length_m=25.0, optimal_path_m=20.0),
        record(-1.0, 2, "home_no_object", energy_wh=0.2, llm_calls=2, llm_agreements=0, time_s=50.0,
               wasted_distance_m=1.5, path_length_m=10.0, optimal_path_m=30.0),
        record(-5.0, 4, "shield", energy_wh=0.5, llm_agreements=0, shield_interventions=1,
               path_length_m=40.0, optimal_path_m=10.0),
        record(10.0, 1, "success", energy_wh=0.1, llm_calls=3, llm_agreements=2, time_s=30.0,
               wasted_distance_m=2.5, path_length_m=8.0, optimal_path_m=10.0),
    ]
    assert [r.spl for r in records] == pytest.approx([0.8, 0.0, 0.0, 1.0])
    s = summarise(records)
    assert s["episodes"] == 4 and s["success_rate"] == 0.5
    assert s["mean_return"] == pytest.approx(3.5)
    assert s["std_return"] == pytest.approx(math.sqrt((6.5**2 + 4.5**2 + 8.5**2 + 6.5**2) / 4))
    assert s["mean_length"] == 2.5 and s["mean_energy_wh"] == pytest.approx(0.275)
    assert s["mean_time_s"] == pytest.approx(45.0)
    assert s["mean_llm_calls"] == 1.5 and s["shield_interventions"] == 1
    assert s["llm_agreement_rate"] == pytest.approx(3 / 6)  # pooled over the 6 calls
    assert s["mean_wasted_distance_m"] == pytest.approx(1.0) and s["mean_spl"] == pytest.approx(0.45)
    assert s["outcomes"] == {"success": 2, "home_no_object": 1, "shield": 1, "battery_dead": 0,
                             "collision": 0, "timeout": 0}
    assert json.loads(json.dumps(s)) == s

    cartpole = summarise([record(500.0, 500, "time_limit"), record(20.0, 20, "terminated")])
    assert cartpole["outcomes"] == {"time_limit": 1, "terminated": 1}
    assert cartpole["success_rate"] == 0.5 and cartpole["mean_spl"] is None
    assert cartpole["llm_agreement_rate"] is None
    assert cartpole["mean_return"] == 260.0 and cartpole["std_return"] == 240.0
    with pytest.raises(ValueError):
        summarise([])


def test_aggregate_seeds_math():
    a = summarise([record(10.0, 2, "success"), record(-1.0, 1, "home_no_object")])
    b = summarise([record(-10.0, 4, "battery_dead"), record(-10.0, 2, "battery_dead")])
    agg = aggregate_seeds([a, b])
    assert agg["seeds"] == 2
    assert agg["mean_return"]["mean"] == pytest.approx((4.5 - 10.0) / 2)
    assert agg["mean_return"]["std"] == pytest.approx(abs(4.5 + 10.0) / math.sqrt(2))  # ddof=1
    assert agg["success_rate"] == {"mean": 0.25, "std": pytest.approx(0.5 / math.sqrt(2))}
    assert agg["outcome_rates"]["battery_dead"]["mean"] == 0.5
    assert agg["mean_spl"] is None
    assert aggregate_seeds([a])["mean_return"] == {"mean": 4.5, "std": 0.0}


def test_run_episode_cartpole_time_limit_counts_as_success():
    env = gym.make("CartPole-v1", max_episode_steps=5)
    r = run_episode(env, lambda obs: int(obs[2] > 0), seed=0)  # push toward the lean
    assert (r.outcome, r.success, r.length, r.episode_return) == ("time_limit", True, 5, 5.0)
    r = run_episode(gym.make("CartPole-v1"), lambda obs: 0, seed=0)  # always push left: falls
    assert r.outcome == "terminated" and not r.success and r.length < 500


class InPlaceObs(gym.Wrapper):
    """Returns one preallocated observation array, refilled at every reset and step."""

    def __init__(self, env):
        super().__init__(env)
        self._buf = np.zeros(env.observation_space.shape, dtype=np.float32)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._buf[:] = obs
        return self._buf, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._buf[:] = obs
        return self._buf, reward, terminated, truncated, info


def test_run_episode_copies_observations_from_an_in_place_env():
    def transitions(env):
        seen = []
        for seed in range(5):
            run_episode(env, lambda obs: 0, seed=seed,  # FOLLOW_PLANNER: several steps per episode
                        on_step=lambda o, a, r, n, te, tr, i: seen.append((np.array(o), np.array(n), te)))
        return seen

    fresh, in_place = transitions(MockTDGHEnv()), transitions(InPlaceObs(MockTDGHEnv()))
    assert len(fresh) == len(in_place) > 5
    for (o1, n1, _), (o2, n2, _) in zip(fresh, in_place):
        np.testing.assert_array_equal(o1, o2)
        np.testing.assert_array_equal(n1, n2)
    assert not any(np.array_equal(o, n) for o, n, terminated in in_place if not terminated)


class TruncatedTimeout(gym.Wrapper):
    """Breaks the contract: reports the decision budget as a truncation with outcome "timeout"."""

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        if info.get("outcome") == Outcome.TIMEOUT.value:
            terminated, truncated = False, True
        return obs, reward, terminated, truncated, info


def test_run_episode_rejects_an_outcome_without_terminated():
    env = TruncatedTimeout(MockTDGHEnv({"max_decisions": 1}))
    stored = []
    with pytest.raises(ValueError, match="terminated=True"):
        run_episode(env, lambda obs: 0, seed=0, options={"rooms": [(5.0, 0.0), (9.0, 0.0)],
                                                         "object_room": 1},
                    on_step=lambda *args: stored.append(args))
    assert stored == []  # the bad transition never reaches training


def test_run_episode_sums_time_and_llm_agreements():
    env = Recorder(MockTDGHEnv())
    actions = ACTION_SETS[4]
    ask = [actions.index(Action.ASK_WAIT), actions.index(Action.ASK_DRIVE)]
    rng = np.random.default_rng(0)
    records = [run_episode(env, lambda obs: int(rng.choice(ask)), seed=s) for s in range(30)]
    infos = [i for *_, i in env.steps]
    assert sum(r.time_s for r in records) == pytest.approx(sum(i["elapsed_s"] for i in infos))
    assert sum(r.llm_agreements for r in records) == sum(i["llm_agreed"] for i in infos)
    s = summarise(records)
    calls = sum(i["llm_called"] for i in infos)
    assert 0 < s["llm_agreement_rate"] < 1
    assert s["llm_agreement_rate"] == pytest.approx(sum(i["llm_agreed"] for i in infos) / calls)
    assert s["mean_time_s"] == pytest.approx(sum(i["elapsed_s"] for i in infos) / 30)
    cartpole = run_episode(gym.make("CartPole-v1"), lambda obs: 0, seed=0)
    assert cartpole.llm_agreements is None and cartpole.time_s == 0.0  # no such info keys
    assert summarise([cartpole])["llm_agreement_rate"] is None


# ------------------------------------------------------------------ config

@pytest.mark.parametrize("bad", [{"episodez": 3}, {"dqn": {"learning_rate": 0.1}},
                                 {"mock": {"room_count": 5}}, {"mock": {"reward": {"bonus": 1.0}}}])
def test_load_config_rejects_unknown_keys(tmp_path, bad):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"env": "mock", **bad}), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown"):
        load_config(path)
    with pytest.raises(ValueError, match="unknown"):
        load_config(None, bad)


@pytest.mark.parametrize("bad", [
    {"env": "atari"}, {"episodes": 0}, {"n_actions": 5}, {"seed": -1},
    {"env": "cartpole", "battery_blind": True}, {"env": "cartpole", "dqn": {"time_scale_s": 5.0}},
    {"mock": {"battery_size": "small"}}, {"battery_size": "huge"},
    {"eval_every": 0, "solved_mean_return": 1.0}, {"eval_every": 5, "eval_episodes": 0},
    {"dqn": {"lr": -1.0}}, {"mock": {"acc_clear": 2.0}},
])
def test_config_rejects_bad_values(bad):
    with pytest.raises(ValueError):
        load_config(None, bad)


def test_config_round_trip_and_overrides(tmp_path):
    cfg = load_config(None, {"episodes": 7, "battery_blind": True, "dqn": {"hidden_sizes": [8, 8]},
                             "mock": {"battery_wh": {"small": 0.5}}})
    assert cfg.episodes == 7 and cfg.dqn.hidden_sizes == (8, 8) and cfg.dqn.lr == DQNConfig().lr
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps(config_to_dict(cfg)), encoding="utf-8")
    assert load_config(path) == cfg
    merged = load_config(path, {"seed": 4, "dqn": {"device": "cpu", "lr": 0.01}})
    assert (merged.seed, merged.dqn.lr, merged.dqn.hidden_sizes) == (4, 0.01, (8, 8))  # nested merge
    assert load_config() == TrainConfig()


def test_shipped_configs_load():
    mock = load_config(train_dqn.DEFAULT_CONFIG)
    assert mock.env == "mock" and mock.dqn.buffer_size >= mock.dqn.warmup_steps
    cartpole = load_config(cartpole_check.DEFAULT_CONFIG)
    assert cartpole.env == "cartpole" and cartpole.eval_episodes >= 1


def test_make_env(monkeypatch):
    assert isinstance(make_env("mock", n_actions=3, battery_size="small"), MockTDGHEnv)
    env = make_env("mock", n_actions=3, battery_size="small", mock_overrides={"n_rooms_max": 20})
    assert env.action_space.n == 3 and env.battery_size == "small" and env.cfg.n_rooms_max == 20
    assert make_env("cartpole").spec.id == "CartPole-v1"
    with pytest.raises(ValueError):
        make_env("atari")

    import sim2d.env

    class StubEnv:  # like sim2d.env.TDGHEnv while it is a stub
        def __init__(self, *args, **kwargs):
            raise NotImplementedError

    monkeypatch.setattr(sim2d.env, "TDGHEnv", StubEnv)
    with pytest.raises(NotImplementedError, match="env 'mock' until it exists"):
        make_env("tdgh")


# ------------------------------------------------------------------ CLIs

def test_train_dqn_cli_on_the_stub(tmp_path, capsys):
    # dqn_mock.json warms up for 1000 steps, so 3 episodes never reach train_step.
    out = tmp_path / "run"
    assert train_dqn.main(["--episodes", "3", "--seed", "2", "--battery", "small", "--n-actions", "3",
                           "--battery-blind", "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "no gradient updates" in text and str(out) in text
    cfg = load_config(out / "config.json")
    assert (cfg.episodes, cfg.seed, cfg.battery_size, cfg.n_actions, cfg.battery_blind) == (3, 2, "small", 3, True)
    assert len(read_csv(out / "episodes.csv")) == 3 and (out / "final.pt").is_file()


def test_train_dqn_cli_refuses_an_old_run_without_overwrite(tmp_path, capsys, noop_train_step):
    out = tmp_path / "run"
    args = ["--episodes", "3", "--battery", "small", "--out", str(out)]
    assert train_dqn.main(args) == 0
    with pytest.raises(SystemExit) as err:
        train_dqn.main(args)
    assert err.value.code == 2 and "--overwrite" in capsys.readouterr().err
    assert train_dqn.main(args + ["--overwrite"]) == 0
    with pytest.raises(SystemExit):
        cartpole_check.main(["--out", str(out), "--quiet"])


def test_train_dqn_cli_exits_2_while_the_learning_step_is_missing(tmp_path, capsys, stub_train_step):
    config = tmp_path / "tiny.json"
    config.write_text(json.dumps(config_to_dict(small_config())), encoding="utf-8")
    assert train_dqn.main(["--config", str(config), "--out", str(tmp_path / "run")]) == 2
    assert "core/policies/dqn.py" in capsys.readouterr().err


def test_evaluate_cli(tmp_path, fake_learning, capsys):
    train(small_config(battery_size="small"), tmp_path / "run", log=None)
    ckpt, out = tmp_path / "run" / "final.pt", tmp_path / "eval.json"
    assert evaluate.main(["--checkpoint", str(ckpt), "--episodes", "4", "--seeds", "0", "1",
                          "--out", str(out)]) == 0
    assert "mean+-std" in capsys.readouterr().out
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["battery_size"] == "small" and result["seeds"] == [0, 1]
    agent = DQNAgent.load(ckpt)
    expected = summarise(evaluate_agent(agent, make_env("mock", battery_size="small"), 4, seed=1))
    assert result["per_seed"]["1"] == expected
    assert result["across_seeds"]["success_rate"]["mean"] == pytest.approx(
        np.mean([result["per_seed"][s]["success_rate"] for s in ("0", "1")]))
    assert evaluate.main(["--checkpoint", str(ckpt), "--episodes", "2", "--battery", "large"]) == 0
    assert "battery large" in capsys.readouterr().out


def test_cartpole_check_exits_2_while_the_learning_step_is_missing(tmp_path, capsys, stub_train_step):
    assert cartpole_check.main(["--out", str(tmp_path / "run"), "--quiet"]) == 2
    assert "core/policies/dqn.py" in capsys.readouterr().err


@pytest.mark.parametrize("mean_return, code, word", [(480.0, 0, "PASS"), (474.9, 1, "FAIL")])
def test_cartpole_check_pass_fail(tmp_path, monkeypatch, capsys, mean_return, code, word):
    final = {"mean_return": mean_return, "std_return": 1.0, "episodes": 20}
    fake = {"final_eval": final, "episodes": 300, "steps": 40000, "updates": 39000, "seconds": 60.0}
    monkeypatch.setattr(cartpole_check, "train", lambda cfg, out, **kwargs: fake)
    assert cartpole_check.main(["--out", str(tmp_path), "--quiet"]) == code
    assert capsys.readouterr().out.splitlines()[-1].startswith(word)
