"""Tests for core/policies/dqn.py.

The infrastructure tests run now. The learning-step tests (test_td_loss_*,
test_train_step_*) skip while DQNAgent.compute_td_loss / train_step raise
NotImplementedError, and check them once they are implemented. Most of them
use networks with constant outputs (zero head weights, chosen biases), so
the expected losses can be worked out by hand.
"""
import json
import math
import warnings

import numpy as np
import pytest
import torch

from core.policies.base import Policy
from core.policies.dqn import (DQNAgent, DQNConfig, DQNPolicy, EpsilonSchedule, QNetwork,
                               ReplayBuffer, feature_indices, make_features)
from core.types import ACTION_SETS, BATTERY_FIELDS, OBS_DIM, OBS_FIELDS, Action, Observation

BLIND_DIM = OBS_DIM - len(BATTERY_FIELDS)
BATCH_KEYS = {"obs", "actions", "rewards", "next_obs", "terminated", "discounts"}
NON_BATTERY = [f for f in OBS_FIELDS if f not in BATTERY_FIELDS]


def make_agent(obs_dim=3, n_actions=2, seed=0, **cfg):
    """Small, fast agent. cfg overrides DQNConfig fields."""
    settings = dict(hidden_sizes=(16,), batch_size=4, buffer_size=64, warmup_steps=0)
    settings.update(cfg)
    return DQNAgent(obs_dim, n_actions, DQNConfig(**settings), seed=seed)


def td_agent(rows=2, **cfg):
    """Agent for a hand-made batch of `rows` transitions: cfg.batch_size == rows, like sample_batch()."""
    return make_agent(batch_size=rows, **cfg)


def set_constant(net, values):
    """Make net output `values` for every input (zero head weights, bias = values)."""
    with torch.no_grad():
        net.head.weight.zero_()
        net.head.bias.copy_(torch.tensor(values, dtype=torch.float32))


def params(net):
    return [p.detach().clone() for p in net.parameters()]


def same_params(a, b):
    return all(torch.equal(x, y) for x, y in zip(a, b))


def example_obs():
    return Observation(*(0.1 * (i + 1) for i in range(OBS_DIM)))  # 0.1, 0.2, ..., 0.8


def zeros(n):
    return np.zeros(n, dtype=np.float32)


# ------------------------------------------------------------------ config

def test_config_defaults():
    cfg = DQNConfig()
    assert (cfg.gamma, cfg.lr, cfg.batch_size, cfg.buffer_size) == (0.99, 1e-3, 64, 50_000)
    assert cfg.hidden_sizes == (128, 128) and cfg.double_dqn is True
    assert (cfg.huber_delta, cfg.grad_clip_norm) == (1.0, 10.0)
    assert (cfg.eps_start, cfg.eps_end, cfg.eps_decay_steps) == (1.0, 0.05, 10_000)
    assert (cfg.warmup_steps, cfg.train_every, cfg.target_update_every) == (1_000, 1, 500)
    assert cfg.time_scale_s is None and cfg.device == "cpu"


def test_config_dict_round_trip_is_json_safe():
    cfg = DQNConfig(hidden_sizes=(32, 16), double_dqn=False, time_scale_s=5.0)
    d = cfg.to_dict()
    assert json.loads(json.dumps(d)) == d
    assert d["hidden_sizes"] == [32, 16]
    back = DQNConfig.from_dict(json.loads(json.dumps(d)))
    assert back == cfg and back.hidden_sizes == (32, 16)  # list -> tuple


def test_config_from_dict_partial_and_unknown_keys():
    assert DQNConfig.from_dict({"lr": 0.01, "hidden_sizes": [8]}) == DQNConfig(lr=0.01, hidden_sizes=(8,))
    with pytest.raises(ValueError, match="unknown"):
        DQNConfig.from_dict({"lr": 0.01, "learning_rate": 0.01})


@pytest.mark.parametrize("bad", [
    dict(gamma=1.5), dict(lr=0.0), dict(batch_size=0), dict(hidden_sizes=(64, 0)),
    dict(huber_delta=0.0), dict(grad_clip_norm=0.0), dict(eps_end=-0.1), dict(train_every=0),
    dict(target_update_every=0), dict(time_scale_s=0.0), dict(buffer_size=100, warmup_steps=1000),
])
def test_config_rejects_bad_values(bad):
    with pytest.raises(ValueError):
        DQNConfig(**bad)


# ------------------------------------------------------------------ features

def test_feature_indices():
    np.testing.assert_array_equal(feature_indices(False), np.arange(OBS_DIM))
    blind = feature_indices(True)
    assert np.issubdtype(blind.dtype, np.integer)
    assert [OBS_FIELDS[i] for i in blind] == NON_BATTERY
    np.testing.assert_array_equal(feature_indices(False, obs_dim=4), np.arange(4))  # e.g. CartPole
    with pytest.raises(ValueError):
        feature_indices(True, obs_dim=4)


def test_make_features():
    obs = example_obs()
    full = make_features(obs.to_array(), battery_blind=False)
    assert full.dtype == np.float32 and full.shape == (OBS_DIM,)
    np.testing.assert_array_equal(full, obs.to_array())
    blind = make_features(obs.to_array(), battery_blind=True)
    assert blind.dtype == np.float32 and blind.shape == (BLIND_DIM,)
    np.testing.assert_allclose(blind, [getattr(obs, f) for f in NON_BATTERY], rtol=1e-6)
    assert make_features(np.arange(4, dtype=np.float64), battery_blind=False).dtype == np.float32
    with pytest.raises(ValueError):
        make_features(zeros(BLIND_DIM), battery_blind=True)  # already blind


# ------------------------------------------------------------------ network

def test_qnetwork_shapes_and_layers():
    net = QNetwork(5, 3, (32, 16))
    out = net(torch.zeros(7, 5))
    assert out.shape == (7, 3) and out.dtype == torch.float32
    linears = [m for m in net.modules() if isinstance(m, torch.nn.Linear)]
    assert [(m.in_features, m.out_features) for m in linears] == [(5, 32), (32, 16), (16, 3)]
    assert sum(isinstance(m, torch.nn.ReLU) for m in net.modules()) == 2
    assert net.head is linears[-1]
    assert QNetwork(5, 3, ())(torch.zeros(2, 5)).shape == (2, 3)  # linear Q


# ------------------------------------------------------------------ replay buffer

def fill(buffer, n):
    """Transition i: obs = i, action = i % 3, reward = i, next_obs = i + 0.5, terminal if i even."""
    for i in range(n):
        buffer.add(np.full(buffer.obs_dim, i), i % 3, float(i), np.full(buffer.obs_dim, i + 0.5),
                   i % 2 == 0, 0.9)


def test_buffer_sample_shapes_and_dtypes():
    buf = ReplayBuffer(10, 4, seed=0)
    fill(buf, 6)
    assert len(buf) == 6
    b = buf.sample(5)
    assert set(b) == BATCH_KEYS
    for k in ("obs", "next_obs"):
        assert b[k].shape == (5, 4) and b[k].dtype == np.float32
    assert b["actions"].shape == (5,) and b["actions"].dtype == np.int64
    for k in ("rewards", "terminated", "discounts"):
        assert b[k].shape == (5,) and b[k].dtype == np.float32
    np.testing.assert_array_equal(b["discounts"], np.full(5, 0.9, dtype=np.float32))


def test_buffer_wraps_around_keeping_rows_aligned():
    buf = ReplayBuffer(3, 2, seed=0)
    fill(buf, 5)  # rewards 0..4; capacity 3 keeps the last three
    assert len(buf) == 3
    b = buf.sample(300)
    r = b["rewards"]
    assert set(r.tolist()) == {2.0, 3.0, 4.0}
    np.testing.assert_array_equal(b["obs"][:, 0], r)
    np.testing.assert_array_equal(b["next_obs"][:, 1], r + 0.5)
    np.testing.assert_array_equal(b["actions"], r.astype(np.int64) % 3)
    np.testing.assert_array_equal(b["terminated"], (r.astype(np.int64) % 2 == 0).astype(np.float32))
    fill(buf, 1)  # overwrites the oldest slot again; size stays at capacity
    assert len(buf) == 3


def test_buffer_seeded_sampling_is_reproducible():
    a, b, c = ReplayBuffer(50, 3, seed=7), ReplayBuffer(50, 3, seed=7), ReplayBuffer(50, 3, seed=8)
    for buf in (a, b, c):
        fill(buf, 40)
    sa, sb, sc = a.sample(32), b.sample(32), c.sample(32)
    for k in BATCH_KEYS:
        np.testing.assert_array_equal(sa[k], sb[k])
    assert not np.array_equal(sa["rewards"], sc["rewards"])


def test_buffer_rejects_bad_input():
    buf = ReplayBuffer(4, 3, seed=0)
    with pytest.raises(ValueError):
        buf.sample(1)  # empty
    with pytest.raises(ValueError):
        buf.add(zeros(2), 0, 0.0, zeros(3), False, 0.9)  # wrong obs shape
    with pytest.raises(ValueError):
        buf.add(zeros(3), 0, 0.0, zeros(3), False, 1.5)  # discount > 1
    assert len(buf) == 0


# ------------------------------------------------------------------ epsilon

def test_epsilon_schedule_is_linear_then_flat():
    eps = EpsilonSchedule(1.0, 0.1, 100)
    assert eps.value(0) == pytest.approx(1.0)
    assert eps.value(50) == pytest.approx(0.55)
    assert eps.value(100) == pytest.approx(0.1)
    assert eps.value(10_000) == pytest.approx(0.1)
    assert EpsilonSchedule(1.0, 0.1, 0).value(0) == pytest.approx(0.1)


# ------------------------------------------------------------------ agent

def test_agent_attributes():
    agent = make_agent(obs_dim=5, n_actions=3)
    assert (agent.obs_dim, agent.n_actions) == (5, 3)
    assert isinstance(agent.cfg, DQNConfig) and agent.device == torch.device("cpu")
    assert isinstance(agent.online, QNetwork) and isinstance(agent.target, QNetwork)
    assert isinstance(agent.optimizer, torch.optim.Adam)
    assert isinstance(agent.buffer, ReplayBuffer) and agent.buffer.capacity == 64
    assert isinstance(agent.epsilon, EpsilonSchedule) and isinstance(agent.rng, np.random.Generator)
    assert (agent.steps, agent.updates, agent.metadata) == (0, 0, {})


def test_target_is_frozen_copy_until_sync():
    agent = make_agent()
    assert agent.target is not agent.online
    for p_on, p_t in zip(agent.online.parameters(), agent.target.parameters()):
        assert torch.equal(p_on, p_t) and p_on.data_ptr() != p_t.data_ptr()
        assert p_on.requires_grad and not p_t.requires_grad
    assert not agent.target.training
    opt_ids = {id(p) for group in agent.optimizer.param_groups for p in group["params"]}
    assert opt_ids == {id(p) for p in agent.online.parameters()}

    # An optimizer step moves the online net only.
    target_before = params(agent.target)
    agent.online(torch.ones(4, 3)).pow(2).mean().backward()
    agent.optimizer.step()
    assert same_params(params(agent.target), target_before)
    assert not same_params(params(agent.online), target_before)

    agent.sync_target()
    assert same_params(params(agent.target), params(agent.online))
    assert not agent.target.training and not any(p.requires_grad for p in agent.target.parameters())
    with torch.no_grad():  # still a separate copy after the sync
        for p in agent.online.parameters():
            p.add_(1.0)
    assert not same_params(params(agent.target), params(agent.online))


def test_seeded_agents_are_reproducible():
    rng_state = torch.random.get_rng_state()
    a, b, c = make_agent(seed=3), make_agent(seed=3), make_agent(seed=4)
    assert torch.equal(torch.random.get_rng_state(), rng_state)  # global torch RNG untouched
    assert same_params(params(a.online), params(b.online))
    assert not same_params(params(a.online), params(c.online))
    obs = zeros(3)  # epsilon is 1.0 at step 0, so these actions are random
    assert [a.act(obs) for _ in range(30)] == [b.act(obs) for _ in range(30)]


def test_act_greedy_and_ties_go_to_lowest_index():
    agent = make_agent(n_actions=3)  # epsilon is 1.0, so explore=True would be random
    obs = zeros(3)
    for values, best in [([0.0, 2.0, 1.0], 1), ([1.0, 1.0, 0.0], 0),
                         ([0.0, 3.0, 3.0], 1), ([-1.0, -2.0, 5.0], 2)]:
        set_constant(agent.online, values)
        assert {agent.act(obs, explore=False) for _ in range(20)} == {best}
        np.testing.assert_allclose(agent.q_values(obs), values)
    assert type(agent.act(obs, explore=False)) is int


def test_act_explores_with_epsilon():
    agent = make_agent(n_actions=4, eps_start=1.0, eps_end=1.0)
    set_constant(agent.online, [0.0, 0.0, 0.0, 1.0])
    obs = zeros(3)
    assert {agent.act(obs) for _ in range(200)} == {0, 1, 2, 3}
    assert {agent.act(obs, explore=False) for _ in range(20)} == {3}
    greedy = make_agent(n_actions=4, eps_start=0.0, eps_end=0.0)
    set_constant(greedy.online, [0.0, 0.0, 0.0, 1.0])
    assert {greedy.act(obs) for _ in range(50)} == {3}
    assert all(type(agent.act(obs)) is int for _ in range(5))


def test_epsilon_follows_observed_steps():
    agent = make_agent(n_actions=4, eps_start=1.0, eps_end=0.0, eps_decay_steps=10)
    set_constant(agent.online, [0.0, 0.0, 1.0, 0.0])
    obs = zeros(3)
    assert agent.epsilon.value(agent.steps) == 1.0
    for _ in range(10):
        agent.observe(obs, 0, 0.0, obs, False, 0.99)
    assert agent.steps == 10 and agent.epsilon.value(agent.steps) == 0.0
    assert {agent.act(obs) for _ in range(50)} == {2}


def test_observe_stores_transitions():
    agent = make_agent(obs_dim=2, n_actions=3)
    agent.observe([0.1, 0.2], 2, -0.5, [0.3, 0.4], True, 0.25)
    assert agent.steps == 1 and len(agent.buffer) == 1
    b = agent.buffer.sample(2)
    np.testing.assert_allclose(b["obs"], [[0.1, 0.2]] * 2)
    np.testing.assert_allclose(b["next_obs"], [[0.3, 0.4]] * 2)
    assert b["actions"].tolist() == [2, 2] and b["rewards"].tolist() == [-0.5, -0.5]
    assert b["terminated"].tolist() == [1.0, 1.0] and b["discounts"].tolist() == [0.25, 0.25]
    with pytest.raises(ValueError):
        agent.observe([0.0, 0.0], 3, 0.0, [0.0, 0.0], False, 0.9)  # action out of range
    assert agent.steps == 1


def test_ready_to_train_needs_batch_and_warmup():
    obs = zeros(3)
    for batch_size, warmup, needed in [(4, 10, 10), (8, 2, 8)]:
        agent = make_agent(batch_size=batch_size, warmup_steps=warmup)
        for _ in range(needed):
            assert not agent.ready_to_train()
            agent.observe(obs, 0, 0.0, obs, False, 0.99)
        assert agent.ready_to_train()


def test_sample_batch_returns_tensors_on_device():
    agent = make_agent(obs_dim=3, n_actions=2, batch_size=5)
    for i in range(6):
        agent.observe(np.full(3, i), i % 2, float(i), np.full(3, i + 1), i == 5, 0.9)
    batch = agent.sample_batch()
    assert set(batch) == BATCH_KEYS
    assert all(isinstance(v, torch.Tensor) and v.device == agent.device for v in batch.values())
    for k in ("obs", "next_obs"):
        assert batch[k].shape == (5, 3) and batch[k].dtype == torch.float32
    assert batch["actions"].shape == (5,) and batch["actions"].dtype == torch.int64
    for k in ("rewards", "terminated", "discounts"):
        assert batch[k].shape == (5,) and batch[k].dtype == torch.float32
    torch.testing.assert_close(batch["next_obs"], batch["obs"] + 1.0)  # rows stay aligned


def test_q_values_match_online_net():
    agent = make_agent(obs_dim=3, n_actions=2)
    obs = np.array([0.2, -0.1, 0.5], dtype=np.float32)
    q = agent.q_values(obs)
    assert isinstance(q, np.ndarray) and q.shape == (2,) and q.dtype == np.float32
    with torch.no_grad():
        expected = agent.online(torch.tensor(obs).unsqueeze(0))[0].numpy()
    np.testing.assert_allclose(q, expected, rtol=1e-6)
    with pytest.raises(ValueError):
        agent.q_values(zeros(4))


def test_discount_per_step_and_time_scaled():
    agent = make_agent(gamma=0.9)
    assert agent.discount() == pytest.approx(0.9)
    assert agent.discount(12.0) == pytest.approx(0.9)  # time_scale_s None: gamma per step
    timed = make_agent(gamma=0.9, time_scale_s=2.0)
    assert timed.discount(4.0) == pytest.approx(0.81)
    assert timed.discount(1.0) == pytest.approx(0.9 ** 0.5)
    assert timed.discount(0.0) == pytest.approx(1.0)
    assert type(timed.discount(4.0)) is float
    with pytest.raises(ValueError):
        timed.discount(None)
    with pytest.raises(ValueError):
        timed.discount(-1.0)


def test_save_load_round_trip(tmp_path):
    agent = make_agent(obs_dim=3, n_actions=2, time_scale_s=3.0)
    agent.online(torch.ones(4, 3)).pow(2).mean().backward()  # fill the Adam state
    agent.optimizer.step()
    with torch.no_grad():
        for p in agent.target.parameters():
            p.add_(0.25)  # target differs from online
    agent.steps, agent.updates = 123, 7
    agent.metadata.update(env="mock", n_actions=2, battery_blind=False, battery_size="small",
                          seed=np.int64(5))
    path = tmp_path / "checkpoints" / "agent.pt"  # parent dir is created
    agent.save(path)
    loaded = DQNAgent.load(path, device="cpu")

    assert (loaded.obs_dim, loaded.n_actions) == (3, 2)
    assert loaded.cfg == agent.cfg and loaded.device == torch.device("cpu")
    assert (loaded.steps, loaded.updates) == (123, 7)
    assert loaded.metadata == {"env": "mock", "n_actions": 2, "battery_blind": False,
                               "battery_size": "small", "seed": 5}
    assert type(loaded.metadata["seed"]) is int
    for name in ("online", "target"):
        saved, back = getattr(agent, name).state_dict(), getattr(loaded, name).state_dict()
        assert saved.keys() == back.keys() and all(torch.equal(saved[k], back[k]) for k in saved)
    assert not loaded.target.training and not any(p.requires_grad for p in loaded.target.parameters())
    opt_a, opt_b = agent.optimizer.state_dict()["state"], loaded.optimizer.state_dict()["state"]
    assert len(opt_a) > 0 and opt_a.keys() == opt_b.keys()
    for i in opt_a:
        assert all(torch.equal(torch.as_tensor(opt_a[i][k]), torch.as_tensor(opt_b[i][k])) for k in opt_a[i])
    obs = np.array([0.3, 0.1, -0.2], dtype=np.float32)
    np.testing.assert_array_equal(loaded.q_values(obs), agent.q_values(obs))


def test_cuda_checkpoint_loads_on_cpu_without_cuda(tmp_path, monkeypatch):
    agent = make_agent(obs_dim=OBS_DIM, n_actions=4)
    agent.metadata.update(n_actions=4, battery_blind=False)
    path = tmp_path / "agent.pt"
    agent.save(path)
    ckpt = torch.load(path, weights_only=True)
    ckpt["config"]["device"] = "cuda"  # as if trained with --device cuda
    torch.save(ckpt, path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)  # a machine without CUDA

    with pytest.warns(UserWarning, match="loading on cpu"):
        loaded = DQNAgent.load(path)
    assert loaded.device == torch.device("cpu") and loaded.cfg.device == "cpu"
    obs = example_obs().to_array()
    np.testing.assert_array_equal(loaded.q_values(obs), agent.q_values(obs))
    with pytest.warns(UserWarning, match="loading on cpu"):
        policy = DQNPolicy.from_checkpoint(path)
    assert policy.agent.device == torch.device("cpu") and policy.act(example_obs()) in ACTION_SETS[4]
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # an explicit device needs no fallback
        assert DQNAgent.load(path, device="cpu").device == torch.device("cpu")


def test_save_rejects_non_json_metadata(tmp_path):
    agent = make_agent()
    agent.metadata["bad"] = object()
    with pytest.raises(TypeError, match="metadata"):
        agent.save(tmp_path / "agent.pt")


# ------------------------------------------------------------------ DQNPolicy

EXPECTED_ACTIONS = {
    3: [Action.FOLLOW_PLANNER, Action.ASK_WAIT, Action.RETURN_DOCK],
    4: [Action.FOLLOW_PLANNER, Action.ASK_WAIT, Action.ASK_DRIVE, Action.RETURN_DOCK],
}


@pytest.mark.parametrize("n_actions", [3, 4])
def test_policy_maps_index_to_action(n_actions):
    assert list(ACTION_SETS[n_actions]) == EXPECTED_ACTIONS[n_actions]
    agent = make_agent(obs_dim=OBS_DIM, n_actions=n_actions)  # epsilon 1.0: the policy must not explore
    policy = DQNPolicy(agent)
    assert isinstance(policy, Policy) and policy.n_actions == n_actions
    for idx, expected in enumerate(EXPECTED_ACTIONS[n_actions]):
        values = [0.0] * n_actions
        values[idx] = 1.0
        set_constant(agent.online, values)
        picks = {policy.act(example_obs()) for _ in range(20)}
        assert picks == {expected}
        assert isinstance(policy.act(example_obs()), Action)
    policy.reset()


@pytest.mark.parametrize("battery_blind", [False, True])
def test_policy_passes_features_to_greedy_agent(monkeypatch, battery_blind):
    agent = make_agent(obs_dim=BLIND_DIM if battery_blind else OBS_DIM, n_actions=4)
    policy = DQNPolicy(agent, battery_blind=battery_blind)
    seen = []

    def fake_act(x, explore=True):
        seen.append((np.array(x), explore))
        return 2

    monkeypatch.setattr(agent, "act", fake_act)
    obs = example_obs()
    assert policy.act(obs) is Action.ASK_DRIVE
    x, explore = seen[0]
    assert explore is False
    names = NON_BATTERY if battery_blind else list(OBS_FIELDS)
    np.testing.assert_allclose(x, [getattr(obs, f) for f in names], rtol=1e-6)


def test_policy_rejects_mismatches():
    with pytest.raises(ValueError):
        DQNPolicy(make_agent(obs_dim=OBS_DIM, n_actions=4), battery_blind=True)
    with pytest.raises(ValueError):
        DQNPolicy(make_agent(obs_dim=BLIND_DIM, n_actions=4), battery_blind=False)
    with pytest.raises(ValueError):
        DQNPolicy(make_agent(obs_dim=OBS_DIM, n_actions=4), n_actions=3)
    with pytest.raises(ValueError):
        DQNPolicy(make_agent(obs_dim=OBS_DIM, n_actions=2))  # no action set for 2 (e.g. CartPole)


def test_policy_from_checkpoint_reads_metadata(tmp_path):
    agent = make_agent(obs_dim=BLIND_DIM, n_actions=3)
    agent.metadata.update(env="mock", n_actions=3, battery_blind=True, battery_size="small", seed=0)
    set_constant(agent.online, [0.0, 0.0, 1.0])
    path = tmp_path / "final.pt"
    agent.save(path)
    policy = DQNPolicy.from_checkpoint(path)
    assert (policy.n_actions, policy.battery_blind) == (3, True)
    assert policy.act(example_obs()) is Action.RETURN_DOCK
    with pytest.raises(ValueError):
        DQNPolicy.from_checkpoint(path, battery_blind=False)  # 8 features vs a 6-feature agent

    agent.metadata.clear()  # no metadata: battery_blind is inferred from the feature count
    agent.save(path)
    assert DQNPolicy.from_checkpoint(path).battery_blind is True


# ------------------------------------------------------------------ learning step (your part)
# Everything below skips while compute_td_loss / train_step raise NotImplementedError.
# Expected values are worked out by hand in the comments; e = prediction - target.
# Hand-made batches have cfg.batch_size rows, like the batches sample_batch() returns.

def td_loss(agent, batch):
    try:
        return agent.compute_td_loss(batch)
    except NotImplementedError:
        pytest.skip("DQNAgent.compute_td_loss is still a stub (core/policies/dqn.py)")


def train_step(agent):
    try:
        return agent.train_step()
    except NotImplementedError:
        pytest.skip("DQNAgent.train_step is still a stub (core/policies/dqn.py)")


def make_batch(actions, rewards, terminated, discounts, obs=None, next_obs=None, obs_dim=3):
    """A batch dict like DQNAgent.sample_batch() returns, built by hand."""
    n = len(actions)
    if obs is None:
        obs = np.linspace(0.0, 1.0, n * obs_dim).reshape(n, obs_dim)
    if next_obs is None:
        next_obs = np.asarray(obs)[::-1] + 0.5

    def as_float(v):
        return torch.tensor(np.asarray(v, dtype=np.float32))

    return {"obs": as_float(obs), "actions": torch.tensor(actions, dtype=torch.int64),
            "rewards": as_float(rewards), "next_obs": as_float(next_obs),
            "terminated": as_float(terminated), "discounts": as_float(discounts)}


def test_td_loss_is_differentiable_scalar():
    agent = td_agent()
    set_constant(agent.online, [1.0, 2.0])
    set_constant(agent.target, [3.0, 5.0])  # unused: both transitions are terminal
    # Targets 1.5 and 2.5, e = -0.5 and -0.5 -> 0.125 each -> mean 0.125.
    batch = make_batch(actions=[0, 1], rewards=[1.5, 2.5], terminated=[1, 1], discounts=[0.5, 0.5])
    loss = td_loss(agent, batch)
    assert isinstance(loss, torch.Tensor) and loss.dim() == 0, "must return a 0-dim tensor"
    assert loss.requires_grad, "the prediction Q_online(s)[a] must keep its gradient"
    assert loss.item() == pytest.approx(0.125, abs=1e-5)
    agent.optimizer.zero_grad()
    loss.backward()
    # d loss / d bias_k = (sum of e over transitions with a == k) / batch size = -0.5 / 2
    np.testing.assert_allclose(agent.online.head.bias.grad.numpy(), [-0.25, -0.25], atol=1e-6)
    assert all(p.grad is None for p in agent.target.parameters())


@pytest.mark.parametrize("double_dqn", [True, False], ids=["double", "plain"])
def test_td_loss_terminal_transitions_do_not_bootstrap(double_dqn):
    agent = td_agent(double_dqn=double_dqn)
    set_constant(agent.online, [1.0, 2.0])  # online argmax at s' is action 1
    set_constant(agent.target, [10.0, 20.0])  # so Q_next = 20 for double and plain DQN
    # t0 terminal:     target = 0.5                   -> e = 1 - 0.5 = 0.5 -> 0.125
    # t1 not terminal: target = -8.5 + 0.5 * 20 = 1.5 -> e = 2 - 1.5 = 0.5 -> 0.125
    batch = make_batch(actions=[0, 1], rewards=[0.5, -8.5], terminated=[1, 0], discounts=[0.5, 0.5])
    loss = td_loss(agent, batch).item()
    assert loss == pytest.approx(0.125, abs=1e-5), (
        f"double_dqn={double_dqn}: got {loss}: terminal transitions must not bootstrap")
    # A batch of terminal transitions does not depend on the target net at all.
    terminal = make_batch(actions=[0, 1], rewards=[0.5, 1.0], terminated=[1, 1], discounts=[0.5, 0.5])
    before = td_loss(agent, terminal).item()
    set_constant(agent.target, [-100.0, 300.0])
    assert td_loss(agent, terminal).item() == pytest.approx(before, abs=1e-6)


def test_td_loss_uses_stored_discount_not_gamma():
    agent = td_agent(gamma=0.99)
    set_constant(agent.online, [1.0, 0.0])
    set_constant(agent.target, [4.0, 4.0])  # Q_next = 4 for double and plain DQN
    # t0: target = 0 + 0.25 * 4 = 1 -> e = 1 - 1 = 0  -> 0
    # t1: target = 0 + 0.5 * 4 = 2  -> e = 0 - 2 = -2 -> 1 * (2 - 0.5) = 1.5
    batch = make_batch(actions=[0, 1], rewards=[0.0, 0.0], terminated=[0, 0], discounts=[0.25, 0.5])
    loss = td_loss(agent, batch).item()
    assert loss == pytest.approx(0.75, abs=1e-5), f"got {loss}: use batch['discounts'], not cfg.gamma"


@pytest.mark.parametrize("double_dqn, expected", [(True, 0.8125), (False, 0.25)], ids=["double", "plain"])
def test_td_loss_next_value_double_vs_plain(double_dqn, expected):
    agent = td_agent(double_dqn=double_dqn)
    set_constant(agent.online, [3.0, 1.0])  # online argmax at s' = action 0
    set_constant(agent.target, [2.0, 4.0])  # target max = 4 (action 1); target at action 0 = 2
    # double: Q_next = Q_target(s')[0] = 2.   plain: Q_next = max Q_target(s') = 4.
    # t0 (a=0, d=0.5):  double target 1.0 -> e = 3 - 1 = 2 -> 1.5;     plain target 2 -> e = 1 -> 0.5
    # t1 (a=1, d=0.25): double target 0.5 -> e = 1 - 0.5 = 0.5 -> 0.125; plain target 1 -> e = 0 -> 0
    batch = make_batch(actions=[0, 1], rewards=[0.0, 0.0], terminated=[0, 0], discounts=[0.5, 0.25])
    loss = td_loss(agent, batch).item()
    rule = ("Q_target(s')[argmax_a' Q_online(s')[a']]" if double_dqn else "max_a' Q_target(s')[a']")
    assert loss == pytest.approx(expected, abs=1e-5), f"double_dqn={double_dqn}: Q_next = {rule}; got {loss}"


@pytest.mark.parametrize("double_dqn, expected", [(True, 0.75), (False, 0.3125)], ids=["double", "plain"])
def test_td_loss_uses_obs_for_prediction_and_next_obs_for_target(double_dqn, expected):
    agent = td_agent(obs_dim=2, hidden_sizes=(), double_dqn=double_dqn)  # linear Q(s) = W s
    with torch.no_grad():
        agent.online.head.weight.copy_(torch.eye(2))  # Q_online(s) = s
        agent.online.head.bias.zero_()
        agent.target.head.weight.copy_(torch.tensor([[-1.0, 3.0], [4.0, 2.0]]))
        agent.target.head.bias.zero_()
    # t0: s=[1,0], a=0 -> prediction 1. s'=[0,1]: Q_online(s')=[0,1] (argmax 1), Q_target(s')=[3,2].
    #     double: target = -1 + 0.5 * 2 = 0   -> e = 1   -> 0.5;  plain: -1 + 0.5 * 3 = 0.5 -> e = 0.5 -> 0.125
    # t1: s=[0,2], a=1 -> prediction 2. s'=[2,0]: Q_online(s')=[2,0] (argmax 0), Q_target(s')=[-2,8].
    #     double: target = 1 + 0.25 * -2 = 0.5 -> e = 1.5 -> 1.0;  plain: 1 + 0.25 * 8 = 3  -> e = -1  -> 0.5
    batch = make_batch(actions=[0, 1], rewards=[-1.0, 1.0], terminated=[0, 0], discounts=[0.5, 0.25],
                       obs=[[1.0, 0.0], [0.0, 2.0]], next_obs=[[0.0, 1.0], [2.0, 0.0]])
    loss = td_loss(agent, batch).item()
    assert loss == pytest.approx(expected, abs=1e-5), f"double_dqn={double_dqn}: got {loss}"


@pytest.mark.parametrize("delta, error, expected", [
    (1.0, 3.0, 2.5),     # linear part: 1 * (3 - 0.5)
    (1.0, -3.0, 2.5),    # symmetric
    (1.0, 0.5, 0.125),   # quadratic part: 0.5 * 0.5 ** 2
    (2.0, 3.0, 4.0),     # linear part: 2 * (3 - 1)
    (2.0, 1.0, 0.5),     # quadratic part: 0.5 * 1 ** 2
])
def test_td_loss_is_huber_with_delta(delta, error, expected):
    agent = td_agent(rows=1, huber_delta=delta)
    set_constant(agent.online, [error, 0.0])
    set_constant(agent.target, [7.0, 9.0])  # unused: the transition is terminal
    batch = make_batch(actions=[0], rewards=[0.0], terminated=[1], discounts=[0.99])  # target 0, e = error
    loss = td_loss(agent, batch).item()
    assert loss == pytest.approx(expected, abs=1e-5), (
        f"Huber(e={error}, delta={delta}) should be {expected}, got {loss}")


def fill_terminal(agent):
    """Four fixed terminal transitions (the TD target is just the reward). Returns them as tensors."""
    data = [([1, 0, 0], 0, 1.0), ([0, 1, 0], 1, -1.0), ([0, 0, 1], 0, 0.5), ([1, 1, 0], 1, 2.0)]
    for s, a, r in data:
        agent.observe(np.array(s, dtype=np.float32), a, r, zeros(3), True, 0.99)
    return (torch.tensor([s for s, _, _ in data], dtype=torch.float32),
            torch.tensor([a for _, a, _ in data]), torch.tensor([r for _, _, r in data]))


def mean_td_error(agent, obs, actions, rewards):
    """Mean |Q_online(s)[a] - r| for terminal transitions."""
    with torch.no_grad():
        q = agent.online(obs)[torch.arange(len(actions)), actions]
    return (q - rewards).abs().mean().item()


def test_train_step_returns_float_and_counts_updates():
    agent = make_agent(batch_size=4)
    fill_terminal(agent)
    before = params(agent.online)
    loss = train_step(agent)
    assert isinstance(loss, float), f"return a Python float, got {type(loss).__name__}"
    assert math.isfinite(loss) and loss >= 0.0
    assert agent.updates == 1 and agent.steps == 4
    train_step(agent)
    assert agent.updates == 2 and agent.steps == 4
    assert not same_params(params(agent.online), before), "the online net did not change"


def test_train_step_leaves_target_net_unchanged():
    agent = make_agent(batch_size=4)
    fill_terminal(agent)
    with torch.no_grad():
        for p in agent.target.parameters():
            p.add_(0.5)  # make target != online
    frozen = {k: v.clone() for k, v in agent.target.state_dict().items()}
    for _ in range(3):
        train_step(agent)
    assert all(torch.equal(frozen[k], v) for k, v in agent.target.state_dict().items()), (
        "train_step must not change the target net (the training loop calls sync_target)")
    assert not agent.target.training and not any(p.requires_grad for p in agent.target.parameters())


def test_train_step_reduces_td_error_on_fixed_terminal_batch():
    agent = make_agent(hidden_sizes=(32,), batch_size=4, lr=1e-2)
    data = fill_terminal(agent)
    before = mean_td_error(agent, *data)
    for _ in range(100):
        train_step(agent)
    after = mean_td_error(agent, *data)
    assert after < 0.25 * before, f"mean TD error {before:.3f} -> {after:.3f}"


def test_train_step_clips_grad_norm():
    agent = make_agent(batch_size=4, grad_clip_norm=1e-3)
    for i in range(4):  # large errors, so the raw gradient norm is far above 1e-3
        agent.observe(np.full(3, 0.5, dtype=np.float32), i % 2, 100.0, zeros(3), True, 0.99)
    seen = []  # online grad norm each time agent.optimizer.step() runs

    def record_grad_norm(optimizer, args, kwargs):
        grads = [p.grad.flatten() for p in agent.online.parameters() if p.grad is not None]
        seen.append(torch.cat(grads).norm().item() if grads else 0.0)

    agent.optimizer.register_step_pre_hook(record_grad_norm)
    train_step(agent)
    assert len(seen) == 1, f"train_step must call self.optimizer.step() once, it called it {len(seen)} times"
    assert 0.0 < seen[0] <= 1e-3 * 1.01, (
        f"grad norm when optimizer.step() ran: {seen[0]:.3g}. Clip it to cfg.grad_clip_norm "
        "after backward() and before optimizer.step()")
