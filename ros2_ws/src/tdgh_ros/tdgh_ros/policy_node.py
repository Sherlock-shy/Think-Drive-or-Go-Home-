"""policy_node: the controller (DQN or a baseline) behind /tdgh/decide.

Owner: Ho Siu (core/policies/).

policy parameter:
  rule            - placeholder: never ask, go home near the dock reserve (default)
  dqn             - core.policies.dqn.DQNPolicy.from_checkpoint(`checkpoint`)
  never_ask | always_ask_wait | always_ask_drive | hand_tuned
                  - core.policies.baselines (fall back to `rule` until implemented)
The observation arrives in core.types.OBS_FIELDS order; the reply is a
core.types.Action value, so the same message works for 3- and 4-action agents.
"""
import numpy as np
import rclpy
from rclpy.node import Node

from core.types import OBS_DIM, Observation
from tdgh_interfaces.srv import Decide
from tdgh_ros import common, fallbacks

BASELINES = {
    "never_ask": "NeverAsk",
    "always_ask_wait": "AlwaysAskWait",
    "always_ask_drive": "AlwaysAskDrive",
    "hand_tuned": "HandTunedRule",
}


class PolicyNode(Node):
    def __init__(self):
        super().__init__("policy_node")
        self.name = self.declare_parameter("policy", "rule").value
        ckpt = self.declare_parameter("checkpoint", "").value
        self.reserve = self.declare_parameter("rule_reserve_frac", 0.1).value
        self.policy = None
        if self.name == "dqn":
            from core.policies.dqn import DQNPolicy
            self.policy = DQNPolicy.from_checkpoint(ckpt, device="cpu")
            self.get_logger().info(f"loaded DQN ({self.policy.n_actions} actions) from {ckpt}")
        elif self.name in BASELINES:
            from core.policies import baselines
            self.policy = getattr(baselines, BASELINES[self.name])()
        elif self.name != "rule":
            raise ValueError(f"unknown policy '{self.name}'")
        self.create_service(Decide, common.DECIDE, self.on_decide)

    def on_decide(self, req, resp):
        if len(req.observation) != OBS_DIM:
            self.get_logger().error(f"observation has {len(req.observation)} values, expected {OBS_DIM}")
            resp.action, resp.policy = int(fallbacks.Action.RETURN_DOCK), "error"
            return resp
        obs = Observation.from_array(req.observation)
        resp.policy = self.name
        if self.policy is not None:
            try:
                resp.action = int(self.policy.act(obs))
                if self.name == "dqn":
                    from core.policies.dqn import make_features
                    q = self.policy.agent.q_values(make_features(obs, self.policy.battery_blind))
                    resp.q_values = np.asarray(q, dtype=np.float32).tolist()
                return resp
            except NotImplementedError:
                self.get_logger().warning(f"{self.name} not implemented yet, using rule placeholder")
                self.policy = None
        resp.action = int(fallbacks.rule_policy(obs, self.reserve))
        resp.policy = f"{self.name}->rule" if self.name != "rule" else "rule"
        return resp


def main():
    rclpy.init()
    rclpy.spin(PolicyNode())
    rclpy.shutdown()
