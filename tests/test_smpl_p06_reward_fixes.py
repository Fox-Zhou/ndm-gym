from __future__ import annotations

import math

import torch

from ndm_gym.robots.spec import ArticulationSpec
from ndm_gym.tasks.articulation_tracking import (
    ArticulationRewardCfg,
    ArticulationTrackingMDP,
)


class _MixedKinematics:
    """Two periodic Euler hinges ([-pi, pi], [-4pi, 4pi]) + one mechanical hinge ([-1, 1])."""

    q_lo = torch.tensor([-math.pi, -4.0 * math.pi, -1.0])
    q_hi = torch.tensor([math.pi, 4.0 * math.pi, 1.0])

    def forward(self, p, rotation, v, w, q, qd):
        batch = p.shape[:-1]
        body_p = p.unsqueeze(-2).expand(*batch, 2, 3)
        body_R = rotation.unsqueeze(-3).expand(*batch, 2, 3, 3)
        body_v = v.unsqueeze(-2).expand(*batch, 2, 3)
        body_w = w.unsqueeze(-2).expand(*batch, 2, 3)
        return body_p, body_R, body_v, body_w


class _DummyRef:
    def __init__(self, frames: int = 8):
        self.root_p = torch.zeros(frames, 3)
        self.root_p[:, 2] = 1.0
        self.root_R = torch.eye(3).expand(frames, -1, -1).clone()
        self.root_v = torch.zeros(frames, 3)
        self.root_w = torch.zeros(frames, 3)
        self.q = torch.zeros(frames, 3)
        self.qd = torch.zeros(frames, 3)
        self.joint_step_max = torch.zeros(frames)
        self.joint_step_max[4] = 3.2  # simulated Euler chart-switch jump

    def ref_state(self, frames):
        return (
            self.root_p[frames],
            self.root_R[frames],
            self.root_v[frames],
            self.root_w[frames],
            self.q[frames],
            self.qd[frames],
        )

    def ref_body_state(self, frames, state=None):
        p, R, v, w, q, qd = self.ref_state(frames) if state is None else state
        return _MixedKinematics().forward(p, R, v, w, q, qd)

    def ref_body_positions(self, frames, state=None):
        return self.ref_body_state(frames, state)[0]


def test_p06_periodic_euler_hinges_skip_soft_limit_penalty_while_mechanical_kept():
    spec = ArticulationSpec(
        joint_names=("euler_a", "euler_b", "mech_c"),
        tracked_bodies=("root", "link"),
        foot_bodies=("link",),
        root_body="root",
    )
    kin = _MixedKinematics()
    ref = _DummyRef()
    mdp = ArticulationTrackingMDP(
        spec, kin, ref, torch.zeros(3), cfg=ArticulationRewardCfg()
    )

    p = torch.tensor([[0.0, 0.0, 1.0]])
    R = torch.eye(3).unsqueeze(0)
    z = torch.zeros(1, 3)
    # Periodic joints at 3.05 rad (> 0.9*pi) and 12.0 rad (> 0.9*4*pi), mechanical joint safe at 0.5
    q_periodic_near_pi = torch.tensor([[3.05, 12.0, 0.5]])
    state = (p, R, z, z, q_periodic_near_pi, torch.zeros(1, 3))
    _, terms = mdp.reward(
        state, torch.tensor([1]), torch.zeros(1, 3), torch.zeros(1, 3), terms=True
    )
    assert float(terms["joint_limit"]) == 0.0

    # Mechanical joint exceeding 0.9 * 1.0 = 0.9 STILL gets penalized!
    q_mech_viol = torch.tensor([[3.05, 12.0, 0.98]])
    state2 = (p, R, z, z, q_mech_viol, torch.zeros(1, 3))
    _, terms2 = mdp.reward(
        state2, torch.tensor([1]), torch.zeros(1, 3), torch.zeros(1, 3), terms=True
    )
    assert abs(float(terms2["joint_limit"]) - 0.08) < 1e-5


def test_p06_chart_jump_frame_masks_action_rate_penalty():
    spec = ArticulationSpec(
        joint_names=("euler_a", "euler_b", "mech_c"),
        tracked_bodies=("root", "link"),
        foot_bodies=("link",),
        root_body="root",
    )
    kin = _MixedKinematics()
    ref = _DummyRef()
    mdp = ArticulationTrackingMDP(
        spec, kin, ref, torch.zeros(3), cfg=ArticulationRewardCfg()
    )
    p = torch.tensor([[0.0, 0.0, 1.0]])
    R = torch.eye(3).unsqueeze(0)
    z = torch.zeros(1, 3)
    state = (p, R, z, z, torch.zeros(1, 3), torch.zeros(1, 3))
    a = torch.tensor([[3.0, 0.0, 0.0]])
    a_prev = torch.tensor([[-3.0, 0.0, 0.0]])

    _, normal_terms = mdp.reward(state, torch.tensor([2]), a, a_prev, terms=True)
    _, jump_terms = mdp.reward(state, torch.tensor([4]), a, a_prev, terms=True)
    assert float(normal_terms["action_rate"]) > 30.0
    assert float(jump_terms["action_rate"]) == 0.0
