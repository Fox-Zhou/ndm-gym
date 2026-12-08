"""Tests for cyclic-reset rollout and stop-grad critic value bootstrapping."""

from __future__ import annotations

import torch
import torch.nn as nn

from ndm_gym.algos.dynamic_supermimic import DynamicSuperMimicRollout
from ndm_gym.policies.critic import Critic
from ndm_gym.policies.tracking_policy import TrackingPolicy
from ndm_gym.robots.spec import ArticulationSpec
from ndm_gym.tasks.articulation_tracking import ArticulationTrackingMDP
from ndm_gym.worldmodels.articulation_increment import ArticulationIncrementWorldModel


def _tiny_spec() -> ArticulationSpec:
    return ArticulationSpec(
        root_body="Pelvis",
        joint_names=("j0", "j1", "j2"),
        tracked_bodies=("Pelvis", "Foot"),
        foot_bodies=("Foot",),
    )


class _TinyKin:
    def __init__(self, num_joints: int, num_bodies: int):
        self.q_lo = torch.full((num_joints,), -3.14)
        self.q_hi = torch.full((num_joints,), 3.14)
        self.num_bodies = num_bodies

    def forward(self, p, R, v, w, q, qd):
        B = p.shape[0]
        bp = torch.stack((p, p + q[:, :3] * 0.1), dim=-2)
        bR = R.unsqueeze(-3).expand(B, self.num_bodies, 3, 3)
        bv = v.unsqueeze(-2).expand(B, self.num_bodies, 3)
        bw = w.unsqueeze(-2).expand(B, self.num_bodies, 3)
        return bp, bR, bv, bw


class _TinyRef:
    def __init__(self, p, R, v, w, q, qd, kin):
        self.p, self.R, self.v, self.w, self.q, self.qd = p, R, v, w, q, qd
        self.kin = kin
        self.B, self.T = p.shape[0], p.shape[1]

    def ref_state(self, frames):
        idx = torch.arange(self.B, device=frames.device)
        return (
            self.p[idx, frames],
            self.R[idx, frames],
            self.v[idx, frames],
            self.w[idx, frames],
            self.q[idx, frames],
            self.qd[idx, frames],
        )

    def ref_body_state(self, frames, state=None):
        st = self.ref_state(frames) if state is None else state
        return self.kin.forward(*st)

    def ref_body_positions(self, frames, state=None):
        return self.ref_body_state(frames, state)[0]

    def goal(self, frames, count):
        idx = torch.arange(self.B, device=frames.device)[:, None]
        fut = (frames[:, None] + torch.arange(1, count + 1)[None, :]).clamp(
            max=self.T - 1
        )
        # Match spec.goal_frame_dim = 15 + 2 * num_joints
        n_j = self.q.shape[-1]
        disp = self.p[idx, fut] - self.p[idx, frames[:, None]]
        rot6 = self.R[idx, fut][..., :2, :].reshape(self.B, count, 6)
        v = self.v[idx, fut]
        w = self.w[idx, fut]
        q = self.q[idx, fut]
        qd = self.qd[idx, fut]
        return torch.cat((disp, rot6, v, w, q, qd), dim=-1).reshape(self.B, -1)


def _make_setup(T: int = 12, B: int = 1):
    torch.manual_seed(0)
    spec = _tiny_spec()
    kin = _TinyKin(spec.num_joints, len(spec.tracked_bodies))
    p = torch.zeros(B, T, 3)
    p[..., 0] = torch.linspace(0.0, 1.0, T)
    p[..., 2] = 0.9
    R = torch.eye(3).view(1, 1, 3, 3).expand(B, T, 3, 3).clone()
    v = torch.zeros(B, T, 3)
    w = torch.zeros(B, T, 3)
    q = torch.sin(torch.linspace(0.0, 1.5, T)).view(1, T, 1).expand(B, T, 3).clone()
    qd = torch.zeros(B, T, 3)
    ref = _TinyRef(p, R, v, w, q, qd, kin)
    default_q = torch.zeros(spec.num_joints)
    mdp = ArticulationTrackingMDP(spec, kin, ref, default_q)
    K = 3
    hist = 2
    policy = TrackingPolicy(
        mdp.observation_dim, spec.goal_frame_dim * K, hist=hist, action_dim=spec.action_dim
    )
    wm = ArticulationIncrementWorldModel(spec, hidden=(32, 32))
    # Give WM small non-zero output weights so s_H depends sensitively on actions
    with torch.no_grad():
        wm.net[-1].weight.normal_(0.0, 0.05)
    critic = Critic(mdp.critic_feature_dim + spec.goal_frame_dim * K)
    return spec, kin, ref, mdp, policy, wm, critic, K, hist


def test_cyclic_reset_post_wrap_matches_fresh_rollout_exactly():
    spec, kin, ref, mdp, policy, wm, _critic, K, hist = _make_setup(T=10, B=1)
    runner = DynamicSuperMimicRollout(
        policy, wm, mdp, goal_frames=K, reference_residual=True
    )
    ctx = torch.zeros(1, spec.context_dim)

    # Wrapped rollout starting at frame 7 on T=10 (last frame 9):
    # step 0: 7->8, step 1: 8->9, step 2: RESET to 0, 0->1, step 3: 1->2, step 4: 2->3
    curr = torch.tensor([[7, 8, 0, 1, 2]])
    nxt = torch.tensor([[8, 9, 1, 2, 3]])
    rst = torch.tensor([[False, False, True, False, False]])

    s0, a0, h0 = runner._reset_to_frames(torch.tensor([7]), hist)
    res_wrap = runner(
        s0,
        h0,
        a0,
        torch.tensor([7]),
        ctx,
        horizon=5,
        step_curr_frames=curr,
        step_next_frames=nxt,
        reset_before_step=rst,
    )

    # Independent fresh rollout starting at frame 0 for 3 steps (0->1->2->3)
    s_fresh, a_fresh, h_fresh = runner._reset_to_frames(torch.tensor([0]), hist)
    res_fresh = runner(s_fresh, h_fresh, a_fresh, torch.tensor([0]), ctx, horizon=3)

    assert torch.allclose(res_wrap.reward[:, 2:], res_fresh.reward, atol=1e-6)
    assert torch.allclose(res_wrap.survival[:, 2:], res_fresh.survival, atol=1e-6)
    for w_val, f_val in zip(res_wrap.final_state, res_fresh.final_state):
        assert torch.allclose(w_val, f_val, atol=1e-6)


def test_stop_grad_value_bootstrap_flows_through_sH_not_gH():
    spec, kin, ref, mdp, policy, wm, critic, K, hist = _make_setup(T=12, B=1)
    # Require gradients on generated reference q and p
    ref.q.requires_grad_(True)
    ref.p.requires_grad_(True)
    runner = DynamicSuperMimicRollout(
        policy,
        wm,
        mdp,
        goal_frames=K,
        reference_residual=True,
        critic=critic,
        detach_critic_reference=True,
    )
    ctx = torch.zeros(1, spec.context_dim)
    s0, a0, h0 = runner._reset_to_frames(torch.tensor([0]), hist)
    res = runner(s0, h0, a0, torch.tensor([0]), ctx, horizon=4)

    assert res.bootstrap_value is not None
    assert res.bootstrap_value.shape == (1,)
    assert res.bootstrap_value.requires_grad

    # Backprop ONLY from bootstrap_value:
    # - Frames 1..4 affect s_H via policy actions + WM dynamics -> must receive non-zero grad!
    # - Future frames 8..11 (beyond max lookahead used by policy at step 3, which is 3+K=6;
    #   note critic at step 4 looks at frames 5..7) must have ZERO grad from critic's g_H!
    res.bootstrap_value.sum().backward()
    assert ref.q.grad is not None
    # Early action frames (1..4) influence s_H through residual actions & WM
    assert ref.q.grad[0, 1:5].abs().sum().item() > 0.0
    # Frame 7 is ONLY seen by critic's final_goal (4 + 3 = 7), NOT by policy at steps 0..3 (max 3 + 3 = 6)!
    # With detach_critic_reference=True, frame 7 MUST receive strictly ZERO gradient!
    assert ref.q.grad[0, 7].abs().sum().item() == 0.0
    assert ref.p.grad[0, 7].abs().sum().item() == 0.0


def test_train_default_ckpt_every_is_10000():
    import argparse
    from ndm_gym.train import add_train_args

    parser = argparse.ArgumentParser()
    add_train_args(parser)
    args = parser.parse_args(["--algo", "supermimic"])
    assert args.ckpt_every == 10000


def test_reset_previous_action_from_q_aligns_a_prev_to_clamped_q():
    spec, kin, ref, mdp, policy, wm, _critic, K, hist = _make_setup(T=10, B=1)
    runner_v21 = DynamicSuperMimicRollout(
        policy,
        wm,
        mdp,
        goal_frames=K,
        reference_residual=True,
        reset_previous_action_from_q=True,
    )
    s0, a_prev, _h0 = runner_v21._reset_to_frames(torch.tensor([3]), hist)
    assert torch.allclose(a_prev, s0[4])
