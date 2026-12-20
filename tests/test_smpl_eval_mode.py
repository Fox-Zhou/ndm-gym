"""Regression tests for SMPLTrackingSim eval_mode (no silent auto-reset)."""
from __future__ import annotations

from types import SimpleNamespace
import torch

from ndm_gym.sim.rigid.smpl_mjwarp import SMPLTrackingSim


def _make_stub_sim(*, eval_mode: bool, num_envs: int = 3):
    sim = SMPLTrackingSim.__new__(SMPLTrackingSim)
    sim.device = "cpu"
    sim.num_envs = num_envs
    sim.eval_mode = eval_mode
    sim.gamma = 0.99
    sim.max_episode_steps = 1_000_000_000 if eval_mode else 500
    sim.fail_reset = 0.0
    sim.bin_fix = False
    sim.sim_to_formal = torch.arange(4, dtype=torch.long)
    sim.formal_to_sim = torch.arange(4, dtype=torch.long)

    sim.f = torch.tensor([0, 9, 5], dtype=torch.long)
    sim.ep_step = torch.zeros(num_envs, dtype=torch.long)
    sim.a_prev = torch.zeros(num_envs, 4)
    sim.xi = torch.zeros(num_envs, 1)
    sim.start_bin = torch.zeros(num_envs, dtype=torch.long)
    sim.ep_disc_ret = torch.zeros(num_envs)
    sim.ep_ret = torch.zeros(num_envs)
    sim.bin_G = torch.zeros(2)
    sim.done_eval = torch.zeros(num_envs, dtype=torch.bool)
    sim.failed_eval = torch.zeros(num_envs, dtype=torch.bool)

    sim.motion = SimpleNamespace(
        clip_id=torch.zeros(20, dtype=torch.long),
        clip_end=torch.tensor([10], dtype=torch.long),
        frame_bin=torch.zeros(20, dtype=torch.long),
    )

    state0 = (
        torch.zeros(num_envs, 3),
        torch.eye(3).unsqueeze(0).expand(num_envs, -1, -1).clone(),
        torch.zeros(num_envs, 3),
        torch.zeros(num_envs, 3),
        torch.zeros(num_envs, 4),
        torch.zeros(num_envs, 4),
    )
    sim.state = lambda: state0
    sim.robot = SimpleNamespace(set_joint_position_target_index=lambda **kw: None)
    sim.scene = SimpleNamespace(write_data_to_sim=lambda: None, update=lambda dt: None)
    sim.sim = SimpleNamespace(step=lambda render=False: None)

    sim.mdp = SimpleNamespace(
        kin=SimpleNamespace(q_lo=torch.full((4,), -10.0), q_hi=torch.full((4,), 10.0)),
        max_step_reward=1.0,
        healthy_state=lambda s: torch.ones(num_envs, dtype=torch.bool),
        reward=lambda s, f, a, prev, terms=True: (
            torch.ones(num_envs),
            {"track": torch.ones(num_envs)},
        ),
        # Env 0 terminates, Env 1 times out (f=9 -> 10 >= clip_end=10), Env 2 stays alive
        termination=lambda s, f: torch.tensor([True, False, False]),
    )

    reset_calls = []

    def fake_reset(env_ids, frames=None):
        reset_calls.append(env_ids.clone())
        sim.done_eval[env_ids] = False
        sim.failed_eval[env_ids] = False

    sim.reset = fake_reset
    return sim, reset_calls


def test_smpl_tracking_sim_eval_mode_does_not_auto_reset():
    sim, reset_calls = _make_stub_sim(eval_mode=True)
    out = SMPLTrackingSim.step(sim, torch.zeros(3, 4))

    assert reset_calls == [], "eval_mode=True must not auto-reset done environments"
    assert out["term"].tolist() == [True, False, False]
    assert out["done"].tolist() == [True, True, False]
    assert sim.done_eval.tolist() == [True, True, False]
    assert sim.failed_eval.tolist() == [True, False, False]

    # Explicit reset clears eval flags for the reset envs only
    sim.reset(torch.tensor([0, 1]))
    assert sim.done_eval.tolist() == [False, False, False]
    assert sim.failed_eval.tolist() == [False, False, False]


def test_smpl_tracking_sim_train_mode_still_auto_resets():
    sim, reset_calls = _make_stub_sim(eval_mode=False)
    out = SMPLTrackingSim.step(sim, torch.zeros(3, 4))

    assert out["done"].tolist() == [True, True, False]
    assert len(reset_calls) == 1
    assert reset_calls[0].tolist() == [0, 1]
