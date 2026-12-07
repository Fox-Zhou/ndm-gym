"""Tests for SMPL SuperMimic viewer WM rollout reset steps default and GUI control."""

from __future__ import annotations

import inspect
import sys

import torch

from ndm_gym import play_smpl
from ndm_gym.smpl_viewer import SMPLSuperMimicRuntime


def test_play_smpl_default_wm_rollout_steps_is_1000(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["play_smpl", "--checkpoint", "dummy.pt"])
    args = play_smpl.parse_args()
    assert args.wm_rollout_steps == 1000


def test_runtime_default_wm_rollout_steps_is_1000():
    sig = inspect.signature(SMPLSuperMimicRuntime.__init__)
    assert sig.parameters["wm_rollout_steps"].default == 1000


def test_set_wm_rollout_steps_clamps_and_resets_when_exceeded():
    class DummyEnv:
        def __init__(self):
            self._state = (torch.zeros(1, 3),)
            self.a_prev = torch.zeros(1, 4)

        def state(self):
            return self._state

    rt = SMPLSuperMimicRuntime.__new__(SMPLSuperMimicRuntime)
    rt.env = DummyEnv()
    rt.wm_state = (torch.ones(1, 3),)
    rt.wm_previous_action = torch.ones(1, 4)
    rt.wm_history = torch.ones(1, 2, 3)
    rt.wm_rollout_steps = 1000
    rt.wm_step_count = 50

    # Raising limit keeps current WM rollout state intact
    assert rt.set_wm_rollout_steps(2000) == 2000
    assert rt.wm_rollout_steps == 2000
    assert rt.wm_step_count == 50
    assert torch.equal(rt.wm_state[0], torch.ones(1, 3))

    # Lowering limit below current step count immediately syncs WM back to real sim
    assert rt.set_wm_rollout_steps(20) == 20
    assert rt.wm_rollout_steps == 20
    assert rt.wm_step_count == 0
    assert rt.wm_history is None
    assert torch.equal(rt.wm_state[0], torch.zeros(1, 3))

    # Non-positive values clamp to 1
    assert rt.set_wm_rollout_steps(0) == 1
    assert rt.wm_rollout_steps == 1
