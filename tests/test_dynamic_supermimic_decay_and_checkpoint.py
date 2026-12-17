from __future__ import annotations

import pytest
import torch

from ndm_gym.algos.dynamic_supermimic import DynamicSuperMimicRollout
from tests.test_dynamic_supermimic_cyclic_and_bootstrap import _make_setup


def _run_grad_probe(
    *,
    bptt_decay: float,
    checkpoint_steps: int,
    tbptt_steps: int = 0,
    horizon: int = 12,
    use_critic: bool = True,
    use_cyclic: bool = False,
):
    torch.manual_seed(1234)
    spec, kin, ref, mdp, policy, wm, critic, K, hist = _make_setup(T=20, B=2)
    ref.q.requires_grad_(True)
    ref.p.requires_grad_(True)
    runner = DynamicSuperMimicRollout(
        policy,
        wm,
        mdp,
        goal_frames=K,
        reference_residual=True,
        critic=critic if use_critic else None,
        detach_critic_reference=True,
        tbptt_steps=tbptt_steps,
        bptt_decay=bptt_decay,
        checkpoint_steps=checkpoint_steps,
    )
    ctx = torch.zeros(2, spec.context_dim)
    start_frames = torch.tensor([0, 2])
    s0, a0, h0 = runner._reset_to_frames(start_frames, hist)

    kwargs = {"horizon": horizon}
    if use_cyclic:
        curr = torch.stack(
            [
                torch.tensor([0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5]),
                torch.tensor([2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 6, 7]),
            ]
        )
        nxt = curr + 1
        rst = torch.zeros_like(curr, dtype=torch.bool)
        rst[0, 6] = True
        rst[1, 4] = True
        kwargs.update(
            step_curr_frames=curr,
            step_next_frames=nxt,
            reset_before_step=rst,
        )

    res = runner(s0, h0, a0, start_frames, ctx, **kwargs)
    loss = (res.reward * res.survival).sum()
    if res.bootstrap_value is not None:
        loss = loss + 0.25 * res.bootstrap_value.sum()
    loss.backward()
    return (
        res.reward.detach().clone(),
        res.survival.detach().clone(),
        tuple(v.detach().clone() for v in res.final_state),
        None if res.bootstrap_value is None else res.bootstrap_value.detach().clone(),
        ref.q.grad.detach().clone(),
        ref.p.grad.detach().clone(),
    )


@pytest.mark.parametrize("bptt_decay", [1.0, 0.92, 0.7])
@pytest.mark.parametrize("checkpoint_steps", [1, 4, 5, 12])
@pytest.mark.parametrize("use_cyclic", [False, True])
def test_checkpoint_matches_uncheckpointed_forward_and_backward_exact(
    bptt_decay: float,
    checkpoint_steps: int,
    use_cyclic: bool,
):
    r0, s0, fs0, bv0, gq0, gp0 = _run_grad_probe(
        bptt_decay=bptt_decay,
        checkpoint_steps=0,
        use_critic=True,
        use_cyclic=use_cyclic,
    )
    r1, s1, fs1, bv1, gq1, gp1 = _run_grad_probe(
        bptt_decay=bptt_decay,
        checkpoint_steps=checkpoint_steps,
        use_critic=True,
        use_cyclic=use_cyclic,
    )

    assert torch.allclose(r0, r1, atol=1e-6, rtol=1e-5)
    assert torch.allclose(s0, s1, atol=1e-6, rtol=1e-5)
    for v0, v1 in zip(fs0, fs1):
        assert torch.allclose(v0, v1, atol=1e-6, rtol=1e-5)
    assert bv0 is not None and bv1 is not None
    assert torch.allclose(bv0, bv1, atol=1e-6, rtol=1e-5)
    assert torch.allclose(gq0, gq1, atol=1e-5, rtol=1e-4), (
        f"q grad max diff={(gq0 - gq1).abs().max().item()}"
    )
    assert torch.allclose(gp0, gp1, atol=1e-5, rtol=1e-4), (
        f"p grad max diff={(gp0 - gp1).abs().max().item()}"
    )


def test_bptt_decay_gives_exact_geometric_attenuation_of_long_horizon_gradient():
    """Loss at final step H-1 only: gradient into step 0 input scales by gamma^(H-1)."""
    gamma = 0.8
    horizon = 6

    def _terminal_grad(decay: float, ckpt_steps: int) -> torch.Tensor:
        torch.manual_seed(42)
        spec, kin, ref, mdp, policy, wm, _critic, K, hist = _make_setup(T=20, B=1)
        runner = DynamicSuperMimicRollout(
            policy,
            wm,
            mdp,
            goal_frames=K,
            reference_residual=True,
            bptt_decay=decay,
            checkpoint_steps=ckpt_steps,
        )
        ctx = torch.zeros(1, spec.context_dim)
        start_frames = torch.tensor([0])
        s0_raw, a0_raw, h0_raw = runner._reset_to_frames(start_frames, hist)
        # Perturb ONLY s0[0] (initial position p0) to isolate pure recurrent chain of length horizon
        p0 = s0_raw[0].detach().clone().requires_grad_(True)
        s0 = (p0, *s0_raw[1:])
        res = runner(s0, h0_raw, a0_raw, start_frames, ctx, horizon=horizon)
        # Differentiate ONLY the final step reward w.r.t. s0[0]
        # Every recurrent path from step 0 -> step (horizon-1) crosses (horizon-1) step boundaries!
        res.reward[:, -1].sum().backward()
        return p0.grad.detach().clone()

    g_full = _terminal_grad(1.0, 0)
    g_decay = _terminal_grad(gamma, 0)
    g_decay_ckpt = _terminal_grad(gamma, 2)

    assert g_full.abs().sum().item() > 1e-6
    expected = g_full * (gamma ** (horizon - 1))
    assert torch.allclose(g_decay, expected, atol=1e-5, rtol=1e-4)
    assert torch.allclose(g_decay_ckpt, expected, atol=1e-5, rtol=1e-4)


def test_bptt_decay_strictly_bounds_early_frame_grad_vs_full_bptt():
    _, _, _, _, gq_full, _ = _run_grad_probe(
        bptt_decay=1.0, checkpoint_steps=0, horizon=12, use_critic=False
    )
    _, _, _, _, gq_decay, _ = _run_grad_probe(
        bptt_decay=0.8, checkpoint_steps=4, horizon=12, use_critic=False
    )
    # Early frame (frame 1) receives attenuated backprop from steps 1..11
    early_full = gq_full[:, 1].norm().item()
    early_decay = gq_decay[:, 1].norm().item()
    assert early_full > 0.0
    assert early_decay < early_full


def test_invalid_bptt_decay_and_checkpoint_steps_raise():
    spec, kin, ref, mdp, policy, wm, _critic, K, _hist = _make_setup(T=10, B=1)
    for bad_decay in [0.0, -0.5, 1.01]:
        with pytest.raises(ValueError, match="bptt_decay"):
            DynamicSuperMimicRollout(policy, wm, mdp, goal_frames=K, bptt_decay=bad_decay)
    with pytest.raises(ValueError, match="checkpoint_steps"):
        DynamicSuperMimicRollout(policy, wm, mdp, goal_frames=K, checkpoint_steps=-1)
