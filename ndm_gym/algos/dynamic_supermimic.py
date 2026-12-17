"""Differentiable frozen-policy / frozen-world-model rollouts for dynamic references."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from typing import Mapping

import torch
import torch.nn as nn
import torch.utils.checkpoint as torch_checkpoint


@dataclass(frozen=True)
class DynamicRolloutResult:
    reward: torch.Tensor
    survival: torch.Tensor
    terms: Mapping[str, torch.Tensor]
    final_state: tuple[torch.Tensor, ...]
    bootstrap_value: torch.Tensor | None = None


def freeze_module(module: nn.Module) -> nn.Module:
    """Freeze weights while retaining gradients with respect to its inputs."""

    module.eval()
    for parameter in module.parameters():
        parameter.requires_grad_(False)
    return module


class _ScaleGrad(torch.autograd.Function):
    """Identity in forward; multiplies backward gradient by ``scale``.

    Using an explicit ``autograd.Function`` instead of ``Tensor.register_hook``
    guarantees exact single scaling even under ``torch.utils.checkpoint``
    recomputation.
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, scale: float) -> torch.Tensor:
        ctx.scale = float(scale)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor | None):
        if grad_output is None:
            return None, None
        return grad_output * ctx.scale, None


def _scale_grad(x: torch.Tensor, scale: float) -> torch.Tensor:
    if scale == 1.0 or not x.requires_grad:
        return x
    return _ScaleGrad.apply(x, scale)


class DynamicSuperMimicRollout(nn.Module):
    """Frozen tracker + frozen world model, with optional stop-grad critic bootstrap.

    Supports:
    - Contiguous or cyclic-reset rollouts;
    - Optional periodic hard truncation (``tbptt_steps > 0``);
    - Smooth exponential BPTT gradient decay (``0 < bptt_decay < 1``), giving
      every frame a shift-invariant effective horizon ``1 / (1 - bptt_decay)``
      without periodic chunk cliffs or unbounded window-start accumulation;
    - Activation checkpointing (``checkpoint_steps > 0``) via
      ``torch.utils.checkpoint(..., use_reentrant=False)`` for exact gradients
      at ``O(H / checkpoint_steps)`` memory;
    - Zero-BPTT per-frame reference mode (``detach_rollout=True``).
    """

    def __init__(
        self,
        policy,
        world_model,
        mdp,
        *,
        goal_frames: int = 10,
        reference_residual: bool = False,
        critic: nn.Module | None = None,
        detach_critic_reference: bool = True,
        reset_previous_action_from_q: bool = False,
        tbptt_steps: int = 0,
        bptt_decay: float = 1.0,
        checkpoint_steps: int = 0,
        detach_rollout: bool = False,
    ):
        super().__init__()
        if goal_frames < 1:
            raise ValueError("goal_frames must be positive")
        if int(tbptt_steps) < 0:
            raise ValueError("tbptt_steps must be non-negative")
        if not (0.0 < float(bptt_decay) <= 1.0):
            raise ValueError(f"bptt_decay must lie in (0, 1], got {bptt_decay}")
        if int(checkpoint_steps) < 0:
            raise ValueError("checkpoint_steps must be non-negative")
        self.policy = freeze_module(policy)
        self.world_model = freeze_module(world_model)
        self.critic = freeze_module(critic) if critic is not None else None
        self.detach_critic_reference = bool(detach_critic_reference)
        self.mdp = mdp
        self.goal_frames = goal_frames
        self.reference_residual = bool(reference_residual)
        self.reset_previous_action_from_q = bool(reset_previous_action_from_q)
        self.tbptt_steps = int(tbptt_steps)
        self.bptt_decay = float(bptt_decay)
        self.checkpoint_steps = int(checkpoint_steps)
        self.detach_rollout = bool(detach_rollout)

    def _setpoint(
        self,
        policy_output: torch.Tensor,
        next_frames: torch.Tensor,
    ) -> torch.Tensor:
        """Convert a policy output to the action stored in Stage-A replay.

        A residual SuperMimic policy predicts offsets about the next reference
        pose.  Stage-B references are generated dynamically, so that base must
        be gathered from the differentiable reference on every imagined step;
        it cannot be cached from the Stage-A training MotionLib.
        """

        action = policy_output
        if self.reference_residual:
            reference_q = self.mdp.reference.ref_state(next_frames)[4]
            action = action + (
                reference_q - self.mdp.default_q
            ) / self.mdp.action_scale
        clamp = getattr(self.mdp, "clamp_action", None)
        return clamp(action) if clamp is not None else action

    def _reset_to_frames(
        self,
        curr_frames: torch.Tensor,
        history_len: int,
    ) -> tuple[tuple[torch.Tensor, ...], torch.Tensor, torch.Tensor]:
        """Match deterministic nominal simulator reset without gradient leakage."""

        p, r, v, w, q, qd = (
            value.detach() for value in self.mdp.reference.ref_state(curr_frames)
        )
        clamp = getattr(self.mdp, "clamp_action", None)
        if clamp is not None:
            q = clamp(q)
        reset_state = (p, r, v, w, q, qd)
        reset_action_prev = (
            q.clone() if self.reset_previous_action_from_q else torch.zeros_like(q)
        )
        reset_obs = self.mdp.observation(reset_state, reset_action_prev, curr_frames)
        reset_hist = reset_obs.unsqueeze(1).expand(-1, history_len, -1).clone()
        return reset_state, reset_action_prev, reset_hist

    def _run_step(
        self,
        step: int,
        state: tuple[torch.Tensor, ...],
        observation_history: torch.Tensor,
        action_prev: torch.Tensor,
        alive: torch.Tensor,
        frames: torch.Tensor,
        context: torch.Tensor,
        *,
        use_schedule: bool,
        step_curr_frames: torch.Tensor | None,
        step_next_frames: torch.Tensor | None,
        reset_before_step: torch.Tensor | None,
        history_len: int,
    ):
        if use_schedule:
            curr_f = step_curr_frames[:, step]
            next_f = step_next_frames[:, step]
            if reset_before_step is not None:
                r_mask = reset_before_step[:, step]
                if bool(r_mask.any()):
                    r_state, r_prev, r_hist = self._reset_to_frames(
                        curr_f, history_len
                    )
                    state = tuple(
                        torch.where(
                            r_mask.view((-1,) + (1,) * (val.ndim - 1)),
                            r_val,
                            val,
                        )
                        for val, r_val in zip(state, r_state)
                    )
                    action_prev = torch.where(
                        r_mask.unsqueeze(-1), r_prev, action_prev
                    )
                    observation_history = torch.where(
                        r_mask.view(-1, 1, 1), r_hist, observation_history
                    )
                    alive = torch.where(r_mask, torch.ones_like(alive), alive)
        else:
            curr_f = frames
            next_f = frames + 1

        if (
            self.tbptt_steps > 0
            and step > 0
            and (step % self.tbptt_steps == 0)
        ):
            state = tuple(val.detach() for val in state)
            observation_history = observation_history.detach()
            action_prev = action_prev.detach()
            alive = alive.detach()

        if (
            0.0 < self.bptt_decay < 1.0
            and step > 0
            and not self.detach_rollout
        ):
            state = tuple(_scale_grad(val, self.bptt_decay) for val in state)
            observation_history = _scale_grad(observation_history, self.bptt_decay)
            action_prev = _scale_grad(action_prev, self.bptt_decay)
            alive = _scale_grad(alive, self.bptt_decay)

        if self.detach_rollout:
            with torch.no_grad():
                goal = self.mdp.reference.goal(curr_f, self.goal_frames)
                action = self._setpoint(
                    self.policy(observation_history, goal), next_f
                )
                state = self.world_model.step(state, action, context)
            frames = next_f
            reward, terms = self.mdp.reward(
                state, frames, action, action_prev, terms=True
            )
            survival_step = alive
            with torch.no_grad():
                done = self.mdp.soft_termination(state, frames)
                alive = alive * (1.0 - done)
                observation = self.mdp.observation(state, action, frames)
                observation_history = torch.cat(
                    (observation_history[:, 1:], observation.unsqueeze(1)), dim=1
                )
                action_prev = action
        else:
            goal = self.mdp.reference.goal(curr_f, self.goal_frames)
            action = self._setpoint(
                self.policy(observation_history, goal), next_f
            )
            state = self.world_model.step(state, action, context)
            frames = next_f
            reward, terms = self.mdp.reward(
                state, frames, action, action_prev, terms=True
            )
            survival_step = alive
            done = self.mdp.soft_termination(state, frames)
            alive = alive * (1.0 - done)
            observation = self.mdp.observation(state, action, frames)
            observation_history = torch.cat(
                (observation_history[:, 1:], observation.unsqueeze(1)), dim=1
            )
            action_prev = action

        return state, observation_history, action_prev, alive, frames, reward, survival_step, terms

    def forward(
        self,
        state: tuple[torch.Tensor, ...],
        observation_history: torch.Tensor,
        previous_action: torch.Tensor,
        start_frames: torch.Tensor,
        context: torch.Tensor,
        *,
        horizon: int,
        step_curr_frames: torch.Tensor | None = None,
        step_next_frames: torch.Tensor | None = None,
        reset_before_step: torch.Tensor | None = None,
    ) -> DynamicRolloutResult:
        if horizon < 1:
            raise ValueError("horizon must be positive")
        batch = start_frames.shape[0]
        use_schedule = step_curr_frames is not None or step_next_frames is not None
        if use_schedule:
            if step_curr_frames is None or step_next_frames is None:
                raise ValueError("step_curr_frames and step_next_frames must both be set")
            if step_curr_frames.shape != (batch, horizon) or step_next_frames.shape != (
                batch,
                horizon,
            ):
                raise ValueError("step frame schedules must have shape [B,H]")
            if reset_before_step is not None and reset_before_step.shape != (
                batch,
                horizon,
            ):
                raise ValueError("reset_before_step must have shape [B,H]")

        frames = start_frames
        action_prev = previous_action
        alive = torch.ones_like(start_frames, dtype=state[0].dtype)
        history_len = observation_history.shape[1]
        num_state = len(state)

        use_ckpt = (
            self.checkpoint_steps > 0
            and not self.detach_rollout
            and torch.is_grad_enabled()
        )

        if not use_ckpt:
            rewards, survivals, term_values = [], [], {}
            for step in range(horizon):
                (
                    state,
                    observation_history,
                    action_prev,
                    alive,
                    frames,
                    reward,
                    surv_step,
                    terms,
                ) = self._run_step(
                    step,
                    state,
                    observation_history,
                    action_prev,
                    alive,
                    frames,
                    context,
                    use_schedule=use_schedule,
                    step_curr_frames=step_curr_frames,
                    step_next_frames=step_next_frames,
                    reset_before_step=reset_before_step,
                    history_len=history_len,
                )
                rewards.append(reward)
                survivals.append(surv_step)
                for name, value in terms.items():
                    term_values.setdefault(name, []).append(value)
            reward_out = torch.stack(rewards, dim=1)
            survival_out = torch.stack(survivals, dim=1)
            terms_out = {
                name: torch.stack(values, dim=1)
                for name, values in term_values.items()
            }
        else:
            reward_chunks: list[torch.Tensor] = []
            survival_chunks: list[torch.Tensor] = []
            term_chunks: dict[str, list[torch.Tensor]] = {}
            term_keys_box: list[tuple[str, ...]] = []

            for chunk_start in range(0, horizon, self.checkpoint_steps):
                chunk_end = min(horizon, chunk_start + self.checkpoint_steps)

                def _chunk_fn(
                    *flat_args: torch.Tensor,
                    _start: int = chunk_start,
                    _end: int = chunk_end,
                ):
                    c_state = flat_args[:num_state]
                    c_hist = flat_args[num_state]
                    c_prev = flat_args[num_state + 1]
                    c_alive = flat_args[num_state + 2]
                    c_frames = flat_args[num_state + 3]
                    c_ctx = flat_args[num_state + 4]

                    c_rewards, c_survs, c_terms = [], [], {}
                    for s in range(_start, _end):
                        (
                            c_state,
                            c_hist,
                            c_prev,
                            c_alive,
                            c_frames,
                            r_s,
                            sv_s,
                            t_s,
                        ) = self._run_step(
                            s,
                            c_state,
                            c_hist,
                            c_prev,
                            c_alive,
                            c_frames,
                            c_ctx,
                            use_schedule=use_schedule,
                            step_curr_frames=step_curr_frames,
                            step_next_frames=step_next_frames,
                            reset_before_step=reset_before_step,
                            history_len=history_len,
                        )
                        c_rewards.append(r_s)
                        c_survs.append(sv_s)
                        for k, v in t_s.items():
                            c_terms.setdefault(k, []).append(v)
                    keys = tuple(c_terms.keys())
                    if not term_keys_box:
                        term_keys_box.append(keys)
                    else:
                        keys = term_keys_box[0]
                    stacked_terms = tuple(
                        torch.stack(c_terms[k], dim=1) for k in keys
                    )
                    return (
                        *c_state,
                        c_hist,
                        c_prev,
                        c_alive,
                        c_frames,
                        torch.stack(c_rewards, dim=1),
                        torch.stack(c_survs, dim=1),
                        *stacked_terms,
                    )

                out = torch_checkpoint.checkpoint(
                    _chunk_fn,
                    *state,
                    observation_history,
                    action_prev,
                    alive,
                    frames,
                    context,
                    use_reentrant=False,
                )
                state = out[:num_state]
                observation_history = out[num_state]
                action_prev = out[num_state + 1]
                alive = out[num_state + 2]
                frames = out[num_state + 3]
                reward_chunks.append(out[num_state + 4])
                survival_chunks.append(out[num_state + 5])
                keys = term_keys_box[0]
                for idx, k in enumerate(keys):
                    term_chunks.setdefault(k, []).append(out[num_state + 6 + idx])

            reward_out = torch.cat(reward_chunks, dim=1)
            survival_out = torch.cat(survival_chunks, dim=1)
            terms_out = {
                k: torch.cat(vs, dim=1) for k, vs in term_chunks.items()
            }

        bootstrap_value = None
        if self.critic is not None:
            critic_ctx = (
                torch.no_grad()
                if self.detach_rollout
                else contextlib.nullcontext()
            )
            with critic_ctx:
                final_goal = self.mdp.reference.goal(frames, self.goal_frames)
                if self.detach_critic_reference:
                    final_goal = final_goal.detach()
                critic_feat = self.mdp.critic_features(
                    state,
                    frames,
                    context,
                    detach_reference=self.detach_critic_reference,
                )
                bootstrap_value = self.critic(
                    torch.cat((critic_feat, final_goal), dim=-1)
                )

        return DynamicRolloutResult(
            reward=reward_out,
            survival=survival_out,
            terms=terms_out,
            final_state=state,
            bootstrap_value=bootstrap_value,
        )
