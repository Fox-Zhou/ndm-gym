"""Differentiable frozen-policy / frozen-world-model rollouts for dynamic references."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch
import torch.nn as nn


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


class DynamicSuperMimicRollout(nn.Module):
    """Frozen tracker + frozen world model, with optional stop-grad critic bootstrap.

    Supports both contiguous rollouts and cyclic-reset rollouts where windows
    that reach a clip boundary reset their physical state, observation history,
    prior action, and cumulative survival cleanly back to the segment start.

    When ``critic`` is supplied, ``detach_critic_reference=True`` (the default)
    detaches the terminal reference pose and future goal ``g_H`` so gradients
    from ``V(s_H, sg(g_H))`` flow exclusively through the physically evolved
    terminal state ``s_H`` and cannot hack future reference targets.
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
        detach_rollout: bool = False,
    ):
        super().__init__()
        if goal_frames < 1:
            raise ValueError("goal_frames must be positive")
        if int(tbptt_steps) < 0:
            raise ValueError("tbptt_steps must be non-negative")
        self.policy = freeze_module(policy)
        self.world_model = freeze_module(world_model)
        self.critic = freeze_module(critic) if critic is not None else None
        self.detach_critic_reference = bool(detach_critic_reference)
        self.mdp = mdp
        self.goal_frames = goal_frames
        self.reference_residual = bool(reference_residual)
        self.reset_previous_action_from_q = bool(reset_previous_action_from_q)
        self.tbptt_steps = int(tbptt_steps)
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
        rewards, term_values = [], {}
        alive = torch.ones_like(start_frames, dtype=state[0].dtype)
        survivals = []
        history_len = observation_history.shape[1]

        for step in range(horizon):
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

            if self.detach_rollout:
                with torch.no_grad():
                    goal = self.mdp.reference.goal(curr_f, self.goal_frames)
                    action = self._setpoint(
                        self.policy(observation_history, goal), next_f
                    )
                    state = self.world_model.step(state, action, context)
                frames = next_f
                # Zero-BPTT: simulated state/action are detached constants, so
                # per-frame tracking error backpropagates ONLY to frame ``frames``
                # of ``self.mdp.reference``.
                reward, terms = self.mdp.reward(
                    state, frames, action, action_prev, terms=True
                )
                survivals.append(alive)
                rewards.append(reward)
                for name, value in terms.items():
                    term_values.setdefault(name, []).append(value)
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
                survivals.append(alive)
                rewards.append(reward)
                for name, value in terms.items():
                    term_values.setdefault(name, []).append(value)
                done = self.mdp.soft_termination(state, frames)
                alive = alive * (1.0 - done)
                observation = self.mdp.observation(state, action, frames)
                observation_history = torch.cat(
                    (observation_history[:, 1:], observation.unsqueeze(1)), dim=1
                )
                action_prev = action

        bootstrap_value = None
        if self.critic is not None:
            import contextlib
            critic_ctx = torch.no_grad() if self.detach_rollout else contextlib.nullcontext()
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
            reward=torch.stack(rewards, dim=1),
            survival=torch.stack(survivals, dim=1),
            terms={
                name: torch.stack(values, dim=1)
                for name, values in term_values.items()
            },
            final_state=state,
            bootstrap_value=bootstrap_value,
        )
