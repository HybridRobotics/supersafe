"""Shared test helpers."""

from __future__ import annotations

import torch
from supermimic.tasks.task_spec import TaskSpec, default_encoder_factory
from tensordict import TensorDict

# Shared dims for multi-encoder actor tests (G1 MaxCoord).
OBS_DIM = 68
MOTION_GOAL_DIM = 84
VELOCITY_GOAL_DIM = 3
ACTION_DIM = 29
LATENT_DIM = 32


def make_actor_specs(velocity: bool = True) -> list[TaskSpec]:
  """Motion (+ optional velocity) specs whose extract_training_goal is a stub.

  Actor-forward tests drive the encoders directly and never extract goals
  from a motion clip, so the stub guards against accidental use.
  """

  def stub(*args, **kwargs):
    raise AssertionError("extract_training_goal called in actor test")

  specs = [
    TaskSpec(
      name="motion",
      goal_dim=MOTION_GOAL_DIM,
      encoder_factory=default_encoder_factory,
      extract_training_goal=stub,
    )
  ]
  if velocity:
    specs.append(
      TaskSpec(
        name="velocity",
        goal_dim=VELOCITY_GOAL_DIM,
        encoder_factory=default_encoder_factory,
        extract_training_goal=stub,
      )
    )
  return specs


def make_actor_obs(batch: int, history_length: int = 1) -> TensorDict:
  """Obs TensorDict with history + per-task goal keys for the multi-encoder
  actor. The history repeats the current frame (reset padding)."""
  obs = torch.randn(batch, OBS_DIM)
  return TensorDict(
    {
      "history": obs.unsqueeze(1).repeat(1, history_length, 1),
      "goal_motion": torch.randn(batch, MOTION_GOAL_DIM),
      "goal_velocity": torch.randn(batch, VELOCITY_GOAL_DIM),
    },
    batch_size=[batch],
  )
