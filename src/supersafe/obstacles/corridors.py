"""Safety-corridor points on the G1: spheres attached to tracked bodies.

Each corridor point is a sphere of radius ``r`` at a fixed offset in a tracked
body's frame, ``p = body_pos + R_body @ offset``; the obstacle tasks score
``h = (r + r_obstacle - distance) / h_scale`` on every point. Sets:

* ``body14``: the 14 tracked bodies at their frame origins (pelvis and torso
  ``core_radius``, every other body ``limb_radius``). The original corridors.
* ``body16``: ``body14`` plus the head and the chest, both rigid on torso_link
  (the G1 has no neck joint). torso_link's origin is at the waist, so its
  sphere covers the belly; the chest sphere fills the sternum gap between it and
  the shoulders, and the head sphere covers the head (top at about 1.26 m
  standing), which ``body14`` leaves out.
* ``body16_feet``: ``body16`` with each ankle sphere (r 0.10 around the ankle)
  replaced by three small spheres along the sole (heel, mid-foot, toe), so a
  stick on the ground is cleared once the sole is above it, not 0.2 m higher.

Offsets were measured on the G1 model (mjlab ``unitree_g1/xmls/g1.xml``):
head mesh centre (0.008, 0, 0.385) in torso_link with half extents about
0.07 x 0.08 x 0.10 m; torso mesh z in [-0.01, 0.31]; sole at z = -0.035 in
ankle_roll_link, foot x in [-0.054, 0.132].
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

CORE_BODIES = ("pelvis", "torso_link")
HEAD = ("head", "torso_link", (0.008, 0.0, 0.385), 0.11)
CHEST = ("chest", "torso_link", (0.01, 0.0, 0.20), 0.12)
SOLE_RADIUS = 0.03
_SOLE_Z = -0.035 + SOLE_RADIUS  # sphere bottom on the sole plane
SOLE_X = {"heel": -0.05, "mid": 0.04, "toe": 0.13}
ANKLES = ("left_ankle_roll_link", "right_ankle_roll_link")
CORRIDOR_SETS = ("body14", "body16", "body16_feet")


@dataclass
class CorridorSpec:
  """``P`` corridor points: tracked-body index, offset in that body's frame, radius."""

  names: list[str]
  body_index: torch.Tensor  # (P,) long
  offsets: torch.Tensor  # (P, 3)
  radii: torch.Tensor  # (P,)
  has_offsets: bool = False  # host-side flag: no device sync inside captured graphs

  @property
  def num_points(self) -> int:
    return len(self.names)

  def points(
    self, body_pos: torch.Tensor, body_rot: torch.Tensor | None
  ) -> torch.Tensor:
    """``(..., B, 3)`` positions (+ ``(..., B, 3, 3)`` rotations) -> ``(..., P, 3)``."""
    pos = body_pos[..., self.body_index, :]
    if body_rot is None or not self.has_offsets:
      return pos
    rot = body_rot[..., self.body_index, :, :]
    return pos + (rot @ self.offsets.unsqueeze(-1)).squeeze(-1)

  def to(self, device) -> CorridorSpec:
    return CorridorSpec(
      self.names,
      self.body_index.to(device),
      self.offsets.to(device),
      self.radii.to(device),
      self.has_offsets,
    )


def corridor_spec(
  name: str, body_names: list[str], core_radius: float, limb_radius: float, device="cpu"
) -> CorridorSpec:
  if name not in CORRIDOR_SETS:
    raise ValueError(f"corridor set must be one of {CORRIDOR_SETS}, got {name!r}")
  rows: list[tuple[str, int, tuple[float, float, float], float]] = []
  for i, b in enumerate(body_names):
    if name == "body16_feet" and b in ANKLES:
      side = b.split("_")[0]
      for part, x in SOLE_X.items():
        rows.append((f"{side}_{part}", i, (x, 0.0, _SOLE_Z), SOLE_RADIUS))
      continue
    rows.append(
      (b, i, (0.0, 0.0, 0.0), core_radius if b in CORE_BODIES else limb_radius)
    )
  if name in ("body16", "body16_feet"):
    for label, body, off, r in (HEAD, CHEST):
      rows.append((label, body_names.index(body), off, r))
  return CorridorSpec(
    names=[r[0] for r in rows],
    body_index=torch.tensor([r[1] for r in rows], dtype=torch.long, device=device),
    offsets=torch.tensor([r[2] for r in rows], dtype=torch.float32, device=device),
    radii=torch.tensor([r[3] for r in rows], dtype=torch.float32, device=device),
    has_offsets=any(any(v != 0.0 for v in r[2]) for r in rows),
  )
