"""Download the LAFAN1 clips retargeted to the Unitree G1 and convert them to motion files.

The CSVs (30 fps: root position, root quaternion xyzw, 29 joint angles) come from the
Hugging Face dataset lvhaidong/LAFAN1_Retargeting_Dataset (subfolder g1/). Each clip goes
through mjlab's own converter (mjlab.scripts.csv_to_npz.MotionLoader: 50 fps, velocities
by finite differences) and is saved locally as <out-dir>/lafan_<clip>.npz; no W&B upload.

  python scripts/data/prepare_lafan.py --out-dir data/lafan40 [--clips configs/lafan40.txt]

LAFAN1 is Ubisoft's dataset (CC BY-NC-ND 4.0); its license applies to these files.
"""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

import numpy as np
from mjlab.scripts.csv_to_npz import MotionLoader

URL = "https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset/resolve/main/g1/{}.csv"
G1_JOINTS = [
  "left_hip_pitch_joint",
  "left_hip_roll_joint",
  "left_hip_yaw_joint",
  "left_knee_joint",
  "left_ankle_pitch_joint",
  "left_ankle_roll_joint",
  "right_hip_pitch_joint",
  "right_hip_roll_joint",
  "right_hip_yaw_joint",
  "right_knee_joint",
  "right_ankle_pitch_joint",
  "right_ankle_roll_joint",
  "waist_yaw_joint",
  "waist_roll_joint",
  "waist_pitch_joint",
  "left_shoulder_pitch_joint",
  "left_shoulder_roll_joint",
  "left_shoulder_yaw_joint",
  "left_elbow_joint",
  "left_wrist_roll_joint",
  "left_wrist_pitch_joint",
  "left_wrist_yaw_joint",
  "right_shoulder_pitch_joint",
  "right_shoulder_roll_joint",
  "right_shoulder_yaw_joint",
  "right_elbow_joint",
  "right_wrist_roll_joint",
  "right_wrist_pitch_joint",
  "right_wrist_yaw_joint",
]  # the CSV column order (mjlab's csv_to_npz)


def main() -> None:
  repo = Path(__file__).resolve().parents[2]
  ap = argparse.ArgumentParser()
  ap.add_argument("--out-dir", required=True, type=Path)
  ap.add_argument(
    "--clips",
    type=Path,
    default=repo / "configs" / "lafan40.txt",
    help="comma-separated clip list (lafan_<name>)",
  )
  ap.add_argument(
    "--csv-dir",
    type=Path,
    default=None,
    help="where the CSVs are (or go); default <out-dir>/csv",
  )
  ap.add_argument("--device", default="cpu")
  args = ap.parse_args()
  names = [n.strip() for n in args.clips.read_text().strip().split(",") if n.strip()]
  csv_dir = args.csv_dir or args.out_dir / "csv"
  csv_dir.mkdir(parents=True, exist_ok=True)
  for name in names:
    stem = name.removeprefix("lafan_")
    out = args.out_dir / f"{name}.npz"
    if out.exists():
      print(f"[skip] {out}")
      continue
    csv = csv_dir / f"{stem}.csv"
    if not csv.exists():
      print(f"[download] {stem}.csv")
      urllib.request.urlretrieve(URL.format(stem), csv)
    m = MotionLoader(
      motion_file=str(csv),
      joint_names=G1_JOINTS,
      input_fps=30.0,
      output_fps=50.0,
      device=args.device,
    )
    np.savez(
      out,
      fps=[50.0],
      joint_names=G1_JOINTS,
      joint_pos=m.motion_dof_poss.cpu().numpy(),
      joint_vel=m.motion_dof_vels.cpu().numpy(),
      root_pos_w=m.motion_base_poss.cpu().numpy(),
      root_quat_w=m.motion_base_rots.cpu().numpy(),
      root_lin_vel_w=m.motion_base_lin_vels.cpu().numpy(),
      root_ang_vel_w=m.motion_base_ang_vels.cpu().numpy(),
    )
    print(f"[saved] {out} ({m.motion_dof_poss.shape[0]} frames)")


if __name__ == "__main__":
  main()
