"""Validate policy/kinematics.py FK against MjData: 200 random in-limit configs,
plus FK(HOME_Q) against the api.md ee_pos example [0.5254, -0.0664, 0.3974].

    engine/.venv/bin/python sim_tools/check_fk.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

BUNDLE = Path(os.environ.get("RC_PACK") or Path(__file__).resolve().parents[2] / "contestant-pack")  # = scripts/pre_submit.py
sys.path.insert(0, str(BUNDLE / "engine"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mujoco  # noqa: E402
from rc_engine import embodiment  # noqa: E402
from policy import kinematics as kin  # noqa: E402


def main() -> None:
    model = embodiment.robot_spec().compile()
    data = mujoco.MjData(model)
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, embodiment.GRIPPERFRAME)
    cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist")

    def rot_err(Ra, Rb):
        return np.degrees(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1)))

    rng = np.random.default_rng(0)
    worst = {"site_pos": 0.0, "site_rot": 0.0, "cam_pos": 0.0, "cam_rot": 0.0}
    for _ in range(200):
        q = rng.uniform(kin.JOINT_LO, kin.JOINT_HI)
        data.qpos[:6] = q
        mujoco.mj_forward(model, data)
        Ts = kin.fk_gripper(q)
        Tc = kin.wrist_camera_pose(q)
        worst["site_pos"] = max(worst["site_pos"],
                                float(np.linalg.norm(Ts[:3, 3] - data.site_xpos[sid])))
        worst["site_rot"] = max(worst["site_rot"],
                                float(rot_err(Ts[:3, :3], data.site_xmat[sid].reshape(3, 3))))
        worst["cam_pos"] = max(worst["cam_pos"],
                               float(np.linalg.norm(Tc[:3, 3] - data.cam_xpos[cid])))
        worst["cam_rot"] = max(worst["cam_rot"],
                               float(rot_err(Tc[:3, :3], data.cam_xmat[cid].reshape(3, 3))))
    print(f"200 random configs, worst errors: "
          f"site pos {1000*worst['site_pos']:.4f} mm rot {worst['site_rot']:.5f} deg | "
          f"cam pos {1000*worst['cam_pos']:.4f} mm rot {worst['cam_rot']:.5f} deg")

    T = kin.fk_gripper(kin.HOME_Q)
    print("FK(HOME_Q) ee_pos:", np.round(T[:3, 3], 4), "(api.md: [0.5254, -0.0664, 0.3974])")
    print("capsule clearance @HOME_Q:", round(kin.capsule_clearance(kin.HOME_Q), 4), "m")


if __name__ == "__main__":
    main()
