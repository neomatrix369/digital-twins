"""Extract the FK chain constants for policy/kinematics.py from the COMPILED MjModel.

    cd digital-twins
    /path/to/engine/.venv/bin/python sim_tools/extract_kinematics.py

Prints, per arm joint (shoulder pan .. wrist 3): parent body local pos/quat and joint
axis; then the constant transforms tool0 -> gripperframe site and tool0 -> wrist camera
(both flattened through the tool_mount frame), and the arm collision capsules. Paste the
output into policy/kinematics.py.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

BUNDLE = Path(os.environ.get("RC_PACK") or Path(__file__).resolve().parents[2] / "contestant-pack")  # = scripts/pre_submit.py
sys.path.insert(0, str(BUNDLE / "engine"))

from rc_engine import embodiment  # noqa: E402


def quat_mat(q):
    import mujoco
    m = np.empty(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, float))
    return m.reshape(3, 3)


def main() -> None:
    import mujoco
    spec = embodiment.robot_spec()
    model = spec.compile()

    # Simpler: walk joints -> their body -> local pos/quat.
    print("# --- arm FK chain (MuJoCo-compiled, base frame = base_link) ---")
    print("# per joint: body local pos, body local quat (wxyz), joint axis")
    for jname in embodiment.ARM_JOINTS:
        j = model.joint(jname)
        body = model.body(j.bodyid[0])
        print(f"{jname}: body={body.name!r} pos={np.asarray(body.pos).tolist()} "
              f"quat={np.asarray(body.quat).tolist()} axis={np.asarray(j.axis).tolist()} "
              f"range={np.asarray(j.range).tolist()}")
    t0 = model.body("tool0")
    print(f"tool0: pos={np.asarray(t0.pos).tolist()} quat={np.asarray(t0.quat).tolist()}")

    # tool0 -> gripperframe: tool_mount frame (Rz 7pi/8) -> gripper_mount (z=spacer)
    # -> gripper/base_mount body (compiled local pos/quat under tool0) -> site.
    bm = model.body(f"{embodiment.GRIPPER_PREFIX}base_mount")
    site = model.site(embodiment.GRIPPERFRAME)
    print(f"gripper/base_mount: pos={np.asarray(bm.pos).tolist()} quat={np.asarray(bm.quat).tolist()}")
    print(f"site gripperframe: pos={np.asarray(site.pos).tolist()} quat={np.asarray(site.quat).tolist()}")

    # Frames are flattened at compile: bm.pos/quat and cam.pos/quat are already
    # tool0-relative. T_tool0->site = base_mount * site; T_tool0->cam = cam.
    B = np.eye(4)
    B[:3, :3] = quat_mat(bm.quat)
    B[:3, 3] = bm.pos
    S = np.eye(4)
    S[:3, :3] = quat_mat(site.quat)
    S[:3, 3] = site.pos
    Tgs = B @ S
    print(f"T_tool0_gripperframe =\n{np.array2string(Tgs, precision=8, suppress_small=True)}")

    cam = model.camera("wrist")
    Twc = np.eye(4)
    Twc[:3, :3] = quat_mat(cam.quat)
    Twc[:3, 3] = cam.pos
    print(f"T_tool0_wristcam =\n{np.array2string(Twc, precision=8, suppress_small=True)}")
    print(f"wrist fovy {float(cam.fovy[0])}")

    # Cross-check vs FK at HOME_Q: compute MjData site/cam and print.
    data = mujoco.MjData(model)
    data.qpos[:6] = embodiment.HOME_Q
    mujoco.mj_forward(model, data)
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, embodiment.GRIPPERFRAME)
    cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist")
    print("# check vs MjData @HOME_Q:")
    print("site_xpos", data.site_xpos[sid], "cam_xpos", data.cam_xpos[cid])


if __name__ == "__main__":
    main()
