"""Our policy: a SmolVLA fine-tuned on the organisers' real-arm dataset (w3joe/reality-check-dataset).

The model predicts ABSOLUTE joint angles (that's what the dataset's `action` holds: the next joint positions
+ the gripper command). The judged API wants joint DELTAS that are added to a commanded target. So each call:

    1. run the model once -> a chunk of absolute targets q_1..q_N (+ gripper)
    2. turn them into moves: delta_k = clip(q_k - target, +-0.05 rad); target += delta_k
    3. return at most RC_ACTIONS_PER_CALL of them as one `action_chunk`

The API applies deltas to a hidden commanded target. Start each chunk from measured joint positions rather
than carrying forward a target that may have been clamped or only partly applied. Measurements can lag
the commanded target, so validate the approximation in the simulator.

/weights layout (our Hugging Face model repo):
    policy/      the fine-tuned checkpoint (config.json, model.safetensors, policy_*processor*.json, stats)
    smolvlm2/    HuggingFaceTB/SmolVLM2-500M-Video-Instruct (SmolVLA's backbone config + tokenizer), because
                 judging is offline and the checkpoint's config names it by hub id
"""
from __future__ import annotations

import base64
import io
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from rc_sdk.contract import MAX_JOINT_DELTA
from rc_sdk.policy import Policy

try:  # the safety layer lives next to this file; works both as a package and with policy/ on sys.path
    from .safety import limit_gap, limit_step
except ImportError:  # pragma: no cover
    from safety import limit_gap, limit_step

# Must match RENAME in training/scripts/modal_train.py: dataset camera -> SmolVLA slot.
CAMERA_SLOTS = {
    "left": "observation.images.camera1",
    "right": "observation.images.camera2",
    "wrist": "observation.images.camera3",
}
DEFAULT_ACTIONS_PER_CALL = 10
JOINT_LIMITS = np.array([2 * np.pi, 2 * np.pi, np.deg2rad(160), 2 * np.pi, 2 * np.pi, 2 * np.pi])


def _actions_per_call() -> int:
    try:
        return max(1, min(16, int(os.environ.get("RC_ACTIONS_PER_CALL", DEFAULT_ACTIONS_PER_CALL))))
    except ValueError:
        return DEFAULT_ACTIONS_PER_CALL


def weights_dir() -> Path:
    return Path(os.environ.get("RC_WEIGHTS_DIR") or "/weights")


def _jpeg_chw(payload: str) -> torch.Tensor:
    with Image.open(io.BytesIO(base64.b64decode(payload, validate=True)), formats=["JPEG"]) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))


def _joint_delta(delta, gripper: float) -> dict:
    return {"type": "joint_delta", "values": [float(v) for v in delta], "gripper": gripper}


def _make_chunk(predicted: np.ndarray, target: np.ndarray, limit: int, measured=None) -> list[dict]:
    """Turn predicted absolute joints into joint_delta steps from `target` (the commanded target). With `measured`,
    the commanded flange is also kept close to the measured one (no wind-up against contact)."""
    if predicted.ndim == 3 and predicted.shape[0] == 1:
        predicted = predicted[0]
    if predicted.ndim != 2 or predicted.shape[1] != 7:
        return []
    actions = []
    for k, row in enumerate(predicted[:limit]):
        if not np.isfinite(row).all():
            break
        absolute = np.clip(row[:6], -JOINT_LIMITS, JOINT_LIMITS)
        delta = np.clip(absolute - target, -MAX_JOINT_DELTA, MAX_JOINT_DELTA)
        if measured is not None:
            delta = limit_gap(target, delta, measured, k)  # don't run ahead of an arm that contact holds back
        delta, ok = limit_step(target, delta)  # flange <= 0.45 m/s; never leave the safety box / J1, J3 ranges
        if not ok:
            break                              # end the chunk here; the next call re-plans from the measured joints
        target = target + delta
        actions.append(_joint_delta(delta, float(np.clip(row[6], 0.0, 1.0))))
    return actions


class RCSmolVLA(Policy):
    def __init__(self) -> None:
        self.actions_per_call = _actions_per_call()
        self._episode = None
        self._gripper = 0.0
        self._commanded: np.ndarray | None = None  # our copy of the runner's commanded joint target
        self._memo: tuple[Any, Any, dict[str, Any]] | None = None

    def load(self) -> None:
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        root = weights_dir()
        ckpt = root / "policy"
        backbone = root / "smolvlm2"
        if not (ckpt / "config.json").is_file():
            raise RuntimeError(f"{ckpt}/config.json is missing: the HF repo needs the checkpoint under policy/")
        if not (backbone / "config.json").is_file():
            raise RuntimeError(f"{backbone}/config.json is missing: the HF repo needs SmolVLM2 under smolvlm2/")

        self.device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        t0 = time.time()
        config = PreTrainedConfig.from_pretrained(str(ckpt))
        config.device = self.device
        config.vlm_model_name = str(backbone)          # offline: point the backbone at our copy
        self.policy = SmolVLAPolicy.from_pretrained(str(ckpt), config=config)
        self.policy.to(self.device).eval()

        # The saved preprocessor tokenises the instruction with SmolVLM2's tokenizer, named by hub id.
        overrides: dict[str, dict[str, Any]] = {"device_processor": {"device": self.device}}
        pre = json.loads((ckpt / "policy_preprocessor.json").read_text())
        for step in pre.get("steps", []):
            if "tokenizer_name" in step.get("config", {}):
                overrides[step["registry_name"]] = {"tokenizer_name": str(backbone)}
        self.preprocess, self.postprocess = make_pre_post_processors(
            self.policy.config, pretrained_path=str(ckpt), preprocessor_overrides=overrides,
        )
        print(f"[rc] loaded SmolVLA from {ckpt} on {self.device} in {time.time() - t0:.1f}s; "
              f"inputs={list(self.policy.config.input_features)} actions/call={self.actions_per_call}", flush=True)

    def act(self, obs: dict[str, Any]) -> dict[str, Any]:
        episode_id, step = obs.get("episode_id"), obs.get("step")
        if self._memo is not None and self._memo[:2] == (episode_id, step):
            return self._memo[2]                           # a repeated request gets the same answer
        if episode_id != self._episode or step == 0:
            self._episode = episode_id
            self._gripper = 0.0
            self._commanded = None
            self.policy.reset()

        t0 = time.time()
        actions = self._predict(obs)
        if not actions:
            actions = [_joint_delta([0.0] * 6, self._gripper)]
        out = {"type": "action_chunk", "actions": actions}
        if type(step) is int and step % 100 < len(actions):
            print(f"[rc] step {step}: {len(actions)} actions in {1000 * (time.time() - t0):.0f} ms", flush=True)
        self._memo = (episode_id, step, out)
        return out

    def _predict(self, obs: dict[str, Any]) -> list[dict]:
        try:
            proprio = obs["proprio"]
            gripper = float(proprio["gripper"])
            if not np.isfinite(gripper):
                return []
            self._gripper = float(np.clip(gripper, 0.0, 1.0))
            joints = np.asarray(proprio["joint_pos"], dtype=np.float64)
        except (KeyError, TypeError, ValueError, OverflowError):
            return []
        if joints.shape != (6,) or not np.isfinite(joints).all():
            return []
        joints = np.clip(joints, -JOINT_LIMITS, JOINT_LIMITS)
        instruction = obs.get("instruction")
        if not isinstance(instruction, str) or not instruction.strip():
            return []
        frame: dict[str, Any] = {
            "observation.state": torch.tensor([*joints, self._gripper], dtype=torch.float32),
            "task": instruction,
        }
        try:
            for view, slot in CAMERA_SLOTS.items():
                frame[slot] = _jpeg_chw(obs["images"][view])
        except (KeyError, TypeError, ValueError, OSError, Image.DecompressionBombError):
            return []
        batch = self.preprocess(frame)
        with torch.inference_mode():
            chunk = self.policy.predict_action_chunk(batch)       # [1, T, 7], normalised
            chunk = self.postprocess(chunk)                       # absolute joint angles + gripper
        # Plan from the commanded target (what the runner adds our deltas to), not the lagging measurement; at an
        # episode start, or if our copy has drifted far from the arm, restart from the measured joints.
        base = joints if self._commanded is None or np.abs(self._commanded - joints).max() > 0.3 else self._commanded
        actions = _make_chunk(chunk.detach().float().cpu().numpy(), base.copy(), self.actions_per_call, measured=joints)
        self._commanded = base + sum((np.asarray(a["values"]) for a in actions), np.zeros(6))
        return actions
