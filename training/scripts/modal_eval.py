"""
Reality Check: test a trained checkpoint in the organisers' simulator, on one Modal GPU.

It runs the three pieces judging runs, side by side on one machine:
    engine   the organisers' MuJoCo sim (rc_engine), rendering on the GPU
    policy   OUR policy/ + manifest.json, served by rc_sdk, OFFLINE (HF_HUB_OFFLINE=1), weights laid out like /weights
    runner   the organisers' practice runner (rc_runner.practice --judged): plays the public tasks, scores them

Then it turns the runner's journals into mp4s (left | right | wrist) so we can watch what the arm did.

Run from this folder using the pinned organiser pack:
    export RC_PACK=/path/to/reality-check-practice
    test "$(cat "$RC_PACK/PUBLISHED_FROM")" = a4979fcf6edbb147c6e76ac9f7c1f22112e00589 || exit 1
    modal run modal_eval.py::evaluate --ckpt-tag smoke --seeds 0 --max-steps 200     # quick wiring check
    modal run modal_eval.py::evaluate --ckpt-tag stage1 --seeds 0-3                 # 2 tasks x 4 seeds
    modal volume get reality-check evals/<name> ./evals                             # download videos + results

Upload (selftest first, uploads only on ALL PASS; needs a WRITE token in the Modal 'huggingface' secret):
    modal run modal_eval.py::upload --ckpt-tag stage1 --repo-id <hf-user-or-org>/<model-name>

Not the official check: their `practice run` tool uses the exact judged image. This is our faster loop.
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
# Locally this file is training/scripts/modal_eval.py, so the repo is two levels up. Inside the Modal container it is
# /root/modal_eval.py, which has no second parent: fall back to HERE (local-dir mounts aren't read there anyway).
REPO = HERE.parents[1] if len(HERE.parents) > 1 else HERE
PACK = Path(os.environ.get("RC_PACK", REPO.parent / "contestant-pack")).resolve()
VOL_PATH = "/vol"
LEROBOT_VERSION = "0.7.0"
BACKBONE = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
GPU = [g.strip() for g in os.environ.get("RC_EVAL_GPU", "L40S").split(",")]  # a list = fallback order
GPU = GPU[0] if len(GPU) == 1 else GPU
MODAL_ENV = os.environ.get("MODAL_ENVIRONMENT", "digital-twins")  # our outpost: run with modal run -e digital-twins
IGNORE = ["**/__pycache__", "**/*.pyc"]

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "ffmpeg", "libgl1", "libegl1", "libglib2.0-0", "libosmesa6")
    .run_commands(  # point GLVND at NVIDIA's EGL so MuJoCo renders on the GPU
        "mkdir -p /usr/share/glvnd/egl_vendor.d",
        """echo '{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}' """
        "> /usr/share/glvnd/egl_vendor.d/10_nvidia.json",
    )
    .uv_pip_install(f"lerobot[smolvla,dataset]=={LEROBOT_VERSION}", "mujoco==4.0.1", "httpx==0.28.1", "imageio", "imageio-ffmpeg")
    .env({
        "HF_HOME": f"{VOL_PATH}/hf",
        "MUJOCO_GL": "egl",
        "PYOPENGL_PLATFORM": "egl",
        "TOKENIZERS_PARALLELISM": "false",
    })
    .add_local_dir(PACK / "engine" / "rc_engine", "/pack/engine/rc_engine", ignore=IGNORE)
    .add_local_dir(PACK / "runner" / "rc_runner", "/pack/runner/rc_runner", ignore=IGNORE)
    .add_local_dir(PACK / "checks" / "rc_checks" / "rc_checks", "/pack/checks/rc_checks", ignore=IGNORE)
    .add_local_dir(REPO / "policy", "/submission/policy", ignore=IGNORE)
    .add_local_dir(REPO / "rc_sdk", "/submission/rc_sdk", ignore=IGNORE)
    .add_local_file(REPO / "manifest.json", "/submission/manifest.json")
    .add_local_dir(REPO / "scripts", "/submission/scripts", ignore=IGNORE)
)

app = modal.App("reality-check-eval", image=image)
volume = modal.Volume.from_name("reality-check", create_if_missing=True, environment_name=MODAL_ENV)
hf_secret = modal.Secret.from_name("dt-hf-token", environment_name=MODAL_ENV)


def _wait_http(url: str, ok, timeout: float, proc: subprocess.Popen, name: str) -> None:
    import httpx

    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"{name} exited early with code {proc.returncode}")
        try:
            r = httpx.get(url, timeout=5)
            if ok(r):
                print(f"{name} ready after {time.time() - t0:.0f}s", flush=True)
                return
        except httpx.HTTPError:
            pass
        time.sleep(2)
    raise TimeoutError(f"{name} not ready after {timeout:.0f}s")


def _videos(journal_dir: Path, out_dir: Path, fps: float) -> list[str]:
    """One mp4 per journaled episode, frames = left | right | wrist side by side."""
    import base64
    import io

    import imageio.v2 as imageio
    import numpy as np
    from PIL import Image

    out_dir.mkdir(parents=True, exist_ok=True)
    made = []
    for jf in sorted(journal_dir.glob("*.jsonl")):
        frames, meta = [], {}
        for line in jf.open():
            row = json.loads(line)
            obs = (row.get("response") or {}).get("observation") or {}
            meta.setdefault("task", obs.get("task_id"))
            meta.setdefault("instruction", obs.get("instruction"))
            imgs = obs.get("images")
            if isinstance(imgs, dict) and all(k in imgs for k in ("left", "right", "wrist")):
                views = [np.asarray(Image.open(io.BytesIO(base64.b64decode(imgs[k]))).convert("RGB"))
                         for k in ("left", "right", "wrist")]
                frames.append(np.concatenate(views, axis=1))
        if frames:
            path = out_dir / f"{jf.stem}_{meta.get('task')}.mp4"
            imageio.mimwrite(path, frames, fps=fps, macro_block_size=8)
            made.append(f"{path.name}  ({len(frames)} frames)  \"{meta.get('instruction')}\"")
    return made


@app.function(gpu=GPU, cpu=8.0, memory=32768, volumes={VOL_PATH: volume}, secrets=[hf_secret], timeout=3 * 60 * 60)
def evaluate(
    ckpt_tag: str,
    ckpt: str = "last",
    tasks: str = "bolt_to_tray,bolt_and_nut_to_fixture",
    seeds: str = "0-3",
    actions_per_call: int = 10,
    max_steps: int = 0,         # 0 = full 1,200-step attempts
    video_every: int = 2,       # keep camera images every N steps for the videos
    name: str = "",
    entry_point: str = "",      # e.g. policy.rc_smolvla:RCSmolVLA; default = manifest.json (the submitted policy)
):
    from huggingface_hub import snapshot_download

    name = name or f"{ckpt_tag}-{ckpt}-{time.strftime('%H%M%S')}"
    out = Path(VOL_PATH, "evals", name)
    journal_dir = out / "journals"
    journal_dir.mkdir(parents=True, exist_ok=True)

    # /weights layout, exactly what our Hugging Face model repo will hold.
    ckpt_dir = Path(VOL_PATH, "train", ckpt_tag, "checkpoints", ckpt, "pretrained_model")
    if not (ckpt_dir / "config.json").is_file():
        raise FileNotFoundError(f"no checkpoint at {ckpt_dir}")
    weights = Path("/tmp/weights")
    weights.mkdir(exist_ok=True)
    (weights / "policy").symlink_to(ckpt_dir.resolve())
    try:  # use the copy cached on the Volume first: works even if the HF token is missing or broken
        backbone = snapshot_download(BACKBONE, local_files_only=True)
    except Exception:
        backbone = snapshot_download(BACKBONE)
    (weights / "smolvlm2").symlink_to(backbone)
    volume.commit()  # keep the backbone download cached
    print(f"weights: policy -> {ckpt_dir}", flush=True)

    engine = subprocess.Popen([sys.executable, "-m", "rc_engine"], cwd="/pack/engine",
                              stdout=open(out / "engine.log", "w"), stderr=subprocess.STDOUT)
    policy_log = out / "policy.log"
    policy_env = {**os.environ, "PYTHONPATH": "/submission/rc_sdk:/submission", "RC_WEIGHTS_DIR": str(weights),
                  "RC_ACTIONS_PER_CALL": str(actions_per_call),
                  "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}   # judging is offline: so are we
    policy = subprocess.Popen([sys.executable, "-m", "rc_sdk", "--manifest", "manifest.json",
                               "--policy", entry_point or json.loads(Path("/submission/manifest.json").read_text())["entry_point"]],
                              cwd="/submission", env=policy_env, stdout=open(policy_log, "w"), stderr=subprocess.STDOUT)
    try:
        _wait_http("http://127.0.0.1:8090/tasks", lambda r: r.status_code == 200, 600, engine, "engine")
        _wait_http("http://127.0.0.1:8080/readyz", lambda r: r.json().get("ready") is True, 900, policy, "policy")

        # Their direct runner never sets EpisodeSettings.journal_image_every (only their docker launcher does),
        # so default it here instead of editing their code: the journals then keep camera images for videos.
        launcher = Path("/tmp/run_practice.py")
        launcher.write_text(
            "import os, runpy, rc_runner.episode as ep\n"
            "_init = ep.EpisodeSettings.__init__\n"
            "def _patched(self, *a, **k):\n"
            "    k.setdefault('journal_image_every', int(os.environ.get('RC_IMG_EVERY', '0')))\n"
            "    _init(self, *a, **k)\n"
            "ep.EpisodeSettings.__init__ = _patched\n"
            "runpy.run_module('rc_runner.practice', run_name='__main__')\n")
        cmd = [sys.executable, str(launcher), "--engine", "http://127.0.0.1:8090",
               "--policy", "http://127.0.0.1:8080", "--tasks", tasks, "--seeds", seeds, "--judged",
               "--journal-dir", str(journal_dir), "--act-timeout", "30"]
        if max_steps:
            cmd += ["--max-steps", str(max_steps)]
        print("Running: " + " ".join(cmd), flush=True)
        t0 = time.time()
        res = subprocess.run(cmd, cwd="/pack/runner", capture_output=True, text=True,
                             env={**os.environ, "PYTHONPATH": "/pack/runner:/pack/checks",
                                  "RC_IMG_EVERY": str(video_every)})
        print(res.stdout[-8000:], flush=True)
        if res.returncode:
            print(res.stderr[-4000:], flush=True)
        (out / "runner.txt").write_text(res.stdout + "\n" + res.stderr)
        print(f"runner took {time.time() - t0:.0f}s", flush=True)
    finally:
        policy.terminate()
        engine.terminate()
        print("---- policy log (tail) ----\n" + "".join(policy_log.read_text().splitlines(True)[-40:]), flush=True)

    made = _videos(journal_dir, out / "videos", fps=20 / video_every)
    print("videos:\n  " + "\n  ".join(made), flush=True)
    volume.commit()
    print(f"\nSaved under evals/{name}/ on the Volume. Download: modal volume get reality-check evals/{name} ./evals")


MODEL_CARD = """---
license: apache-2.0
tags: [robotics, lerobot, smolvla, reality-check]
---
# {repo_id}

Reality Check hackathon policy weights (team digital-twins). Mounted at `/weights` by the judging runner.

- `policy/`: SmolVLA fine-tuned from [lerobot/smolvla_base](https://huggingface.co/lerobot/smolvla_base) (Apache-2.0)
  on [w3joe/reality-check-dataset](https://huggingface.co/datasets/w3joe/reality-check-dataset) - run `{ckpt_tag}`, checkpoint `{ckpt}`.
- `smolvlm2/`: unchanged copy of [{backbone}](https://huggingface.co/{backbone}) (Apache-2.0), SmolVLA's backbone,
  included because judging is offline. Its original model card is kept in `smolvlm2/README.md`.
"""


@app.function(gpu=GPU, cpu=4.0, memory=32768, volumes={VOL_PATH: volume}, secrets=[hf_secret], timeout=60 * 60)
def upload(ckpt_tag: str, repo_id: str, ckpt: str = "last"):
    """Copy checkpoint + backbone into the /weights layout, run the organisers' selftest on exactly those files
    (offline), and only if it prints ALL PASS, upload them to a PUBLIC Hugging Face model repo."""
    import shutil

    from huggingface_hub import HfApi, snapshot_download

    ckpt_dir = Path(VOL_PATH, "train", ckpt_tag, "checkpoints", ckpt, "pretrained_model")
    if not (ckpt_dir / "config.json").is_file():
        raise FileNotFoundError(f"no checkpoint at {ckpt_dir}")
    stage = Path("/tmp/upload")
    shutil.copytree(ckpt_dir.resolve(), stage / "policy")
    shutil.copytree(snapshot_download(BACKBONE), stage / "smolvlm2", symlinks=False,
                    ignore=shutil.ignore_patterns(".cache", "onnx"))  # ONNX exports: ~5.9 GB we never load
    (stage / "README.md").write_text(MODEL_CARD.format(repo_id=repo_id, ckpt_tag=ckpt_tag, ckpt=ckpt, backbone=BACKBONE))
    for p in sorted(stage.rglob("*")):
        if p.is_file():
            print(f"  {p.relative_to(stage)}  {p.stat().st_size / 1e6:.1f} MB")

    # The organisers' selftest on the exact files: manifest, HTTP contract, our load() and act().
    res = subprocess.run([sys.executable, "scripts/selftest.py", "--weights", str(stage)], cwd="/submission",
                         capture_output=True, text=True,
                         env={**os.environ, "PYTHONPATH": "/submission/rc_sdk:/submission",
                              "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
    print(res.stdout[-6000:], res.stderr[-3000:], flush=True)
    if "ALL PASS" not in res.stdout:
        raise RuntimeError("selftest did not print ALL PASS: not uploading")

    api = HfApi()
    api.create_repo(repo_id, repo_type="model", private=False, exist_ok=True)
    commit = api.upload_folder(repo_id=repo_id, folder_path=str(stage), repo_type="model",
                               commit_message=f"{ckpt_tag} checkpoint {ckpt}")
    print(f"\nUploaded: https://huggingface.co/{repo_id}\nRevision to submit: {commit.oid}", flush=True)


@app.function(secrets=[hf_secret], timeout=5 * 60)
def check_hf(org: str = "digital-twins-rc"):
    """Can the token in the Modal 'huggingface' secret upload to `org`? Never prints the token itself."""
    from huggingface_hub import HfApi

    info = HfApi().whoami()
    access = (info.get("auth") or {}).get("accessToken") or {}
    orgs = {o.get("name"): o.get("roleInOrg") for o in info.get("orgs", [])}
    print(f"user={info.get('name')} token_role={access.get('role')} orgs={orgs}")
    if access.get("role") == "fineGrained":
        scoped = [s for s in (access.get("fineGrained") or {}).get("scoped", [])
                  if (s.get("entity") or {}).get("name") == org]
        print(f"fine-grained permissions for {org}: {[s.get('permissions') for s in scoped] or 'NONE'}")
    ok = org in orgs and orgs[org] in ("write", "admin", "contributor") and access.get("role") in ("write", "fineGrained")
    print("VERDICT:", "can upload to the org (fine-grained: check the list above includes repo.write)" if ok else
          "CANNOT upload to the org yet: use a Write token (or a fine-grained one with this org's repo write) in the Modal secret")
