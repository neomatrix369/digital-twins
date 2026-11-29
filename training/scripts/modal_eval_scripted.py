"""Hidden-style eval of a policy checkout on Modal CPU containers: one container per (task, seed).

Same jobs, episode loop and table as training/scripts/scripted_eval.py (which runs them locally). The
policy checkout (default: this repo; `--repo` / `--ref` for another), the suite and a render-capable engine
are baked into the image; results and journals come back to `<out>` locally.

    pip install modal && modal token set ...           # or MODAL_TOKEN_ID / MODAL_TOKEN_SECRET
    modal run training/scripts/modal_eval_scripted.py                         # suite x 8 seeds + regression
    modal run training/scripts/modal_eval_scripted.py --tasks regression
    modal run training/scripts/modal_eval_scripted.py --ref origin/emilija/skill-hole --tasks 'h0*' --seeds 0-3
    RC_EVAL_REPO=/path/to/checkout modal run training/scripts/modal_eval_scripted.py

Cost: ~2 vCPU / 4 GB per episode; 124 episodes of 2-6 min is about $0.3-0.8 at Modal CPU prices.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve()
REMOTE = Path("/policy").is_dir() and Path("/engine").is_dir()
SCRIPT_DIR = Path("/policy/training/scripts") if REMOTE else HERE.parent
sys.path.insert(0, str(SCRIPT_DIR))
import scripted_eval as se  # noqa: E402

CACHE = Path.home() / ".cache" / "rc_scripted_eval"
_REF = os.environ.get("RC_EVAL_REF", "")
if REMOTE:
    POLICY, ENGINE = Path("/policy"), Path("/engine")
else:
    POLICY = Path(os.environ.get("RC_EVAL_REPO") or (se.checkout(_REF, CACHE) if _REF else se.REPO)).resolve()
    ENGINE = Path(os.environ.get("RC_EVAL_ENGINE") or se.default_engine(POLICY, CACHE)).resolve()
IGNORE = ["**/.git", "**/.git/**", "**/.venv/**", "**/__pycache__/**", "eval/runs/**", "training/data/**",
          "**/*.mp4", "**/*.parquet", "**/*.safetensors"]

# RC_EVAL_WEIGHTS=<dir>: a local weights snapshot mounted as /weights (RC_WEIGHTS_DIR), e.g. one holding
# detector/parts.pt; the image then also gets the judged image's ultralytics (CPU torch) to run it.
WEIGHTS = os.environ.get("RC_EVAL_WEIGHTS", "")
base = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libegl1", "libgl1", "libgles2", "libegl-mesa0", "libgl1-mesa-dri")
    .pip_install("mujoco==4.0.1", "numpy==2.2.6", "pillow==13.0.0", "scipy==1.18.1",
                 "opencv-contrib-python-headless==4.13.0.92")
)
if WEIGHTS:
    base = (base.apt_install("libglib2.0-0")      # ultralytics pulls opencv-python (needs libgthread)
            .pip_install("torch", "torchvision", index_url="https://download.pytorch.org/whl/cpu")
            .pip_install("ultralytics==8.4.216"))
image = (
    base
    .env({"MUJOCO_GL": "egl", "LP_NUM_THREADS": "2", "PYTHONUNBUFFERED": "1",
          **({"RC_WEIGHTS_DIR": "/weights", "YOLO_CONFIG_DIR": "/tmp/yolo"} if WEIGHTS else {})})
    .add_local_dir(str(ENGINE), "/engine", ignore=IGNORE)
    .add_local_dir(str(POLICY), "/policy", ignore=IGNORE)
    .add_local_dir(str(se.SUITE), "/suite", ignore=IGNORE)
    .add_local_file(str(SCRIPT_DIR / "scripted_eval.py"), "/eval/scripted_eval.py")
)
if WEIGHTS:
    image = image.add_local_dir(WEIGHTS, "/weights")
app = modal.App("rc-scripted-eval", image=image)


@app.function(cpu=2.0, memory=6144, timeout=30 * 60, max_containers=150)
def episode(job: dict) -> dict:
    sys.path.insert(0, str(SCRIPT_DIR))
    import scripted_eval  # noqa: PLC0415
    rec = scripted_eval.run_episode(job, "/policy", "/engine", "/suite", "/tmp/out")
    files = {p.name: p.read_bytes() for p in Path("/tmp/out/journals").iterdir()}
    return {"rec": rec, "files": files}


@app.local_entrypoint()
def main(tasks: str = "suite,regression", seeds: str = "0-7", profile: str = "", out: str = "", ref: str = ""):
    if ref and ref != _REF:
        raise SystemExit("pass the ref as RC_EVAL_REF=<ref> (it picks the checkout baked into the image)")
    jobs = se.build_jobs(tasks, se.parse_seeds(seeds), se.SUITE, profile)
    out_p = Path(out) if out else se.REPO / "eval" / "runs" / time.strftime("modal-%Y%m%d-%H%M%S")
    (out_p / "journals").mkdir(parents=True, exist_ok=True)
    meta = {"repo": str(POLICY), "commit": se.git_desc(POLICY), "engine": str(ENGINE), "jobs": len(jobs),
            "seeds": seeds, "tasks": tasks, "backend": "modal"}
    print(f"[modal-eval] {len(jobs)} episodes, policy {meta['commit']}, out {out_p}", flush=True)
    t0 = time.monotonic()
    results = []
    for res in episode.map(jobs, order_outputs=False):
        r = res["rec"]
        results.append(r)
        for name, data in res["files"].items():
            (out_p / "journals" / name).write_bytes(data)
        print(f"[modal-eval] {r['task']} s{r['seed']}: {'OK ' if r['success'] else 'no '} {r['score']:.1f} pts "
              f"wall {r['wall_s']}s{' STOP' if r['protective_stop'] else ''}{' ERR ' + r['error'] if r['error'] else ''}",
              flush=True)
    meta["wall_s"] = round(time.monotonic() - t0, 1)
    print(se.write_report(sorted(results, key=lambda r: (r["task"], r["seed"])), out_p, meta))
