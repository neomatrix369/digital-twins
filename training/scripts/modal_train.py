"""
Reality Check: fine-tune SmolVLA on the organisers' real-arm dataset, on a rented Modal GPU.

Runs in the Modal environment "digital-twins" (our outpost: its HF secret and Volume live there), so pass -e:
    modal run -e digital-twins modal_train.py::inspect_data --dataset digital-twins-rc/rc-real-002-clean-tray@main
    modal run -e digital-twins modal_train.py::train --dataset digital-twins-rc/rc-real-002-clean-tray@main --tag smoke --steps 20 --save-freq 20

Staged training (each stage continues from the previous one's last checkpoint, so nothing is wasted):
    modal run -e digital-twins --detach modal_train.py::train --dataset digital-twins-rc/rc-real-002-clean-tray@main --tag stage1 --steps 1500 --save-freq 500
    modal run -e digital-twins --detach modal_train.py::train --dataset digital-twins-rc/rc-real-002-clean-tray@main --tag stage2 --steps 3000 --init-from stage1

Real + sim data (this LeRobot version trains on ONE dataset, so merge first, on the Modal Volume):
    modal run -e digital-twins modal_train.py::merge_data --name rc-mix-v1 \
        --sources "w3joe/reality-check-dataset@v3.0,digital-twins-rc/rc-sim-demos-tray-v2@v3.0"
    modal run -e digital-twins --detach modal_train.py::train --tag stage3 --steps 3000 --init-from stage2 --mix rc-mix-v1

Leave out bad episodes (0-based episode_index, as on the HF visualizer; in a merged set the organisers' 90 come first, 0-89):
    modal run -e digital-twins --detach modal_train.py::train --dataset digital-twins-rc/rc-real-002-clean-tray@main --tag clean1 --exclude 33,42,46,48,51,56,66,88

What it trains:
    dataset  whatever --dataset <repo_id[@revision]> or --mix <name> names (example: digital-twins-rc/rc-real-002-clean-tray@main)
    model    lerobot/smolvla_base, with LeRobot 0.7.0 (the same version as the judging image)
    action   7 numbers: the NEXT ABSOLUTE joint angles (6) + the gripper command, as the dataset stores them.
             Our policy wrapper turns them into joint deltas at inference (target minus current target, clipped
             to 0.05 rad), so the dataset doesn't need converting first. Each chunk starts from measured joints.

Checkpoints land on the Modal Volume "reality-check" under train/<tag>/checkpoints/<step>/pretrained_model.
"""

import json
import os
import subprocess
from pathlib import Path

import modal

LEROBOT_VERSION = "0.7.0"      # = the judging image (runtime/locks/requirements.amd64.txt)
VOL_PATH = "/vol"
MODAL_ENV = os.environ.get("MODAL_ENVIRONMENT", "digital-twins")
# Training GPU. The smoke run was GPU-bound (~0.9 s/step on an A10), so a faster chip = faster training.
# Override per run: RC_GPU=A10 modal run ...   (H100 ~$3.95/h, A10 ~$1.10/h)
# A comma-separated list is a fallback order: Modal takes the first type with free capacity,
# e.g. RC_GPU=B200,H100,A100-80GB,L40S
GPU = [g.strip() for g in os.environ.get("RC_GPU", "H100").split(",")]
GPU = GPU[0] if len(GPU) == 1 else GPU

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "ffmpeg", "libgl1", "libglib2.0-0")
    .uv_pip_install(f"lerobot[smolvla,dataset,training]=={LEROBOT_VERSION}")
    .env({
        "HF_HOME": f"{VOL_PATH}/hf",              # downloads cached on the Volume, so only once
        "HF_LEROBOT_HOME": f"{VOL_PATH}/lerobot",
        "TOKENIZERS_PARALLELISM": "false",
    })
)

app = modal.App("reality-check-train", image=image)
volume = modal.Volume.from_name("reality-check", create_if_missing=True, environment_name=MODAL_ENV)
hf_secret = modal.Secret.from_name("dt-hf-token", environment_name=MODAL_ENV)  # holds HF_TOKEN; never printed

# smolvla_base names its three camera slots camera1..3; the dataset says left/right/wrist.
# A wrong map doesn't crash anything: the robot just flails. Keep this identical in the policy wrapper.
RENAME = {
    "observation.images.left": "observation.images.camera1",
    "observation.images.right": "observation.images.camera2",
    "observation.images.wrist": "observation.images.camera3",
}

# What the model really learns from (from the dataset's meta/info.json). Fine-tuning from smolvla_base saves
# the BASE model's labels (6-number state) into each checkpoint; _fix_features rewrites them to these.
FEATURES_IN = {
    "observation.state": {"type": "STATE", "shape": [7]},
    "observation.images.camera1": {"type": "VISUAL", "shape": [3, 360, 640]},
    "observation.images.camera2": {"type": "VISUAL", "shape": [3, 360, 640]},
    "observation.images.camera3": {"type": "VISUAL", "shape": [3, 360, 640]},
}
FEATURES_OUT = {"action": {"type": "ACTION", "shape": [7]}}


def _split_spec(spec: str) -> tuple[str, str | None]:
    repo_id, separator, revision = spec.strip().partition("@")
    if not repo_id:
        raise ValueError("dataset spec must be repo_id[@revision]")
    revision = revision.strip() if separator else ""
    return repo_id, revision or None


@app.function(volumes={VOL_PATH: volume}, secrets=[hf_secret], timeout=20 * 60, cpu=2.0, memory=8192)
def inspect_data(dataset: str):
    """No GPU. Loads the dataset the way training will and prints what the model will see."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    repo_id, revision = _split_spec(dataset)
    ds = LeRobotDataset(repo_id, revision=revision)
    print(f"episodes={ds.num_episodes} frames={ds.num_frames} fps={ds.fps}")
    for k, v in ds.features.items():
        print(f"  {k}: {v.get('dtype')} {v.get('shape')}")
    s = ds[0]
    print("task:", s["task"])
    for k, v in s.items():
        if hasattr(v, "shape"):
            print(f"  sample {k}: {tuple(v.shape)}")
    volume.commit()


def _mix_root(name: str) -> str:
    return f"{VOL_PATH}/datasets/{name}"


def _dataset_args(dataset: str, mix: str) -> list[str]:
    """Build LeRobot dataset arguments from one Hub dataset or a Volume-merged mix."""
    if bool(dataset) == bool(mix):
        raise ValueError("pass --dataset <repo_id[@revision]> (HF Hub) or --mix <name> (merged on the Volume)")
    if not mix:
        repo_id, revision = _split_spec(dataset)
        args = [f"--dataset.repo_id={repo_id}"]
        if revision:
            args.append(f"--dataset.revision={revision}")
        return args
    root = _mix_root(mix)
    if not Path(root, "meta", "info.json").is_file():
        raise FileNotFoundError(f"no merged dataset at {root}: run merge_data --name {mix} first")
    print(f"Training on merged dataset {root}", flush=True)
    return [f"--dataset.repo_id=digital-twins-rc/{mix}", f"--dataset.root={root}"]


@app.function(volumes={VOL_PATH: volume}, secrets=[hf_secret], timeout=2 * 60 * 60, cpu=8.0, memory=32768)
def merge_data(name: str, sources: str, push: bool = False):
    """Merge LeRobot datasets into ONE (this LeRobot version can't train on several at once).

    sources: comma-separated "repo_id@revision" (revision optional), e.g.
        "w3joe/reality-check-dataset@v3.0,digital-twins-rc/rc-sim-demos-tray-v2@v3.0"
    The result goes on the Volume under datasets/<name> (train with --mix <name>). With --push it is also
    uploaded as a PRIVATE dataset digital-twins-rc/<name>, so the team can inspect it.
    """
    import shutil

    from lerobot.datasets.dataset_tools import merge_datasets
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    datasets = []
    for src in [x.strip() for x in sources.split(",") if x.strip()]:
        repo_id, revision = _split_spec(src)
        ds = LeRobotDataset(repo_id, revision=revision)
        print(f"  {src}: {ds.num_episodes} episodes, {ds.num_frames} frames, fps {ds.fps}", flush=True)
        datasets.append(ds)
    ref = datasets[0].meta
    for ds in datasets[1:]:
        if ds.fps != ref.fps or ds.meta.robot_type != ref.robot_type:
            raise ValueError(f"{ds.repo_id}: fps/robot_type differ from {ref.repo_id}")
        a = {k: (v["dtype"], tuple(v["shape"])) for k, v in ds.meta.features.items()}
        b = {k: (v["dtype"], tuple(v["shape"])) for k, v in ref.features.items()}
        if a != b:
            raise ValueError(f"{ds.repo_id}: features differ: {set(a.items()) ^ set(b.items())}")

    out = Path(_mix_root(name))
    if out.exists():
        shutil.rmtree(out)
    merged = merge_datasets(datasets, output_repo_id=f"digital-twins-rc/{name}", output_dir=out)
    print(f"Merged {name}: {merged.meta.total_episodes} episodes, {merged.meta.total_frames} frames, "
          f"{merged.meta.total_tasks} instructions -> {out}", flush=True)
    volume.commit()

    check = LeRobotDataset(f"digital-twins-rc/{name}", root=out)  # reload from disk, decode one frame
    sample = check[check.num_frames // 2]
    print("reload ok; sample:", {k: tuple(v.shape) for k, v in sample.items() if hasattr(v, "shape")}, "|", sample["task"])
    if push:
        check.push_to_hub(private=True)
        print(f"Pushed (private): https://huggingface.co/datasets/digital-twins-rc/{name}")


@app.function(
    gpu=GPU, cpu=float(os.environ.get("RC_CPU", "8")), memory=int(os.environ.get("RC_MEM", "32768")),
    volumes={VOL_PATH: volume}, secrets=[hf_secret], timeout=6 * 60 * 60,
)
def train(
    tag: str,
    steps: int = 6000,
    batch_size: int = 32,
    save_freq: int = 1000,
    log_freq: int = 50,
    warmup_steps: int = 200,
    augment: bool = True,
    init_from: str = "",          # tag of an earlier run: start from its last checkpoint instead of smolvla_base
    dataset: str = "",            # Hugging Face Hub dataset: repo_id[@revision]
    mix: str = "",                # name given to merge_data (e.g. rc-mix-v1): train on that merged dataset instead
    exclude: str = "",            # episodes to leave out, 0-based episode_index as on the HF visualizer, e.g. "33,42,66"
    workers: int = 6,             # video-decoding workers; raise with RC_CPU (e.g. RC_CPU=16 -> --workers 12) when data_s ~ updt_s
):
    dataset_args = _dataset_args(dataset, mix)
    out_dir = f"{VOL_PATH}/train/{tag}"
    start = "lerobot/smolvla_base"
    if init_from:
        start = f"{VOL_PATH}/train/{init_from}/checkpoints/last/pretrained_model"
        if not Path(start, "config.json").is_file():
            raise FileNotFoundError(f"no checkpoint at {start}")
    print(f"Starting weights: {start}", flush=True)
    cmd = [
        "lerobot-train",
        f"--policy.path={start}",
        "--policy.push_to_hub=false",
        "--policy.device=cuda",
        *dataset_args,
        "--dataset.video_backend=torchcodec",
        *([f"--dataset.exclude_episodes=[{','.join(str(int(x)) for x in exclude.split(','))}]"] if exclude else []),
        # Colour/brightness/crop jitter: the data is real camera footage but judging renders in sim,
        # so anything that stops the model memorising exact pixels helps.
        f"--dataset.image_transforms.enable={'true' if augment else 'false'}",
        f"--rename_map={json.dumps(RENAME)}",
        f"--steps={steps}",
        f"--batch_size={batch_size}",
        f"--save_freq={save_freq}",
        f"--log_freq={log_freq}",
        f"--policy.scheduler_warmup_steps={warmup_steps}",
        f"--policy.scheduler_decay_steps={steps}",   # the default (30k) never decays on a short run
        f"--num_workers={workers}",
        "--seed=1000",
        f"--output_dir={out_dir}",
        f"--job_name={tag}",
    ]
    print("Running:\n  " + " \\\n    ".join(cmd), flush=True)
    try:
        subprocess.run(cmd, check=True)
    finally:
        volume.commit()   # keep whatever checkpoints exist, even if the run fails
    _fix_all_checkpoints(out_dir)


def _fix_features(model_dir: Path) -> None:
    cfg_path = model_dir / "config.json"
    cfg = json.loads(cfg_path.read_text())
    print(f"  before: input={ {k: v['shape'] for k, v in cfg.get('input_features', {}).items()} } "
          f"output={ {k: v['shape'] for k, v in cfg.get('output_features', {}).items()} }")
    cfg["input_features"] = FEATURES_IN
    cfg["output_features"] = FEATURES_OUT
    cfg_path.write_text(json.dumps(cfg, indent=4))

    pre_path = model_dir / "policy_preprocessor.json"
    if pre_path.exists():
        pre = json.loads(pre_path.read_text())
        for step in pre.get("steps", []):
            if step.get("config", {}).get("features") is not None:
                step["config"]["features"] = {**FEATURES_IN, **FEATURES_OUT}
        pre_path.write_text(json.dumps(pre, indent=4))


def _fix_all_checkpoints(train_dir: str) -> None:
    ckpts = sorted(Path(train_dir, "checkpoints").glob("*/pretrained_model"))
    for model_dir in ckpts:
        _fix_features(model_dir)
        print(f"Fixed feature labels in {model_dir}")
    print(f"Checkpoints: {[p.parent.name for p in ckpts]}")
    volume.commit()


@app.function(volumes={VOL_PATH: volume}, timeout=10 * 60)
def fix_checkpoints(tag: str):
    _fix_all_checkpoints(f"{VOL_PATH}/train/{tag}")
