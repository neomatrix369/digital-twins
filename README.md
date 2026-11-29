# digital-twins

Our team's entry for **Reality Check** (AI Engine robotics hackathon, London, 28–29 Nov 2026): a policy that drives a
UR12e + Robotiq 2F-140 arm in the organisers' MuJoCo sim from 3 cameras + an instruction, then the real arm if we make
the top 3. **Submissions close Sun 29 Nov 13:00.**

**Where we are, the plan and who's doing what: [`STATUS.md`](STATUS.md).**

**How the submitted policy works: [Architecture diagrams](docs/architecture.md).**

Start with [`docs/`](docs/): the rules and scoring, the policy API, the model/data plan and the lessons so far.
The official contestant pack (rules, sim engine, practice tool) is https://github.com/lucasucal/reality-check-contestants.
The organisers' zip of it may be newer.

## What's here
| Path | What it is |
|---|---|
| `manifest.json` | The entry point the evaluation runtime loads: `policy.scripted.policy:ScriptedTray` |
| `policy/scripted/` | The submitted policy: camera-based perception, goal planning, and scripted robot skills |
| `policy/rc_smolvla.py` | Older experimental track: SmolVLA fine-tuned on the organisers' dataset |
| `policy/example.py` | The organisers' tiny example policy, kept for reference |
| `rc_sdk/` | The organisers' SDK. It serves `/healthz`, `/readyz`, `/act` around the class (the runtime image provides its own copy) |
| `scripts/pre_submit.py` | Runs the organisers' static checks and offline `scripts/selftest.py` |
| `training/scripts/modal_train.py` | Fine-tunes `lerobot/smolvla_base` on the dataset named by `--dataset` (HF Hub) or `--mix` (merged on the Modal Volume), with LeRobot 0.7.0 to match the evaluation runtime |
| `training/scripts/modal_eval.py` | `evaluate`: their sim + our policy (offline) + their runner on one Modal GPU, with scores and videos. `upload`: the selftest, then a public Hugging Face upload |
| `STATUS.md` | Where we are, the plan, who's doing what |
| `docs/` | The team briefing (also written to be handed to coding agents such as Devin) |

## Run it
You need Python 3.12 and [uv](https://docs.astral.sh/uv/). The policy runs on CPU with the rule-based planner; Qwen3-VL-8B
is used only if its weights and an NVIDIA GPU are available.

```sh
git clone https://github.com/neomatrix369/digital-twins && cd digital-twins
git clone https://github.com/lucasucal/reality-check-contestants ../contestant-pack     # the organisers' simulator

# run two public episodes in the simulator (macOS: MUJOCO_GL=cgl, Linux: MUJOCO_GL=egl)
MUJOCO_GL=cgl uv run --no-project --python 3.12 --with numpy --with pillow --with scipy --with opencv-python-headless \
  --with mujoco==4.0.1 python training/scripts/scripted_eval.py --tasks public --seeds 0 --engine-dir ../contestant-pack/engine --out /tmp/rc-run
```

Add `--tasks suite --seeds 0-7` for our practice tasks. The model weights are at
[digital-twins-rc/scripted](https://huggingface.co/digital-twins-rc/scripted), revision `bf7484353490a134b9880838c606f4a98070e3ea`
(`hf download digital-twins-rc/scripted --revision bf7484353490a134b9880838c606f4a98070e3ea --local-dir weights`, then set
`RC_WEIGHTS_DIR=$PWD/weights`). The evaluation runtime reads the entry point from `manifest.json`.

## Status
See [`STATUS.md`](STATUS.md): results so far, what's training, the plan, and what Devin is doing.

## Train
```sh
pip install modal && modal setup                          # once
modal secret create huggingface HF_TOKEN=...              # once; a read token is enough for training
cd training/scripts
modal run modal_train.py::inspect_data --dataset digital-twins-rc/rc-real-002-clean-tray@main  # no GPU: prints the dataset's features
modal run modal_train.py::train --dataset digital-twins-rc/rc-real-002-clean-tray@main --tag smoke --steps 20 --save-freq 20
modal run --detach modal_train.py::train --dataset digital-twins-rc/rc-real-002-clean-tray@main --tag rc-smolvla-v1 --steps 6000
```

## Submitting
The submission repo must be **public**, Python only, with `manifest.json` at the root (see `docs/02-policy-contract.md`).
The weights go in a **public, ungated** Hugging Face model repo, never in git.

1. Pin the policy commit and the full HF commit SHA, not `main` or a timestamp alone.
   See [publishing weights](docs/04-work-packages.md#e-packaging-the-weights-for-weights) for tags and provenance.
   Download the exact model revision into a local directory outside this repo.
   Keep the `policy/` and `smolvlm2/` safetensors and processor/tokenizer files, but omit unused `smolvlm2/onnx/`
   exports. If already present on HF, delete the ONNX files in the **next** model revision; excluding them from a
   local download or upload alone doesn't clean the remote snapshot. The submitted policy does not use ONNX Runtime.
2. Verify the practice pack's `PUBLISHED_FROM` is `a4979fcf6edbb147c6e76ac9f7c1f22112e00589`, then run
   `python3 scripts/pre_submit.py --pack /path/to/reality-check-practice --weights /path/to/snapshot`.
   Require `ALL PASS` from the offline load and sample `/act` check. Without `--weights`, this is a contract-only check.
3. Use the current contestant pack's practice tool on both public tasks and reserved seeds (see
   [the policy contract](docs/02-policy-contract.md#testing-locally-before-a-human-submits)). Keep the `/act` budget
   under **60 s** per repetition. `RC_ACTIONS_PER_CALL` controls chunk size for local eval (default **10**, valid range
   1–16); the safety guard holds the rest of a blocked chunk rather than requesting an early inference.
   The policy also stops starting inference when another call would exceed its estimated 60 s budget.
   Don't assume the evaluation runtime sets custom variables.

**Run #40** loaded the stage-2 checkpoint and completed all eight public repetitions at 1,200 steps with no
credited progress. The Modal/Hub warnings came from training scripts, and the weight snapshot's ONNX files were
unused. Fixing those warnings is submission hygiene, not a score improvement. First compare stage 2 and the
current-engine sim-trained checkpoint on the same seeds, recording correct-part pickups, completed placements,
clamp/held-step counts, and cumulative inference time. Joint deltas now rebase on measured joints at each chunk
boundary; compare this with the original wrapper separately, because measured joints can lag commanded targets.
