# digital-twins

Our team's entry for **Reality Check** (AI Engine robotics hackathon, London, 28–29 Nov 2026): a policy that drives a
UR12e + Robotiq 2F-140 arm in the organisers' MuJoCo sim from 3 cameras + an instruction, then the real arm if we make
the top 3. **Submissions close Sun 29 Nov 12:30.**

**Where we are, the plan and who's doing what: [`STATUS.md`](STATUS.md).**

Start with [`docs/`](docs/): the rules and scoring, the policy API, the model/data plan and the lessons so far.
The official contestant pack (rules, sim engine, practice tool) is https://github.com/lucasucal/reality-check-contestants.
The organisers' zip of it may be newer.

## What's here
| Path | What it is |
|---|---|
| `manifest.json` | The entry point the judging image loads: `policy.rc_smolvla:RCSmolVLA` |
| `policy/rc_smolvla.py` | Our policy: SmolVLA fine-tuned on the organisers' dataset. It predicts absolute joint angles, converts them into joint deltas (≤ 0.05 rad), and returns 10-action chunks |
| `policy/example.py` | The organisers' tiny example policy, kept for reference |
| `rc_sdk/` | The organisers' SDK. It serves `/healthz`, `/readyz`, `/act` around the class (judging uses the image's own copy) |
| `scripts/pre_submit.py` | Runs the organisers' static checks and offline `scripts/selftest.py` |
| `training/scripts/modal_train.py` | Fine-tunes `lerobot/smolvla_base` on `w3joe/reality-check-dataset` (90 real-arm episodes) on Modal, with LeRobot 0.7.0 = the judging image's version |
| `training/scripts/modal_eval.py` | `evaluate`: their sim + our policy (offline) + their runner on one Modal GPU, with scores and videos. `upload`: the selftest, then a public Hugging Face upload |
| `STATUS.md` | Where we are, the plan, who's doing what |
| `docs/` | The team briefing (also written to be handed to coding agents such as Devin) |

## Status
See [`STATUS.md`](STATUS.md): results so far, what's training, the plan, and what Devin is doing.

## IK approach (branch `salvina/ik-perception`)
A second policy, `policy.ik_policy:IKPolicy`: classical perception finds the parts, a small grasp corrector trained
**only on the cleaned real demos** adjusts the grasp, and numpy IK plans the motion (tray, nut → pocket, M16 → hole).
Handover, results and open problems: [`docs/06-ik-handover.md`](docs/06-ik-handover.md).

| Path | What it is |
|---|---|
| `policy/ik_policy.py` | The policy: perception → corrector → IK pick-and-place plans |
| `policy/perception.py` | Part + fixture detection from the 3 cameras (numpy + OpenCV), works on sim and real frames |
| `policy/kinematics.py` | UR12e + 2F-140 FK/IK, wrist-camera pose, TCP speed cap, clearance checks |
| `policy/corrector.py` | Loads `/weights/ik/corrector.json`; identity when it is missing |
| `sim_tools/` | Dev-only: real-demo labels, real-image gate, corrector training, sim evaluation (`run_ik.py`) |

`sim_tools/` reads the contestant pack from `RC_PACK` (default `../contestant-pack`) and keeps its data in `RC_WORK`
(default `~/rc-work`).

## Train
```sh
pip install modal && modal setup                          # once
modal secret create huggingface HF_TOKEN=...              # once; a read token is enough for training
cd training/scripts
modal run modal_train.py::inspect_data                    # no GPU: prints the dataset's features
modal run modal_train.py::train --tag smoke --steps 20 --save-freq 20
modal run --detach modal_train.py::train --tag rc-smolvla-v1 --steps 6000
```

## Submitting
The judged repo must be **public**, Python only, with `manifest.json` at the root (see `docs/02-policy-contract.md`).
This repo is private, so either make it public at submit time, or push the submitted commit to a fresh public repo:
`git push <public-remote> HEAD:main`. The weights go in a **public, ungated** Hugging Face model repo, never in git.

1. Pin the policy commit and HF revision. Download the exact model revision into a local directory outside this repo.
   Keep the `policy/` and `smolvlm2/` safetensors and processor/tokenizer files, but omit unused `smolvlm2/onnx/`
   exports. If already present on HF, delete the ONNX files in the **next** model revision; excluding them from a
   local download or upload alone doesn't clean the remote snapshot. The judged policy does not use ONNX Runtime.
2. Run `python3 scripts/pre_submit.py --pack /path/to/current/contestant-pack --weights /path/to/snapshot`.
   Require `ALL PASS` from the offline load and sample `/act` check. Without `--weights`, this is a contract-only check.
3. Use the current contestant pack's practice tool on both public tasks and reserved seeds (see
   [the policy contract](docs/02-policy-contract.md#testing-locally-before-a-human-submits)). Keep the `/act` budget
   under **60 s** per repetition. `RC_ACTIONS_PER_CALL` controls chunk size for local eval (default **10**, valid range
   1–16); smaller chunks can react sooner but call inference more often. Don't assume the judge sets custom variables.

**Run #40** loaded the stage-2 checkpoint and completed all eight public repetitions at 1,200 steps with no
credited progress. The Modal/Hub warnings came from training scripts, and the weight snapshot's ONNX files were
unused. Fixing those warnings is submission hygiene, not a score improvement. First compare stage 2 and the
current-engine sim-trained checkpoint on the same seeds, recording correct-part pickups, completed placements,
clamp/held-step counts, and cumulative inference time. Joint deltas now rebase on measured joints at each chunk
boundary; compare this with the original wrapper separately, because measured joints can lag commanded targets.
