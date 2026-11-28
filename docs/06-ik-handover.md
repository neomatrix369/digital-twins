# IK + perception policy: handover

Branch `salvina/ik-perception` (submission variant: `salvina/ik-submit`, which only switches `manifest.json`).
Policy class: `policy.ik_policy:IKPolicy`. Weights: Hugging Face `digital-twins-rc/ik-perception` (`ik/corrector.json`).

## Rules the owner set (keep them)
1. **Learning uses only real data**: the organisers' real demos (`w3joe/reality-check-dataset@v3.0`), cleaned.
2. **Sim is for evaluation only.** No sim data for training or tuning learned values.
3. Values learned from or measured on the real demos (grasp corrections, release offsets/heights, tilts, approach
   heights, gripper openings) are **not re-fit to sim results**. Fixing mechanical bugs found in sim (collisions, IK
   branches, frames, sequencing, timing) is fine. If a real-demo value is what fails in sim, report it.

## Architecture
`act()` at step 0: `perception.detect_scene` (3 cameras, nominal cell.json cameras, wrist pose from FK) → pick the
skill from the instruction (tray / nut → `hex_m30` 51 mm pocket / M16 → `bore_m16` 20 mm hole;
`bolt_and_nut_to_fixture` = nut then bolt) → `corrector.rank` picks the part, `corrector.grasp` corrects the grasp,
`corrector.place` offsets the seat → `PickPlan` turns it into joint waypoints with `kinematics.ik` (DLS, seeded at the
current joints, arm-vs-table and pad-vs-fixture clearance) → `action_chunk`s of ≤ 16 steps, ≤ 0.05 rad each and
tool0 speed ≤ 0.35 m/s. Unknown tasks or no matching part: hold (tested in `sim_tools/test_ik_policy.py`).

Safety gotcha: the sim's protective stop at **0.6 m/s tool0 speed is always on** (also in judging). Plain 0.05 rad
steps trip it; `kinematics.waypoints` caps commanded tool speed for that reason.

## Rebuild from scratch
Set `RC_PACK` (contestant pack root, default `../contestant-pack`) and `RC_WORK` (data dir, default `~/rc-work`).
Python 3.12 venv with `lerobot[smolvla,dataset]==0.7.0` and `opencv-python==4.13.*` (the judged image's versions);
the engine's own venv (`cd $RC_PACK/engine && uv sync`, `MUJOCO_GL=egl`) for `run_ik.py`, `capture.py`, `check_fk.py`.

```sh
hf download w3joe/reality-check-dataset --repo-type dataset --revision v3.0 --local-dir $RC_WORK/datasets/reality-check-dataset
python sim_tools/demo_labels.py      # grasp/release labels from FK of the real joints; prints the sanity gates
python sim_tools/real_gate.py --split holdout   # perception on real step-0 frames (top-3 + chance gate)
python sim_tools/train_corrector.py  # -> $RC_WORK/weights-ik/ik/corrector.json, prints leave-one-out tables
MUJOCO_GL=egl $RC_PACK/engine/.venv/bin/python sim_tools/run_ik.py --task bolt_to_tray --seeds 0-15 --oracle
PYTHONPATH=rc_sdk:. python -m unittest sim_tools.test_ik_policy sim_tools.test_corrector sim_tools.test_run_ik
```
Excluded real episodes (0-based `episode_index`, as on the HF viewer): 33, 42 (nut pick fail), 46, 48, 51, 56, 88
(hole fail), 66 (pick fail). Defined in `sim_tools/demo_labels.py`.

## Results (28–29 Nov)
- **Real-demo labels:** releases land 1.2–1.5 cm from the nominal seats; tray/nut grasps are top-down, bolt-into-hole
  grasps are tilted ~43°, released at ~37°.
- **Perception on real frames** (held-out episodes, part in top-3 by score): tray 83%, nut 91%, bolt-hole 37.5% (fails).
  Sim check: target found 32/32, 15.8 mm median error.
- **Corrector (leave-one-episode-out, real):** tray grasp height error 28.6 → 8.7 mm, angle 65° → 19°; nut height
  35.8 → 3.2 mm, angle 56° → 14°; tray ranker 60.9% → 69.6%. Bolt-hole: demo means only (no M16 demos).
- **Sim, true part positions:** `bolt_to_tray` 16/16; nut → pocket 10/11 flat nuts (to ~1.5 mm); M16 → hole 0/6.
- **Sim, camera perception (29 Nov, seeds 0–7, both tasks): 0/32 placements.** Without the corrector: tray mean
  0.97, fixture mean 0.24 (nut plans fail IK/clearance at `lower` on 5/8). With the corrector: tray 0.00 (the arm
  moves but grasps nothing on 7/8: the real-trained ranker/corrector does not transfer to sim detections), fixture
  0.27. Before the real-image perception rework the tray-only run was 5/16, so that rework regressed sim ranking
  (its sim check only measured position matching). Not a submission candidate yet.

## Open problems (next steps, roughly in value order)
1. **Camera-perception gap (blocking).** True positions place 16/16 tray, cameras 0/8. Compare
   `policy/perception.py` as of `6a60e68` (sim-tuned) and now the real-image rework on sim ranking (target in top-1/top-3),
   and check the corrector's grasp offsets on sim detections. Remember the owner's rule: no tuning on sim data.
2. **M16 → hole: 0/6.** At the demos' 43° tilt every approach to a leaning M16 is rejected by the pad-vs-fixture check
   (−1 to −12 mm). Lying M16s (10/16 seeds) and nuts standing on an edge (5/16) are not attempted.
3. **Decoy safety:** the M24 bolt in any hole zeroes the episode. The bolt is placed only with a clear size gap
   (smaller ≤ 0.8 × larger); measure how often the selection is wrong in perception mode.
4. **Nut seed 0** lands tilted (14° vs 10° tolerance).
5. **Peak forces** up to ~620 N (not enforced in judging today; matters for the real-arm final).
6. **Hidden tasks** (75% of the score): routing is keyword-based to three seats; other parts/seats hold.
