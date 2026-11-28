# Status (Sat 28 Nov, 17:10)

**In short:** the pipeline works end to end:
1. the organisers' data trains on Modal
2. our policy runs offline in their sim
3. their runner scores it

But the model scores **0** so far, because it learned only from **real** camera footage and judging uses **sim** images.
The fix is **sim-generated training data**, which Devin is building now.

**Submissions:** run **#40** = stage 2 as a pipeline test. **Scored 0.00** (expected), and the **pipeline works in the judging image**:
- all 24 attempts ran and ended normally
- model load 2.1 s; `/act` p50 118 ms, p95 131 ms; peak memory 8.5 GiB

Next submission possible from ~15:05.

## 🏁 Leaderboard: run #103 scored **6.88** (clean1)
Submitted 16:49, scored 17:01. Repo `f2ed606`, model `digital-twins-rc/smolvla` @ `d4625af` (clean1).
- `bolt_to_tray` **55.08**: **2 of 4 successes** (96 and 115 steps, precision 100%, 111.44 and 108.83 pts), 1 miss,
  1 protective stop at step 72.
- `bolt_and_nut_to_fixture` 0: 3 of 4 ended in protective stops (the arm grabs at the decoy / presses the fixture).
- Hidden tasks 0 (all ended normally). `/act` p50 113 ms, peak memory 8.5 GiB.
- Next: fixture-task sim demos (with the decoy present) and the safe new-engine tray data (`rc-sim-004-tray`+).

## Latest results: real-only vs real + sim (new engine, protective stops ON; 2 public tasks x 4 seeds)
| | **clean-real** (base + 82 clean real) | **clean-mix** (base + clean real + 258 sim) | **clean1** (chain + clean real + 258 sim) |
|---|---|---|---|
| Points (public mean) | 0 | 0 | **13.74** (tray 27.48: one **success**, 5.4 s, precision 100%, 109.87 pts) |
| Closest gripper to target, tray | 19–45 cm | 5–19 cm | **0.5–18 cm** |
| Parts touched / moved | never / 0 | once / ~1 cm | 3 of 4 tray attempts; one bolt carried 49 cm into the tray |
| Protective stops | 0 | 5 (all flange speed 0.62–0.80 m/s) | 3 (flange speed) |

**Reading:** real-only data never brings the arm within 19 cm of a part (it reaches for where parts were in the real
recordings). The sim data is what makes it reach, grasp and score. What costs points now is **protective stops**: the arm
presses into the fixture (600–950 N), contact holds it back while the command keeps moving, then it snaps past 0.6 m/s.
**Fix in progress:** the policy tracks its commanded target and keeps it within ~3 cm of the real arm (gap guard) +
flange speed cap 0.45 m/s + safety-box guard (`policy/safety.py`). Re-testing clean1 with it now.

## Results so far
Each test = the 2 public tasks × 4 seeds = **8 attempts** of 60 s each, in the organisers' sim.

| Model | Training | Sim test | What the arm does |
|---|---|---|---|
| stage 1 | 1,500 steps on the real data (H100, 10 min) | 0 / 8 attempts | Moves toward the fixture, ignores where the parts are |
| stage 2 | +3,000 steps on top of stage 1 (20 min) | 0 / 8 attempts | Same; bumps the fixture less (155 N vs 190 N) |
| stage 3a | +1,500 steps from stage 2 on **sim tray v2 only** (10 min) | 0 / 4 tray attempts | **Now goes to the actual part within 2 s** (2–11 cm sideways, was 24–44 cm) and tries to grasp, but misses; then presses into the tray/fixture (204–342 N) |
| **clean1** | from stage 3a; **82 clean real** episodes (8 bad ones removed: 33, 42, 46, 48, 51, 56, 66, 88, 0-based) **+ 258 sim tray** (`rc-sim-002-tray`, `rc-sim-003-tray`); B200 | training → sim test | A/B: real + sim |
| **clean-real** | from the SmolVLA base; the **same 82 clean real** episodes, **no sim**; B200 | training → sim test | A/B: real only |
| **clean-mix** | from the SmolVLA base; **82 clean real + 258 sim tray** (same data as clean1, clean lineage); B200 | training → sim test | A/B: real + sim |

Timing is fine: ~0.2 s per call, ~23 s of the 60 s `/act` budget per attempt.

## Training data (which dataset is current)
All in the HF org [digital-twins-rc](https://huggingface.co/organizations/digital-twins-rc) (private) unless noted.
| Dataset | What | Status | Used by |
|---|---|---|---|
| `w3joe/reality-check-dataset@v3.0` (public, organisers) | 90 real-arm demos, 3 tasks. **Exclude 33, 42, 46, 48, 51, 56, 66, 88** (0-based; failures found by review, though labelled successes) | ✅ current (cleaned) | stage 1, 2 (uncleaned); clean1, clean-real (cleaned) |
| `rc-sim-002-tray` (was `rc-sim-demos-tray-v2`) | 50 sim tray demos (20 bolt, 30 washer), **new engine** f864e36, all 4 rooms | ✅ current | stage 3a, clean1 |
| `rc-sim-003-tray` | 208 sim tray demos (seeds 60–299), new engine | ✅ current | clean1 |
| `rc-sim-001-tray-DEPRECATED-old-engine` | 33 sim tray demos on the **old** engine (wrist view rotated 157.5°) | ❌ **deprecated, don't train on it** | (none) |
| *next from Devin* | bigger tray set (seeds 60–299), then parts spread across the table + fixture task | in progress | stage 3+ |

**Why stage 1–2 scored 0** (short version): the model learned *where* parts were in the real recordings (in front of and left of
the fixture), but the sim places them on the other side, so the arm reaches for an empty spot and closes on air. The sim
data fixes that: in stage 3a (sim tray data only) the arm goes straight to the real part. Next gaps: precise grasp, recovery, and pushing into the fixture.

## Who's doing what
| Who | On |
|---|---|
| **Emilija** (+ Claude) | Training, sim testing, Hugging Face upload, submissions. Next: stage 3 = real + sim data, as soon as the sim data exists |
| **Devin** | A scripted demo generator in the organisers' sim, in the **same format** as the organisers' data. First set `digital-twins-rc/rc-sim-demos-tray`: 33 episodes, 87% success, but built on the **older GitHub engine** (wrist view rotated 157.5°), so **don't train on it**. Regenerating with the newest pack → `digital-twins-rc/rc-sim-demos-tray-v2` |
| **Salvina** (+ Devin) | A second policy, `policy.ik_policy:IKPolicy` (branch `salvina/ik-perception`): perception + a grasp corrector learned **only from the 82 cleaned real demos** + numpy IK. With true part positions in sim: tray **16/16**, nut → pocket **10/11** flat nuts, M16 → hole **0/6** (blocked by fixture clearance). With camera perception: **0/32** placements on seeds 0–7 (with or without the corrector), so **not submitted**; the real-image perception rework regressed sim ranking. Handover: [`docs/06-ik-handover.md`](docs/06-ik-handover.md) |

## Next
1. Devin's tray **v2** → **stage 3** (real + sim) → sim test. Ready and tested (merge → train on the merged set):
   `modal run training/scripts/modal_train.py::merge_data --name rc-mix-v1 --sources "w3joe/reality-check-dataset@v3.0,digital-twins-rc/rc-sim-demos-tray-v2@v3.0"`
   then `modal run --detach training/scripts/modal_train.py::train --tag stage3 --steps 3000 --init-from stage2 --mix rc-mix-v1`
2. **Submit the first model that scores points.** (The pipeline test, run #40, is in.)
3. Then repeat every hour: more/varied sim data → train → test → submit if better.

## Where things are
- **Code:** `policy/rc_smolvla.py` (the policy), `training/scripts/modal_train.py` (training), `training/scripts/modal_eval.py` (sim test + upload)
- **Weights:** Emilija's Modal volume `reality-check` (`train/<run>/checkpoints/`). Submitted ones go to the HF org
  [digital-twins-rc](https://huggingface.co/digital-twins-rc) as `digital-twins-rc/smolvla` (public, as the rules require)
- **Rules, scoring, API, plan:** [`docs/`](docs/). Start with `docs/00-START-HERE.md` (written so coding agents can use it too)
- **Key rules:**
  - hidden tasks = 75% of the sim score
  - the real-arm final (top 3) runs only the 2 public tasks
  - 1 submission per hour, and failed runs still count
  - submissions close **Sun 12:30**
