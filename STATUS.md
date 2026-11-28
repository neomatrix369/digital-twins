# Status (Sat 28 Nov, 14:45)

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

## Results so far
Each test = the 2 public tasks × 4 seeds = **8 attempts** of 60 s each, in the organisers' sim.

| Model | Training | Sim test | What the arm does |
|---|---|---|---|
| stage 1 | 1,500 steps on the real data (H100, 10 min) | 0 / 8 attempts | Moves toward the fixture, ignores where the parts are |
| stage 2 | +3,000 steps on top of stage 1 (20 min) | 0 / 8 attempts | Same; bumps the fixture less (155 N vs 190 N) |

Timing is fine: ~0.2 s per call, ~23 s of the 60 s `/act` budget per attempt.

## Who's doing what
| Who | On |
|---|---|
| **Emilija** (+ Claude) | Training, sim testing, Hugging Face upload, submissions. Next: stage 3 = real + sim data, as soon as the sim data exists |
| **Devin** | A scripted demo generator in the organisers' sim, in the **same format** as the organisers' data. First set `digital-twins-rc/rc-sim-demos-tray`: 33 episodes, 87% success, but built on the **older GitHub engine** (wrist view rotated 157.5°), so **don't train on it**. Regenerating with the newest pack → `digital-twins-rc/rc-sim-demos-tray-v2` |
| **Teammate** | Researching the optimal policy file; trying approach 2 (from the Digital Twins channel); finding the minimal set of resources to generate the dataset. **Please sync with Devin's sim-data work so we don't build it twice** |

## Next
1. Devin's tray **v2** → **stage 3** (real + sim) → sim test. Ready and tested (merge → train on the merged set):
   `modal run training/modal_train.py::merge_data --name rc-mix-v1 --sources "w3joe/reality-check-dataset@v3.0,digital-twins-rc/rc-sim-demos-tray-v2@v3.0"`
   then `modal run --detach training/modal_train.py::train --tag stage3 --steps 3000 --init-from stage2 --mix rc-mix-v1`
2. **Submit the first model that scores points.** (The pipeline test, run #40, is in.)
3. Then repeat every hour: more/varied sim data → train → test → submit if better.

## Where things are
- **Code:** `policy/rc_smolvla.py` (the policy), `training/modal_train.py` (training), `training/modal_eval.py` (sim test + upload)
- **Weights:** Emilija's Modal volume `reality-check` (`train/<run>/checkpoints/`). Submitted ones go to the HF org
  [digital-twins-rc](https://huggingface.co/digital-twins-rc) as `digital-twins-rc/smolvla` (public, as the rules require)
- **Rules, scoring, API, plan:** [`docs/`](docs/). Start with `docs/00-START-HERE.md` (written so coding agents can use it too)
- **Key rules:**
  - hidden tasks = 75% of the sim score
  - the real-arm final (top 3) runs only the 2 public tasks
  - 1 submission per hour, and failed runs still count
  - submissions close **Sun 12:30**
