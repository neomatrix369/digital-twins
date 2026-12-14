# Bolt Logic

When should a robot second-guess its own plan?

When our rules drew a blank or disagreed with the goal photo, we asked Qwen for a second look. It recovered **14 more correct plans** on 198 simulated scenes.

**138/198 → 152/198** · 69.7% → 76.8% · +7.1 percentage points

Higher is better. We measured which part goes where, before the arm moves. On a later 234-scene test, stronger rules and the hybrid tied at **224/234**.

[Compare plans](#compare) · [Run #407 policy](https://github.com/neomatrix369/digital-twins/tree/c7a37315917e44b3728a2e7d713f9802dee35a99) · [Reproduce](#reproduce)

## The score that hid a setback

**79.40 points** was our best recorded simulation score at AI Engine’s Reality Check. The most useful number on the way there was 25.

At first we could submit once an hour. The organisers halved that interval for the final stretch. On Sunday, run #336 lifted our total from 60.60 to 67.68. We had improved grasp recovery and insertion. But one of the four hidden tasks had fallen from about 86 points to 25. Looking only at the total, we would have kept the regression.

We brought back the earlier skill for standing a bolt on its head and kept the other fixes. On #353 that task returned to about 86 and our total reached 79.11. The score pattern guided our choice. The organisers kept the actual task private.

### How the hidden scores came together

At #310, the best scores across the four hidden tasks were spread over three runs. H1 set its early high at #179, H3 and H4 at #193, and H2 at #310. H4 held at 75.62 through #275. At #310, H2 gained 82.97 points while H3 and H4 lost 18.96 and 15.93.

<!-- trends -->

By #407, we matched or beat every earlier high except H3. It finished at **79.66**, just **0.72** below #193. Even recovering that difference would add only about **0.14** to the weighted total. H1 had more room to improve.

### What did the arm have to do?

**Public tasks · confirmed in the simulator**

- **Tray** — Place the requested part in the tray. The [task definition](https://github.com/neomatrix369/digital-twins/blob/6956e62/twin/rc_engine/assets/tasks/bolt_to_tray.json) calls it `bolt_to_tray`, but some seeds ask for the washer.
- **Fixture** — Put the smaller bolt in the M16 hole and seat the nut in the M30 hex pocket, in either order. Keep the larger bolt out of every hole. [Fixture rules](https://github.com/neomatrix369/digital-twins/blob/6956e62/twin/rc_engine/assets/tasks/bolt_and_nut_to_fixture.json)

**Hidden tasks · our guesses**

The organisers released scores without instructions or camera views. We compared changes between submissions with [practice tasks we built](https://github.com/neomatrix369/digital-twins/tree/6956e62/eval/hidden_suite). Different tasks can produce similar scores.

- **H1 · Centre a washer over a hole.** Our local washer test averaged 57.14 on seeds 3, 4, 5 and 7. H1 scored 57.28 on #407. This guess rests on a close score match across four selected attempts.
- **H2 · Stand a bolt upright on its head in the tray.** Our strongest guess. After we restored that skill between #336 and #353, H2 rose from 24.86 to 85.79. All five other task scores stayed the same.
- **H3 · Choose the right bolt and insert it into a matching hole.** A weak guess from our insertion experiments. H3 stayed at 79.66 even after the close-up camera change on #368.
- **H4 · Place a washer over an upright bolt.** A weak guess from a local practice task. That test included a complete miss, which makes it a poor match for the high average of 77.85 on #407.

### Reading the run comparison

Each public task has four attempts. A pass means the robot held the required placement. The symbols show how many attempts passed, so 2/4 means halfway to a clean sweep. Precision measures the weakest required placement on a successful attempt. A fast, precise attempt can earn over 100 points. A miss can still earn partial credit.

The four hidden tasks carry 75% of the total. We can compare their points between runs, but only the organisers saw the individual attempts. The [16-run record](evidence/runs.csv) combines the team presentation and judging dashboard notes. The chart on slide 6 shows 14 runs. The team’s judging records also include #137 (13.72) and #394 (77.02).

### What changed from run to run?

The change column compares each total with the previous recorded run. The last column shows the task with the largest swing in raw points.

| Run | Points | Change |
| --- | --- | --- |
| #40 | 0.00 | SmolVLA pipeline test |
| #103 | 6.88 | Real and simulated demonstrations |
| #124 | 13.00 | Wrist survey and scripted grasps |
| #137 | 13.72 | First partial fixture credit |
| #142 | 26.82 | Holes, pockets and goal images |
| #158 | 26.79 | Nut height limited precision |
| #179 | 54.42 | Wider survey and optional Qwen planner |
| #193 | 51.84 | Decoy checks and washer handling |
| #215 | 48.23 | Changes moved onto a newer base |
| #275 | 51.75 | Follow Qwen’s plan again |
| #310 | 60.60 | Washer and insertion skills |
| #336 | 67.68 | Grasp recovery |
| #353 | 79.11 | Restored standing-bolt skill |
| #368 | 79.19 | Close-up hole measurement |
| #394 | 77.02 | Third fixture attempt missed |
| #407 | 79.40 | Recheck unplaced parts and nudge bolts off the rim |

[Run #407 source](https://github.com/neomatrix369/digital-twins/commit/c7a37315917e44b3728a2e7d713f9802dee35a99) · [Evidence notes](#notes)

## One word, two jobs

At [AI Engine’s Reality Check](https://www.aiengine.build/reality-check-hack) ([Luma listing](https://luma.com/aiengine-r88j?tk=zm90O5)) in London, our team had a weekend to teach a simulated UR12e arm to sort bolts, nuts and washers. The robot saw three camera views, the desired scene and an instruction. A person at a workbench can tell whether “tray” names a destination or helps identify a part. Our first scripts struggled with that distinction.

“Insert the bolt nearer the tray into the hole …” is a case in point. A keyword check could send the bolt straight to the tray. Earlier still, our entry would hold still on fixture instructions that lacked the word altogether. Run #124 completed all four public tray attempts and scored zero on the fixture. [Run review](https://github.com/neomatrix369/digital-twins/blob/6956e62e916b76b9c46473e619e34344b31481be/docs/run124-review.md)

**Why keep rules at all?** The model often found the right part and guessed the wrong hole size. We could measure the part and look for a change in the goal image. That left the model a narrower job.

### Why we switched from imitation to measurement

We fine-tuned SmolVLA on the organisers’ demonstrations and our own simulated examples. When we reviewed the real demonstrations by hand, we found eight failed attempts labelled as successes and removed them. In early tests, the gripper still came no closer than 22 cm to its target. The model struggled when parts moved away from familiar positions. Run #103 scored **6.88 points**.

For the scripted policy, we measured the scene afresh on every run. We used our MuJoCo digital twin to vary the parts, poses, wording and decoys during development. The submitted controller could run without the twin. [Submission notes](#notes) · [Judged policy](https://github.com/neomatrix369/digital-twins/tree/c7a37315917e44b3728a2e7d713f9802dee35a99)

### Who chose the next move?

| Decision | SmolVLA | Final scripted policy |
| --- | --- | --- |
| Interpret the request | The model processed language and camera images together. | Rules compared the instruction with goal images. Qwen could propose a second plan. |
| Move the arm | The model predicted actions from demonstrations. | We measured the parts and used inverse kinematics to guide the gripper. |
| Recover a missed grasp | We had to work out where the predicted motion went wrong. | We could inspect the grasp, measure again and retry a specific step. |
| Improve the next run | We cleaned demonstrations and trained another checkpoint. | We changed one skill and replayed difficult poses and decoys. |

## From cameras to commands

<!-- flow -->

For a washer that belongs on a standing bolt, the planner must identify both pieces and name the bolt as the support. Getting “washer” right earns no credit if the plan puts it in the tray.

We labelled detected parts P1, P2 and so on, and marked holes, pockets and the tray on the images. When the rules drew a blank or conflicted with the goal images, Qwen3-VL-8B returned a proposed list of goals in JSON. We checked the tags and part types, rejected forbidden actions such as moving a part the instruction excludes, and refined the destination using the image and measured size. The controller used inverse kinematics to turn each target pose into joint commands.

A leaning bolt needed two grasps. The arm first laid it down, then picked it up by the head. Gripper readings and close-up views helped the arm adjust its approach. After placing a part, it checked the result and retried if time allowed. [Planner](https://github.com/neomatrix369/digital-twins/blob/0d7e221fd090577da3b49d92df5ec2a7e4132f06/policy/scripted/vlm_planner.py) · [Control loop](https://github.com/neomatrix369/digital-twins/blob/6956e62e916b76b9c46473e619e34344b31481be/docs/architecture.md)

### A clue in the goal photo

When two similar parts share the table, compare their positions in the start and goal views. A part missing from its original spot is a good candidate to move. In our review of recorded real demonstrations, this cue identified the bolt for the hole in **7/8** examples, against **3/8** by size alone. The tray comparison was 31/39 against 28/39, and the nut pocket was 20/20 against 18/20. These small samples measure target choice on images. We did not test physical placement in that comparison. [Team presentation, slide 5](#notes)

### What counted

We captured 33 task configurations at seeds 0–5 in MuJoCo. Each scene counted once. A detection inherited the nearest simulated part’s identity within 5 cm for scoring. The complete list of part–target pairs had to match, including order when specified. Seven scenes lacked a detection for at least one required part. We kept them in the denominator. [Capture](https://github.com/neomatrix369/digital-twins/blob/0d7e221fd090577da3b49d92df5ec2a7e4132f06/training/vlm/capture_scenes.py) · [Scorer](https://github.com/neomatrix369/digital-twins/blob/0d7e221fd090577da3b49d92df5ec2a7e4132f06/training/vlm/common.py)

These are development scenes we used to improve the planner. The 126 scenes labelled “hidden” in our tables are team-made stand-ins. The other 72 probe wording and unusual combinations. Both groups were visible during development. We have no sealed test or independent training repetitions for this comparison.

## The second look

The largest shift came from putting a washer on a standing bolt. Rules missed all 12. The fallback got seven right. For a bolt through a washer, the same change only took us from one to two correct plans out of 12. [Recorded v2 results](https://github.com/neomatrix369/digital-twins/blob/0d7e221fd090577da3b49d92df5ec2a7e4132f06/training/vlm/results/v2_table_8b.md)

<!-- chart -->

We chose the 8B fallback for v2. A more permissive version accepted extra goals whenever the model included everything the rules wanted. It reached 155/198 but lost five previously correct cases on our 126-scene proxy set. The selected version had zero reported regressions on that set. [Decision record](https://github.com/neomatrix369/digital-twins/blob/0d7e221fd090577da3b49d92df5ec2a7e4132f06/training/vlm/RESULTS.md)

### Other approaches

| Development test | Correct plans | What changed |
| --- | --- | --- |
| v1 rules → fallback with refinement | 112 → 124 of 162 | Earlier scene set, before vetoes |
| v2 Qwen 8B alone | 93 of 198 | Model picks the part and destination |
| v2 fallback alone | 144 of 198 | Ask for help on a blank or conflicting plan |
| v2 fallback with refinement | 152 of 198 | Check the exact hole or pocket |
| v2 larger 32B fallback | 146 of 198 | Same scene IDs, different GPU |

[Earlier table](https://github.com/neomatrix369/digital-twins/blob/0d7e221fd090577da3b49d92df5ec2a7e4132f06/training/vlm/results/v1_table.md) · [32B trial](https://github.com/neomatrix369/digital-twins/blob/0d7e221fd090577da3b49d92df5ec2a7e4132f06/training/vlm/results/v2_table_32b.md)

Median model calls took about 2.2 seconds for 8B on an L40S and 4.4 seconds for 32B on an A100 80 GB. The team recorded $2.32 for the planner experiments and smoke tests through v2.

<!-- cost -->

### When the gain disappeared

By Sunday, we had improved the rules and changed the suite. We added new tasks and replaced duplicate swap scenarios. On these 234 scenes, both the rules and our selected prompt got **224 right (95.7%)**. Seven of the ten misses began with a part the detector never saw. A better answer about the visible parts could only take us so far. [v3 prompt comparison](https://github.com/neomatrix369/digital-twins/blob/2d9535c32f40519e8f59ffa9c30bc394f9efde5b/training/vlm/RESULTS.md)

## Inspect a scene

We rendered all 198 scene IDs again and applied the stored replies. The fresh replay moved from **134/198 to 150/198** (67.7% → 75.8%). The 32B fallback reached 144/198. The replay preserved the direction of the result. The exact discrepancy remains unresolved because matching scene IDs cannot establish that pixels, detections and part labels are identical. [Saved cases](evidence/cases.json)

<!-- explorer -->

## Did the arm finish?

An early SmolVLA checkpoint ran all eight public repetitions without credited progress. Our scripted entry later scored 13.00 on run #124 and 54.42 on #179 with the Qwen snapshot available. These are interim event scores. Multiple skills and planning changes landed between runs. [Run #40](https://github.com/neomatrix369/digital-twins/blob/6956e62e916b76b9c46473e619e34344b31481be/README.md) · [Stage 2](https://huggingface.co/digital-twins-rc/smolvla/tree/34a447255bca1f2de4d932ce1cc6bad1e3ab907d) · [Run #179](https://github.com/neomatrix369/digital-twins/blob/6956e62e916b76b9c46473e619e34344b31481be/STATUS.md) · [Weights](https://huggingface.co/digital-twins-rc/scripted/tree/bf7484353490a134b9880838c606f4a98070e3ea)

### How often did a complete attempt succeed?

We ran 54 practice tasks with eight starting configurations each, with protective stops enforced. Our submission reports the following results for three policy versions. Each column shows how often the robot finished the task. [Submission notes](#notes)

| First version | Second version | Third version |
| --- | --- | --- |
| 284/432 (65.7%) | 369/432 (85.4%) | 377/432 (87.3%) |

The middle result means 369 successful episodes out of 432. Across the three versions, completions rose by **93**. The submission gives no commit IDs for these three versions, so we cannot place them precisely among the judged runs.

The repository also records a comparison across seeds 0–7 with **347 → 353 completions** (80.3% → 81.7%) and six → three protective stops from integrate12 to integrate14. That bundle changed pocket placement, review retries and hole insertion together. Only aggregate results are available for that comparison. [Team log](https://github.com/neomatrix369/digital-twins/blob/6956e62e916b76b9c46473e619e34344b31481be/STATUS.md)

### Stand the bolt upright

For this article, we reran a single team-designed task on CPU without model weights. The bolt had to finish standing on its head in the tray. Across the same four development seeds, successful placements went from **1/4 → 4/4**. The earlier policy succeeded on seed 1. Seeds 0, 2 and 3 reached the step limit. Both runs had zero protective stops.

We compared the code from #179 with the later main branch, which includes changes after #407. Four familiar scenes tell us little about new layouts. [Task definition](https://github.com/neomatrix369/digital-twins/blob/6956e62e916b76b9c46473e619e34344b31481be/eval/hidden_suite/h14_bolt_standing_in_tray.json) · [Earlier results](evidence/5076e84.json) · [Later results](evidence/6956e62.json)

### Two changes we rolled back

A shortcut sometimes classified a standing bolt as lying down. On the M24 test, successful placements fell from **8/8 to 5/8**. We dropped the shortcut. We also tried releasing bolts deeper inside the hole. That made placement less reliable, so we reverted it too. [Submission notes](#notes)

### Where we would look next

Speed and bolt centring still cost us points on completed attempts. A missed part posed a different problem.

We would give the wrist camera one more viewpoint when a requested part is missing. Freeze the planner, skills and time budget. Run both versions on the same unused seeds, split by clutter level. Adopt the change if it recovers missing parts and improves completions on a second fresh batch without losing existing successes or increasing stops.

## Story cards

[First script](#start) · [Planner decision](#compare) · [Weekend milestones](#scores) · [Motion check](#finish)

<!-- cards -->

## Reproduce the comparison

**Check the original totals.** Sum the 13 task rows in each published table, skipping the summary rows. Compare “rule” with “refine, fallback”. The [8B table](https://github.com/neomatrix369/digital-twins/blob/0d7e221fd090577da3b49d92df5ec2a7e4132f06/training/vlm/results/v2_table_8b.md) gives 138 and 152. The [32B table](https://github.com/neomatrix369/digital-twins/blob/0d7e221fd090577da3b49d92df5ec2a7e4132f06/training/vlm/results/v2_table_32b.md) gives 138 and 146. [Saved replies](https://github.com/neomatrix369/digital-twins/tree/0d7e221fd090577da3b49d92df5ec2a7e4132f06/training/vlm/results)

**Rebuild the scenes.** We used these steps with local paths adapted for sharing on Linux with Python 3.12, Git and EGL. Start in a fresh virtual environment. The team’s helper combines public textures with its pinned simulator code. The public pack alone has a different wrist mount. [Engine builder](https://github.com/neomatrix369/digital-twins/blob/6956e62e916b76b9c46473e619e34344b31481be/training/scripts/build_eval_engine.py) · [Contestant pack](https://github.com/lucasucal/reality-check-contestants/tree/8eda78fe605407ff01de3f8d2ab461b2601a3c72)

```sh
pip install mujoco==4.0.1 numpy==2.5.5 pillow==13.0.0 scipy==1.18.1 opencv-contrib-python-headless==5.1.0.95
git clone https://github.com/neomatrix369/digital-twins dt
cd dt
git checkout 0d7e221fd090577da3b49d92df5ec2a7e4132f06
python training/scripts/build_eval_engine.py --out "$PWD/engine"
export MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1
python training/vlm/capture_scenes.py --engine "$PWD/engine" --workers 6 --seeds 0-5
```

**Replay stored responses.** We ran the scorer against newly rendered scenes. This needs no training or GPU inference. Each directory gets a table and per-scene scores. Matching scene names alone cannot guarantee identical pixels or part tags.

```sh
cd training/vlm
for size in 8b 32b
do
  python eval_planner.py score --run "run-$size" --replies "results/v2_replies_$size.json"
done
```

**Run the motion check.** From the root of the same clone, keep the rebuilt engine and switch to the later evaluator. Our two-worker runs took 121 and 103 seconds of wall time respectively. Check each results.json for the success flags.

```sh
git checkout 6956e62e916b76b9c46473e619e34344b31481be
for ref in 5076e84c22da164b18a4d632d74fa85864bf4b5a 6956e62e916b76b9c46473e619e34344b31481be
do
  python training/scripts/scripted_eval.py --ref "$ref" --tasks 'h14*' --seeds 0-3 --engine-dir "$PWD/engine" --workers 2 --out "/tmp/test-$ref"
done
```

## The people behind the policy

Emilija integrated changes and led the planner and insertion work. Lily cleaned demonstrations and generated simulation data. Mani built the digital twin and carried fixes through the submission loop. Salvina worked on cameras, inverse kinematics and Modal evaluations.

<!-- team -->

### Evidence notes

Our hackathon submission, *Digital Twin for scripted UR12e assembly*, records the demonstration cleanup, early gripper distance, three 432-episode results, discarded changes and tool contributions. The team presentation, *Digital Twins · Reality Check*, supplies the portraits, roles, demonstration counts and run history. We transcribed selected rows from slides 5 and 8. The event dashboard requires sign-in. Our published code and tables let you inspect the planner comparison independently. The event score covers the whole policy in simulation. We have no physical-arm result to report.

## Built at Reality Check

Digital Twins · London · 28–29 November 2026. Article by **Team Digital Twin** — [Emilija Tashevska](https://www.linkedin.com/in/emilija-tashevska), Lily, [Mani Sarkar](https://www.linkedin.com/in/mani-sarkar/) and [Salvina Zahir](https://www.linkedin.com/in/salvina-z-1b111b210). [Team notes](https://github.com/neomatrix369/digital-twins/blob/6956e62e916b76b9c46473e619e34344b31481be/STATUS.md) · [Apache 2.0 code](https://github.com/neomatrix369/digital-twins/blob/6956e62e916b76b9c46473e619e34344b31481be/LICENSE)

Thanks to [AI Engine](https://www.aiengine.build/) for organising the hack and inspiring this page’s design. We built the simulation with MuJoCo 4.0.1 and used Python, NumPy and OpenCV to measure the scene. We used PyTorch, Transformers and LeRobot for the model experiments and published the [scripted policy weights on Hugging Face](https://huggingface.co/digital-twins-rc/scripted). The team’s [simulation demonstrations](https://huggingface.co/datasets/digital-twins-rc/rc-sim-101-wide) supported separate learning experiments. The comparison above uses generated scenes and stored replies.

### How we used the tools

- **[Modal](https://modal.com/)** ran SmolVLA training on GPUs, parallel simulation episodes on CPUs and Qwen checks on an L40S.
- **[Cognition’s Devin](https://devin.ai/)** helped build the digital twin, practice tasks and test runner. We also used it to speed up motions and refine washer, bolt and nut handling.
- **[OpenAI Codex](https://openai.com/codex/)** helped replay failures, refine hole and pocket locations from close-ups and fix nut grasps when shadows obscured the part.
- **[Claude Code](https://claude.com/product/claude-code)** helped write motion skills, run tests and merge changes.

[AI Engine on X](https://x.com/aiengine_hack) · [LinkedIn](https://www.linkedin.com/company/ai-engine-hackathon/) · [Event](https://www.aiengine.build/reality-check-hack) · [Event on Luma](https://luma.com/aiengine-r88j?tk=zm90O5) · [Article source](https://huggingface.co/spaces/digital-twins-rc/reality-check/tree/main) · [Back to top](#top)
