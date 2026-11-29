# Digital Twin: architecture at a glance

Our Reality Check entry uses camera images and an instruction to move bolts, nuts, and washers with a UR12e arm. **Qwen can help decide what goes where; scripted skills decide how the robot moves.** Start with the system view, then follow one episode or see how we test changes.

## 1. System overview

```mermaid
flowchart LR
    Repo["Public GitHub revision<br/>manifest.json selects ScriptedTray"]
    Weights["Public Hugging Face revision<br/>Qwen3-VL-8B-Instruct"]
    Runner["Evaluation runner<br/>MuJoCo scene and scoring"]
    subgraph Runtime["Offline policy runtime · rc-policy-v13"]
        SDK["rc_sdk · POST /act"]
        Policy["ScriptedTray"]
        Model["Local model · /weights"]
        SDK <-->|"observations / actions"| Policy
        Model -.->|"optional goal planning"| Policy
    end
    Repo -->|"entry point"| SDK
    Weights -->|"read-only mount"| Model
    Runner <-->|"observations / action chunks"| SDK

    classDef key fill:#d1fae5,stroke:#047857,color:#064e3b
    class Policy key
```

The runtime image provides the HTTP server; the repo's [`manifest.json`](../manifest.json) names [`policy.scripted.policy:ScriptedTray`](../policy/scripted/policy.py). Each `POST /act` sends an instruction, three camera views, goal images if provided, and measured robot state. The response is a chunk of joint deltas and gripper commands. The policy reads Qwen from the mounted snapshot, not from the network; without usable weights and a GPU it still runs the scripted planner. See the [policy contract](02-policy-contract.md) for the wire format.

## 2. How one episode works

```mermaid
flowchart TB
    See["See · locate the fixture and parts"]
    Plan["Plan · choose a part and destination"]
    Skill["Move · tray, bolt hole, nut pocket, or washer stack"]
    Guard["Guard · limit joint steps before sending"]
    Step["Runner applies the action chunk"]
    Review["Check · grasp feedback and seat review"]
    Hold["Hold when done or out of retries"]
    See --> Plan --> Skill --> Guard --> Step
    Step -->|"fresh observations"| Review
    Review -->|"continue skill"| Skill
    Review -->|"next goal or retry"| See
    Review -->|"finish"| Hold
    Plan -.->|"no usable goal"| Review

    classDef key fill:#d1fae5,stroke:#047857,color:#064e3b
    class Plan,Skill key
```

- **See and plan.** [`perception.py`](../policy/scripted/perception.py) locates the fixture and parts from the wrist view, with extra coverage from [`perception_wide.py`](../policy/scripted/perception_wide.py) as needed. [`planner.py`](../policy/scripted/planner.py) combines instruction rules with evidence from goal images. [`vlm_planner.py`](../policy/scripted/vlm_planner.py) can propose or arbitrate goals, and [`goal_copy.py`](../policy/scripted/goal_copy.py) can infer placements from the goal images when no plan remains.
- **Move.** `ScriptedTray` handles the tray path and dispatches fixture or stack goals to [`skill_hole.py`](../policy/scripted/skill_hole.py), [`skill_pocket.py`](../policy/scripted/skill_pocket.py), or [`skill_washer.py`](../policy/scripted/skill_washer.py). Geometry, inverse kinematics, and motion helpers turn poses into joint targets; [`policy/safety.py`](../policy/safety.py) limits outgoing steps and can refuse unsafe motion.
- **Check and retry.** The policy advances a skill using fresh observations once its queued motion runs out. It checks the gripper during a grasp; [`fallback.py`](../policy/scripted/fallback.py) reviews fixture seats when a plan finishes or gives up, and can send the policy back to survey and replan. In `integrate14`, the hole skill can also use the [digital twin](../twin/README.md) to rank insertion approaches on certain retries; that check isn't required by the shared loop.

## 3. How we test and improve it

```mermaid
flowchart TB
    Policy["Candidate policy revision"]
    Cases["Hidden-style packs + public regression"]
    Twin["Vendored MuJoCo twin"]
    Sim["Render-capable eval engine"]
    Run["scripted_eval.py<br/>Local workers or Modal"]
    Report["Scores, protective stops, and episode logs"]
    Twin -->|"restore camera rendering"| Sim
    Sim --> Run
    Cases --> Run
    Policy --> Run
    Run --> Report
    Report -->|"diagnose and revise"| Policy

    classDef key fill:#d1fae5,stroke:#047857,color:#064e3b
    class Run key
```

[`eval/hidden_suite/`](../eval/hidden_suite/) contains proxy tasks, **not** the official hidden evaluation tasks. [`scripted_eval.py`](../training/scripts/scripted_eval.py) loads the manifest-selected policy and runs task/seed pairs directly against the simulator, without HTTP. Its default engine build restores rendering to the headless [`twin/`](../twin/) engine using assets and rendering code from the contestant pack. [`modal_eval_scripted.py`](../training/scripts/modal_eval_scripted.py) fans out the same episode loop on Modal. Use the resulting scores, stops, and journals to compare revisions before submission.

**Earlier experiment:** [`policy/rc_smolvla.py`](../policy/rc_smolvla.py) is the older learned-policy track, with [Modal training](../training/scripts/modal_train.py) and [checkpoint evaluation](../training/scripts/modal_eval.py). It is not the entry point in the current manifest.
