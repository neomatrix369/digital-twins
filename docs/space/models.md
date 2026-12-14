# Would a different planner beat Qwen?

**Keep Qwen3-VL-8B for the current controller.** We tested 16 open-weight models and four hosted frontier models on the same 198 simulated scenes. Ten tied at **179 correct plans (90.4%)** when the rules decided whether to use the model. Rules alone got 176 right. No replacement beat Qwen in that role.

The biggest difference appeared when we let the model choose the plan. After correcting the target hole or pocket, Claude Sonnet 5.5 scored **190/198**, against **116/198** for Qwen. That 74-plan advantage disappeared when both had to wait for the rules to ask for help. The tie is in the totals. Individual scenes can still differ.

### Three ways to score a plan

**Alone** grades the model’s proposed moves. **Refined** lets our code correct the destination. **Rules first** starts with the rule plan and uses a checked model proposal when the rules draw a blank or disagree with the goal image, then refines the result.

All counts below are exact plans out of 198. We sorted by rules-first score, breaking ties by refined score. The last column shows median response time in seconds.

| Model | Access | Alone | Refined | Rules first | Median (s) |
| --- | --- | --- | --- | --- | --- |
| Claude Sonnet 5.5 | API | 187 | 190 | 179 | 6.64 |
| Claude Opus 5.5 | API | 185 | 188 | 179 | 6.19 |
| GPT-5.6-sol | API | 179 | 185 | 179 | 8.65 |
| GPT-5.4-mini | API | 149 | 165 | 179 | 8.41 |
| Qwen3.6-35B-A3B | Weights | 103 | 134 | 179 | 8.88 |
| Qwen3-VL-8B-Instruct | Weights | 73 | 116 | 179 | 3.95 |
| InternVL3.5-14B-HF | Weights | 61 | 98 | 179 | 5.61 |
| Gemma 3 27B IT | Weights | 58 | 94 | 179 | 5.96 |
| Qwen3-VL-4B-Instruct | Weights | 61 | 85 | 179 | 4.83 |
| MiniCPM-V-4.5 | Weights | 55 | 81 | 179 | 6.32 |
| Qwen3.5-9B | Weights | 87 | 122 | 178 | 4.66 |
| Mistral Small 3.2 24B Instruct | Weights | 81 | 121 | 178 | 3.84 |
| InternVL3.5-8B-HF | Weights | 53 | 100 | 178 | 4.46 |
| Gemma 3 12B IT | Weights | 54 | 90 | 178 | 6.64 |
| Qwen3-VL-30B-A3B-Instruct | Weights | 40 | 66 | 177 | 7.88 |
| GLM-4.1V-9B-Thinking | Weights | 44 | 49 | 177 | 46.81 |
| Qwen2.5-VL-7B-Instruct | Weights | 45 | 66 | 176 | 2.78 |
| Cosmos-Reason1-7B | Weights | 27 | 53 | 176 | 3.10 |
| Molmo2-ER | Weights | 15 | 39 | 176 | 4.55 |
| Phi-4-multimodal-instruct | Weights | 3 | 9 | 176 | 8.41 |

### Which changes would have been practical?

- **Hosted models.** Sonnet, Opus and GPT-5.6-sol beat the rules on refined proposals. The competition container had no network access and loaded weights from a public Hugging Face repository. We could replay API replies for research, but the judged robot could never call those services.
- **A larger open model.** Qwen3.6-35B-A3B led the open-weight group with 134 refined plans. Its A100 run used 67.46 GiB at peak and took 8.88 seconds per median call. Our 8B control used 17.44 GiB on an L40S and took 3.95 seconds. Both scored 179 with rules first. Estimated GPU cost for the replay rose from $0.449 to $1.304.
- **A smaller model.** Qwen3-VL-4B also scored 179 and used only 9.27 GiB. We would test it if memory became scarce. On the same GPU type it was slower than 8B and produced 31 fewer correct refined plans.

### What the scores can tell us

This separate replay used a fresh practice-engine capture, common prompts, ordered camera views and the same parser. It stopped before arm movement. **We cannot convert these counts into a replacement for the 79.40 judged robot score.** The earlier archived experiment started at 138 correct rule plans and the article’s reconstruction at 134. This comparison started at 176. Compare models within the same capture.

The team’s final ranked comparison covers 25 candidates. We excluded five from the ranking. Gemini 3.1 Pro Preview and Gemini 3.8 Flash yielded only 12 and 46 usable plans before API funding limits interrupted the runs. Kimi-VL-A3B-Instruct and Molmo-7B-D produced no usable plans. We could not access the gated RoboBrain2.0-7B weights.

Hardware and request routes differed. Claude results combine OpenRouter and direct Anthropic requests. API timing covers nonempty replies. The Modal sweep cost an estimated $14.77 in GPU time alone. Session records report $17.24 in API spending across providers. These figures cover the comparison, including incomplete attempts.

**Next experiment.** On unseen tasks, compare the current rules with a version that lets a validated model proposal override a low-confidence rule plan. Count both recovered plans and previously correct plans lost, then run the robot to see which changes survive execution.

[Team Digital Twin · Bolt Logic](https://huggingface.co/spaces/digital-twins-rc/reality-check) · [Project code](https://github.com/neomatrix369/digital-twins) · [Qwen weights](https://huggingface.co/digital-twins-rc/scripted)
