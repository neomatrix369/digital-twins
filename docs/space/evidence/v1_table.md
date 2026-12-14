| task type | n | rule | Qwen | Qwen if rule empty | fallback | superset | Qwen+seat refine | refine, if rule empty | refine, fallback | refine, superset |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 part->tray | 12 | 12/12 | 9/12 | 12/12 | 12/12 | 12/12 | 9/12 | 12/12 | 12/12 | 12/12 |
| 2 parts->tray | 12 | 10/12 | 6/12 | 10/12 | 10/12 | 10/12 | 6/12 | 10/12 | 10/12 | 10/12 |
| bolt->own bore | 18 | 15/18 | 8/18 | 15/18 | 16/18 | 13/18 | 12/18 | 15/18 | 15/18 | 12/18 |
| nut->own pocket | 18 | 17/18 | 10/18 | 17/18 | 15/18 | 15/18 | 18/18 | 18/18 | 18/18 | 18/18 |
| ordered bolt+nut | 12 | 9/12 | 0/12 | 9/12 | 7/12 | 7/12 | 7/12 | 9/12 | 9/12 | 9/12 |
| size selector | 18 | 17/18 | 10/18 | 17/18 | 17/18 | 16/18 | 11/18 | 17/18 | 17/18 | 16/18 |
| 2 seats | 18 | 4/18 | 3/18 | 4/18 | 4/18 | 4/18 | 10/18 | 4/18 | 5/18 | 8/18 |
| bolt through washer | 6 | 0/6 | 5/6 | 0/6 | 1/6 | 5/6 | 5/6 | 0/6 | 1/6 | 5/6 |
| negation | 12 | 6/12 | 4/12 | 6/12 | 6/12 | 6/12 | 4/12 | 6/12 | 6/12 | 6/12 |
| odd wording | 6 | 2/6 | 1/6 | 2/6 | 2/6 | 2/6 | 4/6 | 2/6 | 4/6 | 4/6 |
| swapped size | 12 | 11/12 | 6/12 | 11/12 | 11/12 | 11/12 | 9/12 | 12/12 | 12/12 | 12/12 |
| washer on standing bolt | 6 | 0/6 | 5/6 | 0/6 | 5/6 | 5/6 | 5/6 | 0/6 | 5/6 | 5/6 |
| washer over bore | 12 | 9/12 | 8/12 | 10/12 | 10/12 | 10/12 | 8/12 | 10/12 | 10/12 | 10/12 |
| **ALL** | 162 | 112/162 | 75/162 | 113/162 | 116/162 | 116/162 | 108/162 | 115/162 | 124/162 | 127/162 |
| hidden suite (h*) | 90 | 80/90 | 43/90 | 80/90 | 77/90 | 73/90 | 63/90 | 81/90 | 81/90 | 77/90 |
| extra packs (x*) | 72 | 32/72 | 32/72 | 33/72 | 39/72 | 43/72 | 45/72 | 34/72 | 43/72 | 50/72 |

Qwen latency per call: median 2.31s, p90 3.50s, max 4.78s over 162 calls; invalid replies 4
GPU NVIDIA L40S, model load 12s (+ warm-up 1.5s)
Rule planner raised on 1 scenes (counted as empty plans): 'Clear all parts but the bolt into the tray.': KeyError('any')
Scenes where every true goal part was detected: 160/162
