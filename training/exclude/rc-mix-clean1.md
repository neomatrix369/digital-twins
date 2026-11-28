# Episodes to leave out of the merged dataset `rc-mix-clean1`
Episode numbers are 0-based `episode_index` in the merged set, as on the Hugging Face visualizer. The organisers' 90 real
episodes come first (0–89), then `rc-sim-002-tray` (90–139), then `rc-sim-003-tray` (140–347).

| Why | Episodes |
|---|---|
| Real demos labelled "success" that a teammate found to be failures (picked one up again by hand: 66 = the bolt never moves) | 33, 42, 46, 48, 51, 56, 66, 88 |
| Sim demos whose flange briefly exceeds 0.6 m/s, so they would end in a protective stop on the new engine (pack 60b22ac) | 93, 111, 120, 124, 130, 132, 134, 143, 163, 172, 180, 194, 202, 220, 224, 231, 233, 241, 243, 245, 253, 255, 261, 270, 272, 284, 293, 295, 303, 310, 320, 333 |

Use all of them:
```
--exclude 33,42,46,48,51,56,66,88,93,111,120,124,130,132,134,143,163,172,180,194,202,220,224,231,233,241,243,245,253,255,261,270,272,284,293,295,303,310,320,333
```
