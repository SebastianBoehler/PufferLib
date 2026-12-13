| run | steps | wall s | steps/s | env | infer | copy | rollout other | train model | train misc | final score |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pixels-async-s73 | 200M | 259.8 | 770,605 | 22.8% | 15.4% | 27.9% | 0.5% | 31.7% | 1.7% | 862.4 |
| pixels-async-s74 | 200M | 270.7 | 738,920 | 26.3% | 14.6% | 26.3% | 0.4% | 30.8% | 1.6% | 863.7 |
| pixels-sync-s73 | 20M | 32.7 | 617,139 | 21.8% | 14.4% | 29.2% | 0.5% | 32.5% | 1.6% | 488.5 |
| pixels-sync-th15-s73 | 10M | 19.0 | 528,896 | 30.1% | 12.2% | 28.4% | 0.3% | 27.5% | 1.3% | 226.1 |
| pixels-sync-th4-s73 | 10M | 18.1 | 556,151 | 36.1% | 12.8% | 20.5% | 0.3% | 28.9% | 1.4% | 226.1 |
| pixels-sync-th8-s73 | 10M | 16.3 | 631,713 | 21.1% | 14.7% | 29.0% | 0.5% | 33.1% | 1.6% | 226.1 |
| pixelsfull-sync-s73 | 20M | 77.3 | 259,661 | 69.0% | 6.7% | 15.1% | -6.8% | 15.3% | 0.8% | 488.5 |
| stock-async-s73 | 55M | 11.9 | 4,983,044 | 60.5% | 9.3% | 14.1% | 4.1% | 11.4% | 0.6% | 834.7 |
| stock-async-s74 | 55M | 9.4 | 6,081,482 | 58.1% | 9.2% | 16.1% | 4.6% | 11.3% | 0.6% | 848.0 |
| stock-sync-s73 | 20M | 3.9 | 5,501,834 | 59.7% | 8.0% | 16.7% | 4.3% | 10.7% | 0.5% | 352.7 |

Shares are of (rollout timer + learner timer) summed over intervals. With async=1 the two
overlap in wall time, so each is ~50% when they are balanced.

| run | first log at | score ≥ 100 | score ≥ 150 | score ≥ 400 | score ≥ 800 |
|---|---:|---:|---:|---:|---:|
| pixels-async-s73 | 0.63 s | 10.1 s / 8.7M | 11.5 s / 10.0M | 25.5 s / 22.0M | 68.0 s / 56.8M |
| pixels-async-s74 | 0.42 s | 9.7 s / 8.1M | 10.4 s / 8.8M | 18.2 s / 15.3M | 103.0 s / 69.7M |
| pixels-sync-s73 | 0.67 s | 12.7 s / 7.6M | 13.9 s / 8.4M | 23.5 s / 14.3M | never |
| pixels-sync-th15-s73 | 0.32 s | 15.3 s / 8.0M | 16.8 s / 8.8M | never | never |
| pixels-sync-th4-s73 | 0.34 s | 14.4 s / 8.0M | 15.9 s / 8.8M | never | never |
| pixels-sync-th8-s73 | 0.55 s | 13.1 s / 8.0M | 14.4 s / 8.8M | never | never |
| pixelsfull-sync-s73 | 1.04 s | 35.3 s / 7.1M | 40.2 s / 8.4M | 58.7 s / 14.3M | never |
| stock-async-s73 | 0.71 s | 6.2 s / 22.5M | 7.4 s / 29.8M | 9.9 s / 42.9M | 11.7 s / 53.5M |
| stock-async-s74 | 0.34 s | 4.6 s / 26.3M | 4.6 s / 26.3M | 7.0 s / 41.0M | 8.9 s / 52.0M |
| stock-sync-s73 | 0.32 s | 3.4 s / 17.0M | 3.4 s / 17.0M | never | never |
