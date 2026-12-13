| run | steps | wall s | steps/s | env | infer | copy | rollout other | train model | train misc | final score |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pixels-async-s73 | 200M | 487.8 | 410,410 | 28.1% | 13.8% | 8.1% | 0.5% | 48.7% | 1.0% | 235.5 |
| pixels-async-s74 | 200M | 495.0 | 404,311 | 28.4% | 13.8% | 8.1% | 0.3% | 48.4% | 1.0% | 205.3 |
| pixels-sync-s73 | 20M | 84.7 | 235,587 | 35.0% | 14.1% | 9.6% | 0.2% | 40.4% | 0.6% | 102.0 |
| pixels-sync-th15-s73 | 10M | 37.0 | 272,410 | 24.7% | 16.4% | 11.2% | 0.2% | 46.8% | 0.7% | 33.7 |
| pixels-sync-th4-s73 | 10M | 45.9 | 218,417 | 38.6% | 13.1% | 10.2% | 0.1% | 37.4% | 0.6% | 34.2 |
| pixels-sync-th8-s73 | 10M | 43.4 | 230,578 | 35.9% | 13.8% | 10.2% | 0.1% | 39.4% | 0.6% | 34.2 |
| stock-async-s73 | 55M | 6.8 | 8,448,276 | 48.4% | 12.8% | 17.6% | 5.1% | 15.3% | 0.8% | 835.6 |
| stock-async-s74 | 55M | 5.8 | 9,565,728 | 47.0% | 12.2% | 19.6% | 5.3% | 15.1% | 0.8% | 850.3 |
| stock-sync-s73 | 20M | 2.5 | 8,229,285 | 48.8% | 11.1% | 19.6% | 5.0% | 14.8% | 0.7% | 322.0 |

Shares are of (rollout timer + learner timer) summed over intervals. With async=1 the two
overlap in wall time, so each is ~50% when they are balanced.

| run | first log at | score ≥ 100 | score ≥ 150 | score ≥ 400 | score ≥ 800 |
|---|---:|---:|---:|---:|---:|
| pixels-async-s73 | 0.97 s | 113.4 s / 45.6M | 242.3 s / 98.0M | never | never |
| pixels-async-s74 | 0.92 s | 55.0 s / 21.1M | 250.1 s / 99.5M | never | never |
| pixels-sync-s73 | 0.74 s | 82.5 s / 19.4M | never | never | never |
| pixels-sync-th15-s73 | 0.69 s | never | never | never | never |
| pixels-sync-th4-s73 | 0.70 s | never | never | never | never |
| pixels-sync-th8-s73 | 0.66 s | never | never | never | never |
| stock-async-s73 | 0.45 s | 2.9 s / 24.1M | 3.5 s / 26.6M | 5.3 s / 44.0M | 6.8 s / 54.9M |
| stock-async-s74 | 0.12 s | 3.2 s / 29.5M | 3.2 s / 29.5M | 4.4 s / 41.0M | 5.6 s / 52.6M |
| stock-sync-s73 | 0.12 s | 2.0 s / 15.6M | 2.5 s / 19.9M | never | never |
