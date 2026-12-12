| run | steps | wall s | steps/s | env | infer | copy | rollout other | train model | train misc | final score |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pixels-async-s73 | 55M | 318.3 | 172,995 | 20.6% | 12.6% | 3.9% | 12.9% | 49.0% | 1.0% | 172.8 |
| pixels-sync-s73 | 20M | 168.2 | 118,884 | 26.8% | 14.7% | 5.4% | 0.1% | 52.0% | 0.9% | 135.2 |
| stock-async-s73 | 55M | 8.3 | 6,646,644 | 18.2% | 18.1% | 19.9% | 2.3% | 40.3% | 1.2% | 857.6 |
| stock-sync-s73 | 20M | 4.7 | 4,259,534 | 21.2% | 12.7% | 20.5% | 2.4% | 42.1% | 1.1% | 798.7 |

Shares are of (rollout timer + learner timer) summed over intervals. With async=1 the two
overlap in wall time, so each is ~50% when they are balanced.

| run | first log at | score ≥ 100 | score ≥ 150 | score ≥ 400 | score ≥ 800 |
|---|---:|---:|---:|---:|---:|
| pixels-async-s73 | 0.79 s | 170.6 s / 29.6M | 232.3 s / 40.2M | never | never |
| pixels-sync-s73 | 0.56 s | 95.1 s / 11.3M | 160.0 s / 19.0M | never | never |
| stock-async-s73 | 0.06 s | 1.9 s / 12.4M | 2.5 s / 16.4M | 4.9 s / 32.6M | 6.7 s / 44.5M |
| stock-sync-s73 | 0.03 s | 1.9 s / 8.0M | 1.9 s / 8.0M | 3.7 s / 15.8M | never |
