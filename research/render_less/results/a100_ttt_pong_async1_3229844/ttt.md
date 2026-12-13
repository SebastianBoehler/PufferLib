target: eval score >= 16 on held-out episodes

| run | evals | steps to target | train time to target (s) | best eval | final eval | median SPS | wall s |
|---|---:|---:|---:|---:|---:|---:|---:|
| pongcu-c3-h10M-s73 | 17 | 2.1M | 0.19 | 20.3 | 20.1 | 11.20M | 1.7 |
| pongcu-c3-h10M-s74 | 15 | 4.8M | 0.43 | 19.9 | 19.8 | 11.30M | 1.6 |
| pongcu-c3-h10M-s75 | 15 | 1.7M | 0.16 | 19.9 | 19.9 | 11.30M | 1.7 |
| pongcu-c3-h10M-s76 | 13 | 6.7M | 0.59 | 17.0 | 16.7 | 11.30M | 2.0 |
| pongcu-c3-h10M-s77 | 12 | 2.4M | 0.21 | 19.3 | 19.2 | 10.80M | 1.7 |
| pongcu-c3-h5M-s73 | 6 | 2.2M | 0.27 | 17.5 | 17.5 | 7.15M | 1.4 |
| pongcu-c3-h5M-s74 | 12 | 2.1M | 0.19 | 18.8 | 18.6 | 9.65M | 1.7 |
| pongcu-c3-h5M-s75 | 11 | 1.8M | 0.17 | 19.4 | 19.4 | 9.70M | 1.3 |
| pongcu-c3-h5M-s76 | 5 | not reached | - | 15.0 | 13.2 | 9.70M | 1.2 |
| pongcu-c3-h5M-s77 | 12 | 2.0M | 0.18 | 18.5 | 18.5 | 9.70M | 1.4 |
| pongpxcu16-c3-h10M-s73 | 9 | 3.1M | 1.20 | 21.0 | 20.9 | 2.60M | 5.2 |
| pongpxcu16-c3-h10M-s74 | 9 | 3.1M | 1.20 | 21.0 | 21.0 | 2.60M | 5.0 |
| pongpxcu16-c3-h10M-s75 | 9 | 3.1M | 1.20 | 21.0 | 21.0 | 2.60M | 4.7 |
| pongpxcu16-c3-h10M-s76 | 11 | 3.7M | 1.40 | 21.0 | 21.0 | 2.60M | 4.7 |
| pongpxcu16-c3-h10M-s77 | 10 | 3.4M | 1.30 | 21.0 | 21.0 | 2.60M | 4.8 |
| pongpxcu16-c3-h5M-s73 | 9 | 3.7M | 1.40 | 20.9 | 20.9 | 2.60M | 2.9 |
| pongpxcu16-c3-h5M-s74 | 8 | 3.4M | 1.41 | 20.8 | 20.8 | 2.60M | 3.4 |
| pongpxcu16-c3-h5M-s75 | 7 | 3.1M | 1.20 | 20.9 | 20.9 | 2.60M | 2.9 |
| pongpxcu16-c3-h5M-s76 | 10 | 3.9M | 1.50 | 20.7 | 20.7 | 2.60M | 2.9 |
| pongpxcu16-c3-h5M-s77 | 10 | 4.2M | 1.60 | 20.6 | 20.6 | 2.60M | 3.1 |

| arm | horizon | reached | median time, misses = inf (s) | median of hits (s) | range of hits (s) | median steps of hits |
|---|---:|---:|---:|---:|---:|---:|
| pongcu-c3 | 5M | 4/5 | 0.19 | 0.18 | 0.17-0.27 | 2.0M |
| pongcu-c3 | 10M | 5/5 | 0.21 | 0.21 | 0.16-0.59 | 2.4M |
| pongpxcu16-c3 | 5M | 5/5 | 1.41 | 1.41 | 1.20-1.60 | 3.7M |
| pongpxcu16-c3 | 10M | 5/5 | 1.20 | 1.20 | 1.20-1.40 | 3.1M |
