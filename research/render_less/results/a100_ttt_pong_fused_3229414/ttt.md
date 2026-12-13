target: eval score >= 16 on held-out episodes

| run | evals | steps to target | train time to target (s) | best eval | final eval | median SPS | wall s |
|---|---:|---:|---:|---:|---:|---:|---:|
| pongcu-a4k-h10M-s73 | 9 | 7.3M | 0.65 | 20.3 | 19.4 | 11.30M | 2.3 |
| pongcu-a4k-h10M-s74 | 5 | 5.2M | 0.46 | 21.0 | 21.0 | 11.10M | 2.0 |
| pongcu-a4k-h10M-s75 | 5 | 5.2M | 0.46 | 21.0 | 21.0 | 11.20M | 1.8 |
| pongcu-a4k-h10M-s76 | 7 | 6.3M | 0.55 | 20.9 | 20.9 | 11.40M | 1.7 |
| pongcu-a4k-h10M-s77 | 8 | 6.8M | 0.60 | 20.8 | 20.4 | 11.40M | 1.6 |
| pongcu-a4k-h5M-s73 | 2 | not reached | - | -15.2 | -15.2 | 11.20M | 1.3 |
| pongcu-a4k-h5M-s74 | 2 | not reached | - | -2.3 | -2.3 | 11.25M | 1.3 |
| pongcu-a4k-h5M-s75 | 2 | not reached | - | 15.3 | 15.3 | 11.20M | 1.2 |
| pongcu-a4k-h5M-s76 | 2 | not reached | - | 15.9 | 15.9 | 11.20M | 1.4 |
| pongcu-a4k-h5M-s77 | 2 | not reached | - | 14.4 | 14.4 | 11.10M | 1.7 |
| pongcu-h10M-s73 | 13 | 2.5M | 0.50 | 21.0 | 21.0 | 5.00M | 2.7 |
| pongcu-h10M-s74 | 17 | 2.1M | 0.47 | 21.0 | 21.0 | 5.05M | 2.9 |
| pongcu-h10M-s75 | 11 | 2.2M | 0.45 | 21.0 | 21.0 | 5.00M | 3.4 |
| pongcu-h10M-s76 | 17 | 2.1M | 0.42 | 21.0 | 21.0 | 5.00M | 2.9 |
| pongcu-h10M-s77 | 14 | 2.6M | 0.53 | 21.0 | 21.0 | 4.95M | 3.3 |
| pongcu-h5M-s73 | 6 | 2.2M | 0.55 | 20.9 | 20.5 | 4.20M | 2.1 |
| pongcu-h5M-s74 | 9 | 1.6M | 0.32 | 21.0 | 21.0 | 4.80M | 2.5 |
| pongcu-h5M-s75 | 9 | 2.6M | 0.52 | 21.0 | 21.0 | 5.00M | 1.8 |
| pongcu-h5M-s76 | 8 | 1.4M | 0.29 | 21.0 | 21.0 | 4.80M | 1.9 |
| pongcu-h5M-s77 | 6 | 1.2M | 0.24 | 21.0 | 21.0 | 5.00M | 1.8 |
| pongcu-r2-h10M-s73 | 11 | 3.3M | 0.40 | 21.0 | 21.0 | 8.30M | 2.1 |
| pongcu-r2-h10M-s74 | 16 | 3.9M | 0.48 | 21.0 | 21.0 | 8.00M | 2.1 |
| pongcu-r2-h10M-s75 | 11 | 3.3M | 0.40 | 21.0 | 21.0 | 8.20M | 2.0 |
| pongcu-r2-h10M-s76 | 11 | 3.3M | 0.40 | 21.0 | 21.0 | 8.20M | 2.0 |
| pongcu-r2-h10M-s77 | 10 | not reached | - | -19.4 | -19.4 | 8.20M | 2.3 |
| pongcu-r2-h5M-s73 | 10 | 2.8M | 0.34 | 20.9 | 20.9 | 8.10M | 1.7 |
| pongcu-r2-h5M-s74 | 5 | not reached | - | 15.1 | 15.1 | 8.05M | 1.5 |
| pongcu-r2-h5M-s75 | 8 | 3.5M | 0.43 | 20.9 | 20.9 | 8.10M | 1.4 |
| pongcu-r2-h5M-s76 | 11 | 3.9M | 0.48 | 20.8 | 20.8 | 8.05M | 1.6 |
| pongcu-r2-h5M-s77 | 5 | not reached | - | -3.2 | -3.2 | 8.10M | 1.9 |
| pongpxcu16-a4k-h10M-s73 | 5 | 5.2M | 1.80 | 20.9 | 20.9 | 2.85M | 4.4 |
| pongpxcu16-a4k-h10M-s74 | 3 | not reached | - | -20.9 | -21.0 | 3.00M | 4.5 |
| pongpxcu16-a4k-h10M-s75 | 4 | 4.7M | 1.57 | 21.0 | 21.0 | 3.00M | 4.3 |
| pongpxcu16-a4k-h10M-s76 | 7 | 6.3M | 2.09 | 20.9 | 20.9 | 3.00M | 4.2 |
| pongpxcu16-a4k-h10M-s77 | 3 | not reached | - | 1.0 | 1.0 | 3.00M | 4.1 |
| pongpxcu16-a4k-h5M-s73 | 2 | not reached | - | 0.3 | 0.3 | 3.00M | 2.5 |
| pongpxcu16-a4k-h5M-s74 | 2 | not reached | - | 7.6 | 7.6 | 2.90M | 2.5 |
| pongpxcu16-a4k-h5M-s75 | 2 | not reached | - | -11.5 | -11.5 | 3.00M | 2.7 |
| pongpxcu16-a4k-h5M-s76 | 2 | not reached | - | -10.7 | -10.7 | 3.00M | 3.2 |
| pongpxcu16-a4k-h5M-s77 | 2 | not reached | - | -20.1 | -20.1 | 3.00M | 2.9 |
| pongpxcu16-h10M-s73 | 10 | not reached | - | 0.1 | -0.1 | 2.10M | 5.9 |
| pongpxcu16-h10M-s74 | 10 | not reached | - | 0.4 | 0.4 | 2.10M | 6.3 |
| pongpxcu16-h10M-s75 | 14 | 2.6M | 1.29 | 21.0 | 21.0 | 2.10M | 5.9 |
| pongpxcu16-h10M-s76 | 16 | 6.0M | 3.06 | 20.8 | 20.8 | 2.10M | 5.9 |
| pongpxcu16-h10M-s77 | 15 | 3.8M | 1.85 | 20.9 | 20.9 | 2.10M | 5.6 |
| pongpxcu16-h5M-s73 | 10 | 1.7M | 0.83 | 20.9 | 20.9 | 2.10M | 3.5 |
| pongpxcu16-h5M-s74 | 5 | not reached | - | -15.4 | -15.4 | 2.00M | 3.5 |
| pongpxcu16-h5M-s75 | 12 | 4.1M | 2.11 | 20.1 | 20.1 | 2.00M | 3.5 |
| pongpxcu16-h5M-s76 | 12 | 4.1M | 1.97 | 20.6 | 20.6 | 2.10M | 3.2 |
| pongpxcu16-h5M-s77 | 5 | not reached | - | -0.2 | -0.2 | 2.10M | 3.6 |
| pongpxcu16-r2-h10M-s73 | 10 | not reached | - | 11.4 | 10.1 | 3.50M | 3.6 |
| pongpxcu16-r2-h10M-s74 | 10 | not reached | - | -0.0 | -0.1 | 3.50M | 4.2 |
| pongpxcu16-r2-h10M-s75 | 10 | not reached | - | -1.0 | -21.0 | 3.50M | 4.0 |
| pongpxcu16-r2-h10M-s76 | 11 | 4.3M | 1.23 | 21.0 | 21.0 | 3.50M | 3.8 |
| pongpxcu16-r2-h10M-s77 | 11 | 2.2M | 0.64 | 21.0 | 21.0 | 3.50M | 3.7 |
| pongpxcu16-r2-h5M-s73 | 5 | not reached | - | -12.7 | -12.7 | 3.50M | 2.2 |
| pongpxcu16-r2-h5M-s74 | 10 | 1.7M | 0.49 | 20.9 | 20.9 | 3.50M | 2.3 |
| pongpxcu16-r2-h5M-s75 | 5 | not reached | - | -20.8 | -21.0 | 3.20M | 2.4 |
| pongpxcu16-r2-h5M-s76 | 11 | 2.9M | 0.82 | 21.0 | 21.0 | 3.50M | 2.9 |
| pongpxcu16-r2-h5M-s77 | 11 | 2.9M | 0.82 | 20.9 | 20.9 | 3.50M | 2.3 |

| arm | horizon | reached | median time, misses = inf (s) | median of hits (s) | range of hits (s) | median steps of hits |
|---|---:|---:|---:|---:|---:|---:|
| pongcu | 5M | 5/5 | 0.32 | 0.32 | 0.24-0.55 | 1.6M |
| pongcu | 10M | 5/5 | 0.47 | 0.47 | 0.42-0.53 | 2.2M |
| pongcu-a4k | 5M | 0/5 | - | - | - | - |
| pongcu-a4k | 10M | 5/5 | 0.55 | 0.55 | 0.46-0.65 | 6.3M |
| pongcu-r2 | 5M | 3/5 | 0.48 | 0.43 | 0.34-0.48 | 3.5M |
| pongcu-r2 | 10M | 4/5 | 0.40 | 0.40 | 0.40-0.48 | 3.3M |
| pongpxcu16 | 5M | 3/5 | 2.11 | 1.97 | 0.83-2.11 | 4.1M |
| pongpxcu16 | 10M | 3/5 | 3.06 | 1.85 | 1.29-3.06 | 3.8M |
| pongpxcu16-a4k | 5M | 0/5 | - | - | - | - |
| pongpxcu16-a4k | 10M | 3/5 | 2.09 | 1.80 | 1.57-2.09 | 5.2M |
| pongpxcu16-r2 | 5M | 3/5 | 0.82 | 0.82 | 0.49-0.82 | 2.9M |
| pongpxcu16-r2 | 10M | 2/5 | - | 0.93 | 0.64-1.23 | 3.3M |
