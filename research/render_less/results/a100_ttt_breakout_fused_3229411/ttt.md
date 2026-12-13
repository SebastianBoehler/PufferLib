target: eval score >= 800 on held-out episodes

| run | evals | steps to target | train time to target (s) | best eval | final eval | median SPS | wall s |
|---|---:|---:|---:|---:|---:|---:|---:|
| pixelscu16-tuned-h35M-s73 | 11 | 23.6M | 2.52 | 861.1 | 861.1 | 9.40M | 4.5 |
| pixelscu16-tuned-h35M-s74 | 8 | 21.6M | 2.32 | 861.6 | 861.6 | 9.40M | 4.9 |
| pixelscu16-tuned-h35M-s75 | 9 | 22.3M | 2.38 | 855.9 | 855.9 | 9.40M | 4.7 |
| pixelscu16-tuned-h35M-s76 | 14 | 21.0M | 2.25 | 863.0 | 857.9 | 9.40M | 4.5 |
| pixelscu16-tuned-h35M-s77 | 13 | 24.9M | 2.67 | 844.5 | 844.5 | 9.30M | 4.5 |
| pixelscu16-tuned-h55M-s73 | 15 | 23.6M | 2.52 | 864.0 | 864.0 | 9.40M | 6.6 |
| pixelscu16-tuned-h55M-s74 | 16 | 24.2M | 2.59 | 863.6 | 863.5 | 9.40M | 6.8 |
| pixelscu16-tuned-h55M-s75 | 14 | 28.2M | 3.02 | 864.0 | 862.0 | 9.40M | 7.2 |
| pixelscu16-tuned-h55M-s76 | 15 | 23.6M | 2.53 | 864.0 | 864.0 | 9.30M | 6.7 |
| pixelscu16-tuned-h55M-s77 | 17 | 24.9M | 2.68 | 864.0 | 861.6 | 9.30M | 6.9 |
| pixelscu24-tuned-h35M-s73 | 7 | not reached | - | 757.0 | 757.0 | 11.85M | 4.2 |
| pixelscu24-tuned-h35M-s74 | 9 | 27.5M | 2.31 | 859.1 | 857.2 | 12.00M | 3.7 |
| pixelscu24-tuned-h35M-s75 | 7 | not reached | - | 712.8 | 712.8 | 12.00M | 3.8 |
| pixelscu24-tuned-h35M-s76 | 8 | 26.9M | 2.26 | 843.3 | 834.1 | 11.90M | 3.7 |
| pixelscu24-tuned-h35M-s77 | 14 | 35.4M | 2.97 | 801.7 | 801.7 | 12.00M | 3.7 |
| pixelscu24-tuned-h55M-s73 | 18 | 36.0M | 3.02 | 855.1 | 855.1 | 12.00M | 5.3 |
| pixelscu24-tuned-h55M-s74 | 15 | 28.8M | 2.42 | 862.8 | 862.8 | 12.00M | 5.3 |
| pixelscu24-tuned-h55M-s75 | 16 | 29.5M | 2.48 | 856.7 | 856.7 | 12.00M | 5.5 |
| pixelscu24-tuned-h55M-s76 | 13 | 27.5M | 2.35 | 859.9 | 859.9 | 12.00M | 5.8 |
| pixelscu24-tuned-h55M-s77 | 12 | 32.1M | 2.70 | 862.2 | 859.5 | 12.00M | 5.5 |
| stockcu-h35M-s73 | 7 | not reached | - | 739.2 | 739.2 | 29.70M | 2.5 |
| stockcu-h35M-s74 | 11 | 28.8M | 0.96 | 855.1 | 855.1 | 29.90M | 2.2 |
| stockcu-h35M-s75 | 12 | 29.5M | 0.98 | 832.9 | 826.1 | 29.70M | 1.9 |
| stockcu-h35M-s76 | 7 | not reached | - | 718.5 | 718.5 | 29.90M | 2.0 |
| stockcu-h35M-s77 | 7 | not reached | - | 724.3 | 724.3 | 29.90M | 2.3 |
| stockcu-h55M-s73 | 12 | 47.8M | 1.60 | 841.2 | 841.2 | 29.80M | 2.9 |
| stockcu-h55M-s74 | 11 | not reached | - | 799.7 | 799.7 | 29.85M | 3.0 |
| stockcu-h55M-s75 | 17 | 40.6M | 1.35 | 860.6 | 860.6 | 29.85M | 2.9 |
| stockcu-h55M-s76 | 18 | 41.9M | 1.40 | 842.5 | 841.0 | 29.85M | 2.6 |
| stockcu-h55M-s77 | 15 | 44.6M | 1.49 | 825.3 | 808.7 | 29.80M | 2.6 |

| arm | horizon | reached | median time, misses = inf (s) | median of hits (s) | range of hits (s) | median steps of hits |
|---|---:|---:|---:|---:|---:|---:|
| pixelscu16-tuned | 35M | 5/5 | 2.38 | 2.38 | 2.25-2.67 | 22.3M |
| pixelscu16-tuned | 55M | 5/5 | 2.59 | 2.59 | 2.52-3.02 | 24.2M |
| pixelscu24-tuned | 35M | 3/5 | 2.97 | 2.31 | 2.26-2.97 | 27.5M |
| pixelscu24-tuned | 55M | 5/5 | 2.48 | 2.48 | 2.35-3.02 | 29.5M |
| stockcu | 35M | 2/5 | - | 0.97 | 0.96-0.98 | 29.2M |
| stockcu | 55M | 4/5 | 1.49 | 1.44 | 1.35-1.60 | 43.3M |
