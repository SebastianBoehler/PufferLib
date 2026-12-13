target: eval score >= 800 on held-out episodes

| run | evals | steps to target | train time to target (s) | best eval | final eval | median SPS | wall s |
|---|---:|---:|---:|---:|---:|---:|---:|
| pixelscu12-tuned-h100M-s73 | 11 | 23.6M | 5.5 | 864.0 | 864.0 | 4.30M | 24.3 |
| pixelscu12-tuned-h100M-s74 | 13 | 31.5M | 7.4 | 864.0 | 864.0 | 4.30M | 24.7 |
| pixelscu12-tuned-h100M-s75 | 13 | 18.4M | 4.9 | 864.0 | 864.0 | 4.30M | 25.0 |
| pixelscu12-tuned-h100M-s76 | 13 | 21.0M | 4.9 | 864.0 | 864.0 | 4.30M | 24.4 |
| pixelscu12-tuned-h100M-s77 | 11 | 23.6M | 5.5 | 864.0 | 864.0 | 4.30M | 24.6 |
| pixelscu12-tuned-h200M-s73 | 21 | 23.6M | 5.5 | 864.0 | 864.0 | 4.30M | 47.3 |
| pixelscu12-tuned-h200M-s74 | 21 | 23.6M | 5.6 | 864.0 | 864.0 | 4.30M | 48.4 |
| pixelscu12-tuned-h200M-s75 | 21 | 44.6M | 11.0 | 864.0 | 864.0 | 4.30M | 48.4 |
| pixelscu12-tuned-h200M-s76 | 21 | 23.6M | 5.6 | 864.0 | 864.0 | 4.30M | 48.3 |
| pixelscu12-tuned-h200M-s77 | 23 | 39.3M | 9.2 | 864.0 | 864.0 | 4.30M | 47.5 |
| pixelscu12-tuned-h35M-s73 | 7 | 18.4M | 4.3 | 862.0 | 862.0 | 4.40M | 8.9 |
| pixelscu12-tuned-h35M-s74 | 7 | 18.4M | 5.0 | 857.1 | 855.9 | 4.30M | 10.1 |
| pixelscu12-tuned-h35M-s75 | 7 | 21.0M | 4.9 | 863.9 | 863.9 | 4.30M | 9.1 |
| pixelscu12-tuned-h35M-s76 | 5 | 23.6M | 5.6 | 863.3 | 863.3 | 4.30M | 9.1 |
| pixelscu12-tuned-h35M-s77 | 7 | 21.0M | 5.6 | 863.7 | 863.7 | 4.30M | 9.6 |
| pixelscu12-tuned-h40M-s73 | 7 | 21.0M | 5.5 | 863.8 | 863.4 | 4.30M | 10.6 |
| pixelscu12-tuned-h40M-s74 | 5 | 23.6M | 5.6 | 862.7 | 862.7 | 4.30M | 10.1 |
| pixelscu12-tuned-h40M-s75 | 7 | 18.4M | 4.3 | 863.8 | 863.8 | 4.30M | 10.3 |
| pixelscu12-tuned-h40M-s76 | 7 | 18.4M | 4.3 | 864.0 | 864.0 | 4.30M | 10.2 |
| pixelscu12-tuned-h40M-s77 | 5 | 23.6M | 5.6 | 863.8 | 861.6 | 4.30M | 10.2 |
| pixelscu12-tuned-h52M-s73 | 8 | 21.0M | 4.9 | 864.0 | 863.8 | 4.30M | 12.8 |
| pixelscu12-tuned-h52M-s74 | 7 | 26.2M | 6.2 | 861.8 | 861.8 | 4.30M | 13.8 |
| pixelscu12-tuned-h52M-s75 | 7 | 26.2M | 6.2 | 863.6 | 862.2 | 4.30M | 12.9 |
| pixelscu12-tuned-h52M-s76 | 8 | 18.4M | 4.3 | 864.0 | 864.0 | 4.30M | 13.3 |
| pixelscu12-tuned-h52M-s77 | 8 | 21.0M | 5.6 | 864.0 | 864.0 | 4.30M | 13.6 |
| pixelscu12-tuned-h55M-s73 | 9 | 21.0M | 5.5 | 864.0 | 863.1 | 4.30M | 14.5 |
| pixelscu12-tuned-h55M-s74 | 8 | 26.2M | 6.2 | 863.9 | 863.6 | 4.30M | 13.6 |
| pixelscu12-tuned-h55M-s75 | 7 | 23.6M | 5.5 | 864.0 | 864.0 | 4.30M | 14.2 |
| pixelscu12-tuned-h55M-s76 | 9 | 21.0M | 5.6 | 863.9 | 863.9 | 4.30M | 14.1 |
| pixelscu12-tuned-h55M-s77 | 7 | 23.6M | 5.6 | 863.6 | 863.6 | 4.30M | 13.6 |
| pixelscu12-tuned-h70M-s73 | 8 | 23.6M | 5.5 | 864.0 | 864.0 | 4.30M | 17.3 |
| pixelscu12-tuned-h70M-s74 | 10 | 28.8M | 7.4 | 864.0 | 864.0 | 4.30M | 17.5 |
| pixelscu12-tuned-h70M-s75 | 10 | 21.0M | 4.9 | 864.0 | 864.0 | 4.30M | 17.1 |
| pixelscu12-tuned-h70M-s76 | 9 | 26.2M | 6.2 | 864.0 | 862.2 | 4.30M | 17.3 |
| pixelscu12-tuned-h70M-s77 | 10 | 21.0M | 6.2 | 864.0 | 864.0 | 4.30M | 18.6 |
| stockcu-tuned-h100M-s73 | 13 | 62.9M | 2.4 | 861.5 | 860.9 | 33.10M | 3.8 |
| stockcu-tuned-h100M-s74 | 10 | not reached | - | 581.0 | 544.9 | 33.10M | 3.8 |
| stockcu-tuned-h100M-s75 | 10 | not reached | - | 785.7 | 757.7 | 33.20M | 4.2 |
| stockcu-tuned-h100M-s76 | 13 | 83.9M | 3.0 | 861.7 | 861.7 | 33.10M | 3.8 |
| stockcu-tuned-h100M-s77 | 12 | 78.6M | 2.4 | 852.2 | 847.1 | 33.10M | 3.8 |
| stockcu-tuned-h200M-s73 | 23 | 125.8M | 4.2 | 862.9 | 859.5 | 33.10M | 8.6 |
| stockcu-tuned-h200M-s74 | 20 | not reached | - | 792.6 | 781.4 | 33.10M | 6.9 |
| stockcu-tuned-h200M-s75 | 21 | 170.4M | 5.4 | 841.5 | 841.5 | 33.20M | 7.1 |
| stockcu-tuned-h200M-s76 | 21 | 159.9M | 4.8 | 816.8 | 816.3 | 33.10M | 6.8 |
| stockcu-tuned-h200M-s77 | 23 | 146.8M | 4.8 | 859.1 | 850.9 | 33.10M | 6.8 |
| stockcu-tuned-h35M-s73 | 4 | not reached | - | 414.6 | 408.5 | 29.50M | 2.1 |
| stockcu-tuned-h35M-s74 | 4 | not reached | - | 758.5 | 758.5 | 33.20M | 2.0 |
| stockcu-tuned-h35M-s75 | 4 | not reached | - | 269.4 | 269.4 | 33.30M | 1.9 |
| stockcu-tuned-h35M-s76 | 4 | not reached | - | 236.6 | 236.6 | 33.00M | 1.9 |
| stockcu-tuned-h35M-s77 | 4 | not reached | - | 358.2 | 351.1 | 33.10M | 2.3 |
| stockcu-tuned-h40M-s73 | 5 | 34.1M | 1.4 | 821.3 | 815.5 | 31.10M | 2.8 |
| stockcu-tuned-h40M-s74 | 4 | not reached | - | 425.9 | 425.9 | 33.10M | 2.0 |
| stockcu-tuned-h40M-s75 | 4 | not reached | - | 600.1 | 600.1 | 33.20M | 2.0 |
| stockcu-tuned-h40M-s76 | 4 | not reached | - | 381.7 | 381.7 | 33.20M | 2.7 |
| stockcu-tuned-h40M-s77 | 4 | not reached | - | 750.0 | 734.4 | 33.30M | 2.0 |
| stockcu-tuned-h52M-s73 | 5 | not reached | - | 541.2 | 541.2 | 33.00M | 2.4 |
| stockcu-tuned-h52M-s74 | 5 | not reached | - | 578.3 | 578.3 | 33.10M | 2.4 |
| stockcu-tuned-h52M-s75 | 5 | not reached | - | 511.8 | 511.8 | 33.10M | 3.6 |
| stockcu-tuned-h52M-s76 | 6 | 44.6M | 1.6 | 833.8 | 832.8 | 32.80M | 2.4 |
| stockcu-tuned-h52M-s77 | 5 | not reached | - | 391.9 | 391.9 | 32.90M | 2.4 |
| stockcu-tuned-h55M-s73 | 6 | not reached | - | 449.1 | 449.1 | 32.90M | 2.5 |
| stockcu-tuned-h55M-s74 | 6 | not reached | - | 779.3 | 779.3 | 32.90M | 2.5 |
| stockcu-tuned-h55M-s75 | 6 | not reached | - | 646.4 | 644.7 | 33.00M | 2.5 |
| stockcu-tuned-h55M-s76 | 6 | not reached | - | 780.7 | 780.7 | 32.30M | 3.6 |
| stockcu-tuned-h55M-s77 | 6 | not reached | - | 777.1 | 777.1 | 33.10M | 2.4 |
| stockcu-tuned-h70M-s73 | 7 | not reached | - | 753.8 | 753.8 | 33.10M | 2.9 |
| stockcu-tuned-h70M-s74 | 10 | 52.4M | 1.8 | 824.0 | 824.0 | 33.15M | 2.9 |
| stockcu-tuned-h70M-s75 | 8 | 55.1M | 1.8 | 839.9 | 839.9 | 33.05M | 2.9 |
| stockcu-tuned-h70M-s76 | 10 | 52.4M | 1.8 | 845.7 | 839.3 | 33.10M | 2.9 |
| stockcu-tuned-h70M-s77 | 7 | not reached | - | 793.4 | 793.4 | 33.20M | 2.9 |

| arm | horizon | reached | median time, misses = inf (s) | median of hits (s) | range of hits (s) | median steps of hits |
|---|---:|---:|---:|---:|---:|---:|
| pixelscu12-tuned | 35M | 5/5 | 5.0 | 5.0 | 4.3-5.6 | 21.0M |
| pixelscu12-tuned | 40M | 5/5 | 5.5 | 5.5 | 4.3-5.6 | 21.0M |
| pixelscu12-tuned | 52M | 5/5 | 5.6 | 5.6 | 4.3-6.2 | 21.0M |
| pixelscu12-tuned | 55M | 5/5 | 5.6 | 5.6 | 5.5-6.2 | 23.6M |
| pixelscu12-tuned | 70M | 5/5 | 6.2 | 6.2 | 4.9-7.4 | 23.6M |
| pixelscu12-tuned | 100M | 5/5 | 5.5 | 5.5 | 4.9-7.4 | 23.6M |
| pixelscu12-tuned | 200M | 5/5 | 5.6 | 5.6 | 5.5-11.0 | 23.6M |
| stockcu-tuned | 35M | 0/5 | - | - | - | - |
| stockcu-tuned | 40M | 1/5 | - | 1.4 | 1.4-1.4 | 34.1M |
| stockcu-tuned | 52M | 1/5 | - | 1.6 | 1.6-1.6 | 44.6M |
| stockcu-tuned | 55M | 0/5 | - | - | - | - |
| stockcu-tuned | 70M | 3/5 | 1.8 | 1.8 | 1.8-1.8 | 52.4M |
| stockcu-tuned | 100M | 3/5 | 3.0 | 2.4 | 2.4-3.0 | 78.6M |
| stockcu-tuned | 200M | 4/5 | 4.8 | 4.8 | 4.2-5.4 | 153.4M |
