target: eval score >= 800 on held-out episodes

| run | evals | steps to target | train time to target (s) | best eval | final eval | median SPS | wall s |
|---|---:|---:|---:|---:|---:|---:|---:|
| pixelscu12-tuned-h35M-s73 | 7 | 18.4M | 3.7 | 862.0 | 862.0 | 5.05M | 7.9 |
| pixelscu12-tuned-h35M-s74 | 7 | 18.4M | 4.4 | 857.1 | 855.9 | 5.10M | 8.1 |
| pixelscu12-tuned-h35M-s75 | 7 | 21.0M | 4.3 | 863.9 | 863.9 | 5.00M | 7.9 |
| pixelscu12-tuned-h35M-s76 | 5 | 23.6M | 4.9 | 863.3 | 863.3 | 5.00M | 7.9 |
| pixelscu12-tuned-h35M-s77 | 7 | 21.0M | 4.3 | 863.7 | 863.7 | 5.00M | 8.0 |
| pixelscu12-tuned-h40M-s73 | 7 | 21.0M | 4.3 | 863.8 | 863.4 | 5.10M | 8.7 |
| pixelscu12-tuned-h40M-s74 | 5 | 23.6M | 4.9 | 862.7 | 862.7 | 5.00M | 8.8 |
| pixelscu12-tuned-h40M-s75 | 7 | 18.4M | 3.7 | 863.8 | 863.8 | 5.10M | 8.7 |
| pixelscu12-tuned-h40M-s76 | 7 | 18.4M | 3.7 | 864.0 | 864.0 | 5.00M | 8.8 |
| pixelscu12-tuned-h40M-s77 | 5 | 23.6M | 4.9 | 863.8 | 861.6 | 4.80M | 9.1 |
| pixelscu12-tuned-h55M-s73 | 9 | 21.0M | 4.3 | 864.0 | 863.1 | 5.00M | 11.8 |
| pixelscu12-tuned-h55M-s74 | 8 | 26.2M | 5.6 | 863.9 | 863.6 | 5.10M | 11.8 |
| pixelscu12-tuned-h55M-s75 | 7 | 23.6M | 4.9 | 864.0 | 864.0 | 5.10M | 11.9 |
| pixelscu12-tuned-h55M-s76 | 9 | 21.0M | 4.3 | 863.9 | 863.9 | 5.10M | 11.7 |
| pixelscu12-tuned-h55M-s77 | 7 | 23.6M | 5.0 | 863.6 | 863.6 | 4.80M | 12.3 |
| pixelscu12-tuned-h70M-s73 | 8 | 23.6M | 4.9 | 864.0 | 864.0 | 5.00M | 15.1 |
| pixelscu12-tuned-h70M-s74 | 10 | 28.8M | 6.1 | 864.0 | 864.0 | 5.10M | 14.9 |
| pixelscu12-tuned-h70M-s75 | 10 | 21.0M | 4.3 | 864.0 | 864.0 | 5.10M | 14.8 |
| pixelscu12-tuned-h70M-s76 | 9 | 26.2M | 5.6 | 864.0 | 862.2 | 5.10M | 15.2 |
| pixelscu12-tuned-h70M-s77 | 10 | 21.0M | 4.9 | 864.0 | 864.0 | 5.00M | 15.0 |
| pixelscu16-tuned-h35M-s73 | 5 | 23.6M | 3.7 | 863.5 | 863.5 | 7.20M | 5.9 |
| pixelscu16-tuned-h35M-s74 | 7 | 21.0M | 3.1 | 854.8 | 853.8 | 7.10M | 6.3 |
| pixelscu16-tuned-h35M-s75 | 7 | 21.0M | 3.1 | 862.9 | 860.3 | 7.10M | 5.8 |
| pixelscu16-tuned-h35M-s76 | 7 | 21.0M | 3.1 | 853.0 | 850.2 | 7.10M | 5.8 |
| pixelscu16-tuned-h35M-s77 | 7 | 28.8M | 4.3 | 843.7 | 843.7 | 6.95M | 6.1 |
| pixelscu16-tuned-h40M-s73 | 6 | 26.2M | 4.3 | 858.5 | 858.5 | 7.10M | 6.5 |
| pixelscu16-tuned-h40M-s74 | 5 | 23.6M | 3.7 | 859.1 | 859.1 | 7.10M | 6.9 |
| pixelscu16-tuned-h40M-s75 | 7 | 21.0M | 3.1 | 863.9 | 863.9 | 7.10M | 6.8 |
| pixelscu16-tuned-h40M-s76 | 7 | 21.0M | 3.1 | 863.1 | 860.0 | 7.10M | 6.8 |
| pixelscu16-tuned-h40M-s77 | 5 | 23.6M | 3.7 | 862.9 | 862.9 | 6.70M | 7.0 |
| pixelscu16-tuned-h55M-s73 | 7 | 23.6M | 3.7 | 863.9 | 863.9 | 7.10M | 8.9 |
| pixelscu16-tuned-h55M-s74 | 8 | 26.2M | 4.3 | 863.9 | 863.9 | 7.10M | 8.5 |
| pixelscu16-tuned-h55M-s75 | 7 | 23.6M | 3.7 | 863.5 | 863.5 | 7.10M | 8.5 |
| pixelscu16-tuned-h55M-s76 | 8 | 26.2M | 4.3 | 863.9 | 863.6 | 7.10M | 8.5 |
| pixelscu16-tuned-h55M-s77 | 7 | 23.6M | 3.7 | 860.0 | 856.4 | 7.00M | 8.8 |
| pixelscu16-tuned-h70M-s73 | 10 | 28.8M | 4.3 | 864.0 | 864.0 | 7.00M | 10.8 |
| pixelscu16-tuned-h70M-s74 | 8 | 34.1M | 4.9 | 863.9 | 862.7 | 7.10M | 10.8 |
| pixelscu16-tuned-h70M-s75 | 8 | 23.6M | 3.7 | 864.0 | 863.9 | 7.10M | 11.0 |
| pixelscu16-tuned-h70M-s76 | 9 | 26.2M | 4.3 | 864.0 | 864.0 | 7.10M | 10.7 |
| pixelscu16-tuned-h70M-s77 | 10 | 28.8M | 4.3 | 863.9 | 863.9 | 6.90M | 11.4 |
| pixelscu20-tuned-h35M-s73 | 5 | 23.6M | 3.0 | 858.4 | 854.8 | 9.15M | 5.3 |
| pixelscu20-tuned-h35M-s74 | 6 | 26.2M | 3.1 | 845.2 | 844.1 | 9.20M | 5.2 |
| pixelscu20-tuned-h35M-s75 | 4 | not reached | - | 703.9 | 703.9 | 9.15M | 4.7 |
| pixelscu20-tuned-h35M-s76 | 4 | not reached | - | 744.7 | 744.7 | 9.15M | 4.7 |
| pixelscu20-tuned-h35M-s77 | 6 | 26.2M | 3.1 | 857.6 | 857.6 | 8.90M | 4.9 |
| pixelscu20-tuned-h40M-s73 | 7 | 31.5M | 3.6 | 833.5 | 833.5 | 9.10M | 5.2 |
| pixelscu20-tuned-h40M-s74 | 5 | 34.1M | 4.2 | 836.9 | 836.9 | 9.10M | 5.2 |
| pixelscu20-tuned-h40M-s75 | 4 | not reached | - | 785.2 | 785.2 | 9.10M | 5.8 |
| pixelscu20-tuned-h40M-s76 | 7 | 31.5M | 3.7 | 829.8 | 829.8 | 9.10M | 5.2 |
| pixelscu20-tuned-h40M-s77 | 7 | 31.5M | 4.4 | 840.9 | 840.9 | 8.65M | 5.8 |
| pixelscu20-tuned-h55M-s73 | 7 | 34.1M | 4.3 | 861.5 | 861.5 | 9.00M | 7.3 |
| pixelscu20-tuned-h55M-s74 | 8 | 26.2M | 3.1 | 862.7 | 862.7 | 9.10M | 6.8 |
| pixelscu20-tuned-h55M-s75 | 8 | 47.2M | 5.4 | 824.7 | 824.7 | 9.10M | 6.8 |
| pixelscu20-tuned-h55M-s76 | 9 | 31.5M | 3.7 | 860.8 | 860.8 | 9.10M | 6.9 |
| pixelscu20-tuned-h55M-s77 | 7 | 34.1M | 4.3 | 853.7 | 853.7 | 8.90M | 7.0 |
| pixelscu20-tuned-h70M-s73 | 10 | 41.9M | 4.9 | 859.5 | 856.4 | 9.10M | 8.5 |
| pixelscu20-tuned-h70M-s74 | 10 | 39.3M | 4.9 | 861.8 | 861.2 | 9.20M | 9.0 |
| pixelscu20-tuned-h70M-s75 | 8 | 34.1M | 4.3 | 864.0 | 864.0 | 9.20M | 8.5 |
| pixelscu20-tuned-h70M-s76 | 8 | 34.1M | 4.3 | 862.2 | 862.2 | 9.15M | 9.2 |
| pixelscu20-tuned-h70M-s77 | 10 | 39.3M | 4.9 | 864.0 | 864.0 | 8.55M | 9.1 |
| pixelscu24-tuned-h35M-s73 | 4 | not reached | - | 749.2 | 743.2 | 10.50M | 4.2 |
| pixelscu24-tuned-h35M-s74 | 6 | 26.2M | 3.0 | 851.2 | 851.2 | 10.45M | 4.2 |
| pixelscu24-tuned-h35M-s75 | 4 | not reached | - | 739.9 | 739.9 | 10.50M | 4.6 |
| pixelscu24-tuned-h35M-s76 | 4 | not reached | - | 749.6 | 749.6 | 10.50M | 4.3 |
| pixelscu24-tuned-h35M-s77 | 7 | 31.5M | 3.1 | 819.2 | 813.2 | 10.25M | 4.2 |
| pixelscu24-tuned-h40M-s73 | 6 | 26.2M | 3.0 | 856.1 | 856.1 | 10.15M | 4.8 |
| pixelscu24-tuned-h40M-s74 | 7 | 28.8M | 3.0 | 857.5 | 857.5 | 10.50M | 4.6 |
| pixelscu24-tuned-h40M-s75 | 7 | 28.8M | 3.0 | 840.0 | 840.0 | 10.55M | 4.6 |
| pixelscu24-tuned-h40M-s76 | 6 | 26.2M | 3.1 | 847.4 | 847.4 | 10.60M | 4.6 |
| pixelscu24-tuned-h40M-s77 | 7 | 31.5M | 3.7 | 838.5 | 838.5 | 9.95M | 4.9 |
| pixelscu24-tuned-h55M-s73 | 9 | 31.5M | 3.0 | 861.5 | 861.5 | 10.50M | 6.1 |
| pixelscu24-tuned-h55M-s74 | 7 | 23.6M | 2.4 | 862.8 | 862.8 | 10.60M | 6.7 |
| pixelscu24-tuned-h55M-s75 | 7 | 34.1M | 3.7 | 863.9 | 863.9 | 10.60M | 6.0 |
| pixelscu24-tuned-h55M-s76 | 7 | 34.1M | 3.6 | 858.8 | 853.4 | 10.55M | 6.7 |
| pixelscu24-tuned-h55M-s77 | 9 | 28.8M | 3.1 | 863.7 | 861.8 | 10.40M | 6.1 |
| pixelscu24-tuned-h70M-s73 | 9 | 36.7M | 4.3 | 862.3 | 859.7 | 10.50M | 7.7 |
| pixelscu24-tuned-h70M-s74 | 10 | 31.5M | 3.0 | 862.2 | 862.2 | 10.50M | 7.4 |
| pixelscu24-tuned-h70M-s75 | 9 | 36.7M | 3.6 | 857.9 | 857.1 | 10.60M | 7.7 |
| pixelscu24-tuned-h70M-s76 | 8 | 34.1M | 3.7 | 859.8 | 859.8 | 10.50M | 8.0 |
| pixelscu24-tuned-h70M-s77 | 9 | 36.7M | 3.6 | 862.2 | 862.2 | 10.30M | 8.0 |
| stockcu-h35M-s73 | 4 | not reached | - | 739.2 | 739.2 | 27.20M | 2.2 |
| stockcu-h35M-s74 | 7 | 28.8M | 1.2 | 855.1 | 855.1 | 27.00M | 2.7 |
| stockcu-h35M-s75 | 7 | 31.5M | 1.2 | 832.9 | 826.1 | 28.20M | 2.5 |
| stockcu-h35M-s76 | 4 | not reached | - | 718.5 | 718.5 | 28.30M | 2.0 |
| stockcu-h35M-s77 | 4 | not reached | - | 724.3 | 724.3 | 27.80M | 2.1 |
| stockcu-h40M-s73 | 4 | not reached | - | 789.6 | 789.6 | 27.40M | 2.4 |
| stockcu-h40M-s74 | 4 | not reached | - | 696.4 | 696.4 | 27.90M | 2.3 |
| stockcu-h40M-s75 | 7 | 31.5M | 1.2 | 834.1 | 834.1 | 28.40M | 2.2 |
| stockcu-h40M-s76 | 4 | not reached | - | 792.8 | 792.8 | 28.30M | 2.2 |
| stockcu-h40M-s77 | 5 | 34.1M | 1.4 | 842.3 | 834.8 | 27.80M | 2.2 |
| stockcu-h55M-s73 | 9 | 49.8M | 2.0 | 841.2 | 841.2 | 27.10M | 3.2 |
| stockcu-h55M-s74 | 6 | not reached | - | 799.7 | 799.7 | 28.05M | 3.0 |
| stockcu-h55M-s75 | 9 | 41.9M | 1.8 | 860.6 | 860.6 | 28.55M | 2.8 |
| stockcu-h55M-s76 | 9 | 41.9M | 1.8 | 842.5 | 841.0 | 28.55M | 2.9 |
| stockcu-h55M-s77 | 7 | 44.6M | 1.8 | 819.2 | 808.7 | 26.35M | 2.9 |
| stockcu-h70M-s73 | 10 | 49.8M | 1.8 | 858.8 | 858.8 | 27.70M | 3.3 |
| stockcu-h70M-s74 | 10 | 52.4M | 2.4 | 842.9 | 833.6 | 28.60M | 3.3 |
| stockcu-h70M-s75 | 10 | 49.8M | 1.8 | 855.2 | 855.2 | 28.60M | 3.6 |
| stockcu-h70M-s76 | 9 | 57.7M | 2.4 | 849.8 | 847.9 | 28.70M | 3.3 |
| stockcu-h70M-s77 | 10 | 52.4M | 2.4 | 838.3 | 838.3 | 28.00M | 3.3 |

| arm | horizon | reached | median time, misses = inf (s) | median of hits (s) | range of hits (s) | median steps of hits |
|---|---:|---:|---:|---:|---:|---:|
| pixelscu12-tuned | 35M | 5/5 | 4.3 | 4.3 | 3.7-4.9 | 21.0M |
| pixelscu12-tuned | 40M | 5/5 | 4.3 | 4.3 | 3.7-4.9 | 21.0M |
| pixelscu12-tuned | 55M | 5/5 | 4.9 | 4.9 | 4.3-5.6 | 23.6M |
| pixelscu12-tuned | 70M | 5/5 | 4.9 | 4.9 | 4.3-6.1 | 23.6M |
| pixelscu16-tuned | 35M | 5/5 | 3.1 | 3.1 | 3.1-4.3 | 21.0M |
| pixelscu16-tuned | 40M | 5/5 | 3.7 | 3.7 | 3.1-4.3 | 23.6M |
| pixelscu16-tuned | 55M | 5/5 | 3.7 | 3.7 | 3.7-4.3 | 23.6M |
| pixelscu16-tuned | 70M | 5/5 | 4.3 | 4.3 | 3.7-4.9 | 28.8M |
| pixelscu20-tuned | 35M | 3/5 | 3.1 | 3.1 | 3.0-3.1 | 26.2M |
| pixelscu20-tuned | 40M | 4/5 | 4.2 | 4.0 | 3.6-4.4 | 31.5M |
| pixelscu20-tuned | 55M | 5/5 | 4.3 | 4.3 | 3.1-5.4 | 34.1M |
| pixelscu20-tuned | 70M | 5/5 | 4.9 | 4.9 | 4.3-4.9 | 39.3M |
| pixelscu24-tuned | 35M | 2/5 | - | 3.1 | 3.0-3.1 | 28.8M |
| pixelscu24-tuned | 40M | 5/5 | 3.0 | 3.0 | 3.0-3.7 | 28.8M |
| pixelscu24-tuned | 55M | 5/5 | 3.1 | 3.1 | 2.4-3.7 | 31.5M |
| pixelscu24-tuned | 70M | 5/5 | 3.6 | 3.6 | 3.0-4.3 | 36.7M |
| stockcu | 35M | 2/5 | - | 1.2 | 1.2-1.2 | 30.1M |
| stockcu | 40M | 2/5 | - | 1.3 | 1.2-1.4 | 32.8M |
| stockcu | 55M | 4/5 | 1.8 | 1.8 | 1.8-2.0 | 43.3M |
| stockcu | 70M | 5/5 | 2.4 | 2.4 | 1.8-2.4 | 52.4M |
