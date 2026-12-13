target: eval score >= 800 on held-out episodes

| run | evals | steps to target | train time to target (s) | best eval | final eval | median SPS | wall s |
|---|---:|---:|---:|---:|---:|---:|---:|
| pixelscu12-tuned-h100M-s73 | 11 | 23.6M | 5.6 | 864.0 | 864.0 | 4.30M | 24.9 |
| pixelscu12-tuned-h100M-s74 | 13 | 31.5M | 8.0 | 864.0 | 864.0 | 4.30M | 24.8 |
| pixelscu12-tuned-h100M-s75 | 13 | 18.4M | 4.4 | 864.0 | 864.0 | 4.30M | 24.3 |
| pixelscu12-tuned-h100M-s76 | 13 | 21.0M | 5.0 | 864.0 | 864.0 | 4.30M | 25.0 |
| pixelscu12-tuned-h100M-s77 | 11 | 23.6M | 6.2 | 864.0 | 864.0 | 4.30M | 24.8 |
| pixelscu12-tuned-h35M-s73 | 7 | 18.4M | 4.3 | 862.0 | 862.0 | 4.40M | 9.2 |
| pixelscu12-tuned-h35M-s74 | 7 | 18.4M | 4.4 | 857.1 | 855.9 | 4.25M | 9.1 |
| pixelscu12-tuned-h35M-s75 | 7 | 21.0M | 5.6 | 863.9 | 863.9 | 4.30M | 9.3 |
| pixelscu12-tuned-h35M-s76 | 5 | 23.6M | 5.6 | 863.3 | 863.3 | 4.30M | 9.6 |
| pixelscu12-tuned-h35M-s77 | 7 | 21.0M | 5.6 | 863.7 | 863.7 | 4.30M | 9.2 |
| pixelscu12-tuned-h40M-s73 | 7 | 21.0M | 4.9 | 863.8 | 863.4 | 4.30M | 10.7 |
| pixelscu12-tuned-h40M-s74 | 5 | 23.6M | 5.6 | 862.7 | 862.7 | 4.30M | 10.4 |
| pixelscu12-tuned-h40M-s75 | 7 | 18.4M | 4.4 | 863.8 | 863.8 | 4.30M | 10.5 |
| pixelscu12-tuned-h40M-s76 | 7 | 18.4M | 4.4 | 864.0 | 864.0 | 4.30M | 10.1 |
| pixelscu12-tuned-h40M-s77 | 5 | 23.6M | 6.2 | 863.8 | 861.6 | 4.30M | 10.4 |
| pixelscu12-tuned-h55M-s73 | 9 | 21.0M | 5.0 | 864.0 | 863.1 | 4.30M | 13.7 |
| pixelscu12-tuned-h55M-s74 | 8 | 26.2M | 6.8 | 863.9 | 863.6 | 4.30M | 14.2 |
| pixelscu12-tuned-h55M-s75 | 7 | 23.6M | 6.2 | 864.0 | 864.0 | 4.30M | 13.8 |
| pixelscu12-tuned-h55M-s76 | 9 | 21.0M | 5.6 | 863.9 | 863.9 | 4.30M | 14.2 |
| pixelscu12-tuned-h55M-s77 | 7 | 23.6M | 6.2 | 863.6 | 863.6 | 4.30M | 15.0 |
| pixelscu12-tuned-h70M-s73 | 8 | 23.6M | 5.6 | 864.0 | 864.0 | 4.30M | 17.4 |
| pixelscu12-tuned-h70M-s74 | 10 | 28.8M | 6.8 | 864.0 | 864.0 | 4.30M | 17.2 |
| pixelscu12-tuned-h70M-s75 | 10 | 21.0M | 5.6 | 864.0 | 864.0 | 4.30M | 17.3 |
| pixelscu12-tuned-h70M-s76 | 9 | 26.2M | 6.8 | 864.0 | 862.2 | 4.30M | 17.8 |
| pixelscu12-tuned-h70M-s77 | 10 | 21.0M | 5.6 | 864.0 | 864.0 | 4.30M | 17.8 |
| pixelscu16-tuned-h100M-s73 | 13 | 28.8M | 5.5 | 864.0 | 864.0 | 6.00M | 17.7 |
| pixelscu16-tuned-h100M-s74 | 12 | 36.7M | 6.7 | 864.0 | 864.0 | 6.00M | 17.9 |
| pixelscu16-tuned-h100M-s75 | 11 | 34.1M | 6.1 | 864.0 | 864.0 | 6.10M | 18.4 |
| pixelscu16-tuned-h100M-s76 | 12 | 26.2M | 4.9 | 864.0 | 864.0 | 6.00M | 18.3 |
| pixelscu16-tuned-h100M-s77 | 11 | 34.1M | 6.1 | 864.0 | 864.0 | 6.00M | 17.8 |
| pixelscu16-tuned-h35M-s73 | 5 | 23.6M | 4.3 | 863.5 | 863.5 | 6.10M | 6.6 |
| pixelscu16-tuned-h35M-s74 | 7 | 21.0M | 3.7 | 854.8 | 853.8 | 6.00M | 6.9 |
| pixelscu16-tuned-h35M-s75 | 7 | 21.0M | 3.7 | 862.9 | 860.3 | 6.00M | 6.6 |
| pixelscu16-tuned-h35M-s76 | 7 | 21.0M | 3.7 | 853.0 | 850.2 | 6.00M | 6.6 |
| pixelscu16-tuned-h35M-s77 | 7 | 28.8M | 5.5 | 843.7 | 843.7 | 6.00M | 7.0 |
| pixelscu16-tuned-h40M-s73 | 6 | 26.2M | 4.9 | 858.5 | 858.5 | 6.00M | 7.7 |
| pixelscu16-tuned-h40M-s74 | 5 | 23.6M | 4.3 | 859.1 | 859.1 | 6.00M | 7.4 |
| pixelscu16-tuned-h40M-s75 | 7 | 21.0M | 3.7 | 863.9 | 863.9 | 6.00M | 7.7 |
| pixelscu16-tuned-h40M-s76 | 7 | 21.0M | 3.7 | 863.1 | 860.0 | 6.00M | 7.7 |
| pixelscu16-tuned-h40M-s77 | 5 | 23.6M | 4.3 | 862.9 | 862.9 | 6.00M | 7.4 |
| pixelscu16-tuned-h55M-s73 | 7 | 23.6M | 4.3 | 863.9 | 863.9 | 6.00M | 10.0 |
| pixelscu16-tuned-h55M-s74 | 8 | 26.2M | 4.9 | 863.9 | 863.9 | 6.00M | 10.3 |
| pixelscu16-tuned-h55M-s75 | 7 | 23.6M | 4.3 | 863.5 | 863.5 | 6.00M | 10.3 |
| pixelscu16-tuned-h55M-s76 | 8 | 26.2M | 4.9 | 863.9 | 863.6 | 6.00M | 9.8 |
| pixelscu16-tuned-h55M-s77 | 7 | 23.6M | 4.3 | 860.0 | 856.4 | 6.10M | 10.1 |
| pixelscu16-tuned-h70M-s73 | 10 | 28.8M | 4.9 | 864.0 | 864.0 | 6.05M | 13.0 |
| pixelscu16-tuned-h70M-s74 | 8 | 34.1M | 6.1 | 863.9 | 862.7 | 6.10M | 13.0 |
| pixelscu16-tuned-h70M-s75 | 8 | 23.6M | 4.3 | 864.0 | 863.9 | 6.00M | 12.7 |
| pixelscu16-tuned-h70M-s76 | 9 | 26.2M | 4.9 | 864.0 | 864.0 | 6.00M | 12.6 |
| pixelscu16-tuned-h70M-s77 | 10 | 28.8M | 4.9 | 863.9 | 863.9 | 6.00M | 12.4 |
| pixelscu8-tuned-h100M-s73 | 13 | 21.0M | 11.1 | 864.0 | 864.0 | 1.90M | 53.3 |
| pixelscu8-tuned-h100M-s74 | 13 | 21.0M | 11.1 | 864.0 | 864.0 | 1.90M | 54.3 |
| pixelscu8-tuned-h100M-s75 | 13 | 28.8M | 15.4 | 864.0 | 864.0 | 1.90M | 54.0 |
| pixelscu8-tuned-h100M-s76 | 13 | 18.4M | 9.9 | 864.0 | 864.0 | 1.90M | 53.3 |
| pixelscu8-tuned-h100M-s77 | 11 | 23.6M | 13.0 | 864.0 | 864.0 | 1.90M | 53.8 |
| pixelscu8-tuned-h35M-s73 | 7 | 18.4M | 10.4 | 863.7 | 863.4 | 2.00M | 19.6 |
| pixelscu8-tuned-h35M-s74 | 7 | 18.4M | 9.9 | 863.9 | 863.4 | 1.90M | 19.9 |
| pixelscu8-tuned-h35M-s75 | 7 | 18.4M | 9.9 | 864.0 | 864.0 | 1.90M | 19.5 |
| pixelscu8-tuned-h35M-s76 | 7 | 18.4M | 9.9 | 864.0 | 864.0 | 1.90M | 19.3 |
| pixelscu8-tuned-h35M-s77 | 7 | 21.0M | 11.1 | 864.0 | 862.2 | 1.90M | 19.6 |
| pixelscu8-tuned-h40M-s73 | 6 | 15.7M | 8.6 | 864.0 | 864.0 | 2.00M | 22.6 |
| pixelscu8-tuned-h40M-s74 | 7 | 21.0M | 12.5 | 864.0 | 864.0 | 1.90M | 22.7 |
| pixelscu8-tuned-h40M-s75 | 6 | 15.7M | 8.7 | 862.7 | 862.3 | 1.90M | 21.8 |
| pixelscu8-tuned-h40M-s76 | 7 | 18.4M | 9.9 | 864.0 | 864.0 | 1.90M | 22.2 |
| pixelscu8-tuned-h40M-s77 | 7 | 21.0M | 11.1 | 863.8 | 863.8 | 1.90M | 22.6 |
| pixelscu8-tuned-h55M-s73 | 8 | 15.7M | 8.6 | 864.0 | 864.0 | 1.90M | 29.9 |
| pixelscu8-tuned-h55M-s74 | 9 | 21.0M | 11.1 | 864.0 | 860.9 | 1.90M | 30.1 |
| pixelscu8-tuned-h55M-s75 | 7 | 23.6M | 13.0 | 864.0 | 864.0 | 1.90M | 29.9 |
| pixelscu8-tuned-h55M-s76 | 9 | 18.4M | 10.7 | 864.0 | 864.0 | 1.90M | 30.4 |
| pixelscu8-tuned-h55M-s77 | 9 | 21.0M | 11.8 | 864.0 | 863.4 | 1.90M | 29.9 |
| pixelscu8-tuned-h70M-s73 | 9 | 15.7M | 8.7 | 864.0 | 863.9 | 1.90M | 37.9 |
| pixelscu8-tuned-h70M-s74 | 8 | 23.6M | 13.0 | 864.0 | 864.0 | 1.90M | 38.4 |
| pixelscu8-tuned-h70M-s75 | 10 | 18.4M | 10.6 | 864.0 | 864.0 | 1.90M | 38.1 |
| pixelscu8-tuned-h70M-s76 | 10 | 18.4M | 10.0 | 864.0 | 864.0 | 1.90M | 37.8 |
| pixelscu8-tuned-h70M-s77 | 10 | 21.0M | 11.1 | 863.6 | 863.6 | 1.90M | 38.0 |

| arm | horizon | reached | median time, misses = inf (s) | median of hits (s) | range of hits (s) | median steps of hits |
|---|---:|---:|---:|---:|---:|---:|
| pixelscu12-tuned | 35M | 5/5 | 5.6 | 5.6 | 4.3-5.6 | 21.0M |
| pixelscu12-tuned | 40M | 5/5 | 4.9 | 4.9 | 4.4-6.2 | 21.0M |
| pixelscu12-tuned | 55M | 5/5 | 6.2 | 6.2 | 5.0-6.8 | 23.6M |
| pixelscu12-tuned | 70M | 5/5 | 5.6 | 5.6 | 5.6-6.8 | 23.6M |
| pixelscu12-tuned | 100M | 5/5 | 5.6 | 5.6 | 4.4-8.0 | 23.6M |
| pixelscu16-tuned | 35M | 5/5 | 3.7 | 3.7 | 3.7-5.5 | 21.0M |
| pixelscu16-tuned | 40M | 5/5 | 4.3 | 4.3 | 3.7-4.9 | 23.6M |
| pixelscu16-tuned | 55M | 5/5 | 4.3 | 4.3 | 4.3-4.9 | 23.6M |
| pixelscu16-tuned | 70M | 5/5 | 4.9 | 4.9 | 4.3-6.1 | 28.8M |
| pixelscu16-tuned | 100M | 5/5 | 6.1 | 6.1 | 4.9-6.7 | 34.1M |
| pixelscu8-tuned | 35M | 5/5 | 9.9 | 9.9 | 9.9-11.1 | 18.4M |
| pixelscu8-tuned | 40M | 5/5 | 9.9 | 9.9 | 8.6-12.5 | 18.4M |
| pixelscu8-tuned | 55M | 5/5 | 11.1 | 11.1 | 8.6-13.0 | 21.0M |
| pixelscu8-tuned | 70M | 5/5 | 10.6 | 10.6 | 8.7-13.0 | 18.4M |
| pixelscu8-tuned | 100M | 5/5 | 11.1 | 11.1 | 9.9-15.4 | 21.0M |
