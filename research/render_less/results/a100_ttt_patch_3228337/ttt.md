target: eval score >= 800 on held-out episodes

| run | evals | steps to target | train time to target (s) | best eval | final eval | median SPS | wall s |
|---|---:|---:|---:|---:|---:|---:|---:|
| patchcu6-h100M-s73 | 10 | not reached | - | 739.0 | 723.3 | 3.30M | 31.5 |
| patchcu6-h100M-s74 | 10 | not reached | - | 724.8 | 712.1 | 3.30M | 31.1 |
| patchcu6-h100M-s75 | 10 | not reached | - | 780.4 | 758.7 | 3.30M | 31.2 |
| patchcu6-h100M-s76 | 12 | 89.1M | 27.6 | 811.4 | 810.7 | 3.30M | 30.9 |
| patchcu6-h100M-s77 | 10 | not reached | - | 765.8 | 765.8 | 3.30M | 31.9 |
| patchcu6-h200M-s73 | 22 | 120.6M | 37.0 | 842.3 | 838.0 | 3.30M | 61.6 |
| patchcu6-h200M-s74 | 23 | 123.2M | 37.7 | 838.6 | 808.9 | 3.30M | 62.3 |
| patchcu6-h200M-s75 | 20 | not reached | - | 795.7 | 782.2 | 3.30M | 61.7 |
| patchcu6-h200M-s76 | 21 | 107.5M | 32.6 | 839.6 | 839.6 | 3.30M | 61.1 |
| patchcu6-h200M-s77 | 20 | not reached | - | 790.7 | 771.5 | 3.30M | 62.1 |
| patchcu6-h40M-s73 | 4 | not reached | - | 561.0 | 561.0 | 3.40M | 12.6 |
| patchcu6-h40M-s74 | 4 | not reached | - | 533.7 | 533.7 | 3.30M | 13.8 |
| patchcu6-h40M-s75 | 4 | not reached | - | 675.7 | 675.7 | 3.30M | 12.8 |
| patchcu6-h40M-s76 | 4 | not reached | - | 506.4 | 506.4 | 3.30M | 13.0 |
| patchcu6-h40M-s77 | 4 | not reached | - | 586.2 | 586.2 | 3.30M | 13.5 |
| patchcu6-h55M-s73 | 6 | not reached | - | 641.8 | 615.0 | 3.40M | 17.0 |
| patchcu6-h55M-s74 | 6 | not reached | - | 695.3 | 695.3 | 3.30M | 18.1 |
| patchcu6-h55M-s75 | 6 | not reached | - | 599.6 | 597.8 | 3.30M | 17.8 |
| patchcu6-h55M-s76 | 6 | not reached | - | 695.9 | 670.9 | 3.30M | 17.6 |
| patchcu6-h55M-s77 | 6 | not reached | - | 596.5 | 596.5 | 3.30M | 18.1 |
| patchcu8-h100M-s73 | 11 | 76.0M | 15.4 | 838.1 | 824.7 | 5.10M | 20.6 |
| patchcu8-h100M-s74 | 13 | 81.3M | 16.7 | 817.5 | 813.2 | 5.10M | 20.5 |
| patchcu8-h100M-s75 | 10 | not reached | - | 748.0 | 745.7 | 5.10M | 20.4 |
| patchcu8-h100M-s76 | 10 | not reached | - | 722.6 | 722.6 | 5.10M | 20.6 |
| patchcu8-h100M-s77 | 11 | 65.5M | 13.6 | 851.2 | 847.1 | 5.10M | 20.7 |
| patchcu8-h200M-s73 | 21 | 128.5M | 26.5 | 826.0 | 824.8 | 5.10M | 40.7 |
| patchcu8-h200M-s74 | 23 | 115.3M | 22.8 | 849.5 | 847.7 | 5.10M | 40.4 |
| patchcu8-h200M-s75 | 23 | 125.8M | 25.3 | 836.2 | 829.1 | 5.10M | 40.0 |
| patchcu8-h200M-s76 | 23 | 83.9M | 17.4 | 849.0 | 841.2 | 5.10M | 40.3 |
| patchcu8-h200M-s77 | 22 | 89.1M | 17.9 | 858.4 | 855.3 | 5.10M | 41.1 |
| patchcu8-h40M-s73 | 4 | not reached | - | 615.0 | 615.0 | 5.20M | 8.6 |
| patchcu8-h40M-s74 | 4 | not reached | - | 525.8 | 525.8 | 5.10M | 8.6 |
| patchcu8-h40M-s75 | 4 | not reached | - | 555.0 | 555.0 | 5.10M | 8.6 |
| patchcu8-h40M-s76 | 4 | not reached | - | 515.7 | 508.5 | 5.10M | 9.1 |
| patchcu8-h40M-s77 | 4 | not reached | - | 494.9 | 494.9 | 5.10M | 8.6 |
| patchcu8-h55M-s73 | 6 | not reached | - | 659.8 | 629.1 | 5.20M | 11.7 |
| patchcu8-h55M-s74 | 6 | not reached | - | 687.1 | 687.1 | 5.10M | 11.6 |
| patchcu8-h55M-s75 | 6 | not reached | - | 596.7 | 596.7 | 5.10M | 11.7 |
| patchcu8-h55M-s76 | 6 | not reached | - | 533.0 | 533.0 | 5.10M | 11.8 |
| patchcu8-h55M-s77 | 6 | 54.9M | 10.8 | 807.0 | 807.0 | 5.10M | 11.5 |
| stockcu-h100M-s73 | 11 | 65.5M | 2.4 | 860.5 | 859.2 | 29.10M | 4.2 |
| stockcu-h100M-s74 | 11 | 65.5M | 2.4 | 862.7 | 862.7 | 29.05M | 4.4 |
| stockcu-h100M-s75 | 13 | 70.8M | 3.0 | 858.5 | 857.4 | 27.55M | 4.9 |
| stockcu-h100M-s76 | 13 | 70.8M | 3.0 | 858.2 | 858.2 | 29.05M | 4.2 |
| stockcu-h100M-s77 | 11 | 65.5M | 2.4 | 843.9 | 834.2 | 29.05M | 4.2 |
| stockcu-h200M-s73 | 23 | 133.7M | 4.8 | 860.9 | 860.7 | 29.10M | 7.9 |
| stockcu-h200M-s74 | 22 | 131.1M | 4.8 | 863.3 | 859.7 | 29.15M | 7.7 |
| stockcu-h200M-s75 | 21 | 138.9M | 5.4 | 863.0 | 863.0 | 29.20M | 8.4 |
| stockcu-h200M-s76 | 21 | 138.9M | 4.8 | 863.1 | 862.9 | 29.20M | 7.6 |
| stockcu-h200M-s77 | 21 | 138.9M | 4.8 | 861.6 | 861.6 | 29.10M | 8.0 |
| stockcu-h40M-s73 | 4 | not reached | - | 789.6 | 789.6 | 29.00M | 2.1 |
| stockcu-h40M-s74 | 4 | not reached | - | 696.4 | 696.4 | 29.00M | 2.2 |
| stockcu-h40M-s75 | 7 | 31.5M | 1.2 | 834.1 | 834.1 | 29.00M | 2.1 |
| stockcu-h40M-s76 | 4 | not reached | - | 792.8 | 792.8 | 29.20M | 2.1 |
| stockcu-h40M-s77 | 5 | 34.1M | 1.5 | 842.3 | 834.8 | 29.00M | 2.3 |
| stockcu-h55M-s73 | 9 | 49.8M | 1.8 | 841.2 | 841.2 | 29.15M | 2.9 |
| stockcu-h55M-s74 | 6 | not reached | - | 799.7 | 799.7 | 29.05M | 2.7 |
| stockcu-h55M-s75 | 9 | 41.9M | 1.8 | 860.6 | 860.6 | 29.05M | 2.8 |
| stockcu-h55M-s76 | 9 | 41.9M | 1.8 | 842.5 | 841.0 | 29.05M | 2.7 |
| stockcu-h55M-s77 | 7 | 44.6M | 1.8 | 819.2 | 808.7 | 28.90M | 2.6 |

| arm | horizon | reached | median time, misses = inf (s) | median of hits (s) | range of hits (s) | median steps of hits |
|---|---:|---:|---:|---:|---:|---:|
| patchcu6 | 40M | 0/5 | - | - | - | - |
| patchcu6 | 55M | 0/5 | - | - | - | - |
| patchcu6 | 100M | 1/5 | - | 27.6 | 27.6-27.6 | 89.1M |
| patchcu6 | 200M | 3/5 | 37.7 | 37.0 | 32.6-37.7 | 120.6M |
| patchcu8 | 40M | 0/5 | - | - | - | - |
| patchcu8 | 55M | 1/5 | - | 10.8 | 10.8-10.8 | 54.9M |
| patchcu8 | 100M | 3/5 | 16.7 | 15.4 | 13.6-16.7 | 76.0M |
| patchcu8 | 200M | 5/5 | 22.8 | 22.8 | 17.4-26.5 | 115.3M |
| stockcu | 40M | 2/5 | - | 1.4 | 1.2-1.5 | 32.8M |
| stockcu | 55M | 4/5 | 1.8 | 1.8 | 1.8-1.8 | 43.3M |
| stockcu | 100M | 5/5 | 2.4 | 2.4 | 2.4-3.0 | 65.5M |
| stockcu | 200M | 5/5 | 4.8 | 4.8 | 4.8-5.4 | 138.9M |
