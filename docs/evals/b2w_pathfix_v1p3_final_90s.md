# Phase 0 基线重评

- checkpoint: `model_3999.pt`
- horizon: 90 s,  episodes: 200,  actor: 1

| bucket | n | SR | SR(old rule) | timeout share | SPL | median d_path | p90 d_path | median start dist | median planned len | median travelled | in-goal steps | in-goal speed p50 | longest dwell run p50 / p90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 200 | 0.050 | 0.620 | 0.765 | 0.031 | 0.28 | 0.33 | 16.4 | 21.6 | 22.9 | 7 | 0.25 | 5 / 7 |
| maze | 53 | 0.038 | 0.830 | 0.887 | 0.026 | 0.28 | 0.33 | 16.0 | 23.6 | 30.5 | 12 | 0.23 | 5 / 7 |
| non_maze | 18 | 0.000 | 0.889 | 0.889 | 0.000 | 0.28 | 0.29 | 12.2 | 12.5 | 22.5 | 12 | 0.21 | 5 / 6 |
| stairs | 44 | 0.000 | 0.114 | 0.864 | 0.000 | 0.29 | 0.34 | 18.6 | 25.1 | 16.7 | 0 | 0.21 | 0 / 4 |
| pits | 85 | 0.094 | 0.694 | 0.612 | 0.056 | 0.28 | 0.33 | 16.3 | 18.9 | 19.7 | 8 | 0.31 | 5 / 7 |
