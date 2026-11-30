# Phase 0 基线重评

- checkpoint: `model_3000.pt`
- horizon: 90 s,  episodes: 200,  actor: 1

| bucket | n | SR | SR(old rule) | timeout share | SPL | median d_path | p90 d_path | median start dist | median planned len | median travelled | in-goal steps | in-goal speed p50 | longest dwell run p50 / p90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 200 | 0.680 | 0.585 | 0.110 | 0.482 | 0.28 | 0.43 | 15.3 | 20.6 | 17.4 | 7 | 0.11 | 7 / 7 |
| maze | 76 | 0.829 | 0.697 | 0.013 | 0.553 | 0.29 | 0.48 | 15.6 | 24.2 | 24.2 | 7 | 0.12 | 7 / 7 |
| non_maze | 33 | 0.879 | 0.788 | 0.000 | 0.619 | 0.27 | 0.37 | 11.4 | 20.9 | 18.2 | 7 | 0.11 | 7 / 7 |
| stairs | 25 | 0.200 | 0.200 | 0.760 | 0.149 | 0.33 | 0.44 | 16.0 | 18.5 | 14.6 | 0 | 0.11 | 0 / 7 |
| pits | 66 | 0.591 | 0.500 | 0.030 | 0.459 | 0.28 | 0.39 | 15.0 | 17.4 | 13.3 | 7 | 0.11 | 7 / 7 |
