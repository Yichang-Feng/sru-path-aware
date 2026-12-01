# Phase 0 基线重评

- checkpoint: `model_1000.pt`
- horizon: 90 s,  episodes: 200,  actor: 1

| bucket | n | SR | SR(old rule) | timeout share | SPL | median d_path | p90 d_path | median start dist | median planned len | median travelled | in-goal steps | in-goal speed p50 | longest dwell run p50 / p90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 200 | 0.530 | 0.815 | 0.240 | 0.379 | 0.28 | 0.40 | 14.4 | 18.2 | 21.3 | 20 | 0.18 | 7 / 7 |
| maze | 58 | 0.517 | 0.828 | 0.241 | 0.324 | 0.29 | 0.45 | 14.5 | 21.4 | 23.3 | 24 | 0.18 | 7 / 7 |
| non_maze | 62 | 0.613 | 0.919 | 0.210 | 0.476 | 0.27 | 0.38 | 13.6 | 16.2 | 20.8 | 22 | 0.19 | 7 / 7 |
| stairs | 27 | 0.222 | 0.333 | 0.333 | 0.157 | 0.29 | 0.41 | 14.4 | 20.6 | 16.6 | 0 | 0.18 | 0 / 7 |
| pits | 53 | 0.604 | 0.925 | 0.226 | 0.437 | 0.27 | 0.37 | 15.0 | 18.4 | 21.7 | 26 | 0.18 | 7 / 7 |
