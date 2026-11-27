# Phase 0 基线重评

- checkpoint: `model_1000.pt`
- horizon: 60 s,  episodes: 200,  actor: 1

| bucket | n | SR | SR(old rule) | timeout share | SPL | median d_path | p90 d_path | median start dist | median planned len | median travelled | in-goal steps | in-goal speed p50 | longest dwell run p50 / p90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 200 | 0.085 | 0.275 | 0.065 | 0.045 | 0.30 | 0.54 | 15.9 | 23.6 | 9.3 | 0 | 0.94 | 0 / 6 |
| maze | 110 | 0.055 | 0.182 | 0.036 | 0.023 | 0.30 | 0.51 | 15.7 | 26.5 | 6.8 | 0 | 0.95 | 0 / 6 |
| non_maze | 11 | 0.182 | 0.364 | 0.091 | 0.121 | 0.28 | 0.43 | 17.3 | 17.5 | 9.1 | 0 | 1.06 | 0 / 7 |
| stairs | 54 | 0.111 | 0.389 | 0.037 | 0.071 | 0.31 | 0.59 | 15.5 | 21.1 | 13.0 | 0 | 0.99 | 0 / 7 |
| pits | 25 | 0.120 | 0.400 | 0.240 | 0.054 | 0.32 | 0.71 | 16.9 | 20.8 | 13.3 | 0 | 0.90 | 0 / 8 |
