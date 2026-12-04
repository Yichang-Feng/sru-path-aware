# Phase 0 基线重评

- checkpoint: `model_4000.pt`
- horizon: 90 s,  episodes: 200,  actor: 1

| bucket | n | SR | SR(old rule) | timeout share | SPL | median d_path | p90 d_path | median start dist | median planned len | median travelled | in-goal steps | in-goal speed p50 | longest dwell run p50 / p90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 200 | 0.340 | 0.240 | 0.560 | 0.253 | 1.15 | 1.94 | 14.5 | 18.0 | 13.6 | 0 | 0.11 | 0 / 7 |
| maze | 39 | 0.385 | 0.308 | 0.590 | 0.278 | 1.36 | 1.99 | 13.0 | 18.8 | 11.8 | 0 | 0.11 | 0 / 7 |
| non_maze | 46 | 0.370 | 0.283 | 0.500 | 0.281 | 1.25 | 2.11 | 16.6 | 19.6 | 14.5 | 0 | 0.12 | 0 / 7 |
| stairs | 52 | 0.077 | 0.058 | 0.750 | 0.057 | 1.13 | 1.68 | 15.2 | 19.4 | 12.6 | 0 | 0.12 | 0 / 0 |
| pits | 63 | 0.508 | 0.317 | 0.429 | 0.380 | 1.13 | 1.94 | 13.7 | 15.1 | 13.9 | 7 | 0.11 | 7 / 7 |
