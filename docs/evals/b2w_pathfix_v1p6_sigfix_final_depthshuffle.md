# Phase 0 基线重评

- checkpoint: `model_5999.pt`
- horizon: 60 s,  episodes: 200,  actor: 1

| bucket | n | SR | SR(old rule) | timeout share | SPL | median d_path | p90 d_path | median start dist | median planned len | median travelled | in-goal steps | in-goal speed p50 | longest dwell run p50 / p90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 200 | 0.545 | 0.415 | 0.005 | 0.425 | 0.27 | 0.33 | 15.0 | 18.5 | 12.0 | 7 | 0.12 | 7 / 7 |
| maze | 74 | 0.554 | 0.378 | 0.000 | 0.427 | 0.27 | 0.34 | 14.8 | 18.6 | 11.4 | 7 | 0.11 | 7 / 7 |
| stairs | 55 | 0.491 | 0.364 | 0.018 | 0.371 | 0.26 | 0.35 | 13.3 | 17.7 | 12.1 | 7 | 0.12 | 6 / 7 |
| pits | 71 | 0.577 | 0.493 | 0.000 | 0.463 | 0.27 | 0.32 | 16.0 | 18.6 | 12.6 | 7 | 0.13 | 7 / 7 |
