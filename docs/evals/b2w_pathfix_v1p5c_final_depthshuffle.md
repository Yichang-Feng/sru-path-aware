# Phase 0 基线重评

- checkpoint: `model_2999.pt`
- horizon: 60 s,  episodes: 200,  actor: 1

| bucket | n | SR | SR(old rule) | timeout share | SPL | median d_path | p90 d_path | median start dist | median planned len | median travelled | in-goal steps | in-goal speed p50 | longest dwell run p50 / p90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 200 | 0.505 | 0.340 | 0.000 | 0.394 | 0.27 | 0.33 | 15.1 | 19.0 | 10.8 | 7 | 0.13 | 7 / 7 |
| maze | 48 | 0.417 | 0.333 | 0.000 | 0.314 | 0.27 | 0.32 | 14.1 | 20.9 | 8.3 | 0 | 0.15 | 0 / 7 |
| non_maze | 28 | 0.750 | 0.429 | 0.000 | 0.624 | 0.27 | 0.31 | 13.8 | 16.4 | 15.0 | 7 | 0.14 | 7 / 7 |
| stairs | 67 | 0.478 | 0.284 | 0.000 | 0.362 | 0.27 | 0.39 | 12.8 | 14.9 | 11.7 | 0 | 0.13 | 0 / 7 |
| pits | 57 | 0.491 | 0.368 | 0.000 | 0.385 | 0.27 | 0.32 | 19.7 | 23.1 | 10.7 | 7 | 0.13 | 5 / 7 |
