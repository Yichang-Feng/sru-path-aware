# Phase 0 基线重评

- checkpoint: `model_3999.pt`
- horizon: 60 s,  episodes: 200,  actor: 1

| bucket | n | SR | SR(old rule) | timeout share | SPL | median d_path | p90 d_path | median start dist | median planned len | median travelled | in-goal steps | in-goal speed p50 | longest dwell run p50 / p90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 200 | 0.625 | 0.460 | 0.000 | 0.484 | 0.27 | 0.35 | 14.2 | 18.0 | 14.4 | 7 | 0.13 | 7 / 7 |
| maze | 49 | 0.449 | 0.327 | 0.000 | 0.337 | 0.27 | 0.32 | 13.8 | 19.4 | 12.6 | 0 | 0.13 | 0 / 7 |
| non_maze | 21 | 0.810 | 0.524 | 0.000 | 0.666 | 0.27 | 0.33 | 13.8 | 14.9 | 14.2 | 7 | 0.11 | 7 / 7 |
| stairs | 87 | 0.609 | 0.471 | 0.000 | 0.455 | 0.28 | 0.38 | 13.6 | 18.6 | 14.5 | 7 | 0.14 | 7 / 7 |
| pits | 43 | 0.767 | 0.558 | 0.000 | 0.621 | 0.27 | 0.33 | 15.8 | 20.1 | 18.0 | 7 | 0.12 | 7 / 8 |
