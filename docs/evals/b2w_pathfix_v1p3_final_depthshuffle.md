# Phase 0 基线重评

- checkpoint: `model_3999.pt`
- horizon: 60 s,  episodes: 200,  actor: 1

| bucket | n | SR | SR(old rule) | timeout share | SPL | median d_path | p90 d_path | median start dist | median planned len | median travelled | in-goal steps | in-goal speed p50 | longest dwell run p50 / p90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 200 | 0.030 | 0.440 | 0.385 | 0.016 | 0.28 | 0.35 | 15.8 | 21.5 | 12.9 | 0 | 0.25 | 0 / 6 |
| maze | 93 | 0.032 | 0.344 | 0.301 | 0.018 | 0.28 | 0.35 | 16.6 | 24.4 | 12.3 | 0 | 0.32 | 0 / 6 |
| stairs | 65 | 0.015 | 0.523 | 0.446 | 0.008 | 0.30 | 0.39 | 13.8 | 18.9 | 13.3 | 0 | 0.28 | 0 / 6 |
| pits | 42 | 0.048 | 0.524 | 0.476 | 0.026 | 0.29 | 0.35 | 16.2 | 19.3 | 14.5 | 4 | 0.20 | 2 / 6 |
