# Phase 0 基线重评

- checkpoint: `model_4000.pt`
- horizon: 60 s,  episodes: 200,  actor: 1

| bucket | n | SR | SR(old rule) | timeout share | SPL | median d_path | p90 d_path | median start dist | median planned len | median travelled | in-goal steps | in-goal speed p50 | longest dwell run p50 / p90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 200 | 0.475 | 0.210 | 0.000 | 0.381 | 0.27 | 0.35 | 15.2 | 20.2 | 10.4 | 6 | 0.12 | 4 / 7 |
| maze | 63 | 0.397 | 0.190 | 0.000 | 0.323 | 0.27 | 0.34 | 15.1 | 20.5 | 8.7 | 0 | 0.11 | 0 / 7 |
| stairs | 48 | 0.396 | 0.188 | 0.000 | 0.292 | 0.28 | 0.41 | 15.1 | 19.8 | 9.7 | 0 | 0.12 | 0 / 7 |
| pits | 89 | 0.573 | 0.236 | 0.000 | 0.470 | 0.27 | 0.35 | 16.0 | 19.3 | 12.8 | 7 | 0.11 | 7 / 7 |
