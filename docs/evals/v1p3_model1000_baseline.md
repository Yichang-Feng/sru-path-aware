# Phase 0 基线重评

- checkpoint: `model_1000.pt`
- horizon: 60 s,  episodes: 200,  actor: 1

| bucket | n | SR | SR(old rule) | timeout share | SPL | median d_path | p90 d_path | median start dist | median planned len | median travelled | in-goal steps | in-goal speed p50 | longest dwell run p50 / p90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 200 | 0.180 | 0.680 | 0.565 | 0.079 | 0.45 | 0.97 | 14.9 | 20.3 | 29.2 | 11 | 1.13 | 5 / 8 |
| maze | 49 | 0.245 | 0.755 | 0.510 | 0.116 | 0.45 | 0.95 | 15.0 | 24.9 | 34.0 | 13 | 1.05 | 5 / 8 |
| non_maze | 26 | 0.231 | 1.000 | 0.731 | 0.117 | 0.50 | 1.06 | 11.2 | 19.5 | 37.6 | 18 | 1.09 | 6 / 8 |
| stairs | 18 | 0.000 | 0.222 | 0.778 | 0.000 | 0.45 | 0.78 | 16.7 | 21.8 | 21.0 | 0 | 1.25 | 0 / 5 |
| pits | 107 | 0.168 | 0.645 | 0.514 | 0.067 | 0.44 | 0.94 | 15.0 | 17.7 | 27.3 | 10 | 1.14 | 5 / 8 |
