# Phase 0 基线重评

- checkpoint: `model_4000.pt`
- horizon: 90 s,  episodes: 402,  actor: 1

| bucket | n | SR | SR(old rule) | timeout share | SPL | median d_path | p90 d_path | median start dist | median planned len | median travelled | in-goal steps | in-goal speed p50 | longest dwell run p50 / p90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 402 | 0.784 | 0.306 | 0.002 | 0.605 | 0.29 | 0.40 | 15.2 | 19.7 | 18.5 | 7 | 0.11 | 7 / 7 |
| maze | 86 | 0.791 | 0.302 | 0.012 | 0.581 | 0.29 | 0.41 | 13.7 | 19.2 | 17.9 | 7 | 0.11 | 7 / 7 |
| non_maze | 66 | 0.909 | 0.273 | 0.000 | 0.769 | 0.28 | 0.38 | 15.6 | 18.5 | 18.2 | 7 | 0.10 | 7 / 7 |
| stairs | 127 | 0.709 | 0.346 | 0.000 | 0.523 | 0.29 | 0.46 | 13.3 | 19.0 | 16.8 | 7 | 0.12 | 7 / 7 |
| pits | 123 | 0.789 | 0.285 | 0.000 | 0.617 | 0.28 | 0.38 | 17.1 | 22.2 | 19.6 | 7 | 0.10 | 7 / 7 |
