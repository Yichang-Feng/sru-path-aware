# Phase 0 基线重评

- checkpoint: `model_4000.pt`
- horizon: 90 s,  episodes: 200,  actor: 1

| bucket | n | SR | SR(old rule) | timeout share | SPL | median d_path | p90 d_path | median start dist | median planned len | median travelled | in-goal steps | in-goal speed p50 | longest dwell run p50 / p90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 200 | 0.635 | 0.245 | 0.000 | 0.513 | 0.28 | 0.39 | 15.5 | 19.9 | 15.9 | 7 | 0.11 | 7 / 7 |
| maze | 59 | 0.881 | 0.373 | 0.000 | 0.714 | 0.29 | 0.41 | 14.5 | 17.0 | 17.3 | 7 | 0.10 | 7 / 7 |
| non_maze | 6 | 0.833 | 0.500 | 0.000 | 0.705 | 0.32 | 0.42 | 20.5 | 24.4 | 25.4 | 8 | 0.12 | 7 / 7 |
| stairs | 64 | 0.266 | 0.109 | 0.000 | 0.206 | 0.27 | 0.39 | 16.2 | 21.1 | 13.6 | 0 | 0.11 | 0 / 7 |
| pits | 71 | 0.746 | 0.239 | 0.000 | 0.608 | 0.28 | 0.38 | 14.8 | 18.6 | 15.6 | 7 | 0.11 | 7 / 7 |
