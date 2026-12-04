# Phase 0 基线重评

- checkpoint: `model_4000.pt`
- horizon: 90 s,  episodes: 200,  actor: 1

| bucket | n | SR | SR(old rule) | timeout share | SPL | median d_path | p90 d_path | median start dist | median planned len | median travelled | in-goal steps | in-goal speed p50 | longest dwell run p50 / p90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 200 | 0.690 | 0.200 | 0.000 | 0.531 | 0.28 | 0.39 | 13.8 | 19.6 | 15.2 | 7 | 0.11 | 7 / 7 |
| maze | 58 | 0.707 | 0.241 | 0.000 | 0.504 | 0.28 | 0.42 | 16.4 | 25.6 | 19.4 | 7 | 0.12 | 7 / 7 |
| non_maze | 24 | 0.833 | 0.208 | 0.000 | 0.679 | 0.28 | 0.38 | 11.3 | 16.2 | 14.8 | 8 | 0.12 | 7 / 8 |
| stairs | 60 | 0.583 | 0.167 | 0.000 | 0.444 | 0.28 | 0.39 | 13.2 | 19.1 | 14.4 | 7 | 0.10 | 7 / 7 |
| pits | 58 | 0.724 | 0.190 | 0.000 | 0.588 | 0.28 | 0.38 | 12.9 | 15.8 | 13.2 | 7 | 0.11 | 7 / 7 |
