# Phase 0 基线重评

- checkpoint: `model_2000.pt`
- horizon: 90 s,  episodes: 200,  actor: 1

| bucket | n | SR | SR(old rule) | timeout share | SPL | median d_path | p90 d_path | median start dist | median planned len | median travelled | in-goal steps | in-goal speed p50 | longest dwell run p50 / p90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 200 | 0.770 | 0.390 | 0.000 | 0.632 | 0.27 | 0.38 | 15.4 | 19.2 | 17.9 | 8 | 0.13 | 7 / 7 |
| maze | 52 | 0.769 | 0.288 | 0.000 | 0.631 | 0.27 | 0.37 | 14.3 | 19.6 | 17.9 | 8 | 0.13 | 7 / 8 |
| non_maze | 20 | 0.800 | 0.350 | 0.000 | 0.663 | 0.27 | 0.40 | 16.1 | 21.3 | 19.3 | 8 | 0.13 | 7 / 7 |
| stairs | 38 | 0.605 | 0.421 | 0.000 | 0.461 | 0.28 | 0.46 | 14.2 | 23.5 | 19.1 | 7 | 0.13 | 7 / 7 |
| pits | 90 | 0.833 | 0.444 | 0.000 | 0.698 | 0.27 | 0.37 | 16.0 | 18.2 | 17.6 | 8 | 0.14 | 7 / 7 |
