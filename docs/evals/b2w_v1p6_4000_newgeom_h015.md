# Phase 0 基线重评

- checkpoint: `model_4000.pt`
- horizon: 90 s,  episodes: 200,  actor: 1

| bucket | n | SR | SR(old rule) | timeout share | SPL | median d_path | p90 d_path | median start dist | median planned len | median travelled | in-goal steps | in-goal speed p50 | longest dwell run p50 / p90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 200 | 0.770 | 0.280 | 0.000 | 0.581 | 0.28 | 0.40 | 14.8 | 19.8 | 18.4 | 7 | 0.11 | 7 / 7 |
| maze | 29 | 0.862 | 0.241 | 0.000 | 0.662 | 0.28 | 0.38 | 12.9 | 14.9 | 15.9 | 8 | 0.11 | 7 / 7 |
| non_maze | 29 | 0.862 | 0.345 | 0.000 | 0.713 | 0.28 | 0.36 | 13.3 | 18.2 | 17.7 | 7 | 0.11 | 7 / 8 |
| stairs | 35 | 0.686 | 0.314 | 0.000 | 0.441 | 0.28 | 0.41 | 17.1 | 25.2 | 23.1 | 7 | 0.11 | 7 / 7 |
| pits | 107 | 0.748 | 0.262 | 0.000 | 0.570 | 0.29 | 0.40 | 15.6 | 19.9 | 17.8 | 7 | 0.11 | 7 / 7 |
