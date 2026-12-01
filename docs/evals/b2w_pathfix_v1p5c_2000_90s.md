# Phase 0 基线重评

- checkpoint: `model_2000.pt`
- horizon: 90 s,  episodes: 200,  actor: 1

| bucket | n | SR | SR(old rule) | timeout share | SPL | median d_path | p90 d_path | median start dist | median planned len | median travelled | in-goal steps | in-goal speed p50 | longest dwell run p50 / p90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 200 | 0.695 | 0.690 | 0.075 | 0.519 | 0.27 | 0.37 | 15.7 | 21.0 | 17.8 | 9 | 0.16 | 7 / 7 |
| maze | 45 | 0.822 | 0.800 | 0.000 | 0.563 | 0.29 | 0.44 | 15.7 | 22.5 | 21.4 | 14 | 0.17 | 7 / 7 |
| non_maze | 59 | 0.898 | 0.881 | 0.000 | 0.727 | 0.27 | 0.37 | 15.6 | 17.6 | 18.7 | 11 | 0.16 | 7 / 7 |
| stairs | 22 | 0.136 | 0.182 | 0.636 | 0.073 | 0.36 | 0.50 | 14.4 | 21.4 | 14.7 | 0 | 0.16 | 0 / 7 |
| pits | 74 | 0.622 | 0.622 | 0.014 | 0.458 | 0.27 | 0.33 | 16.1 | 21.6 | 13.9 | 8 | 0.17 | 7 / 7 |
