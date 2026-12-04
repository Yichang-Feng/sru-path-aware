# Phase 0 基线重评

- checkpoint: `model_4000.pt`
- horizon: 60 s,  episodes: 200,  actor: 1

| bucket | n | SR | SR(old rule) | timeout share | SPL | median d_path | p90 d_path | median start dist | median planned len | median travelled | in-goal steps | in-goal speed p50 | longest dwell run p50 / p90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 200 | 0.780 | 0.360 | 0.000 | 0.606 | 0.29 | 0.41 | 13.7 | 17.3 | 16.1 | 7 | 0.11 | 7 / 7 |
| maze | 71 | 0.775 | 0.380 | 0.000 | 0.588 | 0.28 | 0.41 | 15.3 | 19.5 | 15.9 | 7 | 0.11 | 7 / 7 |
| non_maze | 51 | 0.961 | 0.392 | 0.000 | 0.790 | 0.28 | 0.37 | 13.6 | 15.8 | 16.3 | 8 | 0.11 | 7 / 8 |
| stairs | 58 | 0.569 | 0.310 | 0.000 | 0.405 | 0.31 | 0.52 | 11.7 | 18.4 | 15.8 | 7 | 0.11 | 7 / 7 |
| pits | 20 | 0.950 | 0.350 | 0.000 | 0.790 | 0.28 | 0.36 | 15.8 | 17.4 | 16.8 | 7 | 0.10 | 7 / 7 |
