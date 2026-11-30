# Phase 0 基线重评

- checkpoint: `model_2000.pt`
- horizon: 90 s,  episodes: 200,  actor: 1

| bucket | n | SR | SR(old rule) | timeout share | SPL | median d_path | p90 d_path | median start dist | median planned len | median travelled | in-goal steps | in-goal speed p50 | longest dwell run p50 / p90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 200 | 0.730 | 0.690 | 0.105 | 0.552 | 0.28 | 0.41 | 16.4 | 20.2 | 18.6 | 7 | 0.14 | 7 / 7 |
| maze | 82 | 0.793 | 0.768 | 0.049 | 0.527 | 0.30 | 0.45 | 12.6 | 18.7 | 17.2 | 8 | 0.14 | 7 / 7 |
| non_maze | 48 | 0.875 | 0.792 | 0.000 | 0.750 | 0.27 | 0.37 | 18.4 | 20.7 | 20.2 | 9 | 0.14 | 7 / 7 |
| stairs | 37 | 0.351 | 0.297 | 0.459 | 0.273 | 0.30 | 0.43 | 14.6 | 18.4 | 17.0 | 0 | 0.14 | 0 / 7 |
| pits | 33 | 0.788 | 0.788 | 0.000 | 0.641 | 0.26 | 0.36 | 19.6 | 23.8 | 21.0 | 7 | 0.14 | 7 / 7 |
