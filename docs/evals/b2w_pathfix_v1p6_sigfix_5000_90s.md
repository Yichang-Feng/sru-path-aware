# Phase 0 基线重评

- checkpoint: `model_5000.pt`
- horizon: 90 s,  episodes: 200,  actor: 1

| bucket | n | SR | SR(old rule) | timeout share | SPL | median d_path | p90 d_path | median start dist | median planned len | median travelled | in-goal steps | in-goal speed p50 | longest dwell run p50 / p90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 200 | 0.790 | 0.575 | 0.005 | 0.599 | 0.27 | 0.36 | 15.6 | 19.5 | 18.9 | 7 | 0.13 | 7 / 7 |
| maze | 43 | 0.884 | 0.674 | 0.000 | 0.663 | 0.27 | 0.34 | 14.4 | 18.9 | 18.9 | 7 | 0.14 | 7 / 7 |
| non_maze | 23 | 1.000 | 0.739 | 0.000 | 0.854 | 0.27 | 0.33 | 18.5 | 19.2 | 19.6 | 9 | 0.11 | 7 / 7 |
| stairs | 55 | 0.618 | 0.382 | 0.018 | 0.457 | 0.28 | 0.42 | 15.8 | 20.7 | 16.4 | 7 | 0.12 | 7 / 7 |
| pits | 79 | 0.797 | 0.608 | 0.000 | 0.589 | 0.27 | 0.36 | 15.4 | 19.8 | 19.2 | 7 | 0.13 | 7 / 7 |
