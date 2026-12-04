# Phase 0 基线重评

- checkpoint: `model_3000.pt`
- horizon: 90 s,  episodes: 200,  actor: 1

| bucket | n | SR | SR(old rule) | timeout share | SPL | median d_path | p90 d_path | median start dist | median planned len | median travelled | in-goal steps | in-goal speed p50 | longest dwell run p50 / p90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 200 | 0.805 | 0.490 | 0.020 | 0.643 | 0.27 | 0.34 | 16.5 | 20.3 | 18.3 | 7 | 0.13 | 7 / 7 |
| maze | 45 | 0.778 | 0.556 | 0.000 | 0.603 | 0.27 | 0.35 | 16.3 | 23.0 | 16.9 | 7 | 0.12 | 7 / 7 |
| non_maze | 34 | 1.000 | 0.559 | 0.000 | 0.865 | 0.27 | 0.33 | 13.1 | 15.1 | 15.2 | 7 | 0.12 | 7 / 7 |
| stairs | 29 | 0.655 | 0.483 | 0.034 | 0.467 | 0.29 | 0.41 | 14.6 | 18.7 | 16.6 | 7 | 0.13 | 7 / 7 |
| pits | 92 | 0.793 | 0.435 | 0.033 | 0.635 | 0.27 | 0.32 | 17.3 | 21.7 | 19.7 | 7 | 0.13 | 7 / 7 |
