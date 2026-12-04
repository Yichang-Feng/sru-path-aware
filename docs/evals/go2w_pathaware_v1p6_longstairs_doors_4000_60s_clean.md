# Phase 0 基线重评

- checkpoint: `model_4000.pt`
- horizon: 60 s,  episodes: 200,  actor: 1

| bucket | n | SR | SR(old rule) | timeout share | SPL | median d_path | p90 d_path | median start dist | median planned len | median travelled | in-goal steps | in-goal speed p50 | longest dwell run p50 / p90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 200 | 0.815 | 0.685 | 0.045 | 0.685 | 0.14 | 0.24 | 16.5 | 20.1 | 18.0 | 7 | 0.08 | 7 / 7 |
| maze | 82 | 0.854 | 0.744 | 0.000 | 0.704 | 0.13 | 0.24 | 17.8 | 22.3 | 20.5 | 7 | 0.09 | 7 / 7 |
| non_maze | 29 | 0.931 | 0.655 | 0.000 | 0.835 | 0.13 | 0.23 | 17.7 | 20.0 | 19.8 | 7 | 0.08 | 7 / 7 |
| stairs | 14 | 0.143 | 0.143 | 0.643 | 0.121 | 0.19 | 0.22 | 17.5 | 21.8 | 10.2 | 0 | 0.14 | 0 / 5 |
| pits | 75 | 0.853 | 0.733 | 0.000 | 0.711 | 0.14 | 0.23 | 13.2 | 17.3 | 16.1 | 7 | 0.09 | 7 / 7 |
