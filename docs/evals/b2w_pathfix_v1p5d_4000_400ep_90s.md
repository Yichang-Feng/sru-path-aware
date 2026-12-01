# Phase 0 基线重评

- checkpoint: `model_4000.pt`
- horizon: 90 s,  episodes: 400,  actor: 1

| bucket | n | SR | SR(old rule) | timeout share | SPL | median d_path | p90 d_path | median start dist | median planned len | median travelled | in-goal steps | in-goal speed p50 | longest dwell run p50 / p90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 400 | 0.833 | 0.828 | 0.075 | 0.646 | 0.27 | 0.34 | 15.1 | 19.2 | 18.8 | 7 | 0.12 | 7 / 7 |
| maze | 56 | 0.875 | 0.875 | 0.000 | 0.636 | 0.28 | 0.37 | 14.5 | 19.7 | 19.0 | 7 | 0.12 | 7 / 7 |
| non_maze | 91 | 0.956 | 0.945 | 0.000 | 0.797 | 0.27 | 0.32 | 14.7 | 16.4 | 17.1 | 7 | 0.12 | 7 / 7 |
| stairs | 49 | 0.327 | 0.306 | 0.571 | 0.247 | 0.28 | 0.36 | 13.9 | 21.3 | 20.1 | 0 | 0.11 | 0 / 7 |
| pits | 204 | 0.887 | 0.887 | 0.010 | 0.677 | 0.27 | 0.33 | 16.1 | 20.6 | 20.0 | 7 | 0.12 | 7 / 7 |
