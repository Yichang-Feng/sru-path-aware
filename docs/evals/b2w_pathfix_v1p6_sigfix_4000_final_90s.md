# Phase 0 基线重评

- checkpoint: `model_4000.pt`
- horizon: 90 s,  episodes: 200,  actor: 1

| bucket | n | SR | SR(old rule) | timeout share | SPL | median d_path | p90 d_path | median start dist | median planned len | median travelled | in-goal steps | in-goal speed p50 | longest dwell run p50 / p90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 200 | 0.700 | 0.295 | 0.000 | 0.542 | 0.29 | 0.42 | 14.4 | 19.8 | 17.8 | 7 | 0.11 | 7 / 7 |
| maze | 16 | 0.938 | 0.062 | 0.000 | 0.785 | 0.30 | 0.44 | 18.9 | 21.3 | 21.8 | 7 | 0.11 | 7 / 8 |
| non_maze | 12 | 0.917 | 0.333 | 0.000 | 0.781 | 0.28 | 0.39 | 11.4 | 13.4 | 13.3 | 7 | 0.11 | 7 / 7 |
| stairs | 102 | 0.549 | 0.304 | 0.000 | 0.400 | 0.30 | 0.46 | 13.2 | 18.0 | 16.1 | 7 | 0.12 | 7 / 7 |
| pits | 70 | 0.829 | 0.329 | 0.000 | 0.654 | 0.28 | 0.39 | 16.6 | 22.6 | 21.3 | 7 | 0.11 | 7 / 7 |
