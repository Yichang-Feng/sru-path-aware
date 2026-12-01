# Phase 0 基线重评

- checkpoint: `model_4000.pt`
- horizon: 90 s,  episodes: 200,  actor: 1

| bucket | n | SR | SR(old rule) | timeout share | SPL | median d_path | p90 d_path | median start dist | median planned len | median travelled | in-goal steps | in-goal speed p50 | longest dwell run p50 / p90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 200 | 0.840 | 0.825 | 0.040 | 0.652 | 0.27 | 0.35 | 15.6 | 18.7 | 18.2 | 7 | 0.11 | 7 / 7 |
| maze | 32 | 0.938 | 0.969 | 0.000 | 0.703 | 0.27 | 0.38 | 16.0 | 23.6 | 23.4 | 7 | 0.11 | 7 / 7 |
| non_maze | 55 | 0.964 | 0.927 | 0.000 | 0.785 | 0.27 | 0.32 | 12.0 | 15.7 | 14.6 | 7 | 0.12 | 7 / 7 |
| stairs | 12 | 0.250 | 0.250 | 0.667 | 0.165 | 0.28 | 0.39 | 11.2 | 16.9 | 19.3 | 0 | 0.14 | 0 / 7 |
| pits | 101 | 0.812 | 0.792 | 0.000 | 0.621 | 0.27 | 0.35 | 16.8 | 21.4 | 18.7 | 7 | 0.11 | 7 / 7 |
