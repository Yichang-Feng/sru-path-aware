# Phase 0 基线重评

- checkpoint: `model_5999.pt`
- horizon: 90 s,  episodes: 400,  actor: 1

| bucket | n | SR | SR(old rule) | timeout share | SPL | median d_path | p90 d_path | median start dist | median planned len | median travelled | in-goal steps | in-goal speed p50 | longest dwell run p50 / p90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 400 | 0.833 | 0.632 | 0.007 | 0.654 | 0.27 | 0.36 | 15.4 | 19.8 | 18.3 | 7 | 0.11 | 7 / 7 |
| maze | 65 | 0.892 | 0.646 | 0.000 | 0.629 | 0.27 | 0.39 | 15.9 | 22.2 | 21.6 | 7 | 0.12 | 7 / 7 |
| non_maze | 35 | 0.943 | 0.829 | 0.000 | 0.784 | 0.27 | 0.34 | 15.4 | 18.3 | 18.3 | 7 | 0.12 | 7 / 7 |
| stairs | 122 | 0.697 | 0.566 | 0.025 | 0.547 | 0.27 | 0.40 | 14.8 | 18.0 | 15.1 | 7 | 0.11 | 7 / 7 |
| pits | 178 | 0.882 | 0.635 | 0.000 | 0.711 | 0.27 | 0.34 | 15.7 | 19.7 | 18.9 | 7 | 0.11 | 7 / 7 |
