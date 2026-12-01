# Phase 0 基线重评

- checkpoint: `model_2999.pt`
- horizon: 60 s,  episodes: 200,  actor: 1

| bucket | n | SR | SR(old rule) | timeout share | SPL | median d_path | p90 d_path | median start dist | median planned len | median travelled | in-goal steps | in-goal speed p50 | longest dwell run p50 / p90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 200 | 0.685 | 0.610 | 0.130 | 0.549 | 0.27 | 0.35 | 14.7 | 18.6 | 15.5 | 7 | 0.12 | 7 / 7 |
| maze | 13 | 0.846 | 0.769 | 0.000 | 0.627 | 0.27 | 0.36 | 13.7 | 18.1 | 18.1 | 7 | 0.12 | 7 / 7 |
| non_maze | 40 | 0.975 | 0.875 | 0.000 | 0.784 | 0.27 | 0.34 | 15.2 | 17.5 | 18.3 | 7 | 0.11 | 7 / 7 |
| stairs | 30 | 0.100 | 0.067 | 0.767 | 0.090 | 0.33 | 0.44 | 15.9 | 22.2 | 17.5 | 0 | 0.13 | 0 / 1 |
| pits | 117 | 0.718 | 0.641 | 0.026 | 0.578 | 0.27 | 0.34 | 14.3 | 18.9 | 13.3 | 7 | 0.12 | 7 / 7 |
