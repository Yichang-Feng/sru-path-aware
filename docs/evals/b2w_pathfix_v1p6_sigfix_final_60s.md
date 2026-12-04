# Phase 0 基线重评

- checkpoint: `model_5999.pt`
- horizon: 60 s,  episodes: 201,  actor: 1

| bucket | n | SR | SR(old rule) | timeout share | SPL | median d_path | p90 d_path | median start dist | median planned len | median travelled | in-goal steps | in-goal speed p50 | longest dwell run p50 / p90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 201 | 0.871 | 0.667 | 0.025 | 0.670 | 0.27 | 0.36 | 14.8 | 19.9 | 18.1 | 7 | 0.12 | 7 / 7 |
| maze | 31 | 0.806 | 0.516 | 0.032 | 0.581 | 0.28 | 0.36 | 11.2 | 13.8 | 14.5 | 7 | 0.11 | 7 / 7 |
| non_maze | 41 | 0.902 | 0.683 | 0.024 | 0.729 | 0.27 | 0.35 | 16.5 | 20.3 | 18.8 | 7 | 0.11 | 7 / 7 |
| stairs | 54 | 0.833 | 0.648 | 0.056 | 0.631 | 0.28 | 0.42 | 14.1 | 18.0 | 16.0 | 7 | 0.11 | 7 / 7 |
| pits | 75 | 0.907 | 0.733 | 0.000 | 0.702 | 0.27 | 0.34 | 15.8 | 21.5 | 20.0 | 7 | 0.12 | 7 / 7 |
