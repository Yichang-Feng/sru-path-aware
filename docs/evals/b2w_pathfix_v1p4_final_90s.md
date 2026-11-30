# Phase 0 基线重评

- checkpoint: `model_3999.pt`
- horizon: 90 s,  episodes: 200,  actor: 1

| bucket | n | SR | SR(old rule) | timeout share | SPL | median d_path | p90 d_path | median start dist | median planned len | median travelled | in-goal steps | in-goal speed p50 | longest dwell run p50 / p90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 200 | 0.815 | 0.635 | 0.050 | 0.638 | 0.28 | 0.39 | 14.6 | 19.2 | 17.6 | 7 | 0.12 | 7 / 7 |
| maze | 60 | 0.883 | 0.733 | 0.050 | 0.666 | 0.28 | 0.41 | 13.3 | 17.8 | 18.8 | 7 | 0.12 | 7 / 7 |
| non_maze | 44 | 0.886 | 0.795 | 0.045 | 0.745 | 0.27 | 0.38 | 16.3 | 20.9 | 18.5 | 7 | 0.12 | 7 / 7 |
| stairs | 15 | 0.333 | 0.267 | 0.267 | 0.254 | 0.31 | 0.44 | 16.2 | 21.3 | 18.6 | 0 | 0.09 | 0 / 7 |
| pits | 81 | 0.815 | 0.543 | 0.012 | 0.631 | 0.27 | 0.38 | 14.5 | 18.7 | 15.8 | 7 | 0.12 | 7 / 7 |
