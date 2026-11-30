# Phase 0 基线重评

- checkpoint: `model_3999.pt`
- horizon: 60 s,  episodes: 200,  actor: 1

| bucket | n | SR | SR(old rule) | timeout share | SPL | median d_path | p90 d_path | median start dist | median planned len | median travelled | in-goal steps | in-goal speed p50 | longest dwell run p50 / p90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 200 | 0.755 | 0.550 | 0.110 | 0.597 | 0.28 | 0.39 | 16.3 | 21.2 | 18.9 | 7 | 0.13 | 7 / 7 |
| maze | 86 | 0.826 | 0.593 | 0.058 | 0.611 | 0.29 | 0.45 | 15.7 | 22.3 | 20.1 | 7 | 0.14 | 7 / 7 |
| non_maze | 15 | 1.000 | 0.733 | 0.000 | 0.870 | 0.27 | 0.36 | 17.3 | 18.0 | 18.7 | 7 | 0.13 | 7 / 8 |
| stairs | 32 | 0.312 | 0.250 | 0.500 | 0.272 | 0.29 | 0.43 | 14.9 | 19.3 | 14.7 | 0 | 0.13 | 0 / 7 |
| pits | 67 | 0.821 | 0.597 | 0.015 | 0.672 | 0.27 | 0.35 | 17.5 | 22.0 | 19.2 | 7 | 0.12 | 7 / 7 |
