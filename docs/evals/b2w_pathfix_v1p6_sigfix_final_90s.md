# Phase 0 基线重评

- checkpoint: `model_5999.pt`
- horizon: 90 s,  episodes: 201,  actor: 1

| bucket | n | SR | SR(old rule) | timeout share | SPL | median d_path | p90 d_path | median start dist | median planned len | median travelled | in-goal steps | in-goal speed p50 | longest dwell run p50 / p90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 201 | 0.806 | 0.597 | 0.005 | 0.612 | 0.27 | 0.35 | 13.8 | 18.9 | 16.0 | 7 | 0.11 | 7 / 7 |
| maze | 34 | 0.824 | 0.618 | 0.000 | 0.674 | 0.27 | 0.33 | 15.4 | 17.7 | 15.4 | 7 | 0.12 | 7 / 7 |
| stairs | 71 | 0.732 | 0.535 | 0.014 | 0.513 | 0.27 | 0.41 | 13.7 | 19.1 | 19.0 | 7 | 0.11 | 7 / 7 |
| pits | 96 | 0.854 | 0.635 | 0.000 | 0.663 | 0.27 | 0.33 | 13.7 | 18.1 | 15.0 | 7 | 0.11 | 7 / 7 |
