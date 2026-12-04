# Phase 0 基线重评

- checkpoint: `model_4000.pt`
- horizon: 90 s,  episodes: 200,  actor: 1

| bucket | n | SR | SR(old rule) | timeout share | SPL | median d_path | p90 d_path | median start dist | median planned len | median travelled | in-goal steps | in-goal speed p50 | longest dwell run p50 / p90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 200 | 0.730 | 0.295 | 0.000 | 0.566 | 0.28 | 0.40 | 15.0 | 19.1 | 17.8 | 7 | 0.11 | 7 / 7 |
| maze | 59 | 0.729 | 0.339 | 0.000 | 0.491 | 0.30 | 0.44 | 16.3 | 22.7 | 22.0 | 7 | 0.12 | 7 / 7 |
| non_maze | 27 | 0.852 | 0.185 | 0.000 | 0.744 | 0.28 | 0.37 | 11.6 | 13.1 | 13.5 | 7 | 0.10 | 7 / 7 |
| stairs | 57 | 0.544 | 0.333 | 0.000 | 0.412 | 0.27 | 0.41 | 14.7 | 17.5 | 13.2 | 7 | 0.12 | 7 / 7 |
| pits | 57 | 0.860 | 0.263 | 0.000 | 0.714 | 0.27 | 0.37 | 14.4 | 17.9 | 17.1 | 7 | 0.10 | 7 / 7 |
