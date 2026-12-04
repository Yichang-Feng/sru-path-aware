# Phase 0 基线重评

- checkpoint: `model_4000.pt`
- horizon: 90 s,  episodes: 200,  actor: 1

| bucket | n | SR | SR(old rule) | timeout share | SPL | median d_path | p90 d_path | median start dist | median planned len | median travelled | in-goal steps | in-goal speed p50 | longest dwell run p50 / p90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 200 | 0.005 | 0.015 | 0.930 | 0.005 | 0.18 | 0.23 | 14.2 | 19.0 | 1.5 | 0 | 0.04 | 0 / 0 |
| maze | 52 | 0.000 | 0.000 | 0.981 | 0.000 | 0.16 | 0.26 | 18.0 | 23.8 | 1.5 | 0 | nan | 0 / 0 |
| non_maze | 43 | 0.000 | 0.047 | 0.907 | 0.000 | 0.14 | 0.24 | 16.8 | 20.1 | 1.4 | 0 | 0.03 | 0 / 0 |
| stairs | 29 | 0.034 | 0.000 | 0.931 | 0.033 | 0.20 | 0.27 | 15.3 | 21.6 | 1.8 | 0 | 0.14 | 0 / 0 |
| pits | 66 | 0.000 | 0.015 | 0.924 | 0.000 | 0.19 | 0.23 | 12.3 | 14.7 | 1.7 | 0 | 0.04 | 0 / 0 |
| doors | 10 | 0.000 | 0.000 | 0.800 | 0.000 | 0.11 | 0.14 | 9.8 | 10.6 | 0.9 | 0 | nan | 0 / 0 |
