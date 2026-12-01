# Phase 0 基线重评

- checkpoint: `model_4000.pt`
- horizon: 90 s,  episodes: 401,  actor: 1

| bucket | n | SR | SR(old rule) | timeout share | SPL | median d_path | p90 d_path | median start dist | median planned len | median travelled | in-goal steps | in-goal speed p50 | longest dwell run p50 / p90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 401 | 0.436 | 0.292 | 0.304 | 0.349 | 0.28 | 0.34 | 16.3 | 19.5 | 14.7 | 0 | 0.16 | 0 / 7 |
| maze | 37 | 0.541 | 0.432 | 0.270 | 0.423 | 0.29 | 0.36 | 19.3 | 23.8 | 18.5 | 7 | 0.16 | 7 / 7 |
| non_maze | 40 | 0.700 | 0.450 | 0.150 | 0.574 | 0.28 | 0.33 | 16.7 | 19.4 | 18.4 | 8 | 0.15 | 7 / 7 |
| stairs | 90 | 0.222 | 0.144 | 0.600 | 0.168 | 0.29 | 0.37 | 15.4 | 19.5 | 16.0 | 0 | 0.13 | 0 / 7 |
| pits | 234 | 0.457 | 0.299 | 0.222 | 0.369 | 0.28 | 0.33 | 16.2 | 18.1 | 12.6 | 0 | 0.16 | 0 / 7 |
