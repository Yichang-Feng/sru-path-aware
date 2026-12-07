# Phase 0 基线重评

- checkpoint: `model_2999.pt`
- horizon: 90 s,  episodes: 200,  actor: 1

| bucket | n | SR | SR(old rule) | timeout share | SPL | median d_path | p90 d_path | median start dist | median planned len | median travelled | in-goal steps | in-goal speed p50 | longest dwell run p50 / p90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 200 | 0.180 | 0.095 | 0.615 | 0.149 | 0.31 | 0.40 | 17.5 | 25.2 | 15.7 | 0 | 0.11 | 0 / 7 |
| stairs | 200 | 0.180 | 0.095 | 0.615 | 0.149 | 0.31 | 0.40 | 17.5 | 25.2 | 15.7 | 0 | 0.11 | 0 / 7 |
