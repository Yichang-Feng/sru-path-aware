# Phase 0 基线重评

- checkpoint: `model_3999.pt`
- horizon: 90 s,  episodes: 200,  actor: 1

| bucket | n | SR | SR(old rule) | timeout share | SPL | median d_path | p90 d_path | median start dist | median planned len | median travelled | in-goal steps | in-goal speed p50 | longest dwell run p50 / p90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 200 | 0.270 | 0.080 | 0.685 | 0.211 | 0.28 | 0.36 | 15.3 | 20.5 | 16.8 | 0 | 0.09 | 0 / 7 |
| stairs | 200 | 0.270 | 0.080 | 0.685 | 0.211 | 0.28 | 0.36 | 15.3 | 20.5 | 16.8 | 0 | 0.09 | 0 / 7 |
