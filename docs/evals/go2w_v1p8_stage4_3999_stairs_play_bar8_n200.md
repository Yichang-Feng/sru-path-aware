# Phase 0 基线重评

- checkpoint: `model_3999.pt`
- horizon: 90 s,  episodes: 200,  actor: 1

| bucket | n | SR | SR(old rule) | timeout share | SPL | median d_path | p90 d_path | median start dist | median planned len | median travelled | in-goal steps | in-goal speed p50 | longest dwell run p50 / p90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 200 | 0.220 | 0.055 | 0.585 | 0.172 | 0.23 | 0.32 | 14.6 | 23.5 | 15.9 | 0 | 0.11 | 0 / 7 |
| stairs | 200 | 0.220 | 0.055 | 0.585 | 0.172 | 0.23 | 0.32 | 14.6 | 23.5 | 15.9 | 0 | 0.11 | 0 / 7 |
