# Phase 0 基线重评

- checkpoint: `model_3998.pt`
- horizon: 90 s,  episodes: 200,  actor: 1

| bucket | n | SR | SR(old rule) | timeout share | SPL | median d_path | p90 d_path | median start dist | median planned len | median travelled | in-goal steps | in-goal speed p50 | longest dwell run p50 / p90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 200 | 0.515 | 0.320 | 0.150 | 0.389 | 0.17 | 0.30 | 16.8 | 22.5 | 15.5 | 2 | 0.17 | 2 / 2 |
| stairs | 200 | 0.515 | 0.320 | 0.150 | 0.389 | 0.17 | 0.30 | 16.8 | 22.5 | 15.5 | 2 | 0.17 | 2 / 2 |
