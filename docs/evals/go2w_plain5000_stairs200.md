# Phase 0 基线重评

- checkpoint: `model_4999.pt`
- horizon: 90 s,  episodes: 200,  actor: 1

| bucket | n | SR | SR(old rule) | timeout share | SPL | median d_path | p90 d_path | median start dist | median planned len | median travelled | in-goal steps | in-goal speed p50 | longest dwell run p50 / p90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 200 | 0.435 | 0.365 | 0.150 | 0.328 | 0.18 | 0.32 | 14.9 | 20.7 | 15.0 | 0 | 0.17 | 0 / 2 |
| stairs | 200 | 0.435 | 0.365 | 0.150 | 0.328 | 0.18 | 0.32 | 14.9 | 20.7 | 15.0 | 0 | 0.17 | 0 / 2 |
