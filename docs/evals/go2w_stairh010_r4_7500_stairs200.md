# Phase 0 基线重评

- checkpoint: `model_7500.pt`
- horizon: 90 s,  episodes: 202,  actor: 1

| bucket | n | SR | SR(old rule) | timeout share | SPL | median d_path | p90 d_path | median start dist | median planned len | median travelled | in-goal steps | in-goal speed p50 | longest dwell run p50 / p90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 202 | 0.252 | 0.262 | 0.228 | 0.170 | 0.20 | 0.37 | 14.9 | 22.5 | 16.3 | 0 | 0.17 | 0 / 2 |
| stairs | 202 | 0.252 | 0.262 | 0.228 | 0.170 | 0.20 | 0.37 | 14.9 | 22.5 | 16.3 | 0 | 0.17 | 0 / 2 |
