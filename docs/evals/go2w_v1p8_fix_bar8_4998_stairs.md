# Phase 0 基线重评

- checkpoint: `model_4998.pt`
- horizon: 90 s,  episodes: 200,  actor: 1

| bucket | n | SR | SR(old rule) | timeout share | SPL | median d_path | p90 d_path | median start dist | median planned len | median travelled | in-goal steps | in-goal speed p50 | longest dwell run p50 / p90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 200 | 0.185 | 0.120 | 0.575 | 0.143 | 0.22 | 0.31 | 16.8 | 22.9 | 12.5 | 0 | 0.10 | 0 / 7 |
| stairs | 200 | 0.185 | 0.120 | 0.575 | 0.143 | 0.22 | 0.31 | 16.8 | 22.9 | 12.5 | 0 | 0.10 | 0 / 7 |
