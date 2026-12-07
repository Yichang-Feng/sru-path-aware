# Phase 0 基线重评

- checkpoint: `model_3999.pt`
- horizon: 90 s,  episodes: 200,  actor: 1

| bucket | n | SR | SR(old rule) | timeout share | SPL | median d_path | p90 d_path | median start dist | median planned len | median travelled | in-goal steps | in-goal speed p50 | longest dwell run p50 / p90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 200 | 0.225 | 0.090 | 0.605 | 0.186 | 0.27 | 0.34 | 14.5 | 22.3 | 12.8 | 0 | 0.10 | 0 / 7 |
| stairs | 200 | 0.225 | 0.090 | 0.605 | 0.186 | 0.27 | 0.34 | 14.5 | 22.3 | 12.8 | 0 | 0.10 | 0 / 7 |
