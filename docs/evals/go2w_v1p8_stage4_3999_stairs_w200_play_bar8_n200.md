# Phase 0 基线重评

- checkpoint: `model_3999.pt`
- horizon: 90 s,  episodes: 204,  actor: 1

| bucket | n | SR | SR(old rule) | timeout share | SPL | median d_path | p90 d_path | median start dist | median planned len | median travelled | in-goal steps | in-goal speed p50 | longest dwell run p50 / p90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 204 | 0.299 | 0.074 | 0.240 | 0.234 | 0.20 | 0.33 | 16.6 | 21.6 | 13.9 | 0 | 0.11 | 0 / 7 |
| stairs | 204 | 0.299 | 0.074 | 0.240 | 0.234 | 0.20 | 0.33 | 16.6 | 21.6 | 13.9 | 0 | 0.11 | 0 / 7 |
