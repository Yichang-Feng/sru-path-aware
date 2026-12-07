# Phase 0 基线重评

- checkpoint: `model_4998.pt`
- horizon: 90 s,  episodes: 203,  actor: 1

| bucket | n | SR | SR(old rule) | timeout share | SPL | median d_path | p90 d_path | median start dist | median planned len | median travelled | in-goal steps | in-goal speed p50 | longest dwell run p50 / p90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 203 | 0.222 | 0.133 | 0.502 | 0.179 | 0.24 | 0.32 | 15.6 | 21.4 | 11.9 | 0 | 0.08 | 0 / 7 |
| stairs | 203 | 0.222 | 0.133 | 0.502 | 0.179 | 0.24 | 0.32 | 15.6 | 21.4 | 11.9 | 0 | 0.08 | 0 / 7 |
