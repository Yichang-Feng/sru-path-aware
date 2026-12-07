# Phase 0 基线重评

- checkpoint: `model_4998.pt`
- horizon: 90 s,  episodes: 200,  actor: 1

| bucket | n | SR | SR(old rule) | timeout share | SPL | median d_path | p90 d_path | median start dist | median planned len | median travelled | in-goal steps | in-goal speed p50 | longest dwell run p50 / p90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 200 | 0.025 | 0.140 | 0.680 | 0.015 | 0.23 | 0.31 | 15.8 | 23.1 | 13.3 | 0 | 0.17 | 0 / 3 |
| stairs | 200 | 0.025 | 0.140 | 0.680 | 0.015 | 0.23 | 0.31 | 15.8 | 23.1 | 13.3 | 0 | 0.17 | 0 / 3 |
