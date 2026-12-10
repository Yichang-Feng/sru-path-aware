# Phase 0 基线重评

- checkpoint: `model_4999.pt`
- horizon: 90 s,  episodes: 200,  actor: 1

| bucket | n | SR | SR(old rule) | timeout share | SPL | median d_path | p90 d_path | median start dist | median planned len | median travelled | in-goal steps | in-goal speed p50 | longest dwell run p50 / p90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 200 | 0.455 | 0.360 | 0.125 | 0.321 | 0.18 | 0.35 | 14.6 | 20.8 | 17.1 | 0 | 0.14 | 0 / 2 |
| stairs | 200 | 0.455 | 0.360 | 0.125 | 0.321 | 0.18 | 0.35 | 14.6 | 20.8 | 17.1 | 0 | 0.14 | 0 / 2 |
