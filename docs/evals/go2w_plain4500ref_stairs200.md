# Phase 0 基线重评

- checkpoint: `model_4500.pt`
- horizon: 90 s,  episodes: 200,  actor: 1

| bucket | n | SR | SR(old rule) | timeout share | SPL | median d_path | p90 d_path | median start dist | median planned len | median travelled | in-goal steps | in-goal speed p50 | longest dwell run p50 / p90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 200 | 0.450 | 0.360 | 0.105 | 0.344 | 0.17 | 0.34 | 15.2 | 22.1 | 16.1 | 0 | 0.15 | 0 / 2 |
| stairs | 200 | 0.450 | 0.360 | 0.105 | 0.344 | 0.17 | 0.34 | 15.2 | 22.1 | 16.1 | 0 | 0.15 | 0 / 2 |
