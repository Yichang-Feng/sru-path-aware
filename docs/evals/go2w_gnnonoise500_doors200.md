# Phase 0 基线重评

- checkpoint: `model_4500.pt`
- horizon: 90 s,  episodes: 200,  actor: 1

| bucket | n | SR | SR(old rule) | timeout share | SPL | median d_path | p90 d_path | median start dist | median planned len | median travelled | in-goal steps | in-goal speed p50 | longest dwell run p50 / p90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 200 | 0.990 | 0.490 | 0.000 | 0.922 | 0.14 | 0.21 | 10.6 | 11.4 | 11.5 | 2 | 0.14 | 2 / 2 |
| doors | 200 | 0.990 | 0.490 | 0.000 | 0.922 | 0.14 | 0.21 | 10.6 | 11.4 | 11.5 | 2 | 0.14 | 2 / 2 |
