# Phase 0 基线重评

- checkpoint: `model_4500.pt`
- horizon: 90 s,  episodes: 200,  actor: 1

| bucket | n | SR | SR(old rule) | timeout share | SPL | median d_path | p90 d_path | median start dist | median planned len | median travelled | in-goal steps | in-goal speed p50 | longest dwell run p50 / p90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 200 | 0.975 | 0.805 | 0.000 | 0.872 | 0.14 | 0.19 | 10.5 | 11.4 | 11.7 | 5 | 0.15 | 2 / 2 |
| doors | 200 | 0.975 | 0.805 | 0.000 | 0.872 | 0.14 | 0.19 | 10.5 | 11.4 | 11.7 | 5 | 0.15 | 2 / 2 |
