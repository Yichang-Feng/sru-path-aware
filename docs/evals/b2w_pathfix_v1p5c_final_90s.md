# Phase 0 基线重评

- checkpoint: `model_2999.pt`
- horizon: 90 s,  episodes: 200,  actor: 1

| bucket | n | SR | SR(old rule) | timeout share | SPL | median d_path | p90 d_path | median start dist | median planned len | median travelled | in-goal steps | in-goal speed p50 | longest dwell run p50 / p90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 200 | 0.765 | 0.615 | 0.060 | 0.581 | 0.28 | 0.36 | 16.3 | 20.7 | 18.4 | 7 | 0.13 | 7 / 7 |
| maze | 65 | 0.877 | 0.677 | 0.015 | 0.624 | 0.28 | 0.42 | 15.8 | 23.5 | 20.9 | 7 | 0.13 | 7 / 7 |
| stairs | 19 | 0.316 | 0.316 | 0.579 | 0.209 | 0.30 | 0.37 | 11.7 | 22.4 | 15.2 | 0 | 0.15 | 0 / 7 |
| pits | 116 | 0.776 | 0.629 | 0.000 | 0.618 | 0.27 | 0.33 | 16.9 | 20.1 | 17.9 | 7 | 0.13 | 7 / 7 |
