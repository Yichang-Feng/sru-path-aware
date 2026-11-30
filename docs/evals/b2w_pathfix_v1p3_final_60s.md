# Phase 0 基线重评

- checkpoint: `model_3999.pt`
- horizon: 60 s,  episodes: 200,  actor: 1

| bucket | n | SR | SR(old rule) | timeout share | SPL | median d_path | p90 d_path | median start dist | median planned len | median travelled | in-goal steps | in-goal speed p50 | longest dwell run p50 / p90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 200 | 0.080 | 0.660 | 0.760 | 0.054 | 0.29 | 0.36 | 15.1 | 20.5 | 22.0 | 9 | 0.28 | 5 / 7 |
| maze | 31 | 0.065 | 0.774 | 0.742 | 0.047 | 0.29 | 0.36 | 16.7 | 25.3 | 24.6 | 9 | 0.35 | 6 / 7 |
| stairs | 51 | 0.039 | 0.255 | 0.745 | 0.032 | 0.30 | 0.40 | 14.6 | 18.8 | 15.4 | 0 | 0.21 | 0 / 6 |
| pits | 118 | 0.102 | 0.805 | 0.771 | 0.065 | 0.28 | 0.34 | 15.6 | 21.5 | 23.6 | 11 | 0.27 | 5 / 7 |
