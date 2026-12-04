# Phase 0 基线重评

- checkpoint: `model_5999.pt`
- horizon: 90 s,  episodes: 401,  actor: 1

| bucket | n | SR | SR(old rule) | timeout share | SPL | median d_path | p90 d_path | median start dist | median planned len | median travelled | in-goal steps | in-goal speed p50 | longest dwell run p50 / p90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 401 | 0.890 | 0.663 | 0.010 | 0.690 | 0.27 | 0.36 | 15.9 | 20.6 | 19.4 | 7 | 0.11 | 7 / 7 |
| maze | 130 | 0.900 | 0.700 | 0.008 | 0.658 | 0.27 | 0.39 | 15.8 | 20.8 | 19.9 | 7 | 0.11 | 7 / 7 |
| non_maze | 69 | 1.000 | 0.754 | 0.000 | 0.866 | 0.27 | 0.33 | 15.2 | 16.4 | 17.2 | 7 | 0.12 | 7 / 7 |
| stairs | 75 | 0.813 | 0.587 | 0.013 | 0.590 | 0.27 | 0.42 | 15.5 | 20.1 | 19.2 | 7 | 0.11 | 7 / 7 |
| pits | 127 | 0.866 | 0.622 | 0.016 | 0.687 | 0.27 | 0.35 | 16.1 | 21.8 | 19.4 | 7 | 0.12 | 7 / 7 |
