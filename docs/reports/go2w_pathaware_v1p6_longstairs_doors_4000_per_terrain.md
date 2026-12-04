# 分地形 / 坡度分档评测（Go2W v1.6 longstairs+doors model_4000, 400 ep x 48 envs, 90 s）

- episodes: 400
- records: `/home/yichangfeng/sru-path-aware/docs/evals/go2w_pathaware_v1p6_longstairs_doors_4000_90s_48env.json`

## 按 tile 分类

| bucket | n | SR | timeout share | freeze_frac(median) | d_path(median, m) | max dwell run(median) | in-goal speed p50 | dir_z_max(median) |
|---|---|---|---|---|---|---|---|---|
| all | 400 | 0.757 | 0.058 | 0.043 | 0.13 | 7 | 0.08 | 0.00 |
| doors | 80 | 0.887 | 0.000 | 0.048 | 0.13 | 7 | 0.07 | 0.00 |
| maze | 107 | 0.776 | 0.019 | 0.031 | 0.14 | 7 | 0.10 | 0.00 |
| non_maze | 23 | 0.913 | 0.000 | 0.050 | 0.11 | 7 | 0.07 | 0.00 |
| pits | 150 | 0.820 | 0.020 | 0.048 | 0.12 | 7 | 0.07 | 0.00 |
| stairs | 40 | 0.125 | 0.450 | 0.041 | 0.17 | 0 | 0.11 | 0.52 |

## 按计划路径最陡段 dir_z_max 分档

| bucket | n | SR | timeout share | freeze_frac(median) | d_path(median, m) | max dwell run(median) | in-goal speed p50 | dir_z_max(median) |
|---|---|---|---|---|---|---|---|---|
| dir_z < 0.2 | 370 | 0.819 | 0.016 | 0.043 | 0.13 | 7 | 0.08 | 0.00 |
| 0.2 <= dir_z < 0.35 | 1 | 0.000 | 0.000 | 0.000 | 0.17 | 0 | nan | 0.21 |
| dir_z >= 0.35 | 29 | 0.000 | 0.586 | 0.782 | 0.19 | 0 | nan | 0.52 |

## 按计划路径净爬升 dz_net 分档

| bucket | n | SR | timeout share | freeze_frac(median) | d_path(median, m) | max dwell run(median) | in-goal speed p50 | dir_z_max(median) |
|---|---|---|---|---|---|---|---|---|
| dz_net >= 0.2（上坡） | 30 | 0.000 | 0.600 | 0.785 | 0.19 | 0 | nan | 0.52 |
| -0.2 < dz_net < 0.2（平） | 370 | 0.819 | 0.014 | 0.043 | 0.13 | 7 | 0.08 | 0.00 |
| dz_net <= -0.2（下坡） | 0 | - | - | - | - | - | - |

## 楼梯专项

- stairs tile: n=40, SR=0.125
- dir_z >= 0.35（全部地形）: n=29, SR=0.000
- stairs tile 且 dir_z >= 0.35: n=29, SR=0.000
- stairs tile 且 dz_net <= -0.2（下楼梯）: n=0, SR=nan

