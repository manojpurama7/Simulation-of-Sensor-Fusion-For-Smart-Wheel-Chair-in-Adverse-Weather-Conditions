| Fog level | True alpha [1/m] | True visibility [m] | Runs | Estimated alpha [1/m] | Estimated visibility [m] | RMSE of alpha over time [1/m] | Relative error [%] |
|---|---|---|---|---|---|---|---|
| 0 | 0.000 | clear | 10 | 0.0058 ± 0.0000 | > 300 (clear) | 0.0058 ± 0.0000 |  |
| 1 | 0.030 | 100 | 10 | 0.0293 ± 0.0002 | 102 | 0.0016 ± 0.0001 | -2.4 |
| 2 | 0.060 | 50 | 10 | 0.0600 ± 0.0001 | 50 | 0.0014 ± 0.0001 | +0.1 |
| 3 | 0.100 | 30 | 10 | 0.1014 ± 0.0003 | 30 | 0.0040 ± 0.0007 | +1.4 |
| 4 | 0.200 | 15 | 10 | 0.2091 ± 0.0042 | 14 | 0.0147 ± 0.0025 | +4.5 |

The estimator only sees the degraded LiDAR scan (lost beams and fog echoes); the true fog density is never given to it. Visibility = ln(20) / alpha (meteorological optical range); above 300 m the air counts as clear.
