| What | Mean [ms] | Runs | Budget [ms] | Share of budget [%] |
|---|---|---|---|---|
| LiDAR only: LiDAR update | 3.10 ± 0.34 | 50 | 66.7 | 4.6 |
| LiDAR only, weather-adaptive: LiDAR update | 3.30 ± 0.33 | 50 | 66.7 | 4.9 |
| Radar only: radar update | 3.88 ± 0.17 | 50 | 250.0 | 1.6 |
| Fusion, equal weights: LiDAR update | 3.05 ± 0.34 | 50 | 66.7 | 4.6 |
| Fusion, equal weights: radar update | 3.86 ± 0.17 | 50 | 250.0 | 1.5 |
| Fusion, weather-adaptive: LiDAR update | 3.33 ± 0.31 | 50 | 66.7 | 5.0 |
| Fusion, weather-adaptive: radar update | 3.82 ± 0.09 | 50 | 250.0 | 1.5 |
| Fusion, weather-adaptive: fog density estimated by the chair: LiDAR update | 3.36 ± 0.34 | 50 | 66.7 | 5.0 |
| Fusion, weather-adaptive: fog density estimated by the chair: radar update | 3.86 ± 0.17 | 50 | 250.0 | 1.5 |
| Fusion, weather-adaptive: assumed fog density x 0.5: LiDAR update | 3.14 ± 0.35 | 50 | 66.7 | 4.7 |
| Fusion, weather-adaptive: assumed fog density x 0.5: radar update | 3.86 ± 0.17 | 50 | 250.0 | 1.5 |
| Fusion, weather-adaptive: assumed fog density x 2: LiDAR update | 3.07 ± 0.34 | 50 | 66.7 | 4.6 |
| Fusion, weather-adaptive: assumed fog density x 2: radar update | 3.86 ± 0.17 | 50 | 250.0 | 1.5 |
| Fusion, weather-adaptive: pessimistic radar: LiDAR update | 3.11 ± 0.34 | 50 | 66.7 | 4.7 |
| Fusion, weather-adaptive: pessimistic radar: radar update | 4.39 ± 0.14 | 50 | 250.0 | 1.8 |
| Fusion node per LiDAR scan: fog estimate + all 9 maps | 26.45 ± 2.57 | 50 | 66.7 | 39.7 |
| Fusion node per LiDAR scan: slowest scan of all runs | 66.27 | 50 | 66.7 | 99.4 |

Measured inside the fusion node with the wall clock (Python, one core). Budget: one LiDAR scan every 1/15 s, one radar scan every 1/4 s.
