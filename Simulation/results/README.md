# Results of the 50 runs

Recorded on 15 December 2026 with [`run_experiments.sh`](../smart_wheelchair_fusion/scripts/run_experiments.sh).

**What changed from run to run:** the map that drives the wheelchair (LiDAR only or our fusion), the fog level (clear
air, 100, 50, 30 and 15 m visibility) and the seed (1 to 5). 2 × 5 × 5 = 50 runs.

**What stayed the same:** the scene, the route of 40 m, the sensors, the Nav2 settings, and the nine maps. Every run
builds all nine maps from the same sensor data and scores them twice a second. So there are 450 map results, 10 per
map and fog level, but only 5 drives per driving map and fog level.

## Main results

**Map quality (F1 score, 1 = perfect).** Mean of 10 runs per value.

| Map | Clear | 100 m | 50 m | 30 m | 15 m |
|---|:-:|:-:|:-:|:-:|:-:|
| LiDAR only (baseline) | 0.977 | 0.987 | 0.897 | 0.796 | 0.596 |
| LiDAR only, weather-adaptive | 0.977 | 0.981 | 0.937 | 0.875 | 0.757 |
| Radar only | 0.917 | 0.920 | 0.928 | 0.925 | 0.911 |
| Fusion, equal weights | 0.960 | 0.965 | 0.932 | 0.907 | 0.851 |
| **Fusion, weather-adaptive (ours)** | 0.960 | 0.963 | **0.963** | **0.958** | **0.936** |

**False obstacle in the first metre in front of the wheelchair.** Share of the time.

| Map | Clear | 100 m | 50 m | 30 m | 15 m |
|---|:-:|:-:|:-:|:-:|:-:|
| LiDAR only (baseline) | 1 % | 0 % | 94 % | 97 % | 91 % |
| LiDAR only, weather-adaptive | 1 % | 0 % | 1 % | 0 % | 20 % |
| Radar only | 0 % | 0 % | 9 % | 3 % | 7 % |
| Fusion, equal weights | 1 % | 0 % | 92 % | 96 % | 91 % |
| **Fusion, weather-adaptive (ours)** | 1 % | 0 % | **1 %** | **0 %** | **0 %** |

**Drives that reached the goal without a collision.** 5 runs per value.

| Map that drove | Clear | 100 m | 50 m | 30 m | 15 m |
|---|:-:|:-:|:-:|:-:|:-:|
| LiDAR only (baseline) | 5 of 5 | 5 of 5 | 0 of 5 | 0 of 5 | 0 of 5 |
| **Fusion, weather-adaptive (ours)** | 5 of 5 | 5 of 5 | **5 of 5** | **5 of 5** | **5 of 5** |

No run ended in a collision. With LiDAR only in fog, the wheelchair crept along or stood still in front of false
obstacles until Nav2 gave up.

## The four hypotheses

The criteria were fixed before the experiment. The script checks them.

| Hypothesis | Verdict |
|---|---|
| **H1 Loss:** LiDAR alone gets worse with every fog level | **Not supported** as formulated. The loss is large (0.977 → 0.596, p < 0.001), but F1 rose slightly from clear air to 100 m. |
| **H2 Recovery:** the fusion is better than LiDAR alone at 50, 30 and 15 m | **Supported:** +0.066, +0.162 and +0.340, p = 0.002 each |
| **H3 No harm:** in clear air the fusion loses at most 0.03 | **Supported:** it loses 0.017 |
| **H4 Navigation:** more collision-free drives at 50 to 15 m | **Supported:** 15 of 15 instead of 0 of 15, p < 0.001 |

Why H1 fails: in one clear-air run (`lidar_only_fog0_seed2`) all nine maps, also the radar map, lost quality together.
It lowers the mean in clear air. Without this run it would be 0.988. We kept the run and the verdict, because the
criterion was fixed in advance.

## Files

| File | Content |
|---|---|
| [`summary.csv`](summary.csv) | One row per run: how the drive went |
| [`maps.csv`](maps.csv) | One row per run and map: how good each map was |
| [`results.ipynb`](results.ipynb) | Notebook that rebuilds the tables and figures from the two CSV files |
| [`report/`](report/) | All tables (`.md` to read, `.csv` to calculate), figures, tests and verdicts |
| [`snapshots/`](snapshots/) | One moment per fog level: clean scan, scan in fog, both maps. `.npz` files hold the data behind the pictures. |

| In `report/` | Shows |
|---|---|
| `table_perception`, `fig_f1`, `fig_precision_recall`, `fig_map_rmse`, `fig_first_detection`, `fig_false_block` | Quality of all maps |
| `table_navigation`, `table_outcomes`, `fig_success`, `fig_time`, `fig_clearance` | The drives |
| `stats_paired`, `hypotheses.md` | Significance tests and verdicts |
| `fig_variants` | Our fusion with estimated or wrong fog density and with a worse radar |
| `table_fog_estimator`, `fig_fog_estimator` | How well the wheelchair estimates the fog itself |
| `table_timing` | Computing time |

## What the measures mean

| Measure | Question | Better |
|---|---|:-:|
| Precision | How many of the obstacles in the map are real? Low: false obstacles. | high |
| Recall | How many of the real obstacles that the sensors could see are in the map? Low: missed obstacles. | high |
| F1 score | Both together: 2·P·R / (P + R) | high |
| Accuracy | How many of all visible cells are right? Always high, because most cells are free. | high |
| Map error (RMSE) | How far are the obstacles in the map from the nearest real obstacle? | low |
| First detection range | How far away is an obstacle when it first appears in the map? | high |
| False obstacle ahead (`false_block_fraction`) | How often does a false obstacle block the first metre in front of the wheelchair? | low |

Scored area: 240° around the front of the wheelchair, up to 10 m. A cell counts as right if it is at most one cell
(10 cm) away from the true obstacle. Only the first detection range looks farther, up to 30 m.

**Statistics.** Values are means with 95 % confidence intervals. Maps are compared run by run with an exact sign-flip
permutation test. With 10 pairs the smallest possible p-value is 0.002. The drives are compared with Fisher's exact
test.

## Reproduce

Needs only Python with numpy and matplotlib. From this folder:

```bash
python3 ../smart_wheelchair_fusion/scripts/analyze_results.py summary.csv --out my_report
```

The tables in `my_report` are identical to the ones in `report/`.
