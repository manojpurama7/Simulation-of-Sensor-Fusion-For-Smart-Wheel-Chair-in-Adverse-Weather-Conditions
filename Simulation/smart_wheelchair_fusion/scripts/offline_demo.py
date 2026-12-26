#!/usr/bin/env python3
"""Offline replay of the perception pipeline - no ROS, no Gazebo needed.

The wheelchair footprint is moved along a fixed route through the 2D version of
the scenario; the same fog model, radar model and fusion code that run in the
ROS nodes build the grid, which is scored against ground truth.

    python3 scripts/offline_demo.py                       # table for all modes and fog levels
    python3 scripts/offline_demo.py --seeds 5 --csv offline.csv
    python3 scripts/offline_demo.py --modes lidar_only fused_adaptive --levels 0 4 --plot grid.png

Sensitivity checks (same options as in the Gazebo experiment):
    python3 scripts/offline_demo.py --modes fused_adaptive --seeds 5 --radar pessimistic --csv radar.csv
    python3 scripts/offline_demo.py --modes fused_adaptive --seeds 5 --alpha-scale 0.5 --csv fog_half.csv

Paired replay (what the Gazebo experiment does, without Gazebo): all nine maps
of the experiment are fed with the same sensor data and scored on the same
frames; writes summary.csv and maps.csv in the format of evaluation_node, so
analyze_results.py can be tried on them:

    python3 scripts/offline_demo.py --paired --seeds 3 --out offline_results
    python3 scripts/analyze_results.py offline_results/summary.csv --out offline_results/report

This is a quick check of the algorithms (open loop: the chair does not react to
what it sees).  It does not replace the Gazebo experiments with Nav2.
"""
import argparse
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from smart_wheelchair_fusion.core.pipeline import MODES, run_offline  # noqa: E402
from smart_wheelchair_fusion.core.radar_model import params_from_file  # noqa: E402
from smart_wheelchair_fusion.core.scenario import load_scenario  # noqa: E402


def plot_grids(scenario, results, path):
    """One panel per result: the final grid as Nav2 receives it, checked against ground truth.

    Navy cells are occupied and correct, red cells are occupied although nothing is
    there (phantom obstacles and false detections), light cells are free and white
    cells were never observed.  Thin outlines show the true obstacles.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Circle, Patch, Polygon
    from plot_style import INK, INK_SECONDARY, MODE_STYLE, apply_style
    from smart_wheelchair_fusion.core.metrics import dilate
    from smart_wheelchair_fusion.core.scenario import outline_points, rasterize

    apply_style()
    g = scenario.grid
    extent = [g.origin_x, g.origin_x + g.width, g.origin_y, g.origin_y + g.height]
    # pedestrians stand at the end of their walk when the replay stops
    shapes = list(scenario.static) + [p.shape_at(*p.end) for p in scenario.pedestrians]
    truth = dilate(rasterize(shapes, g), 2)
    colors = ["#ffffff", "#e3ecf6", "#14304F", "#C8102E"]
    cmap = ListedColormap(colors)
    height = 1.85 * len(results) + 0.7
    fig, axes = plt.subplots(len(results), 1, figsize=(10.5, height), squeeze=False)
    for ax, res in zip(axes[:, 0], results):
        occupied = res.grid.occupied_mask()
        shown = np.zeros(occupied.shape, dtype=int)
        shown[res.grid.observed] = 1
        shown[occupied & truth] = 2
        shown[occupied & ~truth] = 3
        ax.imshow(shown, origin="lower", extent=extent, cmap=cmap, vmin=-0.5, vmax=3.5,
                  interpolation="nearest", aspect="equal")
        for shape in shapes:
            if shape.kind == "cylinder":
                ax.add_patch(Circle((shape.x, shape.y), shape.radius, fill=False, ec=INK_SECONDARY, lw=0.6))
            else:
                ax.add_patch(Polygon(outline_points(shape, 0.05), closed=True, fill=False, ec=INK_SECONDARY, lw=0.6))
        c = res.counts
        ax.set_title(f"{MODE_STYLE[res.mode][0]}, fog level {res.fog_level}: "
                     f"precision {c.precision:.2f}, recall {c.recall:.2f}, F1 {c.f1:.2f}", color=INK)
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(-3.6, 3.6)
        ax.set_ylabel("y [m]")
        ax.grid(False)
    axes[-1, 0].set_xlabel("x [m]")
    handles = [Patch(fc=colors[2], ec="none", label="occupied, correct"),
               Patch(fc=colors[3], ec="none", label="occupied, nothing there"),
               Patch(fc=colors[1], ec="#c3c2b7", lw=0.5, label="free"),
               Patch(fc=colors[0], ec="#c3c2b7", lw=0.5, label="never observed")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(bottom=0.78 / height, top=1.0 - 0.3 / height, hspace=0.42)
    fig.savefig(path)
    plt.close(fig)
    print("wrote", path)


def run_paired_matrix(scenario, levels, seeds, out) -> None:
    """All experiment maps on identical data; summary.csv + maps.csv like evaluation_node."""
    import datetime
    import json
    import math

    from smart_wheelchair_fusion.core.fog_model import alpha_from_level, mor_from_alpha
    from smart_wheelchair_fusion.core.mapbank import EXPERIMENT_MAPS
    from smart_wheelchair_fusion.core.replay import run_paired
    from smart_wheelchair_fusion.core.result_fields import MAPS_FIELDS, SUMMARY_FIELDS

    def r(value, digits):
        return round(value, digits) if value is not None and math.isfinite(value) else ""

    os.makedirs(out, exist_ok=True)
    summary, maps = [], []
    print(f"{'map':34s} fog seed     F1  RMSE [m]  blocked")
    for level in levels:
        for seed in range(1, seeds + 1):
            res = run_paired(scenario, level, seed, maps=EXPERIMENT_MAPS)
            run_id = f"offline_fog{level}_seed{seed}"
            wall = datetime.datetime.now().isoformat(timespec="seconds")
            alpha = alpha_from_level(level)
            trace = res.alpha_trace[res.alpha_trace.size // 10:]
            est_mean = float(np.mean(trace)) if trace.size else float("nan")
            nav = res.maps["fused_adaptive"]
            summary.append({
                "run_id": run_id, "scenario": scenario.name, "mode": "fused_adaptive", "fog_level": level,
                "alpha": alpha, "seed": seed, "outcome": "offline", "precision": r(nav.counts.precision, 4),
                "recall": r(nav.counts.recall, 4), "f1": r(nav.counts.f1, 4), "accuracy": r(nav.counts.accuracy, 4),
                "eval_frames": nav.frames, "false_block_fraction": r(nav.false_block_fraction, 4),
                "mean_first_detection_m": r(nav.mean_first_detection, 2), "wall_time": wall,
                "map_rmse_m": r(nav.error.rmse, 4), "map_mean_err_m": r(nav.error.mean, 4),
                "visibility_m": r(mor_from_alpha(alpha), 1), "alpha_est_mean": r(est_mean, 4),
                "alpha_est_rmse": r(res.alpha_rmse, 4),
                "visibility_est_m": r(mor_from_alpha(est_mean), 1) if est_mean > 1e-3 else "",
                "n_maps": len(res.maps)})
            for name, m in res.maps.items():
                c = m.counts
                timing = res.timing.get(name, {})
                maps.append({
                    "run_id": run_id, "scenario": scenario.name, "mode": name, "driven_by": "offline route",
                    "fog_level": level, "alpha": alpha, "seed": seed, "outcome": "offline",
                    "precision": r(c.precision, 4), "recall": r(c.recall, 4), "f1": r(c.f1, 4),
                    "accuracy": r(c.accuracy, 4), "tp_recall": c.tp_recall, "fn": c.fn,
                    "tp_precision": c.tp_precision, "fp": c.fp, "tn": c.tn, "fp_free": c.fp_free,
                    "map_rmse_m": r(m.error.rmse, 4), "map_mean_err_m": r(m.error.mean, 4),
                    "eval_frames": m.frames, "false_block_fraction": r(m.false_block_fraction, 4),
                    "mean_first_detection_m": r(m.mean_first_detection, 2),
                    "first_detection": json.dumps({k: r(v, 2) for k, v in m.first_detection.items()},
                                                  sort_keys=True),
                    "lidar_ms_mean": r(timing.get("lidar_ms_mean", float("nan")), 3),
                    "radar_ms_mean": r(timing.get("radar_ms_mean", float("nan")), 3), "wall_time": wall})
                print(f"{name:34s} {level:3d} {seed:4d}  {c.f1:6.3f}  {m.error.rmse:8.3f}  "
                      f"{m.false_block_fraction:7.2f}")
    for name, fields, rows in (("summary.csv", SUMMARY_FIELDS, summary), ("maps.csv", MAPS_FIELDS, maps)):
        with open(os.path.join(out, name), "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        print("wrote", os.path.join(out, name))


def main() -> None:
    root = os.path.dirname(HERE)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenario", default=os.path.join(root, "config", "scenario_campus_footpath.yaml"))
    parser.add_argument("--modes", nargs="+", default=list(MODES), choices=list(MODES))
    parser.add_argument("--levels", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--seeds", type=int, default=1, help="number of repetitions per condition")
    parser.add_argument("--csv", default="", help="write one row per run to this file")
    parser.add_argument("--plot", default="", help="save a picture of the final grids to this file")
    parser.add_argument("--radar", default="nominal", choices=["nominal", "pessimistic"],
                        help="pessimistic: the values of config/perception_radar_pessimistic.yaml")
    parser.add_argument("--alpha-scale", type=float, default=1.0,
                        help="fog density assumed by the fusion = this factor x the true value")
    parser.add_argument("--paired", action="store_true",
                        help="all nine experiment maps on identical data; writes summary.csv and maps.csv to --out")
    parser.add_argument("--out", default="offline_results", help="output folder of --paired")
    args = parser.parse_args()

    scenario = load_scenario(args.scenario)
    if args.paired:
        run_paired_matrix(scenario, args.levels, args.seeds, os.path.expanduser(args.out))
        return
    variant = {}
    if args.radar == "pessimistic":
        variant["radar_params"] = params_from_file(
            os.path.join(root, "config", "perception_radar_pessimistic.yaml"))
    if args.alpha_scale != 1.0:
        variant["alpha_scale"] = args.alpha_scale
    rows, to_plot = [], []
    print(f"{'mode':16s} fog seed  precision  recall     F1  accuracy  first detection [m]  blocked frames")
    for mode in args.modes:
        for level in args.levels:
            for seed in range(1, args.seeds + 1):
                res = run_offline(scenario, mode, level, seed=seed, **variant)
                c = res.counts
                print(f"{mode:16s} {level:3d} {seed:4d}  {c.precision:9.3f} {c.recall:7.3f} {c.f1:6.3f} "
                      f"{c.accuracy:9.3f}  {res.mean_first_detection:10.2f}  {res.false_block_fraction:14.2f}")
                rows.append({
                    "run_id": f"offline_{mode}_fog{level}_seed{seed}", "scenario": scenario.name,
                    "mode": mode, "fog_level": level, "seed": seed, "outcome": "offline",
                    "precision": round(c.precision, 4), "recall": round(c.recall, 4),
                    "f1": round(c.f1, 4), "accuracy": round(c.accuracy, 4),
                    "mean_first_detection_m": round(res.mean_first_detection, 2),
                    "false_block_fraction": round(res.false_block_fraction, 4),
                    "phantom_fraction": round(res.phantom_fraction, 4),
                    "lost_fraction": round(res.lost_fraction, 4)})
                if seed == 1:
                    to_plot.append(res)
    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print("wrote", args.csv)
    if args.plot:
        plot_grids(scenario, to_plot, args.plot)


if __name__ == "__main__":
    main()
