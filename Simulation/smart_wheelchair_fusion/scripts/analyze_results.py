#!/usr/bin/env python3
"""Turn the experiment logs into tables, figures and statistical tests (no ROS needed).

    python3 scripts/analyze_results.py ~/wheelchair_results/summary.csv --out ~/wheelchair_results/report
    (in a Jupyter notebook: %run instead of python3; the main figures are then shown as well)

Input
    summary.csv   one row per run (evaluation_node): how the drive went, the map Nav2 drove on,
                  the fog estimate and the computing time of the fusion node
    maps.csv      one row per run and map (evaluation_node): every map scored on the SAME frames,
                  which allows a paired comparison.  Read automatically when it lies next to
                  summary.csv; it can also be given on its own.
    The offline replay (scripts/offline_demo.py --paired --out DIR) writes the same two files.

Output (in --out)
    Perception (from maps.csv when available, otherwise from summary.csv)
        table_perception.md / .csv    precision, recall, F1, accuracy, map error (RMSE), first
                                      detection range, phantom-obstacle frames: mean and 95 % CI
        stats_paired.md               the proposed fusion against every other map, run by run
        fig_f1.png, fig_precision_recall.png, fig_map_rmse.png, fig_first_detection.png,
        fig_false_block.png, fig_variants.png (sensitivity: estimated fog, fog x0.5 / x2, worse radar)
    Navigation (from summary.csv, one driving map per run)
        table_navigation.md / .csv, table_outcomes.md / .csv, fig_success.png, fig_time.png,
        fig_clearance.png
    Fog estimate and computing time
        table_fog_estimator.md / .csv, fig_fog_estimator.png, table_timing.md / .csv
    Hypotheses and text
        hypotheses.md                 the four hypotheses checked against their fixed criteria
        summary.txt                   the key numbers in sentences

Older result folders (separate runs per sensitivity variant) still work with
    --variant "Pessimistic radar=~/wheelchair_results_radar_pessimistic/summary.csv"
    -> table_sensitivity.md / .csv and fig_sensitivity.png

Needs numpy and matplotlib (sudo apt install python3-matplotlib).
"""
import argparse
import csv
import itertools
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import matplotlib  # noqa: E402

_BACKEND = matplotlib.get_backend()  # restored at the end, so a notebook keeps showing its own plots
IN_NOTEBOOK = "ipykernel" in sys.modules
from plot_style import (FOG_ALPHA, INK_SECONDARY, MODE_ORDER, MODE_STYLE, VARIANT_ORDER,  # noqa: E402
                        VARIANT_STYLE, apply_style, fog_axis, label_of)
import matplotlib.pyplot as plt  # noqa: E402

T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262,
       10: 2.228, 12: 2.179, 15: 2.131, 20: 2.086, 25: 2.060, 30: 2.042}

PERCEPTION = [("f1", "F1 score"), ("precision", "Precision"), ("recall", "Recall"),
              ("accuracy", "Accuracy"), ("map_rmse_m", "Map error RMSE [m]"),
              ("mean_first_detection_m", "First detection range [m]"),
              ("false_block_fraction", "Frames with a phantom obstacle ahead")]
NAVIGATION = [("time_to_goal_s", "Time to goal [s]"), ("path_length_m", "Path length [m]"),
              ("spl", "SPL"), ("collisions", "Collisions per run"),
              ("min_clearance_m", "Smallest gap to an obstacle [m]"),
              ("standstill_s", "Time standing still [s]"),
              ("slowed_s", "Time slowed down for unexpected obstacles [s]")]
SUCCESS_ONLY = {"time_to_goal_s", "path_length_m"}  # only meaningful for runs that arrived
THREE_DIGITS = {"f1", "precision", "recall", "accuracy", "spl", "map_rmse_m"}

# Decision criteria of the four hypotheses.  They were fixed before the Gazebo experiment and
# are stated in the report of project phase Methodology-2; do not change them afterwards.
SIGNIFICANCE = 0.05          # level of every test
H3_MARGIN = 0.03             # largest loss of F1 in clear weather that still counts as "close"
PHANTOM_LEVELS = (2, 3, 4)   # fog levels at which the fog echo exceeds the detection threshold
TREND_TOLERANCE = 0.005      # a rise of the mean F1 below this is not counted as a rise
BASELINE, PROPOSED = "lidar_only", "fused_adaptive"
LIDAR_RATE = 15.0            # Hz: the fusion has 1/15 s per LiDAR scan


def to_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def is_true(value) -> bool:
    return value in ("1", 1, "True", "true", True)


# ---------------------------------------------------------------------- input
def read_csv(path):
    with open(os.path.expanduser(path), newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = [r for r in reader if r.get("outcome") != "interrupted"]
        fields = reader.fieldnames or []
    for row in rows:
        row["fog_level"] = int(float(row["fog_level"]))
    return rows, fields


def load(paths, auto_maps=True):
    """(summary rows, maps rows).  maps.csv next to a summary.csv is read as well."""
    summary, maps, seen = [], [], set()
    queue = [os.path.abspath(os.path.expanduser(p)) for p in paths]
    while queue:
        path = queue.pop(0)
        if path in seen:
            continue
        seen.add(path)
        rows, fields = read_csv(path)
        if "driven_by" in fields:
            maps += rows
        else:
            summary += rows
            sibling = os.path.join(os.path.dirname(path), "maps.csv")
            if auto_maps and os.path.exists(sibling):
                queue.append(sibling)
    if not summary and not maps:
        sys.exit("no runs found in the given files")
    return summary, maps


# ---------------------------------------------------------------- statistics
def mean_ci(values):
    """Mean and half-width of the 95 % confidence interval (Student t)."""
    v = np.asarray([x for x in values if np.isfinite(x)], dtype=float)
    if v.size == 0:
        return float("nan"), float("nan"), 0
    if v.size == 1:
        return float(v[0]), float("nan"), 1
    dof = v.size - 1
    t = (T95.get(dof) or T95[max(k for k in T95 if k <= dof)]) if dof <= 30 else 1.96
    return float(v.mean()), float(t * v.std(ddof=1) / math.sqrt(v.size)), int(v.size)


def wilson(successes, n):
    """95 % Wilson interval of a proportion."""
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    z = 1.96
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return p, max(0.0, centre - half), min(1.0, centre + half)


def permutation_test(a, b, n_perm=20000, seed=0):
    """Two-sided permutation test on the difference of means (independent samples).

    With few runs every way of splitting the pooled values into two groups is
    enumerated (exact test: 5 against 5 runs give 252 splits, so the smallest
    possible p-value is 2/252 = 0.008).  Larger samples use random splits.
    """
    a = np.asarray([x for x in a if np.isfinite(x)], dtype=float)
    b = np.asarray([x for x in b if np.isfinite(x)], dtype=float)
    if a.size < 2 or b.size < 2:
        return float("nan")
    observed = abs(a.mean() - b.mean())
    pooled = np.r_[a, b]
    n = pooled.size
    if math.comb(n, a.size) <= 50000:
        hits = total = 0
        for chosen in itertools.combinations(range(n), a.size):
            mask = np.zeros(n, dtype=bool)
            mask[list(chosen)] = True
            hits += abs(pooled[mask].mean() - pooled[~mask].mean()) >= observed - 1e-12
            total += 1
        return hits / total
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(n_perm):
        rng.shuffle(pooled)
        hits += abs(pooled[:a.size].mean() - pooled[a.size:].mean()) >= observed - 1e-12
    return (hits + 1) / (n_perm + 1)


def sign_flip_test(diffs, n_perm=20000, seed=0):
    """Two-sided paired permutation test (sign flips of the run-by-run differences).

    Under "no difference" each difference is as likely to be positive as
    negative.  Up to 16 pairs every sign pattern is enumerated (exact test:
    10 pairs give 1024 patterns, smallest possible p-value 2/1024 = 0.002).
    """
    d = np.asarray([x for x in diffs if np.isfinite(x)], dtype=float)
    if d.size < 2:
        return float("nan")
    observed = abs(d.mean())
    if observed == 0.0:
        return 1.0
    if d.size <= 16:
        signs = np.array(list(itertools.product((1.0, -1.0), repeat=d.size)))
        return float(np.mean(np.abs(signs @ d) / d.size >= observed - 1e-12))
    rng = np.random.default_rng(seed)
    signs = rng.choice((1.0, -1.0), size=(n_perm, d.size))
    return float((np.sum(np.abs(signs @ d) / d.size >= observed - 1e-12) + 1) / (n_perm + 1))


def paired(rows, mode_a, mode_b, level, column):
    """Values of two maps from the same runs: (a, b) per run_id."""
    by_run = {}
    for r in rows:
        if r["fog_level"] == level and r["mode"] in (mode_a, mode_b):
            by_run.setdefault(r["run_id"], {})[r["mode"]] = to_float(r.get(column))
    pairs = [(v[mode_a], v[mode_b]) for v in by_run.values() if mode_a in v and mode_b in v]
    return [p for p in pairs if np.isfinite(p[0]) and np.isfinite(p[1])]


def group(rows, column, modes, success_only=False):
    """{mode: [list of values per fog level 0..4]}"""
    out = {}
    for mode in modes:
        per_level = []
        for level in range(5):
            sel = [r for r in rows if r["mode"] == mode and r["fog_level"] == level]
            if success_only:
                sel = [r for r in sel if is_true(r.get("reached_goal"))]
            per_level.append([to_float(r.get(column)) for r in sel])
        out[mode] = per_level
    return out


def values(rows, mode, level, column, success_only=False):
    sel = [r for r in rows if r["mode"] == mode and r["fog_level"] == level]
    if success_only:
        sel = [r for r in sel if is_true(r.get("reached_goal"))]
    return [to_float(r.get(column)) for r in sel]


def fmt(mean, half, digits=2):
    if not np.isfinite(mean):
        return "n/a"
    return f"{mean:.{digits}f}" + (f" ± {half:.{digits}f}" if np.isfinite(half) else "")


def p_text(p) -> str:
    """'p = 0.0079', 'p < 0.001' or 'p not available'."""
    if not np.isfinite(p):
        return "p not available"
    return "p < 0.001" if p < 0.001 else f"p = {p:.4f}"


def write_md_csv(out, stem, header, lines, note=""):
    with open(os.path.join(out, stem + ".csv"), "w", newline="", encoding="utf-8") as handle:
        csv.writer(handle).writerows([header] + lines)
    with open(os.path.join(out, stem + ".md"), "w", encoding="utf-8") as handle:
        handle.write("| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n")
        for line in lines:
            handle.write("| " + " | ".join(line) + " |\n")
        if note:
            handle.write("\n" + note + "\n")


# ------------------------------------------------------------------- figures
def draw_series(ax, xs, ys, err, mode):
    """Line with markers plus separate error bars, so the legend shows a clean key."""
    label, colour, marker = MODE_STYLE[mode]
    ax.errorbar(xs, ys, yerr=err, fmt="none", ecolor=colour, elinewidth=1.2, capsize=3, zorder=2)
    ax.plot(xs, ys, color=colour, marker=marker, label=label, zorder=3)


def end_labels(ax, ends, fmt_value, min_gap_fraction=0.055):
    """Value at the right end of each line; lines that end together share one label."""
    if not ends:
        return
    lo, hi = ax.get_ylim()
    gap = (hi - lo) * min_gap_fraction
    clusters = []
    for y in sorted(ends):
        if clusters and y - clusters[-1][-1] < gap:
            clusters[-1].append(y)
        else:
            clusters.append([y])
    for cluster in clusters:
        first, last = fmt_value(cluster[0]), fmt_value(cluster[-1])
        text = first if first == last else f"{first}–{last}"
        ax.annotate(text, (4, float(np.mean(cluster))), xytext=(9, 0), textcoords="offset points",
                    va="center", color=INK_SECONDARY, fontsize=9, annotation_clip=False)


def line_figure(rows, modes, column, ylabel, title, path, success_only=False, ylim=None, digits=2):
    data = group(rows, column, modes, success_only)
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ends = []
    drawn = False
    for mode in modes:
        stats = [mean_ci(v) for v in data[mode]]
        xs = [k for k, s in enumerate(stats) if np.isfinite(s[0])]
        if not xs:
            continue
        drawn = True
        ys = [stats[k][0] for k in xs]
        err = [stats[k][1] if np.isfinite(stats[k][1]) else 0.0 for k in xs]
        draw_series(ax, xs, ys, err, mode)
        if xs[-1] == 4:
            ends.append(ys[-1])
    if not drawn:
        plt.close(fig)
        return False
    fog_axis(ax)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if ylim:
        ax.set_ylim(*ylim)
    end_labels(ax, ends, lambda v: f"{v:.{digits}f}")
    ax.legend(loc="best")
    fig.savefig(path)
    plt.close(fig)
    return True


def success_figure(rows, modes, path):
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ends = []
    for mode in modes:
        xs, ys, lo, hi = [], [], [], []
        for level in range(5):
            sel = [r for r in rows if r["mode"] == mode and r["fog_level"] == level]
            if not sel:
                continue
            p, a, b = wilson(sum(is_true(r.get("collision_free_success")) for r in sel), len(sel))
            xs.append(level)
            ys.append(100 * p)
            lo.append(100 * (p - a))
            hi.append(100 * (b - p))
        if xs:
            draw_series(ax, xs, ys, [lo, hi], mode)
            if xs[-1] == 4:
                ends.append(ys[-1])
    fog_axis(ax)
    ax.set_ylim(-5, 105)
    end_labels(ax, ends, lambda v: f"{v:.0f} %")
    ax.set_ylabel("Runs that reached the goal without collision [%]")
    ax.set_title("Collision-free success rate (bars: 95 % Wilson interval)")
    ax.legend(loc="best")
    fig.savefig(path)
    plt.close(fig)


def precision_recall_figure(rows, modes, path):
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.5), sharey=True)
    for ax, (column, title) in zip(axes, (("precision", "Precision"), ("recall", "Recall"))):
        data = group(rows, column, modes)
        ends = []
        for mode in modes:
            stats = [mean_ci(v) for v in data[mode]]
            xs = [k for k, s in enumerate(stats) if np.isfinite(s[0])]
            if xs:
                ys = [stats[k][0] for k in xs]
                draw_series(ax, xs, ys, [stats[k][1] if np.isfinite(stats[k][1]) else 0.0 for k in xs], mode)
                if xs[-1] == 4:
                    ends.append(ys[-1])
        fog_axis(ax, label=False)
        ax.set_xlabel("Fog level and visibility")
        ax.set_title(title)
        ax.set_ylim(0, 1.03)
        end_labels(ax, ends, lambda v: f"{v:.2f}")
    axes[0].set_ylabel("Share of cells")
    axes[0].legend(loc="lower left")
    fig.subplots_adjust(wspace=0.28)
    fig.savefig(path)
    plt.close(fig)


def variants_figure(rows, path):
    """The proposed fusion next to its sensitivity variants (same runs, same frames)."""
    variants = [m for m in VARIANT_ORDER if any(r["mode"] == m for r in rows)]
    if not variants:
        return False
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.7))
    for ax, (column, ylabel, ylim) in zip(axes, (("f1", "F1 score of occupied cells", (0, 1.03)),
                                                 ("map_rmse_m", "Map error RMSE [m]", None))):
        for mode in [BASELINE, PROPOSED]:
            stats = [mean_ci(values(rows, mode, level, column)) for level in range(5)]
            xs = [k for k, s in enumerate(stats) if np.isfinite(s[0])]
            if xs:
                draw_series(ax, xs, [stats[k][0] for k in xs],
                            [stats[k][1] if np.isfinite(stats[k][1]) else 0.0 for k in xs], mode)
        for mode in variants:
            label, dash, marker = VARIANT_STYLE[mode]
            stats = [mean_ci(values(rows, mode, level, column)) for level in range(5)]
            xs = [k for k, s in enumerate(stats) if np.isfinite(s[0])]
            if xs:
                ax.plot(xs, [stats[k][0] for k in xs], color=INK_SECONDARY, linestyle=dash, marker=marker,
                        markersize=6, linewidth=1.6, label=label, zorder=4)
        fog_axis(ax, label=False)
        ax.set_xlabel("Fog level and visibility")
        ax.set_ylabel(ylabel)
        if ylim:
            ax.set_ylim(*ylim)
    axes[0].set_title("Sensitivity of the map quality")
    axes[1].set_title("Obstacle position error")
    axes[0].legend(loc="lower left", fontsize=8)
    fig.subplots_adjust(wspace=0.3)
    fig.savefig(path)
    plt.close(fig)
    return True


# -------------------------------------------------------------------- tables
def write_table(rows, modes, columns, stem, out, with_success):
    header = ["Map", "Fog level", "alpha [1/m]", "Runs"]
    if with_success:
        header += ["Reached goal [%]", "Collision-free success [%]"]
    header += [label for _, label in columns]
    lines = []
    for mode in modes:
        for level in range(5):
            sel = [r for r in rows if r["mode"] == mode and r["fog_level"] == level]
            if not sel:
                continue
            line = [label_of(mode), str(level), f"{FOG_ALPHA[level]:.2f}", str(len(sel))]
            if with_success:
                for key in ("reached_goal", "collision_free_success"):
                    line.append(f"{100.0 * sum(is_true(r.get(key)) for r in sel) / len(sel):.0f}")
            for column, _ in columns:
                pool = [r for r in sel if is_true(r.get("reached_goal"))] if column in SUCCESS_ONLY else sel
                mean, half, _ = mean_ci([to_float(r.get(column)) for r in pool])
                line.append(fmt(mean, half, 3 if column in THREE_DIGITS else 2))
            lines.append(line)
    write_md_csv(out, stem, header, lines, "Mean ± half-width of the 95 % confidence interval (Student t).")


OUTCOMES = [("success", "Reached the goal"), ("reached", "Reached the goal (manual)"),
            ("stopped_short", "Stopped short"), ("timeout", "Timeout"), ("aborted", "Aborted by Nav2"),
            ("canceled", "Cancelled")]


def outcome_table(rows, modes, out) -> None:
    """How the runs ended: one row per driving map and fog level with the number of runs per outcome."""
    header = (["Nav2 drove on", "Fog level", "Runs"] + [label for _, label in OUTCOMES]
              + ["Other", "Runs with a collision"])
    lines = []
    for mode in modes:
        for level in range(5):
            sel = [r for r in rows if r["mode"] == mode and r["fog_level"] == level]
            if not sel:
                continue
            counts = [sum(r.get("outcome") == name for r in sel) for name, _ in OUTCOMES]
            hit = sum(to_float(r.get("collisions")) > 0 for r in sel)
            lines.append([label_of(mode), str(level), str(len(sel))] + [str(k) for k in counts]
                         + [str(len(sel) - sum(counts)), str(hit)])
    write_md_csv(out, "table_outcomes", header, lines)


def paired_table(rows, out):
    """The proposed fusion against every other map, run by run (same frames)."""
    others = [m for m in MODE_ORDER + VARIANT_ORDER if m != PROPOSED and any(r["mode"] == m for r in rows)]
    header = ["Fog level", "Compared with", "Measure", "Pairs", "Other map", "Our fusion",
              "Difference (ours - other)", "Runs where ours is better", "p (paired permutation)"]
    lines = []
    for level in range(5):
        for other in others:
            for column, label, better in (("f1", "F1", 1.0), ("map_rmse_m", "Map error RMSE [m]", -1.0)):
                pairs = paired(rows, other, PROPOSED, level, column)
                if len(pairs) < 2:
                    continue
                a = np.array([p[0] for p in pairs])
                b = np.array([p[1] for p in pairs])
                d = b - a
                mean, half, n = mean_ci(d)
                wins = int(np.sum(better * d > 0))
                lines.append([str(level), label_of(other), label, str(n), f"{a.mean():.3f}", f"{b.mean():.3f}",
                              fmt(mean, half, 3), f"{wins} of {n}", p_text(sign_flip_test(d)).replace("p = ", "")
                              .replace("p ", "")])
    if lines:
        write_md_csv(out, "stats_paired", header, lines,
                     "Every map was built from the same sensor data and scored on the same frames of the "
                     "same run, so the comparison is paired: the difference is taken run by run, its 95 % "
                     "confidence interval uses Student t, and the p-value comes from an exact sign-flip "
                     "permutation test. For the map error a smaller value is better.")
    return lines


def estimator_outputs(rows, out):
    """How well the chair estimates the fog density from its own LiDAR scan."""
    sel_rows = [r for r in rows if np.isfinite(to_float(r.get("alpha_est_mean")))]
    if not sel_rows:
        return []
    header = ["Fog level", "True alpha [1/m]", "True visibility [m]", "Runs", "Estimated alpha [1/m]",
              "Estimated visibility [m]", "RMSE of alpha over time [1/m]", "Relative error [%]"]
    lines, points = [], []
    for level in range(5):
        sel = [r for r in sel_rows if r["fog_level"] == level]
        if not sel:
            continue
        true = FOG_ALPHA[level]
        est = [to_float(r.get("alpha_est_mean")) for r in sel]
        rmse = [to_float(r.get("alpha_est_rmse")) for r in sel]
        m, h, n = mean_ci(est)
        vis_true = "clear" if true == 0.0 else f"{math.log(20.0) / true:.0f}"
        vis_est = "> 300 (clear)" if m <= math.log(20.0) / 300.0 else f"{math.log(20.0) / m:.0f}"
        rel = "" if true == 0.0 else f"{100.0 * (m - true) / true:+.1f}"
        lines.append([str(level), f"{true:.3f}", vis_true, str(n), fmt(m, h, 4), vis_est,
                      fmt(*mean_ci(rmse)[:2], 4), rel])
        points.append((level, true, est))
    write_md_csv(out, "table_fog_estimator", header, lines,
                 "The estimator only sees the degraded LiDAR scan (lost beams and fog echoes); the true "
                 "fog density is never given to it. Visibility = ln(20) / alpha (meteorological optical "
                 "range); above 300 m the air counts as clear.")

    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    top = max(FOG_ALPHA) * 1.15
    ax.plot([0, top], [0, top], color=INK_SECONDARY, linewidth=1.0, linestyle="--", label="perfect estimate")
    colour = MODE_STYLE[PROPOSED][1]
    for level, true, est in points:
        est = [e for e in est if np.isfinite(e)]
        ax.scatter([true] * len(est), est, s=28, color=colour, alpha=0.55, edgecolors="none", zorder=3)
        m, h, _ = mean_ci(est)
        ax.errorbar([true], [m], yerr=[[h if np.isfinite(h) else 0.0]] * 2, fmt="D", color=colour,
                    markersize=7, capsize=3, zorder=4)
    ax.scatter([], [], s=28, color=colour, alpha=0.55, label="one run")
    ax.plot([], [], "D", color=colour, label="mean, 95 % CI")
    ax.set_xlim(-0.005, top)
    ax.set_ylim(-0.005, top)
    ax.set_xlabel("True fog density alpha [1/m]")
    ax.set_ylabel("Estimated by the wheelchair [1/m]")
    ax.set_title("Fog-density estimate from the LiDAR alone")
    ax.legend(loc="upper left")
    fig.savefig(os.path.join(out, "fig_fog_estimator.png"))
    plt.close(fig)
    return lines


def timing_outputs(summary_rows, maps_rows, out):
    """Computing time: per map and update, and the whole fusion node per LiDAR scan."""
    budget = 1e3 / LIDAR_RATE
    header = ["What", "Mean [ms]", "Runs", "Budget [ms]", "Share of budget [%]"]
    lines = []
    for mode in MODE_ORDER + VARIANT_ORDER:
        sel = [r for r in maps_rows if r["mode"] == mode]
        if not sel:
            continue
        for column, what, period in (("lidar_ms_mean", "LiDAR update", budget),
                                     ("radar_ms_mean", "radar update", 250.0)):
            m, h, n = mean_ci([to_float(r.get(column)) for r in sel])
            if n:
                lines.append([f"{label_of(mode)}: {what}", fmt(m, h, 2), str(n), f"{period:.1f}",
                              f"{100.0 * m / period:.1f}"])
    m, h, n = mean_ci([to_float(r.get("fusion_scan_ms_mean")) for r in summary_rows])
    if n:
        maps_used = mean_ci([to_float(r.get("n_maps")) for r in summary_rows])[0]
        lines.append([f"Fusion node per LiDAR scan: fog estimate + all {maps_used:.0f} maps", fmt(m, h, 2), str(n),
                      f"{budget:.1f}", f"{100.0 * m / budget:.1f}"])
        slowest = [v for v in (to_float(r.get("fusion_scan_ms_max")) for r in summary_rows) if np.isfinite(v)]
        if slowest:
            worst = max(slowest)
            lines.append(["Fusion node per LiDAR scan: slowest scan of all runs", f"{worst:.2f}", str(n),
                          f"{budget:.1f}", f"{100.0 * worst / budget:.1f}"])
    if lines:
        write_md_csv(out, "table_timing", header, lines,
                     "Measured inside the fusion node with the wall clock (Python, one core). Budget: one "
                     f"LiDAR scan every 1/{LIDAR_RATE:.0f} s, one radar scan every 1/4 s.")
    return lines


# ---------------------------------------------------------------- hypotheses
def hypothesis_table(perc_rows, nav_rows, modes, paired_data):
    """Check H1 to H4 against the criteria fixed before the experiment.

    Returns rows (hypothesis, criterion, measured, verdict).  The verdict follows
    mechanically from the criteria; the discussion in the report has to say what
    it means and how far it can be trusted.
    """
    base, prop = BASELINE, PROPOSED
    if base not in modes or prop not in modes:
        return []
    out = []

    def mean(mode, level, column="f1"):
        return mean_ci(values(perc_rows, mode, level, column))[0]

    def compare(level, column="f1"):
        """(mean baseline, mean proposed, p) - paired when maps.csv is available."""
        if paired_data:
            pairs = paired(perc_rows, base, prop, level, column)
            if len(pairs) < 2:
                return float("nan"), float("nan"), float("nan")
            a, b = np.array(pairs).T
            return float(a.mean()), float(b.mean()), sign_flip_test(b - a)
        a, b = values(perc_rows, base, level, column), values(perc_rows, prop, level, column)
        return mean_ci(a)[0], mean_ci(b)[0], permutation_test(a, b)

    test_name = "paired permutation test" if paired_data else "permutation test"

    # H1 - with LiDAR alone the map quality falls as fog thickens
    criterion = ("LiDAR-only F1 does not rise from one fog level to the next and is lower at "
                 "level 4 than at level 0 (p < 0.05)")
    levels = [k for k in range(5) if np.isfinite(mean(base, k))]
    if 0 in levels and 4 in levels:
        f1 = [mean(base, k) for k in levels]
        p = permutation_test(values(perc_rows, base, 0, "f1"), values(perc_rows, base, 4, "f1"))
        falling = all(b <= a + TREND_TOLERANCE for a, b in zip(f1, f1[1:]))
        ok = falling and f1[-1] < f1[0] and np.isfinite(p) and p < SIGNIFICANCE
        measured = ("F1 at levels " + ", ".join(str(k) for k in levels) + ": "
                    + ", ".join(f"{v:.3f}" for v in f1)
                    + f"; level 4 against level 0: {f1[-1] - f1[0]:+.3f}, {p_text(p)}")
        out.append(("H1 (loss)", criterion, measured, "supported" if ok else "not supported"))
    else:
        out.append(("H1 (loss)", criterion, "runs at fog levels 0 and 4 are needed", "not evaluated"))

    # H2 - fusion stays above the baseline once fog produces false returns
    criterion = ("F1 of the weather-adaptive fusion is higher than LiDAR-only F1 at each of the "
                 f"fog levels 2, 3 and 4 (p < 0.05 each, {test_name})")
    parts, wins = [], 0
    for level in PHANTOM_LEVELS:
        ma, mb, p = compare(level)
        if not (np.isfinite(ma) and np.isfinite(mb)):
            continue
        wins += int(mb > ma and np.isfinite(p) and p < SIGNIFICANCE)
        parts.append(f"level {level}: {ma:.3f} against {mb:.3f} ({mb - ma:+.3f}, {p_text(p)})")
    if len(parts) < len(PHANTOM_LEVELS):
        verdict = "not evaluated"
    else:
        verdict = "supported" if wins == len(parts) else "partly supported" if wins else "not supported"
    out.append(("H2 (recovery)", criterion, "; ".join(parts) or "runs at fog levels 2 to 4 are needed", verdict))

    # H3 - no harm in clear weather
    criterion = (f"At fog level 0 the F1 of the weather-adaptive fusion is at most {H3_MARGIN:.2f} "
                 "below LiDAR-only F1")
    ma, mb, _ = compare(0)
    if np.isfinite(ma) and np.isfinite(mb):
        measured = (f"F1 {ma:.3f} against {mb:.3f} ({mb - ma:+.3f}); precision "
                    f"{mean(base, 0, 'precision'):.3f} against {mean(prop, 0, 'precision'):.3f}; recall "
                    f"{mean(base, 0, 'recall'):.3f} against {mean(prop, 0, 'recall'):.3f}")
        out.append(("H3 (no harm)", criterion, measured,
                    "supported" if mb - ma >= -H3_MARGIN else "not supported"))
    else:
        out.append(("H3 (no harm)", criterion, "runs at fog level 0 are needed", "not evaluated"))

    # H4 - the difference carries over to the drive
    criterion = ("Over the fog levels 2 to 4 the collision-free success rate of the weather-adaptive "
                 "fusion is higher than that of LiDAR only (Fisher exact test, p < 0.05)")
    has_nav = any(r.get("reached_goal") not in (None, "") for r in nav_rows)
    if has_nav:
        sel_a = [r for r in nav_rows if r["mode"] == base and r["fog_level"] in PHANTOM_LEVELS]
        sel_b = [r for r in nav_rows if r["mode"] == prop and r["fog_level"] in PHANTOM_LEVELS]
        k_a = sum(is_true(r.get("collision_free_success")) for r in sel_a)
        k_b = sum(is_true(r.get("collision_free_success")) for r in sel_b)
        if sel_a and sel_b:
            p = fisher_exact(k_a, len(sel_a), k_b, len(sel_b))
            ok = k_b / len(sel_b) > k_a / len(sel_a) and np.isfinite(p) and p < SIGNIFICANCE
            measured = (f"collision-free runs {k_a} of {len(sel_a)} against {k_b} of {len(sel_b)}, "
                        f"{p_text(p)}")
            t_a = [v for level in PHANTOM_LEVELS for v in values(nav_rows, base, level, "time_to_goal_s", True)]
            t_b = [v for level in PHANTOM_LEVELS for v in values(nav_rows, prop, level, "time_to_goal_s", True)]
            m_a, _, n_a = mean_ci(t_a)
            m_b, _, n_b = mean_ci(t_b)
            if n_a >= 2 and n_b >= 2:
                measured += (f"; time to goal of the runs that arrived {m_a:.1f} s (n = {n_a}) against "
                             f"{m_b:.1f} s (n = {n_b}), {p_text(permutation_test(t_a, t_b))}")
            elif n_a < 2:
                measured += "; too few LiDAR-only runs arrived to compare the time to goal"
            out.append(("H4 (navigation)", criterion, measured, "supported" if ok else "not supported"))
        else:
            out.append(("H4 (navigation)", criterion, "runs at fog levels 2 to 4 are needed", "not evaluated"))
    else:
        out.append(("H4 (navigation)", criterion,
                    "the input holds no navigation data (offline replay)", "not evaluated"))
    return out


def fisher_exact(k_a: int, n_a: int, k_b: int, n_b: int) -> float:
    """Two-sided Fisher exact test for two success counts (k of n runs in each group)."""
    if n_a == 0 or n_b == 0:
        return float("nan")
    k, n = k_a + k_b, n_a + n_b

    def prob(x):  # probability of x successes in group a with all margins fixed
        return math.comb(n_a, x) * math.comb(n_b, k - x) / math.comb(n, k)

    observed = prob(k_a)
    return min(1.0, sum(prob(x) for x in range(max(0, k - n_b), min(k, n_a) + 1)
                        if prob(x) <= observed * (1.0 + 1e-9)))


# ------------------------------------------------ separate-run sensitivity variants (older folders)
VARIANT_LINES = [("--", "o"), (":", "s"), ("-.", "^"), ((0, (5, 1)), "v")]


def sensitivity_outputs(rows, variants, out) -> None:
    """Nominal runs next to sensitivity variants that were run separately: one table and one figure."""
    columns = [("f1", "F1 score", 3), ("precision", "Precision", 3), ("recall", "Recall", 3),
               ("mean_first_detection_m", "First detection range [m]", 2),
               ("false_block_fraction", "Frames with a phantom obstacle ahead", 2)]
    with_nav = any(r.get("reached_goal") not in (None, "") for _, data in variants for r in data)
    header = ["Map", "Fog level", "Variant", "Runs"] + [label for _, label, _ in columns]
    if with_nav:
        header += ["Collision-free success [%]", "Time to goal [s]"]
    modes = [m for m in MODE_ORDER if any(r["mode"] == m for _, data in variants for r in data)]
    lines = []
    for mode in modes:
        for level in range(5):
            if not any(r["mode"] == mode and r["fog_level"] == level for _, data in variants for r in data):
                continue
            for label, data in [("Nominal", rows)] + variants:
                sel = [r for r in data if r["mode"] == mode and r["fog_level"] == level]
                if not sel:
                    continue
                line = [label_of(mode), str(level), label, str(len(sel))]
                for column, _, digits in columns:
                    mean, half, _ = mean_ci([to_float(r.get(column)) for r in sel])
                    line.append(fmt(mean, half, digits))
                if with_nav:
                    ok = sum(is_true(r.get("collision_free_success")) for r in sel)
                    line.append(f"{100.0 * ok / len(sel):.0f}")
                    arrived = [to_float(r.get("time_to_goal_s")) for r in sel if is_true(r.get("reached_goal"))]
                    line.append(fmt(*mean_ci(arrived)[:2], 1))
                lines.append(line)
    write_md_csv(out, "table_sensitivity", header, lines)
    if not modes:
        return
    mode = PROPOSED if PROPOSED in modes else modes[0]

    def series(data, which):
        stats = [mean_ci(values(data, which, level, "f1")) for level in range(5)]
        xs = [k for k, s in enumerate(stats) if np.isfinite(s[0])]
        return xs, [stats[k][0] for k in xs], [stats[k][1] if np.isfinite(stats[k][1]) else 0.0 for k in xs]

    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    if mode != BASELINE and any(r["mode"] == BASELINE for r in rows):
        xs, ys, err = series(rows, BASELINE)
        draw_series(ax, xs, ys, err, BASELINE)  # the baseline as a yardstick
    xs, ys, err = series(rows, mode)
    label, colour, marker = MODE_STYLE[mode]
    ax.errorbar(xs, ys, yerr=err, fmt="none", ecolor=colour, elinewidth=1.2, capsize=3, zorder=2)
    ax.plot(xs, ys, color=colour, marker=marker, label=f"{label}, nominal", zorder=5)
    for (name, data), (dash, mark) in zip(variants, itertools.cycle(VARIANT_LINES)):
        xs, ys, err = series(data, mode)
        if xs:
            ax.plot(xs, ys, color=INK_SECONDARY, linestyle=dash, marker=mark, markersize=6,
                    linewidth=1.6, label=name, zorder=4)
    fog_axis(ax)
    ax.set_ylabel("F1 score of occupied cells")
    ax.set_ylim(0, 1.03)
    ax.set_title("Sensitivity of the map quality to assumed values")
    ax.legend(loc="lower left")
    fig.savefig(os.path.join(out, "fig_sensitivity.png"))
    plt.close(fig)


# ---------------------------------------------------------------------- main
NOTEBOOK_FIGURES = ["fig_f1", "fig_map_rmse", "fig_success", "fig_fog_estimator", "fig_variants"]


def main() -> None:
    """Run the analysis; in Jupyter (%run) also show the main figures and keep the notebook's plot settings."""
    try:
        with plt.rc_context():
            out, written = run_analysis()
        if IN_NOTEBOOK:
            try:
                from IPython.display import Image, display
            except ImportError:
                return
            for name in NOTEBOOK_FIGURES:
                path = os.path.join(out, name + ".png")
                if name in written and os.path.exists(path):
                    display(Image(filename=path))
    finally:
        if IN_NOTEBOOK:
            matplotlib.use(_BACKEND)


def run_analysis():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv", nargs="+", help="summary.csv and/or maps.csv file(s)")
    parser.add_argument("--out", default="report", help="output folder")
    parser.add_argument("--no-maps", action="store_true", help="do not read maps.csv next to summary.csv")
    parser.add_argument("--variant", action="append", default=[], metavar="LABEL=CSV",
                        help="summary.csv of a separately run sensitivity variant; may be given several times")
    args = parser.parse_args()
    out = os.path.expanduser(args.out)
    os.makedirs(out, exist_ok=True)
    nav_rows, maps_rows = load(args.csv, auto_maps=not args.no_maps)
    paired_data = bool(maps_rows)
    perc_rows = maps_rows if paired_data else nav_rows
    modes = [m for m in MODE_ORDER if any(r["mode"] == m for r in perc_rows)]
    perc_modes = modes + [m for m in VARIANT_ORDER if any(r["mode"] == m for r in perc_rows)]
    nav_modes = [m for m in MODE_ORDER + VARIANT_ORDER if any(r["mode"] == m for r in nav_rows)]
    has_nav = any(r.get("reached_goal") not in (None, "") for r in nav_rows)
    apply_style()
    written = []

    # ---- perception
    write_table(perc_rows, perc_modes, PERCEPTION, "table_perception", out, with_success=False)
    written.append("table_perception")
    source = "all maps on the same frames" if paired_data else "the map Nav2 drove on"
    if line_figure(perc_rows, modes, "f1", "F1 score of occupied cells",
                   f"Obstacle mapping quality ({source})", os.path.join(out, "fig_f1.png"), ylim=(0, 1.03)):
        written.append("fig_f1")
    precision_recall_figure(perc_rows, modes, os.path.join(out, "fig_precision_recall.png"))
    written.append("fig_precision_recall")
    if line_figure(perc_rows, modes, "map_rmse_m", "RMSE [m]",
                   "Map error: distance of reported obstacles to real ones",
                   os.path.join(out, "fig_map_rmse.png"), ylim=(0, None), digits=2):
        written.append("fig_map_rmse")
    if line_figure(perc_rows, modes, "mean_first_detection_m", "Distance at first detection [m]",
                   "How early obstacles enter the map", os.path.join(out, "fig_first_detection.png")):
        written.append("fig_first_detection")
    if line_figure(perc_rows, modes, "false_block_fraction", "Share of frames",
                   "Phantom obstacle within 1 m ahead of the chair",
                   os.path.join(out, "fig_false_block.png"), ylim=(-0.03, 1.05)):
        written.append("fig_false_block")
    if variants_figure(perc_rows, os.path.join(out, "fig_variants.png")):
        written.append("fig_variants")
    paired_lines = paired_table(perc_rows, out) if paired_data else []
    if paired_lines:
        written.append("stats_paired")

    # ---- navigation
    if has_nav:
        write_table(nav_rows, nav_modes, NAVIGATION, "table_navigation", out, with_success=True)
        outcome_table(nav_rows, nav_modes, out)
        nav_base = [m for m in MODE_ORDER if m in nav_modes]
        success_figure(nav_rows, nav_base, os.path.join(out, "fig_success.png"))
        line_figure(nav_rows, nav_base, "time_to_goal_s", "Time to goal [s]",
                    "Travel time of successful runs", os.path.join(out, "fig_time.png"), success_only=True,
                    digits=1)
        line_figure(nav_rows, nav_base, "min_clearance_m", "Smallest gap to an obstacle [m]",
                    "Safety margin (0 = contact)", os.path.join(out, "fig_clearance.png"))
        written += ["table_navigation", "table_outcomes", "fig_success", "fig_time", "fig_clearance"]

    # ---- fog estimator and computing time
    est_lines = estimator_outputs(nav_rows, out)
    if est_lines:
        written += ["table_fog_estimator", "fig_fog_estimator"]
    timing_lines = timing_outputs(nav_rows, maps_rows, out)
    if timing_lines:
        written.append("table_timing")

    # ---- text
    text = []
    if BASELINE in modes and PROPOSED in modes:
        for level in range(5):
            if paired_data:
                pairs = paired(perc_rows, BASELINE, PROPOSED, level, "f1")
                if len(pairs) < 2:
                    continue
                a, b = np.array(pairs).T
                p = sign_flip_test(b - a)
                text.append(f"Fog level {level}: F1 {a.mean():.3f} (LiDAR only) vs {b.mean():.3f} "
                            f"(weather-adaptive fusion) on the same {len(pairs)} runs, difference "
                            f"{b.mean() - a.mean():+.3f}, {p_text(p)} (paired).")
            else:
                a, b = values(perc_rows, BASELINE, level, "f1"), values(perc_rows, PROPOSED, level, "f1")
                ma, _, na = mean_ci(a)
                mb, _, nb = mean_ci(b)
                if na and nb:
                    p = permutation_test(a, b)
                    text.append(f"Fog level {level}: F1 {ma:.3f} (LiDAR only, n={na}) vs {mb:.3f} "
                                f"(weather-adaptive fusion, n={nb}), difference {mb - ma:+.3f}, {p_text(p)}.")
    checks = hypothesis_table(perc_rows, nav_rows, modes, paired_data)
    if checks:
        with open(os.path.join(out, "hypotheses.md"), "w", encoding="utf-8") as handle:
            handle.write("| Hypothesis | Criterion (fixed before the experiment) | Measured (LiDAR only against "
                         "weather-adaptive fusion) | Verdict |\n|---|---|---|---|\n")
            for check in checks:
                handle.write("| " + " | ".join(check) + " |\n")
        text += [f"{name}: {verdict}. {measured}." for name, _, measured, verdict in checks]
        written.append("hypotheses")
    for line in est_lines:
        truth = "clear air" if line[2] == "clear" else f"{line[2]} m"
        estimate = "clear air (> 300 m)" if line[5].startswith(">") else f"{line[5]} m"
        text.append(f"Fog estimate at level {line[0]}: alpha {line[4]} 1/m against the true {line[1]} 1/m, "
                    f"visibility {estimate} against {truth}.")
    whole = [line for line in timing_lines if line[0].startswith("Fusion node per LiDAR scan: fog")]
    single = [line for line in timing_lines if line[0] == f"{label_of(PROPOSED)}: LiDAR update"]
    for line in (whole or single)[:1]:
        text.append(f"Computing time, {line[0][0].lower() + line[0][1:]}: {line[1]} ms per scan "
                    f"({line[4]} % of the {1e3 / LIDAR_RATE:.1f} ms budget).")

    variants = []
    for item in args.variant:
        if "=" not in item:
            sys.exit(f"--variant expects LABEL=CSV, got {item!r}")
        label, path = item.split("=", 1)
        variants.append((label.strip(), load([path.strip()], auto_maps=False)[0]))
    if variants:
        sensitivity_outputs(nav_rows, variants, out)
        written += ["table_sensitivity", "fig_sensitivity"]

    runs = {r["run_id"] for r in perc_rows} | {r["run_id"] for r in nav_rows}
    counts = {}
    for r in (nav_rows or perc_rows):
        counts[(r["mode"], r["fog_level"])] = counts.get((r["mode"], r["fog_level"]), 0) + 1
    head = (f"{len(runs)} runs, {min(counts.values())} to {max(counts.values())} per condition; "
            f"maps compared: {'; '.join(label_of(m) for m in perc_modes)}"
            + (" (paired: all maps on the same frames)." if paired_data else "."))
    if has_nav:
        head += f" Nav2 drove on: {'; '.join(label_of(m) for m in nav_modes)}."
    text.insert(0, head)
    with open(os.path.join(out, "summary.txt"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(text) + "\n")
    print("\n".join(text))
    print("written to", out + ":", ", ".join(written))
    return out, written


if __name__ == "__main__":
    main()
