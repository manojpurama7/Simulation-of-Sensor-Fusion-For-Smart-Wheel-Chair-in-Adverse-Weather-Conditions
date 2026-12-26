#!/usr/bin/env python3
"""Pictures of the processing chain at one moment, taken from the running simulation.

    clean LiDAR (Gazebo)  ->  LiDAR in fog  ->  map from LiDAR only   vs   map from the fusion (+ radar)

Start the simulation and perception first, with the chair standing or driving, e.g.
    ros2 launch smart_wheelchair_fusion bringup.launch.py fog_level:=3

One moment at the current fog level (needs a terminal in which ROS 2 and the workspace are sourced):
    python3 scripts/snapshot_figure.py
Fog levels 0..4 one after the other, plus a summary chart (let the chair stand still to compare the
levels at the same place):
    python3 scripts/snapshot_figure.py --sweep
Draw the summary chart again from saved snapshots (no ROS needed):
    python3 scripts/snapshot_figure.py --combine

Output in --out (default ~/wheelchair_snapshots):
    fog<L>.png          four panels: clean scan, scan in fog, map from LiDAR only, map from the fusion
    fog<L>.npz / .mat   the data behind the picture (numpy / MATLAB: load('fog3.mat'))
    fog_levels.png      left: what fog does to the LiDAR beams; right: F1 of both maps at those moments

In a Jupyter notebook write %run instead of python3 and start Jupyter from the sourced terminal.
Single moments are illustrations; the averages over all runs come from analyze_results.py.
"""
import argparse
import collections
import glob
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))  # the source tree also works without colcon

import matplotlib  # noqa: E402

_BACKEND = matplotlib.get_backend()  # restored at the end, so a notebook keeps showing its own plots
from plot_style import (AXIS, FOG_RAMP, GRID, INK, INK_MUTED, INK_SECONDARY, MODE_STYLE, SURFACE,  # noqa: E402
                        apply_style, fog_axis, label_of)
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from smart_wheelchair_fusion.core.fog_model import alpha_from_level, mor_from_alpha  # noqa: E402
from smart_wheelchair_fusion.core.metrics import map_error, prepare_scoring, score_prepared  # noqa: E402
from smart_wheelchair_fusion.core.pipeline import SensorSetup  # noqa: E402
from smart_wheelchair_fusion.core.scenario import load_scenario, rasterize  # noqa: E402

KEPT, ECHO, LOST, NONE = 0, 1, 2, 3
CLASS_LABELS = ["correct return", "fog echo (phantom)", "lost (echo too weak)"]
LIDAR = MODE_STYLE["lidar_only"][1]
RADAR = MODE_STYLE["radar_only"][1]
ECHO_COLOUR = FOG_RAMP[4]  # the fog's own return: darkest colour of the fog ramp
TRUTH = "#2E8540"
MAP_CMAP = ListedColormap(["#f1f0ec", SURFACE, INK])  # unknown, free, occupied
SETUP = SensorSetup()
DEFAULT_SCENARIO = os.path.join(os.path.dirname(HERE), "config", "scenario_campus_footpath.yaml")
IN_NOTEBOOK = "ipykernel" in sys.modules


def classify(raw, fog, tolerance=0.3):
    """Fate of every beam: kept, fog echo (much shorter than the clean range), lost, or no return at all."""
    raw_hit, fog_hit = np.isfinite(raw), np.isfinite(fog)
    cls = np.full(raw.size, NONE, dtype=np.int8)
    cls[fog_hit & raw_hit] = KEPT
    cls[fog_hit & (~raw_hit | (fog < raw - tolerance))] = ECHO
    cls[raw_hit & ~fog_hit] = LOST
    return cls


def class_shares(cls):
    """Share of kept / echo / lost among the beams with a target or an echo (sky beams left out)."""
    counts = np.array([np.sum(cls == k) for k in (KEPT, ECHO, LOST)], dtype=float)
    return counts / max(1.0, counts.sum())


# ------------------------------------------------------------------- capture
def make_recorder(scenario, map_names):
    """ROS node that keeps the latest of everything one picture needs."""
    from nav_msgs.msg import OccupancyGrid, Odometry
    from rclpy.node import Node
    from sensor_msgs.msg import LaserScan, PointCloud2
    from std_msgs.msg import Float32, Float32MultiArray, Int32

    from smart_wheelchair_fusion.core.mapbank import topic_name
    from smart_wheelchair_fusion.ros_utils import LATCHED_QOS, SENSOR_QOS, read_cloud_xy, yaw_from_quaternion

    def key(msg):
        return (msg.header.stamp.sec, msg.header.stamp.nanosec)

    class Recorder(Node):
        def __init__(self):
            super().__init__("snapshot_figure")
            self.raw, self.fog = collections.OrderedDict(), collections.OrderedDict()
            self.pairs = collections.deque(maxlen=15)  # about one second of scans
            self.pose, self.peds, self.radar, self.grids = None, {}, None, {}
            self.level, self.alpha, self.estimate = None, None, None
            self.create_subscription(LaserScan, "/lidar/scan_raw", lambda m: self.on_scan(m, "raw"), SENSOR_QOS)
            self.create_subscription(LaserScan, "/lidar/scan", lambda m: self.on_scan(m, "fog"), SENSOR_QOS)
            self.create_subscription(PointCloud2, "/radar/detections", self.on_radar, SENSOR_QOS)
            self.create_subscription(Odometry, "/odom", self.on_odom, SENSOR_QOS)
            for ped in scenario.pedestrians:
                self.create_subscription(Odometry, f"/{ped.id}/odom",
                                         lambda m, pid=ped.id: self.peds.__setitem__(
                                             pid, (m.pose.pose.position.x, m.pose.pose.position.y)), SENSOR_QOS)
            for name in map_names:
                self.create_subscription(OccupancyGrid, f"/maps/{topic_name(name)}/grid_nav",
                                         lambda m, n=name: self.grids.__setitem__(n, m), LATCHED_QOS)
            self.create_subscription(Int32, "/weather/fog_level", lambda m: setattr(self, "level", int(m.data)),
                                     LATCHED_QOS)
            self.create_subscription(Float32, "/weather/fog_alpha", lambda m: setattr(self, "alpha", float(m.data)),
                                     LATCHED_QOS)
            self.create_subscription(Float32MultiArray, "/weather/fog_estimate",
                                     lambda m: setattr(self, "estimate", [float(v) for v in m.data[:4]]), SENSOR_QOS)

        def on_odom(self, msg):
            p = msg.pose.pose
            self.pose = (p.position.x, p.position.y, yaw_from_quaternion(p.orientation))

        def on_scan(self, msg, kind):
            store, other = (self.raw, self.fog) if kind == "raw" else (self.fog, self.raw)
            k = key(msg)
            if k in other:  # the fog node keeps the time stamp of the clean scan it degraded
                raw, fog = (msg, other.pop(k)) if kind == "raw" else (other.pop(k), msg)
                if self.pose is not None and len(raw.ranges) == len(fog.ranges):
                    angles = fog.angle_min + fog.angle_increment * np.arange(len(fog.ranges))
                    self.pairs.append((angles, np.asarray(raw.ranges, dtype=float),
                                       np.asarray(fog.ranges, dtype=float), self.pose))
                return
            store[k] = msg
            while len(store) > 30:
                store.popitem(last=False)

        def on_radar(self, msg):
            if self.pose is not None:
                self.radar = (read_cloud_xy(msg), self.pose)

        def reset(self):
            self.pairs.clear()
            self.raw.clear()
            self.fog.clear()

        def complete(self):
            return bool(self.pairs) and self.pose is not None and all(n in self.grids for n in map_names)

        def missing(self):
            out = [] if self.pairs else ["/lidar/scan_raw + /lidar/scan"]
            out += [] if self.pose is not None else ["/odom"]
            return out + [f"/maps/{topic_name(n)}/grid_nav" for n in map_names if n not in self.grids]

    return Recorder()


def snapshot(rec, scenario, map_names):
    """Everything for one picture as plain arrays and numbers."""
    grid = scenario.grid
    angles, raw, fog, (x, y, yaw) = rec.pairs[-1]
    cls = classify(raw, fog)
    shares = np.mean([class_shares(classify(r, f)) for _, r, f, _ in rec.pairs], axis=0)
    sx, sy = x + math.cos(yaw) * SETUP.lidar_offset_x, y + math.sin(yaw) * SETUP.lidar_offset_x
    peds = {p.id: p for p in scenario.pedestrians}
    ped_shapes = [peds[k].shape_at(*xy) for k, xy in rec.peds.items() if k in peds]
    gt = rasterize(list(scenario.static) + ped_shapes, grid)
    frame = prepare_scoring(gt, grid, sx, sy, yaw, SETUP.lidar_fov_deg, 10.0, 1)
    level = rec.level if rec.level is not None else -1
    alpha = rec.alpha if rec.alpha is not None else (alpha_from_level(level) if level >= 0 else float("nan"))
    data = {
        "fog_level": level, "alpha": alpha, "robot_pose": np.array([x, y, yaw]),
        "sensor_xy": np.array([sx, sy]), "angles": angles, "range_clean": raw, "range_fog": fog,
        "beam_class": cls, "beam_shares": shares, "ground_truth": gt.astype(np.int8),
        "grid_origin": np.array([grid.origin_x, grid.origin_y]), "grid_resolution": grid.resolution,
        "footprint": np.asarray(scenario.footprint, dtype=float),
        "estimate": np.array(rec.estimate if rec.estimate else [np.nan] * 4, dtype=float),
        "map_names": np.array(map_names),
    }
    if rec.radar is not None:
        (rx, ry), (px, py, pyaw) = rec.radar
        ox, oy = px + math.cos(pyaw) * SETUP.radar_offset_x, py + math.sin(pyaw) * SETUP.radar_offset_x
        data["radar_xy"] = np.c_[ox + math.cos(pyaw) * rx - math.sin(pyaw) * ry,
                                 oy + math.sin(pyaw) * rx + math.cos(pyaw) * ry]
    else:
        data["radar_xy"] = np.zeros((0, 2))
    for k, name in enumerate(map_names):
        msg = rec.grids[name]
        cells = np.asarray(msg.data, dtype=np.int8).reshape(grid.ny, grid.nx)
        counts, err = score_prepared(frame, cells >= 100), map_error(frame, cells >= 100)
        data[f"map{k}"] = cells
        data[f"map{k}_scores"] = np.array([counts.precision, counts.recall, counts.f1, counts.accuracy, err.rmse])
    return data


def spin_for(rec, seconds):
    import rclpy
    end = time.time() + seconds
    while time.time() < end:
        rclpy.spin_once(rec, timeout_sec=0.05)


def set_fog_level(rec, level):
    """ros2 param set /fog_lidar_node fog_level <level>, from inside this script."""
    import rclpy
    from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
    from rcl_interfaces.srv import SetParameters
    client = rec.create_client(SetParameters, "/fog_lidar_node/set_parameters")
    if not client.wait_for_service(timeout_sec=5.0):
        sys.exit("fog_lidar_node is not running - start perception (or bringup) first")
    request = SetParameters.Request()
    request.parameters = [Parameter(name="fog_level", value=ParameterValue(
        type=ParameterType.PARAMETER_INTEGER, integer_value=int(level)))]
    future = client.call_async(request)
    rclpy.spin_until_future_complete(rec, future, timeout_sec=5.0)
    if future.result() is None or not future.result().results[0].successful:
        sys.exit(f"could not set fog_level {level}")
    rec.destroy_client(client)


def capture(args, scenario):
    import rclpy
    rclpy.init()
    rec = make_recorder(scenario, args.maps)
    saved = []
    try:
        spin_for(rec, 1.0)
        levels = args.levels if args.sweep else [None]
        original = rec.level
        for level in levels:
            if level is not None:
                set_fog_level(rec, level)
                print(f"fog level {level}: waiting {args.wait:.0f} s for the maps to settle ...")
                rec.reset()
            spin_for(rec, args.wait if level is not None else 0.5)
            deadline = time.time() + 10.0
            while not rec.complete() and time.time() < deadline:
                spin_for(rec, 0.2)
            if not rec.complete():
                sys.exit("no data from " + ", ".join(rec.missing()) + " - is the simulation with perception running?")
            data = snapshot(rec, scenario, args.maps)
            saved.append(save_and_draw(data, args.out))
        if args.sweep and original is not None:
            set_fog_level(rec, original)
            print(f"fog level set back to {original}")
    finally:
        rec.destroy_node()
        rclpy.try_shutdown()
    return saved


# --------------------------------------------------------------------- files
def save_and_draw(data, out):
    os.makedirs(out, exist_ok=True)
    stem = os.path.join(out, f"fog{data['fog_level']}")
    np.savez_compressed(stem + ".npz", **data)
    try:
        from scipy.io import savemat
        savemat(stem + ".mat", {k: (v if not isinstance(v, np.ndarray) or v.dtype.kind != "U" else v.tolist())
                                for k, v in data.items()})
    except ImportError:
        pass
    draw_snapshot(data, stem + ".png")
    print("wrote", stem + ".png", "(+ .npz, .mat)")
    return stem + ".npz"


def load(path):
    with np.load(path, allow_pickle=False) as f:
        data = {k: f[k] for k in f.files}
    data["fog_level"] = int(data["fog_level"])
    return data


def show(path):
    if IN_NOTEBOOK:
        from IPython.display import Image, display
        display(Image(filename=path))


# ------------------------------------------------------------------- figures
def styled(draw):
    """Use the project style for one figure without changing the caller's matplotlib settings."""
    def wrapper(*args, **kwargs):
        with plt.rc_context():
            apply_style()
            return draw(*args, **kwargs)
    return wrapper


@styled
def draw_snapshot(data, path):
    x, y, yaw = data["robot_pose"]
    sx, sy = data["sensor_xy"]
    res = float(data["grid_resolution"])
    gt = data["ground_truth"].astype(bool)
    ox, oy = data["grid_origin"]
    extent = [ox, ox + gt.shape[1] * res, oy, oy + gt.shape[0] * res]
    xlim, ylim = (x - 3.0, x + 17.0), (-4.2, 4.2)
    level, alpha = data["fog_level"], float(data["alpha"])
    vis = mor_from_alpha(alpha) if np.isfinite(alpha) else float("nan")
    names = [str(n) for n in data["map_names"]]

    fig, axes = plt.subplots(2, 2, figsize=(14.0, 6.9), sharex=True, sharey=True)
    fig.subplots_adjust(hspace=0.28, wspace=0.06)

    c, s = math.cos(yaw), math.sin(yaw)
    fp = np.vstack([data["footprint"], data["footprint"][:1]])
    fp_x, fp_y = x + c * fp[:, 0] - s * fp[:, 1], y + s * fp[:, 0] + c * fp[:, 1]

    def frame(ax, title):
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_aspect("equal")
        ax.set_title(title)
        ax.grid(False)
        ax.plot(fp_x, fp_y, color=INK, linewidth=1.4, zorder=6)

    def truth_fill(ax):
        shade = np.ma.masked_where(~gt, np.ones_like(gt, dtype=float))
        ax.imshow(shade, extent=extent, origin="lower", cmap=ListedColormap([GRID]), interpolation="nearest",
                  zorder=1)

    def points(r, mask):
        a = data["angles"][mask] + yaw
        return sx + r[mask] * np.cos(a), sy + r[mask] * np.sin(a)

    clean, fog, cls = data["range_clean"], data["range_fog"], data["beam_class"]
    ax = axes[0, 0]
    frame(ax, "1  Clean LiDAR scan (Gazebo)")
    truth_fill(ax)
    px, py = points(clean, np.isfinite(clean))
    ax.scatter(px, py, s=5, color=LIDAR, linewidths=0, zorder=4)
    boxed = dict(loc="lower left", frameon=True, facecolor=SURFACE, edgecolor=AXIS, framealpha=0.92)
    ax.legend(handles=[Line2D([], [], color=LIDAR, marker="o", linestyle="", markersize=4, label="LiDAR return"),
                       Patch(color=GRID, label="real obstacle")], ncol=2, **boxed)

    ax = axes[0, 1]
    title = (f"2  The same scan in fog level {level} (visibility {vis:.0f} m)" if np.isfinite(vis) and vis < 1e5
             else f"2  The same scan, fog level {level} (clear air)")
    frame(ax, title)
    truth_fill(ax)
    kx, ky = points(fog, cls == KEPT)
    ex, ey = points(fog, cls == ECHO)
    lx, ly = points(clean, cls == LOST)
    ax.scatter(kx, ky, s=5, color=LIDAR, linewidths=0, zorder=4)
    ax.scatter(lx, ly, s=14, facecolors="none", edgecolors=INK_MUTED, linewidths=0.7, zorder=3)
    ax.scatter(ex, ey, s=12, color=ECHO_COLOUR, marker="x", linewidths=0.9, zorder=5)
    n = [int(np.sum(cls == k)) for k in (KEPT, ECHO, LOST)]
    ax.legend(handles=[
        Line2D([], [], color=LIDAR, marker="o", linestyle="", markersize=4, label=f"{CLASS_LABELS[0]} ({n[0]})"),
        Line2D([], [], color=ECHO_COLOUR, marker="x", markeredgecolor=ECHO_COLOUR, markeredgewidth=1.2,
               linestyle="", markersize=5, label=f"{CLASS_LABELS[1]} ({n[1]})"),
        Line2D([], [], color=INK_MUTED, marker="o", markerfacecolor="none", markeredgecolor=INK_MUTED,
               markeredgewidth=0.9, linestyle="", markersize=5, label=f"{CLASS_LABELS[2]} ({n[2]})")],
        ncol=3, **boxed)

    for k, ax in enumerate(axes[1]):
        if f"map{k}" not in data:
            ax.set_visible(False)
            continue
        name = names[k]
        cells = data[f"map{k}"].astype(int)
        index = np.where(cells < 0, 0, np.where(cells >= 100, 2, 1))
        frame(ax, f"{3 + k}  Map: {label_of(name)}")
        ax.imshow(index, extent=extent, origin="lower", cmap=MAP_CMAP, vmin=0, vmax=2, interpolation="nearest",
                  zorder=1)
        ax.contour(ox + (np.arange(gt.shape[1]) + 0.5) * res, oy + (np.arange(gt.shape[0]) + 0.5) * res,
                   gt.astype(float), levels=[0.5], colors=TRUTH, linewidths=1.1, zorder=3)
        if name.startswith("fused") or name.startswith("radar"):
            radar = data["radar_xy"]
            if len(radar):
                ax.scatter(radar[:, 0], radar[:, 1], s=16, color=RADAR, linewidths=0, zorder=5)
        p, r, f1, acc, rmse = data[f"map{k}_scores"]
        ax.text(0.99, 0.97, f"this moment:  F1 {f1:.2f}   precision {p:.2f}   recall {r:.2f}   map error {rmse:.2f} m",
                transform=ax.transAxes, ha="right", va="top", fontsize=8.5, color=INK,
                bbox=dict(boxstyle="round,pad=0.25", facecolor=SURFACE, edgecolor=AXIS, linewidth=0.6), zorder=7)
    for ax in axes[1]:
        ax.set_xlabel("x along the footpath [m]")
    for ax in axes[:, 0]:
        ax.set_ylabel("y [m]")

    handles = [Patch(facecolor=INK, label="occupied"), Patch(facecolor=SURFACE, edgecolor=AXIS, label="free"),
               Patch(facecolor="#f1f0ec", edgecolor=AXIS, label="not seen yet"),
               Line2D([], [], color=TRUTH, linewidth=1.4, label="real obstacle (outline)"),
               Line2D([], [], color=RADAR, marker="o", linestyle="", markersize=4, label="radar detection"),
               Line2D([], [], color=INK, linewidth=1.4, label="wheelchair")]
    fig.legend(handles=handles, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.02))
    est = data["estimate"]
    head = (f"Fog level {level} (visibility {vis:.0f} m)" if np.isfinite(vis) and vis < 1e5
            else f"Fog level {level} (clear air)") + f", wheelchair at x = {x:.1f} m"
    if np.isfinite(est[0]):
        head += ("   |   visibility estimated by the wheelchair: clear air" if est[0] <= math.log(20.0) / 300.0
                 else f"   |   visibility estimated by the wheelchair: {est[3]:.0f} m")
    fig.suptitle(head, x=0.125, ha="left", fontsize=11, color=INK_SECONDARY)
    fig.savefig(path)
    plt.close(fig)
    show(path)


@styled
def draw_levels(paths, out):
    """Summary over the saved snapshots: what fog does to the beams, and the map quality at those moments."""
    snaps = sorted((load(p) for p in paths), key=lambda d: d["fog_level"])
    snaps = [d for d in snaps if 0 <= d["fog_level"] <= 4]
    if not snaps:
        sys.exit("no snapshots with a fog level 0..4 found")
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 3.9), gridspec_kw={"width_ratios": [1.15, 1]})
    levels = [d["fog_level"] for d in snaps]
    shares = np.array([d["beam_shares"] for d in snaps]) * 100.0
    bottom = np.zeros(len(snaps))
    for k, (label, colour) in enumerate(zip(CLASS_LABELS, [LIDAR, ECHO_COLOUR, INK_MUTED])):
        left.bar(levels, shares[:, k], bottom=bottom, width=0.62, color=colour, edgecolor=SURFACE, linewidth=1.5,
                 label=label, zorder=3)
        for lv, b, v in zip(levels, bottom, shares[:, k]):
            if v >= 6.0:
                left.text(lv, b + v / 2.0, f"{v:.0f} %", ha="center", va="center", fontsize=8.5,
                          color=SURFACE if colour != INK_MUTED else INK, zorder=4)
        bottom += shares[:, k]
    fog_axis(left)
    left.set_ylim(0, 100)
    left.set_ylabel("Share of the LiDAR beams [%]")
    left.set_title("What fog does to the LiDAR beams")
    left.legend(loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=3)
    left.grid(axis="x", visible=False)

    names = [str(n) for n in snaps[0]["map_names"]]
    for k, name in enumerate(names):
        style = MODE_STYLE.get(name.split("@")[0], (name, INK_SECONDARY, "o"))
        f1 = [d[f"map{k}_scores"][2] if f"map{k}_scores" in d else np.nan for d in snaps]
        right.plot(levels, f1, color=style[1], marker=style[2], label=label_of(name), zorder=3)
        right.annotate(f"{f1[-1]:.2f}", (levels[-1], f1[-1]), xytext=(8, 0), textcoords="offset points",
                       va="center", fontsize=9, color=INK_SECONDARY, annotation_clip=False)
    fog_axis(right)
    right.set_ylim(0, 1.03)
    right.set_ylabel("F1 score of the map at that moment")
    right.set_title("Map quality at the same moments")
    right.legend(loc="lower left")
    x_pos = [float(d["robot_pose"][0]) for d in snaps]
    if max(x_pos) - min(x_pos) < 0.5:
        where = f"One moment per fog level, all at the same place (x = {x_pos[0]:.1f} m)"
    else:
        where = (f"One moment per fog level, taken while driving, so at different places "
                 f"(x = {min(x_pos):.1f} to {max(x_pos):.1f} m)")
    fig.text(0.01, -0.25, f"{where}. An illustration only: averages over all runs are in fig_f1.png.\n"
             "Beams with neither a target nor an echo are left out.", fontsize=8.5, color=INK_MUTED, va="top")
    fig.subplots_adjust(wspace=0.28)
    path = os.path.join(out, "fog_levels.png")
    fig.savefig(path)
    plt.close(fig)
    print("wrote", path)
    show(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="~/wheelchair_snapshots", help="output folder")
    parser.add_argument("--maps", nargs=2, default=["lidar_only", "fused_adaptive"],
                        help="the two maps to compare (must be built by fusion_node)")
    parser.add_argument("--sweep", action="store_true", help="go through the fog levels and take one picture each")
    parser.add_argument("--levels", type=int, nargs="+", default=[0, 1, 2, 3, 4], help="fog levels of --sweep")
    parser.add_argument("--wait", type=float, default=4.0, help="seconds to wait after changing the fog")
    parser.add_argument("--combine", action="store_true", help="only redraw fog_levels.png from saved snapshots")
    parser.add_argument("--scenario", default=DEFAULT_SCENARIO)
    args = parser.parse_args(argv)
    args.out = os.path.expanduser(args.out)
    try:
        if args.combine:
            draw_levels(sorted(glob.glob(os.path.join(args.out, "fog[0-9].npz"))), args.out)
            return
        saved = capture(args, load_scenario(os.path.expanduser(args.scenario)))
        if args.sweep:
            draw_levels(saved, args.out)
    finally:
        if IN_NOTEBOOK:
            matplotlib.use(_BACKEND)


if __name__ == "__main__":
    main()
