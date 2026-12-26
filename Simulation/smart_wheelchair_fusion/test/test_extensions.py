"""Tests of the parts added in the ROS 2 Jazzy version.

    python3 -m pytest test/ -q

* fog-density estimator (core/fog_estimator.py)
* map bank: several maps on identical data (core/mapbank.py)
* map error / RMSE metric (core/metrics.py)
* paired offline replay (core/replay.py)
* helpers of the launch files (launch_helpers.py)
* speed governor and the wait-only behaviour tree (core/speed_governor.py, launch_helpers.py)
"""
import os

import numpy as np
import pytest
import yaml

from smart_wheelchair_fusion.core.fog_estimator import FogDensityEstimator
from smart_wheelchair_fusion.core.fog_model import FogLidarModel, alpha_from_level, mor_from_alpha
from smart_wheelchair_fusion.core.mapbank import (DEFAULT_MAPS, EXPERIMENT_MAPS, MapBank, parse_map_spec,
                                                  topic_name)
from smart_wheelchair_fusion.core.metrics import (MapError, map_error, obstacle_distance, prepare_scoring,
                                                  score_grid, score_prepared)
from smart_wheelchair_fusion.core.pipeline import DEFAULT_ROUTE, SensorSetup
from smart_wheelchair_fusion.core.replay import run_paired
from smart_wheelchair_fusion.core.scenario import GridSpec, Shape, load_scenario, rasterize
from smart_wheelchair_fusion.core.sim2d import OfflineWorld, follow_polyline, sensor_pose
from smart_wheelchair_fusion.launch_helpers import (bridge_entries, needs_pessimistic_radar,
                                                    resolve_display, resolve_maps, rviz_layout)

ROOT = os.path.join(os.path.dirname(__file__), "..")
SCENARIO = os.path.join(ROOT, "config", "scenario_campus_footpath.yaml")
SHORT_ROUTE = np.array([[2.0, 0.0], [6.0, -0.35], [9.5, -0.35], [13.0, 0.0], [16.0, 0.0]])


@pytest.fixture(scope="module")
def scenario():
    return load_scenario(SCENARIO)


# ------------------------------------------------------------- fog estimator
def _estimate(scenario, level, seconds=8.0, seed=3):
    setup = SensorSetup()
    angles = setup.lidar_angles()
    rng = np.random.default_rng(seed)
    fog = FogLidarModel(alpha_from_level(level))
    est = FogDensityEstimator()
    world = OfflineWorld(scenario, np.random.default_rng(seed + 1000), jitter=True)
    dt = 1.0 / 15.0
    trace = []
    for k in range(int(seconds / dt)):
        x, y, yaw = follow_polyline(DEFAULT_ROUTE, k * dt)
        world.step(dt, x, y)
        sx, sy, syaw = sensor_pose(x, y, yaw, setup.lidar_offset_x)
        clean, refl = world.scan(sx, sy, syaw, angles, fog.p.range_max)
        ranges, intensity, _ = fog.apply(clean + rng.normal(0.0, 0.01, clean.size), refl, rng)
        trace.append(est.update(ranges, intensity, dt))
    return np.asarray(trace), est


@pytest.mark.parametrize("level", [1, 3, 4])
def test_fog_estimator_finds_the_fog_density(scenario, level):
    trace, est = _estimate(scenario, level)
    true = alpha_from_level(level)
    settled = trace[len(trace) // 4:]
    assert np.sqrt(np.mean((settled - true) ** 2)) < 0.2 * true  # within 20 % (RMSE)
    lo, hi = est.alpha_interval(0.9)
    assert lo <= est.alpha <= hi
    assert est.visibility == pytest.approx(mor_from_alpha(est.alpha))


def test_fog_estimator_reports_clear_air(scenario):
    trace, est = _estimate(scenario, 0)
    assert trace[-1] < 0.015  # visibility estimate above 200 m
    assert est.visibility > 200.0


# ----------------------------------------------------------------- map bank
def test_map_names_and_topics():
    assert topic_name("fused_adaptive@alpha_x0.5") == "fused_adaptive__alpha_x0p5"
    assert parse_map_spec("fused_adaptive@fog_estimated").fog_source == "estimated"
    assert parse_map_spec("fused_adaptive@radar_pessimistic").radar_source == "pessimistic"
    assert parse_map_spec("fused_adaptive@alpha_x2").alpha_scale == 2.0
    for bad in ("lidar_fused", "lidar_only@fog_estimated", "lidar_only@radar_pessimistic",
                "fused_adaptive@alpha_xbad", "fused_adaptive@colour"):
        with pytest.raises(ValueError):
            parse_map_spec(bad)
    assert len({topic_name(m) for m in EXPERIMENT_MAPS}) == len(EXPERIMENT_MAPS)


def test_map_bank_feeds_identical_data_to_every_map(scenario):
    g = scenario.grid
    grid_args = dict(origin_x=g.origin_x, origin_y=g.origin_y, width_m=g.width, height_m=g.height,
                     resolution=g.resolution)
    bank = MapBank(["fused_adaptive", "fused_adaptive@alpha_x1", "lidar_only", "fused_adaptive@fog_estimated"],
                   grid_args)
    bank.set_true_alpha(0.10)
    bank.set_estimated_alpha(0.10)
    angles = np.linspace(-1.0, 1.0, 61)
    ranges = np.full(angles.size, 4.0)
    bank.update_lidar(2.0, 0.0, 0.0, angles, ranges, np.full(angles.size, 50.0))
    bank.update_radar("nominal", 2.0, 0.0, 0.0, np.array([4.0]), np.array([0.0]))
    same = bank["fused_adaptive"].grid.L
    assert np.array_equal(same, bank["fused_adaptive@alpha_x1"].grid.L)  # same spec, same data
    assert np.array_equal(same, bank["fused_adaptive@fog_estimated"].grid.L)  # estimate == truth here
    assert not np.array_equal(same, bank["lidar_only"].grid.L)  # different method
    assert set(bank.timing_report()) == set(bank.names())


# ---------------------------------------------------------------- map error
def test_map_error_is_zero_for_a_perfect_map_and_measures_phantoms():
    grid = GridSpec(0.0, -5.0, 20.0, 10.0, 0.1)
    wall = Shape("wall", "box", 10.0, 0.0, sx=0.4, sy=6.0)
    gt = rasterize([wall], grid)
    frame = prepare_scoring(gt, grid, 5.0, 0.0, 0.0, 240.0, 10.0, 1)
    assert map_error(frame, gt).rmse == pytest.approx(0.0, abs=1e-9)
    phantom = gt.copy()
    phantom |= rasterize([Shape("ghost", "cylinder", 7.0, 0.0, radius=0.15)], grid)  # 2.8 m in front of it
    err = map_error(frame, phantom)
    assert 0.0 < err.rmse and 2.5 < err.max < 3.0
    assert (MapError() + err).n == err.n
    assert score_prepared(frame, gt).f1 == pytest.approx(score_grid(gt, gt, grid, 5.0, 0.0, 0.0).f1)
    d = obstacle_distance(gt, grid.resolution)
    assert d[gt].max() == 0.0 and d.max() > 5.0


# ------------------------------------------------------------ paired replay
def test_paired_replay_scores_every_map_on_the_same_frames(scenario):
    res = run_paired(scenario, fog_level=3, seed=1, route=SHORT_ROUTE,
                     maps=["fused_adaptive", "lidar_only", "fused_adaptive@fog_estimated"])
    frames = {name: r.frames for name, r in res.maps.items()}
    assert len(set(frames.values())) == 1 and next(iter(frames.values())) > 10
    fused, lidar = res.maps["fused_adaptive"], res.maps["lidar_only"]
    assert fused.counts.f1 > lidar.counts.f1 + 0.1  # fog echoes hurt the baseline
    assert fused.error.rmse < lidar.error.rmse  # and put obstacles where there are none
    assert lidar.false_block_fraction > 0.8 and fused.false_block_fraction < 0.2
    est = res.maps["fused_adaptive@fog_estimated"]
    assert abs(est.counts.f1 - fused.counts.f1) < 0.03  # estimating the fog costs almost nothing
    assert res.alpha_rmse < 0.02


# ------------------------------------------------------------ launch helpers
def test_launch_helpers_map_lists():
    assert resolve_maps("default", "fused_adaptive") == list(DEFAULT_MAPS)
    assert resolve_maps("experiment", "fused_adaptive") == list(EXPERIMENT_MAPS)
    assert resolve_maps("lidar_only, fused_adaptive", "fused_naive") == ["fused_naive", "lidar_only",
                                                                         "fused_adaptive"]
    with pytest.raises(ValueError):
        resolve_maps("lidar_only,fused_adaptiv", "fused_adaptive")
    maps = resolve_maps("default", "fused_adaptive")
    assert resolve_display("auto", maps, "fused_adaptive") == ["lidar_only"]
    assert resolve_display("auto", maps, "lidar_only") == ["fused_adaptive"]
    assert resolve_display("none", maps, "fused_adaptive") == [""]  # never an empty list parameter
    assert resolve_display("lidar_only,radar_only,unknown", maps, "fused_adaptive") == ["lidar_only", "radar_only"]
    assert needs_pessimistic_radar(EXPERIMENT_MAPS) and not needs_pessimistic_radar(DEFAULT_MAPS)


def test_launch_helpers_bridge_and_rviz(scenario):
    entries = bridge_entries([p.id for p in scenario.pedestrians])
    topics = {e["ros_topic_name"]: e for e in entries}
    for key in ("/clock", "/cmd_vel", "/odom", "/tf", "/joint_states", "/lidar/scan_raw", "/radar/scan_raw"):
        assert key in topics
    assert topics["/cmd_vel"]["direction"] == "ROS_TO_GZ"
    assert topics["/tf"]["gz_type_name"] == "gz.msgs.Pose_V"
    for ped in scenario.pedestrians:
        assert topics[f"/{ped.id}/cmd_vel"]["direction"] == "ROS_TO_GZ"
        assert topics[f"/{ped.id}/odom"]["direction"] == "GZ_TO_ROS"
    with open(os.path.join(ROOT, "rviz", "wheelchair.rviz"), encoding="utf-8") as handle:
        base = yaml.safe_load(handle)
    cfg = rviz_layout(base, ["lidar_only", "fused_naive"], 10.5, topic_name)
    names = [d["Name"] for d in cfg["Visualization Manager"]["Displays"]]
    lanes = [d for d in cfg["Visualization Manager"]["Displays"] if d["Name"].startswith("Lane")]
    assert [d["Topic"]["Value"] for d in lanes] == ["/display/lidar_only", "/display/fused_naive"]
    assert names.index("Lane 1: LiDAR only") == names.index("Fused grid (probability)") + 1
    assert cfg["Visualization Manager"]["Views"]["Current"]["Y"] > 0.0
    assert yaml.safe_load(yaml.safe_dump(cfg)) == cfg  # writes back as valid YAML


# ------------------------------------------------------------- snapshot tool
def test_snapshot_beam_classes():
    """scripts/snapshot_figure.py: fate of each beam, clean scan against the scan in fog."""
    import sys
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from snapshot_figure import ECHO, KEPT, LOST, NONE, class_shares, classify

    raw = np.array([5.0, 5.0, 5.0, np.inf, np.inf])
    fog = np.array([5.05, 1.2, np.inf, 1.0, np.inf])
    cls = classify(raw, fog)
    assert list(cls) == [KEPT, ECHO, LOST, ECHO, NONE]
    assert np.allclose(class_shares(cls), [0.25, 0.5, 0.25])


def test_footpath_keepout_mask(scenario):
    """Nav2 keep-out mask: drivable on the paving, not on the lawn; start and goal are drivable."""
    from smart_wheelchair_fusion.core.scenario import drivable_mask

    g = scenario.grid
    on_path = drivable_mask(scenario.strips, g.origin_x, g.origin_y, g.resolution, g.nx, g.ny)

    def at(x, y):
        return on_path[int((y - g.origin_y) / g.resolution), int((x - g.origin_x) / g.resolution)]

    assert at(*scenario.start[:2]) and at(*scenario.goal[:2])
    assert at(18.5, 0.0) and at(35.5, -4.0)  # between the bollards; on the crossing walkway
    assert not at(15.0, -3.0) and not at(25.0, -2.5) and not at(5.0, 4.0)  # lawn and behind the building


# ------------------------------------------------------------- speed governor
JAZZY_LIKE_TREE = """<!--
  default tree (shape of Nav2 Jazzy's navigate_to_pose_w_replanning_and_recovery.xml)
-->
<root BTCPP_format="4" main_tree_to_execute="MainTree">
  <BehaviorTree ID="MainTree">
    <RecoveryNode number_of_retries="6" name="NavigateRecovery">
      <PipelineSequence name="NavigateWithReplanning">
        <ControllerSelector selected_controller="{selected_controller}" default_controller="FollowPath" topic_name="controller_selector"/>
        <PlannerSelector selected_planner="{selected_planner}" default_planner="GridBased" topic_name="planner_selector"/>
        <RateController hz="1.0">
          <RecoveryNode number_of_retries="1" name="ComputePathToPose">
            <ComputePathToPose goal="{goal}" path="{path}" planner_id="{selected_planner}" error_code_id="{compute_path_error_code}"/>
            <ClearEntireCostmap name="ClearGlobalCostmap-Context" service_name="global_costmap/clear_entirely_global_costmap"/>
          </RecoveryNode>
        </RateController>
        <RecoveryNode number_of_retries="1" name="FollowPath">
          <FollowPath path="{path}" controller_id="{selected_controller}" error_code_id="{follow_path_error_code}"/>
          <ClearEntireCostmap name="ClearLocalCostmap-Context" service_name="local_costmap/clear_entirely_local_costmap"/>
        </RecoveryNode>
      </PipelineSequence>
      <ReactiveFallback name="RecoveryFallback">
        <GoalUpdated/>
        <RoundRobin name="RecoveryActions">
          <Sequence name="ClearingActions">
            <ClearEntireCostmap name="ClearLocalCostmap-Subtree" service_name="local_costmap/clear_entirely_local_costmap"/>
            <ClearEntireCostmap name="ClearGlobalCostmap-Subtree" service_name="global_costmap/clear_entirely_global_costmap"/>
          </Sequence>
          <Spin spin_dist="1.57" error_code_id="{spin_error_code}"/>
          <Wait wait_duration="5.0"/>
          <BackUp backup_dist="0.30" backup_speed="0.15" error_code_id="{backup_error_code}"/>
        </RoundRobin>
      </ReactiveFallback>
    </RecoveryNode>
  </BehaviorTree>
</root>
"""


def test_wait_only_tree_drops_spin_and_backup_and_keeps_the_rest():
    import xml.etree.ElementTree as ET

    from smart_wheelchair_fusion.launch_helpers import wait_only_bt

    text = wait_only_bt(JAZZY_LIKE_TREE, wait_s=3.0)
    assert text is not None
    root = ET.fromstring(text.split("-->", 1)[1])
    tags = [e.tag for e in root.iter()]
    assert "Spin" not in tags and "BackUp" not in tags
    assert root.get("BTCPP_format") == "4" and root.get("main_tree_to_execute") == "MainTree"
    robin = next(root.iter("RoundRobin"))
    assert [c.tag for c in robin] == ["Sequence", "Wait"]
    assert next(root.iter("Wait")).get("wait_duration") == "3"
    before = ET.fromstring(JAZZY_LIKE_TREE)
    for tag in ("FollowPath", "ComputePathToPose", "ClearEntireCostmap", "RecoveryNode", "RateController",
                "GoalUpdated", "ControllerSelector", "PlannerSelector"):
        assert tags.count(tag) == sum(1 for e in before.iter() if e.tag == tag), tag
    follow = next(root.iter("FollowPath"))
    assert follow.attrib == next(before.iter("FollowPath")).attrib
    outer = next(root.iter("RecoveryNode"))
    assert outer.get("number_of_retries") == "6" and outer.get("name") == "NavigateRecovery"


def test_wait_only_tree_refuses_unexpected_trees():
    from smart_wheelchair_fusion.launch_helpers import wait_only_bt

    assert wait_only_bt("<root><not closed></root>") is None
    no_wait = JAZZY_LIKE_TREE.replace('<Wait wait_duration="5.0"/>', "")
    assert wait_only_bt(no_wait) is None
    only_spin = ('<root BTCPP_format="4"><BehaviorTree ID="MainTree"><RoundRobin><Spin spin_dist="1.57"/>'
                 '</RoundRobin><Wait wait_duration="1"/></BehaviorTree></root>')
    assert wait_only_bt(only_spin) is None  # the RoundRobin would be empty


def test_site_plan_flag(scenario):
    plan = {s.id: s.mapped for s in scenario.static}
    assert plan["standing_person"] is False
    assert all(v for k, v in plan.items() if k != "standing_person")
    ped = scenario.pedestrians[0]
    assert ped.shape_at(0.0, 0.0).mapped is False
    assert scenario.static[0].moved(1.0, 2.0).mapped is True


def test_speed_limit_ramp_and_smoothing():
    from smart_wheelchair_fusion.core.speed_governor import GovernorSettings, smooth, speed_percent

    s = GovernorSettings(slow_from=3.0, slowest_at=0.8, min_percent=25.0)
    assert speed_percent(float("inf"), s) == 100.0
    assert speed_percent(3.0, s) == 100.0 and speed_percent(5.0, s) == 100.0
    assert speed_percent(0.8, s) == 25.0 and speed_percent(0.0, s) == 25.0
    assert speed_percent(1.9, s) == pytest.approx(62.5)
    assert smooth(100.0, 30.0, 0.1, 40.0) == 30.0  # slows down at once
    assert smooth(30.0, 100.0, 0.5, 40.0) == pytest.approx(50.0)  # speeds up gradually
    assert smooth(90.0, 100.0, 1.0, 40.0) == 100.0
    with pytest.raises(ValueError):
        GovernorSettings(slow_from=1.0, slowest_at=2.0).check()


def _governor(scenario):
    from smart_wheelchair_fusion.core.speed_governor import GovernorSettings, SpeedGovernor

    g = scenario.grid
    return SpeedGovernor(scenario, GovernorSettings(), g.origin_x, g.origin_y, g.resolution, g.nx, g.ny)


def test_speed_governor_ignores_the_site_plan_along_the_whole_route(scenario):
    """A perfect map of walls, hedges and furniture never slows the chair down - except the standing person."""
    gov = _governor(scenario)
    known = rasterize([s for s in scenario.static if s.mapped], scenario.grid)
    length = float(np.sum(np.hypot(*np.diff(DEFAULT_ROUTE, axis=0).T)))
    for d in np.arange(0.0, length, 0.25):
        x, y, yaw = follow_polyline(DEFAULT_ROUTE, d)
        gap, _ = gov.nearest_gap(known, x, y, yaw)
        assert gap == float("inf"), (round(x, 2), round(y, 2), gap)
    everything = rasterize(scenario.static, scenario.grid)
    gap, _ = gov.nearest_gap(everything, 29.0, 0.4, 0.0)  # 2.5 m before the standing person
    assert 1.0 < gap < 2.5
    gap, _ = gov.nearest_gap(everything, 33.0, 0.4, 0.0)  # past it: behind the drive axle
    assert gap == float("inf")


def test_speed_governor_reacts_to_people_ahead_only(scenario):
    gov = _governor(scenario)
    grid = scenario.grid
    known = rasterize(scenario.static, grid)
    person = scenario.pedestrians[0]

    def gap_with_person(px, py, x=20.0, y=0.0, yaw=0.0):
        occ = known | rasterize([person.shape_at(px, py)], grid)
        return gov.nearest_gap(occ, x, y, yaw)[0]

    ahead = gap_with_person(22.0, 0.0)  # 2 m ahead of the drive axle, front at 0.57 m, radius 0.25
    assert ahead == pytest.approx(2.0 - 0.57 - 0.25, abs=0.11)
    assert gap_with_person(17.5, 0.0) == float("inf")  # behind
    beside = gap_with_person(20.3, -1.0)  # next to the front half
    assert beside == pytest.approx(1.0 - 0.33 - 0.25, abs=0.11)
    turned = gap_with_person(22.0, 0.0, yaw=np.pi)  # chair facing away
    assert turned == float("inf")
    assert gov.last_cell is None
    gov.nearest_gap(known | rasterize([person.shape_at(22.0, 0.0)], grid), 20.0, 0.0, 0.0)
    assert gov.last_cell is not None and abs(gov.last_cell[0] - 21.75) < 0.11
    # a ghost obstacle (one cell) in the middle of the path slows the chair down as well
    ghost = known.copy()
    ghost[int((0.0 - grid.origin_y) / grid.resolution), int((21.5 - grid.origin_x) / grid.resolution)] = True
    assert gov.nearest_gap(ghost, 20.0, 0.0, 0.0)[0] < 1.0
    assert gov.matches(grid.origin_x, grid.origin_y, grid.resolution, grid.nx, grid.ny)
    assert not gov.matches(grid.origin_x + 1.0, grid.origin_y, grid.resolution, grid.nx, grid.ny)
