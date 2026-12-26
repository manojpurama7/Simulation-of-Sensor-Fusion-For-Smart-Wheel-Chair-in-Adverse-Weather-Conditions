"""Unit tests of the ROS-independent algorithms.

Run without ROS:   python3 -m pytest test/test_core.py -q
Run with colcon:   colcon test --packages-select smart_wheelchair_fusion
"""
import os

import numpy as np
import pytest

from smart_wheelchair_fusion.core import fog_model as fm
from smart_wheelchair_fusion.core.grid import (LidarISM, LogOddsGrid, RadarISM, echo_confidence,
                                               logit)
from smart_wheelchair_fusion.core.metrics import Counts, dilate, score_grid
from smart_wheelchair_fusion.core.pipeline import MODES, PerceptionPipeline, run_offline
from smart_wheelchair_fusion.core.radar_model import (KIND_TARGET, RadarParams, params_from_file,
                                                      simulate_radar)
from smart_wheelchair_fusion.core.scenario import (Shape, clearance, footprint_shape, load_scenario,
                                                   rasterize, signed_distance)
from smart_wheelchair_fusion.core.sim2d import cast_rays
from smart_wheelchair_fusion.core.world_gen import build_world

CONFIG = os.path.join(os.path.dirname(__file__), "..", "config")
SCENARIO = os.path.join(CONFIG, "scenario_campus_footpath.yaml")


@pytest.fixture(scope="module")
def scenario():
    return load_scenario(SCENARIO)


# ------------------------------------------------------------------ fog model
def test_fog_levels_and_visibility():
    assert fm.alpha_from_level(0) == 0.0
    assert fm.mor_from_alpha(0.06) == pytest.approx(49.93, abs=0.05)  # ln(20) / alpha
    assert fm.beta_from_alpha(0.06) == pytest.approx(0.046 / 49.93, rel=1e-3)
    with pytest.raises(ValueError):
        fm.alpha_from_level(7)


def test_clear_air_range_matches_datasheet_anchor():
    """In clear air a 10 % target is seen up to 8 m and brighter targets farther."""
    model = fm.FogLidarModel(0.0)
    assert model.detection_range(0.10) == pytest.approx(8.0, abs=0.06)
    assert model.detection_range(0.90) == pytest.approx(24.0, abs=0.06)  # 8 m * sqrt(9)
    assert model.phantom_margin() == 0.0


def test_detection_range_shrinks_with_fog():
    ranges = [fm.FogLidarModel(a).detection_range(0.10) for a in fm.FOG_LEVELS.values()]
    assert all(a > b for a, b in zip(ranges, ranges[1:]))
    assert ranges[-1] < 0.5 * ranges[0]


def test_fog_echo_grows_with_fog_and_sits_close_to_the_sensor():
    margins = [fm.FogLidarModel(a).phantom_margin() for a in fm.FOG_LEVELS.values()]
    assert all(a < b for a, b in zip(margins, margins[1:]))
    assert margins[1] < 1.0 < margins[3]  # level 1: no phantoms, level 3: phantoms
    assert 0.5 < fm.FogLidarModel(0.2).phantom_range() < 3.0


def test_apply_outcomes_per_beam():
    params = fm.FogLidarParams(power_jitter_db=0.0, soft_noise_octaves=0.0)
    rng = np.random.default_rng(0)
    ranges = np.array([2.0, 12.0, np.inf, -np.inf, 0.01, 0.4])
    refl = np.full(6, 0.3)

    out, intensity, labels = fm.FogLidarModel(0.0, params).apply(ranges, refl, rng)
    assert labels.tolist()[:3] == [fm.LABEL_HARD, fm.LABEL_HARD, fm.LABEL_LOST]
    assert out[0] == 2.0 and out[1] == 12.0 and np.isposinf(out[2])
    assert np.isnan(out[3]) and np.isnan(out[4])  # invalid readings stay invalid
    assert labels[5] == fm.LABEL_HARD and out[5] == 0.4  # no blind zone for close objects

    out, intensity, labels = fm.FogLidarModel(0.2, params).apply(ranges, refl, rng)
    assert labels[0] == fm.LABEL_HARD and out[0] == 2.0  # a near object beats the fog
    assert labels[1] == fm.LABEL_SOFT and out[1] < 3.0  # a far object is replaced by a fog echo
    assert labels[2] == fm.LABEL_SOFT  # an empty beam returns a phantom
    assert labels[5] == fm.LABEL_HARD  # close objects stay visible in dense fog
    assert np.all(intensity[labels != fm.LABEL_LOST] >= 1.0)


def test_lidar_reliability_weight():
    assert fm.lidar_reliability(5.0, 0.0) == 1.0
    assert fm.lidar_reliability(5.0, 0.1) == pytest.approx(np.exp(-1.0))
    assert fm.lidar_reliability(100.0, 0.2, w_min=0.05) == 0.05


# ---------------------------------------------------------------- radar model
def test_radar_quantisation_and_field_of_view():
    params = RadarParams(false_alarms_per_scan=0.0, p_ghost=0.0, p_detect=1.0, sigma_range=0.0)
    angles = np.deg2rad(np.arange(-120.0, 120.01, 0.5))
    ranges = np.full(angles.size, np.inf)
    ranges[np.abs(angles) < np.deg2rad(2.0)] = 10.0  # a 4 degree wide target straight ahead
    scan = simulate_radar(angles, ranges, params, np.random.default_rng(0))
    assert len(scan) >= 2
    assert np.all(scan.kind == KIND_TARGET)
    assert np.allclose(scan.ranges / params.range_res, np.rint(scan.ranges / params.range_res))
    assert np.all(np.abs(scan.ranges - 10.0) <= params.range_res)
    assert np.all(np.abs(scan.azimuths) <= np.deg2rad(3.0))


def test_radar_false_alarms_and_misses():
    params = RadarParams(false_alarms_per_scan=5.0, p_ghost=0.0, p_detect=0.5)
    rng = np.random.default_rng(3)
    angles = np.deg2rad(np.arange(-120.0, 120.01, 0.5))
    empty = np.full(angles.size, np.inf)
    n_fa = [len(simulate_radar(angles, empty, params, rng)) for _ in range(200)]
    assert 4.0 < np.mean(n_fa) < 6.0  # Poisson mean of the clutter
    wall = np.full(angles.size, 8.0)
    scan = simulate_radar(angles, wall, RadarParams(false_alarms_per_scan=0.0, p_ghost=0.0, p_detect=0.5), rng)
    assert 0.3 * params.n_cells < len(scan) < 0.7 * params.n_cells  # about half are missed


# ----------------------------------------------------------------------- grid
def make_grid():
    return LogOddsGrid(-5.0, -5.0, 20.0, 10.0, 0.1)


def test_lidar_update_marks_hit_and_free():
    grid = make_grid()
    angles = np.array([0.0])
    grid.update_lidar(0.0, 0.0, 0.0, angles, np.array([5.0]))
    occ = grid.cells_of([5.0], [0.0])[0]
    free = grid.cells_of([2.5], [0.0])[0]
    assert grid.L.reshape(-1)[occ] == pytest.approx(LidarISM().l_occ)
    assert grid.L.reshape(-1)[free] == pytest.approx(LidarISM().l_free)
    assert grid.occupied_mask().reshape(-1)[occ]  # one clear-weather hit is enough


def test_log_odds_are_additive_and_clamped():
    grid = make_grid()
    for _ in range(50):
        grid.update_lidar(0.0, 0.0, 0.0, np.array([0.0]), np.array([5.0]))
    occ = grid.cells_of([5.0], [0.0])[0]
    free = grid.cells_of([2.5], [0.0])[0]
    assert grid.L.reshape(-1)[occ] == pytest.approx(grid.l_max)
    assert grid.L.reshape(-1)[free] == pytest.approx(grid.l_min)


def test_two_sensors_add_up_in_the_same_cell():
    """The fusion rule: evidence of LiDAR and radar is summed cell by cell."""
    grid = make_grid()
    grid.update_radar(0.0, 0.0, 0.0, np.array([5.075]), np.array([np.deg2rad(0.9)]))
    cell = grid.cells_of([5.05], [0.05])[0]
    after_radar = float(grid.L.reshape(-1)[cell])
    assert after_radar == pytest.approx(RadarISM().l_occ)
    assert not grid.occupied_mask().reshape(-1)[cell]  # one radar hit alone is not enough
    grid.update_lidar(0.0, 0.0, 0.0, np.array([0.01]), np.array([5.05]))
    assert float(grid.L.reshape(-1)[cell]) == pytest.approx(after_radar + LidarISM().l_occ)
    assert grid.occupied_mask().reshape(-1)[cell]


def test_adaptive_weight_scales_lidar_evidence():
    naive, adaptive = make_grid(), make_grid()
    args = (0.0, 0.0, 0.0, np.array([0.0]), np.array([5.0]))
    naive.update_lidar(*args, alpha=0.2, adaptive=False)
    adaptive.update_lidar(*args, alpha=0.2, adaptive=True, clear_range=3.0)
    cell = naive.cells_of([5.0], [0.0])[0]
    cx, cy = naive.centres_of(np.array([cell]))
    weight = float(np.exp(-2.0 * 0.2 * np.hypot(cx, cy))[0])
    assert adaptive.L.reshape(-1)[cell] == pytest.approx(naive.L.reshape(-1)[cell] * weight, rel=1e-5)


def test_clear_air_makes_the_adaptive_update_identical_to_the_standard_one():
    """Extreme condition: without fog the weather-adaptive model must reduce to the standard one."""
    standard, adaptive = make_grid(), make_grid()
    angles = np.deg2rad(np.linspace(-60.0, 60.0, 121))
    ranges = np.full(angles.size, 6.0)
    ranges[::7] = np.inf  # some beams without return
    intensity = np.full(angles.size, 0.3)  # echoes this weak would be discounted in fog
    for grid, flag in ((standard, False), (adaptive, True)):
        grid.update_lidar(0.0, 0.0, 0.0, angles, ranges, alpha=0.0, adaptive=flag, clear_range=8.0,
                          intensities=intensity, fog_echo_level=0.0)
    assert np.count_nonzero(standard.L > 0.0) > 0 and np.count_nonzero(standard.L < 0.0) > 0
    assert np.array_equal(standard.L, adaptive.L) and np.array_equal(standard.observed, adaptive.observed)


def test_echo_confidence_gate():
    assert np.all(echo_confidence(np.array([0.5, 5.0]), 0.0) == 1.0)  # no fog echo: trust all
    conf = echo_confidence(np.array([1.0, 1.5, 2.25, 3.0, 10.0]), 1.0)
    assert conf.tolist() == pytest.approx([0.0, 0.0, 0.5, 1.0, 1.0])


def test_fog_echoes_do_not_become_obstacles_in_adaptive_mode():
    """Standing in open space in dense fog: the standard model builds a phantom ring,
    the weather-adaptive model keeps the surroundings free."""
    rng = np.random.default_rng(0)
    model = fm.FogLidarModel(0.2)
    angles = np.deg2rad(np.linspace(-120.0, 120.0, 721))
    standard, adaptive = LogOddsGrid(-5, -5, 10, 10, 0.1), LogOddsGrid(-5, -5, 10, 10, 0.1)
    for _ in range(60):
        ranges, intensity, _ = model.apply(np.full(angles.size, np.inf), None, rng)
        standard.update_lidar(0, 0, 0, angles, ranges, alpha=0.2, adaptive=False)
        adaptive.update_lidar(0, 0, 0, angles, ranges, alpha=0.2, adaptive=True,
                              clear_range=model.detection_range(), intensities=intensity,
                              fog_echo_level=model.phantom_margin())
    gx, gy = standard.cell_centre_mesh()
    ring = (np.hypot(gx, gy) > 1.0) & (np.hypot(gx, gy) < 1.5) & (np.abs(np.arctan2(gy, gx)) < 1.9)
    assert standard.occupied_mask()[ring].mean() > 0.8
    assert adaptive.occupied_mask()[ring].mean() < 0.02
    # a real object at 1.55 m is still mapped by the adaptive model.  The cell was
    # "known free" before, so it takes several consistent scans (well under a second).
    wall = np.full(angles.size, np.inf)
    wall[np.abs(angles) < 0.1] = 1.55
    for _ in range(10):
        ranges, intensity, labels = model.apply(wall, np.full(angles.size, 0.5), rng)
        adaptive.update_lidar(0, 0, 0, angles, ranges, alpha=0.2, adaptive=True,
                              clear_range=model.detection_range(), intensities=intensity,
                              fog_echo_level=model.phantom_margin())
    assert adaptive.occupied_mask().reshape(-1)[adaptive.cells_of([1.55], [0.0])[0]]


def test_no_return_clears_less_in_fog():
    naive, adaptive = make_grid(), make_grid()
    args = (0.0, 0.0, 0.0, np.array([0.0]), np.array([np.inf]))
    naive.update_lidar(*args, alpha=0.2, adaptive=False)
    adaptive.update_lidar(*args, alpha=0.2, adaptive=True, clear_range=3.0)
    far = naive.cells_of([6.0], [0.0])[0]
    assert naive.L.reshape(-1)[far] < 0.0  # cleared up to 8 m
    assert adaptive.L.reshape(-1)[far] == 0.0  # untouched beyond 3 m
    assert not adaptive.observed.reshape(-1)[far]


def test_invalid_readings_do_not_touch_the_grid():
    grid = make_grid()
    grid.update_lidar(0.0, 0.0, 0.0, np.array([0.0, 0.1]), np.array([np.nan, -np.inf]))
    assert not grid.observed.any()


def test_decay_and_message_arrays():
    grid = make_grid()
    grid.update_lidar(0.0, 0.0, 0.0, np.array([0.0]), np.array([5.0]))
    cell = grid.cells_of([5.0], [0.0])[0]
    before = float(grid.L.reshape(-1)[cell])
    grid.decay(15.0, 15.0)
    assert float(grid.L.reshape(-1)[cell]) == pytest.approx(before / np.e, rel=1e-5)
    prob = grid.as_probability_int8()
    nav = grid.as_trinary_int8()
    assert prob.shape == (grid.ny, grid.nx) and set(np.unique(nav)) <= {-1, 0, 100}
    assert prob.min() == -1 and nav.reshape(-1)[cell] == 0  # decayed below the threshold
    assert logit(0.5) == 0.0


# ------------------------------------------------------- scenario and metrics
def test_scenario_loads_and_passages_meet_din(scenario):
    assert scenario.grid.nx == 480 and scenario.grid.ny == 100
    assert len(scenario.pedestrians) == 2 and len(scenario.furniture) == 8
    gt = rasterize(scenario.static, scenario.grid)
    assert gt.any()
    # free width across the path at every furniture item must exceed 1.8 m
    ys = np.arange(-1.5, 1.5001, 0.01)
    for item in scenario.furniture:
        blocked = np.zeros(ys.size, dtype=bool)
        for shape in scenario.static:
            blocked |= signed_distance(np.full(ys.size, item.x), ys, shape) <= 0.0
        runs = np.diff(np.flatnonzero(np.diff(np.r_[True, blocked, True].astype(int))))[::2]
        assert runs.max() * 0.01 >= 1.8, item.id


def test_ray_casting_against_known_geometry():
    box = Shape("b", "box", 5.0, 0.0, 0.0, 1.0, 2.0)
    disc = Shape("c", "cylinder", 0.0, 4.0, radius=0.5)
    ranges, hit = cast_rays(0.0, 0.0, np.array([0.0, np.pi / 2.0, np.pi]), [box, disc], 20.0)
    assert ranges[0] == pytest.approx(4.5) and hit[0] == 0
    assert ranges[1] == pytest.approx(3.5) and hit[1] == 1
    assert np.isinf(ranges[2]) and hit[2] == -1


def test_clearance_and_collision():
    footprint = [(0.57, 0.33), (-0.50, 0.33), (-0.50, -0.33), (0.57, -0.33)]
    robot = footprint_shape(0.0, 0.0, 0.0, footprint)
    post = Shape("p", "cylinder", 1.0, 0.0, radius=0.1)
    assert clearance(robot, post) == pytest.approx(1.0 - 0.57 - 0.1, abs=0.02)
    assert clearance(robot, post.moved(0.6, 0.0)) <= 0.0  # overlapping = collision


def test_perfect_and_empty_estimates(scenario):
    grid = scenario.grid
    gt = rasterize(scenario.static, grid)
    perfect = score_grid(gt, gt, grid, 6.0, 0.0, 0.0)
    assert perfect.recall == 1.0 and perfect.precision == 1.0 and perfect.accuracy == 1.0
    nothing = score_grid(np.zeros_like(gt), gt, grid, 6.0, 0.0, 0.0)
    assert nothing.recall == 0.0 and np.isnan(nothing.precision)
    total = perfect + nothing
    assert isinstance(total, Counts) and 0.0 < total.recall < 1.0
    assert dilate(np.eye(3, dtype=bool), 1).all()


def test_world_file_is_valid_harmonic_sdf_with_every_model(scenario):
    import xml.etree.ElementTree as ET

    sdf = build_world(scenario)
    root = ET.fromstring(sdf)  # well-formed XML
    assert root.tag == "sdf" and root.get("version") == "1.9"
    world = root.find("world")
    assert world.get("name") == scenario.name  # sim.launch.py relies on this
    models = {m.get("name"): m for m in world.findall("model")}
    for shape in scenario.static:
        assert shape.id in models
        # reflectivity in percent on the visual (what the GPU lidar renders) and the collision
        retro = [float(e.text) for e in models[shape.id].iter("laser_retro")]
        assert retro == [pytest.approx(100.0 * shape.reflectivity, abs=0.05)] * 2
    systems = {p.get("name") for p in world.findall("plugin")}
    assert {"gz::sim::systems::Physics", "gz::sim::systems::UserCommands",
            "gz::sim::systems::SceneBroadcaster", "gz::sim::systems::Sensors"} <= systems
    for ped in scenario.pedestrians:
        plugins = {p.get("name"): p for p in models[ped.id].findall("plugin")}
        assert plugins["gz::sim::systems::VelocityControl"].find("topic").text == f"/{ped.id}/cmd_vel"
        assert plugins["gz::sim::systems::OdometryPublisher"].find("odom_topic").text == f"/{ped.id}/odom"
    assert "libgazebo" not in sdf and "<gui" not in sdf  # nothing of Gazebo Classic left


def test_urdf_sensors_and_plugins_for_harmonic():
    import xml.etree.ElementTree as ET

    root = ET.parse(os.path.join(os.path.dirname(__file__), "..", "urdf", "wheelchair.urdf")).getroot()
    sensors = {s.get("name"): s for s in root.iter("sensor")}
    assert {s.get("type") for s in sensors.values()} == {"gpu_lidar"}
    assert sensors["lidar"].find("topic").text == "/lidar/scan_raw"
    assert sensors["lidar"].find("gz_frame_id").text == "lidar_link"
    assert sensors["radar_front_end"].find("topic").text == "/radar/scan_raw"
    lidar = sensors["lidar"].find("lidar")
    assert int(lidar.find("scan/horizontal/samples").text) == 721
    plugins = {p.get("name"): p for p in root.iter("plugin")}
    drive = plugins["gz::sim::systems::DiffDrive"]
    assert drive.find("topic").text == "/cmd_vel"
    truth = plugins["gz::sim::systems::OdometryPublisher"]
    assert truth.find("odom_frame").text == "odom" and truth.find("robot_base_frame").text == "base_footprint"
    assert "libgazebo" not in ET.tostring(root, encoding="unicode")


def test_robot_does_not_see_itself():
    """GPU lidars render visuals: no part of the chair may cross a scan plane inside +-120 deg."""
    import xml.etree.ElementTree as ET

    root = ET.parse(os.path.join(os.path.dirname(__file__), "..", "urdf", "wheelchair.urdf")).getroot()
    joints = {j.find("child").get("link"): j for j in root.findall("joint")}

    def offset(link):  # position of a link in base_link (all joints here are pure translations)
        xyz = np.zeros(3)
        while link in joints and link != "base_link":
            xyz += np.array([float(v) for v in joints[link].find("origin").get("xyz").split()])
            link = joints[link].find("parent").get("link")
        return xyz

    planes = {"lidar_link": (offset("lidar_link"), 0.05), "radar_link": (offset("radar_link"), 0.30)}
    for link in root.findall("link"):
        base = offset(link.get("name"))
        for visual in link.findall("visual"):
            origin = visual.find("origin")
            xyz = base + (np.array([float(v) for v in origin.get("xyz").split()]) if origin is not None
                          else 0.0)
            rpy = [float(v) for v in origin.get("rpy", "0 0 0").split()] if origin is not None else [0, 0, 0]
            geom = visual.find("geometry")[0]
            if geom.tag == "box":
                size = np.array([float(v) for v in geom.get("size").split()])
            elif geom.tag == "cylinder":
                r, length = float(geom.get("radius")), float(geom.get("length"))
                size = np.array([2 * r, length, 2 * r]) if abs(rpy[0]) > 1.0 else np.array([2 * r, 2 * r, length])
            else:  # sphere
                size = np.full(3, 2 * float(geom.get("radius")))
            if abs(rpy[1]) > 0.0:  # tilted backrest: grow the box conservatively
                size = size + abs(np.sin(rpy[1])) * size[::-1]
            lo, hi = xyz - size / 2.0, xyz + size / 2.0
            for sensor, (pos, near_clip) in planes.items():
                if not lo[2] < pos[2] < hi[2]:
                    continue  # does not cross this scan plane
                xs = np.linspace(lo[0], hi[0], 25)
                ys = np.linspace(lo[1], hi[1], 25)
                gx, gy = np.meshgrid(xs, ys)
                dx, dy = gx - pos[0], gy - pos[1]
                dist = np.hypot(dx, dy)
                ang = np.degrees(np.abs(np.arctan2(dy, dx)))
                seen = (dist > near_clip) & (ang <= 120.0)
                assert not seen.any(), f"{link.get('name')} visual is in the {sensor} scan"


# ------------------------------------------------------------------- pipeline
def test_pipeline_fusion_keeps_perception_in_dense_fog(scenario):
    """End-to-end check on the offline replay: the reason for the whole project."""
    lidar_clear = run_offline(scenario, "lidar_only", 0, seed=2)
    lidar_fog = run_offline(scenario, "lidar_only", 4, seed=2)
    fused_fog = run_offline(scenario, "fused_adaptive", 4, seed=2)
    assert lidar_clear.counts.f1 > 0.95
    assert lidar_fog.counts.f1 < lidar_clear.counts.f1 - 0.2  # fog hurts the LiDAR baseline
    assert fused_fog.counts.f1 > lidar_fog.counts.f1 + 0.2  # fusion recovers most of it
    assert fused_fog.mean_first_detection > lidar_fog.mean_first_detection + 3.0
    assert lidar_fog.false_block_fraction > 0.8  # fog echoes block the way for the baseline
    assert fused_fog.false_block_fraction < 0.1
    assert set(MODES) == {"lidar_only", "lidar_adaptive", "radar_only", "fused_naive", "fused_adaptive"}


# ---------------------------------------------------------------- sensitivity
def test_fog_estimate_error_only_changes_what_the_fusion_believes(scenario):
    nominal = PerceptionPipeline(scenario, "fused_adaptive", 3, seed=1)
    half = PerceptionPipeline(scenario, "fused_adaptive", 3, seed=1, alpha_scale=0.5)
    double = PerceptionPipeline(scenario, "fused_adaptive", 3, seed=1, alpha_scale=2.0)
    for pipe in (nominal, half, double):
        assert pipe.fog.alpha == pytest.approx(0.10)  # the sensor always sees the true fog
    assert nominal.alpha_est == pytest.approx(0.10)
    assert half.alpha_est == pytest.approx(0.05) and double.alpha_est == pytest.approx(0.20)
    # a fusion that believes in thinner fog trusts "no echo" farther and expects weaker fog echoes
    assert half.clear_range > nominal.clear_range > double.clear_range
    assert half.fog_echo_level < nominal.fog_echo_level < double.fog_echo_level
    # in clear air there is nothing to misjudge
    clear = PerceptionPipeline(scenario, "fused_adaptive", 0, seed=1, alpha_scale=2.0)
    assert clear.alpha_est == 0.0 and clear.fog_echo_level == 0.0


def test_pessimistic_radar_file_differs_only_in_the_three_radar_values():
    import yaml

    with open(os.path.join(CONFIG, "perception.yaml"), encoding="utf-8") as handle:
        nominal = yaml.safe_load(handle)
    with open(os.path.join(CONFIG, "perception_radar_pessimistic.yaml"), encoding="utf-8") as handle:
        variant = yaml.safe_load(handle)
    changed = {}
    assert nominal.keys() == variant.keys()
    for node in nominal:
        a, b = nominal[node]["ros__parameters"], variant[node]["ros__parameters"]
        assert a.keys() == b.keys()
        changed.update({(node, key): (a[key], b[key]) for key in a if a[key] != b[key]})
    assert changed == {("radar_node", "p_detect"): (0.90, 0.80),
                       ("radar_node", "false_alarms_per_scan"): (2.0, 6.0),
                       ("radar_node", "p_ghost"): (0.05, 0.10)}
    params = params_from_file(os.path.join(CONFIG, "perception_radar_pessimistic.yaml"))
    assert (params.p_detect, params.false_alarms_per_scan, params.p_ghost) == (0.80, 6.0, 0.10)
    assert params_from_file(os.path.join(CONFIG, "perception.yaml")) == RadarParams()
