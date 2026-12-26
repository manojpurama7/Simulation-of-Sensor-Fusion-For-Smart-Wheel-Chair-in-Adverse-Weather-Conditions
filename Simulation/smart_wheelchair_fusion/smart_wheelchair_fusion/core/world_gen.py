"""Generate the Gazebo Harmonic world (SDF 1.9) from the scenario file.

Run ``scripts/generate_world.py`` after editing the scenario YAML; it writes
``worlds/<scenario name>.sdf``.  There is one world for all fog levels: fog is
applied to the LiDAR by fog_lidar_node, not by the renderer, so the experiment
does not depend on graphics settings.

What Gazebo Harmonic needs that Gazebo Classic did not:
  * the world lists its systems explicitly (physics, user commands for spawning,
    scene broadcaster for the GUI, sensors with the ogre2 render engine for the
    GPU lidar);
  * the GPU lidar is rendered, so it sees <visual> elements: the reflectivity
    goes into <laser_retro> of every visual (in percent, 30 = 0.30, which keeps
    the value exact after rendering; fog_lidar_node scales it back);
  * pedestrians are moved by the VelocityControl system and report their true
    pose with the OdometryPublisher system (both bridged to ROS 2).

No ROS imports.
"""
from __future__ import annotations

from xml.sax.saxutils import escape

from .scenario import Pedestrian, Scenario, Shape

RETRO_SCALE = 100.0  # <laser_retro> = reflectivity x 100 (percent)


def _material(color) -> str:
    r, g, b = color
    return (f"<material><ambient>{r:.3f} {g:.3f} {b:.3f} 1</ambient>"
            f"<diffuse>{r:.3f} {g:.3f} {b:.3f} 1</diffuse>"
            f"<specular>0.05 0.05 0.05 1</specular></material>")


def _geometry(shape: Shape) -> str:
    if shape.kind == "cylinder":
        return (f"<geometry><cylinder><radius>{shape.radius:.4f}</radius>"
                f"<length>{shape.height:.4f}</length></cylinder></geometry>")
    return f"<geometry><box><size>{shape.sx:.4f} {shape.sy:.4f} {shape.height:.4f}</size></box></geometry>"


def _retro(reflectivity: float) -> str:
    return f"<laser_retro>{reflectivity * RETRO_SCALE:.1f}</laser_retro>"


def static_model(shape: Shape) -> str:
    """A fixed obstacle.  <laser_retro> carries the LiDAR reflectivity (percent)."""
    return f"""
    <model name="{escape(shape.id)}">
      <static>true</static>
      <pose>{shape.x:.4f} {shape.y:.4f} {shape.height / 2.0:.4f} 0 0 {shape.yaw:.5f}</pose>
      <link name="link">
        <collision name="collision">
          {_geometry(shape)}
          {_retro(shape.reflectivity)}
        </collision>
        <visual name="visual">
          {_geometry(shape)}
          {_material(shape.color)}
          {_retro(shape.reflectivity)}
        </visual>
      </link>
    </model>"""


def pedestrian_model(ped: Pedestrian) -> str:
    """A person as an upright cylinder.

    VelocityControl moves it with the velocity commanded on /<id>/cmd_vel (in its
    own frame; zero vertical and angular velocity keep it upright), and
    OdometryPublisher reports its true pose on /<id>/odom.  Friction is zero so
    the person slides at exactly the commanded speed.
    """
    shape = ped.shape_at(*ped.start)
    mass = 70.0
    ixx = mass * (3.0 * ped.radius**2 + ped.height**2) / 12.0
    izz = 0.5 * mass * ped.radius**2
    pid = escape(ped.id)
    return f"""
    <model name="{pid}">
      <pose>{ped.start[0]:.4f} {ped.start[1]:.4f} {ped.height / 2.0 + 0.005:.4f} 0 0 0</pose>
      <link name="link">
        <inertial>
          <mass>{mass:.1f}</mass>
          <inertia><ixx>{ixx:.4f}</ixx><ixy>0</ixy><ixz>0</ixz><iyy>{ixx:.4f}</iyy><iyz>0</iyz><izz>{izz:.4f}</izz></inertia>
        </inertial>
        <collision name="collision">
          {_geometry(shape)}
          {_retro(ped.reflectivity)}
          <surface><friction><ode><mu>0.0</mu><mu2>0.0</mu2></ode></friction></surface>
        </collision>
        <visual name="visual">
          {_geometry(shape)}
          {_material(ped.color)}
          {_retro(ped.reflectivity)}
        </visual>
      </link>
      <plugin filename="gz-sim-velocity-control-system" name="gz::sim::systems::VelocityControl">
        <topic>/{pid}/cmd_vel</topic>
      </plugin>
      <plugin filename="gz-sim-odometry-publisher-system" name="gz::sim::systems::OdometryPublisher">
        <odom_frame>world</odom_frame>
        <robot_base_frame>{pid}</robot_base_frame>
        <odom_topic>/{pid}/odom</odom_topic>
        <tf_topic>/{pid}/tf</tf_topic>
        <odom_publish_frequency>20</odom_publish_frequency>
        <dimensions>2</dimensions>
      </plugin>
    </model>"""


def _strip(index: int, strip: dict) -> str:
    cx, cy = strip["center"]
    sx, sy = strip["size"]
    return f"""
    <model name="paving_{index}">
      <static>true</static>
      <pose>{cx:.3f} {cy:.3f} 0.004 0 0 0</pose>
      <link name="link">
        <visual name="visual">
          <geometry><box><size>{sx:.3f} {sy:.3f} 0.008</size></box></geometry>
          {_material((0.62, 0.62, 0.60))}
        </visual>
      </link>
    </model>"""


def build_world(scenario: Scenario) -> str:
    """Return the complete SDF world as a string."""
    models = "".join(static_model(s) for s in scenario.static)
    models += "".join(pedestrian_model(p) for p in scenario.pedestrians)
    strips = "".join(_strip(i, s) for i, s in enumerate(scenario.strips))
    return f"""<?xml version="1.0"?>
<!-- Generated by smart_wheelchair_fusion/core/world_gen.py from scenario '{escape(scenario.name)}'.
     Do not edit by hand: change the scenario YAML and run scripts/generate_world.py. -->
<sdf version="1.9">
  <world name="{escape(scenario.name)}">
    <physics name="1ms" type="ignored">
      <max_step_size>0.001</max_step_size>
      <real_time_factor>1.0</real_time_factor>
    </physics>
    <!-- A world that lists systems gets only these, so all four are needed:
         physics, spawning (UserCommands), GUI updates (SceneBroadcaster) and
         rendering-based sensors such as the GPU lidar (Sensors, ogre2). -->
    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
    <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors">
      <render_engine>ogre2</render_engine>
    </plugin>
    <scene>
      <ambient>0.60 0.60 0.60 1</ambient>
      <background>0.80 0.82 0.84 1</background>
      <shadows>false</shadows>
      <grid>false</grid>
    </scene>
    <light name="sun" type="directional">
      <cast_shadows>false</cast_shadows>
      <pose>0 0 10 0 0 0</pose>
      <diffuse>0.8 0.8 0.8 1</diffuse>
      <specular>0.1 0.1 0.1 1</specular>
      <direction>-0.4 0.2 -0.9</direction>
    </light>
    <model name="ground_plane">
      <static>true</static>
      <link name="link">
        <collision name="collision">
          <geometry><plane><normal>0 0 1</normal><size>200 200</size></plane></geometry>
          <surface><friction><ode><mu>1.0</mu><mu2>1.0</mu2></ode></friction></surface>
        </collision>
        <visual name="visual">
          <cast_shadows>false</cast_shadows>
          <geometry><plane><normal>0 0 1</normal><size>200 200</size></plane></geometry>
          {_material((0.33, 0.45, 0.28))}
        </visual>
      </link>
    </model>
    {strips}
    {models}
  </world>
</sdf>
"""
