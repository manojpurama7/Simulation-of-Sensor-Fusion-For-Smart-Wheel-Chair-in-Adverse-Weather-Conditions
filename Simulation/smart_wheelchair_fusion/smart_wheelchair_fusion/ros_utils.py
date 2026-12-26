"""Small helpers shared by the ROS 2 nodes (QoS profiles, TF lookup, PointCloud2)."""
from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
import rclpy
import rclpy.time
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import PointCloud2, PointField

# Subscriptions to sensor streams: best effort matches any publisher.
SENSOR_QOS = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST,
                        depth=5, durability=DurabilityPolicy.VOLATILE)
# Publications of processed sensor data: reliable matches any subscriber (RViz, Nav2).
OUTPUT_QOS = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST,
                        depth=10, durability=DurabilityPolicy.VOLATILE)
# "Latched" topics: late subscribers still receive the last message (maps, fog level).
LATCHED_QOS = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST,
                         depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)


def yaw_from_quaternion(q) -> float:
    """Heading (rotation about z) of a geometry_msgs/Quaternion."""
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def quaternion_from_yaw(yaw: float) -> Tuple[float, float, float, float]:
    """(x, y, z, w) of a rotation about z."""
    return 0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)


def lookup_pose_2d(tf_buffer, target_frame: str, source_frame: str, stamp=None) -> Optional[Tuple[float, float, float]]:
    """Pose (x, y, yaw) of ``source_frame`` expressed in ``target_frame``.

    The transform at the message time stamp is preferred.  If TF has not caught
    up yet the latest transform is used instead (at walking speed the error is
    a few centimetres).  Returns None while the frames are not connected.
    """
    for when in ([rclpy.time.Time.from_msg(stamp)] if stamp is not None else []) + [rclpy.time.Time()]:
        try:
            tf = tf_buffer.lookup_transform(target_frame, source_frame, when, timeout=Duration(seconds=0.0))
        except Exception:  # noqa: BLE001 - tf2 raises several exception types
            continue
        t = tf.transform.translation
        return float(t.x), float(t.y), yaw_from_quaternion(tf.transform.rotation)
    return None


_CLOUD_FIELDS = [
    PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
    PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
    PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
    PointField(name="intensity", offset=12, datatype=PointField.FLOAT32, count=1),
]


def make_cloud(header, x, y, intensity) -> PointCloud2:
    """Unorganised PointCloud2 with float32 fields x, y, z (= 0), intensity."""
    pts = np.zeros((len(x), 4), dtype=np.float32)
    pts[:, 0] = x
    pts[:, 1] = y
    pts[:, 3] = intensity
    msg = PointCloud2()
    msg.header = header
    msg.height = 1
    msg.width = int(pts.shape[0])
    msg.fields = _CLOUD_FIELDS
    msg.is_bigendian = False
    msg.point_step = 16
    msg.row_step = 16 * int(pts.shape[0])
    msg.is_dense = True
    msg.data = pts.tobytes()
    return msg


def read_cloud_xy(msg: PointCloud2) -> Tuple[np.ndarray, np.ndarray]:
    """x and y of every point of a PointCloud2 (any layout with float32 x, y)."""
    n = int(msg.width) * int(msg.height)
    if n == 0:
        return np.empty(0), np.empty(0)
    offsets = {f.name: f.offset for f in msg.fields}
    raw = np.frombuffer(bytes(msg.data), dtype=np.uint8).reshape(n, msg.point_step)
    x = raw[:, offsets["x"]:offsets["x"] + 4].copy().view(np.float32).reshape(-1)
    y = raw[:, offsets["y"]:offsets["y"] + 4].copy().view(np.float32).reshape(-1)
    return x.astype(float), y.astype(float)


def run_node(node_class, args=None) -> None:
    """Standard main(): init, spin until Ctrl-C or launch shutdown, clean up."""
    rclpy.init(args=args)
    node = None
    try:
        node = node_class()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()
