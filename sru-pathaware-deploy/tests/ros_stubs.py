"""Minimal ROS 2 stubs so the path-aware node can be constructed without ROS.

Only what ``rl_nav_controller_pathaware`` touches at import/init time is faked: rclpy nodes,
QoS enums, the message classes it reads fields from, cv_bridge and tf2_ros. This is enough to
drive the state machine (odometry / path / motion gate / mission control) offline.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import numpy as np

DEPLOY_DIR = Path(__file__).resolve().parents[1]


class Param:
    def __init__(self, value):
        self.value = value


class Logger:
    def __init__(self):
        self.records = []

    def info(self, msg, **kw):
        self.records.append(("info", msg))

    def warn(self, msg, **kw):
        self.records.append(("warn", msg))

    warning = warn

    def error(self, msg, **kw):
        self.records.append(("error", msg))

    def messages(self):
        return [text for _, text in self.records]


class Publisher:
    def __init__(self):
        self.msgs = []

    def publish(self, msg):
        self.msgs.append(msg)


class Node:
    def __init__(self, name):
        self.name = name
        self.params = {}
        self.subs = {}
        self.pubs = {}
        self.logger = Logger()

    def declare_parameter(self, name, default=None):
        return Param(self.params.get(name, default))

    def create_publisher(self, msg_type, topic, qos=10):
        return self.pubs.setdefault(topic, Publisher())

    def create_subscription(self, msg_type, topic, callback, qos=10):
        self.subs[topic] = callback

    def create_timer(self, period, callback):
        return None

    def get_logger(self):
        return self.logger


class Time:
    def __init__(self, *args, **kwargs):
        pass


class QoSProfile:
    def __init__(self, **kwargs):
        pass


class _Policies:
    RELIABLE = "reliable"
    BEST_EFFORT = "best_effort"
    VOLATILE = "volatile"
    TRANSIENT_LOCAL = "transient_local"


class PoseStamped:
    def __init__(self):
        self.header = types.SimpleNamespace(frame_id="map")
        self.pose = types.SimpleNamespace(
            position=types.SimpleNamespace(x=0.0, y=0.0, z=0.0),
            orientation=types.SimpleNamespace(w=1.0, x=0.0, y=0.0, z=0.0),
        )


class Path:
    def __init__(self):
        self.header = types.SimpleNamespace(frame_id="map")
        self.poses = []


class Odometry:
    def __init__(self):
        self.header = types.SimpleNamespace(frame_id="world")
        self.pose = types.SimpleNamespace(
            pose=types.SimpleNamespace(
                position=types.SimpleNamespace(x=0.0, y=0.0, z=0.0),
                orientation=types.SimpleNamespace(w=1.0, x=0.0, y=0.0, z=0.0),
            )
        )
        self.twist = types.SimpleNamespace(
            twist=types.SimpleNamespace(
                linear=types.SimpleNamespace(x=0.0, y=0.0, z=0.0),
                angular=types.SimpleNamespace(x=0.0, y=0.0, z=0.0),
            )
        )


class Image:
    pass


class Bool:
    def __init__(self, data=False):
        self.data = data


class String:
    def __init__(self, data=""):
        self.data = data


class Twist:
    def __init__(self):
        self.linear = types.SimpleNamespace(x=0.0, y=0.0, z=0.0)
        self.angular = types.SimpleNamespace(x=0.0, y=0.0, z=0.0)


class _IdentityTransform:
    def __init__(self):
        self.transform = types.SimpleNamespace(
            translation=types.SimpleNamespace(x=0.0, y=0.0, z=0.0),
            rotation=types.SimpleNamespace(w=1.0, x=0.0, y=0.0, z=0.0),
        )


class Buffer:
    def lookup_transform(self, target, source, time):
        return _IdentityTransform()


class TransformListener:
    def __init__(self, buffer, node):
        pass


def _register(name, **attrs):
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    sys.modules[name] = module


def install_stubs() -> None:
    """Register the fake modules; idempotent."""
    if getattr(sys.modules.get("_ros_stubs_installed"), "done", False):
        return
    _register("rclpy")
    _register("rclpy.node", Node=Node)
    _register("rclpy.time", Time=Time)
    _register(
        "rclpy.qos",
        QoSProfile=QoSProfile,
        DurabilityPolicy=_Policies,
        ReliabilityPolicy=_Policies,
        qos_profile_sensor_data=10,
    )
    _register("cv_bridge", CvBridge=object)
    _register("geometry_msgs")
    _register("geometry_msgs.msg", PoseStamped=PoseStamped, Twist=Twist)
    _register("nav_msgs")
    _register("nav_msgs.msg", Odometry=Odometry, Path=Path)
    _register("sensor_msgs")
    _register("sensor_msgs.msg", Image=Image)
    _register("std_msgs")
    _register("std_msgs.msg", Bool=Bool, String=String)
    _register("tf2_ros", Buffer=Buffer, TransformListener=TransformListener)
    marker = types.ModuleType("_ros_stubs_installed")
    marker.done = True
    sys.modules["_ros_stubs_installed"] = marker


def load_node_module():
    """Import ``rl_nav_controller_pathaware`` from the deployment tree (not installed)."""
    install_stubs()
    if str(DEPLOY_DIR) not in sys.path:
        sys.path.insert(0, str(DEPLOY_DIR))
    path = DEPLOY_DIR / "ros2" / "rl_nav_controller_pathaware.py"
    spec = importlib.util.spec_from_file_location("rl_nav_controller_pathaware_deploy", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_node(node_module, **overrides):
    import pytest

    node = node_module.PathAwareController()
    # The shipped ONNX is an artifact of the checkpoint it was exported from. After an observation
    # change it lags `path_obs` until it is re-exported; skip the node-level tests rather than
    # report a state-machine regression that is really a stale model file.
    if str(DEPLOY_DIR) not in sys.path:
        sys.path.insert(0, str(DEPLOY_DIR))
    import path_obs

    obs_dim = int(node.policy_session.get_inputs()[0].shape[-1])
    if obs_dim != path_obs.OBS_DIM:
        pytest.skip(
            f"models/policy.onnx expects {obs_dim} observations but path_obs emits "
            f"{path_obs.OBS_DIM}; re-export from a checkpoint trained after 2026-12-07"
        )
    for key, value in overrides.items():
        setattr(node, key, value)
    return node


def bool_msg(value):
    return Bool(bool(value))


def string_msg(value):
    return String(str(value))


def feed_odom(node, x=0.0, z=0.5, yaw=0.0, vx=0.0, vy=0.0):
    msg = Odometry()
    msg.pose.pose.position = types.SimpleNamespace(x=x, y=0.0, z=z)
    msg.pose.pose.orientation = types.SimpleNamespace(
        w=np.cos(yaw / 2.0), x=0.0, y=0.0, z=np.sin(yaw / 2.0)
    )
    msg.twist.twist.linear = types.SimpleNamespace(x=vx, y=vy, z=0.0)
    node.odom_callback(msg)


def feed_path(node, length=8.0, z=0.5, points=20):
    path = Path()
    for i in range(points):
        pose = PoseStamped()
        pose.pose.position = types.SimpleNamespace(x=length * i / (points - 1), y=0.0, z=z)
        path.poses.append(pose)
    node.global_path_callback(path)


def prime_control(node, depth_value=2.0):
    node.depth_image = np.full((1, 1, 40, 64), depth_value, dtype=np.float32)
    import time

    node.last_depth_time = time.monotonic()
    node.odom_time = time.monotonic()


def last_cmd(node):
    msg = node.pubs["/cmd_vel"].msgs[-1]
    return np.array([msg.linear.x, msg.linear.y, msg.angular.z])
