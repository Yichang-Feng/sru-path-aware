"""Output deadband tests (no ROS, no robot).

Near the goal the policy keeps commanding a few cm/s while the chassis just rocks; the node
publishes 0 instead, with hysteresis, so the goal dwell can complete. These tests pin the
deadband semantics and the one integration path that matters (``control_step`` -> ``/cmd_vel``).
"""

from __future__ import annotations

import numpy as np
import pytest

from ros_stubs import bool_msg, feed_odom, feed_path, last_cmd, make_node, prime_control


@pytest.fixture(scope="module")
def node_module():
    from ros_stubs import load_node_module

    return load_node_module()


def running_node(node_module, **overrides):
    node = make_node(node_module, **overrides)
    feed_odom(node)
    feed_path(node)
    prime_control(node)
    node.motion_enable_callback(bool_msg(True))
    return node


def test_small_command_is_zeroed(node_module):
    node = make_node(node_module)
    out = node._apply_deadband(np.array([0.03, 0.02, 0.01]))
    np.testing.assert_allclose(out, 0.0)


def test_large_command_passes_through(node_module):
    node = make_node(node_module)
    out = node._apply_deadband(np.array([1.0, -0.5, 0.3]))
    np.testing.assert_allclose(out, [1.0, -0.5, 0.3])


def test_deadband_has_hysteresis(node_module):
    node = make_node(node_module)  # v = w = 0.08, exit factor 2.0 -> release above 0.16
    assert node._apply_deadband(np.array([0.01, 0.0, 0.0]))[0] == 0.0
    assert node._apply_deadband(np.array([0.09, 0.0, 0.0]))[0] == 0.0  # still held
    assert node._apply_deadband(np.array([0.17, 0.0, 0.0]))[0] == pytest.approx(0.17)
    assert node._apply_deadband(np.array([0.09, 0.0, 0.0]))[0] == pytest.approx(0.09)  # no chatter
    assert node._apply_deadband(np.array([0.07, 0.0, 0.0]))[0] == 0.0


def test_axes_are_independent_and_zero_disables(node_module):
    node = make_node(node_module)
    out = node._apply_deadband(np.array([1.0, 0.01, 0.01]))
    np.testing.assert_allclose(out, [1.0, 0.0, 0.0])
    node.cmd_deadband_v = 0.0
    node.cmd_deadband_w = 0.0
    out = node._apply_deadband(np.array([0.01, 0.01, 0.01]))
    np.testing.assert_allclose(out, [0.01, 0.01, 0.01])


class _SmallPolicy:
    """tanh(0.05)*1.5 = 0.075 m/s, i.e. below the 0.08 deadband once filtered."""

    def run(self, _inputs, feeds):
        return [np.array([[0.05, 0.0, 0.0]], dtype=np.float32), feeds["h_in"], feeds["c_in"]]


def test_control_step_publishes_zero_for_a_tiny_policy_action(node_module):
    node = running_node(node_module)
    node.cmd_deadband_radius = 0.0  # force the deadband on (the test path is 8 m long)
    node.policy_session = _SmallPolicy()
    node._depth_embedding = lambda depth: np.zeros(2560, dtype=np.float64)
    node.control_step()
    np.testing.assert_allclose(last_cmd(node), 0.0)


def test_deadband_is_off_while_far_from_the_goal(node_module):
    node = running_node(node_module)  # goal is 8 m away, radius default 1.0 m
    node.policy_session = _SmallPolicy()
    node._depth_embedding = lambda depth: np.zeros(2560, dtype=np.float64)
    node.control_step()
    assert last_cmd(node)[0] == pytest.approx(0.9 * float(np.tanh(0.05)) * 1.5, abs=1e-6)


def test_deadband_is_on_inside_the_radius(node_module):
    node = running_node(node_module)
    node.cmd_deadband_radius = 1.0  # the shipped default (0.45) equals the arrival threshold
    node.segment_goal_w = np.array([0.5, 0.0, 0.5])  # 0.5 m from the robot
    node.policy_session = _SmallPolicy()
    node._depth_embedding = lambda depth: np.zeros(2560, dtype=np.float64)
    node.control_step()
    np.testing.assert_allclose(last_cmd(node), 0.0)


def test_control_step_still_drives_on_a_normal_action(node_module):
    node = running_node(node_module)

    class _DrivePolicy:
        def run(self, _inputs, feeds):
            action = np.array([[2.0, 0.0, 0.0]], dtype=np.float32)  # tanh -> 0.96 * 1.5
            return [action, feeds["h_in"], feeds["c_in"]]

    node.policy_session = _DrivePolicy()
    node._depth_embedding = lambda depth: np.zeros(2560, dtype=np.float64)
    node.control_step()
    assert last_cmd(node)[0] > 0.5


def test_policy_command_topic_is_published_before_the_filter(node_module):
    node = running_node(node_module)

    class _DrivePolicy:
        def run(self, _inputs, feeds):
            return [np.array([[2.0, 0.0, 0.0]], dtype=np.float32), feeds["h_in"], feeds["c_in"]]

    node.policy_session = _DrivePolicy()
    node._depth_embedding = lambda depth: np.zeros(2560, dtype=np.float64)
    node.control_step()
    raw = node.pubs["/path_aware/policy_cmd"].msgs[-1]
    filtered = node.pubs["/cmd_vel"].msgs[-1]
    assert raw.linear.x == pytest.approx(float(np.tanh(2.0)) * 1.5, abs=1e-6)
    assert filtered.linear.x == pytest.approx(0.1 * 0.0 + 0.9 * raw.linear.x, abs=1e-6)
