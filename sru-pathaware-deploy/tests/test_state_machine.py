"""State-machine regression tests for the path-aware node (no ROS, no robot).

The rules mirror ``~/sru-local``'s global mode:

* the motion gate starts **closed** and only an explicit ``/motion_enabled=True`` opens it;
* a path arriving while the gate is closed still moves the state to RUNNING (braked);
* A resumes from RUNNING **and from STOPPED** (the bug: a path received while stopped left the
  node stuck forever);
* B is an emergency stop of the chassis, not a task abort: state stays RUNNING and the stall
  window is refreshed, so it can never be reported as blocked;
* a watchdog with ``report_failure=false`` is a log, not a stop.
"""

from __future__ import annotations

import json
import time

import numpy as np
import pytest

from ros_stubs import bool_msg, feed_odom, feed_path, last_cmd, make_node, prime_control, string_msg  # noqa: F401


@pytest.fixture(scope="module")
def node_module():
    from ros_stubs import load_node_module

    return load_node_module()


def running_node(node_module):
    node = make_node(node_module)
    feed_odom(node)
    feed_path(node)
    prime_control(node)
    return node


def test_motion_gate_starts_closed(node_module):
    node = make_node(node_module)
    assert node.chassis_motion_enabled is False


def test_path_while_gate_closed_is_running_but_braked(node_module):
    node = running_node(node_module)
    assert node.state.value == "running"
    node.control_step()
    np.testing.assert_allclose(last_cmd(node), 0.0)


def test_a_resumes_from_running_and_drives(node_module):
    node = running_node(node_module)
    node.motion_enable_callback(bool_msg(True))
    assert node.state.value == "running"
    node.control_step()
    assert np.abs(last_cmd(node)).max() > 0.01


def test_a_resumes_from_stopped_with_a_retained_path(node_module):
    node = make_node(node_module)
    feed_odom(node)
    node.motion_enable_callback(bool_msg(True))
    node.mission_control_callback(string_msg("pause"))
    assert node.state.value == "stopped"
    feed_path(node)  # a new path does not clear an explicit pause
    assert node.state.value == "stopped"
    time.sleep(0.45)  # a duplicate /motion_enabled=True within 0.4 s is ignored on purpose
    node.motion_enable_callback(bool_msg(True))
    assert node.state.value == "running"
    assert node.path_builder.has_path


def test_mission_pause_and_resume(node_module):
    node = running_node(node_module)
    node.mission_control_callback(string_msg("pause"))
    assert node.state.value == "stopped"
    node.mission_control_callback(string_msg("resume"))
    assert node.state.value == "running"


def test_emergency_stop_keeps_running_and_refreshes_the_stall_window(node_module):
    node = running_node(node_module)
    node.motion_enable_callback(bool_msg(True))
    node.control_step()
    node.motion_enable_callback(bool_msg(False))
    assert node.state.value == "running"  # B is not a task abort
    assert node.chassis_motion_enabled is False
    node.control_step()
    np.testing.assert_allclose(last_cmd(node), 0.0)


def test_a_realigns_s_track_to_the_current_projection(node_module):
    node = running_node(node_module)
    node.motion_enable_callback(bool_msg(True))
    node.control_step()
    node.motion_enable_callback(bool_msg(False))
    feed_odom(node, x=3.0)  # carried forward while the gate was closed
    node.motion_enable_callback(bool_msg(True))
    assert node.path_builder.s_track == pytest.approx(3.0, abs=0.05)


def test_blocked_is_log_only_when_report_failure_is_false(node_module):
    node = running_node(node_module)
    node.motion_enable_callback(bool_msg(True))
    step = node.path_builder.step(node.robot_pos_w, node.robot_quat_w)
    node.blocked_ref_progress = step.s_track
    node.blocked_ref_time = time.monotonic() - 10.0
    assert node._check_watchdogs(time.monotonic(), step, 0.0) is True
    assert any("blocked" in text and "continuing" in text for text in node.get_logger().messages())


def test_blocked_fails_when_report_failure_is_true(node_module):
    node = running_node(node_module)
    node.motion_enable_callback(bool_msg(True))
    node.report_failure = True
    step = node.path_builder.step(node.robot_pos_w, node.robot_quat_w)
    node.blocked_ref_progress = step.s_track
    node.blocked_ref_time = time.monotonic() - 10.0
    assert node._check_watchdogs(time.monotonic(), step, 0.0) is False
    assert node.state.value == "failed"


def test_progress_resets_the_stall_window(node_module):
    node = running_node(node_module)
    node.motion_enable_callback(bool_msg(True))
    step = node.path_builder.step(node.robot_pos_w, node.robot_quat_w)
    node.blocked_ref_progress = step.s_track - 0.2  # the robot did move 0.2 m
    node.blocked_ref_time = time.monotonic() - 10.0
    assert node._check_watchdogs(time.monotonic(), step, 0.0) is True
    assert not any("blocked" in text for text in node.get_logger().messages())


class _DrivePolicy:
    """A policy that would drive; ``calls`` proves whether it was consulted."""

    def __init__(self):
        self.calls = 0

    def run(self, _inputs, feeds):
        self.calls += 1
        return [np.array([[2.0, 0.0, 0.0]], dtype=np.float32), feeds["h_in"], feeds["c_in"]]


def _driving_node(node_module, goal_offset):
    node = running_node(node_module)
    node.motion_enable_callback(bool_msg(True))
    node.policy_session = _DrivePolicy()
    node._depth_embedding = lambda depth: np.zeros(2560, dtype=np.float64)
    node.segment_goal_w = np.array([goal_offset, 0.0, 0.5], dtype=np.float64)
    return node


def test_arrival_brakes_and_reports_inside_segment_arrive_threshold(node_module):
    node = _driving_node(node_module, 0.30)  # segment_arrive_threshold is 0.45
    node.control_step()
    np.testing.assert_allclose(last_cmd(node), 0.0)
    assert node.policy_session.calls == 0
    states = [json.loads(m.data)["state"] for m in node.pubs["/local_planner/status"].msgs]
    assert "goal_reached" in states
    assert states[-1] == "idle"
    assert node.state.value == "idle"
    assert node.path_builder.has_path is False


def test_arrival_is_distance_only_regardless_of_speed(node_module):
    node = _driving_node(node_module, 0.30)
    feed_odom(node, vx=1.0)  # still moving fast: sru-local's check_arrived has no speed gate
    node.control_step()
    assert node.state.value == "idle"
    assert node.policy_session.calls == 0


def test_arrival_does_not_apply_outside_the_threshold(node_module):
    node = _driving_node(node_module, 0.50)
    node.control_step()
    assert node.policy_session.calls == 1
    assert node.state.value == "running"
