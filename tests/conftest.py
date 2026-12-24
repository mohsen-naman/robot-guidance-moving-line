"""Marks the parametrized contract tests that stream through a real-time adapter as `wallclock`.

A streaming brand mock checks OUR reply time against its cycle deadline on the wall clock, so under
machine load a missed cycle can change the outcome (FANUC-like stops on the first miss, COMAU-like
runs a 0.4 ms cycle). Those cases need an idle machine; CI deselects them with -m "not wallclock".
The non-parametrized wall-clock tests carry @pytest.mark.wallclock directly.
"""

import pytest

# tests/test_robot_contract.py: tests that run robot.stream(...) on the adapter under test.
STREAMING_TESTS = {
    "test_stream_runs_on_the_declared_period", "test_stream_policy_can_end_early",
    "test_stream_pose_target_reaches_it", "test_streamed_target_outside_limits_stops_with_reason_and_needs_reset",
    "test_joint_streamed_jump_stops", "test_correction_limit_as_declared", "test_one_late_reply_behaves_as_declared",
    "test_slow_policy_behaves_as_declared", "test_stream_refuses_while_a_move_is_queued_or_running",
    "test_step7_tracking_runs_unchanged_where_the_route_allows_it",
}
# Adapters whose stream has a wall-clock deadline (every streaming mock, and URSim). "sim" is lockstep.
REALTIME_ADAPTERS = {"fanuc/stream", "fanuc/stream-cart", "abb/stream", "ur", "kuka/stream", "kuka/stream-eng",
                     "yaskawa/stream", "comau/stream", "ursim"}


def pytest_collection_modifyitems(items):
    for item in items:
        callspec = getattr(item, "callspec", None)
        if item.originalname not in STREAMING_TESTS or callspec is None:
            continue
        adapter = callspec.params.get("robot", callspec.params.get("name"))
        if adapter in REALTIME_ADAPTERS:
            item.add_marker(pytest.mark.wallclock)
