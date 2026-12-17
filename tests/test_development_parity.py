"""single_gate and two_gates must stay bit-identical to origin/development.

Issue 23: generate the reference from `origin/development` in a worktree, then compare the
MFG solve and the trajectories. That state is about 2.7 GB per density field. Run it on the
machine that can hold the campaign grid. This file must not launch a worktree, a solve, or a
rollout under a normal pytest.
"""
import pytest

pytestmark = pytest.mark.skip(
    reason="Bit-identical single_gate/two_gates MFG solve and trajectories vs origin/development "
           "wait for a machine that can hold the ~2.7 GB campaign state. "
           "Reference: worktree of origin/development. Not run here."
)


def test_single_gate_and_two_gates_match_development():
    """Placeholder. Do not fill this in with solve_macro or a rollout on a small machine."""
    raise AssertionError("not run")
