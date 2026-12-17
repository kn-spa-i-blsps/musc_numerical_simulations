"""Asymmetric three-gate wall: the shortest centroid path is the narrowest opening."""
import math
import os

import jax
import numpy as np
import pytest
import yaml

jax.config.update("jax_platform_name", "cpu")

from env.scenarios import (
    THREE_GATES_ASYM_EDGE_MARGIN, THREE_GATES_ASYM_WIDTHS, LayoutA, SingleGateA,
)
from sim.config import deep_merge
from sim.setup import ROOT, build_scenario

KW = dict(w_goal=2.0, w_hold=8.0, goal_gap_mult=3.0, goal_spacing=1.05, goal_clearance=1.18,
          goal_geometry_spacing=1.05)

# Specified openings (z centre [m], width [m]), low z -> high z, on the geometry_N=230 arena.
SPECIFIED_GATES = (
    (5.455806449106274, 3.4641016151377553),
    (9.540718409819245, 1.1547005383792517),
    (13.625630370532217, 2.3094010767585034),
)


def _scenario(n):
    base = yaml.safe_load(open(os.path.join(ROOT, "configs", "base.yaml")))
    geo = yaml.safe_load(open(os.path.join(ROOT, "configs", "geometry", "three_gates_asym.yaml")))
    return build_scenario(deep_merge(base, geo), n), geo["scenario"]


def _min_dist(pos):
    d = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)
    np.fill_diagonal(d, np.inf)
    return float(d.min())


def _hits_box(seg, box, eps=1e-8):
    (xa, za), (xb, zb) = seg
    x0, x1, z0, z1 = box
    sx0, sx1 = sorted((xa, xb))
    sz0, sz1 = sorted((za, zb))
    return sx0 < x1 - eps and sx1 > x0 + eps and sz0 < z1 - eps and sz1 > z0 + eps


def _via(sc, gz, origin):
    return math.dist(origin, (sc.wall_x, gz)) + math.dist((sc.wall_x, gz), sc.goal)


def test_config_widths_are_the_proposal():
    _, spec = _scenario(25)
    assert list(spec["gate_widths"]) == list(THREE_GATES_ASYM_WIDTHS)
    assert [w for _, w in SPECIFIED_GATES] == list(THREE_GATES_ASYM_WIDTHS)


def test_gates_match_the_spec_and_the_centre_is_the_shortest():
    sc, spec = _scenario(25)
    single = SingleGateA(230, n_agents=25, **KW)
    assert sc.arena == pytest.approx((43.4, 19.1), abs=0.05)
    assert sc.arena == pytest.approx(single.arena)
    assert sc.wall_x == single.wall_x and sc.wall_thickness == single.wall_thickness
    assert sc.start_box == single.start_box and sc.waypoint == single.waypoint

    zc = sc.z_off + sc.H0 / 2.0
    low_w, centre_w, high_w = spec["gate_widths"]
    d = sc.H0 / 2.0 - max(low_w, high_w) / 2.0 - THREE_GATES_ASYM_EDGE_MARGIN
    np.testing.assert_allclose(sc.gates, [(zc - d, low_w), (zc, centre_w), (zc + d, high_w)])
    np.testing.assert_allclose(sc.gates, SPECIFIED_GATES)
    assert centre_w < low_w and centre_w < high_w
    assert sc.gates[1][0] == pytest.approx(sc.goal[1])          # on the goal axis

    x0, x1, z0, z1 = sc.start_box
    origin = ((x0 + x1) / 2.0, (z0 + z1) / 2.0)
    lengths = [_via(sc, gz, origin) for gz, _ in sc.gates]
    assert lengths[1] < lengths[0] and lengths[1] < lengths[2]
    # Jamb clearance 0.20 m, rank spacing 0.60 m. Everyone on the centre is several times slower.
    streams = [1.0 + (w - 0.40) / 0.60 for w in (low_w, centre_w, high_w)]
    assert streams[1] * 4.0 < sum(streams)


def test_existing_layouts_are_unchanged():
    """two_gates and the centred gate do not read gate_widths."""
    w = 2.309401076758503
    single = SingleGateA(230, n_agents=25, gate_width=w, **KW)
    two = LayoutA(230, layout="two_gates", n_agents=25, gate_width=w, gate_widths=THREE_GATES_ASYM_WIDTHS, **KW)
    assert single.gate_width == w and single.gate_z == pytest.approx(single.arena[1] / 2.0)
    q1, q3 = two.z_off + two.H0 / 4.0, two.z_off + 3.0 * two.H0 / 4.0
    np.testing.assert_allclose(two.gates, [(q1, w), (q3, w)])
    assert two.arena == single.arena and two.wall_x == single.wall_x


def test_obstacles_lie_outside_the_start_box():
    sc, _ = _scenario(25)
    assert sc.pillar is None
    assert sc.wall_segments().shape[0] == 6                        # 4 wall pieces + 2 chamber lids
    for seg in sc.wall_segments():
        assert not _hits_box(seg, sc.start_box)


@pytest.mark.parametrize("N", [25, 50, 100])
def test_initial_separation(N):
    sc, _ = _scenario(N)
    x0, x1, z0, z1 = sc.start_box
    for seed in range(8):
        pos = np.asarray(sc.initial_positions(jax.random.PRNGKey(seed)))
        assert pos.shape == (N, 2)
        assert _min_dist(pos) >= 0.7
        assert np.all((pos[:, 0] >= x0) & (pos[:, 0] <= x1) & (pos[:, 1] >= z0) & (pos[:, 1] <= z1))


def test_bad_widths_rejected():
    with pytest.raises(ValueError):
        LayoutA(230, layout="three_gates_asym", gate_widths=(1.0, 2.0, 1.5), **KW)
    with pytest.raises(ValueError):
        LayoutA(230, layout="three_gates_asym", gate_widths=(6.0, 0.4, 6.0), **KW)
