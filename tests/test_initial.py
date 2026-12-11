"""Initial positions are a separated sample of the MFG initial density."""
import copy
import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import yaml

from control.params import D_COLLISION
from env.base import Grid
from env.initial import (FLOOR_SLACK_M, InitialSeparationError, min_pair_distance,
                         positions_matching_density, require_initial_separation)
from env.rollout import (compare_initial_excess, excess_relu_mean, make_rollout, place_initial,
                         summarize)
from sim.config import _tag, deep_merge
from sim.setup import ROOT, build_scenario


def _min_dist(pos):
    d = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)
    np.fill_diagonal(d, np.inf)
    return float(d.min())


def _scenario(n):
    base = yaml.safe_load(open(os.path.join(ROOT, "configs", "base.yaml")))
    geo = yaml.safe_load(open(os.path.join(ROOT, "configs", "geometry", "single_gate.yaml")))
    return build_scenario(deep_merge(base, geo), n)


def test_sampler_follows_a_one_sided_density():
    density = jnp.zeros((30, 30))
    density = density.at[2:14, 2:28].set(1.0)
    pos = np.asarray(positions_matching_density(
        jax.random.PRNGKey(0), density, (3.0, 3.0), n=20, d_min=D_COLLISION))
    assert pos.shape == (20, 2)
    assert _min_dist(pos) >= D_COLLISION - 1e-3
    assert np.all(pos[:, 0] >= -1e-6) and np.all(pos[:, 0] <= 3.0 + 1e-6)
    assert np.mean(pos[:, 0] < 1.5) > 0.9


def test_separation_when_nodes_are_closer_than_the_floor():
    pos = np.asarray(positions_matching_density(
        jax.random.PRNGKey(1), jnp.ones((12, 12)), (1.5, 1.5), n=8, d_min=0.45))
    assert _min_dist(pos) >= 0.45 - 1e-3


def test_scenario_initial_positions_match_m0():
    sc = _scenario(25)
    grid = Grid.build(sc.arena, 0.2, 1.0)
    m0 = sc.initial_density(grid)
    pos = np.asarray(sc.initial_positions(jax.random.PRNGKey(2), m0))
    assert pos.shape == (25, 2)
    assert _min_dist(pos) >= D_COLLISION - 1e-3
    assert np.all(pos[:, 0] >= -1e-5) and np.all(pos[:, 0] <= sc.arena[0] + 1e-5)
    assert np.all(pos[:, 1] >= -1e-5) and np.all(pos[:, 1] <= sc.arena[1] + 1e-5)

    xs = np.linspace(0.0, sc.arena[0], m0.shape[0])
    zs = np.linspace(0.0, sc.arena[1], m0.shape[1])
    mass = np.asarray(m0) * grid.step ** 2
    com = np.array([np.sum(mass * xs[:, None]), np.sum(mass * zs[None, :])]) / mass.sum()
    assert np.linalg.norm(pos.mean(0) - com) < 1.5
    # Quantizer, not a Poisson draw: nearest neighbours sit on the density's spacing, far above collision.
    d = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)
    np.fill_diagonal(d, np.inf)
    assert float(np.median(d.min(1))) > 1.0


def test_dense_initial_positions_stay_separated_and_track_the_rim():
    sc = _scenario(200)
    grid = Grid.build(sc.arena, 0.2, 1.0)
    m0 = sc.initial_density(grid)
    pos = np.asarray(sc.initial_positions(jax.random.PRNGKey(3), m0))
    d = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)
    np.fill_diagonal(d, np.inf)
    nn = d.min(1)
    assert float(nn.min()) >= D_COLLISION - 1e-3
    assert float(np.median(nn)) > 0.5
    x0, x1, z0, z1 = sc.start_box
    band = 0.6
    on_edge = ((pos[:, 0] < x0 + band) | (pos[:, 0] > x1 - band)
               | (pos[:, 1] < z0 + band) | (pos[:, 1] > z1 - band))
    xs = np.linspace(0.0, sc.arena[0], m0.shape[0])
    zs = np.linspace(0.0, sc.arena[1], m0.shape[1])
    X, Z = np.meshgrid(xs, zs, indexing="ij")
    edge = (X < x0 + band) | (X > x1 - band) | (Z < z0 + band) | (Z > z1 - band)
    mass = np.asarray(m0) * grid.step ** 2
    assert abs(float(on_edge.mean()) - float(mass[edge].sum() / mass.sum())) < 0.08


def test_base_config_defaults_to_hex_and_tags_the_two_placements():
    base = yaml.safe_load(open(os.path.join(ROOT, "configs", "base.yaml")))
    assert base["control"]["initial_placement"] == "hex"
    assert _tag("control.initial_placement", "hex") == "inithex"
    assert _tag("control.initial_placement", "density") == "initdensity"


def test_hex_placement_does_not_intake_m_star():
    sc = _scenario(25)
    key = jax.random.PRNGKey(4)
    pos = np.asarray(place_initial(sc, key, "hex", d_safe=0.7))
    assert np.array_equal(pos, np.asarray(sc.initial_positions(key)))
    with pytest.raises(ValueError, match="hex"):
        place_initial(sc, key, "poisson", d_safe=0.7)


@pytest.mark.parametrize("n", [25, 200])
def test_density_placement_clears_cbf_d_safe(n):
    sc = _scenario(n)
    grid = Grid.build(sc.arena, 0.2, 1.0)
    m0 = sc.initial_density(grid)
    pos = np.asarray(place_initial(sc, jax.random.PRNGKey(5), "density", d_safe=0.7, density=m0))
    assert pos.shape == (n, 2)
    assert min_pair_distance(pos) >= 0.7 - FLOOR_SLACK_M


def test_density_placement_refuses_to_run_when_a_pair_is_inside_d_safe():
    close = np.array([[0.0, 0.0], [0.5, 0.0], [3.0, 3.0]])
    with pytest.raises(InitialSeparationError, match="cbf.d_safe"):
        require_initial_separation(close, 0.7)
    assert require_initial_separation(close, 0.5) == pytest.approx(0.5)

    sc = _scenario(8)
    grid = Grid.build(sc.arena, 0.2, 1.0)
    m0 = sc.initial_density(grid)
    with pytest.raises(InitialSeparationError):
        place_initial(sc, jax.random.PRNGKey(6), "density", d_safe=1.0e3, density=m0)


def test_excess_relu_mean_is_the_agent_average_and_compares_the_two_placements():
    m_hat = np.array([[1.0, 3.0], [0.0, 4.0]])
    m_star = np.array([[2.0, 1.0], [0.5, 4.0]])
    np.testing.assert_allclose(excess_relu_mean(m_hat, m_star), [1.0, 0.0])

    hex_early = [1.0, 0.8, 0.5]
    density_early = [0.2, 0.3, 0.4, 9.0]
    cmp = compare_initial_excess(hex_early, density_early)
    assert cmp["n"] == 3
    assert cmp["t0_hex"] == 1.0 and cmp["t0_density"] == 0.2
    assert cmp["t0_hex_minus_density"] == pytest.approx(0.8)
    np.testing.assert_allclose(cmp["hex_minus_density"], [0.8, 0.5, 0.1])

    T, N = 5, 2
    logs = {"pos": np.zeros((T, N, 2)), "pos_final": np.zeros((N, 2)),
            "n_coll_pairs": np.zeros(T), "intervention": np.zeros((T, N)),
            "slack_max": np.zeros((T, N)), "p5_sep_pairs": np.ones(T),
            "qp_iters": np.zeros((T, N), np.int32), "row_violation": np.zeros((T, N)),
            "u": np.zeros((T, N, 2)), "rho_true": np.zeros((T, N)),
            "min_sep": np.ones(T), "m_hat": np.tile(m_hat[0], (T, 1)), "m_star_at": np.tile(m_star[0], (T, 1))}

    class _Sc:
        goal = (0.0, 0.0)
        r_goal = 1.0
        wall_x = 10.0

    metrics, series = summarize(logs, _Sc(), 0.01)
    assert metrics["excess_relu_mean_t0"] == pytest.approx(1.0)
    assert len(metrics["excess_relu_mean_early"]) == T
    assert metrics["excess_relu_early_dt_s"] == pytest.approx(0.01)
    np.testing.assert_allclose(series["excess_relu_mean"], np.ones(T))
    np.testing.assert_allclose(logs["excess_relu_mean"], np.ones(T))


def _macro(sc, m0, step):
    return {"phi_grad": jnp.zeros((1, *m0.shape, 2)), "m_star": m0[None, ...],
            "m_star_grad": jnp.zeros((1, *m0.shape, 2)), "dt": 0.01, "step": step}


def _rollout_cfg(base, placement, n_steps=4):
    return dict(dt_exec=0.01, n_steps=n_steps, nu=0.0, cbf_on=True, c_w=1.0, w_bar=10.0, m_bar=6.25,
                c_dens=1.0, cbf=copy.deepcopy(base["cbf"]), hold_on_arrival=False,
                initial_placement=placement)


def test_rollout_selects_placement_records_excess_and_refuses_a_close_start():
    """The run path: hex ignores m*, density intakes it, both log relu(m_hat - m*), and a start
    inside cbf.d_safe never reaches the step loop."""
    base = yaml.safe_load(open(os.path.join(ROOT, "configs", "base.yaml")))
    geo = yaml.safe_load(open(os.path.join(ROOT, "configs", "geometry", "single_gate.yaml")))
    sc = build_scenario(deep_merge(base, geo), 25)
    grid = Grid.build(sc.arena, 0.2, 1.0)
    m0 = sc.initial_density(grid)
    macro = _macro(sc, m0, grid.step)
    key = jax.random.PRNGKey(0)
    curves = {}
    for placement in ("hex", "density"):
        run = make_rollout("fresh", sc, _rollout_cfg(base, placement))
        logs = jax.device_get(run(key, macro))
        metrics, series = summarize(logs, sc, 0.01)
        pos0 = np.asarray(logs["pos"][0])
        assert min_pair_distance(pos0) >= 0.7 - FLOOR_SLACK_M
        assert metrics["excess_relu_mean_early"]
        assert len(series["excess_relu_mean"]) == 4
        np.testing.assert_allclose(series["excess_relu_mean"],
                                   excess_relu_mean(logs["m_hat"], logs["m_star_at"]))
        assert np.all(np.asarray(series["excess_relu_mean"]) >= -1e-8)
        curves[placement] = metrics["excess_relu_mean_early"]
    cmp = compare_initial_excess(curves["hex"], curves["density"])
    assert cmp["n"] == 4
    assert cmp["t0_hex"] == pytest.approx(curves["hex"][0])
    assert cmp["t0_density"] == pytest.approx(curves["density"][0])

    run = make_rollout("fresh", sc, _rollout_cfg(base, "hex"))
    zeroed = dict(macro, m_star=jnp.zeros_like(macro["m_star"]))
    hex_on_m = np.asarray(jax.device_get(run(key, macro))["pos"][0])
    hex_on_zero = np.asarray(jax.device_get(run(key, zeroed))["pos"][0])
    assert np.allclose(hex_on_m, hex_on_zero)

    run = make_rollout("fresh", sc, _rollout_cfg(base, "density"))
    density_on_m = np.asarray(jax.device_get(run(key, macro))["pos"][0])
    density_on_zero = np.asarray(jax.device_get(run(key, zeroed))["pos"][0])
    assert not np.allclose(density_on_m, density_on_zero)

    tight = _rollout_cfg(base, "density")
    tight["cbf"] = dict(tight["cbf"], d_safe=30.0)
    run = make_rollout("fresh", sc, tight)
    with pytest.raises(InitialSeparationError, match="not running the rollout"):
        run(key, macro)
