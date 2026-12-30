"""fp.mode = single_hjb (OPEN-07 b): one HJB solve against a given density instead of an MFG fixed point.

Same small problem as tests/test_fp_fictitious.py (N = 20, 1 m grid, 20 s horizon), on CPU.
"""
import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_platform_name", "cpu")
jax.config.update("jax_default_matmul_precision", "highest")

import mfg.equilibrium as eq
from env.base import Grid
from env.scenarios import SingleGateA
from mfg.cesaro import _tv_per_time
from mfg.fictitious_play import _rollout_density
from mfg.hjb import CostParams, solve_hjb

NUS = (0.0, 0.5)


def _problem(c_w=1.0, w_bar=0.0):
    sc = SingleGateA(20, w_goal=2.0, w_hold=8.0)
    return sc, Grid.build(sc.arena, 1.0, 20.0), eq.MacroCost(c_w, w_bar, 5.0, 300.0)


def single(nu, cost=None, **kw):
    sc, grid, c = _problem()
    return eq.solve_macro(sc, grid, cost or c, damping=0.1, max_iters=8, tol=1e-3, burn_in=2, nu=nu,
                          mode="single_hjb", **kw)


def _cp(sc, grid, cost, nu):
    v_goal, v_obs = sc.potentials(grid)
    return CostParams(V_goal=v_goal, V_obs=v_obs, W_fn=cost.total, V_terminal=None, nu=float(nu))


def _m0_stretched(sc, grid):
    m0 = sc.initial_density(grid)
    return m0, jnp.broadcast_to(m0, (grid.n_steps + 1, grid.nx, grid.nz))


@pytest.mark.parametrize("nu", NUS)
def test_single_hjb_m0_is_one_hjb_against_m0_and_returns_the_crowd_following_it(nu, monkeypatch):
    calls = []
    real = eq.solve_hjb
    monkeypatch.setattr(eq, "solve_hjb", lambda *a, **k: calls.append(1) or real(*a, **k))
    sol = single(nu, hjb_density="m0")
    assert len(calls) == 1                                                  # no FP loop, no final re-solve

    sc, grid, cost = _problem()
    m0, m_against = _m0_stretched(sc, grid)
    value, policy = solve_hjb(m_against, _cp(sc, grid, cost, nu), grid)
    m_br = _rollout_density(m0, policy, grid, nu)
    np.testing.assert_array_equal(np.asarray(sol["phi_grad"]), np.asarray(policy))
    np.testing.assert_array_equal(np.asarray(sol["phi0"]), np.asarray(value[0]))
    np.testing.assert_array_equal(np.asarray(sol["m_star"]), np.asarray(m_br))   # m_star = m_br, not m0
    assert not np.array_equal(np.asarray(sol["m_star"]), np.asarray(m_against))
    np.testing.assert_array_equal(sol["tv_final"], np.asarray(_tv_per_time(m_br, m_against, grid.step ** 2)))
    grad = jax.vmap(lambda f: eq.grid_gradient(f, grid.step))(m_br)
    np.testing.assert_array_equal(np.asarray(sol["m_star_grad"]), np.asarray(grad))


def test_single_hjb_fields_and_flags():
    sol = single(0.5)
    _, grid, cost = _problem()
    assert sol["fp_mode"] == "single_hjb" and sol["iters"] == 1
    assert sol["converged_last_iterate"] is False and sol["cesaro_converged"] is False
    assert sol["tv_history"].shape == (0, grid.n_steps + 1)
    assert sol["residual_history"].shape == (0,) and sol["cesaro_residual_history"].shape == (0,)
    assert sol["tv_final"].shape == (grid.n_steps + 1,)
    assert sol["max_F_at_mstar"] == pytest.approx(float(jnp.max(cost.total(sol["m_star"]))))
    assert sol["nan"] is False
    ref = eq.solve_macro(*_problem(), damping=0.1, max_iters=2, tol=1e-3, burn_in=1, nu=0.5)
    assert set(sol) == set(ref)                                              # same keys as the FP modes


def test_single_hjb_survives_the_cache_round_trip(tmp_path):
    sol = single(0.5)
    path = str(tmp_path / "macro.npz")
    eq.save_macro(path, sol)
    back = eq.load_macro(path)
    assert back["fp_mode"] == "single_hjb" and back["iters"] == 1 and back["tv_history"].shape[0] == 0
    np.testing.assert_array_equal(np.asarray(back["m_star"]), np.asarray(sol["m_star"]))


@pytest.mark.parametrize("nu", NUS)
def test_no_congestion_policy_ignores_the_density(nu):
    """Variant (i): c_w = 0 and w_bar = 0 -> the running cost does not depend on m, so neither does the policy."""
    sc, grid, cost = _problem(c_w=0.0, w_bar=0.0)
    cp = _cp(sc, grid, cost, nu)
    _, m_a = _m0_stretched(sc, grid)
    m_b = jnp.flip(m_a, axis=1) * 3.0 + 0.5                                  # a very different density
    _, pol_a = solve_hjb(m_a, cp, grid)
    _, pol_b = solve_hjb(m_b, cp, grid)
    np.testing.assert_array_equal(np.asarray(pol_a), np.asarray(pol_b))
    with_cost = _cp(sc, grid, _problem(c_w=1.0, w_bar=10.0)[2], nu)         # control: with congestion it does
    assert not np.array_equal(np.asarray(solve_hjb(m_a, with_cost, grid)[1]),
                              np.asarray(solve_hjb(m_b, with_cost, grid)[1]))


def test_unknown_hjb_density_rejected():
    with pytest.raises(ValueError, match="hjb_density"):
        single(0.0, hjb_density="m_eq")


def test_hjb_density_ignored_by_fp_modes():
    a = eq.solve_macro(*_problem(), damping=0.1, max_iters=2, tol=1e-3, burn_in=1, nu=0.0)
    b = eq.solve_macro(*_problem(), damping=0.1, max_iters=2, tol=1e-3, burn_in=1, nu=0.0, hjb_density="m0")
    np.testing.assert_array_equal(np.asarray(a["m_star"]), np.asarray(b["m_star"]))


# ------------------------------------------------------------------------------------------------ cache key

def _old_key(cfg, sc, grid):
    """The key exactly as development (9325b02) computes it: sim/setup.py get_macro before this change."""
    mc = cfg["macro_cost"]
    cost = eq.MacroCost(mc["c_w"], mc["w_bar"], mc["m_bar"], mc["f_cap"])
    tag = {"N": sc.N, "scenario": cfg["scenario"], "cost": cost.__dict__, "fp": cfg["fp"], "step": cfg["grid_step"]}
    if "horizon" in cfg:
        tag["horizon"] = [cfg["horizon"], grid.horizon]
    if mc.get("terminal") is not None:
        tag["terminal"] = mc["terminal"]
    tag = json.dumps(tag, sort_keys=True)
    return f"macro_N{sc.N}_cw{mc['c_w']:g}_{hashlib.sha1(tag.encode()).hexdigest()[:10]}"


def _cache_key(cfg, monkeypatch):
    import sim.setup as setup
    seen = {}

    def fake_exists(path):
        seen["path"] = path
        raise StopIteration
    sc = setup.build_scenario(cfg, cfg["N"])
    grid = Grid.build(sc.arena, cfg["grid_step"], setup.horizon_for(cfg, sc))
    monkeypatch.setattr(setup.os.path, "exists", fake_exists)              # get_macro checks the cache path first
    with pytest.raises(StopIteration):
        setup.get_macro(cfg, sc, grid, cache_dir="/nonexistent")
    monkeypatch.undo()
    return Path(seen["path"]).stem, sc, grid


def _cfg(**fp):
    import os
    from sim.config import load_experiment
    from sim.setup import ROOT
    _, cells = load_experiment(os.path.join(ROOT, "configs", "exp", "example.yaml"))
    cfg = cells["N050_real_d0.70"]["cfg"]
    cfg["fp"].update(fp)
    return cfg


def test_cache_key_unchanged_without_new_fields(monkeypatch):
    cfg = _cfg()
    assert "mode" not in cfg["fp"] and "hjb_density" not in cfg["fp"]
    key, sc, grid = _cache_key(cfg, monkeypatch)
    assert key == _old_key(cfg, sc, grid)


def test_cache_key_separates_single_hjb(monkeypatch):
    k_default, _, _ = _cache_key(_cfg(), monkeypatch)
    k_damped, _, _ = _cache_key(_cfg(mode="damped"), monkeypatch)
    k_single, _, _ = _cache_key(_cfg(mode="single_hjb"), monkeypatch)
    k_single_m0, _, _ = _cache_key(_cfg(mode="single_hjb", hjb_density="m0"), monkeypatch)
    assert len({k_damped, k_single, k_single_m0}) == 3 and k_default != k_single
    k_nocong, _, _ = _cache_key(_cfg(mode="single_hjb", hjb_c_w=0.0, hjb_w_bar=0.0), monkeypatch)   # variant (i)
    assert k_nocong not in {k_single, k_damped}
    assert k_nocong != _cache_key(_cfg(mode="single_hjb", hjb_c_w=0.0), monkeypatch)[0]   # hjb_w_bar is in the key
    cfg1 = _cfg()
    cfg1["macro_cost"]["w_bar"] = 5.0                                        # macro_cost.w_bar was always in the key
    assert _cache_key(cfg1, monkeypatch)[0] != k_default


def test_solver_only_weights_leave_the_controller_cost(monkeypatch, tmp_path):
    """Variant (i) config: fp.hjb_c_w = fp.hjb_w_bar = 0 zero the congestion of the offline solve only; the cost
    returned to the controller (online density correction) keeps macro_cost.c_w / w_bar."""
    import sim.setup as setup
    seen = {}

    def fake_solve(sc, grid, cost, **kw):
        seen["cost"], seen["kw"] = cost, kw
        return {"x": np.zeros(1)}
    monkeypatch.setattr(setup, "solve_macro", fake_solve)
    monkeypatch.setattr(setup, "save_macro", lambda path, sol: None)
    cfg = _cfg(mode="single_hjb", hjb_c_w=0.0, hjb_w_bar=0.0)
    sc = setup.build_scenario(cfg, cfg["N"])
    grid = Grid.build(sc.arena, cfg["grid_step"], setup.horizon_for(cfg, sc))
    _, controller_cost, _ = setup.get_macro(cfg, sc, grid, cache_dir=str(tmp_path))
    assert (seen["cost"].c_w, seen["cost"].w_bar) == (0.0, 0.0)
    assert (controller_cost.c_w, controller_cost.w_bar) == (cfg["macro_cost"]["c_w"], cfg["macro_cost"]["w_bar"])
    assert controller_cost.w_bar > 0 and controller_cost.c_w > 0
    assert seen["kw"]["mode"] == "single_hjb" and seen["kw"]["hjb_density"] == "m0"


def test_without_solver_weights_the_solve_uses_macro_cost(monkeypatch, tmp_path):
    import sim.setup as setup
    seen = {}
    monkeypatch.setattr(setup, "solve_macro", lambda sc, grid, cost, **kw: seen.update(cost=cost) or {"x": 0})
    monkeypatch.setattr(setup, "save_macro", lambda path, sol: None)
    cfg = _cfg()
    sc = setup.build_scenario(cfg, cfg["N"])
    grid = Grid.build(sc.arena, cfg["grid_step"], setup.horizon_for(cfg, sc))
    _, controller_cost, _ = setup.get_macro(cfg, sc, grid, cache_dir=str(tmp_path))
    assert seen["cost"] == controller_cost
