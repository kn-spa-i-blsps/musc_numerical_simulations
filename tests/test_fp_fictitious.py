"""fp.mode: "damped" (default, unchanged) and "fictitious" (weight 1/k, mean of the k best responses; m_0 only
seeds the first best response). tv_final: TV of the returned m_star against the crowd best-responding to it.

The damped reference (tests/data/fp_damped_ref.npz) was written on beast by running small_solve() from this file
against a worktree of origin/development 8e6c274. Compared within tolerance by default, bit for bit under
`pytest -m bitwise`.
"""
import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_platform_name", "cpu")
jax.config.update("jax_default_matmul_precision", "highest")

from env.base import Grid
from env.scenarios import SingleGateA
from mfg.equilibrium import MacroCost, solve_macro
from tests.refcheck import FIELDS, assert_matches_reference

REF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "fp_damped_ref.npz")
REF_KEYS = ("m_star", "phi_grad", "residual_history", "cesaro_residual_history")
NUS = (0.0, 0.5)


def _problem():
    sc = SingleGateA(20, w_goal=2.0, w_hold=8.0)
    return sc, Grid.build(sc.arena, 1.0, 20.0), MacroCost(1.0, 0.0, 5.0, 300.0)


def small_solve(nu, max_iters=8, **kw):
    sc, grid, cost = _problem()
    return solve_macro(sc, grid, cost, damping=0.1, max_iters=max_iters, tol=1e-3, burn_in=2, nu=nu, **kw)


def reference_arrays():
    """What the reference file holds: {f"{key}_nu{nu}": array}."""
    out = {}
    for nu in NUS:
        sol = small_solve(nu)
        out.update({f"{k}_nu{nu}": np.asarray(sol[k]) for k in REF_KEYS})
    return out


def _check_damped(kw, bitwise):
    ref = np.load(REF)
    for nu in NUS:
        sol = small_solve(nu, **kw)
        for k in REF_KEYS:
            assert_matches_reference(sol[k], ref[f"{k}_nu{nu}"], FIELDS, bitwise, f"{k} nu={nu}")


@pytest.mark.parametrize("kw", [{}, {"mode": "damped"}])
def test_damped_default_matches_reference(kw):
    _check_damped(kw, bitwise=False)


@pytest.mark.bitwise
@pytest.mark.parametrize("kw", [{}, {"mode": "damped"}])
def test_damped_default_bit_identical_to_reference(kw):
    _check_damped(kw, bitwise=True)


@pytest.mark.parametrize("nu", NUS)
def test_fictitious_is_mean_of_best_responses_and_br_uses_the_mean(nu, monkeypatch):
    """Record every density the HJB is solved against and every best-response density. Then
    (a) the HJB at iteration 1 sees m_0 and at iteration k >= 2 sees mean(BR_1, ..., BR_{k-1}), and
    (b) the returned m* (before the final HJB in solve_macro) is mean(BR_1, ..., BR_K)."""
    import mfg.cesaro as ce
    hjb_inputs, brs, returned = [], [], []
    real_hjb, real_roll, real_solve = ce.solve_hjb, ce._rollout_density, ce.solve_equilibrium_cesaro

    def hjb(m, cp, grid):
        hjb_inputs.append(np.asarray(m))
        return real_hjb(m, cp, grid)

    def roll(m0, policy, grid, nu_):
        out = real_roll(m0, policy, grid, nu_)
        brs.append(np.asarray(out))
        return out

    def solve(*a, **k):
        res = real_solve(*a, **k)
        returned.append(np.asarray(res[0]))
        return res

    monkeypatch.setattr(ce, "solve_hjb", hjb)
    monkeypatch.setattr(ce, "_rollout_density", roll)
    import mfg.equilibrium as eq
    monkeypatch.setattr(eq, "solve_equilibrium_cesaro", solve)
    K = 6
    sol = small_solve(nu, max_iters=K, mode="fictitious")
    sc, grid, _ = _problem()
    m0 = np.broadcast_to(np.asarray(sc.initial_density(grid)), brs[0].shape)
    assert len(brs) == K and len(hjb_inputs) == K
    np.testing.assert_array_equal(hjb_inputs[0], m0)                      # (a) iteration 1: m_0
    for k in range(2, K + 1):                                             # (a) iteration k: mean of BR_1..BR_{k-1}
        mean = sum(brs[: k - 1]) / (k - 1)
        np.testing.assert_allclose(hjb_inputs[k - 1], mean, rtol=1e-5, atol=1e-6 * np.abs(mean).max())
    mean_K = sum(brs) / K                                                 # (b)
    np.testing.assert_allclose(returned[0], mean_K, rtol=1e-5, atol=1e-6 * np.abs(mean_K).max())
    assert np.array_equal(np.asarray(sol["m_star"]), returned[0])
    assert sol["fp_mode"] == "fictitious" and len(sol["cesaro_residual_history"]) == 0


@pytest.mark.parametrize("mode", ["damped", "fictitious"])
def test_tv_history_shape_and_range(mode):
    sol = small_solve(0.0, mode=mode)
    sc, grid, _ = _problem()
    tv = sol["tv_history"]
    assert tv.shape == (8, grid.n_steps + 1)
    assert np.all(np.isfinite(tv)) and tv.min() >= 0.0 and tv.max() <= 1.0 + 1e-6
    assert np.all(tv[:, 0] < 1e-6)                    # every best response starts from the same m_0


@pytest.mark.parametrize("mode", ["damped", "fictitious"])
@pytest.mark.parametrize("nu", NUS)
def test_tv_final_matches_manual_tv_of_returned_m_star(mode, nu):
    """tv_final = TV(t) between the returned m_star and the density of the crowd following HJB(m_star) (phi_grad)."""
    from mfg.fictitious_play import _rollout_density
    sol = small_solve(nu, mode=mode)
    sc, grid, _ = _problem()
    m_star = np.asarray(sol["m_star"], np.float64)
    m_br = np.asarray(_rollout_density(sc.initial_density(grid), jnp.asarray(sol["phi_grad"]), grid, nu), np.float64)
    h2 = grid.step ** 2
    tv = 0.5 * np.abs(m_br - m_star).sum(axis=(1, 2)) * h2 / (m_star.sum(axis=(1, 2)) * h2)
    assert sol["tv_final"].shape == (grid.n_steps + 1,)
    np.testing.assert_allclose(sol["tv_final"], tv, rtol=1e-4, atol=1e-6)
    assert sol["tv_final"].min() >= 0.0 and sol["tv_final"].max() <= 1.0 + 1e-6


def test_unknown_mode_rejected():
    with pytest.raises(ValueError, match="fp mode"):
        small_solve(0.0, max_iters=1, mode="anderson")
