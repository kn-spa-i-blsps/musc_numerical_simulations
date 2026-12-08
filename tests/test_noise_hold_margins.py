"""Held measurement noise for adaptive CBF margin helpers.

- noise_hold off: real arm with staleness margin_k matches the reference generated from development
  (tests/data/noise_hold_off_margin_ref.npz): within tolerance by default, bit-identical under
  `pytest -m bitwise`.
- noise_hold on: staleness_and_rel_velocity / learned_window_and_pred use the same held draws as
  perceive / cv_prev_observation / learned_features_dense (frames f0, f0-1, f0-m).
"""
import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_platform_name", "cpu")
jax.config.update("jax_default_matmul_precision", "highest")

import compensation.perception as pc
from control.constants import t_frame
from env.base import Grid
from env.rollout import make_rollout
from env.scenarios import SingleGateA
from mfg.equilibrium import MacroCost, solve_macro
from tests.refcheck import POSITIONS, assert_matches_reference

REF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "noise_hold_off_margin_ref.npz")
N, DT, N_STEPS = 25, 0.01, 40          # T_frame = 125 ms -> 3 frames
CBF = dict(d_safe=0.7, r_wall=0.2, r_body=0.15, gamma=20.0, rho=1.0, slack_lin=100.0, k_nb=8, r_sense=5.0,
           prio_gain=2.0, prio_min=0.25, u_box=5.656854249492381, tol=1e-5, maxiter=2000, qp_solver="exact_hard",
           margin_mode="staleness", margin_k=1.0)
DUMMY_PRED = dict(W1=jnp.zeros((20, 64)), b1=jnp.zeros(64),
                  W2=jnp.zeros((64, 64)), b2=jnp.zeros(64),
                  W3=jnp.zeros((64, 2)), b3=jnp.zeros(2))


def _setup():
    sc = SingleGateA(N, w_goal=2.0, w_hold=8.0)
    grid = Grid.build(sc.arena, 1.0, 20.0)
    cost = MacroCost(1.0, 10.0, 6.25, 300.0)
    sol = solve_macro(sc, grid, cost, damping=0.1, max_iters=6, tol=1e-3, burn_in=2, nu=0.0)
    rcfg = dict(dt_exec=DT, n_steps=N_STEPS, nu=0.0, cbf_on=True, c_w=cost.c_w, w_bar=cost.w_bar, m_bar=cost.m_bar,
                c_dens=1.0, cbf=dict(CBF))
    fields = {k: sol[k] for k in ("phi_grad", "m_star", "m_star_grad")}
    fields.update(dt=sol["dt"], step=sol["step"])
    return sc, rcfg, fields


def run_margin_real(noise_hold, seed=0):
    """Positions (n_steps, N, 2) for arm=real with staleness margin. Set NOISE_HOLD before make_rollout."""
    sc, rcfg, fields = _setup()
    old = pc.NOISE_HOLD, pc.NOISE_SALT
    pc.NOISE_HOLD, pc.NOISE_SALT = noise_hold, 2000 + seed
    try:
        run = make_rollout("real", sc, rcfg)
        return np.asarray(jax.device_get(run(jax.random.PRNGKey(seed), fields))["pos"])
    finally:
        pc.NOISE_HOLD, pc.NOISE_SALT = old


def _check_noise_hold_off_margin(bitwise):
    ref = np.load(REF)
    got = run_margin_real(False)
    assert_matches_reference(got, ref["real"], POSITIONS, bitwise, "real+staleness")


def test_noise_hold_off_margin_matches_reference():
    _check_noise_hold_off_margin(bitwise=False)


@pytest.mark.bitwise
def test_noise_hold_off_margin_bit_identical_to_reference():
    _check_noise_hold_off_margin(bitwise=True)


def test_margin_helpers_held_draws_match_perceive():
    """Static agents: helper draws equal perceive / cv_prev / learned_features_dense held draws."""
    p = jnp.asarray(np.random.default_rng(0).uniform(0.0, 10.0, (N, 2)), jnp.float32)
    history = jnp.broadcast_to(p[None], (60, N, 2))
    key = jax.random.PRNGKey(1)
    T_frame = t_frame(N)
    T_frame_steps = max(1, int(round(T_frame / DT)))
    k_now = 40
    t_sim = k_now * DT
    f0 = jnp.floor((t_sim - jnp.arange(N) * pc.T_SLOT) / T_frame).astype(jnp.int32)
    old = pc.NOISE_HOLD, pc.NOISE_SALT
    pc.NOISE_HOLD, pc.NOISE_SALT = True, 1234
    try:
        age, v_hat = pc.staleness_and_rel_velocity(history, k_now, DT, N, key)
        age_exp = pc.tdma_age(t_sim, N)
        k_then = jnp.maximum(k_now - jnp.round(age_exp / DT).astype(jnp.int32), 0)
        H_then = history[k_then]
        true_rel_now = H_then[jnp.arange(N), jnp.arange(N)][:, None, :] - H_then
        rel_now = pc._held_rel_vec(true_rel_now, f0, N)
        rel_prev = pc.cv_prev_observation(history, k_then, T_frame_steps, N, key, f0)
        v_exp = jnp.transpose(rel_now - rel_prev, (1, 0, 2)) / T_frame
        np.testing.assert_allclose(age, age_exp, rtol=0, atol=0)
        np.testing.assert_allclose(v_hat, v_exp, rtol=0, atol=1e-6)

        x_real = pc.perceive("real", history, k_now, DT, N, key)
        rel_real_ij = np.asarray(x_real - p[:, None, :])
        rel_now_ij = np.asarray(jnp.transpose(rel_now, (1, 0, 2)))
        off = ~np.eye(N, dtype=bool)
        np.testing.assert_allclose(rel_now_ij[off], rel_real_ij[off], rtol=0, atol=1e-5)

        Xw, _ = pc.learned_window_and_pred(history, k_now, DT, N, key, DUMMY_PRED)
        key2, k_now_noise = jax.random.split(key)   # same first split as the helper (unused under hold)
        del k_now_noise
        X_exp, _ = pc.learned_features_dense(
            history, k_now, DT, N, key2, rel_now_ij=jnp.transpose(rel_now, (1, 0, 2)),
            H_then=H_then, age=age_exp, k_then=k_then, T_frame=T_frame, T_frame_steps=T_frame_steps,
            positions_now=history[k_now], f0=f0)
        np.testing.assert_allclose(Xw, X_exp, rtol=0, atol=1e-6)

        v_abs = pc.neighbour_abs_velocity(history, k_now, DT, N, key)
        k_prev = jnp.maximum(k_then - T_frame_steps, 0)
        own_disp = jnp.transpose(history[k_then] - history[k_prev], (1, 0, 2))
        np.testing.assert_allclose(v_abs, v_exp + own_disp / T_frame, rtol=0, atol=1e-6)
    finally:
        pc.NOISE_HOLD, pc.NOISE_SALT = old
