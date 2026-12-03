"""Held measurement noise (noise_hold) for cv and smith.

- noise_hold off: real / noise_only / cv / cvls positions match the reference generated on beast from
  origin/development 8e6c274 (tests/data/noise_hold_off_ref.npz, written by running run_arms() from this file
  against a worktree of that commit): within tolerance by default, bit-identical under `pytest -m bitwise`.
- noise_hold on: cv and smith run, positions finite.
- noise_hold on: cv's previous-frame observation of j, just after j broadcasts, has the same held draw that real's
  current observation of j had just before that broadcast (same frame).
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

REF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "noise_hold_off_ref.npz")
N, DT, N_STEPS = 25, 0.01, 40          # T_frame = 125 ms -> 3 frames
OFF_ARMS = ("real", "noise_only", "cv", "cvls")
CBF = dict(d_safe=0.7, r_wall=0.2, r_body=0.15, gamma=20.0, rho=1.0, slack_lin=100.0, k_nb=8, r_sense=5.0,
           prio_gain=2.0, prio_min=0.25, u_box=5.656854249492381, tol=1e-5, maxiter=2000, qp_solver="exact_hard")


def _setup():
    sc = SingleGateA(N, w_goal=2.0, w_hold=8.0)
    grid = Grid.build(sc.arena, 1.0, 20.0)
    cost = MacroCost(1.0, 10.0, 6.25, 300.0)
    sol = solve_macro(sc, grid, cost, damping=0.1, max_iters=6, tol=1e-3, burn_in=2, nu=0.0)
    rcfg = dict(dt_exec=DT, n_steps=N_STEPS, nu=0.0, cbf_on=True, c_w=cost.c_w, w_bar=cost.w_bar, m_bar=cost.m_bar,
                c_dens=1.0, cbf=dict(CBF))
    fields = {k: sol[k] for k in ("phi_grad", "m_star", "m_star_grad")}
    fields.update(dt=sol["dt"], step=sol["step"])
    field_params = dict(phi_grad_field=jnp.asarray(sol["phi_grad"]), grid_step=float(sol["step"]),
                        field_dt=float(sol["dt"]))
    return sc, rcfg, fields, field_params


def run_arms(arms, noise_hold, seed=0):
    """Positions (n_steps, N, 2) per arm. Module globals are read at trace time, so set before make_rollout."""
    sc, rcfg, fields, field_params = _setup()
    old = pc.NOISE_HOLD, pc.NOISE_SALT
    pc.NOISE_HOLD, pc.NOISE_SALT = noise_hold, 2000 + seed
    try:
        out = {}
        for arm in arms:
            run = make_rollout(arm, sc, rcfg, field_params=field_params if arm == "smith" else None)
            out[arm] = np.asarray(jax.device_get(run(jax.random.PRNGKey(seed), fields))["pos"])
        return out
    finally:
        pc.NOISE_HOLD, pc.NOISE_SALT = old


def _check_noise_hold_off(bitwise):
    ref = np.load(REF)
    got = run_arms(OFF_ARMS, False)
    for arm in OFF_ARMS:
        assert_matches_reference(got[arm], ref[arm], POSITIONS, bitwise, arm)


def test_noise_hold_off_matches_reference():
    _check_noise_hold_off(bitwise=False)


@pytest.mark.bitwise
def test_noise_hold_off_bit_identical_to_reference():
    _check_noise_hold_off(bitwise=True)


@pytest.mark.parametrize("arm", ["cv", "smith"])
def test_noise_hold_on_runs_and_finite(arm):
    pos = run_arms((arm,), True)[arm]
    assert pos.shape == (N_STEPS, N, 2) and np.all(np.isfinite(pos))


def test_cv_prev_draw_matches_real_draw_of_same_frame():
    """Static agents (true relative positions constant in time), so equal held draws give equal observations."""
    p = jnp.asarray(np.random.default_rng(0).uniform(0.0, 10.0, (N, 2)), jnp.float32)
    history = jnp.broadcast_to(p[None], (60, N, 2))
    key = jax.random.PRNGKey(1)
    T_frame = t_frame(N)
    T_frame_steps = max(1, int(round(T_frame / DT)))
    f0_at = lambda k: jnp.floor((k * DT - jnp.arange(N) * pc.T_SLOT) / T_frame).astype(jnp.int32)
    old = pc.NOISE_HOLD
    pc.NOISE_HOLD = True
    try:
        checked = 0
        for k_after in range(T_frame_steps + 1, 59):
            new = np.asarray(f0_at(k_after) > f0_at(k_after - 1))       # j broadcast between k_after-1 and k_after
            if not new.any():
                continue
            x_real_before = perceive_real(history, k_after - 1, key)      # (N_i, N_j, 2)
            age = pc.tdma_age(k_after * DT, N)
            k_then = jnp.maximum(k_after - jnp.round(age / DT).astype(jnp.int32), 0)
            rel_prev = pc.cv_prev_observation(history, k_then, T_frame_steps, N, key, f0_at(k_after))
            rel_prev_ij = np.asarray(jnp.transpose(rel_prev, (1, 0, 2)))
            rel_real_ij = np.asarray(x_real_before - p[:, None, :])
            for j in np.flatnonzero(new):
                mask = np.arange(N) != j
                np.testing.assert_allclose(rel_prev_ij[mask, j], rel_real_ij[mask, j], rtol=0, atol=1e-5)
                checked += 1
        assert checked >= N                                               # every slot seen at least once
    finally:
        pc.NOISE_HOLD = old


def perceive_real(history, k, key):
    return pc.perceive("real", history, k, DT, N, key)
