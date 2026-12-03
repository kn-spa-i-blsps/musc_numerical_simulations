"""Cesaro (uniform time-average) fictitious-play solve.
Cardaliaguet & Hadikhanloo (2017): fictitious play converges in the time-average for monotone MFG
even when the raw iterate cycles. Reuses mfg.hjb.solve_hjb and mfg.fictitious_play._rollout_density
(the same primitives mfg.fictitious_play.solve_equilibrium calls). Averaging runs over the SAME
max_iters sweep, from burn_in onward.

Memory: one density array is (n_steps+1, nx, nz) float32 (~2.5 GiB on the campaign grids), so the loop
keeps as few full arrays alive as possible: the HJB value is dropped at once, the policy is freed after
the density rollout, residuals are fused jitted reductions (no full difference temporaries), and the
Cesaro state is only the running sum (the mean is formed once at the end).
"""
from typing import NamedTuple
import time
import functools
import jax
import jax.numpy as jnp
import numpy as np

from mfg.hjb import solve_hjb
from mfg.fictitious_play import _rollout_density


FP_MODES = ("damped", "fictitious")


class CesaroDiagnostics(NamedTuple):
    iters: int
    converged: bool                      # last-iterate convergence (same definition as before)
    residual_history: list               # last-iterate residual per iteration (unchanged metric)
    cesaro_residual_history: list        # the AVERAGE's own stability, from burn_in+1 onward
    cesaro_converged: bool                # last cesaro_residual_history entry < tol
    tv_history: list                     # per iteration k: TV(t) between m_k and the density of BR(m_k), (n_steps+1,)


@jax.jit
def _tv_per_time(m_br, m, cell_area):
    """Phase 0 fixed-point measure (analysis/fixed_point_check.py), per time step t:
    TV(t) = 0.5 * sum_x |m_br(t) - m(t)| h^2 / mass(m(t)), the fraction of agents misplaced at t, in [0, 1]."""
    mass = jnp.sum(m, axis=(1, 2)) * cell_area
    return 0.5 * jnp.sum(jnp.abs(m_br - m), axis=(1, 2)) * cell_area / mass


@jax.jit
def _rel_change(new,old):
    """no full sized array iws kept, |new - old| / (|old|+1e-12)"""
    return jnp.linalg.norm(new-old)/(jnp.linalg.norm(old)+1e-12)

@functools.partial(jax.jit, donate_argnums=0)
def _cesaro_accumulate(m_sum,m,count):
    """m_sum + m(in place) and the relativechange of the Cesaro mean, without storing the means"""
    m_sum_new=m_sum +m
    old_mean=m_sum/(count -1)
    new_mean = m_sum_new/count
    res=jnp.linalg.norm(new_mean-old_mean)/(jnp.linalg.norm(old_mean)+1e-12)
    return m_sum_new, res

    
def solve_equilibrium_cesaro(scenario, cost_params, grid, *, damping, max_iters, tol, burn_in, mode="damped"):
    """mode="damped" (default): same loop as mfg.fictitious_play.solve_equilibrium (damped mixing: m_next =
    (1-damping)*m + damping*m_new_raw), but ALSO accumulates the Cesaro mean of m over [burn_in, max_iters) and
    returns that average as m_star instead of the last iterate. If tol is reached on the last
    iterate before max_iters, the loop still continues to max_iters so the average has its full
    window (the FP cost here is already paid; stopping early would truncate the average).

    mode="fictitious": fictitious play proper. Weight 1/k at iteration k = 1, 2, ..., so m_k is the arithmetic
    mean of the k best responses BR_1, ..., BR_k, and each best response is computed against the mean of the
    previous ones; m_0 only seeds the first best response (m_1 = BR(m_0)). Returns the last m; damping and burn_in
    are ignored and no Cesaro mean is kept.

    Both modes record TV(t) between the density the best response is computed against and the density induced by
    that best response, at every iteration (tv_history). The first entry (iteration 1) is TV between m_0 and BR(m_0):
    a starting entry, not a state of the mean."""
    if mode not in FP_MODES:
        raise ValueError(f"fp mode {mode!r} not in {FP_MODES}")
    fictitious = mode == "fictitious"
    if fictitious:
        print("[fp] mode=fictitious: weight 1/k, mean of the k best responses (m_0 only seeds the first one); "
              f"damping={damping} and burn_in={burn_in} ignored, no Cesaro mean", flush=True)
    m0 = scenario.initial_density(grid)
    m = jnp.broadcast_to(m0, (grid.n_steps + 1, grid.nx, grid.nz))
    cell_area = grid.step ** 2

    residuals = []
    tv_history = []
    cesaro_residuals = []
    m_sum = None
    count = 0
    policy = None
    converged = False
    it = 0
    t0=time.time()

    for it in range(1, max_iters + 1):
       # _, policy = solve_hjb(m, cost_params, grid)
        #m_new_raw = _rollout_density(m0, policy, grid)
        #m_next = (1 - damping) * m + damping * m_new_raw
        #residual = float(jnp.linalg.norm(m_next - m) / (jnp.linalg.norm(m) + 1e-12))
        #residuals.append(residual)
        #m = m_next   old method exceeding memory on GPU 5090
        policy = solve_hjb(m,cost_params,grid)[1]
        m_new_raw=_rollout_density(m0,policy,grid,cost_params.nu)
        if it<max_iters:
            policy=None
        tv_history.append(np.asarray(_tv_per_time(m_new_raw, m, cell_area)))
        w = 1.0 / it if fictitious else damping
        m_next=(1-w) * m + w * m_new_raw
        del m_new_raw
        residual=float(_rel_change(m_next,m))
        residuals.append(residual)
        m=m_next
        del m_next

        if residual < tol:
            converged = True

        #if it > burn_in:
         #   if m_sum is None:
          #      m_sum = jnp.zeros_like(m)
           # m_sum = m_sum + m
            #count += 1
           # new_cesaro_mean = m_sum / count
           # if cesaro_mean is not None:
              #  cesaro_res = float(jnp.linalg.norm(new_cesaro_mean - cesaro_mean) /
             #                       (jnp.linalg.norm(cesaro_mean) + 1e-12))
            #    cesaro_residuals.append(cesaro_res)
           # cesaro_mean = new_cesaro_mean ///////// old method to space consuming
        if it> burn_in and not fictitious:
            count+= 1
            if m_sum is None:
                m_sum= jnp.zeros_like(m) +m
            else:
                m_sum, cres = _cesaro_accumulate(m_sum,m,float(count))
                cesaro_residuals.append(float(cres))


        if it%50 == 0 or it==max_iters:
            msg=f"[fp] it {it}/{max_iters} res={residual:.2e}"
            if cesaro_residuals:
                msg += f" cesaro_res={cesaro_residuals[-1]:.2e}"
            tv = tv_history[-1]
            print(msg+f" {time.time()-t0:.0f}s tv_max={tv.max():.3e} tv_mean={tv.mean():.3e}", flush=True)



    cesaro_mean=m_sum/count if count else None
    cesaro_converged = bool(len(cesaro_residuals) > 0 and cesaro_residuals[-1] < tol)
    diagnostics = CesaroDiagnostics(
        iters=it, converged=converged, residual_history=residuals,
        cesaro_residual_history=cesaro_residuals, cesaro_converged=cesaro_converged, tv_history=tv_history,
    )
    return (m if fictitious else cesaro_mean), policy, diagnostics
