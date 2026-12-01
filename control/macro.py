"""Macro layer: nominal control is the offline MFG plan plus a small online correction.

    u_nom_i = -grad Phi(t, x_i)                                              [MFG plan]
              - C_DENS * grad_{x_i} [ c_w * relu(m_hat_i - m*(t,x_i))^2      [online correction:
                                      + w_bar * relu(m_hat_i - m_bar)^2 ]     realized state vs the plan,
                                                                               plus the soft barrier]

The plan-deviation piece is one-sided in (m_hat - m*): it is the difference between the realized
local density and the original equilibrium, and it is zero whenever the realization is at or below
the plan (no attraction toward m*). With agents initialized on m*(·, 0) this difference starts
small, because agent-wise deviations average out. What is left is relatively larger at small N
and on the boundary of the support, where that average is thin. The term is not the collision
filter — the CBF takes the neighbour estimates x_hat and handles separation.

The local goal observation (range, bearing) is computed from the agent's own position, independently
of Phi; the CBF uses it for goal-biased priority.

Hold-on-arrival (optional): an agent inside r_goal whose nearest ESTIMATED neighbour is at
least d_hold away gets u_nom = 0; otherwise u_nom is unchanged (the density term can still separate).

Arrived density boost (optional): agents with ||p_i - goal|| <= r_goal use
c_dens * (1 + arrived_c_dens_boost) on the local congestion term so the crowd already in the
disc spreads harder; agents still approaching keep the base c_dens (UWB positions only).
"""
import jax.numpy as jnp

from control.law import local_density_and_grad, sample_field_bilinear


def sample_time_field(field, positions, t_sim, dt, step, bilinear=True):
    """field: (T+1, nx, nz[, 2]); nearest time index, bilinear in space."""
    t_idx = jnp.clip(jnp.round(t_sim / dt).astype(int), 0, field.shape[0] - 1)
    f_t = field[t_idx]
    return sample_field_bilinear(f_t, positions, step)


def goal_observation(positions, goal):
    rel = jnp.asarray(goal)[None, :] - positions
    rng = jnp.linalg.norm(rel, axis=-1)
    bearing = jnp.arctan2(rel[:, 1], rel[:, 0])
    return rng, bearing


def nominal_control(positions, x_hat, t_sim, N, macro, *, c_w, w_bar, m_bar, c_dens, hold=None,
                    goal=None, r_goal=None, arrived_c_dens_boost=0.0):
    """macro: dict with phi_grad (T+1,nx,nz,2), m_star (T+1,nx,nz), m_star_grad (T+1,nx,nz,2),
    dt, step. hold: None or (goal (2,), r_goal, d_hold) for hold-on-arrival. Returns (u_nom (N,2), diag)."""
    dt, step = macro["dt"], macro["step"]
    route = sample_time_field(macro["phi_grad"], positions, t_sim, dt, step)
    m_hat, grad_m_hat = local_density_and_grad(positions, x_hat, N)
    m_star = sample_time_field(macro["m_star"], positions, t_sim, dt, step)
    grad_m_star = sample_time_field(macro["m_star_grad"], positions, t_sim, dt, step)
    excess = jnp.maximum(m_hat - m_star, 0.0)
    over = jnp.maximum(m_hat - m_bar, 0.0)
    grad_local = (2.0 * c_w * excess[:, None] * (grad_m_hat - grad_m_star)
                  + 2.0 * w_bar * over[:, None] * grad_m_hat)
    c_eff = jnp.full(positions.shape[0], c_dens)
    if arrived_c_dens_boost > 0.0 and goal is not None and r_goal is not None:
        inside = jnp.linalg.norm(positions - jnp.asarray(goal)[None], axis=-1) <= r_goal
        c_eff = c_dens * (1.0 + arrived_c_dens_boost * inside)
    u = route - c_eff[:, None] * grad_local
    held = jnp.zeros(positions.shape[0], bool)
    if hold is not None:
        goal_h, r_hold, d_hold = hold
        d_hat = jnp.linalg.norm(positions[:, None] - x_hat, axis=-1)
        d_hat = jnp.where(jnp.eye(N, dtype=bool), jnp.inf, d_hat)
        held = (jnp.linalg.norm(positions - jnp.asarray(goal_h)[None], axis=-1) <= r_hold) & \
               (jnp.min(d_hat, axis=1) >= d_hold)
        u = jnp.where(held[:, None], 0.0, u)
    return u, {"m_hat": m_hat, "m_star": m_star, "route_mag": jnp.linalg.norm(route, axis=-1),
               "local_mag": c_eff * jnp.linalg.norm(grad_local, axis=-1), "held": held}
