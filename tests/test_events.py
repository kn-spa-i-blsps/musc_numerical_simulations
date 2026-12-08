"""Episode logs for d_safe / d_coll contacts."""
from __future__ import annotations

import numpy as np

from control.params import D_COLLISION
from sim.events import (KIND_D_COLL, KIND_D_SAFE, extract_events, events_to_records,
                        tdma_age_np)
from sim.metrics import collisions


def _traj_two_agents(dists, dt=0.01):
    """1-D approach along x: agent 0 at 0, agent 1 at dists[t]. Shape (T, 2, 2)."""
    T = len(dists)
    pos = np.zeros((T, 2, 2), np.float64)
    pos[:, 1, 0] = dists
    return pos, dt


def test_tdma_age_in_frame_and_near_half_mean():
    N, t_slot = 50, 0.005
    T_frame = N * t_slot
    ages = tdma_age_np(1.234, N, t_slot)
    assert ages.shape == (N,)
    assert np.all((ages >= 0) & (ages < T_frame))
    assert abs(ages.mean() - 0.5 * T_frame) < t_slot   # discrete slots: within one slot of T/2


def test_single_d_safe_episode_enter_leave_dmin():
    # far, enter d_safe=0.7, deeper, leave
    d_safe = 0.70
    dists = np.array([1.0, 0.65, 0.50, 0.55, 0.80, 1.0])
    pos, dt = _traj_two_agents(dists)
    ev, s = extract_events(pos, dt=dt, d_safe=d_safe, d_coll=D_COLLISION)
    assert s["events_ok"]
    assert s["n_d_safe_events"] == 1 and s["n_d_coll_events"] == 0
    e = ev[0]
    assert e["kind"] == KIND_D_SAFE and e["i"] == 0 and e["j"] == 1
    assert e["k_enter"] == 1 and e["k_exit"] == 4
    assert abs(e["d_min"] - 0.50) < 1e-12
    assert abs(e["t_min"] - 2 * dt) < 1e-12
    rec = events_to_records(ev)[0]
    assert rec["kind"] == "d_safe" and rec["pair"] == [0, 1]


def test_two_separate_contacts_are_two_episodes():
    d_safe = 0.70
    # under, above, under again
    dists = np.array([1.0, 0.5, 0.5, 1.0, 0.6, 0.6, 1.0])
    pos, dt = _traj_two_agents(dists)
    ev, s = extract_events(pos, dt=dt, d_safe=d_safe)
    assert s["events_ok"] and s["n_d_safe_events"] == 2
    assert list(ev["k_enter"]) == [1, 4]
    assert list(ev["k_exit"]) == [3, 6]


def test_collision_episode_and_pair_steps_match_metrics():
    d_safe = 0.70
    # dip below D_COLLISION=0.30 then recover above d_safe
    dists = np.array([1.0, 0.5, 0.25, 0.20, 0.40, 0.80])
    pos, dt = _traj_two_agents(dists)
    pos_final = pos[-1].copy()
    # metrics.collisions on pos + final: pair steps over first len(pos) samples of the chain
    # extract_events with pos_final uses T_count = len(pos)
    pair_steps, _ = collisions(np.concatenate([pos, pos_final[None]], 0))
    ev, s = extract_events(pos, pos_final, dt=dt, d_safe=d_safe, pair_steps=pair_steps)
    assert s["events_ok"] and s["events_match_pair_steps"]
    assert s["n_d_coll_events"] == 1
    coll = ev[ev["kind"] == KIND_D_COLL][0]
    assert coll["k_enter"] == 2 and coll["k_exit"] == 4
    assert abs(coll["d_min"] - 0.20) < 1e-12
    # d_safe covers the longer run 1..4
    assert s["n_d_safe_events"] == 1
    assert int(ev[ev["kind"] == KIND_D_SAFE][0]["k_enter"]) == 1


def test_relative_velocity_at_closest_approach():
    dt = 0.01
    # agent 1 closes at 1 m/s along x then recedes
    dists = np.array([0.60, 0.59, 0.58, 0.59, 0.60])  # all under d_safe=0.7; min at t=2
    pos, _ = _traj_two_agents(dists, dt=dt)
    ev, s = extract_events(pos, dt=dt, d_safe=0.70)
    assert s["events_ok"] and len(ev) == 1
    # at t_min index 2: v1 = (0.59-0.58)/dt wait forward diff from pos[2] to pos[3]: (0.59-0.58)/0.01 = 1.0
    # v0 = 0, rel = v0-v1 = -1, |v_rel|=1; closing along i->j: j is to the +x of i, v_i-v_j = -v_j
    # e_hat = +x, dot(v_i - v_j, e_hat) = -v_j_x; if v_j = +1 (moving away after min)... 
    # At index 2: forward vel of agent 1 = (pos[3]-pos[2])/dt = (0.59-0.58)/0.01 = +1 (receding)
    assert abs(ev[0]["v_rel"] - 1.0) < 1e-9


def test_no_events_when_always_far():
    dists = np.full(20, 2.0)
    pos, dt = _traj_two_agents(dists)
    ev, s = extract_events(pos, dt=dt, d_safe=0.7)
    assert len(ev) == 0 and s["events_ok"] and s["n_d_safe_events"] == 0
