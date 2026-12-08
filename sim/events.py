"""Pair-episode logs for safety-margin and collision contacts (post-hoc from TRUE positions).

An episode is a maximal contiguous run of timesteps where pair distance is below a threshold.
For each episode we record enter/leave times, closest approach, relative velocity at that
instant, and TDMA schedule ages of both agents (AoI of their last broadcast).

Validation: every under-threshold pair-step belongs to exactly one episode, and the sum of
episode lengths equals the pair-step count (same semantics as sim.metrics.collisions).
"""
from __future__ import annotations

import numpy as np

from control.params import D_COLLISION, T_SLOT

KIND_D_SAFE = 0
KIND_D_COLL = 1
KIND_NAME = {KIND_D_SAFE: "d_safe", KIND_D_COLL: "d_coll"}

EVENT_DTYPE = np.dtype([
    ("kind", np.int8),
    ("i", np.int32),
    ("j", np.int32),
    ("k_enter", np.int32),   # inclusive step index
    ("k_exit", np.int32),    # exclusive step index (first step back above threshold)
    ("t_enter", np.float64),
    ("t_exit", np.float64),
    ("t_min", np.float64),
    ("d_min", np.float64),
    ("v_rel", np.float64),
    ("v_closing", np.float64),
    ("age_i", np.float64),
    ("age_j", np.float64),
])


def tdma_age_np(t_sim: float, N: int, t_slot: float = T_SLOT) -> np.ndarray:
    """Numpy twin of compensation.perception.tdma_age for P_LOSS = 0 (schedule age)."""
    T_frame = N * t_slot
    j = np.arange(N, dtype=np.float64)
    return (t_sim - j * t_slot) % T_frame


def _pair_distances(pos_all: np.ndarray):
    """pos_all (T1, N, 2) -> iu, ju, d (T1, P) for unique pairs i < j."""
    T1, N, _ = pos_all.shape
    iu, ju = np.triu_indices(N, 1)
    d = np.linalg.norm(pos_all[:, iu] - pos_all[:, ju], axis=-1)
    return iu, ju, d


def _velocities(pos_all: np.ndarray, dt: float) -> np.ndarray:
    """Per-step velocity at each sample index (forward diff; last step copies previous). (T1, N, 2)."""
    T1 = pos_all.shape[0]
    if T1 < 2:
        return np.zeros_like(pos_all)
    v = np.empty_like(pos_all)
    v[:-1] = (pos_all[1:] - pos_all[:-1]) / dt
    v[-1] = v[-2]
    return v


def _episodes_for_mask(under: np.ndarray):
    """under (T,) bool -> list of (t0, t1) inclusive maximal runs. Empty if none."""
    if under.size == 0 or not under.any():
        return []
    # pad with False so edge runs close cleanly
    x = np.concatenate([[False], under, [False]])
    edges = np.diff(x.astype(np.int8))
    starts = np.where(edges == 1)[0]
    ends = np.where(edges == -1)[0] - 1
    return list(zip(starts.tolist(), ends.tolist()))


def extract_events(pos, pos_final=None, *, dt: float, d_safe: float, d_coll: float = D_COLLISION,
                   t_slot: float = T_SLOT, pair_steps: int | None = None) -> tuple[np.ndarray, dict]:
    """Build episode tables from a rollout trajectory.

    pos: (T, N, 2) states at step starts; pos_final optional (N, 2) appends the terminal state
    (same convention as sim.metrics.outcome_metrics). Distances use the first T samples for
    pair-step accounting when pair_steps is taken from metrics.collisions (which counts the
    first T steps of the T+1 chain).

    Returns (events structured array, summary dict with counts + validation flags).
    """
    pos = np.asarray(pos, np.float64)
    if pos_final is not None:
        pos_all = np.concatenate([pos, np.asarray(pos_final, np.float64)[None]], 0)
    else:
        pos_all = pos
    T1, N, _ = pos_all.shape
    # metrics.collisions counts pair-steps over the first T = T1-1 steps when pos_final is appended
    T_count = (T1 - 1) if pos_final is not None else T1
    if N < 2 or T_count <= 0:
        empty = np.zeros(0, EVENT_DTYPE)
        return empty, _summary(empty, 0, 0, True, True)

    iu, ju, d_all = _pair_distances(pos_all)
    d = d_all[:T_count]                          # (T_count, P) — steps that enter collision_pair_steps
    v = _velocities(pos_all, dt)                 # (T1, N, 2)

    events = []
    for kind, thr in ((KIND_D_SAFE, d_safe), (KIND_D_COLL, d_coll)):
        under = d < thr                          # (T_count, P)
        for p, (i, j) in enumerate(zip(iu, ju)):
            for t0, t1 in _episodes_for_mask(under[:, p]):
                seg = d[t0:t1 + 1, p]
                k_rel = int(np.argmin(seg))
                t_min_idx = t0 + k_rel
                vi, vj = v[t_min_idx, i], v[t_min_idx, j]
                rel = vi - vj
                e = pos_all[t_min_idx, j] - pos_all[t_min_idx, i]
                e_norm = np.linalg.norm(e)
                e_hat = e / e_norm if e_norm > 1e-12 else np.zeros(2)
                v_closing = float(max(0.0, np.dot(vi - vj, e_hat)))  # approach rate along i->j
                t_min = t_min_idx * dt
                age = tdma_age_np(t_min, N, t_slot)
                k_exit = t1 + 1
                events.append((kind, int(i), int(j), int(t0), int(k_exit),
                               t0 * dt, k_exit * dt, t_min, float(seg[k_rel]),
                               float(np.linalg.norm(rel)), v_closing, float(age[i]), float(age[j])))

    ev = np.array(events, dtype=EVENT_DTYPE) if events else np.zeros(0, EVENT_DTYPE)
    coll_steps = int((d < d_coll).sum())
    safe_steps = int((d < d_safe).sum())
    ok_coll = (_covers_exactly(d < d_coll, ev[ev["kind"] == KIND_D_COLL], iu, ju, T_count)
               and _step_sum(ev, KIND_D_COLL) == coll_steps)
    ok_safe = (_covers_exactly(d < d_safe, ev[ev["kind"] == KIND_D_SAFE], iu, ju, T_count)
               and _step_sum(ev, KIND_D_SAFE) == safe_steps)
    summary = _summary(ev, coll_steps, safe_steps, ok_coll, ok_safe)
    if pair_steps is not None:
        summary["collision_pair_steps_ref"] = int(pair_steps)
        summary["events_match_pair_steps"] = int(pair_steps) == coll_steps and ok_coll
    return ev, summary


def _step_sum(ev: np.ndarray, kind: int) -> int:
    if not ev.size:
        return 0
    m = ev["kind"] == kind
    return int(np.sum(ev["k_exit"][m] - ev["k_enter"][m]))


def _covers_exactly(under: np.ndarray, ev: np.ndarray, iu, ju, T_count: int) -> bool:
    """Every True in under[:,p] lies in exactly one episode of that pair; no empty/orphan episodes."""
    covered = np.zeros_like(under, dtype=np.int16)
    pair_index = {(int(i), int(j)): p for p, (i, j) in enumerate(zip(iu, ju))}
    for e in ev:
        p = pair_index[(int(e["i"]), int(e["j"]))]
        t0, t1 = int(e["k_enter"]), int(e["k_exit"]) - 1
        if t0 < 0 or t1 >= T_count or t1 < t0:
            return False
        if not under[t0:t1 + 1, p].all():
            return False
        covered[t0:t1 + 1, p] += 1
    return bool(np.all(covered[under] == 1) and np.all(covered[~under] == 0))


def _summary(ev: np.ndarray, coll_steps: int, safe_steps: int, ok_coll: bool, ok_safe: bool) -> dict:
    n_coll = int(np.sum(ev["kind"] == KIND_D_COLL)) if ev.size else 0
    n_safe = int(np.sum(ev["kind"] == KIND_D_SAFE)) if ev.size else 0
    return {
        "n_d_safe_events": n_safe,
        "n_d_coll_events": n_coll,
        "d_safe_pair_steps": safe_steps,
        "d_coll_pair_steps": coll_steps,
        "events_cover_d_coll": bool(ok_coll),
        "events_cover_d_safe": bool(ok_safe),
        "events_ok": bool(ok_coll and ok_safe),
    }


def events_to_records(ev: np.ndarray) -> list[dict]:
    """JSON-friendly list of episode dicts."""
    out = []
    for e in ev:
        out.append({
            "kind": KIND_NAME[int(e["kind"])],
            "pair": [int(e["i"]), int(e["j"])],
            "t_enter": float(e["t_enter"]),
            "t_exit": float(e["t_exit"]),
            "t_min": float(e["t_min"]),          # closest-approach time (= "time" for d_coll in the issue)
            "d_min": float(e["d_min"]),
            "v_rel": float(e["v_rel"]),
            "v_closing": float(e["v_closing"]),
            "age_i": float(e["age_i"]),
            "age_j": float(e["age_j"]),
            "k_enter": int(e["k_enter"]),
            "k_exit": int(e["k_exit"]),
        })
    return out
