"""Scenario construction and the cached offline MFG solve."""
from __future__ import annotations

import hashlib
import json
import os
import warnings

from control.params import horizon_for_N, horizon_for_path
from env.scenarios import LayoutA, SingleGateA
from mfg.equilibrium import MacroCost, load_macro, save_macro, solve_macro
from sim.provenance import mfg_code_files, mfg_code_hash

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE_DIR = os.environ.get("MUSC_CACHE", os.path.join(ROOT, "results", "cache"))

_SCENARIO_KW = ("goal_gap_mult", "goal_spacing", "goal_clearance", "goal_attractor_shift",
                "goal_geometry_spacing", "gate_width", "goal_core_frac", "start_spacing")


def build_scenario(cfg, N):
    """Scenario for N agents. scenario.geometry_N sizes the geometry for that N while N stays the agent count,
    so one arena is shared by every N. scenario.layout selects a LayoutA variant (absent = single centred gate)."""
    s = cfg["scenario"]
    geom_N = s.get("geometry_N")
    kw = dict(n_agents=None if geom_N is None else N, w_goal=s["w_goal"], w_hold=s["w_hold"],
              goal_softness=s["goal_softness"], obs_penalty=s["obs_penalty"], wall_thickness=s["wall_thickness"],
              edge_softness=s["edge_softness"], goal_shape=s.get("goal_shape", "conical"),
              **{k: s.get(k) for k in _SCENARIO_KW})
    n_geom = N if geom_N is None else geom_N
    if s.get("layout") is not None:
        return LayoutA(n_geom, layout=s["layout"], pillar_side=s.get("pillar_side", 2.0), **kw)
    return SingleGateA(n_geom, **kw)


def horizon_for(cfg, sc):
    """horizon: path -> from the path length to the goal; otherwise the default N-based horizon."""
    if cfg.get("horizon") == "path":
        return horizon_for_path(sc.path_length_to_goal())
    return horizon_for_N(sc.N)


class StaleCacheError(RuntimeError):
    pass


def read_cache_code_hash(path):
    """mfg_code_hash stored next to an MFG cache, or None (caches written before it was recorded)."""
    try:
        with open(path + ".json") as f:
            return json.load(f).get("mfg_code_hash")
    except (OSError, ValueError, AttributeError):
        return None


def check_cache_code(path, current, allow_stale_cache):
    """Solver code of a cached solve vs the current code. Mismatch -> StaleCacheError unless allow_stale_cache;
    no stored hash -> warning only, so caches from before the hash existed stay usable."""
    stored = read_cache_code_hash(path)
    name = os.path.basename(path)
    if stored is None:
        warnings.warn(f"MFG cache {name} has no stored solver-code hash (written before it was recorded); "
                      f"using it, but it cannot be checked against the current solver code.", stacklevel=3)
    elif stored != current and not allow_stale_cache:
        raise StaleCacheError(
            f"MFG cache {name} was solved with different solver code (stored mfg_code_hash {stored[:12]}, current "
            f"{current[:12]}). Hashed files: {', '.join(mfg_code_files())}. Re-solve it (move the cache file away) "
            f"or pass --allow-stale-cache to use it anyway (recorded in provenance).")
    return stored


def get_macro(cfg, sc, grid, cache_dir=None, allow_stale_cache=False, info=None):
    """Offline MFG equilibrium (Phi, m*), cached on disk under a hash of everything it depends on in the config.
    The cache key does not include the solver code (changing it would orphan every existing solve); instead the
    code hash is stored in <cache>.npz.json and checked on load (check_cache_code). info: optional dict that
    receives mfg_code_hash (current) and mfg_cache_code_hash (stored with the cache, None if absent).

    fp.hjb_c_w / fp.hjb_w_bar (optional): congestion weights of the OFFLINE solve only, in place of macro_cost.c_w /
    w_bar. The returned cost (which the controller's online density correction uses) keeps macro_cost, so e.g. the
    no-congestion routing field of the game ablation (fp.hjb_c_w = fp.hjb_w_bar = 0) leaves the online correction
    unchanged. They sit in fp, so they enter the cache key only when set."""
    cache_dir = CACHE_DIR if cache_dir is None else cache_dir
    mc = cfg["macro_cost"]
    cost = MacroCost(mc["c_w"], mc["w_bar"], mc["m_bar"], mc["f_cap"])
    fp = cfg["fp"]
    tag = {"N": sc.N, "scenario": cfg["scenario"], "cost": cost.__dict__, "fp": fp, "step": cfg["grid_step"]}
    if "horizon" in cfg:
        tag["horizon"] = [cfg["horizon"], grid.horizon]
    terminal = mc.get("terminal")
    if terminal is not None:
        tag["terminal"] = terminal
    tag_json = json.dumps(tag, sort_keys=True)
    key = f"macro_N{sc.N}_cw{mc['c_w']:g}_{hashlib.sha1(tag_json.encode()).hexdigest()[:10]}"
    path = os.path.join(cache_dir, key + ".npz")
    code_hash = mfg_code_hash()
    if info is not None:
        info["mfg_code_hash"] = code_hash
    if os.path.exists(path):
        stored = check_cache_code(path, code_hash, allow_stale_cache)
        if info is not None:
            info["mfg_cache_code_hash"] = stored
        return load_macro(path), cost, path
    os.makedirs(cache_dir, exist_ok=True)
    print(f"[macro] solving {key} ...", flush=True)
    solve_cost = MacroCost(fp.get("hjb_c_w", mc["c_w"]), fp.get("hjb_w_bar", mc["w_bar"]), mc["m_bar"], mc["f_cap"])
    sol = solve_macro(sc, grid, solve_cost, damping=fp["damping"], max_iters=fp["max_iters"],
                      tol=fp["tol"], burn_in=fp["burn_in"], terminal=terminal, nu=fp.get("nu", 0.0),
                      mode=fp.get("mode", "damped"), hjb_density=fp.get("hjb_density", "m0"))
    save_macro(path, sol)
    with open(path + ".json", "w") as f:
        json.dump({**json.loads(tag_json), "mfg_code_hash": code_hash}, f, sort_keys=True)
    if info is not None:
        info["mfg_cache_code_hash"] = code_hash
    return sol, cost, path
