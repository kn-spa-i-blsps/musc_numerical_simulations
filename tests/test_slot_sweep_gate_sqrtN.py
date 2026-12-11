"""Config-level checks for the packing-collapse controls (gate √N, start density, geom ∝ N).

These do not run rollouts. They lock the experimental design: shared T_frame grid and the
intended geometry overrides.
"""
from __future__ import annotations

import math
import os

from sim.config import load_experiment
from sim.setup import ROOT

G0 = 2.309401076758503          # main single_gate / slot_sweep gate
N_REF = 25
T_FRAME_MS = (75, 100, 125, 150, 175, 200, 250, 300)
START_SPACING_GATE = 1.051      # slot_sweep_density / gate_sqrtN_density
START_SPACING_GEOM = 0.944      # smallest natural size (geom_scaleN revision)
GEOM_SCALE = 2.3                # geometry_N = 2.3 * N  (N=100 -> 230)


def _gate_sqrtN(N: int) -> float:
    return G0 * math.sqrt(N / N_REF)


def _cells(name: str):
    path = os.path.join(ROOT, "configs", "exp", name)
    return load_experiment(path)


def _by_N(cells):
    out = {}
    for cell in cells.values():
        N = cell["cfg"]["N"]
        out.setdefault(N, []).append(cell)
    return out


def test_gate_sqrtN_widths_and_shared_t_frame():
    exp, cells = _cells("slot_sweep_gate_sqrtN.yaml")
    assert exp["name"] == "slot_sweep_gate_sqrtN"
    assert len(cells) == 24  # 3 N x 8 slots
    grouped = _by_N(cells)
    assert set(grouped) == {25, 50, 100}
    for N, group in grouped.items():
        assert len(group) == 8
        frames = sorted(round(1000 * N * c["cfg"]["t_slot"]) for c in group)
        assert frames == list(T_FRAME_MS)
        for c in group:
            assert c["arm"] == "real"
            assert abs(c["cfg"]["scenario"]["gate_width"] - _gate_sqrtN(N)) < 1e-9


def test_gate_sqrtN_density_adds_matched_start():
    exp, cells = _cells("slot_sweep_gate_sqrtN_density.yaml")
    assert exp["name"] == "slot_sweep_gate_sqrtN_density"
    assert len(cells) == 24
    for c in cells.values():
        N = c["cfg"]["N"]
        assert c["cfg"]["scenario"]["start_spacing"] == START_SPACING_GATE
        assert abs(c["cfg"]["scenario"]["gate_width"] - _gate_sqrtN(N)) < 1e-9


def test_gate_sqrtN_widens_with_N_relative_to_baseline():
    """N=25 keeps the original single_gate gate; larger N gets a wider opening."""
    assert abs(_gate_sqrtN(25) - G0) < 1e-12
    assert _gate_sqrtN(50) > G0
    assert abs(_gate_sqrtN(100) / G0 - 2.0) < 1e-12


def test_built_scenario_receives_scaled_gate():
    """Scenario object must see the override (enters MFG geometry / CBF wall gap)."""
    _, cells = _cells("slot_sweep_gate_sqrtN.yaml")
    from sim.setup import build_scenario
    for N in (25, 50, 100):
        cfg = next(c["cfg"] for c in cells.values() if c["cfg"]["N"] == N)
        sc = build_scenario(cfg, N)
        assert abs(sc.gate_width - _gate_sqrtN(N)) < 1e-9


def test_geom_scaleN_arena_factor_fixed_gate_and_start_spacing():
    """geometry_N = 2.3*N, gate = main 2.31 m, start_spacing = 0.944 for every N."""
    exp, cells = _cells("slot_sweep_geom_scaleN.yaml")
    assert exp["name"] == "slot_sweep_geom_scaleN"
    assert len(cells) == 24
    for N, group in _by_N(cells).items():
        frames = sorted(round(1000 * N * c["cfg"]["t_slot"]) for c in group)
        assert frames == list(T_FRAME_MS)
        for c in group:
            s = c["cfg"]["scenario"]
            assert abs(s["geometry_N"] - GEOM_SCALE * N) < 1e-9
            assert abs(s["gate_width"] - G0) < 1e-12
            assert abs(s["start_spacing"] - START_SPACING_GEOM) < 1e-12
            assert c["arm"] == "real"


def test_geom_scaleN_N100_matches_slot_sweep_arena_and_gate():
    """Paper check: N=100 geom_scaleN arena + gate equal slot_sweep (single_gate main)."""
    from sim.setup import build_scenario
    _, geom_cells = _cells("slot_sweep_geom_scaleN.yaml")
    _, sweep_cells = _cells("slot_sweep.yaml")
    cfg_g = next(c["cfg"] for c in geom_cells.values() if c["cfg"]["N"] == 100)
    cfg_s = next(c["cfg"] for c in sweep_cells.values() if c["cfg"]["N"] == 100)
    assert cfg_g["scenario"]["geometry_N"] == cfg_s["scenario"]["geometry_N"] == 230
    assert abs(cfg_g["scenario"]["gate_width"] - cfg_s["scenario"]["gate_width"]) < 1e-12
    sc_g, sc_s = build_scenario(cfg_g, 100), build_scenario(cfg_s, 100)
    assert abs(sc_g.gate_width - sc_s.gate_width) < 1e-12
    assert sc_g.N_geom == sc_s.N_geom == 230
    assert abs(sc_g.arena[0] - sc_s.arena[0]) < 1e-9
    assert abs(sc_g.arena[1] - sc_s.arena[1]) < 1e-9
