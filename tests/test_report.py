"""t_first_10pct in summarize() and analysis.report (per-seed, summary with DEC-19 Q, paired, across N)."""
import csv
import json
import os
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from analysis import report
from env.rollout import summarize


def synthetic_logs(N=10, T=12):
    """Agent i walks into the goal disc at step i + 1 and stays: the arrived fraction is (k / N) at step k <= N."""
    goal = np.array([0.0, 0.0])
    pos = np.full((T, N, 2), 5.0)
    for i in range(N):
        pos[i + 1:, i] = goal
    zN = np.zeros((T, N))
    logs = {"pos": pos, "pos_final": pos[-1], "n_coll_pairs": np.zeros(T), "intervention": zN, "slack_max": zN,
            "slack_hard": zN, "p5_sep_pairs": np.ones(T), "qp_iters": np.zeros((T, N), int), "min_sep": np.ones(T),
            "row_violation": zN, "u": np.zeros((T, N, 2)), "rho_true": zN}
    return logs, SimpleNamespace(goal=goal, r_goal=0.5, wall_x=1.0)


def test_t10_t90_and_q_on_synthetic_trajectory():
    logs, sc = synthetic_logs()
    m, _ = summarize(logs, sc, dt_exec=0.1)
    # arrived fraction at step k is k/10: >= 0.1 first at k = 1 (t = 0.1 s), >= 0.9 first at k = 9 (t = 0.9 s)
    assert m["t_first_10pct"] == pytest.approx(0.1)
    assert m["t_first_90pct"] == pytest.approx(0.9)
    # DEC-19: Q = 0.8 N / (t90 - t10) = 0.8 * 10 / 0.8 = 10 agents/s
    assert report.q_of(10, m["t_first_90pct"], m["t_first_10pct"]) == pytest.approx(10.0)


def test_t10_none_when_nobody_arrives():
    logs, sc = synthetic_logs()
    logs["pos"][:] = 5.0
    logs["pos_final"] = logs["pos"][-1]
    m, _ = summarize(logs, sc, dt_exec=0.1)
    assert m["t_first_10pct"] is None and m["t_first_90pct"] is None


def _cell(exp, name, arm, N, seeds, prov=None, d_safe=0.7):
    d = exp / name
    d.mkdir(parents=True)
    yaml.safe_dump({"arm": arm, "N": N, "t_slot": 0.005, "cbf": {"d_safe": d_safe}, "dt_exec": 0.01},
                   open(d / "config.yaml", "w"), sort_keys=False)
    for s, (ever, t10, t90) in seeds.items():
        m = {"seed": s, "arm": arm, "N": N, "t_slot": 0.005, "ever_collided": ever, "t_first_10pct": t10,
             "t_first_90pct": t90, "macro_cache": "macro_x.npz", "v_closing_hist": [1, 2]}
        if prov is not None:
            m["provenance"] = prov(s)
        json.dump(m, open(d / f"metrics_seed{s}.json", "w"))


def _p(commit="c1", host="beast", sha="m"):
    return lambda s: {"git_commit": commit, "hostname": host, "gpu": "A", "m_star_sha256": sha, "argv": ["x"]}


def _read(path):
    return list(csv.DictReader(open(path)))


@pytest.fixture
def exp(tmp_path):
    e = tmp_path / "toy"
    _cell(e, "N025_real", "real", 25, {0: (0.2, 1.0, 5.0), 1: (0.4, 1.0, 3.0)}, _p())
    _cell(e, "N025_cv", "cv", 25, {0: (0.1, 1.0, 5.0), 1: (0.1, 1.0, 3.0), 2: (0.0, 1.0, 3.0)}, _p())
    _cell(e, "N050_real", "real", 50, {0: (0.5, 1.0, None), 1: (0.3, 2.0, 6.0)}, _p())
    _cell(e, "N050_cv", "cv", 50, {0: (0.3, 1.0, 4.0), 1: (0.3, 2.0, 6.0)})      # no provenance
    return e


def test_report_tables(exp):
    report.main([str(exp)])
    out = exp / "report"
    seeds = _read(out / "per_seed.csv")
    assert len(seeds) == 9
    r = next(x for x in seeds if x["cell"] == "N025_real" and x["seed"] == "0")
    assert r["T_frame_ms"] == "125.0" and r["prov_git_commit"] == "c1" and "v_closing_hist" not in r
    assert float(r["Q"]) == pytest.approx(0.8 * 25 / 4.0)

    summ = {x["cell"]: x for x in _read(out / "summary.csv")}
    s = summ["N025_real"]
    assert int(s["n_seeds"]) == 2
    assert float(s["ever_collided_mean"]) == pytest.approx(0.3)
    assert float(s["ever_collided_se"]) == pytest.approx(np.std([0.2, 0.4], ddof=1) / np.sqrt(2))
    qs = [0.8 * 25 / 4.0, 0.8 * 25 / 2.0]
    assert float(s["Q_mean"]) == pytest.approx(np.mean(qs))
    assert float(s["Q_se"]) == pytest.approx(np.std(qs, ddof=1) / np.sqrt(2))
    assert summ["N050_real"]["Q_mean"] == "-"                       # seed 0 never reached 90 %
    assert s["provenance_consistent"] == "True" and summ["N050_cv"]["provenance_consistent"] == "unknown"
    assert "cfg.cbf.d_safe" not in s                                # same in every cell: not a variant

    paired = _read(out / "paired.csv")
    ev = next(x for x in paired if x["N"] == "25" and x["field"] == "ever_collided")
    assert (ev["arm_A"], ev["arm_B"], ev["n_common"]) == ("cv", "real", "2")       # seed 2 only in cv
    assert float(ev["mean_diff"]) == pytest.approx(np.mean([0.1 - 0.2, 0.1 - 0.4]))
    assert ev["warning"] == ""
    ev50 = next(x for x in paired if x["N"] == "50" and x["field"] == "ever_collided")
    assert "no provenance" in ev50["warning"]
    q50 = next(x for x in paired if x["N"] == "50" and x["field"] == "Q")
    assert q50["n_common"] == "0"                                    # DEC-19: one run below 90 % -> no Q
    assert not any(x["N"] != y["N"] for x in paired for y in paired if x["cell_A"] == y["cell_A"]
                   and x["cell_B"] == y["cell_B"])                  # never paired across N
    per = [x for x in _read(out / "paired_seeds.csv") if x["N"] == "25" and x["field"] == "ever_collided"]
    assert sorted(x["seed"] for x in per) == ["0", "1"]

    across = _read(out / "across_N.csv")
    row = next(x for x in across if x["arm"] == "real" and x["field"] == "ever_collided")
    assert float(row["N25_mean"]) == pytest.approx(0.3) and float(row["N50_mean"]) == pytest.approx(0.4)


def test_pairing_excludes_other_commit(tmp_path):
    e = tmp_path / "mix"
    _cell(e, "N025_real", "real", 25, {0: (0.2, 1.0, 5.0), 1: (0.4, 1.0, 3.0)}, _p("c1"))
    _cell(e, "N025_cv", "cv", 25, {0: (0.1, 1.0, 5.0)}, _p("c1"))
    d = e / "N025_cv"
    m = {"seed": 1, "arm": "cv", "N": 25, "t_slot": 0.005, "ever_collided": 0.0, "t_first_10pct": 1.0,
         "t_first_90pct": 3.0, "provenance": _p("c2")(1)}
    json.dump(m, open(d / "metrics_seed1.json", "w"))
    out = report.report(str(e))
    ev = next(x for x in out["paired"] if x["field"] == "ever_collided")
    assert ev["n_common"] == 1 and "different host or commit" in ev["warning"]
    assert next(x for x in out["summary"] if x["cell"] == "N025_cv")["provenance_consistent"] is False


def test_variant_keys_become_columns(tmp_path):
    e = tmp_path / "var"
    _cell(e, "N025_real_d0.55", "real", 25, {0: (0.2, 1.0, 5.0)}, _p(), d_safe=0.55)
    _cell(e, "N025_real_d0.70", "real", 25, {0: (0.1, 1.0, 5.0)}, _p(), d_safe=0.70)
    out = report.report(str(e))
    assert [r["cfg.cbf.d_safe"] for r in out["summary"]] == [0.55, 0.70]
    assert out["paired"] == []                                       # same arm, different variant: not a pair


def test_t10_from_traj(tmp_path):
    e = tmp_path / "old"
    t = np.arange(13) * 0.1
    _cell(e, "N010_real", "real", 10, {0: (0.0, None, float(t[9]))}, _p())     # t90 as summarize() stored it
    np.savez(e / "N010_real" / "traj_seed0.npz", t=t, arrived_frac=np.arange(13) / 10.0)
    assert report.report(str(e))["summary"][0]["Q_mean"] == "-"      # without the flag: no t10, no Q
    row = report.report(str(e), t10_from_traj=True)["per_seed"][0]
    assert row["t_first_10pct"] == pytest.approx(0.1) and row["t10_source"] == "traj"
    assert row["Q"] == pytest.approx(10.0)
