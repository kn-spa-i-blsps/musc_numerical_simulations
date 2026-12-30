"""Run provenance, dirty-tree guard, solver-code hash on MFG caches, config.yaml guard in sim.sweep.

The trajectory test runs the smallest cell the test suite uses elsewhere (N = 25, grid step 1 m, 6 FP iterations,
40 control steps) twice: through run_cell (which now computes and writes the provenance block) and through the
bare prepare -> make_arm_rollout path (no provenance code at all). Positions must be bit-identical.
"""
import hashlib
import json
import os
import subprocess
import warnings

import jax
import numpy as np
import pytest
import yaml

jax.config.update("jax_platform_name", "cpu")
jax.config.update("jax_default_matmul_precision", "highest")

import sim.setup as setup
from sim import provenance as prov
from sim.config import load_experiment
from sim.setup import ROOT
from sim.sweep import ConfigMismatchError, write_cell_config

PROV_KEYS = {"git_commit", "git_branch", "git_dirty", "git_dirty_files", "hostname", "gpu", "jax_platform",
             "jax_device_count", "cuda", "python", "jax", "jaxlib", "jaxopt", "numpy", "macro_cache",
             "m_star_sha256", "mfg_code_hash", "mfg_cache_code_hash", "allow_dirty", "allow_stale_cache",
             "argv", "invocation"}


def small_cfg():
    _, cells = load_experiment(os.path.join(ROOT, "configs", "exp", "example.yaml"))
    cfg = cells["N025_real_d0.70"]["cfg"]
    cfg["grid_step"] = 1.0
    cfg["fp"].update(damping=0.1, max_iters=6, burn_in=2, tol=1e-3)
    cfg["n_steps"] = 40
    return cfg


@pytest.fixture
def cache_dir(tmp_path, monkeypatch):
    d = tmp_path / "cache"
    monkeypatch.setattr(setup, "CACHE_DIR", str(d))
    return d


def test_provenance_does_not_change_trajectory(tmp_path, cache_dir):
    from sim.run import make_arm_rollout, prepare, run_cell
    cfg = small_cfg()
    out = tmp_path / "cell"
    run_cell(cfg, "real", [0], str(out), allow_dirty=True)            # solves, writes the cache and provenance
    with_prov = np.load(out / "traj_seed0.npz")["pos"]

    sc, sol, rcfg, fields, _ = prepare(cfg)                            # loads the cache just written
    run = make_arm_rollout("real", sc, rcfg, sol)
    without = np.asarray(jax.device_get(run(jax.random.PRNGKey(0), fields))["pos"])
    assert with_prov.shape == (40, 25, 2)
    assert np.array_equal(with_prov, without)

    m = json.load(open(out / "metrics_seed0.json"))
    p = m["provenance"]
    assert set(p) == PROV_KEYS
    assert json.load(open(out / "provenance.json")) == p
    assert p["m_star_sha256"] == prov.array_sha256(sol["m_star"])     # fresh solve and cache load agree
    assert p["mfg_code_hash"] == p["mfg_cache_code_hash"] == prov.mfg_code_hash()
    assert p["allow_dirty"] is True and p["allow_stale_cache"] is False
    assert p["macro_cache"] == m["macro_cache"]


def test_cache_key_unchanged_and_code_hash_stored(tmp_path, cache_dir):
    from sim.run import prepare
    cfg = small_cfg()
    _, _, _, _, path = prepare(cfg)
    meta = json.load(open(path + ".json"))
    assert meta.pop("mfg_code_hash") == prov.mfg_code_hash()
    tag = json.dumps(meta, sort_keys=True)                                 # what the key was always hashed from
    key = f"macro_N25_cw{cfg['macro_cost']['c_w']:g}_{hashlib.sha1(tag.encode()).hexdigest()[:10]}"
    assert os.path.basename(path) == key + ".npz"


def _fake_cache(tmp_path, meta):
    path = str(tmp_path / "macro_fake.npz")
    np.savez(path, x=np.zeros(1))
    if meta is not None:
        json.dump(meta, open(path + ".json", "w"))
    return path


def test_cache_code_hash_check(tmp_path):
    cur = prov.mfg_code_hash()
    ok = _fake_cache(tmp_path, {"N": 1, "mfg_code_hash": cur})
    assert setup.check_cache_code(ok, cur, False) == cur

    old = _fake_cache(tmp_path, {"N": 1})                                  # every cache solved before this change
    with pytest.warns(UserWarning, match="no stored solver-code hash"):
        assert setup.check_cache_code(old, cur, False) is None

    stale = _fake_cache(tmp_path, {"N": 1, "mfg_code_hash": "0" * 64})
    with pytest.raises(setup.StaleCacheError, match="--allow-stale-cache"):
        setup.check_cache_code(stale, cur, False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert setup.check_cache_code(stale, cur, True) == "0" * 64


def test_mfg_code_files_cover_the_solver():
    from pathlib import Path
    files = [Path(p).as_posix() for p in prov.mfg_code_files()]
    for f in ("mfg/equilibrium.py", "mfg/cesaro.py", "mfg/hjb.py", "mfg/fictitious_play.py", "mfg/transport.py",
              "env/base.py", "env/scenarios.py", "control/params.py", "control/constants.py"):
        assert f in files
    assert "sim/setup.py" not in files               # cache plumbing; its config inputs are in the cache key
    assert len(prov.mfg_code_hash()) == 64


def _git(repo, *args):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=repo, check=True,
                   capture_output=True)


def test_dirty_tree_guard(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    (repo / "a.py").write_text("x = 1\n")
    _git(repo, "add", "a.py")
    _git(repo, "commit", "-q", "-m", "init")
    (repo / "results").mkdir()
    (repo / "results" / "metrics.json").write_text("{}")                  # untracked data: not dirty
    g = prov.check_clean_tree(False, root=str(repo))
    assert g["git_dirty"] is False and len(g["git_commit"]) == 40

    (repo / "a.py").write_text("x = 2\n")
    with pytest.raises(prov.DirtyTreeError, match="a.py"):
        prov.check_clean_tree(False, root=str(repo))
    g = prov.check_clean_tree(True, root=str(repo))
    assert g["git_dirty"] is True and g["git_dirty_files"] == ["a.py"]

    with pytest.raises(prov.DirtyTreeError, match="not a git checkout"):
        prov.check_clean_tree(False, root=str(tmp_path / "results_only"))


def test_cell_provenance_never_overwritten(tmp_path):
    a, b = {"git_commit": "a"}, {"git_commit": "b"}
    assert prov.write_cell_provenance(str(tmp_path), a).endswith("provenance.json")
    assert prov.write_cell_provenance(str(tmp_path), a).endswith("provenance.json")
    assert prov.write_cell_provenance(str(tmp_path), b).endswith("provenance_2.json")
    assert json.load(open(tmp_path / "provenance.json")) == a


def test_sweep_config_guard(tmp_path):
    conf = {"arm": "real", "N": 25, "cbf": {"d_safe": 0.7}, "seeds_note": [1, 2]}
    write_cell_config(str(tmp_path), conf)
    assert yaml.safe_load(open(tmp_path / "config.yaml")) == conf
    write_cell_config(str(tmp_path), dict(conf))                           # identical: fine
    changed = {**conf, "cbf": {"d_safe": 0.55}, "t_slot": 0.005}
    with pytest.raises(ConfigMismatchError) as e:
        write_cell_config(str(tmp_path), changed)
    assert "cbf.d_safe: 0.7 -> 0.55" in str(e.value) and "t_slot: '<absent>' -> 0.005" in str(e.value)
    assert yaml.safe_load(open(tmp_path / "config.yaml")) == conf          # the old config is left alone
