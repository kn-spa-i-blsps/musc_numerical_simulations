"""Where a run came from: code version, machine, libraries and the exact MFG solution it used.

collect() builds the `provenance` block that run_cell writes into every metrics_seed*.json and, once per cell,
into provenance.json. check_clean_tree() is the dirty-tree guard used by sim.sweep and sim.run.
mfg_code_hash() fingerprints the source files the offline MFG solve depends on; it is stored next to every MFG
cache (<cache>.npz.json) and checked when the cache is loaded (sim.setup.get_macro).
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import socket
import subprocess
import sys
from importlib import metadata

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Everything the offline solve reads, found by following the imports of sim/setup.py:get_macro:
#   mfg/*.py                solver (HJB, transport, fictitious play, Cesaro, solve_macro / cache I/O)
#   env/base.py             Grid, grid_gradient, Scenario protocol
#   env/scenarios.py        geometry, potentials, initial density
#   control/params.py       arena / gate / r_goal / horizon as functions of N
#   control/constants.py    the constants control/params.py re-exports (D_STAR, V_MAX, ...)
# sim/setup.py is deliberately left out: the config values it passes to the solve are in the cache key, and
# editing the cache plumbing there should not invalidate existing solves.
MFG_CODE_GLOBS = ("mfg/*.py",)
MFG_CODE_FILES = ("env/base.py", "env/scenarios.py", "control/params.py", "control/constants.py")

ENV_INVOCATION = "MUSC_INVOCATION"      # sim.sweep passes the user's command line to its per-cell subprocesses


def mfg_code_files(root=ROOT):
    import glob
    files = set(MFG_CODE_FILES)
    for g in MFG_CODE_GLOBS:
        files.update(os.path.relpath(p, root) for p in glob.glob(os.path.join(root, g)))
    return sorted(files)


def mfg_code_hash(root=ROOT):
    """sha256 over (relative path, contents) of every file in mfg_code_files(), in sorted order."""
    h = hashlib.sha256()
    for rel in mfg_code_files(root):
        h.update(rel.encode() + b"\0")
        with open(os.path.join(root, rel), "rb") as f:
            h.update(f.read())
        h.update(b"\0")
    return h.hexdigest()


def array_sha256(a):
    return hashlib.sha256(np.ascontiguousarray(np.asarray(a)).tobytes()).hexdigest()


def _git(*args, root=ROOT, strip=True):
    try:
        r = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True)
    except (FileNotFoundError, NotADirectoryError):      # no git binary, or root does not exist
        return None
    if r.returncode != 0:
        return None
    return r.stdout.strip() if strip else r.stdout


def git_state(root=ROOT):
    """commit, branch and the tracked files with uncommitted changes (untracked files, e.g. data dirs, ignored).
    Outside a git checkout every field is None."""
    commit = _git("rev-parse", "HEAD", root=root)
    if commit is None:
        return {"git_commit": None, "git_branch": None, "git_dirty": None, "git_dirty_files": None}
    status = _git("status", "--porcelain", "--untracked-files=no", root=root, strip=False) or ""
    changed = [line[3:] for line in status.splitlines() if line.strip()]     # "XY path": status columns, space
    return {"git_commit": commit, "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD", root=root),
            "git_dirty": bool(changed), "git_dirty_files": changed}


class DirtyTreeError(RuntimeError):
    pass


def check_clean_tree(allow_dirty, root=ROOT):
    """Refuse to run from a tree whose tracked files differ from HEAD (or from outside a git checkout), because
    the results could not be tied to a commit. allow_dirty=True lets it run; the flag ends up in provenance."""
    g = git_state(root)
    if allow_dirty:
        return g
    if g["git_commit"] is None:
        raise DirtyTreeError(f"{root} is not a git checkout, so the run could not be tied to a commit. "
                             f"Pass --allow-dirty to run anyway (recorded in provenance).")
    if g["git_dirty"]:
        files = "\n  ".join(g["git_dirty_files"])
        raise DirtyTreeError(f"uncommitted changes in tracked files:\n  {files}\n"
                             f"Commit or stash them, or pass --allow-dirty to run anyway (recorded in provenance).")
    return g


def _version(pkg):
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return None


def device_info():
    import jax
    d = jax.devices()[0]
    cuda = None
    if d.platform == "gpu":
        try:
            cuda = d.client.platform_version
        except Exception:      # attribute name differs between jaxlib versions; the field is informative only
            cuda = None
    return {"gpu": d.device_kind if d.platform != "cpu" else None, "jax_platform": d.platform,
            "jax_device_count": jax.device_count(), "cuda": cuda}


def collect(*, git, cache_path, m_star, cache_code_hash, current_code_hash, allow_dirty, allow_stale_cache):
    """The provenance block of one cell. git: git_state() result taken when the run started."""
    inv = os.environ.get(ENV_INVOCATION)
    return {
        "git_commit": git["git_commit"], "git_branch": git["git_branch"], "git_dirty": git["git_dirty"],
        "git_dirty_files": git["git_dirty_files"],
        "hostname": socket.gethostname(), **device_info(),
        "python": platform.python_version(),
        "jax": _version("jax"), "jaxlib": _version("jaxlib"), "jaxopt": _version("jaxopt"), "numpy": _version("numpy"),
        "macro_cache": os.path.basename(cache_path), "m_star_sha256": array_sha256(m_star),
        "mfg_code_hash": current_code_hash, "mfg_cache_code_hash": cache_code_hash,
        "allow_dirty": bool(allow_dirty), "allow_stale_cache": bool(allow_stale_cache),
        "argv": list(sys.argv), "invocation": json.loads(inv) if inv else None,
    }


def write_cell_provenance(out_dir, prov):
    """provenance.json once per cell. A later invocation with a different block (other commit, machine, ...) does
    not overwrite it: it goes to provenance_2.json, provenance_3.json, ... Each metrics_seed*.json carries the
    block of the invocation that produced it, so per-seed attribution never depends on these files."""
    path, i = os.path.join(out_dir, "provenance.json"), 2
    while os.path.exists(path):
        with open(path) as f:
            if json.load(f) == prov:
                return path
        path, i = os.path.join(out_dir, f"provenance_{i}.json"), i + 1
    with open(path, "w") as f:
        json.dump(prov, f, indent=1)
    return path
