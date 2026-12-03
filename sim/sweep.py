"""Run an experiment file cell by cell (skips seeds already done, so it can be restarted at any time).

    python -m sim.sweep configs/exp/crossover.yaml              # all cells, all seeds
    python -m sim.sweep configs/exp/crossover.yaml --list       # show the cells
    python -m sim.sweep configs/exp/crossover.yaml --only N100 --seeds 0 1

Output: results/<experiment name>/<cell>/{traj,metrics}_seed*.json|npz, config.yaml (the resolved config) and
provenance.json. A cell whose existing config.yaml differs from the one this invocation resolves is refused (the
difference is printed): use a new experiment name, or move the old cell away, instead of mixing two configs.
Runs from a tree with uncommitted changes to tracked files are refused unless --allow-dirty; an MFG cache solved
with different solver code is refused unless --allow-stale-cache (both flags are recorded in provenance).
Cells run in-process one after another; the TDMA slot and noise scale are module globals, so give each experiment
with different t_slot values its own process (this script does that automatically by re-launching per cell).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys

import yaml

from sim.config import load_experiment
from sim.provenance import ENV_INVOCATION, DirtyTreeError, check_clean_tree
from sim.setup import ROOT

DEFAULT_WEIGHTS = os.path.join(ROOT, "weights", "predictor_v3.npz")


class ConfigMismatchError(RuntimeError):
    pass


def _flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict) and v:
            out.update(_flatten(v, key + "."))
        else:
            out[key] = v
    return out


def config_diff(old, new):
    """Lines 'key: old -> new' for every dotted key that differs (missing keys shown as <absent>)."""
    a, b = _flatten(old or {}), _flatten(new or {})
    missing = "<absent>"
    return [f"  {k}: {a.get(k, missing)!r} -> {b.get(k, missing)!r}"
            for k in sorted(set(a) | set(b)) if a.get(k, missing) != b.get(k, missing)]


def write_cell_config(out_dir, conf):
    """Write <out_dir>/config.yaml, unless one is already there with different contents (compared as loaded YAML,
    not as text): then ConfigMismatchError listing the differences, so a cell never holds metrics from one config
    next to the config of another invocation."""
    path = os.path.join(out_dir, "config.yaml")
    new = yaml.safe_load(yaml.safe_dump(conf, sort_keys=False))     # normalized the way it will be read back
    if os.path.exists(path):
        with open(path) as f:
            old = yaml.safe_load(f)
        if old != new:
            diff = "\n".join(config_diff(old, new))
            raise ConfigMismatchError(f"{path} exists and differs from the config of this invocation:\n{diff}\n"
                                      f"Use a new experiment name, or move the old cell directory away.")
        return path
    with open(path, "w") as f:
        yaml.safe_dump(conf, f, sort_keys=False)
    return path


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("experiment")
    ap.add_argument("--only", default=None, help="regex on cell names")
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--weights", default=DEFAULT_WEIGHTS)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--allow-dirty", action="store_true",
                    help="run even if tracked files have uncommitted changes (recorded in provenance)")
    ap.add_argument("--allow-stale-cache", action="store_true",
                    help="use MFG caches solved with different solver code (recorded in provenance)")
    ap.add_argument("--cell", default=None, help=argparse.SUPPRESS)   # internal: run exactly this cell
    a = ap.parse_args(argv)
    exp, cells = load_experiment(a.experiment)
    names = [n for n in cells if (a.only is None or re.search(a.only, n))]
    if a.list:
        for n in names:
            print(n, cells[n]["label"])
        print(f"{len(names)} cells x {len(a.seeds or exp['seeds'])} seeds")
        return
    seeds = a.seeds or exp["seeds"]
    datagen = bool(exp.get("datagen", False))
    try:
        check_clean_tree(a.allow_dirty)
    except DirtyTreeError as e:
        sys.exit(f"[sweep] refusing to start: {e}")
    flags = ["--allow-dirty"] * a.allow_dirty + ["--allow-stale-cache"] * a.allow_stale_cache
    if a.cell is None:      # one subprocess per cell: module globals (t_slot, noise scale) never leak across cells
        env = {**os.environ, ENV_INVOCATION: json.dumps(sys.argv if argv is None else ["sim.sweep", *argv])}
        for n in names:
            cmd = [sys.executable, "-m", "sim.sweep", a.experiment, "--cell", n, "--weights", a.weights,
                   "--seeds", *map(str, seeds), *flags]
            r = subprocess.run(cmd, cwd=ROOT, env=env)
            if r.returncode:
                print(f"[sweep] cell {n} failed (exit {r.returncode}); continuing", flush=True)
        return
    c = cells[a.cell]
    out_dir = os.path.join(ROOT, "results", exp["name"], a.cell)
    os.makedirs(out_dir, exist_ok=True)
    try:
        write_cell_config(out_dir, {"arm": c["label"], **c["cfg"]})
    except ConfigMismatchError as e:
        sys.exit(f"[sweep] cell {a.cell}: {e}")
    from sim.run import run_cell
    weights = a.weights if ("learned" in c["arm"] or c["cfg"]["cbf"].get("margin_mode") == "sigma") else None
    run_cell(c["cfg"], c["arm"], seeds, out_dir, weights=weights, datagen=datagen, allow_dirty=a.allow_dirty,
             allow_stale_cache=a.allow_stale_cache)


if __name__ == "__main__":
    main()
