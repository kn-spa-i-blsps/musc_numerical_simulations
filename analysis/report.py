"""Tables from an experiment's per-seed metrics. No new metrics: every number is a field already present in
metrics_seed*.json, aggregated over seeds, plus Q as DEC-19 defines it.

    python -m analysis.report results/<experiment> [results/<experiment2> ...]
    python -m analysis.report results/<experiment> --t10-from-traj     # runs written before t_first_10pct existed

Reads, per cell directory: metrics_seed*.json, config.yaml and provenance.json (if present). Writes into
<experiment>/report/:

  per_seed.csv       one row per (cell, seed): cell identification (experiment, cell, arm, N, t_slot, T_frame_ms,
                     every config key that differs between the experiment's cells), the seed, every scalar metric
                     field, Q of that seed, and the seed's provenance block flattened to prov_* columns.
  summary.csv        one row per cell: identification, n_seeds, <field>_mean / <field>_se / <field>_n for every
                     numeric scalar field (se = sample sd / sqrt(n) over the seeds that have the field), Q (DEC-19,
                     see below) and provenance_consistent.
  paired.csv         arm differences on common seeds: for every two cells with the same N, T_frame and config
                     variants but different arms, and every numeric field: n_common, mean and se of the per-seed
                     difference (A - B). Only seeds whose runs share host and commit are paired; pairs without
                     provenance are kept but flagged in `warning`.
  paired_seeds.csv   the per-seed differences behind paired.csv (one row per pair, field, seed).
  across_N.csv       unpaired comparison across N: cells that differ only in N (same arm, t_slot, variants),
                     mean / se / n per N side by side. No paired statistics across N (different N = different runs).

Q (DEC-19): Q = 0.8 N / (t90 - t10), reported only if every run brings 90% of the agents to the goal; otherwise
"-". Per seed Q_s = 0.8 N / (t_first_90pct_s - t_first_10pct_s); a cell reports the mean and se of Q_s over its
seeds, or "-" if any seed has no t_first_90pct (never reached 90%) or no t_first_10pct.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import re
import sys
import warnings
from itertools import combinations

import yaml

ID_COLS = ("experiment", "cell", "arm", "N", "t_slot", "T_frame_ms")
NOT_A_FIELD = {"seed", "N", "arm", "t_slot", "provenance"}       # identification, not aggregated
PROV_MATCH = ("git_commit", "gpu", "m_star_sha256")              # provenance_consistent compares these
PAIR_MATCH = ("hostname", "git_commit")                          # pairing only within one machine and commit
DASH = "-"


# ---------------------------------------------------------------------------------------------- loading

def _flatten(d, prefix=""):
    out = {}
    for k, v in (d or {}).items():
        key = f"{prefix}{k}"
        if isinstance(v, dict) and v:
            out.update(_flatten(v, key + "."))
        else:
            out[key] = v
    return out


def _seed_of(path):
    return int(re.search(r"metrics_seed(\d+)\.json$", path).group(1))


def load_cell(cell_dir, t10_from_traj=False):
    cfg_path = os.path.join(cell_dir, "config.yaml")
    cfg = yaml.safe_load(open(cfg_path)) if os.path.exists(cfg_path) else {}
    prov_path = os.path.join(cell_dir, "provenance.json")
    cell_prov = json.load(open(prov_path)) if os.path.exists(prov_path) else None
    seeds = {}
    for p in sorted(glob.glob(os.path.join(cell_dir, "metrics_seed*.json")), key=_seed_of):
        m = json.load(open(p))
        if t10_from_traj and m.get("t_first_10pct") is None:
            m["t_first_10pct"], m["t10_source"] = _t10_from_traj(cell_dir, _seed_of(p), m)
        seeds[_seed_of(p)] = m
    return {"dir": cell_dir, "name": os.path.basename(os.path.normpath(cell_dir)), "config": cfg,
            "cell_provenance": cell_prov, "seeds": seeds}


def _t10_from_traj(cell_dir, seed, m):
    """t_first_10pct for runs written before the field existed: the same function summarize() uses, applied to the
    arrived fraction stored in traj_seed*.npz. Only used if that file also reproduces the stored t_first_90pct."""
    import numpy as np
    from env.rollout import t_first_fraction
    path = os.path.join(cell_dir, f"traj_seed{seed}.npz")
    if not os.path.exists(path):
        return None, "missing"
    with np.load(path) as z:
        if "arrived_frac" not in z.files or "t" not in z.files:
            return None, "missing"
        frac, t = z["arrived_frac"], z["t"]
    if t_first_fraction(frac, t, 0.9) != m.get("t_first_90pct"):
        return None, "traj_t90_mismatch"
    return t_first_fraction(frac, t, 0.1), "traj"


def find_cells(exp_dir):
    dirs = sorted(d for d in glob.glob(os.path.join(exp_dir, "*/"))
                  if glob.glob(os.path.join(d, "metrics_seed*.json")))
    return [os.path.normpath(d) for d in dirs]


# ---------------------------------------------------------------------------------------------- per-seed

def is_number(v):
    return isinstance(v, (int, float))          # bool included (int subclass): its mean is a fraction of seeds


def is_scalar(v):
    return v is None or isinstance(v, (int, float, str, bool))


def q_of(N, t90, t10):
    """DEC-19 for one run; None if the run never reached 90 %, t10 is missing, or t90 <= t10."""
    if t90 is None or t10 is None or not (t90 > t10):
        return None
    return 0.8 * N / (t90 - t10)


def cell_identity(exp_name, cell, variant_keys):
    cfg = cell["config"]
    any_m = next(iter(cell["seeds"].values()))
    N = any_m.get("N", cfg.get("N"))
    t_slot = any_m.get("t_slot", cfg.get("t_slot"))
    ident = {"experiment": exp_name, "cell": cell["name"], "arm": cfg.get("arm", any_m.get("arm")), "N": N,
             "t_slot": t_slot, "T_frame_ms": None if (N is None or t_slot is None) else round(1000 * N * t_slot, 9)}
    flat = _flatten(cfg)
    ident.update({f"cfg.{k}": _cell_value(flat.get(k)) for k in variant_keys})
    return ident


def _cell_value(v):
    return json.dumps(v) if isinstance(v, (list, dict)) else v


def variant_keys(cells):
    """Config keys whose value differs between the cells of one experiment (beyond arm / N / t_slot)."""
    flats = [_flatten(c["config"]) for c in cells]
    keys = set().union(*flats) - {"arm", "N", "t_slot"}
    return sorted(k for k in keys if len({json.dumps(f.get(k), sort_keys=True) for f in flats}) > 1)


def seed_provenance(cell, seed):
    return cell["seeds"][seed].get("provenance") or cell["cell_provenance"]


def per_seed_rows(exp_name, cells, vkeys):
    rows = []
    for cell in cells:
        ident = cell_identity(exp_name, cell, vkeys)
        for seed, m in cell["seeds"].items():
            row = dict(ident, seed=seed)
            row.update({k: v for k, v in m.items() if k not in NOT_A_FIELD and is_scalar(v)})
            row["Q"] = q_of(ident["N"], m.get("t_first_90pct"), m.get("t_first_10pct"))
            p = seed_provenance(cell, seed)
            row.update({f"prov_{k}": _cell_value(v) for k, v in _flatten(p).items()} if p else {})
            rows.append(row)
    return rows


# ---------------------------------------------------------------------------------------------- summaries

def mean_se(xs):
    xs = [float(x) for x in xs if x is not None]
    n = len(xs)
    if n == 0:
        return None, None, 0
    mu = sum(xs) / n
    if n < 2:
        return mu, None, n
    sd = math.sqrt(sum((x - mu) ** 2 for x in xs) / (n - 1))
    return mu, sd / math.sqrt(n), n


def numeric_fields(cells):
    fields = []
    for c in cells:
        for m in c["seeds"].values():
            for k, v in m.items():
                if k not in NOT_A_FIELD and k not in fields and v is not None and is_number(v):
                    fields.append(k)
    return fields


def cell_q(cell, N):
    """DEC-19 over the cell: '-' unless every seed reached 90 % and has t10."""
    qs = [q_of(N, m.get("t_first_90pct"), m.get("t_first_10pct")) for m in cell["seeds"].values()]
    if not qs or any(q is None for q in qs):
        return DASH, DASH
    mu, se, _ = mean_se(qs)
    return mu, (DASH if se is None else se)


def provenance_consistent(cell):
    provs = [seed_provenance(cell, s) for s in cell["seeds"]]
    if any(p is None for p in provs):
        return "unknown"
    return len({tuple(p.get(k) for k in PROV_MATCH) for p in provs}) == 1


def summary_rows(exp_name, cells, vkeys, fields):
    rows = []
    for cell in cells:
        ident = cell_identity(exp_name, cell, vkeys)
        row = dict(ident, n_seeds=len(cell["seeds"]))
        for f in fields:
            mu, se, n = mean_se([float(m[f]) if m.get(f) is not None else None for m in cell["seeds"].values()])
            row.update({f"{f}_mean": mu, f"{f}_se": se, f"{f}_n": n})
        row["Q_mean"], row["Q_se"] = cell_q(cell, ident["N"])
        row["provenance_consistent"] = provenance_consistent(cell)
        rows.append(row)
    return rows


def _group_key(ident, keys):
    return tuple(json.dumps(ident.get(k), sort_keys=True) for k in keys)


def paired_rows(exp_name, cells, vkeys, fields):
    """Pairs of cells with the same N, T_frame and variant config, different arms; per-seed differences A - B."""
    idents = [cell_identity(exp_name, c, vkeys) for c in cells]
    gkeys = ["N", "T_frame_ms", *[f"cfg.{k}" for k in vkeys]]
    groups = {}
    for c, ident in zip(cells, idents):
        groups.setdefault(_group_key(ident, gkeys), []).append((c, ident))
    summary, per_seed = [], []
    for members in groups.values():
        for (ca, ia), (cb, ib) in combinations(sorted(members, key=lambda x: str(x[1]["arm"])), 2):
            if ia["arm"] == ib["arm"]:
                continue
            common = sorted(set(ca["seeds"]) & set(cb["seeds"]))
            usable, warn = [], set()
            for s in common:
                pa, pb = seed_provenance(ca, s), seed_provenance(cb, s)
                if pa is None or pb is None:
                    warn.add("no provenance: same machine and commit not verified")
                    usable.append(s)
                elif all(pa.get(k) == pb.get(k) for k in PAIR_MATCH):
                    usable.append(s)
                else:
                    warn.add("seeds excluded: different host or commit")
            base = {"experiment": exp_name, "cell_A": ia["cell"], "cell_B": ib["cell"], "arm_A": ia["arm"],
                    "arm_B": ib["arm"], "N": ia["N"], "T_frame_ms": ia["T_frame_ms"],
                    **{f"cfg.{k}": ia.get(f"cfg.{k}") for k in vkeys}}
            for f in [*fields, "Q"]:
                diffs = []
                for s in usable:
                    a, b = _field(ca, s, f, ia["N"]), _field(cb, s, f, ib["N"])
                    if a is not None and b is not None:
                        diffs.append((s, a - b))
                if f == "Q" and len(diffs) != len(usable):   # DEC-19: Q only when every run reached 90 %
                    diffs = []
                mu, se, n = mean_se([d for _, d in diffs])
                summary.append(dict(base, field=f, n_common=n, mean_diff=mu, se_diff=se,
                                    warning="; ".join(sorted(warn))))
                per_seed.extend(dict(base, field=f, seed=s, diff=d) for s, d in diffs)
    return summary, per_seed


def _field(cell, seed, f, N):
    m = cell["seeds"][seed]
    if f == "Q":
        return q_of(N, m.get("t_first_90pct"), m.get("t_first_10pct"))
    v = m.get(f)
    return float(v) if v is not None and is_number(v) else None


def across_n_rows(summary, vkeys, fields):
    """Cells that differ only in N, means / se / n side by side per field. Unpaired by construction."""
    gkeys = ["experiment", "arm", "t_slot", *[f"cfg.{k}" for k in vkeys if k != "N"]]
    groups = {}
    for r in summary:
        groups.setdefault(_group_key(r, gkeys), []).append(r)
    rows = []
    for members in groups.values():
        if len({r["N"] for r in members}) < 2:
            continue
        members = sorted(members, key=lambda r: r["N"])
        for f in [*fields, "Q"]:
            row = {k: members[0].get(k) for k in gkeys}
            row["field"] = f
            for r in members:
                if f == "Q":
                    row[f"N{r['N']}_mean"], row[f"N{r['N']}_se"], row[f"N{r['N']}_n"] = \
                        r["Q_mean"], r["Q_se"], r["n_seeds"]
                else:
                    row[f"N{r['N']}_mean"], row[f"N{r['N']}_se"], row[f"N{r['N']}_n"] = \
                        r[f"{f}_mean"], r[f"{f}_se"], r[f"{f}_n"]
            rows.append(row)
    return rows


# ---------------------------------------------------------------------------------------------- output

def write_csv(path, rows):
    cols = []
    for r in rows:
        cols.extend(k for k in r if k not in cols)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in cols})


def _fmt(mu, se, digits=3):
    if mu is None or mu == DASH:
        return DASH
    if se is None or se == DASH:
        return f"{mu:.{digits}f}"
    return f"{mu:.{digits}f}±{se:.{digits}f}"


STDOUT_FIELDS = ("ever_collided", "safe_settled_5s_b0.30", "t_first_90pct")


def print_table(summary):
    head = ["cell", "arm", "N", "T_frame_ms", "n", *STDOUT_FIELDS, "Q", "prov"]
    lines = [head]
    for r in summary:
        lines.append([r["cell"], str(r["arm"]), str(r["N"]),
                      DASH if r["T_frame_ms"] is None else f"{r['T_frame_ms']:g}", str(r["n_seeds"]),
                      *[_fmt(r.get(f"{f}_mean"), r.get(f"{f}_se")) for f in STDOUT_FIELDS],
                      _fmt(r["Q_mean"], r["Q_se"], 2), str(r["provenance_consistent"])])
    widths = [max(len(l[i]) for l in lines) for i in range(len(head))]
    for i, l in enumerate(lines):
        print("  ".join(x.ljust(w) for x, w in zip(l, widths)))
        if i == 0:
            print("  ".join("-" * w for w in widths))


def report(exp_dir, t10_from_traj=False, out_dir=None):
    exp_dir = os.path.normpath(exp_dir)
    exp_name = os.path.basename(exp_dir)
    cells = [load_cell(d, t10_from_traj) for d in find_cells(exp_dir)]
    if not cells:
        raise SystemExit(f"no cells with metrics_seed*.json under {exp_dir}")
    vkeys = variant_keys(cells)
    fields = numeric_fields(cells)
    seeds = per_seed_rows(exp_name, cells, vkeys)
    summary = summary_rows(exp_name, cells, vkeys, fields)
    paired, paired_seeds = paired_rows(exp_name, cells, vkeys, fields)
    across = across_n_rows(summary, vkeys, fields)
    out_dir = out_dir or os.path.join(exp_dir, "report")
    os.makedirs(out_dir, exist_ok=True)
    for name, rows in (("per_seed", seeds), ("summary", summary), ("paired", paired),
                       ("paired_seeds", paired_seeds), ("across_N", across)):
        write_csv(os.path.join(out_dir, f"{name}.csv"), rows)
    no_prov = sum(provenance_consistent(c) == "unknown" for c in cells)
    if no_prov:
        warnings.warn(f"{exp_name}: {no_prov}/{len(cells)} cells without provenance; pairing not verified for them",
                      stacklevel=2)
    print(f"\n{exp_name}: {len(cells)} cells, {len(seeds)} runs -> {out_dir}")
    if vkeys:
        print("variant config keys: " + ", ".join(vkeys))
    print_table(summary)
    return {"per_seed": seeds, "summary": summary, "paired": paired, "paired_seeds": paired_seeds,
            "across_N": across}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("experiments", nargs="+", help="results/<experiment> directories")
    ap.add_argument("--t10-from-traj", action="store_true",
                    help="for runs without t_first_10pct, take it from traj_seed*.npz (same function as summarize)")
    a = ap.parse_args(argv)
    for e in a.experiments:
        report(e, a.t10_from_traj)


if __name__ == "__main__":
    sys.exit(main())
