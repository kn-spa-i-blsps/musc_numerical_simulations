"""Paired v3/v4 evaluation on held-out single-gate histories.

The 400-step open-loop protocol follows experiments/overnight_p1_predictor.py
in MUSC_MFG_PAPER at 46765ffd32dd8daef97464d8f9a79526d2cfb954.
"""
import argparse
import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from compensation.perception import perceive
from sim.run import apply_globals, _load_npz
from sim.train_predictor import SPLITS, DT_EXEC, K_WINDOW, dataset, forward, load_split

STEPS = 400


def summarize(e2, dist):
    near = e2[dist < 1]
    near2 = e2[dist < 2]
    if not len(near) or not np.isfinite(e2).all():
        raise ValueError("Invalid errors or no close neighbours")
    return dict(mse_all_m2=float(e2.mean(dtype=np.float64)),
                mse_near1m_m2=float(near.mean(dtype=np.float64)),
                mse_near2m_m2=float(near2.mean(dtype=np.float64)),
                p99_near1m_m2=float(np.percentile(near, 99)),
                p999_near1m_m2=float(np.percentile(near, 99.9)),
                n_near1m=len(near), n_all=len(e2))


def windows(root, cells, split, predictors):
    X, Y, ranges = load_split(root, cells, split)
    result = {}
    infer = jax.jit(forward)
    for name, sl in ranges.items():
        x, y = X[sl], Y[sl]
        dist = np.linalg.norm(y, axis=-1)
        stale = x[:, :1] * np.stack([np.cos(x[:, 1]), np.sin(x[:, 1])], axis=-1)
        metrics = {"stale": summarize(np.sum((stale - y)**2, axis=-1), dist)}
        for label, p in predictors.items():
            pred = np.concatenate([np.asarray(infer(p, block)) for block in np.array_split(x, 10)])
            metrics[label] = summarize(np.sum((pred - y)**2, axis=-1), dist)
        result[name] = metrics
    return result


def open_loop(root, name, cfg, predictors, steps=STEPS):
    # Rebuild the JIT function per cell. TDMA globals are captured at trace time.
    apply_globals(cfg)
    n = cfg["N"]
    k_min = K_WINDOW * max(1, round(n * cfg["t_slot"] / DT_EXEC))
    offdiag = ~np.eye(n, dtype=bool)

    @jax.jit
    def errors(h, k, key):
        predictions = {arm: perceive(arm, h, k, DT_EXEC, n, key)
                       for arm in ("real", "cv", "noise_only")}
        for label, p in predictors.items():
            predictions[label] = perceive("learned", h, k, DT_EXEC, n, key, predictor_params=p)
        return {arm: jnp.sum((est - h[k][None])**2, axis=-1) for arm, est in predictions.items()}

    distances, squared = [], {}
    for seed in SPLITS["test"]:
        with np.load(root / name / f"pos_seed{seed}.npz") as f:
            pos = f["pos"].astype(np.float32)
        h = jnp.asarray(pos)
        ks = np.random.default_rng(7 + seed).integers(k_min, len(pos), steps)
        for k in ks:
            p = pos[k]
            distances.append(np.linalg.norm(p[:, None] - p[None], axis=-1)[offdiag])
            key = jax.random.fold_in(jax.random.PRNGKey(seed), int(k))
            for arm, e2 in jax.device_get(errors(h, int(k), key)).items():
                squared.setdefault(arm, []).append(e2[offdiag])
    dist = np.concatenate(distances)
    return {arm: summarize(np.concatenate(values), dist) for arm, values in squared.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("results/datagen_single_gate"))
    parser.add_argument("--out", type=Path, default=Path("results/predictor_v4"))
    args = parser.parse_args()
    jax.config.update("jax_default_matmul_precision", "highest")
    cells, manifest = dataset(args.data)
    training = json.loads((args.out / "training.json").read_text())
    if manifest != training["trajectory_sha256"] or training["splits"] != SPLITS:
        raise ValueError("Inputs or split changed after training")
    paths = {"v3": Path("weights/predictor_v3.npz"), "v4": args.out / "predictor_v4.npz"}
    predictors = {label: _load_npz(path) for label, path in paths.items()}
    report = {"sha256": {label: hashlib.sha256(path.read_bytes()).hexdigest()
                         for label, path in paths.items()},
              "test_seeds": SPLITS["test"], "steps_per_seed": STEPS, "open_loop": {}}
    for split in ("val", "test"):
        report[split + "_windows"] = windows(args.data, cells, split, predictors)
    for name, cell in cells.items():
        metrics = open_loop(args.data, name, cell["cfg"], predictors)
        report["open_loop"][name] = metrics
        print(name, {k: round(v["mse_near1m_m2"], 6) for k, v in metrics.items()}, flush=True)
    (args.out / "validation.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("Validation finished", flush=True)


if __name__ == "__main__":
    main()
