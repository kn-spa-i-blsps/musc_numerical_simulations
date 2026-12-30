"""Train the single-gate predictor with the original v3 feature and Adam recipe.

Adapted from kn-spa-i-blsps/MUSC_MFG_PAPER, experiments/overnight_p1_predictor.py
at 46765ffd32dd8daef97464d8f9a79526d2cfb954. Run from the repository root.
"""
import argparse
import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import yaml

from compensation.perception import K_WINDOW_LEARNED as K_WINDOW, _mlp_forward as forward
from control.constants import SIGMA_R, SIGMA_THETA
from sim.config import load_experiment

EXPERIMENT = "configs/exp/datagen_single_gate.yaml"
SPLITS = {"train": [*range(100, 108), *range(112, 120)], "val": [108, 109], "test": [110, 111]}
SAMPLES = 100_000
DT_EXEC = 0.01
LR, BATCH, MAX_EPOCHS, PATIENCE, INIT_SEED = 1e-3, 256, 200, 20, 0


def extract_windows(history, N, rng, n, slot, near_frac=0.5, near_r=3.0):
    """experiments.train_predictor.extract_windows generalised to any N (T_frame = N*slot) with optional near-pair
    oversampling: a fraction near_frac of the (k, i) draws takes j among i's neighbours with true current distance
    < near_r (if i has any), the rest uniform j != i (the original recipe). Feature order unchanged."""
    T_frame = N * slot
    T_frame_steps = max(1, int(round(T_frame / DT_EXEC)))
    k_min = K_WINDOW * T_frame_steps
    k = rng.integers(k_min, history.shape[0], size=n)
    i = rng.integers(0, N, size=n)
    j = (i + rng.integers(1, N, size=n)) % N
    if near_frac > 0:
        sel = np.nonzero(rng.random(n) < near_frac)[0]
        P = history[k[sel]]                                        # (m, N, 2)
        d = np.linalg.norm(P - P[np.arange(sel.size), i[sel]][:, None], axis=-1)
        d[np.arange(sel.size), i[sel]] = np.inf
        ok = d < near_r
        has = ok.any(1)
        w = ok / np.maximum(ok.sum(1, keepdims=True), 1)
        u = rng.random(sel.size)
        jn = np.minimum((np.cumsum(w, 1) < u[:, None]).sum(1), N - 1)
        j[sel[has]] = jn[has]
    age = np.mod(k * DT_EXEC - j * slot, T_frame)
    k_then = k - np.round(age / DT_EXEC).astype(np.int64)
    pos_i_now = history[k, i]
    Y = history[k, j] - pos_i_now
    blocks = []
    for m in range(K_WINDOW):
        km = k_then - m * T_frame_steps
        assert np.all(km >= 0)
        rel = history[km, j] - history[km, i]
        rng_m = np.linalg.norm(rel, axis=-1) + SIGMA_R * rng.standard_normal(n)
        brg_m = np.arctan2(rel[:, 1], rel[:, 0]) + SIGMA_THETA * rng.standard_normal(n)
        ego = pos_i_now - history[km, i]
        blocks.append(np.stack([rng_m, brg_m, age + m * T_frame, ego[:, 0], ego[:, 1]], -1))
    return np.concatenate(blocks, -1).astype(np.float32), Y.astype(np.float32)


def dataset(root):
    exp, cells = load_experiment(EXPERIMENT)
    if sorted(sum(SPLITS.values(), [])) != sorted(exp["seeds"]) or len(cells) != 9:
        raise ValueError("Unexpected trajectory split or experiment size")
    manifest = {}
    seen = set()
    for name, cell in cells.items():
        cfg = cell["cfg"]
        actual = yaml.safe_load((root / name / "config.yaml").read_text(encoding="utf8"))
        if actual != {"arm": "real", **cfg} or cfg["dt_exec"] != DT_EXEC:
            raise ValueError(f"Wrong trajectory configuration: {name}")
        for seed in exp["seeds"]:
            path = root / name / f"pos_seed{seed}.npz"
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest in seen:
                raise ValueError(f"Duplicate trajectory: {path}")
            seen.add(digest)
            manifest[path.relative_to(root).as_posix()] = digest
    return cells, manifest


def load_split(root, cells, split):
    seeds = SPLITS[split]
    n = SAMPLES if split == "train" else SAMPLES // 2
    size = len(cells) * len(seeds) * n
    X = np.empty((size, 5 * K_WINDOW), np.float32)
    Y = np.empty((size, 2), np.float32)
    ranges = {}
    cursor = 0
    for name, cell in cells.items():
        cfg = cell["cfg"]
        N, slot = cfg["N"], cfg["t_slot"]
        si = (0.001, 0.002, 0.004).index(slot)
        start = cursor
        for seed in seeds:
            with np.load(root / name / f"pos_seed{seed}.npz") as archive:
                h = archive["pos"].astype(np.float64)
            if h.ndim != 3 or h.shape[1:] != (N, 2) or not np.isfinite(h).all():
                raise ValueError(f"Invalid positions for {name} seed {seed}")
            rng = np.random.default_rng(1_000_003 + 7919 * N + seed + 104_729 * si)
            X[cursor:cursor+n], Y[cursor:cursor+n] = extract_windows(h, N, rng, n, slot)
            cursor += n
        ranges[name] = slice(start, cursor)
        print(f"{split} {name}: {cursor}/{size} windows", flush=True)
    return X, Y, ranges



def init_params(key, hidden, in_dim=5 * K_WINDOW, out_dim=2):
    def layer(k, fi, fo):
        kw, _ = jax.random.split(k)
        return jax.random.normal(kw, (fi, fo)) * jnp.sqrt(2.0 / fi), jnp.zeros((fo,))
    k1, k2, k3 = jax.random.split(key, 3)
    (W1, b1), (W2, b2), (W3, b3) = layer(k1, in_dim, hidden), layer(k2, hidden, hidden), layer(k3, hidden, out_dim)
    return {"W1": W1, "b1": b1, "W2": W2, "b2": b2, "W3": W3, "b3": b3}


def fit(data, out):
    import optax

    jax.config.update("jax_default_matmul_precision", "highest")
    Xtr, Ytr, _ = data["train"]
    x_mean, x_std = Xtr.mean(0), Xtr.std(0) + 1e-6
    y_mean, y_std = Ytr.mean(0), Ytr.std(0) + 1e-6
    nrm = {sp: (jnp.asarray((X - x_mean) / x_std), jnp.asarray((Y - y_mean) / y_std))
           for sp, (X, Y, _) in data.items() if sp != "test"}
    loss = lambda p, X, Y: jnp.mean(jnp.sum((forward(p, X) - Y) ** 2, -1))
    params = init_params(jax.random.PRNGKey(INIT_SEED), 128)
    opt = optax.adam(LR)
    state = opt.init(params)

    @jax.jit
    def epoch(p, s, Xn, Yn, perm):
        def body(c, idx):
            p, s = c
            l, g = jax.value_and_grad(loss)(p, Xn[idx], Yn[idx])
            u, s = opt.update(g, s, p)
            return (optax.apply_updates(p, u), s), l
        (p, s), ls = jax.lax.scan(body, (p, s), perm)
        return p, s, ls.mean()

    val_loss = jax.jit(loss)
    rng = np.random.default_rng(INIT_SEED)
    best, best_p, since, hist = np.inf, params, 0, []
    Xn, Yn = nrm["train"]
    nb = Xn.shape[0] // BATCH
    print(f"Training on {len(Xtr)} windows using {jax.devices()}", flush=True)
    for ep in range(MAX_EPOCHS):
        perm = jnp.asarray(rng.permutation(Xn.shape[0])[:nb * BATCH].reshape(nb, BATCH))
        params, state, tl = epoch(params, state, Xn, Yn, perm)
        vl = float(val_loss(params, *nrm["val"]))
        if not np.isfinite([float(tl), vl]).all():
            raise FloatingPointError(f"Non-finite loss at epoch {ep}")
        hist.append({"epoch": ep, "train_mse_norm": float(tl), "val_mse_norm": vl})
        if vl < best - 1e-6:
            best_epoch = ep
            best, best_p, since = vl, jax.tree_util.tree_map(lambda x: x.copy(), params), 0
            np.savez(out / "best_normalized.npz", **best_p, x_mean=x_mean, x_std=x_std,
                     y_mean=y_mean, y_std=y_std, epoch=ep)
        else:
            since += 1
        print(f"epoch {ep:>3}: train={float(tl):.6f} val={vl:.6f} best={best:.6f} since={since}", flush=True)
        if since >= PATIENCE:
            break
    W1, b1 = np.asarray(best_p["W1"]), np.asarray(best_p["b1"])
    W3, b3 = np.asarray(best_p["W3"]), np.asarray(best_p["b3"])
    folded = {"W1": W1 / x_std[:, None], "b1": b1 - np.sum(W1 * (x_mean / x_std)[:, None], 0),
              "W2": np.asarray(best_p["W2"]), "b2": np.asarray(best_p["b2"]),
              "W3": W3 * y_std[None, :], "b3": b3 * y_std + y_mean}
    folded = {k: v.astype(np.float32) for k, v in folded.items()}
    # Verify the exact inference path after folding train-only normalization.
    raw = Xtr[:4096]
    ref = np.asarray(forward(best_p, (raw - x_mean) / x_std)) * y_std + y_mean
    np.testing.assert_allclose(forward(folded, raw), ref, atol=1e-4, rtol=1e-4)
    np.savez(out / "predictor_v4.npz", **folded)
    return {"best_epoch_zero_based": best_epoch, "best_val_mse_norm": best, "history": hist}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("results/datagen_single_gate"))
    parser.add_argument("--out", type=Path, default=Path("results/predictor_v4"))
    args = parser.parse_args()
    cells, manifest = dataset(args.data)
    args.out.mkdir(exist_ok=True, parents=True)
    data = {sp: load_split(args.data, cells, sp) for sp in SPLITS}
    report = fit(data, args.out)
    report.update(splits=SPLITS, trajectory_sha256=manifest,
                  samples={sp: len(d[0]) for sp, d in data.items()},
                  recipe=dict(hidden=128, lr=LR, batch=BATCH, max_epochs=MAX_EPOCHS,
                              patience=PATIENCE, init_seed=INIT_SEED, near_frac=0.5,
                              near_r=3.0, samples_per_train_trajectory=SAMPLES, k_window=K_WINDOW))
    (args.out / "training.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("Training finished", flush=True)


if __name__ == "__main__":
    main()
