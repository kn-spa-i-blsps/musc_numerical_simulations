# MUSC — MFG + CBF swarm under TDMA delay

Decentralized drone swarm: an offline mean-field-game (MFG) routing field plus a per-agent CBF-QP safety filter.
Agents see neighbours through noisy UWB range / bearing, broadcast over TDMA (T_frame = N * t_slot), and may
compensate the stale neighbour estimates.

## Layout
```
mfg/           offline MFG solve (HJB, transport, fictitious play, Cesaro)
env/           grid, scenarios (SingleGateA, LayoutA), closed-loop rollout
control/       constants and parameters, macro control law, CBF-QP
compensation/  perception + TDMA model and the compensation arms
sim/           setup (scenario + cached MFG solve), run (one cell), sweep (an experiment file), metrics
analysis/      report: per-seed metrics -> summary.csv with bootstrap CIs, paired differences
configs/       base.yaml, geometry/*.yaml, exp/*.yaml
weights/       predictor_v3.npz (default), predictor_v4.npz (single-gate training, issue #17)
```

## Arms
`real` (stale + noisy), `noise_only` (noise, no delay), `fresh` (exact positions), `cv`, `cvls`, `smith`,
`learned`, and `split:<MFG arm>/<CBF arm>` (different estimate per layer).

## Run
```bash
python -m venv .venv && . .venv/bin/activate && pip install -e . && pip install "jax[cuda12]"
python -m sim.sweep configs/exp/example.yaml --list
python -m sim.sweep configs/exp/example.yaml            # restartable: finished seeds are skipped
python -m analysis.report results/example
python -m analysis.report results/example --paired N100_learned N100_real_d0.70
pytest
```
An experiment file = geometry + seeds + blocks (Cartesian products of config keys); see `sim/config.py`.
MFG solves are cached in `results/cache` (set `MUSC_CACHE` to move it).

Guards (both flags are recorded in the run's provenance):
- A sweep refuses to start if tracked files have uncommitted changes; `--allow-dirty` overrides.
- Each cache stores a hash of the solver code (`mfg_code_hash` in `<cache>.npz.json`, files listed in
  `sim/provenance.py`). A cache solved with different code is refused; `--allow-stale-cache` overrides. Caches from
  before the hash existed load with a warning.
- If a cell already has a `config.yaml` that differs from the new one, the cell is refused and the difference is
  printed. Use a new experiment name instead of rerunning into the same directory.

CPU smoke run: `JAX_PLATFORMS=cpu python -m sim.sweep configs/exp/smoke_cpu.yaml` (N = 25, 40 steps).

## Train and evaluate the single-gate predictor (#17)

Run from the checkout root. Install the training extra, or use the pinned
packages in `requirements-ci.txt`. Reuse an existing trajectory directory
with `--data PATH` on both predictor commands to skip the expensive sweep.

```bash
python -m pip install -e ".[training]"
python -m sim.sweep configs/exp/datagen_single_gate.yaml
python -m sim.train_predictor
python -m sim.validate_predictor
```

The trainer adapts [the v3 implementation](https://github.com/kn-spa-i-blsps/MUSC_MFG_PAPER/blob/46765ffd32dd8daef97464d8f9a79526d2cfb954/experiments/overnight_p1_predictor.py)
to the current controller's real-arm histories. Each of the nine cells
combines N = 25, 50 or 100 with a TDMA slot of 1, 2 or 4 ms. Frame spacing
and observation ages use the actual slot in each config. All cells share
the same seed split. The eight extra seeds extend only the training set.

| Split | Seeds | Trajectories | Samples per trajectory | Total windows |
|---|---|---:|---:|---:|
| Train | 100–107, 112–119 | 144 | 100,000 | 14,400,000 |
| Validation | 108–109 | 18 | 50,000 | 900,000 |
| Test | 110–111 | 18 | 50,000 | 900,000 |

The 20–128–128–2 ReLU MLP estimates current relative position from four
broadcasts. Half the draws prefer a neighbour within 3 m when available.
Input and target statistics use only training windows. Adam uses LR 0.001,
batch 256 and seed 0. The best validation loss selects the checkpoint with
a minimum improvement of 1e-6 and patience 20, capped at 200 epochs.
The export folds normalization into the outer layers and checks prediction
equivalence. Tensor names match the simulator's existing learned arm.

Training writes the best normalized checkpoint, folded weights, history and
input SHA-256 manifest to `results/predictor_v4/`. Validation checks the
manifest, compares v3 and v4 on identical windows and runs the simulator's
`perceive` on 400 steps per held-out trajectory with paired noise.
See [reported metrics](weights/v4/README.md) for all nine cells.
To run a learned-arm sweep with v4, pass `--weights weights/predictor_v4.npz`
and use a fresh experiment name. V3 remains the default for past experiments.

The recorded run used Windows CPU, Python 3.13.3 and the JAX, NumPy and
Optax versions in `requirements-ci.txt`. Its histories came from development
`82576b9` with local CPU memory optimizations (gradients in blocks of 512
time slices, earlier buffer release and indexing the policy inside the scan).
The experiment YAML was unchanged. Regenerated archives can differ across
platforms. The manifest identifies the exact archives used for this run.

## Bit-identity checks
The reference files in `tests/data/` were generated on beast. Plain `pytest`, which is what CI and laptops run,
compares against them with a tolerance: positions within 1e-4 m, MFG fields and residuals with rtol 1e-5. That
absorbs float rounding on other CPUs. The exact comparison is marked `bitwise` and skipped by default. Before
merging a change to `env/`, `control/`, `compensation/` or `mfg/`, run it on beast and paste the result into the PR:
```bash
JAX_PLATFORMS=cpu ~/musc_venv/bin/python -m pytest -q -m bitwise
```

## Results written per seed
`results/<experiment>/<cell>/`: `config.yaml` (resolved config), `provenance.json`, `traj_seed*.npz` (full rollout
log incl. true positions every step — the raw archive) and `metrics_seed*.json`:
- `ever_collided` — fraction of agents ever closer than 0.30 m to another (whole run)
- `safe_settled_{3,5,10}s_b{0.00,0.30}` / `completeness_settled_…` — inside goal radius + band for ≥ 90 % of the
  last W s (and never collided); headline: 5 s, 0.30 m band
- `safe_T`, `completeness_T` — at the final instant only (over-counts last-second arrivals)
- in-run CBF / separation statistics, precision, t_slot, noise, cache key
- `provenance`: commit, dirty flag, branch, host, GPU, Python / jax / jaxlib / jaxopt / numpy versions, CUDA version,
  MFG cache file, sha256 of the `m_star` used, solver-code hash (current and stored with the cache),
  `allow_dirty`, `allow_stale_cache`, command line. The same block is in the cell's `provenance.json`; a later
  invocation with a different block writes `provenance_2.json`, … instead of overwriting.
