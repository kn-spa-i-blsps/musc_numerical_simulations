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
analysis/      report.py: per-seed metrics -> per-seed / summary / paired / across-N tables (other local tools ignored)
configs/       base.yaml, geometry/*.yaml, exp/*.yaml
weights/       predictor_v3.npz (learned arm, pooled over N = 25..200)
```

## Arms
`real` (stale + noisy), `noise_only` (noise, no delay), `fresh` (exact positions), `cv`, `cvls`, `smith`,
`learned`, and `split:<MFG arm>/<CBF arm>` (different estimate per layer).

## Run
```bash
python -m venv .venv && . .venv/bin/activate && pip install -e . && pip install "jax[cuda12]"
python -m sim.sweep configs/exp/example.yaml --list
python -m sim.sweep configs/exp/example.yaml            # restartable: finished seeds are skipped
python -m analysis.report results/example             # -> results/example/report/*.csv + table on stdout
pytest
```
## Analysis
`python -m analysis.report results/<experiment> [...]` reads every cell's `metrics_seed*.json`, `config.yaml` and
`provenance.json` and writes to `results/<experiment>/report/`:
- `per_seed.csv` — one row per (cell, seed): arm, N, t_slot, T_frame, config keys that vary across cells, every scalar
  metric, Q of the seed, provenance.
- `summary.csv` — one row per cell: mean, standard error and count of every numeric field over seeds; Q (DEC-19);
  `provenance_consistent` (same commit, GPU and `m_star` hash in every seed).
- `paired.csv` / `paired_seeds.csv` — arm A − arm B on common seeds, same N, T_frame and config variant; only seeds
  run on the same host and commit are paired (pairs without provenance are kept, with a warning).
- `across_N.csv` — the same arm and variant at different N, side by side (unpaired).

Q (DEC-19) = 0.8 N / (t90 − t10), from `t_first_90pct` and `t_first_10pct` of each seed; "-" unless every seed of
the cell reached 90 %. For runs written before `t_first_10pct` existed, `--t10-from-traj` takes t10 from the arrived
fraction saved in `traj_seed*.npz` (same function, checked against the stored t90). No other metrics, thresholds or
fits are computed.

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
- `t_first_10pct`, `t_first_90pct` — first time at which 10 % / 90 % of the agents are inside the goal radius
- in-run CBF / separation statistics, precision, t_slot, noise, cache key
- `provenance`: commit, dirty flag, branch, host, GPU, Python / jax / jaxlib / jaxopt / numpy versions, CUDA version,
  MFG cache file, sha256 of the `m_star` used, solver-code hash (current and stored with the cache),
  `allow_dirty`, `allow_stale_cache`, command line. The same block is in the cell's `provenance.json`; a later
  invocation with a different block writes `provenance_2.json`, … instead of overwriting.
