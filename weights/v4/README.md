# Single-gate predictor v4

Trained for 78 epochs. Epoch 58 (one-based) had the selected validation loss of 0.00350691 in normalized units.

## Held-out position errors

Each entry is the arithmetic mean of the nine cell MSEs in square metres. Smaller is better. Window sampling favours close neighbours. Open-loop evaluation uses all ordered non-self pairs at 400 sampled steps per test trajectory.

| Evaluation | Model | All pairs | Distance < 1 m | Distance < 2 m |
|---|---|---:|---:|---:|
| test_windows | stale | 0.0550946 | 0.0287079 | 0.0326438 |
| test_windows | v3 | 0.0416225 | 0.0174055 | 0.0202639 |
| test_windows | v4 | 0.0252151 | 0.0131977 | 0.0156492 |
| open_loop | real | 0.0741334 | 0.0269001 | 0.0311570 |
| open_loop | cv | 0.1521744 | 0.0542900 | 0.0634245 |
| open_loop | noise_only | 0.0432884 | 0.0109525 | 0.0125154 |
| open_loop | v3 | 0.0620204 | 0.0169175 | 0.0196020 |
| open_loop | v4 | 0.0345257 | 0.0124567 | 0.0148234 |

## Open-loop results per cell

| Cell | v3 all | v4 all | v3 < 1 m | v4 < 1 m |
|---|---:|---:|---:|---:|
| N025_real_ts1.00ms | 0.0338621 | 0.0095115 | 0.0080747 | 0.0027037 |
| N025_real_ts2.00ms | 0.0274563 | 0.0100070 | 0.0078545 | 0.0027943 |
| N025_real_ts4.00ms | 0.0225371 | 0.0106372 | 0.0075612 | 0.0030623 |
| N050_real_ts1.00ms | 0.0463962 | 0.0145436 | 0.0076368 | 0.0030043 |
| N050_real_ts2.00ms | 0.0376568 | 0.0155704 | 0.0073178 | 0.0033819 |
| N050_real_ts4.00ms | 0.0408994 | 0.0191159 | 0.0083989 | 0.0042979 |
| N100_real_ts1.00ms | 0.0811814 | 0.0259237 | 0.0075036 | 0.0041161 |
| N100_real_ts2.00ms | 0.0761938 | 0.0345145 | 0.0119997 | 0.0085482 |
| N100_real_ts4.00ms | 0.1920007 | 0.1709077 | 0.0859102 | 0.0802015 |

These are open-loop errors on recorded single-gate trajectories. They do not measure collision rates or transfer to other geometries.

SHA-256 of the exported weights is `578c8cd57e71208db6658c5c4ca479ada2fc718673053bcbf11761e030513a98`.
