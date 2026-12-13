# Benchmark: conformal vs grid baselines

Command: `python3 -m examples.benchmark --maps 5 --queries 15 --seed 0`
Maps: office demo map + 5 random maps (240x160 cells, 0.05 m), robot radius 0.15 m,
15 random start/goal pairs per map (>= 4 m apart). All methods in pure Python.

## Methods

- `astar`: 8-connected A*, no corner cutting
- `astar_smooth`: A* + Nav2 simple-smoother-style gradient smoothing
- `navfn_smooth`: A* with inflation cost `1 + 3 exp(-4 d)` (NavFn-like) + smoothing
- `theta_star`: Theta* any-angle path, near-Euclidean-shortest reference
- `conformal`: this project, `Planner.plan()` with homotopy enumeration + Gamma refinement

## Results

Queries: 90 total, 90 solved by all methods (robot radius 0.15 m, res 0.05 m)

| method | success | length / straight | min clear [m] | mean clear [m] | max kappa [1/m] | RMS kappa [1/m] | turning [rad] | time [s] |
|---|---|---|---|---|---|---|---|---|
| astar | 100% | 1.072 | 0.200 | 0.880 | 15.2 | 3.08 | 6.28 | 0.005 |
| astar_smooth | 100% | 1.055 | 0.203 | 0.884 | 5.5 | 1.27 | 3.91 | 0.006 |
| navfn_smooth | 100% | 1.106 | 0.600 | 1.129 | 5.8 | 1.22 | 3.90 | 0.030 |
| theta_star | 100% | 1.007 | 0.180 | 0.856 | 4.4 | 0.35 | 0.28 | 0.039 |
| conformal | 100% | 1.031 | 0.361 | 0.924 | 2.2 | 0.53 | 2.56 | 0.643 |

Values are medians over queries solved by all methods.

Paired (per query) conformal vs baseline, median ratio conformal/baseline:

| baseline | length | min clear | RMS kappa | conformal shorter in |
|---|---|---|---|---|
| astar | 0.977 | 1.41 | 0.18 | 76% |
| astar_smooth | 0.987 | 1.43 | 0.42 | 64% |
| navfn_smooth | 0.945 | 0.63 | 0.46 | 98% |
| theta_star | 1.021 | 1.60 | 1.49 | 0% |

![boxplots](img/bench_boxplots.png)
![example](img/bench_example.png)

## Reading the numbers

- Length: 3.1% over straight-line distance. Shorter than every grid baseline
  (8-connected A* is not Euclidean-shortest) but 2.1% longer than Theta* on the median query.
- Clearance: min clearance 1.4-1.6x the A* / Theta* paths without any cost tuning;
  NavFn-like inflation cost gives more clearance (0.60 m) but at +10.6% length.
  Conformal sits between the "shortest" and "safe" extremes.
- Smoothness: lowest max curvature (2.2 1/m) of all methods, i.e. no corners.
  Theta* has lower RMS / total turning because it is mostly straight segments,
  but its corners are true discontinuities (max kappa is only bounded by the 5 cm sampling).
- Time: 0.64 s median, 15-100x slower than the baselines. Most of it is tracing many
  homotopy candidates in Python; map precompute (theta fields) is ~0.15-0.2 s and done once per map.

## Caveats

- Pure-Python comparison; absolute times do not transfer to C++ Nav2 planners.
- Curvature metrics are sampled at 5 cm; corner curvature of polylines scales with 1/ds.
- Random maps are sparse (6-9 obstacles); narrow-corridor / maze maps not yet tested.
