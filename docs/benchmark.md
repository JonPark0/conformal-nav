# Benchmark: conformal planners vs grid baselines

Command: `python3 -m examples.benchmark --maps 5 --queries 10 --mazes 2 --seed 0`
Maps (240x160 cells, 0.05 m, robot radius 0.15 m), 10 random start/goal pairs (>= 4 m apart) each:
office demo, 5 random maps, a hallway with offices and doors (`corridor`), 2 mazes with
1 m cells and some loops (`maze`). All methods in pure Python.

## Methods

- `astar`: 8-connected A*, no corner cutting
- `astar_smooth`: A* + Nav2 simple-smoother-style gradient smoothing
- `navfn_smooth`: A* with inflation cost `1 + 3 exp(-4 d)` (NavFn-like) + smoothing
- `theta_star`: Theta* any-angle path, near-Euclidean-shortest reference
- `grid`: this project, grid Laplace solver (`conformal_nav.grid`)
- `panel`: this project, line-frame panel solver (`conformal_nav.panel`, 1-D arrays, no grid)

## Results

Queries: 90 total, 90 solved by all methods (robot radius 0.15 m, res 0.05 m)

| method | success | length / straight | min clear [m] | mean clear [m] | max kappa [1/m] | RMS kappa [1/m] | turning [rad] | time [s] |
|---|---|---|---|---|---|---|---|---|
| astar | 100% | 1.082 | 0.180 | 0.694 | 15.3 | 3.32 | 7.63 | 0.006 |
| astar_smooth | 100% | 1.069 | 0.180 | 0.695 | 5.8 | 1.31 | 4.57 | 0.007 |
| navfn_smooth | 100% | 1.156 | 0.450 | 0.969 | 5.8 | 1.34 | 5.01 | 0.033 |
| theta_star | 100% | 1.020 | 0.180 | 0.730 | 6.2 | 0.73 | 0.59 | 0.057 |
| grid | 100% | 1.057 | 0.316 | 0.773 | 2.6 | 0.61 | 3.25 | 0.556 |
| panel | 100% | 1.056 | 0.335 | 0.795 | 2.0 | 0.59 | 2.95 | 0.174 |

Values are medians over queries solved by all methods.

Paired (per query) panel vs others, median ratio panel/other:

| other | length | min clear | RMS kappa | panel shorter in |
|---|---|---|---|---|
| astar | 0.983 | 1.39 | 0.20 | 56% |
| astar_smooth | 0.998 | 1.58 | 0.48 | 52% |
| navfn_smooth | 0.960 | 0.78 | 0.45 | 98% |
| theta_star | 1.031 | 1.58 | 0.98 | 0% |
| grid | 1.000 | 1.00 | 0.86 | 51% |

Per map type (success over all queries; medians over queries solved by all):

| map type | method | success | length / straight | min clear [m] | max kappa [1/m] | time [s] |
|---|---|---|---|---|---|---|
| office (10) | astar | 100% | 1.073 | 0.190 | 14.4 | 0.003 |
| office (10) | astar_smooth | 100% | 1.064 | 0.190 | 5.5 | 0.004 |
| office (10) | navfn_smooth | 100% | 1.169 | 0.536 | 5.7 | 0.029 |
| office (10) | theta_star | 100% | 1.011 | 0.180 | 5.2 | 0.027 |
| office (10) | grid | 100% | 1.035 | 0.346 | 2.0 | 0.261 |
| office (10) | panel | 100% | 1.039 | 0.368 | 1.9 | 0.127 |
| rand (50) | astar | 100% | 1.078 | 0.275 | 14.8 | 0.004 |
| rand (50) | astar_smooth | 100% | 1.065 | 0.271 | 5.6 | 0.005 |
| rand (50) | navfn_smooth | 100% | 1.075 | 0.557 | 5.8 | 0.023 |
| rand (50) | theta_star | 100% | 1.000 | 0.180 | 0.2 | 0.027 |
| rand (50) | grid | 100% | 1.016 | 0.402 | 2.0 | 0.719 |
| rand (50) | panel | 100% | 1.011 | 0.429 | 1.1 | 0.141 |
| corridor (10) | astar | 100% | 1.293 | 0.180 | 15.6 | 0.019 |
| corridor (10) | astar_smooth | 100% | 1.261 | 0.158 | 7.3 | 0.020 |
| corridor (10) | navfn_smooth | 100% | 1.393 | 0.269 | 5.6 | 0.053 |
| corridor (10) | theta_star | 100% | 1.219 | 0.169 | 13.7 | 0.224 |
| corridor (10) | grid | 100% | 1.443 | 0.237 | 5.6 | 0.152 |
| corridor (10) | panel | 100% | 1.454 | 0.206 | 3.4 | 0.199 |
| maze (20) | astar | 100% | 1.752 | 0.180 | 23.2 | 0.035 |
| maze (20) | astar_smooth | 100% | 1.716 | 0.158 | 8.3 | 0.036 |
| maze (20) | navfn_smooth | 100% | 1.939 | 0.354 | 6.0 | 0.062 |
| maze (20) | theta_star | 100% | 1.670 | 0.158 | 17.1 | 0.405 |
| maze (20) | grid | 100% | 1.956 | 0.224 | 7.5 | 1.311 |
| maze (20) | panel | 100% | 1.893 | 0.283 | 3.4 | 0.910 |

![boxplots](img/bench_boxplots.png)

| office | corridor | maze |
|---|---|---|
| ![](img/bench_example_office.png) | ![](img/bench_example_corridor.png) | ![](img/bench_example_maze.png) |

## Reading the numbers

- Speed: `panel` is 3.2x faster than `grid` overall (0.17 s vs 0.56 s median), 5x on open maps.
  Still 3-30x slower than the Python grid baselines.
- Length: 5.6% over straight-line distance overall, same as `grid`, shorter than every
  8-connected A* variant, 3.1% longer than Theta* on the median query.
- Clearance: 1.4-1.6x the A* / Theta* clearance without any cost tuning.
  NavFn-like inflation cost keeps more distance but is 4% longer.
- Smoothness: lowest max curvature of all methods (2.0 1/m overall, 3.4 1/m in mazes
  vs 8-23 1/m for the A* family). Theta* has lower total turning (straight segments)
  but its corners are true discontinuities.
- Narrow spaces: success is 100% in corridors and mazes, but paths are 13-19% longer than
  Theta*: a harmonic streamline stays near the middle of a corridor and takes wide turns.
  Corridors/mazes are where this family loses most against shortest-path planners.

## Caveats

- Pure-Python comparison; absolute times do not transfer to C++ Nav2 planners.
- Curvature metrics are sampled at 5 cm; corner curvature of polylines scales with 1/ds.
