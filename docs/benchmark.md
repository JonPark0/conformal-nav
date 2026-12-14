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
- `panel`: this project, line-frame panel solver (`conformal_nav.panel`, 1-D arrays, no grid);
  homotopy class from a coarse grid A* (hybrid, [homotopy.md](homotopy.md))
- `panel_enum`: `panel` with the earlier 2^k circulation-sign enumeration
- `panel_short`: `panel` + tightening in the streamline's homotopy class with clearance 0.2 m
  (`conformal_nav.shorten`, `PanelPlanner(shorten=0.2)`)

## Results

Lengths are relative to the **optimal** path: the Euclidean shortest path on the inflated
map (visibility graph, `conformal_nav.reference`; see [scenarios.md](scenarios.md)), not the
straight line. Fixed-property scenarios with the same yardstick, and the MovingAI room maps:
[scenarios.md](scenarios.md).

Queries: 90 total, 90 solved by all methods (robot radius 0.15 m, res 0.05 m)

| method | success | length / optimal | min clear [m] | mean clear [m] | max kappa [1/m] | RMS kappa [1/m] | turning [rad] | time [s] |
|---|---|---|---|---|---|---|---|---|
| astar | 100% | 1.064 | 0.180 | 0.694 | 15.3 | 3.32 | 7.63 | 0.010 |
| astar_smooth | 100% | 1.046 | 0.180 | 0.695 | 5.8 | 1.31 | 4.57 | 0.011 |
| navfn_smooth | 100% | 1.114 | 0.450 | 0.969 | 5.8 | 1.34 | 5.01 | 0.055 |
| theta_star | 100% | 1.003 | 0.180 | 0.730 | 6.2 | 0.73 | 0.59 | 0.090 |
| grid | 100% | 1.034 | 0.316 | 0.773 | 2.6 | 0.61 | 3.25 | 0.796 |
| panel_enum | 100% | 1.036 | 0.335 | 0.792 | 1.9 | 0.56 | 2.97 | 0.224 |
| panel | 100% | 1.035 | 0.343 | 0.812 | 1.9 | 0.58 | 2.78 | 0.236 |
| panel_short | 100% | 1.013 | 0.269 | 0.753 | 4.6 | 0.59 | 0.90 | 0.294 |

Values are medians over queries solved by all methods.

Paired (per query) panel_short vs others, median ratio panel_short/other:

| other | length | min clear | RMS kappa | panel_short shorter in |
|---|---|---|---|---|
| astar | 0.969 | 1.49 | 0.16 | 77% |
| astar_smooth | 0.981 | 1.49 | 0.47 | 66% |
| navfn_smooth | 0.921 | 0.75 | 0.45 | 100% |
| theta_star | 1.010 | 1.57 | 0.90 | 0% |
| grid | 0.982 | 1.00 | 0.73 | 97% |
| panel_enum | 0.980 | 0.95 | 0.91 | 99% |
| panel | 0.982 | 0.97 | 0.89 | 100% |

Per map type (success over all queries; medians over queries solved by all):

| map type | method | success | length / optimal | min clear [m] | max kappa [1/m] | time [s] |
|---|---|---|---|---|---|---|
| office (10) | astar | 100% | 1.041 | 0.190 | 14.4 | 0.005 |
| office (10) | astar_smooth | 100% | 1.032 | 0.190 | 5.5 | 0.006 |
| office (10) | navfn_smooth | 100% | 1.120 | 0.536 | 5.7 | 0.044 |
| office (10) | theta_star | 100% | 1.002 | 0.180 | 5.2 | 0.040 |
| office (10) | grid | 100% | 1.027 | 0.346 | 2.0 | 0.366 |
| office (10) | panel_enum | 100% | 1.031 | 0.355 | 1.9 | 0.177 |
| office (10) | panel | 100% | 1.029 | 0.395 | 1.8 | 0.197 |
| office (10) | panel_short | 100% | 1.011 | 0.269 | 3.7 | 0.253 |
| rand (50) | astar | 100% | 1.063 | 0.275 | 14.8 | 0.006 |
| rand (50) | astar_smooth | 100% | 1.048 | 0.271 | 5.6 | 0.007 |
| rand (50) | navfn_smooth | 100% | 1.075 | 0.557 | 5.8 | 0.035 |
| rand (50) | theta_star | 100% | 1.000 | 0.180 | 0.2 | 0.040 |
| rand (50) | grid | 100% | 1.015 | 0.402 | 2.0 | 1.056 |
| rand (50) | panel_enum | 100% | 1.011 | 0.429 | 1.1 | 0.181 |
| rand (50) | panel | 100% | 1.014 | 0.402 | 1.2 | 0.210 |
| rand (50) | panel_short | 100% | 1.001 | 0.323 | 0.4 | 0.247 |
| corridor (10) | astar | 100% | 1.062 | 0.180 | 15.6 | 0.036 |
| corridor (10) | astar_smooth | 100% | 1.043 | 0.158 | 7.3 | 0.035 |
| corridor (10) | navfn_smooth | 100% | 1.150 | 0.269 | 5.6 | 0.092 |
| corridor (10) | theta_star | 100% | 1.011 | 0.169 | 13.7 | 0.356 |
| corridor (10) | grid | 100% | 1.115 | 0.237 | 5.6 | 0.221 |
| corridor (10) | panel_enum | 100% | 1.115 | 0.206 | 3.4 | 0.202 |
| corridor (10) | panel | 100% | 1.102 | 0.250 | 2.3 | 0.392 |
| corridor (10) | panel_short | 100% | 1.046 | 0.262 | 8.3 | 0.448 |
| maze (20) | astar | 100% | 1.073 | 0.180 | 23.2 | 0.054 |
| maze (20) | astar_smooth | 100% | 1.044 | 0.158 | 8.3 | 0.057 |
| maze (20) | navfn_smooth | 100% | 1.192 | 0.354 | 6.0 | 0.096 |
| maze (20) | theta_star | 100% | 1.024 | 0.158 | 17.1 | 0.666 |
| maze (20) | grid | 100% | 1.164 | 0.224 | 7.5 | 2.011 |
| maze (20) | panel_enum | 100% | 1.168 | 0.283 | 3.4 | 1.144 |
| maze (20) | panel | 100% | 1.157 | 0.283 | 3.4 | 1.067 |
| maze (20) | panel_short | 100% | 1.089 | 0.269 | 6.7 | 1.196 |


![boxplots](img/bench_boxplots.png)

| office | corridor | maze |
|---|---|---|
| ![](img/bench_example_office.png) | ![](img/bench_example_corridor.png) | ![](img/bench_example_maze.png) |

## Reading the numbers

- Speed: `panel` is 3.4x faster than `grid` overall (0.24 s vs 0.80 s median), and still
  3-30x slower than the Python grid baselines.
- Homotopy class: the hybrid (`panel`) and the enumeration (`panel_enum`) take the same median
  time on these maps, which have few holes near A-B; the hybrid finds shorter corridor paths
  (1.102 vs 1.115 x optimal). With many obstacles near the line the enumeration grows as 2^k
  and the hybrid does not ([homotopy.md](homotopy.md)).
- Length: 3.5% over optimal overall (1.4% in the random maps, 10-16% in corridors and mazes,
  where the streamline keeps to the middle), shorter than A* and NavFn-like, longer than
  Theta* (0.3% over optimal).
- Clearance: 1.9x the A* / Theta* clearance (0.34 vs 0.18 m), without any cost tuning.
  The NavFn-like inflation cost keeps more distance (0.45 m) but is 11% over optimal.
- Smoothness: lowest max curvature of all methods (1.9 1/m overall, 3.4 1/m in mazes,
  vs 6-23 1/m for the A* family). Theta* has lower total turning (straight segments), but its
  corners are true discontinuities.
- Tightening (`panel_short`): the streamline fixes the homotopy class (which side of every
  obstacle); the path is then pulled taut with clearance >= 0.2 m, or less in narrower passages
  ([shorten.md](shorten.md)): 1.3% over optimal overall, 4.6% in corridors, 8.9% in mazes,
  with 1.5x Theta*'s clearance.

## Caveats

- Pure-Python comparison; absolute times do not transfer to C++ Nav2 planners.
- Curvature metrics are sampled at 5 cm; corner curvature of polylines scales with 1/ds.
