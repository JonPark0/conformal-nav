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

Queries: 90 total, 90 solved by all methods (robot radius 0.15 m, res 0.05 m)

| method | success | length / straight | min clear [m] | mean clear [m] | max kappa [1/m] | RMS kappa [1/m] | turning [rad] | time [s] |
|---|---|---|---|---|---|---|---|---|
| astar | 100% | 1.082 | 0.180 | 0.694 | 15.3 | 3.32 | 7.63 | 0.009 |
| astar_smooth | 100% | 1.069 | 0.180 | 0.695 | 5.8 | 1.31 | 4.57 | 0.011 |
| navfn_smooth | 100% | 1.156 | 0.450 | 0.969 | 5.8 | 1.34 | 5.01 | 0.049 |
| theta_star | 100% | 1.020 | 0.180 | 0.730 | 6.2 | 0.73 | 0.59 | 0.087 |
| grid | 100% | 1.057 | 0.316 | 0.773 | 2.6 | 0.61 | 3.25 | 0.789 |
| panel_enum | 100% | 1.059 | 0.335 | 0.792 | 1.9 | 0.56 | 2.97 | 0.233 |
| panel | 100% | 1.053 | 0.343 | 0.812 | 1.9 | 0.58 | 2.78 | 0.238 |
| panel_short | 100% | 1.035 | 0.269 | 0.753 | 4.6 | 0.59 | 0.90 | 0.297 |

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

| map type | method | success | length / straight | min clear [m] | max kappa [1/m] | time [s] |
|---|---|---|---|---|---|---|
| office (10) | astar | 100% | 1.073 | 0.190 | 14.4 | 0.005 |
| office (10) | astar_smooth | 100% | 1.064 | 0.190 | 5.5 | 0.006 |
| office (10) | navfn_smooth | 100% | 1.169 | 0.536 | 5.7 | 0.043 |
| office (10) | theta_star | 100% | 1.011 | 0.180 | 5.2 | 0.041 |
| office (10) | grid | 100% | 1.035 | 0.346 | 2.0 | 0.361 |
| office (10) | panel_enum | 100% | 1.040 | 0.355 | 1.9 | 0.165 |
| office (10) | panel | 100% | 1.042 | 0.395 | 1.8 | 0.199 |
| office (10) | panel_short | 100% | 1.020 | 0.269 | 3.7 | 0.270 |
| rand (50) | astar | 100% | 1.078 | 0.275 | 14.8 | 0.006 |
| rand (50) | astar_smooth | 100% | 1.065 | 0.271 | 5.6 | 0.007 |
| rand (50) | navfn_smooth | 100% | 1.075 | 0.557 | 5.8 | 0.035 |
| rand (50) | theta_star | 100% | 1.000 | 0.180 | 0.2 | 0.042 |
| rand (50) | grid | 100% | 1.016 | 0.402 | 2.0 | 0.975 |
| rand (50) | panel_enum | 100% | 1.011 | 0.429 | 1.1 | 0.184 |
| rand (50) | panel | 100% | 1.014 | 0.402 | 1.2 | 0.201 |
| rand (50) | panel_short | 100% | 1.001 | 0.323 | 0.4 | 0.250 |
| corridor (10) | astar | 100% | 1.293 | 0.180 | 15.6 | 0.028 |
| corridor (10) | astar_smooth | 100% | 1.261 | 0.158 | 7.3 | 0.029 |
| corridor (10) | navfn_smooth | 100% | 1.393 | 0.269 | 5.6 | 0.077 |
| corridor (10) | theta_star | 100% | 1.219 | 0.169 | 13.7 | 0.341 |
| corridor (10) | grid | 100% | 1.443 | 0.237 | 5.6 | 0.196 |
| corridor (10) | panel_enum | 100% | 1.454 | 0.206 | 3.4 | 0.199 |
| corridor (10) | panel | 100% | 1.359 | 0.250 | 2.3 | 0.399 |
| corridor (10) | panel_short | 100% | 1.263 | 0.262 | 8.3 | 0.462 |
| maze (20) | astar | 100% | 1.752 | 0.180 | 23.2 | 0.052 |
| maze (20) | astar_smooth | 100% | 1.716 | 0.158 | 8.3 | 0.054 |
| maze (20) | navfn_smooth | 100% | 1.939 | 0.354 | 6.0 | 0.094 |
| maze (20) | theta_star | 100% | 1.670 | 0.158 | 17.1 | 0.614 |
| maze (20) | grid | 100% | 1.956 | 0.224 | 7.5 | 2.031 |
| maze (20) | panel_enum | 100% | 1.893 | 0.283 | 3.4 | 1.178 |
| maze (20) | panel | 100% | 1.886 | 0.283 | 3.4 | 1.136 |
| maze (20) | panel_short | 100% | 1.776 | 0.269 | 6.7 | 1.110 |

![boxplots](img/bench_boxplots.png)

| office | corridor | maze |
|---|---|---|
| ![](img/bench_example_office.png) | ![](img/bench_example_corridor.png) | ![](img/bench_example_maze.png) |

## Reading the numbers

The absolute times in this run are 1.3-1.5x higher than earlier runs on the same machine
(the A* baselines too), so compare times within this table only.

- Speed: `panel` is 3.3x faster than `grid` overall (0.24 s vs 0.79 s median).
  It is still 3-30x slower than the Python grid baselines.
- Homotopy class: the hybrid (`panel`) and the enumeration (`panel_enum`) take the same median
  time on these maps, which have few holes near A-B. The hybrid finds shorter corridor paths
  (1.359 vs 1.454 x straight), because its coarse A* also sees holes away from the A-B line.
  With many obstacles near the line the enumeration grows as 2^k and the hybrid does not
  ([homotopy.md](homotopy.md)).
- Length: 5.3% over the straight-line distance overall, shorter than every 8-connected A*
  variant, and about 3% longer than Theta* on the median query.
- Clearance: 1.4-1.6x the A* / Theta* clearance, without any cost tuning.
  The NavFn-like inflation cost keeps more distance but is 4% longer.
- Smoothness: lowest max curvature of all methods (1.9 1/m overall, 3.4 1/m in mazes,
  vs 8-23 1/m for the A* family). Theta* has lower total turning (straight segments), but its
  corners are true discontinuities.
- Tightening (`panel_short`): the streamline fixes the homotopy class (which side of every
  obstacle); the path is then pulled taut with clearance >= 0.2 m, or less in narrower passages
  (see `docs/shorten.md`). Corridor and maze paths come to 1.26 and 1.78 x straight
  (Theta*: 1.22 and 1.67). Overall this is 1.0% longer than Theta* on the median query, with
  1.6x Theta*'s clearance.

## Caveats

- Pure-Python comparison; absolute times do not transfer to C++ Nav2 planners.
- Curvature metrics are sampled at 5 cm; corner curvature of polylines scales with 1/ds.
