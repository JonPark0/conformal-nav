# Scenario ladder and external benchmark

The random benchmark ([benchmark.md](benchmark.md)) mixes many effects in every map. Here
each map isolates **one** property, with a fixed start / goal, and every path is measured
against the **optimal** path instead of the straight line.

```
python3 -m examples.scenarios      # -> out/scenarios/*.png, summary.md
python3 -m examples.movingai       # -> out/movingai/summary.md, examples.png (downloads the maps)
```

## Yardstick

- **optimal**: Euclidean shortest path on the inflated map (robot radius 0.15 m): visibility
  graph over the convex corners of the free-space boundary (polygons simplified to half a cell)
  + Dijkstra (`conformal_nav.reference.VisibilityGraph`). No path is shorter (up to half a
  cell). It touches the inflated obstacles, so its clearance is the robot radius at best.
- **APF**: the classic artificial potential field (attractive + repulsive, gradient descent;
  Khatib 1986), the method a harmonic field is meant to improve on
  (`conformal_nav.reference.apf`).
- Grid baselines as in the benchmark: Theta*, A* + smoother (Nav2 simple smoother style),
  NavFn-like A* (inflation cost) + smoother.
- Metrics: length / optimal; minimum clearance to the raw obstacles; maximum curvature;
  travel time under the same speed limits for every path (v_max 1 m/s, see
  [speed-focus.md](speed-focus.md)); planning time (Python).

## Scenarios

| id | map | property |
|---|---|---|
| S0 | empty room | free space gives the straight line A-B exactly |
| S1 | one disk on the A-B line | Gamma sign = side (both classes), mirror symmetry |
| S2 | U-trap open toward A | the harmonic field has no local minimum; APF gets stuck |
| S3 | wall with a 0.4 m gap and a 1.6 m opening | length vs clearance vs travel time |
| S4 | 12 pillars along the line | homotopy class without 2^k enumeration |
| S5 | hallway, offices, 0.9 m doors | realistic indoor layout |
| S6 | maze (1 m cells) | many turns, narrow corridors |

S7 (moving obstacles) is the live replanning demo ([live.md](live.md)).

![ladder](img/scenarios_ladder.png)

## Results

| scenario | method | ok | length / optimal | min clear [m] | max kappa [1/m] | travel [s] | plan [s] |
|---|---|---|---|---|---|---|---|
| S0 | optimal (visibility graph) | yes | 1.000 | 0.90 | - | - | 0.00 |
| S0 | Theta* | yes | 1.000 | 0.90 | 0.0 | 11.6 | 0.05 |
| S0 | A* + smoother | yes | 1.000 | 0.90 | 4.0 | 11.6 | 0.01 |
| S0 | NavFn-like + smoother | yes | 1.000 | 0.90 | 4.0 | 11.6 | 0.01 |
| S0 | potential field (APF) | yes | 1.000 | 0.90 | 0.0 | 11.6 | 0.01 |
| S0 | conformal (streamline) | yes | 1.000 | 0.90 | 0.0 | 11.6 | 0.10 |
| S0 | conformal + tighten 0.2 m | yes | 1.000 | 0.90 | 0.0 | 11.6 | 0.07 |
| S0 | conformal, time cost | yes | 1.000 | 0.90 | 0.0 | 11.6 | 0.07 |
| S1 | optimal (visibility graph) | yes | 1.000 | 0.15 | - | - | 0.00 |
| S1 | Theta* | yes | 1.002 | 0.16 | 6.2 | 32.9 | 0.34 |
| S1 | A* + smoother | yes | 1.058 | 0.16 | 4.6 | 44.4 | 0.04 |
| S1 | NavFn-like + smoother | yes | 1.123 | 0.90 | 4.5 | 14.8 | 0.13 |
| S1 | potential field (APF) | no | - | - | - | - | 0.01 |
| S1 | conformal (streamline) | yes | 1.027 | 0.49 | 0.7 | 13.3 | 0.20 |
| S1 | conformal + tighten 0.2 m | yes | 1.008 | 0.29 | 2.6 | 15.1 | 0.26 |
| S1 | conformal, time cost | yes | 1.045 | 0.82 | 0.4 | 12.3 | 0.26 |
| S2 | optimal (visibility graph) | yes | 1.000 | 0.14 | - | - | 0.00 |
| S2 | Theta* | yes | 1.004 | 0.16 | 6.9 | 67.4 | 0.83 |
| S2 | A* + smoother | yes | 1.061 | 0.18 | 5.9 | 67.0 | 0.07 |
| S2 | NavFn-like + smoother | yes | 1.120 | 0.90 | 4.2 | 14.2 | 0.16 |
| S2 | potential field (APF) | no | - | - | - | - | 0.01 |
| S2 | conformal (streamline) | yes | 1.051 | 0.46 | 1.1 | 14.6 | 0.22 |
| S2 | conformal + tighten 0.2 m | yes | 1.013 | 0.27 | 5.5 | 18.4 | 0.33 |
| S2 | conformal, time cost | yes | 1.072 | 0.79 | 0.6 | 13.3 | 0.31 |
| S3 | optimal (visibility graph) | yes | 1.000 | 0.20 | - | - | 0.00 |
| S3 | Theta* | yes | 1.000 | 0.20 | 0.0 | 18.1 | 0.03 |
| S3 | A* + smoother | yes | 1.000 | 0.20 | 4.0 | 18.5 | 0.00 |
| S3 | NavFn-like + smoother | yes | 1.000 | 0.20 | 4.0 | 18.5 | 0.09 |
| S3 | potential field (APF) | no | - | - | - | - | 0.01 |
| S3 | conformal (streamline) | yes | 1.156 | 0.41 | 1.6 | 14.1 | 0.15 |
| S3 | conformal + tighten 0.2 m | yes | 1.138 | 0.29 | 4.1 | 14.9 | 0.20 |
| S3 | conformal, time cost | yes | 1.189 | 0.70 | 0.8 | 13.6 | 0.27 |
| S4 | optimal (visibility graph) | yes | 1.000 | 0.15 | - | - | 0.00 |
| S4 | Theta* | yes | 1.004 | 0.18 | 3.8 | 61.8 | 0.31 |
| S4 | A* + smoother | yes | 1.017 | 0.16 | 5.8 | 94.4 | 0.02 |
| S4 | NavFn-like + smoother | yes | 1.110 | 0.55 | 5.1 | 16.8 | 0.19 |
| S4 | potential field (APF) | yes | 1.132 | 0.55 | 21.8 | 20.5 | 0.01 |
| S4 | conformal (streamline) | yes | 1.063 | 0.27 | 2.1 | 22.7 | 1.61 |
| S4 | conformal + tighten 0.2 m | yes | 1.027 | 0.27 | 5.0 | 23.9 | 1.58 |
| S4 | conformal, time cost | yes | 1.140 | 0.36 | 4.6 | 17.6 | 1.78 |
| S5 | optimal (visibility graph) | yes | 1.000 | 0.11 | - | - | 0.00 |
| S5 | Theta* | yes | 1.009 | 0.16 | 11.1 | 92.3 | 0.86 |
| S5 | A* + smoother | yes | 1.045 | 0.16 | 7.2 | 92.9 | 0.07 |
| S5 | NavFn-like + smoother | yes | 1.117 | 0.27 | 5.8 | 21.4 | 0.17 |
| S5 | potential field (APF) | no | - | - | - | - | 0.01 |
| S5 | conformal (streamline) | yes | 1.095 | 0.21 | 2.2 | 23.0 | 1.62 |
| S5 | conformal + tighten 0.2 m | yes | 1.033 | 0.27 | 8.1 | 24.8 | 1.73 |
| S5 | conformal, time cost | yes | 1.097 | 0.27 | 2.7 | 21.3 | 0.76 |
| S6 | optimal (visibility graph) | yes | 1.000 | 0.11 | - | - | 0.00 |
| S6 | Theta* | yes | 1.024 | 0.16 | 19.3 | 382.5 | 1.32 |
| S6 | A* + smoother | yes | 1.042 | 0.16 | 8.5 | 453.2 | 0.17 |
| S6 | NavFn-like + smoother | yes | 1.189 | 0.32 | 6.0 | 73.5 | 0.18 |
| S6 | potential field (APF) | no | - | - | - | - | 0.01 |
| S6 | conformal (streamline) | yes | 1.163 | 0.25 | 3.8 | 76.8 | 5.69 |
| S6 | conformal + tighten 0.2 m | yes | 1.086 | 0.27 | 7.0 | 88.5 | 5.67 |
| S6 | conformal, time cost | yes | 1.164 | 0.32 | 2.9 | 72.6 | 6.43 |

- S1: Gamma = -0.33 and +0.33 pass on opposite sides; mirror asymmetry max 5.6 mm (the map is symmetric up to its 5 cm cells)
- S4: homotopy mode 'hybrid', 66 candidates traced (2^12 = 4096 sign patterns)

## Reading the results

- **S0**: every method gives the straight line; the streamline is the line exactly.
- **S1**: the two circulation signs give the two homotopy classes, mirror images of each
  other (up to the 5 cm cells). APF stops in front of the disk (the attractive and repulsive
  forces cancel on the symmetry axis).
- **S2**: APF descends into the U and stays there. The streamline has no such trap: a
  harmonic function has no interior minimum. It goes round the U 5% longer than optimal, at
  3x the optimal path's clearance.
- **S3**: the grid planners take the 0.4 m gap (0.1 m wide after inflation): shortest, but
  the robot has to crawl through it (18 s). The streamline does not thread a gap this
  narrow (about two panels wide); it goes over the wall, 16% longer and 4-5 s faster. With
  the time cost it chooses the wider arc. This is the length vs time trade-off made
  explicit, and also a limit: gaps narrower than ~2 panel lengths are not used.
- **S4**: the homotopy class comes from a coarse grid path; 66 candidates traced instead of
  2^12 = 4096 sign patterns.
- **S5, S6**: the streamline keeps to the middle of corridors and doors (clearance 0.21-0.25 m
  vs 0.16 m for Theta*), with 2-5x lower maximum curvature, at 10-16% more length; tightening
  brings that to 3-9%. Travel time: grid paths that graze walls are slow under the clearance
  speed limit; the streamline is close to NavFn's (which also keeps away from walls) and the
  time cost is the fastest in S5 and S6.

![S2](img/scenario_S2.png)
![S3](img/scenario_S3.png)

## External benchmark: MovingAI room maps

The **room** set of the MovingAI benchmarks (N. Sturtevant, "Benchmarks for Grid-Based
Pathfinding", IEEE TCIAIG 4(2), 2012; Open Data Commons Attribution License): 512 x 512
cells of square rooms with one-cell doors. The maps are downloaded on demand into
`out/movingai/` (not redistributed in this repository).

Setup: `8room_000` - `8room_004`, a cell is 0.5 m (3.5 m rooms, 0.5 m doors: 0.2 m wide after
inflation by the 0.15 m robot radius), planning in a window around start / goal (+6 cells),
6 scenarios per map from the benchmark's `.scen` files (octile optimum 16-48 cells, every
7th).

MovingAI room maps 8room_000, 8room_001, 8room_002, 8room_003, 8room_004: 30 queries (cell 0.5 m, robot radius 0.15 m), 30 solved by all methods.

| method | success | length / optimal | min clear [m] | max kappa [1/m] | plan [s] |
|---|---|---|---|---|---|
| optimal | 100% | 1.000 | 0.11 | - | 0.00 |
| theta_star | 100% | 1.010 | 0.16 | 12.1 | 0.47 |
| astar_smooth | 100% | 1.041 | 0.16 | 6.6 | 0.04 |
| panel | 100% | 1.056 | 0.25 | 2.3 | 0.50 |
| panel_short | 100% | 1.031 | 0.20 | 11.6 | 0.54 |

Euclidean optimum (inflated, any-angle) / benchmark octile optimum: median 0.922.

(Octile = 8-connected grid optimum of the benchmark; the any-angle optimum is ~8% shorter.)

![movingai](img/movingai_rooms.png)
