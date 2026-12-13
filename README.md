# conformal-nav

Complex-potential space-warping path planner.

Draw a straight line from A to B and never deform it; warp the space instead.
In the w-plane (w = Phi + i Psi) the path is the straight line Psi = const.
Its pre-image in the physical plane is a streamline of a harmonic flow that
leaves A, ends at B and bends around obstacles.

- Harmonic field -> no local minima (U-shaped traps are fine)
- Circulation Gamma_k per obstacle: sign = which side (homotopy class), magnitude = detour width
- Complex warp kappa: arg = push direction, |kappa| = strength (analytic model)

## Modules

| module | obstacles | method |
|---|---|---|
| `conformal_nav.analytic` | circles | closed form: source/sink + circle-theorem doublets + vortices |
| `conformal_nav.grid` | any shape (occupancy grid / ROS map) | sparse Laplace solves on the free cells |

### Grid planner

```
V = grad(Phi_AB) + sum_k Gamma_k * grad(theta_k)
```

- `Phi_AB`: harmonic, 0 at A, 1 at B, no flux through obstacles / walls
- `theta_k`: multi-valued harmonic angle function of obstacle k (jump 1 across a cut).
  Depends only on the map -> computed once, reused for every goal
- `V` is linear in Gamma: trying another homotopy class costs no new solve
- Obstacles touching the map border (walls) need no circulation; only free-standing ones ("holes") do
- `Planner.plan()`: enumerate sign combos of holes near A-B, then Nelder-Mead on |Gamma_k|
  (cost = length + curvature, clearance check against the inflated map)
- `load_ros_map("map.yaml", robot_radius)`: map_server yaml + pgm

```python
from conformal_nav.grid import load_ros_map, Planner
m = load_ros_map("map.yaml", robot_radius=0.2)
cands, field, relevant = Planner(m).plan(A=1 + 1.5j, B=11 + 4j)
best = cands[0]          # best.path: complex ndarray (x + iy), best.gammas
```

## Run

```
pip install -r requirements.txt
python3 -m pytest -q
python3 -m examples.demo_analytic   # -> out/*.png
python3 -m examples.demo_grid       # -> out/grid_office.png
```

## Benchmark

90 random queries on 6 maps vs A*, smoothed A*, NavFn-like A* and Theta*
(details: [docs/benchmark.md](docs/benchmark.md)):

| method | length / straight | min clear [m] | max kappa [1/m] | time [s] |
|---|---|---|---|---|
| astar_smooth | 1.055 | 0.203 | 5.5 | 0.006 |
| navfn_smooth | 1.106 | 0.600 | 5.8 | 0.030 |
| theta_star | 1.007 | 0.180 | 4.4 | 0.039 |
| conformal | 1.031 | 0.361 | 2.2 | 0.643 |

```
python3 -m examples.benchmark --maps 5 --queries 15
```

## Known limits / roadmap

- Path is smooth but not length-optimal (Gamma optimisation only shortens within the field family)
- 2^N sign enumeration -> restricted to holes in a corridor around A-B
- Grid speed: ~1.5 s for 240x160 in Python; C++ / cached factorisation needed for real time
- Next: Nav2 `nav2_core::GlobalPlanner` plugin (C++), dynamic obstacles, 3D
