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
| `conformal_nav.panel` | any shape (polygons or grid map) | vortex panels on boundaries, path traced in the A-B line frame; 1-D arrays only ([docs/line-frame.md](docs/line-frame.md)) |
| `conformal_nav.frames` | - | Global > Complex (A-B line) > Local (panel) complex affine frames |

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

### Panel planner (recommended)

```python
from conformal_nav.grid import load_ros_map
from conformal_nav.panel import PanelPlanner, rect_body, circle_body
m = load_ros_map("map.yaml", robot_radius=0.2)
cands, field, relevant = PanelPlanner(gmap=m).plan(A=1 + 1.5j, B=11 + 4j)
# or directly from polygons, no grid at all:
cands, field, _ = PanelPlanner(bodies=[rect_body(3, -0.5, 4, 0.6), circle_body(6 + 0.2j, 0.5)]).plan(0j, 9 + 0j)
best = cands[0]          # best.path, best.gammas, best.theta (exit angle)
```

### Space-warp view

`python3 -m examples.warp_view` -> `out/warp/`: the streamline x equipotential mesh around the
best path in the physical plane, the same mesh straightened (path = straight line, obstacles =
slits) and a morph GIF.

![warp](docs/img/warp_office.png)

## Run

```
pip install -r requirements.txt
python3 -m pytest -q
python3 -m examples.demo_analytic   # -> out/*.png
python3 -m examples.demo_grid       # -> out/grid_office.png
python3 -m examples.warp_view       # -> out/warp/*.png, *.gif
```

## Benchmark

90 random queries on 9 maps (office, random, corridor with doors, mazes) vs A*, smoothed A*,
NavFn-like A* and Theta* (details: [docs/benchmark.md](docs/benchmark.md)), medians:

| method | success | length / straight | min clear [m] | max kappa [1/m] | time [s] |
|---|---|---|---|---|---|
| astar_smooth | 100% | 1.069 | 0.180 | 5.8 | 0.007 |
| navfn_smooth | 100% | 1.156 | 0.450 | 5.8 | 0.033 |
| theta_star | 100% | 1.020 | 0.180 | 6.2 | 0.057 |
| grid | 100% | 1.057 | 0.316 | 2.6 | 0.556 |
| panel | 100% | 1.056 | 0.335 | 2.0 | 0.174 |

```
python3 -m examples.benchmark --maps 5 --queries 10 --mazes 2
```

## Known limits / roadmap

- Path is smooth but not length-optimal (Gamma optimisation only shortens within the field family)
- 2^N sign enumeration -> restricted to holes in a corridor around A-B
- Corridors / mazes: paths stay mid-corridor with wide turns, 13-19% longer than Theta*
- Speed: 0.1-0.9 s per query in Python (panel); C++ needed for real time
- Next: Nav2 `nav2_core::GlobalPlanner` plugin (C++), dynamic obstacles, 3D
