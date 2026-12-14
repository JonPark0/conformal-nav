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
| `conformal_nav.live` | grid + moving circles | live replanning: cached global factorisation, block update for movers, warm start ([docs/live.md](docs/live.md)) |
| `conformal_nav.shorten` | grid / polygons | tightens the streamline in its homotopy class with clearance >= c ([docs/shorten.md](docs/shorten.md)) |
| `conformal_nav.space3d` | spheres, boxes (3D) | source-panel BEM + streamline from an exit direction (theta, phi) ([docs/3d.md](docs/3d.md)) |
| `ros2/conformal_nav_planner` | Nav2 costmap | C++ port of the panel planner + `nav2_core::GlobalPlanner` plugin ([docs/nav2.md](docs/nav2.md)) |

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

## Nav2 plugin (ROS 2 Jazzy)

```
cd ~/ros2_ws/src && ln -s /path/to/conformal-nav/ros2/conformal_nav_planner .
cd .. && rosdep install --from-paths src -y --ignore-src && colcon build --packages-select conformal_nav_planner
```

```yaml
planner_server:
  ros__parameters:
    planner_plugins: ["GridBased"]
    GridBased:
      plugin: "conformal_nav_planner::ConformalNavPlanner"
```

All parameters: [ros2/conformal_nav_planner/config/nav2_params_snippet.yaml](ros2/conformal_nav_planner/config/nav2_params_snippet.yaml).
C++ vs Python on the benchmark queries: same success (100%) and path length, 3-5x faster
(median 0.04 s, maze 0.17 s).

## Surroundings relative to the path

`python3 -m examples.relative_view`: a strip of +-1 m around the path is unrolled. The path
becomes a horizontal line at its true length, and the walls and obstacles beside it come along
([docs/relative-view.md](docs/relative-view.md)).

![relative](docs/img/relative_maze.png)

## Live replanning

`python3 -m examples.live_demo`: 4 people walking across the office, replanning every 0.2 s.
The run arrives with no collision, using the warm start 99% of the time. Replan time is 0.09 s
median in Python vs 0.49 s cold, and 4.7 ms in the C++ plugin ([docs/live.md](docs/live.md)).

![live](docs/img/live_office.gif)

## 3D

`python3 -m examples.demo_3d`: no complex numbers in 3D, so the warp is set by the exit
direction at A (theta, phi) on a source/sink flow with source panels on the obstacles. Against
26-connected voxel A* + line of sight: same length after tightening (1.021 vs 1.023 of straight),
larger clearance (0.30 vs 0.21 m), max curvature 1.6 vs 7.1, but 2.5 s vs 0.8 s in Python
([docs/3d.md](docs/3d.md)).

![3d](docs/img/3d_paths.png)

## Homotopy class without 2^k enumeration

Each obstacle near the path can be passed on either side, and enumerating the circulation signs
costs 2^k traces. The planner instead takes the class from a coarse grid A* path: close the
path back along A-B, read the side of every hole (an even-odd parity test), set the signs, then
add the k single-sign flips. That is O(k) candidates
([docs/homotopy.md](docs/homotopy.md), `python3 -m examples.homotopy_scaling`).

| pillars near A-B | hybrid [s] | 2^k enumeration [s] |
|---|---|---|
| 6 | 0.28 | 2.31 |
| 10 | 0.89 | 11.79 |
| 12 | 1.48 | 54.75 |
| 24 | 2.78 | - |

## Speed profile and map importance

The path is a line in arc length; in time it is stretched where the robot must slow down
(clearance: stop within the free space; bends: lateral acceleration; acceleration limits).
`PanelPlanner(speed=Limits())` chooses the streamline by travel time and raises the
circulation of the obstacles that slow it down, so how much each obstacle warps the space
depends on the robot's speed and accelerations: 5-24% less travel time than the length cost.
The same profile ranks the obstacle surfaces that matter for the path (map importance, e.g.
where SLAM should scan more). The Nav2 plugin publishes a SpeedFilter mask and the importance
grid ([docs/speed-focus.md](docs/speed-focus.md), `python3 -m examples.slam_focus`).

![focus](docs/img/focus_corridor.png)

## Scenarios and benchmarks

One property per map, fixed start / goal, every path measured against the **optimal** path
(Euclidean shortest path on the inflated map), the classic potential field (APF) included
([docs/scenarios.md](docs/scenarios.md), `python3 -m examples.scenarios`):

![ladder](docs/img/scenarios_ladder.png)

| scenario | conformal: length / optimal | min clear [m] | max kappa [1/m] | APF |
|---|---|---|---|---|
| S0 empty | 1.000 | 0.90 | 0.0 | reaches B |
| S1 disk on the line | 1.027 | 0.49 | 0.7 | stuck |
| S2 U-trap | 1.051 | 0.46 | 1.1 | stuck |
| S3 0.4 m gap vs opening | 1.156 (avoids the gap) | 0.41 | 1.6 | stuck |
| S4 12 pillars | 1.063 | 0.27 | 2.1 | reaches B |
| S5 hallway, doors | 1.095 | 0.21 | 2.2 | stuck |
| S6 maze | 1.163 | 0.25 | 3.8 | stuck |

90 random queries on 9 maps vs A*, smoothed A*, NavFn-like A* and Theta*
([docs/benchmark.md](docs/benchmark.md)), medians:

| method | success | length / optimal | min clear [m] | max kappa [1/m] | time [s] |
|---|---|---|---|---|---|
| astar_smooth | 100% | 1.046 | 0.180 | 5.8 | 0.011 |
| navfn_smooth | 100% | 1.114 | 0.450 | 5.8 | 0.055 |
| theta_star | 100% | 1.003 | 0.180 | 6.2 | 0.090 |
| grid | 100% | 1.034 | 0.316 | 2.6 | 0.796 |
| panel (hybrid) | 100% | 1.035 | 0.343 | 1.9 | 0.236 |
| panel_short (c = 0.2 m) | 100% | 1.013 | 0.269 | 4.6 | 0.294 |

MovingAI room maps (Sturtevant 2012, 0.5 m cells, 30 scenarios, `python3 -m examples.movingai`):
panel 100% success, 1.056 x optimal, clearance 0.25 m vs Theta* 1.010 and 0.16 m.

## Known limits / roadmap

- Path is smooth but not length-optimal (Gamma optimisation only shortens within the field family)
- Homotopy class from a coarse grid A* + single sign flips (O(k)); the 2^k enumeration is only
  a fallback
- Corridors / mazes: the raw streamline stays mid-corridor (13-19% longer than Theta*);
  tightening (`shorten=0.2`) brings it to 4-7% at 1.5x Theta*'s clearance
- Speed: 0.1-0.9 s per query in Python (panel), 0.03-0.2 s in C++ (4 threads)
- Moving obstacles: snapshot + swept capsule over a horizon (no time-parametrised field)
- Speed / importance: point-mass speed profile (no robot dynamics model); the SLAM use of the
  importance map is shown in a toy model only
