# conformal-nav

[![ci](https://github.com/JonPark0/conformal-nav/actions/workflows/ci.yml/badge.svg)](https://github.com/JonPark0/conformal-nav/actions/workflows/ci.yml)
[![license](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![docs](https://img.shields.io/badge/docs-GitHub%20Pages-informational)](https://jonpark0.github.io/conformal-nav/)

**Keep the line from A to B straight; warp the space instead.**

A path planner built on a complex potential: an ideal flow from a source at A to a sink at
B, with obstacle boundaries as streamlines. The path is one streamline. In the warped
(w-plane) frame it is a straight line.

![idea](docs/img/hero.png)

- **No local minima**: the field is harmonic, so U-shaped traps are not traps.
- **One number per obstacle**: the circulation Gamma_k. Its sign picks the side (homotopy
  class) and its magnitude the detour width.
- **Smooth by construction**: max curvature 2-5x lower than grid planners. The path keeps
  to the middle of free space and can be tightened to a given clearance.
- **Fast enough to replan**: the boundary system is factorised once per map; a C++ Nav2
  plugin replans in milliseconds with moving obstacles.

How it works: [docs/theory.md](docs/theory.md). Documentation site:
<https://jonpark0.github.io/conformal-nav/> (with an [interactive demo](https://jonpark0.github.io/conformal-nav/demo/): drag A, B and circles, flip circulation signs).

## Quick start

```
pip install -e .            # numpy, scipy, matplotlib, contourpy
python3 -m pytest -q
```

```python
from conformal_nav.grid import load_ros_map
from conformal_nav.panel import PanelPlanner, rect_body, circle_body

m = load_ros_map("map.yaml", robot_radius=0.2)               # map_server yaml + pgm
cands, field, _ = PanelPlanner(gmap=m).plan(A=1 + 1.5j, B=11 + 4j)
path = cands[0].path                                         # complex array x + iy

# or straight from polygons, no grid:
cands, _, _ = PanelPlanner(bodies=[rect_body(3, -0.5, 4, 0.6), circle_body(6 + 0.2j, 0.5)]).plan(0j, 9 + 0j)
```

Options: `shorten=0.2` (tighten to 0.2 m clearance), `speed=Limits()` (choose by travel time).

## Results at a glance

Each map isolates one property, with a fixed start and goal. Every path is measured against
the **optimal** path, the Euclidean shortest path on the inflated map
([docs/scenarios.md](docs/scenarios.md), `python3 -m examples.scenarios`).

![ladder](docs/img/scenarios_ladder.png)

| scenario | length / optimal | min clear [m] | max kappa [1/m] | classic potential field |
|---|---|---|---|---|
| S0 empty | 1.000 | 0.90 | 0.0 | reaches B |
| S1 disk on the line | 1.027 | 0.49 | 0.7 | stuck |
| S2 U-trap | 1.051 | 0.46 | 1.1 | stuck |
| S3 0.4 m gap vs opening | 1.156 (avoids the gap) | 0.41 | 1.6 | stuck |
| S4 12 pillars | 1.063 | 0.27 | 2.1 | reaches B |
| S5 hallway, doors | 1.095 | 0.21 | 2.2 | stuck |
| S6 maze | 1.163 | 0.25 | 3.8 | stuck |

Benchmarks, medians:

| set | method | success | length / optimal | min clear [m] | max kappa [1/m] |
|---|---|---|---|---|---|
| 90 random queries, 9 maps | conformal | 100% | 1.035 | 0.34 | 1.9 |
| | conformal + tighten 0.2 m | 100% | 1.013 | 0.27 | 4.6 |
| | Theta* | 100% | 1.003 | 0.18 | 6.2 |
| | A* + smoother | 100% | 1.046 | 0.18 | 5.8 |
| MovingAI room maps, 30 queries | conformal | 100% | 1.056 | 0.25 | 2.3 |
| | Theta* | 100% | 1.010 | 0.16 | 12.1 |

Details: [docs/benchmark.md](docs/benchmark.md), [docs/scenarios.md](docs/scenarios.md).
Planning time is 0.2-1 s per query in Python and 0.03-0.2 s in C++.

## Features

| feature | module / example | docs |
|---|---|---|
| panel planner (any shape, grid or polygons) | `conformal_nav.panel` | [line-frame.md](docs/line-frame.md) |
| homotopy class in O(k) candidates | `PanelPlanner(homotopy="hybrid")` | [homotopy.md](docs/homotopy.md) |
| loop-homotopy map: holes, cuts, crossing words, cut field; one streamline per class | `conformal_nav.homotopy_map`, `PanelPlanner(homotopy="map")` | [homotopy-map.md](docs/homotopy-map.md) |
| tightening to a clearance | `PanelPlanner(shorten=c)` | [shorten.md](docs/shorten.md) |
| speed profile, time cost, map importance | `conformal_nav.speed`, `conformal_nav.focus` | [speed-focus.md](docs/speed-focus.md) |
| live replanning with moving obstacles | `conformal_nav.live` | [live.md](docs/live.md) |
| several robots: paths, passing orders, speeds | `conformal_nav.multi` | [multi-robot.md](docs/multi-robot.md) |
| surroundings relative to the path | `conformal_nav.relview` | [relative-view.md](docs/relative-view.md) |
| 3D prototype | `conformal_nav.space3d` | [3d.md](docs/3d.md) |
| Nav2 global planner plugin (C++) | `ros2/conformal_nav_planner` | [nav2.md](docs/nav2.md) |
| grid Laplace solver, analytic circles | `conformal_nav.grid`, `conformal_nav.analytic` | [theory.md](docs/theory.md) |
| optimal path, potential field (references) | `conformal_nav.reference` | [scenarios.md](docs/scenarios.md) |

| live replanning | speed profile and map importance |
|---|---|
| ![live](docs/img/live_office.gif) | ![focus](docs/img/focus_corridor.png) |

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

All parameters: [config/nav2_params_snippet.yaml](ros2/conformal_nav_planner/config/nav2_params_snippet.yaml),
[docs/nav2.md](docs/nav2.md).

## Limits

- Not length-optimal: the raw streamline keeps to the middle of corridors (10-16% over
  optimal in hallways and mazes; 3-9% after tightening).
- Gaps narrower than about two panel lengths are not used (scenario S3).
- Moving obstacles are handled as a snapshot plus swept capsules (no time-parametrised field).
- The speed profile assumes a point mass, and the SLAM use of the importance map is shown in
  a toy model only.

## Related work, license, citation

Prior work on harmonic potentials, stream functions and homotopy classes, and what is
specific here: [docs/related-work.md](docs/related-work.md).

Apache License 2.0 ([LICENSE](LICENSE)). Copyright 2026 JonPark0. Redistributions must keep
the [NOTICE](NOTICE). To cite, see [CITATION.cff](CITATION.cff).
