# Nav2 global planner plugin

Package: `ros2/conformal_nav_planner` (ament_cmake, ROS 2 Jazzy, Nav2 1.3).

| file | role |
|---|---|
| `include/conformal_nav_planner/core.hpp`, `src/core.cpp` | ROS-free C++ port of `conformal_nav/panel.py`: boundary loops from a grid, vortex panels, line-frame field, streamline continuation, candidate search |
| `src/conformal_nav_planner.cpp` | `conformal_nav_planner::ConformalNavPlanner` (`nav2_core::GlobalPlanner`) |
| `src/cli.cpp` | `conformal_nav_cli GRID.txt ax ay bx by` (cross-check tool) |
| `test/test_core.cpp`, `test/test_plugin.cpp` | gtest: field / planner, pluginlib load + plan on a `Costmap2DROS` |

## createPlan

1. Start / goal -> costmap cells (`StartOutsideMapBounds`, `GoalOutsideMapBounds`).
2. Window = bounding box of start and goal + `window_margin` (Local frame of the query).
   Cells with cost >= `lethal_cost` (default 253, inscribed) are obstacles; the window
   border acts as a wall. `StartOccupied` / `GoalOccupied` when the end points are in obstacles.
3. Free component of the start (4-connected) -> boundary loops (marching-squares points,
   Douglas-Peucker, split into panels of `panel_length`).
4. Panel system (one dense LU per query). Homotopy class: the Gamma signs come from a coarse
   8-connected grid A* path (`hybrid_homotopy`, [homotopy.md](homotopy.md)), plus single sign
   flips. If none of those is valid, the 2^k sign enumeration of the holes near A-B runs as a
   fallback. Then Gamma / exit-angle refinement. Candidates are traced in parallel (OpenMP,
   `OMP_NUM_THREADS`).
5. No valid streamline in the window -> window doubled, up to the whole costmap, then
   `NoValidPathCouldBeFound`. `cancel_checker` is polled between windows (`PlannerCancelled`).
6. Tightening (`shorten_clearance` > 0): the streamline is pulled taut in its homotopy class
   with clearance >= c (signed distance field of the window).
7. Path: densified streamline (spacing `panel_length / 4`) or tightened path, yaw along the tangent, goal
   orientation on the last pose.

## Parameters

| name | default | meaning |
|---|---|---|
| `panel_length` | 0.25 | boundary panel length (m) |
| `curvature_weight` | 0.2 | cost = length + w * sum(turn^2) |
| `min_clearance` | 0.0 | reject candidates closer than this to a panel (m) |
| `hybrid_homotopy` | true | homotopy class (Gamma signs) from a coarse grid A* path, O(k) candidates; false: 2^k enumeration ([homotopy.md](homotopy.md)) |
| `corridor` | 0.25 | enumeration only: holes within this band around A-B (fraction of AB) get a circulation |
| `tune_exit` | true | also search the exit angle at the start |
| `refine` | true | Gamma / exit-angle refinement |
| `shorten_clearance` | 0.2 | tighten the streamline in its homotopy class with this clearance (m); 0: off ([shorten.md](shorten.md)) |
| `lethal_cost` | 253 | cost >= this is an obstacle |
| `allow_unknown` | true | NO_INFORMATION is free |
| `window_margin` | 3.0 | window around start / goal (m); <= 0: whole costmap |
| `live` | true | cached static factorisation + block update for new obstacles + warm start ([live.md](live.md)) |
| `use_static_layer` | true | static / moving split from the static layer |
| `use_heading` | true | exit angle from the start orientation |
| `speed.enabled` | false | cost = travel time, speed-dependent circulations; publish the speed mask / importance ([speed-focus.md](speed-focus.md)) |
| `speed.v_max`, `a_acc`, `a_brake`, `a_lat` | 1.0, 0.5, 0.8, 0.6 | speed / acceleration limits (m/s, m/s^2) |
| `speed.margin`, `speed.v_min` | 0.05, 0.05 | clearance where the limit reaches v_min (m); crawl speed (m/s) |
| `speed.publish_mask`, `speed.mask_width` | true, 0.3 | `<name>/speed_mask` + `<name>/speed_filter_info` for Nav2's SpeedFilter; strip half-width (m) |
| `focus.publish_importance`, `focus.margin` | true, 2.0 | `<name>/importance` (0..100) around the path + margin (m) |

## C++ vs Python

Same 90 benchmark queries (`python -m examples.cpp_crosscheck --cli .../conformal_nav_cli`),
4 threads:

| impl | success | length / straight | min clear [m] | max kappa [1/m] | time [s] |
|---|---|---|---|---|---|
| Python | 100% | 1.053 | 0.343 | 1.9 | 0.248 |
| C++ | 100% | 1.052 | 0.316 | 2.0 | 0.045 |

| map | Python [s] | C++ [s] | speed-up |
|---|---|---|---|
| office | 0.209 | 0.036 | 6x |
| random | 0.215 | 0.039 | 6x |
| corridor | 0.377 | 0.079 | 5x |
| maze | 0.960 | 0.243 | 4x |

Both use the hybrid homotopy selection ([homotopy.md](homotopy.md)).

Time is dominated by the streamline traces (O(panels) per step); the LU of the panel system
is ~10-20% on mazes (~900 panels).

## Limits

- Jazzy API (`createPlan(..., cancel_checker)`); Humble needs the 2-argument signature.
- Cost is binary (obstacle / free); inflation costs below `lethal_cost` do not push the path.
  Clearance comes from the streamline itself (it stays mid-corridor).
- Large windows (thousands of panels) cost O(P^3) for the LU; keep `window_margin` moderate.
