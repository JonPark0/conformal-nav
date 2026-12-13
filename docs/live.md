# Live replanning with moving obstacles

`conformal_nav.live.LivePlanner` (Python) and the Nav2 plugin (`live: true`) replan from the
robot's current pose every cycle. Three things make a replan cheap.

## 1. The static system does not depend on A and B

The panel system is assembled in the global frame. In the A-B line frame every length is divided
by |AB|. The panel strengths scale by |AB|, and Psi shifts by a constant that the per-body
constants absorb. So

```
gamma_line = |AB| * K_global^-1 * rhs(A, B)
```

`K_global` is factorised once per map (`PanelSystem`). Each query is then one back-substitution,
because the unit-circulation solutions do not depend on A and B at all. This is exact: it matches
the per-query solve to 1e-11 (`tests/test_live.py`).

## 2. Moving obstacles by block elimination

Moving obstacles are extra bodies. With unknowns ordered [static | moving]:

```
[ S  C ] [u_s]   [b_s]      S: static system (factorised once)
[ R  D ] [u_d] = [b_d]      C, R: coupling, D: moving-moving
u_d = (D - R S^-1 C)^-1 (b_d - R S^-1 b_s),   u_s = S^-1 b_s - S^-1 C u_d
```

This is `DynamicSystem`. It costs O(P_s^2 P_d) per update instead of O((P_s + P_d)^3).

Each moving obstacle (a circle with a velocity) is replaced by the capsule it sweeps over the next
`horizon` seconds, inflated by the robot radius. The plan therefore keeps away from where the
obstacle is going, not only from where it is.

## 3. Warm start and heading

- The previous plan's circulations are tried first. Their signs are the homotopy class, one side
  per obstacle. Obstacles that are new near the previous path get both signs.
- The full homotopy search runs only if no warm candidate is valid.
- Exit angle = current heading. The new path leaves the robot in the direction it is already
  moving, so the commanded heading does not jump between replans.
- Tightening (`shorten`) starts from the rest of the previous tight path when the homotopy class
  is unchanged.

## Demo

`python -m examples.live_demo`: office map, 4 people walking back and forth across the robot's
way. The robot replans every 0.2 s at 0.6 m/s. For comparison, the same state is also planned
cold (grid with the people rasterised in, full search).

![live](img/live_office.gif)

- Steps: 105 (21.0 s).
- Arrived: yes.
- Replans ok: 100%.
- Warm start used: 99%.
- Minimum distance robot to person (surface to surface): 0.16 m.

| planner (Python) | median [s] | p90 [s] | max [s] |
|---|---|---|---|
| live (cache + warm start) | 0.094 | 0.182 | 0.918 |
| cold (full plan per step) | 0.487 | 2.163 | 3.138 |

![times](img/live_times.png)

## Nav2 plugin

- **Window:** the plugin keeps its window while the goal is the same and the robot stays inside.
- **Static grid:** the static grid of the window comes from the costmap's static layer (lethal
  cells, inflated by the inscribed radius). If there is no usable static layer, the whole window
  counts as static.
- **Static factorisation:** reused while that grid's hash is unchanged.
- **Extra obstacles:** what the master costmap has on top of the static grid (people, new
  obstacles) becomes separate bodies via the block update. A blob that touches a wall falls back
  to a cold plan.
- **Warm start:** holes are matched to the previous plan by centroid (within 0.5 m).
- **Heading:** the exit angle comes from the start pose's yaw.

| parameter | default | meaning |
|---|---|---|
| `live` | true | cache + block update + warm start (false: plan cold every call) |
| `use_static_layer` | true | split static / moving obstacles with the static layer |
| `use_heading` | true | exit angle from the start orientation |

gtest `LiveMovingObstacleByBlockUpdate`: a person walks across the room. The static
factorisation is reused on every call, the person is added by the block update, and the path
stays out of the inscribed cells. Mean replan time is 4.7 ms live vs 10.7 ms cold (8 x 4 m room).

## Limits

- **Snapshot plus swept volume:** the field does not use time beyond the swept capsule
  (`horizon`). There is no velocity-obstacle reasoning about when the robot will be where.
- **Obstacles near walls:** a moving obstacle that touches a wall (or the static grid) cannot be a
  separate body. The plugin then plans cold, and the Python demo leaves that obstacle to the
  occupancy check until it is free again.
