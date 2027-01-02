# Several robots with assigned goals

`conformal_nav.multi.MultiRobotPlanner` plans a fleet on one map: a path, a start time and a
speed profile per robot. Paths may cross in space; two robots are never close at the same time.

![multi-robot plans](img/multi_robot.png)

```python
from conformal_nav.grid import load_ros_map
from conformal_nav.multi import MultiRobotPlanner

m = load_ros_map("map.yaml", robot_radius=0.15)            # inflated by the robot radius
planner = MultiRobotPlanner(m, radius=0.15, margin=0.1)
plan = planner.plan([(1 + 4j, 11 + 4j), (11 + 4j, 1 + 4j)])

if plan.ok:
    plan.robots[0].at(3.2)                  # position after 3.2 s (complex x + iy)
    plan.robots[0].path, plan.robots[0].t   # nodes and their times
else:
    plan.reason, plan.blocking              # why, and which robots
```

| `reason` | meaning |
|---|---|
| `invalid_input` | a start or goal is blocked, or two starts / two goals are closer than D + 0.1 m |
| `no_path` | a goal cannot be reached |
| `no_schedule` | the search is exhausted: no combination of the candidate paths works |
| `budget` | `max_nodes` per pass or `time_limit` (search time) reached |

Robots occupy their start from t = 0 and stay at their goal, where they block others. All robots
share one radius and one set of `Limits`. Distances between centres stay at or above
`D = 2 radius + margin`.

## How it works

1. **Candidate paths.** Up to 6 streamlines per robot. First only the best of each homotopy class
   (`homotopy="map"`, [homotopy-map.md](homotopy-map.md)); other exit angles of the same class are
   traced when they are needed: a few for robots whose conflicts cannot be resolved or that lose
   more than 0.5 s to others, all of them for every robot if that fails too. In a hallway the exit
   angle selects the lane. The boundary system does not depend on A and B, so all robots share one
   factorisation.
2. **Conflicts.** Two paths are cut into 0.1 m cells. Cell pairs closer than D + 0.1 m form
   regions in the plane of the two arc lengths (s1, s2), the *coordination space*. Passing such a
   region on one side means robot 1 goes first, on the other side robot 2: the choice of order is
   the same kind of choice as the side of an obstacle.
3. **Search.** Best first over (path per robot, order per conflict). The cost is the sum of
   arrival times plus a penalty per open conflict. Start delays for given orders are longest
   paths.
4. **Speeds.** If start delays cannot satisfy the orders (leave first here, arrive last there),
   speeds are optimised with sequential linear programs: node times are the variables, orders are
   linear, and the acceleration limits in the slowness u = 1/v are replaced by tangents that are
   always on the safe side. `speed_opt=False` switches this off.
5. **Joint refinement** (`joint=True`). Circulation magnitudes and exit angles of one robot at a
   time are varied inside its homotopy class; kept if the whole plan gets better.
6. **Check.** Every plan is verified by separate code, exactly in continuous time for the
   distances, before it is returned.

![eight robots](img/multi_robot.gif)

## Computing time

Most of the time goes into the candidate paths, which are independent between robots:

```python
planner = MultiRobotPlanner(m, workers=4)       # processes, default 1
```

| `workers` | 10 robots, office map (median of 10 task sets, 4 cores) |
|---|---|
| 1 | 5.1 s |
| 2 | 3.5 s |
| 4 | 2.4 s |

The plan does not depend on `workers` unless `time_limit` is reached. The processes are forked in
every `plan()` call, so keep `workers=1` inside a process that runs other threads (a ROS 2 node,
for example) and on systems without fork, where the setting has no effect. Set
`OMP_NUM_THREADS=1`, as in this table, so that the processes do not compete for the cores.

## Evaluation

`python3 -m examples.multi_robot` -> `out/multi/summary.md`

| scenario | robots | method | solved | violations | min dist [m] | arrivals / solo | last arrival [s] | length [m] | max kappa [1/m] | cpu [s] | failures |
|---|---|---|---|---|---|---|---|---|---|---|---|
| C1 | 8 | no coordination | 0/1 | 4 | 0.00 | - | - | - | - | 1.53 | no_schedule 1 |
| C1 | 8 | prioritised | 1/1 | 0 | 0.50 | 1.12 | 13.43 | 64.52 | 2.05 | 1.52 |  |
| C1 | 8 | CBS (grid) | 1/1 | 0 | 0.40 | 0.82 | 10.18 | 65.62 | 11.81 | 0.32 |  |
| C1 | 8 | ORCA | 1/1 | 0 | 0.42 | 0.81 | 9.20 | 62.06 | 18.24 | 0.06 |  |
| C1 | 8 | ours, start delays | 1/1 | 0 | 0.55 | 1.12 | 14.22 | 62.78 | 2.69 | 1.84 |  |
| C1 | 8 | ours, + speed | 1/1 | 0 | 0.55 | 1.12 | 14.23 | 62.78 | 2.69 | 1.85 |  |
| C1 | 8 | ours, + joint | 1/1 | 0 | 0.50 | 1.08 | 13.14 | 62.48 | 2.47 | 5.87 |  |
| C2 | 2 | no coordination | 0/1 | 1 | 0.00 | - | - | - | - | 0.32 | no_schedule 1 |
| C2 | 2 | prioritised | 0/1 | 0 | - | - | - | - | - | 0.32 | no_schedule 1 |
| C2 | 2 | CBS (grid) | 1/1 | 0 | 0.57 | 0.87 | 11.31 | 21.50 | 5.84 | 0.06 |  |
| C2 | 2 | ORCA | 1/1 | 0 | 0.42 | 0.82 | 10.20 | 20.03 | 0.49 | 0.01 |  |
| C2 | 2 | ours, start delays | 1/1 | 0 | 0.62 | 1.36 | 16.82 | 21.42 | 1.56 | 0.17 |  |
| C2 | 2 | ours, + speed | 1/1 | 0 | 0.62 | 1.36 | 16.84 | 21.42 | 1.56 | 0.19 |  |
| C2 | 2 | ours, + joint | 1/1 | 0 | 0.50 | 1.23 | 15.35 | 20.85 | 1.34 | 0.87 |  |
| C3 | 8 | no coordination | 0/1 | 28 | 0.00 | - | - | - | - | 0.93 | no_schedule 1 |
| C3 | 8 | prioritised | 1/1 | 0 | 0.52 | 1.14 | 12.32 | 53.88 | 0.63 | 0.90 |  |
| C3 | 8 | CBS (grid) | 1/1 | 0 | 0.40 | 0.93 | 9.05 | 65.62 | 5.90 | 0.24 |  |
| C3 | 8 | ORCA | 0/1 | 0 | - | - | - | - | - | 0.36 | no_schedule 1 |
| C3 | 8 | ours, start delays | 1/1 | 0 | 0.52 | 1.06 | 10.22 | 54.73 | 0.76 | 1.01 |  |
| C3 | 8 | ours, + speed | 1/1 | 0 | 0.52 | 1.06 | 10.22 | 54.73 | 0.76 | 1.14 |  |
| C3 | 8 | ours, + joint | 1/1 | 0 | 0.50 | 1.03 | 9.72 | 54.53 | 0.64 | 5.63 |  |
| C3 | 12 | no coordination | 0/1 | 66 | 0.00 | - | - | - | - | 1.36 | no_schedule 1 |
| C3 | 12 | prioritised | 1/1 | 0 | 0.52 | 1.25 | 14.56 | 81.08 | 0.64 | 1.45 |  |
| C3 | 12 | CBS (grid) | 0/1 | 0 | - | - | - | - | - | 13.57 | budget 1 |
| C3 | 12 | ORCA | 0/1 | 0 | - | - | - | - | - | 0.62 | no_schedule 1 |
| C3 | 12 | ours, start delays | 1/1 | 0 | 0.50 | 1.23 | 14.72 | 82.15 | 0.77 | 1.80 |  |
| C3 | 12 | ours, + speed | 1/1 | 0 | 0.50 | 1.23 | 14.73 | 82.15 | 0.77 | 1.77 |  |
| C3 | 12 | ours, + joint | 1/1 | 0 | 0.50 | 1.09 | 11.00 | 83.35 | 0.82 | 13.46 |  |
| C4 | 5 | no coordination | 3/10 | 18 | 0.01 | 1.00 | 9.62 | 21.89 | 1.52 | 3.76 | no_schedule 7 |
| C4 | 5 | prioritised | 7/10 | 0 | 0.50 | 1.03 | 14.13 | 25.40 | 1.52 | 3.89 | no_schedule 3 |
| C4 | 5 | CBS (grid) | 10/10 | 0 | 0.40 | 0.80 | 9.90 | 29.98 | 5.90 | 0.11 |  |
| C4 | 5 | ORCA | 8/10 | 2 | 0.40 | 0.67 | 8.25 | 21.72 | 11.85 | 0.08 | no_schedule 2 |
| C4 | 5 | ours, start delays | 10/10 | 0 | 0.50 | 1.06 | 13.88 | 24.74 | 1.51 | 2.19 |  |
| C4 | 5 | ours, + speed | 10/10 | 0 | 0.50 | 1.06 | 13.89 | 24.74 | 1.51 | 2.27 |  |
| C4 | 5 | ours, + joint | 10/10 | 0 | 0.50 | 1.04 | 12.56 | 24.63 | 1.66 | 4.03 |  |
| C4 | 10 | no coordination | 0/10 | 70 | 0.00 | - | - | - | - | 8.78 | no_schedule 10 |
| C4 | 10 | prioritised | 3/10 | 0 | 0.51 | 1.14 | 21.23 | 62.38 | 2.83 | 9.57 | no_schedule 7 |
| C4 | 10 | CBS (grid) | 10/10 | 0 | 0.40 | 0.84 | 13.58 | 72.12 | 5.90 | 0.15 |  |
| C4 | 10 | ORCA | 4/10 | 3 | 0.41 | 0.91 | 15.60 | 50.70 | 19.30 | 0.23 | no_schedule 6 |
| C4 | 10 | ours, start delays | 10/10 | 0 | 0.48 | 1.12 | 17.22 | 62.14 | 2.09 | 6.25 |  |
| C4 | 10 | ours, + speed | 10/10 | 0 | 0.48 | 1.12 | 17.22 | 62.14 | 2.20 | 5.41 |  |
| C4 | 10 | ours, + joint | 10/10 | 0 | 0.46 | 1.08 | 17.00 | 62.01 | 2.07 | 13.33 |  |
| C4 | 20 | no coordination | 0/10 | 279 | 0.00 | - | - | - | - | 20.16 | no_schedule 10 |
| C4 | 20 | prioritised | 0/10 | 0 | - | - | - | - | - | 21.45 | no_schedule 10 |
| C4 | 20 | CBS (grid) | 3/10 | 0 | 0.40 | 0.80 | 14.71 | 134.63 | 5.90 | 14.79 | budget 7 |
| C4 | 20 | ORCA | 4/10 | 2 | 0.41 | 1.41 | 25.50 | 122.29 | 17.85 | 1.07 | no_schedule 6 |
| C4 | 20 | ours, start delays | 4/10 | 0 | 0.50 | 1.31 | 20.60 | 121.93 | 2.78 | 38.54 | budget 6 |
| C4 | 20 | ours, + speed | 4/10 | 0 | 0.50 | 1.29 | 20.61 | 121.93 | 2.78 | 46.75 | budget 6 |
| C4 | 20 | ours, + joint | 4/10 | 0 | 0.49 | 1.21 | 19.40 | 121.69 | 2.91 | 62.63 | budget 6 |
| C5 | 2 | no coordination | 0/1 | 1 | 0.00 | - | - | - | - | 0.36 | no_schedule 1 |
| C5 | 2 | prioritised | 0/1 | 0 | - | - | - | - | - | 0.36 | no_schedule 1 |
| C5 | 2 | CBS (grid) | 0/1 | 0 | - | - | - | - | - | 19.27 | budget 1 |
| C5 | 2 | ORCA | 0/1 | 0 | - | - | - | - | - | 0.07 | no_schedule 1 |
| C5 | 2 | ours, start delays | 0/1 | 0 | - | - | - | - | - | 0.44 | no_schedule 1 |
| C5 | 2 | ours, + speed | 0/1 | 0 | - | - | - | - | - | 0.44 | no_schedule 1 |
| C5 | 2 | ours, + joint | 0/1 | 0 | - | - | - | - | - | 0.44 | no_schedule 1 |

One run each for C1 to C3 and C5, 10 random task sets per fleet size on the office map (C4).
Medians are over the solved runs of each method, so rows with different success rates are not
directly comparable. Violations count collisions, map and speed violations of everything a method
returned. CPU times: one thread and `workers=1` per run, 4 runs in parallel.

- **Scenarios:** C1 intersection of two hallways, C2 1.6 m hallway head on, C3 everyone to the
  opposite point of a circle, C4 office with random goals, C5 dead-end lane for one robot, head on
  (unsolvable: the right answer is a failure).
- **arrivals / solo:** sum of arrival times over the sum when every robot drives alone on its
  fastest candidate path.
- **CBS and ORCA start, stop and turn instantly.** This planner accelerates at 0.5 m/s^2 and slows
  down near walls and in bends, so their arrival times (often below 1) are not comparable with
  ours. CBS also moves starts and goals to its grid (by up to 0.4 m). Both are compact
  implementations for this comparison (`conformal_nav.multi_baselines`), not tuned libraries.

What the numbers say:

- No plan returned by this planner violates a distance, map, speed or acceleration limit.
- Up to 10 robots everything solvable is solved. With 20 robots on this 12 x 8 m map 4 of 10 task
  sets are solved; CBS solves 3, ORCA 4.
- Paths are smoother: max curvature 2.1 to 2.2 1/m with 10 robots, against 5.9 (CBS) and 19 (ORCA).
- CBS is much faster up to 10 robots (0.15 s against 5 to 6 s).
- **Speed optimisation** changes little here: the objective improves by 0.2% in the median (at
  most 3.0%), and no solved run needed it to satisfy the orders. With the orders fixed, leaving
  later at full speed is usually as good as slowing down. It matters when a robot has to leave
  first and arrive last, which start delays cannot do (`tests/test_multi.py`).
- **Joint refinement** improves the objective by 1.4% in the median: 2.5% with 10 robots, 4.9%
  with 20, 22% at most (20 robots), 10% for 12 robots on the circle. It takes twice as long in the
  median and up to 8 times in dense scenes.

## Limits

- No guarantee to find a plan that exists, and no optimality claim: only the candidate paths are
  searched, and the search is a heuristic.
- Crowded maps: see the 20 robot row. Robots parked at their goals close passages for good.
- Robots wait only at their start. They do not move aside to let another one pass.
- Offline and central: no replanning, tracking error, communication delay or other moving
  obstacles. `margin` has to cover the tracking error.
- One radius and one set of speed limits for all robots; the speed limit does not depend on other
  robots nearby.
