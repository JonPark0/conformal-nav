# Speed profile, speed-dependent warp, map importance

## 1. Speed profile: the line stretched in time

The planned path is a straight line in arc length s (line frame / unrolled strip).
Re-parametrised by time it is still a line, stretched where the robot must be slow
(`conformal_nav/speed.py`, C++ `speed_profile()`):

```
v(s) <= v_max
v(s) <= sqrt(2 a_brake (d(s) - margin))   d: clearance; able to stop within the free space beside it
v(s) <= sqrt(a_lat / kappa(s))            bends (heading smoothed over 0.1 m)
forward pass (a_acc), backward pass (a_brake), v = 0 at A and B;  t(s) = int ds / v
```

This is the usual time-optimal parametrisation of a fixed path for a point mass with these
limits. The clearance rule is a heuristic (a disturbance or localisation error must be
stoppable within the free space), the same idea as Nav2 Regulated Pure Pursuit's
"slow down near obstacles", but with an explicit deceleration.

`Limits()` defaults: v_max 1.0 m/s, a_acc 0.5, a_brake 0.8, a_lat 0.6 m/s^2,
margin 0.05 m, v_min 0.05 m/s.

## 2. The warp depends on the speed

`PanelPlanner(speed=Limits())` (C++: `PlannerParams::speed`):

- the cost of a candidate is its travel time instead of length + curvature, so the
  circulation / exit-angle search trades a longer, faster path against a shorter, slower one;
- after the search, the holes next to samples where clearance limits the speed get a larger
  circulation (x1.4 / 2 / 3, singly, and x1.5 / 2.2 together), which pushes the streamline off
  them; kept if faster (two rounds);
- tightening (`shorten`) is kept only if it is faster.

The field is unchanged (no refactorisation): only the circulations, i.e. how much each hole
warps the space, depend on the robot's speed and accelerations.

`python3 -m examples.speed_bench` (8 queries per map, every path timed with the same profile):

| map | method | length [m] | time [s] | mean speed [m/s] | cpu [s] |
|---|---|---|---|---|---|
| office | length cost | 7.03 | 10.49 | 0.67 | 0.44 |
| office | shortened 0.2 m | 6.52 | 11.59 | 0.57 | 0.55 |
| office | **time cost** | 7.21 | **9.60** | 0.74 | 0.66 |
| random | length cost | 6.55 | 13.03 | 0.56 | 0.51 |
| random | shortened 0.2 m | 6.41 | 13.94 | 0.52 | 0.44 |
| random | **time cost** | 7.16 | **9.95** | 0.73 | 0.52 |
| corridor | length cost | 9.83 | 18.52 | 0.55 | 0.33 |
| corridor | shortened 0.2 m | 9.34 | 19.49 | 0.48 | 0.39 |
| corridor | **time cost** | 9.87 | **16.61** | 0.60 | 0.50 |
| maze | length cost | 20.51 | 39.62 | 0.51 | 1.09 |
| maze | shortened 0.2 m | 19.15 | 44.94 | 0.42 | 1.16 |
| maze | **time cost** | 20.59 | **37.60** | 0.54 | 1.95 |

Time cost: 5-24% less travel time for 0.4-9% more length. The shortest path (hugging the
walls at 0.2 m) is the slowest one under these limits.

## 3. Map importance (focus for SLAM)

`conformal_nav/focus.py` (C++ `steering()`, `importance()`) ranks the obstacle surfaces near
the path by two quantities:

- **proximity**: 1 - (v_clear(s) - v_min) / (v_max - v_min), how much the clearance limits the
  speed at s. It is put on the surface next to that sample (distance beyond d(s) decays with
  sigma 0.3 m). A map error there changes the speed and the safety margin directly.
- **steering**: per hole, how far the streamline moves per unit change of its circulation (one
  extra trace per hole). These are the obstacles that shape the path; weighted by distance to
  the path (1.5 m), times 0.7.

Uses: denser scans / keyframes where `path_importance` is high (`keyframe_spacing`,
`place_keyframes`), finer cells there, pointing a sensor at them ahead of time, weighting loop
closures; the other way round, SLAM covariance can enlarge `margin` per obstacle.

`python3 -m examples.slam_focus` draws, per map: the speed profile, the importance, the strip
unrolled with **time** on the horizontal axis (the path line carries a tick every 0.5 m of
arc length and is coloured by the stretch v_max / v: sparse ticks = slow, stretched; dense
ticks = fast, compressed), v(s) with its limits, and a toy mapping run:
the same number of scans (forward 120 deg depth sensor, 3 m, pose noise 6 cm / 0.02 rad,
log-odds grid) placed uniformly in distance, uniformly in time (constant scan rate) or by
importance; error of the clearance the planner uses, at the slow samples:

| map | length cost: L / T | time cost: L / T | scans | clearance error [cm]: distance / time / importance |
|---|---|---|---|---|
| office | 14.4 m / 19.6 s | 14.6 m / 17.4 s | 19 | 4.1 / 4.8 / 3.7 |
| corridor | 11.0 m / 18.2 s | 11.0 m / 16.4 s | 14 | 4.9 / 5.7 / 4.9 |
| maze | 40.7 m / 76.8 s | 40.7 m / 72.6 s | 51 | 4.5 / 4.5 / 4.4 |

In this toy model the differences are small (sensor noise and 5 cm cells dominate, and
the walls next to slow samples are close, so any scan sees them). It shows the mechanism, not
a SLAM result; that needs a real front end (e.g. slam_toolbox in simulation).

![office](img/focus_office.png)
![corridor](img/focus_corridor.png)

## 4. Nav2

With `speed.enabled: true` the plugin plans with the time cost and publishes (latched):

- `<planner>/speed_mask` (OccupancyGrid, costmap frame) and `<planner>/speed_filter_info`
  (CostmapFilterInfo, type 1 = SPEED_FILTER_PERCENT, base 0, multiplier 1): a strip of
  half-width `speed.mask_width` along the path holds 100 min(v_clear, v_curv) / v_max (0 = no
  limit elsewhere). Point a Nav2 `SpeedFilter` (`filter_info_topic`) at it; the acceleration
  ramps are left to the controller.
- `<planner>/importance` (OccupancyGrid 0..100, window around the path + `focus.margin`): the
  proximity importance of the lethal cells, for a SLAM / perception node. The steering term
  is in the core API (`steering()`, `importance(..., steer)`), not published.

```yaml
      speed.enabled: true
      speed.v_max: 0.5
      speed.a_acc: 0.5
      speed.a_brake: 0.8
      speed.a_lat: 0.6
      speed.margin: 0.05
      speed.mask_width: 0.3
      focus.publish_importance: true
```
