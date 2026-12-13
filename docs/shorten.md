# Tightening the streamline (shorter paths in corridors)

The streamline (pre-image of the straight A-B line in the w-plane) answers two questions at once:
which way around every obstacle (homotopy class, chosen by the circulations Gamma_k) and the exact
shape of the path. The shape is the harmonic one: it stays in the middle of corridors and takes
wide turns, which costs 13-19% length against Theta* in corridors and mazes.

`conformal_nav.shorten` (C++: `src/shorten.cpp`) keeps the first answer and replaces the second:
the warp is relaxed until the path is taut.

## Method

1. Signed distance field `s` of the inflated grid (EDT, > 0 in free space).
2. Clearance target along the path:
   - `cap(x) = min(c, 0.8 T(x) - res/2)`, where `T(x)` is the radius of the largest free ball
     containing `x` (local thickness, about the half-width of a passage). Narrow passages lower
     the target, so it is always attainable; 0.8 leaves lateral room so the string does not ride
     the ridge.
   - 1-D Lipschitz envelope along the path (slope 0.5): the target may only rise slowly after a
     narrow gap or near A / B (end points keep the clearance they have).
     Only the passages the path actually goes through matter.
3. String pulling, coarse to fine (node spacing 0.15 -> 0.075 -> 0.0375 m): each iteration moves
   every node to the midpoint of its neighbours (gradient of length), then projects nodes with
   `s < target` along `grad s`.
4. Each level is accepted only if no chord between nodes enters an obstacle (homotopy kept); the
   final level must meet the target on a 1/4-cell resampling. Otherwise the streamline is kept.

Result: straight segments joined by arcs of radius >= c around convex corners, at clearance c
(or the attainable part of it), in the same homotopy class as the streamline.

## Use

```python
PanelPlanner(gmap=gm, shorten=0.2)      # clearance 0.2 m beyond the inflation radius
c, fld, rel = planner.plan(A, B)
c[0].path      # tightened path
c[0].stream    # streamline it came from
```

Nav2: `shorten_clearance` (default 0.2, 0 = off). CLI: 6th argument.

## Trade-off (benchmark maps, path length relative to Theta* per query, medians)

| clearance c [m] | office | random | corridor | maze |
|---|---|---|---|---|
| streamline (off) | 1.024 | 1.011 | 1.104 | 1.139 |
| 0.1 | 1.002 | 1.000 | 1.009 | 1.012 |
| 0.2 | 1.009 | 1.001 | 1.040 | 1.065 |
| 0.3 | 1.015 | 1.001 | 1.062 | 1.130 |

c = 0.2 (default): overall 0.9% longer than Theta* with 1.5x its clearance
(see [benchmark.md](benchmark.md)). Smaller c approaches Theta* but with sharper corners
(max curvature ~1/c).

C++ vs Python with tightening (90 queries): identical success and median length (1.034 x
straight), C++ 0.04 s vs Python 0.27 s median.
