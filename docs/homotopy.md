# Homotopy class without 2^k enumeration

`PanelPlanner(homotopy="hybrid")` (default), C++ `PlannerParams::hybrid`, plugin
`hybrid_homotopy`.

## Problem

The streamline field is linear in the circulations Gamma_k, one per hole. The sign of Gamma_k
decides which side of hole k the path passes, i.e. the homotopy class. Enumerating the signs of
the k holes near the A-B line takes 2^k traces. With 12 pillars near the line that is 4096
traces and about 55 s in Python.

## Hybrid

1. Coarse path: 8-connected grid A* on the (inflated) occupancy grid, O(N log N) in the number
   of cells. Maps given as polygons are rasterised at half the panel length.
2. Signs (`homotopy_signs`), O(holes x path length). In the line frame (A = 0, B = 1), the
   coarse path is closed back along the segment B -> A. For a point p inside hole k:
   - enclosed = the loop encloses p (even-odd parity of crossings),
   - the path passes above p iff (p below the line and not enclosed) or (p above the line
     and enclosed),
   - Gamma_k = -1 (passes above) or +1 (below). Calibrated: in the line frame a positive
     circulation sends the streamline below the hole.

   Only holes that are enclosed, or within 4 panel lengths of the path or the A-B segment, get
   a sign; the others keep Gamma = 0.
3. One batch of candidates:
   - the A* class at magnitudes 0.4, 1, 2.2, with exit angles 0 and the coarse path's initial
     heading;
   - its k neighbouring classes (one sign flipped) at magnitudes 0.6 and 1.6.

   Total: at most 6 + 2k traces, not 2^k. The neighbours matter because the shortest grid path
   is not always in the best class for a smooth path (for example, which way around a long wall).
4. Refinement as before (magnitudes, exit angle). The seeds are the best valid candidates of
   different classes.
5. Fallback: if none of these is valid, the 2^k enumeration of the holes near A-B runs (in C++
   capped at 10 holes).

## Results

`python3 -m examples.homotopy_scaling`: 14 x 6 m room, n pillars along the A-B line,
2 seeds each, medians.

| pillars n | hybrid time [s] | enumerate time [s] | hybrid length / straight | enumerate length / straight |
|---|---|---|---|---|
| 2 | 0.20 | 0.64 | 1.009 | 1.009 |
| 4 | 0.21 | 0.74 | 1.013 | 1.012 |
| 6 | 0.28 | 2.31 | 1.028 | 1.028 |
| 8 | 1.01 | 3.15 | 1.027 | 1.029 |
| 10 | 0.89 | 11.79 | 1.030 | 1.030 |
| 12 | 1.48 | 54.75 | 1.035 | 1.028 |
| 16 | 0.54 | - | 1.036 | - |
| 20 | 2.77 | - | 1.042 | - |
| 24 | 2.78 | - | 1.040 | - |

![scaling](img/homotopy_scaling.png)

On the benchmark maps ([benchmark.md](benchmark.md)), which have few holes near A-B:

| | panel_enum | panel (hybrid) |
|---|---|---|
| length / straight (all) | 1.059 | 1.053 |
| length / straight (corridor) | 1.454 | 1.359 |
| time [s] (all, median) | 0.233 | 0.238 |

In the corridor map the coarse A* path also sees the door frames away from the A-B line, which
the enumeration only reaches through its adaptive relevance step.

C++ (`examples/cpp_crosscheck.py`, 90 queries): median length 1.052 vs Python 1.053,
0.045 s per query. The gtest `Hybrid.ManyPillarsNoEnumeration` (16 pillars, 2^16 classes)
plans in 0.26 s with 74 candidates.

## Total cost per query

| step | cost |
|---|---|
| coarse A* | O(N log N), N grid cells |
| signs | O(holes x path) |
| panel system | O(P^3) once per map (cached, independent of A and B), O(P^2) per query |
| traces | (6 + 2k + refinement) x steps x O(P) |

No step is exponential in the number of obstacles.

## Exact classes from the map

`PanelPlanner(homotopy="map")` takes the k shortest homotopy classes from the
[loop-homotopy map](homotopy-map.md) instead of one coarse A* path, and labels every
candidate with its class, so duplicates of a class are dropped.
