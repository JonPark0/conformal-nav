# Map seen relative to the path

`python3 -m examples.relative_view` (`conformal_nav.relview`).

The planner keeps the A-B line straight and bends space so the path goes around obstacles.
This view does the reverse: the planned path is pulled straight onto A-B, and the whole map
(walls, obstacles, free space) moves with it. The result shows the map as seen from the path.

[warp_view](../examples/warp_view.py) shows only the band of streamlines around the path; its
w-plane collapses every obstacle to a slit. This view keeps obstacles as obstacles.

## 1. Whole-map warp (`relative_warp`)

The view is built from a displacement field D on the grid nodes:

| where | D |
|---|---|
| on the path | (straight position) - (path position); the path point at arclength s goes to A + s/len * (B - A) |
| on the map border | 0: the frame stays put (`--free-border` lets it move) |
| elsewhere | harmonic (Laplace solve on the grid): the smoothest field with those values |

The occupancy cells are drawn on the displaced nodes. The white 0.5 m reference grid shows how
much each region is stretched or squeezed.

![office](img/relative_office.png)
![office gif](img/relative_office.gif)
![corridor](img/relative_corridor.png)

Folded cells (the map overlapping itself) on these maps:

| map | path / straight | folded cells |
|---|---|---|
| office | 1.15 | 0.01% |
| corridor with doors | 1.35 | 0.07% |
| maze | 3.23 | 13% |

The maze path is 3.2 times longer than A-B. Squeezing it onto the segment folds the map, so the
whole-map warp only suits paths of moderate length:

![maze](img/relative_maze.png)

## 2. Unrolled corridor (`unroll`)

For winding paths, a strip of +-1 m around the path is unrolled at its true arclength. Point
(s, n) is at P(s) + n N(s), where N(s) is the path normal smoothed over the strip width. The
result is the corridor as seen by the robot driving along the path: walls on the left above,
walls on the right below. Hatched cells lie beyond the local radius of curvature, where the
strip overlaps itself (1.3% on the maze).

![maze unrolled](img/unrolled_maze.png)
![maze unrolling](img/unrolled_maze.gif)
