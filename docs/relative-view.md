# Surroundings seen relative to the path

`python3 -m examples.relative_view` (`conformal_nav.relview`).

The planner keeps the A-B line straight and bends space so the path goes around obstacles.
This view goes the other way. A strip of +-R (default 1 m) around the planned path is unrolled:
the path becomes a horizontal line at its true length, and the walls and obstacles beside it
come along. Nothing outside the strip is drawn.

- Point (s, n) of the strip is P(s) + n N(s): P is the path at arclength s, N is the left unit
  normal smoothed along the path over R, so the strip bends gently in tight turns.
- Above the line is the left side of the robot, below it the right side.
- Where n * kappa >= 1 (beyond the radius of curvature of the smoothed frame), the strip
  overlaps itself. These samples are hatched.
- Long paths wrap over several rows of 14 m.

| map | path length | x straight | overlap |
|---|---|---|---|
| office | 11.8 m | 1.15 | 0.0% |
| corridor with doors | 14.7 m | 1.35 | 0.0% |
| maze | 41.6 m | 3.23 | 1.3% |

![office](img/relative_office.png)
![corridor](img/relative_corridor.png)
![maze](img/relative_maze.png)
![maze unrolling](img/relative_maze.gif)

[warp_view](https://github.com/JonPark0/conformal-nav/blob/main/examples/warp_view.py) shows the field's own coordinates (streamlines x
equipotentials) around the path; there, obstacles collapse to slits. This view keeps them as
they are.
