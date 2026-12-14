# How it works

The planner never bends the line from A to B. It bends the space around it so that the line
avoids every obstacle, then maps the line back. In practice this is an ideal (potential) flow
from a source at A to a sink at B: the path is one of its streamlines.

![idea](img/hero.png)

## 1. Complex potential

Points of the plane are complex numbers z = x + iy. In the free space we build an analytic
function, the **complex potential**

```
w(z) = Phi(z) + i Psi(z)
```

- Phi is the velocity potential, Psi the stream function; both are harmonic
  (Laplace's equation), and Psi = const are the streamlines.
- The velocity of the flow is `v = conj(dw/dz)`.
- Where dw/dz != 0 the map z -> w is **conformal** (it keeps angles). In the w-plane the
  streamlines are horizontal straight lines.

So "a straight line in the w-plane" = "a streamline in the real plane". That is the warp.

## 2. Source at A, sink at B: the line frame

In the line frame `zeta = (z - A) / (B - A)` (A -> 0, B -> 1; [line-frame.md](line-frame.md)):

```
w_ss(zeta) = log(zeta) - log(zeta - 1),   Psi_ss = arg(zeta / (1 - zeta))
```

Its streamlines are the circular arcs through A and B; the segment A-B itself is one of them.
In empty space the planner therefore returns the straight line exactly (scenario S0).

## 3. Obstacles: boundaries become streamlines

An obstacle must not be crossed by the flow, so its boundary must be a streamline
(Psi = constant on it). Each boundary is cut into short straight **panels** carrying a
vortex sheet of unknown strength; one linear solve makes every boundary a streamline
([line-frame.md](line-frame.md)).

That leaves one free number per free-standing obstacle (a "hole" in the free space): its
**circulation Gamma_k**.

- sign of Gamma_k: which side the path passes (above / below in the line frame). The set of
  signs is the **homotopy class** of the path.
- magnitude |Gamma_k|: how wide the detour is.

Walls connected to the outer boundary need no circulation.

## 4. Choosing one streamline

With the circulations fixed, every streamline that leaves A at an **exit angle theta** ends
at B (the flow has nowhere else to go). Each theta is one horizontal line
`Psi = Psi(A) + theta` of the w-plane; the path is traced along it by predictor-corrector
continuation (Newton back onto the level set at each step).

The planner searches over (signs, magnitudes, theta):

1. **Homotopy class**: from a coarse grid A* path. The side of every hole is read with an
   even-odd parity test, which gives O(k) candidates instead of 2^k sign patterns
   ([homotopy.md](homotopy.md)).
2. **Magnitudes and exit angle**: a small batch, then random refinement around the best.
3. **Cost**: length + curvature, or travel time under speed / acceleration limits
   ([speed-focus.md](speed-focus.md)).
4. Optional **tightening**: the path is pulled taut in its homotopy class with a minimum
   clearance ([shorten.md](shorten.md)).

## 5. Why no local minima

Phi and Psi are harmonic, and a harmonic function has no maximum or minimum inside the free
space (maximum principle). A flow line cannot stop in a dead end the way gradient descent on
an artificial potential field does: U-shaped traps are not traps (scenario S2,
[scenarios.md](scenarios.md)). The only places where the velocity vanishes are isolated
stagnation points on obstacle boundaries, and the tracer steps over them.

## 6. Straightened pictures

| picture | what is straight | used in |
|---|---|---|
| w-plane (Phi, Psi) | every streamline, exactly | `examples/warp_view.py` |
| strip unrolled along the path (s, n) | the chosen path; the surroundings are bent | `examples/relative_view.py`, `examples/hero.py` |
| strip with time on the horizontal axis | the path, stretched where the robot is slow | `examples/slam_focus.py` |

## 7. Other solvers in this repository

### Grid Laplace solver (`conformal_nav.grid`)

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

### Analytic model (`conformal_nav.analytic`)

Circles only, in closed form: source / sink + circle-theorem doublets + vortices, with a
complex warp kappa (arg = push direction, |kappa| = strength). `python3 -m examples.demo_analytic`.

### Space-warp view

`python3 -m examples.warp_view` -> `out/warp/`: the streamline x equipotential mesh around the
best path in the physical plane, the same mesh straightened (path = straight line, obstacles =
slits) and a morph GIF.

![warp](img/warp_office.png)

## Glossary

| term | meaning |
|---|---|
| A, B | start and goal |
| line frame | complex coordinate zeta = (z - A)/(B - A): A = 0, B = 1 |
| w-plane | (Phi, Psi) coordinates; streamlines are horizontal lines |
| streamline | curve Psi = const; the planned path is one |
| panel | short straight piece of an obstacle boundary carrying a vortex sheet |
| hole | free-standing obstacle (not connected to the outer walls) |
| circulation Gamma_k | free parameter of hole k: sign = side, magnitude = detour width |
| homotopy class | which side of every hole the path passes |
| exit angle theta | direction in which the streamline leaves A; one per horizontal line of the w-plane |
| tightening | shortest path in the same homotopy class with clearance >= c |
| stretch | v_max / v: how much the time axis stretches the path at a point |
