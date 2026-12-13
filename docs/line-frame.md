# Line-frame panel planner: 1-D arrays and hierarchical complex frames

`conformal_nav.panel` + `conformal_nav.frames`

## 1. Can everything be computed with 1-D arrays, around the straight line?

Yes, by moving all unknowns onto obstacle boundaries (a panel method) and computing
the path as a level set in the frame of the A-B line.

| data | shape | meaning |
|---|---|---|
| `mid`, `h` | (P,) complex | panel midpoints and half-vectors (local frames) |
| `gamma` | (P,) real | vortex strength per panel |
| path | (n,) complex | continuation points of the streamline |

No domain grid is built. The only 2-D object is the dense (P+N)x(P+N) boundary system,
solved once per query (P ~ 300 panels for the office map, ~900 for a maze); it could be
replaced by a matrix-free iterative solve to keep memory 1-D as well.

The path is one horizontal line of the w-plane, `Psi = Psi(A) + theta` (`theta` = exit angle):
- predictor: step along the velocity
- corrector: 2 Newton steps back onto the exact level set (Psi drift ~1e-9)
- step size adapts to the distance to the nearest panel; all candidates are traced as one batch

### Strict 1-D form d(s)

`LineFrameField.to_offset(path)` returns `(s, d)`: distance along A-B and lateral offset.
When `s` is monotone the path is a graph `d(s)` over the straight line, i.e. a Frenet-style
offset array. This holds for open maps; detours that go backwards (U-traps, mazes) are not
graphs over the line, which is why the general tracer uses arc length instead.

## 2. Global > Complex > Local frames

Every frame is a complex affine map `parent = origin + axis * local`; `axis` holds rotation
and scale in one number, so a frame change is one multiply-add and derivatives only pick up
the constant factor `1/axis`.

| level | frame | what becomes simple |
|---|---|---|
| Global | map coordinates | occupancy grid / polygons |
| Complex | `Frame.line(A, B)`: A -> 0, B -> 1 | source/sink pair is `log(zeta/(1-zeta))`; `Psi_ss = 0` on the A-B segment; scale- and rotation-free |
| Local | `Frame.segment(p, q)`: panel -> [-1, 1] | each panel's influence is one closed form in `t` |

Per panel (local `t`, half-vector `h`):

```
psi = -|h|/(2 pi) [ 2 ln|h| + Re((t+1)Log(t+1) - (t-1)Log(t-1)) - 2 ]
dw/dzeta = -i |h| / (2 pi h) [ Log(t+1) - Log(t-1) ]
```

Far panels (|t| > 3) use the multipole series instead (no complex logarithm):

```
Log(t+1) - Log(t-1) = 2 (1/t + 1/(3t^3) + 1/(5t^5))
I(t) = 2 ln|t| - Re(1/(3t^2) + 1/(10t^4))
```

## 3. Boundary system

- Unknowns: one strength per panel, one stream-function constant per body
- Equations:
  - `Psi(mid_j) = c_body(j)`: each obstacle boundary is a streamline
  - `sum gamma_j L_j = Gamma_k` per obstacle: circulation, i.e. side / homotopy class
- The room boundary is one more body with zero circulation
- The branch cut of the source/sink pair lies on the real axis outside [0, 1]; boundary values
  are unwrapped along each loop, and the tracer wraps residuals by 2 pi

The solution is linear in Gamma: one LU factorisation per query; every candidate is
`g0 + Gamma @ gk`.

## 4. Search

1. Sign combinations of Gamma for obstacles near the A-B line
2. Adaptive relevance: if every candidate fails, obstacles the failed paths ran into are added
3. Two batched refinement rounds over |Gamma| and exit angle theta
4. Output: arclength cubic spline through the exact continuation points, checked against
   polygons and the inflated grid

## 5. Space-warp view

`python3 -m examples.warp_view` traces the neighbouring streamlines (exit angles
theta* +- d) and the equipotentials Phi = const around the best path:

- left: that curvilinear mesh in the physical plane
- right: the same mesh as a rectangle (w-plane). The path is the straight centre line, and
  obstacles collapse to slits (black), because every obstacle boundary is itself a streamline.
- GIF: morph between the two

![office](img/warp_office.png)
![corridor](img/warp_corridor.png)
![maze](img/warp_maze.png)

![office morph](img/warp_office.gif)
