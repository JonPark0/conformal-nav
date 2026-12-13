# conformal-nav

Complex-potential space-warping path planner.

- w-plane: path = straight line Psi = const (never deformed)
- physical plane: pre-image of that line = streamline of a harmonic flow (source at A, sink at B)
- obstacles: circle-theorem doublets (+ multi-obstacle coupling by iteration)
- controls
  - `Obstacle.gamma`: circulation. sign = side (homotopy class), magnitude = detour width
  - `Warp(point, kappa)`: user push. arg(kappa) = direction, |kappa| = strength
- `plan()`: enumerate 2^N sign combos x gamma magnitudes, cost = length + curvature, collision check

## Run

```
pip install numpy matplotlib pytest
python3 -m pytest -q
python3 -m examples.demo_analytic   # -> out/*.png
```

## Known limits

- Obstacles are circles (inflated). Arbitrary shapes need numeric Laplace solve on a costmap.
- Multi-obstacle boundaries are approximate streamlines -> explicit clearance check.
- 2^N enumeration -> restrict to obstacles in a corridor around A-B.
- Not length-optimal; gamma/kappa can be optimized as continuous variables.
