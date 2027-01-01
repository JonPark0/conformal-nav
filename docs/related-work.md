# Related work

The ingredients are known; this project combines them and puts them on a working Nav2 stack.

| work | idea | relation |
|---|---|---|
| O. Khatib, "Real-time obstacle avoidance for manipulators and mobile robots", IJRR 5(1), 1986 | artificial potential field: attraction to the goal + repulsion from obstacles | the baseline with local minima (`conformal_nav.reference.apf`, scenarios S1, S2) |
| C. Connolly, J. Burns, R. Weiss, "Path planning using Laplace's equation", ICRA 1990 | harmonic potential on a grid, no local minima | same reason to use harmonic functions; here the path is a streamline, not a gradient line, and the field lives on boundary panels |
| J.-O. Kim, P. Khosla, "Real-time obstacle avoidance using harmonic potential functions", IEEE T-RA 8(3), 1992 | harmonic potentials, panel method for obstacles of any shape | closest in technique (panels); no circulation choice / homotopy classes, no line frame |
| E. Rimon, D. Koditschek, "Exact robot navigation using artificial potential functions", IEEE T-RA 8(5), 1992 | navigation functions; diffeomorphisms from complex worlds to sphere worlds | same "transform the space, keep the problem simple" idea |
| A. De Luca, G. Oriolo, "Local incremental planning for nonholonomic mobile robots", ICRA 1994 | vortex fields to circulate around obstacles | circulation as a side choice |
| H. Feder, J.-J. Slotine, "Real-time path planning using harmonic potentials in dynamic environments", ICRA 1997 | harmonic potentials with moving obstacles | live replanning ([live.md](live.md)) |
| S. Waydo, R. Murray, "Vehicle motion planning using stream functions", ICRA 2003 | streamlines of a potential flow with circulation as paths | the closest idea: paths as streamlines, circulation to choose the side |
| S. Bhattacharya, V. Kumar, M. Likhachev, "Topological constraints in search-based robot path planning", Autonomous Robots 33(3), 2012 | homotopy classes via complex analysis (h-signature) in graph search | homotopy classes from complex analysis; here the class is read from a coarse A* path and imposed through the circulation signs |
| K. Daniel, A. Nash, S. Koenig, A. Felner, "Theta*: any-angle path planning on grids", JAIR 39, 2010 | any-angle grid search | baseline |
| P. O'Donnell, T. Lozano-Perez, "Deadlock-free and collision-free coordination of two robot manipulators", ICRA 1989, pp. 484-489 | coordinate two fixed paths by their timing | passing orders in [multi-robot.md](multi-robot.md) |
| G. Sharon, R. Stern, A. Felner, N. Sturtevant, "Conflict-based search for optimal multi-agent pathfinding", Artificial Intelligence 219, pp. 40-66, 2015 | branch on the first conflict between robots | baseline; the fleet search also branches on conflicts, over orders and candidate streamlines |
| J. van den Berg, S. Guy, M. Lin, D. Manocha, "Reciprocal n-body collision avoidance", Robotics Research (STAR 70), pp. 3-19, 2011 | each robot takes half of the avoidance, as linear programs in velocity space | baseline (ORCA) |
| N. Sturtevant, "Benchmarks for grid-based pathfinding", IEEE TCIAIG 4(2), 2012 | MovingAI benchmark maps | external benchmark ([scenarios.md](scenarios.md)) |

## What is specific here

- The **line frame**: the problem is posed relative to the straight line A-B (A = 0, B = 1).
  In free space the answer is that line exactly, and every other path is a streamline of the
  same family.
- **Circulation signs = homotopy class**, chosen explicitly: from a coarse grid path in O(k)
  candidates instead of 2^k ([homotopy.md](homotopy.md)).
- **Factorise once per map**: the boundary system does not depend on A and B, so queries and
  live updates (block elimination for moving obstacles) reuse it ([live.md](live.md)).
- **Speed-dependent warp**: the circulations, i.e. how much each obstacle warps the space, are
  chosen by travel time under speed / acceleration limits ([speed-focus.md](speed-focus.md)).
- A working **Nav2 plugin** (C++), a 3D prototype, and an evaluation against the optimal path,
  the classic potential field and grid planners ([scenarios.md](scenarios.md)).
