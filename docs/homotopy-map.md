# Loop-homotopy map

`conformal_nav.homotopy_map.HomotopyMap` turns a closed occupancy grid into a map on
which every path and every loop has an exact topological label.

![homotopy map](img/homotopy_map.png)

`python3 -m examples.homotopy_map` -> `out/homotopy_map.png`

## From the grid to the map

1. **Free component.** The connected free region of a seed point (inflated grid).
2. **Holes.** Obstacle components enclosed by that region. An obstacle that touches
   the room wall merges with the outer boundary and makes no loop. Islands smaller
   than `min_area` (m^2) can be left out (sensor noise).
3. **Representative points.** `c_k` = the cell deepest inside hole k. The free space
   is topologically the plane minus the points `c_1 .. c_n`.
4. **Cuts.** A ray from every `c_k` in one common direction `d` (slightly off the grid
   axes). Parallel rays never meet, so the region minus the cuts is simply connected.

## Labels

| quantity | method | meaning |
|---|---|---|
| crossing word | `word(path)` | signed ray crossings in order, `+k` counter-clockwise about `c_k`, adjacent `k, -k` cancelled. Two paths with the same ends are homotopic iff their words are equal. |
| homology | `homology(path)` | net crossings per hole (the H-signature). Coarser: ignores the order. |
| contractible | `contractible(loop)` | the loop's word is empty |
| grouping | `classes(paths)` | `{word: [indices]}` |
| class search | `representatives(A, B, k)` | shortest path of each of the k shortest classes: one Dijkstra on the coarse grid lifted to (cell, crossings per hole), each count in [-max_turns, max_turns] |

## Complex field

On the cut region the branch

    F_k(z) = log(z - c_k),   arg measured from d in [0, 2 pi)

is single valued and jumps by `2 pi i` across cut k (right panel: the sum of the
arguments in turns, a step of 1 at every cut). `field(z)` evaluates it,
`field_grid()` stores it for every cell (NaN off the free component), and
`winding(path)` integrates `dz / (z - c_k)`: the imaginary part over `2 pi` is the
number of turns about `c_k`, an integer for closed loops. This is the same function
whose multi-valuedness the circulation `Gamma_k` of the planner uses.

## In the planner: `PanelPlanner(homotopy="map")`

1. `representatives(A, B, k=classes)` gives the k shortest classes.
2. For each class path, `homotopy_signs` turns it into a sign pattern of `Gamma`
   (same as the hybrid mode does with one coarse A* path), traced at three magnitudes
   and two exit angles.
3. Every valid streamline gets its crossing word (`Candidate.word`). The refinement
   seeds are the best candidates of *different words*, not of different sign patterns.
4. `planner.last_classes`: best valid streamline of each class, cheapest first.

The figure above is this mode on the office map: one streamline per class. The sign
enumeration (`homotopy="enumerate"`) on the same query returns 11 valid sign patterns,
and the map puts all 11 in one class (`+2`): a sign forces a side only for holes near
the streamline; for distant holes it changes the shape, not the class.

| office, A -> B | time | best length | valid candidates | distinct classes |
|---|---|---|---|---|
| `hybrid` | 0.33 s | 11.97 m | 45 | 3 |
| `enumerate` | 1.24 s | 11.81 m | 47 | 2 |
| `map` (6 classes) | 0.58 s | 11.96 m | 67 | 6 |

Scenario ladder, length / optimal (hybrid -> map): S1 1.027 -> 1.026, S2 1.051 -> 1.046,
S3 1.156 -> 1.160, S4 1.063 -> **1.029**, S5 1.095 -> 1.090, S6 1.163 -> 1.163; all
solved in both modes. S4 (12 pillars) is slower with `map` (3.1 s vs 1.5 s): the
lifted graph tracks 6 holes, 3^6 layers.

## Limits

- Classes depend on the inflation radius: a gap that closes merges two holes.
- `representatives` separates classes by homology (net crossings), on a 0.2 m grid
  and with at most `max_turns` turns per hole. The graph has cells x (2 max_turns + 1)^n
  nodes, so with many holes only those nearest the A-B segment are tracked
  (`max_nodes`, listed in `hm.tracked`). Office: 4 holes, 1.8 s.
- Doors that open and close change the topology: build one map per state.
