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

## What it shows about the planner

On the office map the panel planner with `homotopy="enumerate"` returns 11 valid sign
patterns of `Gamma`. The map puts all 11 in **one** homotopy class (`+2`, below the
U-trap), while the class search finds 6 classes between A and B (11.7 m to 14.3 m). A circulation sign only
pushes the streamline to one side of a hole when the hole lies near the streamline;
for distant holes it changes the shape, not the class. Use `classes` to drop
duplicates, and `representatives` to seed classes the sign enumeration misses.

## Limits

- Classes depend on the inflation radius: a gap that closes merges two holes.
- `representatives` separates classes by homology (net crossings), on a 0.2 m grid
  and with at most `max_turns` turns per hole. The graph has cells x (2 max_turns + 1)^n
  nodes, so with many holes only those nearest the A-B segment are tracked
  (`max_nodes`, listed in `hm.tracked`). Office: 4 holes, 1.8 s.
- Doors that open and close change the topology: build one map per state.
