# conformal-nav

**Keep the line from A to B straight; warp the space instead.**

A path planner built on a complex potential: an ideal flow from a source at A to a sink at
B, with obstacle boundaries as streamlines. The path is one streamline; in the warped frame
it is a straight line.

![idea](img/hero.png)

## Start here

| | |
|---|---|
| [How it works](theory.md) | complex potential, panels, circulation, homotopy class, glossary |
| [Scenarios and benchmarks](scenarios.md) | one property per map, optimal-path yardstick, potential field, MovingAI maps |
| [Interactive demo](demo/index.html) | drag A, B and the obstacles in the browser (screenshot below) |
| [Nav2 plugin](nav2.md) | C++ global planner for ROS 2 Jazzy |
| [Related work](related-work.md) | harmonic potentials, stream functions, homotopy classes |

## Topics

- [Line frame and panel method](line-frame.md)
- [Homotopy class without 2^k enumeration](homotopy.md)
- [Loop-homotopy map: holes, cuts, crossing words](homotopy-map.md)
- [Tightening to a clearance](shorten.md)
- [Speed profile, speed-dependent warp, map importance](speed-focus.md)
- [Live replanning with moving obstacles](live.md)
- [Several robots with assigned goals](multi-robot.md)
- [Surroundings relative to the path](relative-view.md)
- [3D prototype](3d.md)
- [Random benchmark](benchmark.md)

Source: <https://github.com/JonPark0/conformal-nav> (Apache-2.0).

![demo](img/demo.png)
