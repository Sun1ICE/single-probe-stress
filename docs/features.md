# Geometry features

[Back to the project](../README.md) / [Mesh interface](mesh.md)

The input to [`encode`](../single_probe/encoding.py) is a conforming triangle mesh with ordered outer vertices and boundary masks. Each material node has 108 real entries. Each directed edge has 16 more. Loads enter the model separately. The encoder uses no material response, family identifier or fitted hole parameters.

## Coordinate convention

Channel numbers start at one, as in Supplementary Section S2.2 and Table S6. The code indexes the four corners from zero. Thus `v0, v1, v2, v3` correspond to `P1, P2, P3, P4` in the paper. Side `j` connects corner `j` to the next corner modulo four. Its length is `L_j`. Side 1 carries the force and side 3 is clamped.

Express each node position `x` in millimeters in the clamp frame. The origin is the midpoint of the clamp. The first axis points into the plate normal to the clamp. The second points from `v0` to `v3`. Reversing the corner list reverses the second axis.

For each side let `h_j` be the nonnegative inward distance to its supporting line. For each corner let `w_j = x - v_j` and `r_j = ||w_j||`. Set `b = max(h_0 + h_2, 1)` and `a = (v1 + v2)/2 - x`. Flatten planar vectors as normal component followed by tangential component.

## Node channels 1 through 61

| Channels | Count | Raw values in order |
|---|---:|---|
| 1-2 | 2 | Local position `x / 100` |
| 3-6 | 4 | `h_j / 100` |
| 7-10 | 4 | `exp(-h_j / 12)` |
| 11-14 | 4 | `r_j / 150` |
| 15-18 | 4 | `10 / (r_j + 10)` |
| 19-26 | 8 | `w_j / (r_j + 1)`, one pair per corner |
| 27-29 | 3 | Indicators for clamp, loaded side and outer corner |
| 30-31 | 2 | `6 a (h_0 - h_2) L_1 / b^3` |
| 32 | 1 | `L_1 / b` |
| 33-40 | 8 | Four corner vectors divided by 100 |
| 41-44 | 4 | Four side lengths divided by 150 |
| 45-46 | 2 | Unit vector from `v1` to `v2` |
| 47-48 | 2 | Loaded and clamped node counts divided by 15 |
| 49 | 1 | Vertex degree divided by 6 |
| 50-60 | 11 | Arithmetic means of incoming edge channels 2-12 |
| 61 | 1 | Hole-boundary indicator |

The first 32 entries vary with the node. Entries 33-48 are shared by all nodes of the plate.

## Contour channels 62 through 108

Treat local planar vectors as complex numbers. Every complex feature contributes its real part first and its imaginary part second. The inner polygons are oriented counterclockwise in this frame. Each panel points from a vertex to its successor. Its outward polygon normal is the panel unit tangent rotated clockwise by 90 degrees.

| Channels | Count | Construction |
|---|---:|---|
| 62-68 | 7 | Signed turning angle at a hole vertex and complex powers `b, b^2, b^4` of the unit normal bisector. These entries vanish away from the hole rims. |
| 69-81 | 13 | Sum over holes of `w, w^2, w^3` and the complex quantities `wu, wu^2, wu^3, wu^4, w^2 u^4` defined below. |
| 82-83 | 2 | `exp(-g/8)` and `15/(15+g)` for exact nearest segment distance `g` |
| 84-95 | 12 | Panel sums at 6 mm |
| 96-107 | 12 | Panel sums at 20 mm |
| 108 | 1 | Sum over panels of `length * exp(-distance_to_midpoint^2 / (2 * 40^2)) / 100` |

For channels 69-81 let `s` be polygon area divided by pi and `r` the vector from polygon centroid to the node. Then `w = s / (|r|^2 + s/4)` and `u = r / sqrt(|r|^2 + s/4)`.

For the two panel scales let `r` run from panel midpoint to node, `m` be the outward panel normal, `l` the panel length, and `a` the chosen scale. Use

```text
D = a^2 + |r|^2
w = l a^3 / (pi D^2)
f = Re(r conjugate(m)) l / (pi D)
u = r / sqrt(D)
```

At each scale, sum the two real entries `w, f` and five complex entries `wm, wm^2, wm^4, fu^2, fu^4` over all panels of all holes. This pooling keeps the width independent of the number and order of holes.

## Directed edges

Let `(u,v)` be the unit vector from the receiver to the sender, `l` the edge length and `c` the incident triangle count. For each incident triangle, take the opposite vertex minus the edge midpoint as `delta` and the absolute perpendicular height as `h`. Average these triangle descriptors before writing channels 9-12.

| Channels | Values |
|---|---|
| 1-5 | `1, u, v, u^2 - v^2, 2uv` |
| 6-8 | `(l-10)/3, 2-c, 10/l-1` |
| 9-12 | Two components of `delta/l`, then `h/l` and the cotangent of the opposite angle |
| 13-14 | Sender and receiver hole indicators |
| 15-16 | Channels 4 and 5 multiplied by channel 12 |

The contour GNN multiplies the learned edge gates by the reciprocal receiver degree. Each low-rank integral uses the sum of incident triangle areas per vertex, normalized to unit total on that plate.

## Scaling and masks

[Batch preparation](../single_probe/graphs.py) estimates each node channel's mean and population standard deviation from the selected training nodes in both endpoint orders. It floors each standard deviation at 0.02, subtracts the mean, divides and clips to the interval [-12, 12]. The same statistics apply to validation, test and user meshes.

The network controls mask standardized values. The `mask` contour model and each `basic_*` model keep channels 1-61. The `local` model adds 62-68 and 82-83. The `centroid` model keeps 1-83. The `free94` low-rank operator excludes 47-60. Zeroing raw contour entries before standardization would produce different inputs.
