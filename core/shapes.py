"""2D and 3D geometric shapes represented as dim x N vertex arrays with edges and faces."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np


class Shape2D(NamedTuple):
    """A 2D wireframe shape with vertices (2 x N) and edge index pairs."""

    vertices: np.ndarray
    edges: list[tuple[int, int]]


class Shape3D(NamedTuple):
    """A 3D mesh shape with vertices (3 x N), edge pairs, and face vertex tuples."""

    vertices: np.ndarray
    edges: list[tuple[int, int]]
    faces: list[tuple[int, ...]]


def unit_square() -> Shape2D:
    """Return the 2D unit square [0, 1]^2 as (2 x 4 vertices, edges)."""
    vertices = np.array(
        [
            [0.0, 1.0, 1.0, 0.0],
            [0.0, 0.0, 1.0, 1.0],
        ],
        dtype=np.float64,
    )
    edges = [(0, 1), (1, 2), (2, 3), (3, 0)]
    return Shape2D(vertices=vertices, edges=edges)


def letter_f_2d() -> Shape2D:
    """Return an asymmetric 2D letter F polygon as (2 x 10 vertices, edges)."""
    pts = [
        (0.0, 0.0),
        (0.25, 0.0),
        (0.25, 0.45),
        (0.65, 0.45),
        (0.65, 0.65),
        (0.25, 0.65),
        (0.25, 0.80),
        (0.80, 0.80),
        (0.80, 1.0),
        (0.0, 1.0),
    ]
    vertices = np.array(pts, dtype=np.float64).T
    n = len(pts)
    edges = [(i, (i + 1) % n) for i in range(n)]
    return Shape2D(vertices=vertices, edges=edges)


def house() -> Shape2D:
    """Return a 2D house outline with roof and asymmetric door as (2 x 9 vertices, edges)."""
    pts = [
        (0.0, 0.0),
        (1.0, 0.0),
        (1.0, 0.7),
        (0.5, 1.15),
        (0.0, 0.7),
        (0.2, 0.0),
        (0.2, 0.4),
        (0.45, 0.4),
        (0.45, 0.0),
    ]
    vertices = np.array(pts, dtype=np.float64).T
    edges = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 4),
        (4, 0),
        (4, 2),
        (5, 6),
        (6, 7),
        (7, 8),
    ]
    return Shape2D(vertices=vertices, edges=edges)


def circle(num_points: int = 64, radius: float = 1.0) -> Shape2D:
    """Return a 2D polygon approximation of a circle centered at the origin."""
    if num_points < 3:
        raise ValueError(f"num_points must be at least 3, got {num_points}.")
    if radius <= 0.0:
        raise ValueError(f"radius must be positive, got {radius}.")
    angles = np.linspace(0.0, 2.0 * np.pi, num_points, endpoint=False)
    vertices = np.vstack([radius * np.cos(angles), radius * np.sin(angles)]).astype(np.float64)
    edges = [(i, (i + 1) % num_points) for i in range(num_points)]
    return Shape2D(vertices=vertices, edges=edges)


def grid_lines(
    bounds: tuple[float, float] = (-2.0, 2.0),
    step: float = 1.0,
    points_per_line: int = 21,
) -> Shape2D:
    """Return a 2D coordinate grid of horizontal and vertical lines as (2 x N vertices, edges)."""
    low, high = float(bounds[0]), float(bounds[1])
    if low >= high:
        raise ValueError(f"bounds must satisfy low < high, got {bounds}.")
    if step <= 0.0:
        raise ValueError(f"step must be positive, got {step}.")
    if points_per_line < 2:
        raise ValueError(f"points_per_line must be at least 2, got {points_per_line}.")

    coords = np.arange(low, high + 1e-12 * max(1.0, abs(high)), step, dtype=np.float64)
    line_param = np.linspace(low, high, points_per_line, dtype=np.float64)

    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    edges: list[tuple[int, int]] = []
    offset = 0

    for c in coords:
        # Horizontal line y = c
        xs.append(line_param)
        ys.append(np.full(points_per_line, c, dtype=np.float64))
        edges.extend((offset + i, offset + i + 1) for i in range(points_per_line - 1))
        offset += points_per_line

        # Vertical line x = c
        xs.append(np.full(points_per_line, c, dtype=np.float64))
        ys.append(line_param)
        edges.extend((offset + i, offset + i + 1) for i in range(points_per_line - 1))
        offset += points_per_line

    vertices = np.vstack([np.concatenate(xs), np.concatenate(ys)]).astype(np.float64)
    return Shape2D(vertices=vertices, edges=edges)


def unit_cube() -> Shape3D:
    """Return the 3D unit cube [0, 1]^3 as (3 x 8 vertices, edges, faces)."""
    pts = [
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (1.0, 1.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        (1.0, 0.0, 1.0),
        (1.0, 1.0, 1.0),
        (0.0, 1.0, 1.0),
    ]
    vertices = np.array(pts, dtype=np.float64).T
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]
    faces: list[tuple[int, ...]] = [
        (0, 3, 2, 1),
        (4, 5, 6, 7),
        (0, 1, 5, 4),
        (2, 3, 7, 6),
        (0, 4, 7, 3),
        (1, 2, 6, 5),
    ]
    return Shape3D(vertices=vertices, edges=edges, faces=faces)


def tetrahedron() -> Shape3D:
    """Return a regular 3D tetrahedron centered at the origin as (3 x 4 vertices, edges, faces)."""
    vertices = np.array(
        [
            [1.0, 1.0, -1.0, -1.0],
            [1.0, -1.0, 1.0, -1.0],
            [1.0, -1.0, -1.0, 1.0],
        ],
        dtype=np.float64,
    ) / np.sqrt(3.0)
    edges = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    faces: list[tuple[int, ...]] = [
        (0, 2, 1),
        (0, 1, 3),
        (0, 3, 2),
        (1, 2, 3),
    ]
    return Shape3D(vertices=vertices, edges=edges, faces=faces)


def sphere_mesh(n_lat: int = 12, n_lon: int = 24, radius: float = 1.0) -> Shape3D:
    """Return a UV sphere mesh as (3 x N vertices, edges, faces)."""
    if n_lat < 3:
        raise ValueError(f"n_lat must be at least 3, got {n_lat}.")
    if n_lon < 3:
        raise ValueError(f"n_lon must be at least 3, got {n_lon}.")
    if radius <= 0.0:
        raise ValueError(f"radius must be positive, got {radius}.")

    verts: list[tuple[float, float, float]] = [(0.0, 0.0, float(radius))]
    for i in range(1, n_lat):
        phi = np.pi * i / n_lat
        sin_p = float(np.sin(phi))
        cos_p = float(np.cos(phi))
        for j in range(n_lon):
            theta = 2.0 * np.pi * j / n_lon
            verts.append(
                (
                    float(radius) * sin_p * float(np.cos(theta)),
                    float(radius) * sin_p * float(np.sin(theta)),
                    float(radius) * cos_p,
                )
            )
    south_idx = len(verts)
    verts.append((0.0, 0.0, -float(radius)))
    vertices = np.array(verts, dtype=np.float64).T

    edge_set: set[tuple[int, int]] = set()
    faces: list[tuple[int, ...]] = []

    def _add_edge(a: int, b: int) -> None:
        """Add an undirected edge between vertex indices a and b."""
        edge_set.add((a, b) if a < b else (b, a))

    def _ring_idx(ring: int, lon: int) -> int:
        """Return the vertex index for latitude ring and wrapped longitude step."""
        return 1 + ring * n_lon + (lon % n_lon)

    # North pole cap
    for j in range(n_lon):
        v1 = _ring_idx(0, j)
        v2 = _ring_idx(0, j + 1)
        faces.append((0, v1, v2))
        _add_edge(0, v1)
        _add_edge(v1, v2)

    # Intermediate latitude bands
    for ring in range(n_lat - 2):
        for j in range(n_lon):
            a = _ring_idx(ring, j)
            b = _ring_idx(ring + 1, j)
            c = _ring_idx(ring + 1, j + 1)
            d = _ring_idx(ring, j + 1)
            faces.append((a, b, c, d))
            _add_edge(a, b)
            _add_edge(b, c)
            _add_edge(c, d)
            _add_edge(d, a)

    # South pole cap
    last_ring = n_lat - 2
    for j in range(n_lon):
        v1 = _ring_idx(last_ring, j)
        v2 = _ring_idx(last_ring, j + 1)
        faces.append((south_idx, v2, v1))
        _add_edge(south_idx, v1)
        _add_edge(v1, v2)

    return Shape3D(vertices=vertices, edges=sorted(edge_set), faces=faces)


def letter_f_3d(depth: float = 0.25) -> Shape3D:
    """Return an extruded 3D letter F as (3 x 20 vertices, edges, convex quad faces)."""
    if depth <= 0.0:
        raise ValueError(f"depth must be positive, got {depth}.")

    base_2d = letter_f_2d()
    n = base_2d.vertices.shape[1]
    front = np.vstack([base_2d.vertices, np.zeros((1, n), dtype=np.float64)])
    back = np.vstack([base_2d.vertices, np.full((1, n), float(depth), dtype=np.float64)])
    vertices = np.hstack([front, back])

    edges: list[tuple[int, int]] = []
    edges.extend((i, (i + 1) % n) for i in range(n))
    edges.extend((n + i, n + (i + 1) % n) for i in range(n))
    edges.extend((i, n + i) for i in range(n))

    faces: list[tuple[int, ...]] = [
        # Front cap (partitioned into 3 convex quads)
        (0, 9, 6, 1),
        (6, 9, 8, 7),
        (2, 5, 4, 3),
        # Back cap
        (10, 11, 16, 19),
        (16, 17, 18, 19),
        (12, 13, 14, 15),
    ]
    # Side walls
    faces.extend((i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n))

    return Shape3D(vertices=vertices, edges=edges, faces=faces)
