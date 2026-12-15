"""3D Plotly visualization for linear transformations, null space, and range."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import plotly.graph_objects as go

from core.analysis import TOL, rank_nullity_report


def _triangulate_faces(
    faces: Sequence[tuple[int, ...]],
) -> tuple[list[int], list[int], list[int]]:
    """Convert polygon face tuples into (i, j, k) triangle index lists for Plotly Mesh3d."""
    tri_i: list[int] = []
    tri_j: list[int] = []
    tri_k: list[int] = []
    for face in faces:
        if len(face) < 3:
            continue
        v0 = int(face[0])
        for idx in range(1, len(face) - 1):
            tri_i.append(v0)
            tri_j.append(int(face[idx]))
            tri_k.append(int(face[idx + 1]))
    return tri_i, tri_j, tri_k


def _edges_to_xyz(
    vertices: np.ndarray,
    edges: Sequence[tuple[int, int]],
) -> tuple[list[float | None], list[float | None], list[float | None]]:
    """Build None-separated x, y, z coordinate lists for Plotly Scatter3d line traces."""
    xs: list[float | None] = []
    ys: list[float | None] = []
    zs: list[float | None] = []
    for a, b in edges:
        xs.extend([float(vertices[0, a]), float(vertices[0, b]), None])
        ys.extend([float(vertices[1, a]), float(vertices[1, b]), None])
        zs.extend([float(vertices[2, a]), float(vertices[2, b]), None])
    return xs, ys, zs


def _add_shape_mesh_and_edges(
    fig: go.Figure,
    vertices: np.ndarray,
    edges: Sequence[tuple[int, int]],
    faces: Sequence[tuple[int, ...]],
    color: str,
    face_opacity: float,
    edge_color: str,
    edge_width: int,
    name: str,
    show_markers: bool = True,
) -> None:
    """Add semi-transparent Mesh3d faces and Scatter3d wireframe edges for a 3D shape."""
    tri_i, tri_j, tri_k = _triangulate_faces(faces)
    if tri_i:
        fig.add_trace(
            go.Mesh3d(
                x=vertices[0].tolist(),
                y=vertices[1].tolist(),
                z=vertices[2].tolist(),
                i=tri_i,
                j=tri_j,
                k=tri_k,
                color=color,
                opacity=face_opacity,
                flatshading=True,
                name=name,
                showlegend=False,
                hoverinfo="skip",
            )
        )

    ex, ey, ez = _edges_to_xyz(vertices, edges)
    fig.add_trace(
        go.Scatter3d(
            x=ex,
            y=ey,
            z=ez,
            mode="lines+markers" if show_markers else "lines",
            line={"color": edge_color, "width": edge_width},
            marker={"color": edge_color, "size": 2} if show_markers else None,
            name=name,
        )
    )


def _add_arrow_3d(
    fig: go.Figure,
    vec: np.ndarray,
    label: str,
    color: str,
    cone_size: float,
    legendgroup: str | None = None,
    showlegend: bool = True,
    show_text: bool = True,
    line_width: int = 6,
    dash: str = "solid",
    marker_symbol: str = "circle",
    marker_size: int = 4,
) -> None:
    """Draw a 3D vector arrow from the origin with a Cone tip and optional text label."""
    vx, vy, vz = float(vec[0]), float(vec[1]), float(vec[2])
    norm = float(np.linalg.norm(vec))
    is_zero = norm <= TOL

    fig.add_trace(
        go.Scatter3d(
            x=[0.0, vx] if not is_zero else [0.0],
            y=[0.0, vy] if not is_zero else [0.0],
            z=[0.0, vz] if not is_zero else [0.0],
            mode="lines+markers" if not is_zero else "markers",
            line={"color": color, "width": line_width, "dash": dash},
            marker={
                "color": color,
                "size": marker_size if not is_zero else max(marker_size, 6),
                "symbol": marker_symbol,
            },
            name=label,
            legendgroup=legendgroup,
            showlegend=showlegend,
            hovertemplate=f"{label}: ({vx:.3f}, {vy:.3f}, {vz:.3f})<extra></extra>",
        )
    )

    if is_zero:
        if show_text:
            fig.add_trace(
                go.Scatter3d(
                    x=[0.0],
                    y=[0.0],
                    z=[0.0],
                    mode="text",
                    text=[f"{label} = 0"],
                    textposition="top center",
                    textfont={"color": color, "size": 12},
                    showlegend=False,
                    hoverinfo="skip",
                )
            )
        return

    ux, uy, uz = vx / norm, vy / norm, vz / norm
    fig.add_trace(
        go.Cone(
            x=[vx],
            y=[vy],
            z=[vz],
            u=[ux],
            v=[uy],
            w=[uz],
            sizemode="absolute",
            sizeref=cone_size,
            anchor="tip",
            showscale=False,
            colorscale=[[0.0, color], [1.0, color]],
            hoverinfo="skip",
            showlegend=False,
        )
    )

    if show_text:
        fig.add_trace(
            go.Scatter3d(
                x=[vx * 1.08],
                y=[vy * 1.08],
                z=[vz * 1.08],
                mode="text",
                text=[label],
                textfont={"color": color, "size": 12},
                showlegend=False,
                hoverinfo="skip",
            )
        )


def _compute_3d_bounds(
    coord_samples: Sequence[np.ndarray],
    min_half_span: float = 1.4,
) -> tuple[list[float], list[float], list[float], float]:
    """Compute padded per-axis ranges and a representative half-span for 3D scene framing."""
    pts = np.hstack(coord_samples)
    mins = np.min(pts, axis=1)
    maxs = np.max(pts, axis=1)
    spans = maxs - mins
    half_span = max(0.5 * float(np.max(spans)) * 1.25, min_half_span)

    ranges: list[list[float]] = []
    for axis_idx in range(3):
        center = 0.5 * float(mins[axis_idx] + maxs[axis_idx])
        axis_half = max(0.5 * float(spans[axis_idx]) * 1.25, 0.75)
        ranges.append([center - axis_half, center + axis_half])

    return ranges[0], ranges[1], ranges[2], half_span


def _apply_3d_layout(
    fig: go.Figure,
    x_range: list[float],
    y_range: list[float],
    z_range: list[float],
    title: str | None = None,
    height: int = 560,
) -> None:
    """Apply dark theme, equal aspectmode='data', draggable camera, and bottom legend."""
    axis_style = {
        "showgrid": True,
        "gridcolor": "rgba(255, 255, 255, 0.1)",
        "zeroline": True,
        "zerolinecolor": "rgba(255, 255, 255, 0.4)",
        "zerolinewidth": 2,
        "backgroundcolor": "rgba(17, 24, 39, 0.5)",
    }
    layout_kwargs: dict[str, object] = {
        "template": "plotly_dark",
        "height": height,
        "margin": {"l": 10, "r": 10, "t": 60 if title else 25, "b": 70},
        "legend": {"orientation": "h", "yanchor": "top", "y": -0.04, "xanchor": "center", "x": 0.5},
        "scene": {
            "aspectmode": "data",
            "dragmode": "orbit",
            "xaxis": {**axis_style, "range": x_range, "title": "x"},
            "yaxis": {**axis_style, "range": y_range, "title": "y"},
            "zaxis": {**axis_style, "range": z_range, "title": "z"},
        },
    }
    if title is not None:
        layout_kwargs["title"] = {"text": title, "x": 0.02, "xanchor": "left"}
    fig.update_layout(**layout_kwargs)


def make_3d_figure(
    vertices: np.ndarray,
    edges: Sequence[tuple[int, int]],
    faces: Sequence[tuple[int, ...]],
    A: np.ndarray,
    show_basis: bool = True,
    show_original: bool = True,
) -> go.Figure:
    """Create a dark-themed 3D Plotly figure showing original/transformed shapes and basis arrows."""
    verts = np.asarray(vertices, dtype=np.float64)
    mat = np.asarray(A, dtype=np.float64)

    if verts.ndim != 2 or verts.shape[0] != 3 or verts.shape[1] == 0:
        raise ValueError(f"vertices must have shape (3, N) with N > 0, got {verts.shape}.")
    if mat.shape != (3, 3):
        raise ValueError(f"Transformation matrix A must be 3x3, got shape {mat.shape}.")
    if not (np.all(np.isfinite(verts)) and np.all(np.isfinite(mat))):
        raise ValueError("Shape vertices and matrix A must contain only finite numbers.")

    transformed = mat @ verts
    samples: list[np.ndarray] = [transformed, np.zeros((3, 1), dtype=np.float64)]
    if show_original:
        samples.append(verts)
    if show_basis:
        samples.append(mat)
    x_range, y_range, z_range, half_span = _compute_3d_bounds(samples)
    cone_size = max(0.08 * half_span, 0.12)

    fig = go.Figure()

    if show_original:
        _add_shape_mesh_and_edges(
            fig,
            verts,
            edges,
            faces,
            color="#9ca3af",
            face_opacity=0.14,
            edge_color="rgba(156, 163, 175, 0.5)",
            edge_width=2,
            name="Original shape",
            show_markers=False,
        )

    _add_shape_mesh_and_edges(
        fig,
        transformed,
        edges,
        faces,
        color="#3b82f6",
        face_opacity=0.42,
        edge_color="#3b82f6",
        edge_width=4,
        name="Transformed shape",
        show_markers=True,
    )

    if show_basis:
        _add_arrow_3d(fig, mat[:, 0], "A·e1", "#f97316", cone_size)
        _add_arrow_3d(fig, mat[:, 1], "A·e2", "#a855f7", cone_size)
        _add_arrow_3d(fig, mat[:, 2], "A·e3", "#14b8a6", cone_size)

    _apply_3d_layout(fig, x_range, y_range, z_range)
    return fig


def _add_3d_line_subspace(
    fig: go.Figure,
    direction: np.ndarray,
    extent: float,
    color: str,
    name: str,
) -> None:
    """Draw a 1D subspace line through the origin in 3D."""
    p0 = -extent * direction
    p1 = extent * direction
    fig.add_trace(
        go.Scatter3d(
            x=[float(p0[0]), float(p1[0])],
            y=[float(p0[1]), float(p1[1])],
            z=[float(p0[2]), float(p1[2])],
            mode="lines",
            line={"color": color, "width": 5},
            name=name,
        )
    )


def _add_3d_plane_subspace(
    fig: go.Figure,
    basis_2col: np.ndarray,
    extent: float,
    color: str,
    name: str,
) -> None:
    """Draw a semi-transparent 2D plane mesh spanned by two orthonormal 3D vectors."""
    u = basis_2col[:, 0] * extent
    v = basis_2col[:, 1] * extent
    corners = np.column_stack([-u - v, u - v, u + v, -u + v])
    fig.add_trace(
        go.Mesh3d(
            x=corners[0].tolist(),
            y=corners[1].tolist(),
            z=corners[2].tolist(),
            i=[0, 0],
            j=[1, 2],
            k=[2, 3],
            color=color,
            opacity=0.22,
            flatshading=True,
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=[float(corners[0, idx % 4]) for idx in range(5)],
            y=[float(corners[1, idx % 4]) for idx in range(5)],
            z=[float(corners[2, idx % 4]) for idx in range(5)],
            mode="lines",
            line={"color": color, "width": 3},
            name=name,
        )
    )


def make_nullrange_figures_3d(
    A: np.ndarray,
    vertices: np.ndarray,
    edges: Sequence[tuple[int, int]],
    faces: Sequence[tuple[int, ...]],
) -> tuple[go.Figure, go.Figure]:
    """Create side-by-side 3D domain (null space) and codomain (range) Plotly figures."""
    verts = np.asarray(vertices, dtype=np.float64)
    mat = np.asarray(A, dtype=np.float64)

    if verts.ndim != 2 or verts.shape[0] != 3 or verts.shape[1] == 0:
        raise ValueError(f"vertices must have shape (3, N) with N > 0, got {verts.shape}.")
    if mat.shape != (3, 3):
        raise ValueError(f"Transformation matrix A must be 3x3, got shape {mat.shape}.")
    if not (np.all(np.isfinite(verts)) and np.all(np.isfinite(mat))):
        raise ValueError("Shape vertices and matrix A must contain only finite numbers.")

    report = rank_nullity_report(mat, tol=TOL)
    r = int(report["rank"])
    k = int(report["nullity"])
    null_basis: np.ndarray = report["null_basis"]
    range_basis: np.ndarray = report["range_basis"]
    transformed = mat @ verts

    sample_vectors: list[np.ndarray] = []
    if k == 1:
        v = null_basis[:, 0]
        sample_vectors = [scale * v for scale in (-1.2, -0.6, 0.6, 1.2)]
    elif k == 2:
        u, v = null_basis[:, 0], null_basis[:, 1]
        sample_vectors = [u, -u, v, 0.75 * (u + v)]
    elif k == 3:
        sample_vectors = [
            np.array([1.0, 0.0, 0.0], dtype=np.float64),
            np.array([0.0, 1.0, 0.0], dtype=np.float64),
            np.array([0.0, 0.0, 1.0], dtype=np.float64),
            np.array([0.7, 0.7, 0.7], dtype=np.float64),
        ]

    dom_samples = [verts, np.zeros((3, 1), dtype=np.float64)]
    if sample_vectors:
        dom_samples.append(np.column_stack(sample_vectors))
    dx_r, dy_r, dz_r, dom_half = _compute_3d_bounds(dom_samples)
    dom_cone = max(0.07 * dom_half, 0.10)

    cod_samples = [transformed, np.zeros((3, 1), dtype=np.float64)]
    cx_r, cy_r, cz_r, cod_half = _compute_3d_bounds(cod_samples)

    # Left figure: Input space (domain)
    fig_domain = go.Figure()
    _add_shape_mesh_and_edges(
        fig_domain,
        verts,
        edges,
        faces,
        color="#9ca3af",
        face_opacity=0.14,
        edge_color="rgba(156, 163, 175, 0.5)",
        edge_width=2,
        name="Original shape",
        show_markers=False,
    )

    if k == 0:
        fig_domain.add_trace(
            go.Scatter3d(
                x=[0.0],
                y=[0.0],
                z=[0.0],
                mode="markers",
                marker={"color": "#ef4444", "size": 8},
                name="Null space ({0})",
                hovertemplate="Null(A) = {(0, 0, 0)}<extra></extra>",
            )
        )
    elif k == 1:
        _add_3d_line_subspace(fig_domain, null_basis[:, 0], dom_half * 1.1, "#ef4444", "Null space (line)")
    elif k == 2:
        _add_3d_plane_subspace(fig_domain, null_basis, dom_half * 1.0, "#ef4444", "Null space (plane)")
    else:
        fig_domain.add_trace(
            go.Scatter3d(
                x=[None],
                y=[None],
                z=[None],
                mode="markers",
                marker={"color": "#ef4444", "size": 8},
                name="Null space (all of ℝ³)",
            )
        )

    for idx, vec in enumerate(sample_vectors):
        _add_arrow_3d(
            fig_domain,
            vec,
            "Null sample vectors",
            "#ef4444",
            dom_cone,
            legendgroup="null_samples_3d",
            showlegend=(idx == 0),
            show_text=False,
        )

    dom_title = "Input space (domain)" + (" — Null(A) = ℝ³" if k == 3 else "")
    _apply_3d_layout(fig_domain, dx_r, dy_r, dz_r, title=dom_title, height=520)

    # Right figure: Output space (codomain)
    fig_codomain = go.Figure()
    _add_shape_mesh_and_edges(
        fig_codomain,
        transformed,
        edges,
        faces,
        color="#3b82f6",
        face_opacity=0.42,
        edge_color="#3b82f6",
        edge_width=4,
        name="Transformed shape",
        show_markers=True,
    )

    if r == 0:
        fig_codomain.add_trace(
            go.Scatter3d(
                x=[0.0],
                y=[0.0],
                z=[0.0],
                mode="markers",
                marker={"color": "#22c55e", "size": 8},
                name="Range ({0})",
                hovertemplate="Range(A) = {(0, 0, 0)}<extra></extra>",
            )
        )
    elif r == 1:
        _add_3d_line_subspace(fig_codomain, range_basis[:, 0], cod_half * 1.1, "#22c55e", "Range (line)")
    elif r == 2:
        _add_3d_plane_subspace(fig_codomain, range_basis, cod_half * 1.0, "#22c55e", "Range (plane)")
    else:
        fig_codomain.add_trace(
            go.Scatter3d(
                x=[None],
                y=[None],
                z=[None],
                mode="markers",
                marker={"color": "#22c55e", "size": 8},
                name="Range (all of ℝ³)",
            )
        )

    if sample_vectors:
        mapped = np.column_stack([mat @ vec for vec in sample_vectors])
        fig_codomain.add_trace(
            go.Scatter3d(
                x=mapped[0].tolist(),
                y=mapped[1].tolist(),
                z=mapped[2].tolist(),
                mode="markers",
                marker={"color": "#ef4444", "size": 6, "line": {"color": "#ffffff", "width": 1}},
                name="A·v (null samples → 0)",
                hovertemplate="A·v = (%{x:.3e}, %{y:.3e}, %{z:.3e})<extra></extra>",
            )
        )
    else:
        fig_codomain.add_trace(
            go.Scatter3d(
                x=[0.0],
                y=[0.0],
                z=[0.0],
                mode="markers",
                marker={"color": "#ef4444", "size": 5},
                name="A·0 = 0",
                hovertemplate="A·0 = (0, 0, 0)<extra></extra>",
            )
        )

    cod_title = "Output space (codomain)" + (" — Range(A) = ℝ³" if r == 3 else "")
    _apply_3d_layout(fig_codomain, cx_r, cy_r, cz_r, title=cod_title, height=520)

    return fig_domain, fig_codomain
