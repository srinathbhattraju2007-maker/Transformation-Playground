"""2D Plotly visualization for linear transformations."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import plotly.graph_objects as go

from core.analysis import TOL, rank_nullity_report
from core.shapes import grid_lines


def _edges_to_xy(
    vertices: np.ndarray,
    edges: Sequence[tuple[int, int]],
) -> tuple[list[float | None], list[float | None]]:
    """Build None-separated x and y coordinate lists for Plotly line traces."""
    xs: list[float | None] = []
    ys: list[float | None] = []
    for i, j in edges:
        xs.extend([float(vertices[0, i]), float(vertices[0, j]), None])
        ys.extend([float(vertices[1, i]), float(vertices[1, j]), None])
    return xs, ys


def _add_basis_arrow(
    fig: go.Figure,
    vec: np.ndarray,
    label: str,
    color: str,
) -> None:
    """Draw a basis vector from the origin with an arrowhead and text label."""
    vx, vy = float(vec[0]), float(vec[1])
    is_zero = bool(np.allclose(vec, 0.0, atol=1e-10))

    fig.add_trace(
        go.Scatter(
            x=[0.0, vx] if not is_zero else [0.0],
            y=[0.0, vy] if not is_zero else [0.0],
            mode="lines+markers" if not is_zero else "markers",
            line={"color": color, "width": 3},
            marker={"color": color, "size": 7},
            name=label,
            hovertemplate=f"{label}: ({vx:.3f}, {vy:.3f})<extra></extra>",
        )
    )

    if is_zero:
        fig.add_annotation(
            x=0.0,
            y=0.0,
            text=f"{label} = (0, 0)",
            showarrow=True,
            arrowhead=0,
            ax=24,
            ay=-24,
            font={"color": color, "size": 12},
            bgcolor="rgba(17, 24, 39, 0.75)",
        )
    else:
        fig.add_annotation(
            x=vx,
            y=vy,
            ax=0.0,
            ay=0.0,
            xref="x",
            yref="y",
            axref="x",
            ayref="y",
            showarrow=True,
            arrowhead=3,
            arrowsize=1.2,
            arrowwidth=2.5,
            arrowcolor=color,
        )
        fig.add_annotation(
            x=vx,
            y=vy,
            text=label,
            showarrow=False,
            xshift=14 if vx >= 0 else -14,
            yshift=14 if vy >= 0 else -14,
            font={"color": color, "size": 13},
            bgcolor="rgba(17, 24, 39, 0.7)",
        )


def make_2d_figure(
    shape_vertices: np.ndarray,
    shape_edges: Sequence[tuple[int, int]],
    A: np.ndarray,
    show_basis: bool = True,
    show_grid: bool = True,
    show_original: bool = True,
) -> go.Figure:
    """Create a dark-themed 2D Plotly figure showing original and transformed shapes."""
    verts = np.asarray(shape_vertices, dtype=np.float64)
    mat = np.asarray(A, dtype=np.float64)

    if verts.ndim != 2 or verts.shape[0] != 2 or verts.shape[1] == 0:
        raise ValueError(f"shape_vertices must have shape (2, N) with N > 0, got {verts.shape}.")
    if mat.shape != (2, 2):
        raise ValueError(f"Transformation matrix A must be 2x2, got shape {mat.shape}.")
    if not (np.all(np.isfinite(verts)) and np.all(np.isfinite(mat))):
        raise ValueError("Shape vertices and matrix A must contain only finite numbers.")

    transformed = mat @ verts
    fig = go.Figure()

    if show_grid:
        bg_grid = grid_lines(bounds=(-3.0, 3.0), step=0.5, points_per_line=2)
        orig_gx, orig_gy = _edges_to_xy(bg_grid.vertices, bg_grid.edges)
        fig.add_trace(
            go.Scatter(
                x=orig_gx,
                y=orig_gy,
                mode="lines",
                line={"color": "rgba(156, 163, 175, 0.18)", "width": 1},
                name="Original grid",
                hoverinfo="skip",
            )
        )

        trans_grid_verts = mat @ bg_grid.vertices
        trans_gx, trans_gy = _edges_to_xy(trans_grid_verts, bg_grid.edges)
        fig.add_trace(
            go.Scatter(
                x=trans_gx,
                y=trans_gy,
                mode="lines",
                line={"color": "rgba(56, 189, 248, 0.28)", "width": 1},
                name="Transformed grid",
                hoverinfo="skip",
            )
        )

    if show_original:
        orig_x, orig_y = _edges_to_xy(verts, shape_edges)
        fig.add_trace(
            go.Scatter(
                x=orig_x,
                y=orig_y,
                mode="lines+markers",
                line={"color": "rgba(156, 163, 175, 0.55)", "width": 2, "dash": "dash"},
                marker={"color": "rgba(156, 163, 175, 0.65)", "size": 4},
                name="Original shape",
            )
        )

    trans_x, trans_y = _edges_to_xy(transformed, shape_edges)
    fig.add_trace(
        go.Scatter(
            x=trans_x,
            y=trans_y,
            mode="lines+markers",
            line={"color": "#3b82f6", "width": 3},
            marker={"color": "#60a5fa", "size": 5},
            name="Transformed shape",
        )
    )

    if show_basis:
        _add_basis_arrow(fig, mat[:, 0], "A·e1", "#f97316")
        _add_basis_arrow(fig, mat[:, 1], "A·e2", "#a855f7")

    # Compute auto-fitted square bounding box centered around the visible geometry
    x_samples = [transformed[0], np.array([0.0])]
    y_samples = [transformed[1], np.array([0.0])]
    if show_original:
        x_samples.append(verts[0])
        y_samples.append(verts[1])
    if show_basis:
        x_samples.append(mat[0, :])
        y_samples.append(mat[1, :])

    all_x = np.concatenate(x_samples)
    all_y = np.concatenate(y_samples)
    min_x, max_x = float(np.min(all_x)), float(np.max(all_x))
    min_y, max_y = float(np.min(all_y)), float(np.max(all_y))
    cx = 0.5 * (min_x + max_x)
    cy = 0.5 * (min_y + max_y)
    half_span = max(0.5 * max(max_x - min_x, max_y - min_y) * 1.25, 1.5)

    fig.update_layout(
        template="plotly_dark",
        height=600,
        margin={"l": 20, "r": 20, "t": 30, "b": 20},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.01, "xanchor": "left", "x": 0.0},
        xaxis={
            "range": [cx - half_span, cx + half_span],
            "zeroline": True,
            "zerolinewidth": 1.5,
            "zerolinecolor": "rgba(255, 255, 255, 0.35)",
            "showgrid": False,
            "title": "x",
        },
        yaxis={
            "range": [cy - half_span, cy + half_span],
            "scaleanchor": "x",
            "scaleratio": 1,
            "zeroline": True,
            "zerolinewidth": 1.5,
            "zerolinecolor": "rgba(255, 255, 255, 0.35)",
            "showgrid": False,
            "title": "y",
        },
    )
    return fig


def _square_bounds(
    x_arrays: Sequence[np.ndarray],
    y_arrays: Sequence[np.ndarray],
    min_half_span: float = 1.6,
) -> tuple[float, float, float]:
    """Return (cx, cy, half_span) for a padded square bounding box around coordinate arrays."""
    all_x = np.concatenate(x_arrays)
    all_y = np.concatenate(y_arrays)
    min_x, max_x = float(np.min(all_x)), float(np.max(all_x))
    min_y, max_y = float(np.min(all_y)), float(np.max(all_y))
    cx = 0.5 * (min_x + max_x)
    cy = 0.5 * (min_y + max_y)
    half_span = max(0.5 * max(max_x - min_x, max_y - min_y) * 1.25, min_half_span)
    return cx, cy, half_span


def _apply_2d_layout(
    fig: go.Figure,
    title: str,
    cx: float,
    cy: float,
    half_span: float,
    height: int = 500,
) -> None:
    """Apply consistent dark-theme equal-aspect layout to a 2D Plotly figure."""
    fig.update_layout(
        title={"text": title, "x": 0.02, "xanchor": "left"},
        template="plotly_dark",
        height=height,
        margin={"l": 20, "r": 20, "t": 55, "b": 20},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0.0},
        xaxis={
            "range": [cx - half_span, cx + half_span],
            "zeroline": True,
            "zerolinewidth": 1.5,
            "zerolinecolor": "rgba(255, 255, 255, 0.35)",
            "showgrid": True,
            "gridcolor": "rgba(255, 255, 255, 0.08)",
            "title": "x",
        },
        yaxis={
            "range": [cy - half_span, cy + half_span],
            "scaleanchor": "x",
            "scaleratio": 1,
            "zeroline": True,
            "zerolinewidth": 1.5,
            "zerolinecolor": "rgba(255, 255, 255, 0.35)",
            "showgrid": True,
            "gridcolor": "rgba(255, 255, 255, 0.08)",
            "title": "y",
        },
    )


def _add_subspace_line(
    fig: go.Figure,
    direction: np.ndarray,
    cx: float,
    cy: float,
    half_span: float,
    color: str,
    name: str,
) -> None:
    """Draw a 1D subspace line through the origin spanning across the visible plot bounds."""
    extent = max(abs(cx), abs(cy)) + 4.0 * half_span
    dx, dy = float(direction[0]), float(direction[1])
    fig.add_trace(
        go.Scatter(
            x=[-extent * dx, extent * dx],
            y=[-extent * dy, extent * dy],
            mode="lines",
            line={"color": color, "width": 3},
            name=name,
        )
    )


def _add_plane_highlight(
    fig: go.Figure,
    cx: float,
    cy: float,
    half_span: float,
    fill_rgba: str,
    swatch_color: str,
    name: str,
) -> None:
    """Highlight the full 2D plane with a translucent background rectangle and legend entry."""
    pad = 4.0 * half_span
    fig.add_shape(
        type="rect",
        x0=cx - pad,
        y0=cy - pad,
        x1=cx + pad,
        y1=cy + pad,
        fillcolor=fill_rgba,
        line={"width": 0},
        layer="below",
    )
    fig.add_trace(
        go.Scatter(
            x=[None],
            y=[None],
            mode="markers",
            marker={"color": swatch_color, "size": 10, "symbol": "square"},
            name=name,
        )
    )


def make_nullrange_figures(
    A: np.ndarray,
    shape_vertices: np.ndarray,
    shape_edges: Sequence[tuple[int, int]],
) -> tuple[go.Figure, go.Figure]:
    """Create side-by-side domain (null space) and codomain (range) 2D Plotly figures."""
    verts = np.asarray(shape_vertices, dtype=np.float64)
    mat = np.asarray(A, dtype=np.float64)

    if verts.ndim != 2 or verts.shape[0] != 2 or verts.shape[1] == 0:
        raise ValueError(f"shape_vertices must have shape (2, N) with N > 0, got {verts.shape}.")
    if mat.shape != (2, 2):
        raise ValueError(f"Transformation matrix A must be 2x2, got shape {mat.shape}.")
    if not (np.all(np.isfinite(verts)) and np.all(np.isfinite(mat))):
        raise ValueError("Shape vertices and matrix A must contain only finite numbers.")

    report = rank_nullity_report(mat, tol=TOL)
    r = int(report["rank"])
    k = int(report["nullity"])
    null_basis: np.ndarray = report["null_basis"]
    range_basis: np.ndarray = report["range_basis"]
    transformed = mat @ verts

    # Sample vectors inside the null space
    sample_vectors: list[np.ndarray] = []
    if k == 1:
        v = null_basis[:, 0]
        sample_vectors = [scale * v for scale in (-1.2, -0.6, 0.6, 1.2)]
    elif k == 2:
        sample_vectors = [
            np.array([1.0, 0.0], dtype=np.float64),
            np.array([0.0, 1.0], dtype=np.float64),
            np.array([0.8, 0.8], dtype=np.float64),
            np.array([-0.8, 0.8], dtype=np.float64),
        ]

    # Bounds for domain and codomain figures
    dom_x = [verts[0], np.array([0.0])]
    dom_y = [verts[1], np.array([0.0])]
    if sample_vectors:
        dom_x.append(np.array([float(v[0]) for v in sample_vectors]))
        dom_y.append(np.array([float(v[1]) for v in sample_vectors]))
    cx_d, cy_d, half_d = _square_bounds(dom_x, dom_y)

    cod_x = [transformed[0], np.array([0.0])]
    cod_y = [transformed[1], np.array([0.0])]
    cx_c, cy_c, half_c = _square_bounds(cod_x, cod_y)

    # Left figure: Input space (domain) with null space in red
    fig_domain = go.Figure()
    if k == 2:
        _add_plane_highlight(
            fig_domain,
            cx_d,
            cy_d,
            half_d,
            fill_rgba="rgba(239, 68, 68, 0.14)",
            swatch_color="#ef4444",
            name="Null space (ℝ²)",
        )
    elif k == 1:
        _add_subspace_line(
            fig_domain,
            null_basis[:, 0],
            cx_d,
            cy_d,
            half_d,
            color="#ef4444",
            name="Null space (line)",
        )
    else:
        fig_domain.add_trace(
            go.Scatter(
                x=[0.0],
                y=[0.0],
                mode="markers",
                marker={"color": "#ef4444", "size": 10},
                name="Null space ({0})",
                hovertemplate="Null(A) = {(0, 0)}<extra></extra>",
            )
        )

    orig_x, orig_y = _edges_to_xy(verts, shape_edges)
    fig_domain.add_trace(
        go.Scatter(
            x=orig_x,
            y=orig_y,
            mode="lines+markers",
            line={"color": "rgba(156, 163, 175, 0.6)", "width": 2, "dash": "dash"},
            marker={"color": "rgba(156, 163, 175, 0.7)", "size": 4},
            name="Original shape",
        )
    )

    if sample_vectors:
        for idx, vec in enumerate(sample_vectors):
            vx, vy = float(vec[0]), float(vec[1])
            fig_domain.add_trace(
                go.Scatter(
                    x=[0.0, vx],
                    y=[0.0, vy],
                    mode="lines+markers",
                    line={"color": "#ef4444", "width": 2},
                    marker={"color": "#ef4444", "size": 6},
                    name="Null sample vectors",
                    legendgroup="null_samples",
                    showlegend=(idx == 0),
                    hovertemplate=f"Null sample: ({vx:.3f}, {vy:.3f})<extra></extra>",
                )
            )
            fig_domain.add_annotation(
                x=vx,
                y=vy,
                ax=0.0,
                ay=0.0,
                xref="x",
                yref="y",
                axref="x",
                ayref="y",
                showarrow=True,
                arrowhead=3,
                arrowsize=1.0,
                arrowwidth=2.0,
                arrowcolor="#ef4444",
            )

    _apply_2d_layout(fig_domain, "Input space (domain)", cx_d, cy_d, half_d)

    # Right figure: Output space (codomain) with range in green
    fig_codomain = go.Figure()
    if r == 2:
        _add_plane_highlight(
            fig_codomain,
            cx_c,
            cy_c,
            half_c,
            fill_rgba="rgba(34, 197, 94, 0.14)",
            swatch_color="#22c55e",
            name="Range (ℝ²)",
        )
    elif r == 1:
        _add_subspace_line(
            fig_codomain,
            range_basis[:, 0],
            cx_c,
            cy_c,
            half_c,
            color="#22c55e",
            name="Range (line)",
        )
    else:
        fig_codomain.add_trace(
            go.Scatter(
                x=[0.0],
                y=[0.0],
                mode="markers",
                marker={"color": "#22c55e", "size": 10},
                name="Range ({0})",
                hovertemplate="Range(A) = {(0, 0)}<extra></extra>",
            )
        )

    trans_x, trans_y = _edges_to_xy(transformed, shape_edges)
    fig_codomain.add_trace(
        go.Scatter(
            x=trans_x,
            y=trans_y,
            mode="lines+markers",
            line={"color": "#3b82f6", "width": 3},
            marker={"color": "#60a5fa", "size": 5},
            name="Transformed shape",
        )
    )

    if sample_vectors:
        mapped = [mat @ vec for vec in sample_vectors]
        fig_codomain.add_trace(
            go.Scatter(
                x=[float(p[0]) for p in mapped],
                y=[float(p[1]) for p in mapped],
                mode="markers",
                marker={"color": "#ef4444", "size": 8, "line": {"color": "#ffffff", "width": 1}},
                name="A·v (null samples → 0)",
                hovertemplate="A·v = (%{x:.3e}, %{y:.3e})<extra></extra>",
            )
        )
    else:
        fig_codomain.add_trace(
            go.Scatter(
                x=[0.0],
                y=[0.0],
                mode="markers",
                marker={"color": "#ef4444", "size": 7, "line": {"color": "#ffffff", "width": 1}},
                name="A·0 = 0",
                hovertemplate="A·0 = (0, 0)<extra></extra>",
            )
        )

    _apply_2d_layout(fig_codomain, "Output space (codomain)", cx_c, cy_c, half_c)
    return fig_domain, fig_codomain
