"""2D Plotly visualization for linear transformations."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import plotly.graph_objects as go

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
