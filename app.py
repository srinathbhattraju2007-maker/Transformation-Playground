"""Transformation Playground — Streamlit app (Phase 2: 2D Transform tab)."""

from __future__ import annotations

import numpy as np
import streamlit as st

from core.analysis import (
    TOL,
    describe_geometry,
    determinant,
    is_invertible,
    nullity,
    rank,
    safe_inverse,
)
from core.shapes import Shape2D, circle, house, letter_f_2d, unit_square
from core.transforms import (
    compose,
    parse_matrix,
    project_onto_line,
    reflection_2d,
    rotation_2d,
    scaling,
    shear_2d,
    singular_example,
)
from viz.plot2d import make_2d_figure

st.set_page_config(page_title="Transformation Playground", layout="wide")


def _det_description(det_val: float, invertible: bool) -> str:
    """Format determinant value with a plain-English geometric explanation."""
    if not invertible or abs(det_val) <= TOL:
        return "0 (collapses space to a lower dimension)"
    if det_val < 0.0:
        return f"{det_val:.4g} (area scale factor {abs(det_val):.4g}x; negative = orientation flips)"
    return f"{det_val:.4g} (area scale factor {det_val:.4g}x; orientation preserved)"


def _get_shape(shape_name: str) -> Shape2D:
    """Return the selected 2D shape from core.shapes."""
    shapes = {
        "Unit square": unit_square,
        "Letter F": letter_f_2d,
        "House": house,
        "Circle": circle,
    }
    return shapes[shape_name]()


def _build_matrix_from_sidebar(mode: str) -> np.ndarray:
    """Construct and validate the 2x2 transformation matrix A from sidebar widgets."""
    if mode == "Custom matrix":
        st.sidebar.markdown("**Matrix entries**")
        c1, c2 = st.sidebar.columns(2)
        a11 = c1.number_input("a₁₁", value=1.0, step=0.25, format="%.3f")
        a12 = c2.number_input("a₁₂", value=0.0, step=0.25, format="%.3f")
        a21 = c1.number_input("a₂₁", value=0.0, step=0.25, format="%.3f")
        a22 = c2.number_input("a₂₂", value=1.0, step=0.25, format="%.3f")
        return parse_matrix([[a11, a12], [a21, a22]])

    preset = st.sidebar.selectbox(
        "Preset",
        [
            "Rotation",
            "Scaling",
            "Shear",
            "Reflection",
            "Projection onto line",
            "Singular example",
        ],
    )

    if preset == "Rotation":
        angle = st.sidebar.slider("Angle (degrees)", min_value=-180.0, max_value=180.0, value=45.0, step=5.0)
        return rotation_2d(angle)

    if preset == "Scaling":
        sx = st.sidebar.slider("sx", min_value=-3.0, max_value=3.0, value=1.5, step=0.1)
        sy = st.sidebar.slider("sy", min_value=-3.0, max_value=3.0, value=0.8, step=0.1)
        return scaling(sx, sy)

    if preset == "Shear":
        kx = st.sidebar.slider("kx (horizontal shear)", min_value=-3.0, max_value=3.0, value=1.0, step=0.1)
        ky = st.sidebar.slider("ky (vertical shear)", min_value=-3.0, max_value=3.0, value=0.0, step=0.1)
        return shear_2d(kx, ky)

    if preset == "Reflection":
        angle = st.sidebar.slider("Line angle (degrees)", min_value=-180.0, max_value=180.0, value=0.0, step=5.0)
        return reflection_2d(angle)

    if preset == "Projection onto line":
        angle = st.sidebar.slider("Line angle (degrees)", min_value=-180.0, max_value=180.0, value=30.0, step=5.0)
        direction = rotation_2d(angle)[:, 0]
        return project_onto_line(direction)

    return singular_example(2)


def main() -> None:
    """Render the Transformation Playground Streamlit application."""
    st.title("Transformation Playground")
    st.caption("Interactive Linear Algebra & Rank-Nullity Visualizer")

    st.sidebar.header("Controls")
    dimension = st.sidebar.radio("Dimension", ["2D", "3D"], index=0)

    if dimension == "3D":
        st.sidebar.info("3D transformations are coming in a later phase.")

    matrix_error: str | None = None
    A: np.ndarray | None = None
    if dimension == "2D":
        mode = st.sidebar.radio("Matrix mode", ["Preset", "Custom matrix"], index=0)
        try:
            A = _build_matrix_from_sidebar(mode)
        except ValueError as exc:
            matrix_error = str(exc)

        shape_name = st.sidebar.selectbox("Shape", ["Unit square", "Letter F", "House", "Circle"], index=1)
        t_anim = st.sidebar.slider("Animation t: A(t) = (1 - t)I + tA", min_value=0.0, max_value=1.0, value=1.0, step=0.02)
        show_basis = st.sidebar.checkbox("Show basis vectors", value=True)
        show_grid = st.sidebar.checkbox("Show grid", value=True)
        show_original = st.sidebar.checkbox("Show original shape", value=True)
    else:
        shape_name = "Unit square"
        t_anim = 1.0
        show_basis = True
        show_grid = True
        show_original = True

    tabs = st.tabs(
        [
            "Transform",
            "Null space & Range",
            "Linearity",
            "Composition",
            "Eigen & SVD",
            "Learn",
        ]
    )

    with tabs[0]:
        if dimension == "3D":
            st.info("3D mode is coming in a later phase. Switch Dimension back to **2D** in the sidebar.")
        elif matrix_error is not None or A is None:
            st.error(f"Invalid matrix input: {matrix_error}")
        else:
            matrix_sig = tuple(float(v) for v in A.ravel())
            if st.session_state.get("last_matrix_sig") != matrix_sig:
                st.session_state["last_matrix_sig"] = matrix_sig
                st.session_state["inverse_applied"] = False

            invertible = is_invertible(A)
            inv_A = safe_inverse(A)
            inverse_active = bool(st.session_state.get("inverse_applied", False) and inv_A is not None)

            if inverse_active and inv_A is not None:
                A_display, _ = compose([A, inv_A])
            else:
                A_display = (1.0 - t_anim) * np.eye(2, dtype=np.float64) + t_anim * A

            shape = _get_shape(shape_name)

            plot_col, info_col = st.columns([2, 1], gap="large")

            with plot_col:
                try:
                    fig = make_2d_figure(
                        shape.vertices,
                        shape.edges,
                        A_display,
                        show_basis=show_basis,
                        show_grid=show_grid,
                        show_original=show_original,
                    )
                    st.plotly_chart(fig, use_container_width=True)
                except ValueError as exc:
                    st.error(f"Could not render transformation: {exc}")

            with info_col:
                st.subheader("Matrix Analysis")
                st.markdown("**Matrix A**")
                st.table(
                    {
                        "A·e₁": [f"{A[0, 0]:.3f}", f"{A[1, 0]:.3f}"],
                        "A·e₂": [f"{A[0, 1]:.3f}", f"{A[1, 1]:.3f}"],
                    }
                )

                det_val = determinant(A)
                r_val = rank(A)
                n_val = nullity(A)

                st.markdown(f"**det(A):** {_det_description(det_val, invertible)}")
                m1, m2, m3 = st.columns(3)
                m1.metric("Rank", r_val)
                m2.metric("Nullity", n_val)
                m3.metric("Invertible", "Yes" if invertible else "No")

                st.markdown(f"**Geometry:** {describe_geometry(A)}")

                st.divider()
                if not invertible or inv_A is None:
                    st.button("Apply inverse", disabled=True, use_container_width=True)
                    st.caption("Disabled: det(A) = 0, so the matrix is singular and has no inverse.")
                elif not inverse_active:
                    if st.button("Apply inverse", use_container_width=True):
                        st.session_state["inverse_applied"] = True
                        st.rerun()
                else:
                    st.success("Applied A⁻¹ to A·shape — returned to the original shape.")
                    if st.button("Return to transformed shape", use_container_width=True):
                        st.session_state["inverse_applied"] = False
                        st.rerun()

    for placeholder_tab in tabs[1:]:
        with placeholder_tab:
            st.info("Coming soon")


if __name__ == "__main__":
    main()
