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
    rank_nullity_report,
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
from viz.plot2d import make_2d_figure, make_nullrange_figures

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


def _format_basis_vectors(basis: np.ndarray, empty_text: str) -> str:
    """Format columns of a 2xK basis matrix rounded to 3 decimals."""
    if basis.shape[1] == 0:
        return empty_text
    vectors = [
        f"({basis[0, col]:.3f}, {basis[1, col]:.3f})"
        for col in range(basis.shape[1])
    ]
    return ", ".join(vectors)


def _render_nullrange_tab(A: np.ndarray, shape: Shape2D) -> None:
    """Render the 2D Null space & Range tab with domain/codomain plots and Collapse demo."""
    try:
        fig_domain, fig_codomain = make_nullrange_figures(A, shape.vertices, shape.edges)
    except ValueError as exc:
        st.error(f"Could not render Null space & Range figures: {exc}")
        return

    left_col, right_col = st.columns(2, gap="large")
    with left_col:
        st.plotly_chart(fig_domain, width="stretch", key="nr_domain")
    with right_col:
        st.plotly_chart(fig_codomain, width="stretch", key="nr_codomain")

    report = rank_nullity_report(A, tol=TOL)
    r_val = int(report["rank"])
    k_val = int(report["nullity"])
    n_val = int(report["n"])
    holds = bool(report["holds"])
    null_basis: np.ndarray = report["null_basis"]
    range_basis: np.ndarray = report["range_basis"]

    st.subheader("Rank-Nullity Info")
    check_icon = "✅" if holds else "❌"
    st.markdown(
        f"### Rank = {r_val} &nbsp;&nbsp;|&nbsp;&nbsp; Nullity = {k_val} "
        f"&nbsp;&nbsp;|&nbsp;&nbsp; n = {n_val} &nbsp;&nbsp;|&nbsp;&nbsp; "
        f"rank + nullity = n {check_icon}"
    )
    st.markdown(f"**Geometry:** {describe_geometry(A, tol=TOL)}")

    b_col1, b_col2 = st.columns(2)
    with b_col1:
        st.markdown(
            f"**Null space basis:** {_format_basis_vectors(null_basis, 'None — only (0.000, 0.000)')}"
        )
    with b_col2:
        st.markdown(
            f"**Range basis:** {_format_basis_vectors(range_basis, 'None — only (0.000, 0.000)')}"
        )

    if null_basis.shape[1] == 0:
        st.markdown("**Verification:** No non-zero null space vectors (only `A @ (0, 0) = (0.000, 0.000)`).")
    else:
        st.markdown("**Verification (`A @ v ≈ 0`):**")
        for idx in range(null_basis.shape[1]):
            v = null_basis[:, idx]
            av = A @ v
            is_zero = bool(np.allclose(av, 0.0, atol=TOL))
            status = "✅ ≈ 0" if is_zero else "⚠️ non-zero"
            st.markdown(
                f"- `v{idx + 1} = ({v[0]:.3f}, {v[1]:.3f})` → "
                f"`A @ v{idx + 1} = ({av[0]:.3f}, {av[1]:.3f})` {status}"
            )

    st.divider()
    st.subheader("Watch rank-nullity happen")
    ctrl_col, test_col = st.columns([3, 1])
    with test_col:
        use_near_zero = st.checkbox("Use near-zero s = 1e-12", value=False)
    with ctrl_col:
        s_slider = st.slider(
            "Collapse",
            min_value=0.0,
            max_value=1.0,
            value=1.0,
            step=0.02,
            disabled=use_near_zero,
            help="Drags [[1, 0], [0, s]] from identity (s = 1.0) down to collapse (s = 0.0).",
        )
        if use_near_zero:
            st.caption("Collapse slider is disabled while using s = 1e-12.")

    s_val = 1e-12 if use_near_zero else float(s_slider)
    collapse_A = scaling(1.0, s_val)
    collapse_report = rank_nullity_report(collapse_A, tol=TOL)
    collapse_det = determinant(collapse_A)
    collapse_invertible = is_invertible(collapse_A, tol=TOL)

    c_r = int(collapse_report["rank"])
    c_k = int(collapse_report["nullity"])
    det_label = "0 (≤ TOL)" if not collapse_invertible else f"{collapse_det:.3f}"

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Matrix", f"diag(1, {s_val:.2e})" if use_near_zero else f"diag(1, {s_val:.2f})")
    m2.metric("det", det_label)
    m3.metric("Rank", c_r)
    m4.metric("Nullity", c_k)

    if not collapse_invertible:
        st.warning("det = 0, rank dropped from 2 to 1, a dimension moved into the null space")

    col_dom_fig, col_cod_fig = make_nullrange_figures(collapse_A, shape.vertices, shape.edges)
    c_left, c_right = st.columns(2, gap="large")
    with c_left:
        st.plotly_chart(col_dom_fig, width="stretch", key="collapse_domain")
    with c_right:
        st.plotly_chart(col_cod_fig, width="stretch", key="collapse_codomain")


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
                    st.plotly_chart(fig, width="stretch", key="transform_2d")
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
                    st.button("Apply inverse", disabled=True, width="stretch")
                    st.caption("Disabled: det(A) = 0, so the matrix is singular and has no inverse.")
                elif not inverse_active:
                    if st.button("Apply inverse", width="stretch"):
                        st.session_state["inverse_applied"] = True
                        st.rerun()
                else:
                    st.success("Applied A⁻¹ to A·shape — returned to the original shape.")
                    if st.button("Return to transformed shape", width="stretch"):
                        st.session_state["inverse_applied"] = False
                        st.rerun()

    with tabs[1]:
        if dimension == "3D":
            st.info("3D mode is coming in a later phase. Switch Dimension back to **2D** in the sidebar.")
        elif matrix_error is not None or A is None:
            st.error(f"Invalid matrix input: {matrix_error}")
        else:
            _render_nullrange_tab(A, _get_shape(shape_name))

    for placeholder_tab in tabs[2:]:
        with placeholder_tab:
            st.info("Coming soon")


if __name__ == "__main__":
    main()
