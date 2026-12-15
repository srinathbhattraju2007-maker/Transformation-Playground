"""Transformation Playground — Streamlit app (Transform, Null space & Range, Learn)."""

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
from core.shapes import (
    Shape2D,
    Shape3D,
    circle,
    house,
    letter_f_2d,
    letter_f_3d,
    sphere_mesh,
    tetrahedron,
    unit_cube,
    unit_square,
)
from core.transforms import (
    compose,
    parse_matrix,
    project_onto_line,
    project_onto_plane,
    reflection_2d,
    reflection_3d,
    rotation_2d,
    rotation_3d,
    scaling,
    shear_2d,
    shear_3d,
    singular_example,
)
from viz.plot2d import make_2d_figure, make_nullrange_figures
from viz.plot3d import make_3d_figure, make_nullrange_figures_3d

st.set_page_config(page_title="Transformation Playground", layout="wide")


def _det_description(det_val: float, invertible: bool, dim: int) -> str:
    """Format determinant value with a plain-English area/volume explanation."""
    if not invertible or abs(det_val) <= TOL:
        return "0 (collapses space to a lower dimension)"
    measure = "area" if dim == 2 else "volume"
    if det_val < 0.0:
        return (
            f"{det_val:.4g} ({measure} scale factor {abs(det_val):.4g}x; "
            "negative = orientation flips)"
        )
    return f"{det_val:.4g} ({measure} scale factor {det_val:.4g}x; orientation preserved)"


def _get_shape_2d(shape_name: str) -> Shape2D:
    """Return the selected 2D shape from core.shapes."""
    shapes = {
        "Unit square": unit_square,
        "Letter F": letter_f_2d,
        "House": house,
        "Circle": circle,
    }
    return shapes[shape_name]()


def _get_shape_3d(shape_name: str) -> Shape3D:
    """Return the selected 3D shape from core.shapes."""
    shapes = {
        "Unit cube": unit_cube,
        "Tetrahedron": tetrahedron,
        "Sphere": sphere_mesh,
        "3D Letter F": letter_f_3d,
    }
    return shapes[shape_name]()


def _format_vector(vec: np.ndarray) -> str:
    """Format a 2D or 3D vector rounded to 3 decimal places."""
    coords = ", ".join(f"{float(x):.3f}" for x in vec)
    return f"({coords})"


def _format_basis_vectors(basis: np.ndarray, empty_text: str) -> str:
    """Format columns of a dim x K basis matrix rounded to 3 decimals."""
    if basis.shape[1] == 0:
        return empty_text
    vectors = [_format_vector(basis[:, col]) for col in range(basis.shape[1])]
    return ", ".join(vectors)


def _format_matrix_table(A: np.ndarray) -> dict[str, list[str]]:
    """Format a 2x2 or 3x3 matrix into column-labeled strings for st.table."""
    dim = A.shape[0]
    col_labels = [f"A·e{idx + 1}" for idx in range(dim)]
    return {
        col_labels[col]: [f"{A[row, col]:.3f}" for row in range(dim)]
        for col in range(dim)
    }


def _render_nullrange_tab(
    A: np.ndarray,
    shape: Shape2D | Shape3D,
    dim: int,
) -> None:
    """Render the Null space & Range tab for 2D or 3D with the Collapse demo."""
    try:
        if dim == 2:
            assert isinstance(shape, Shape2D)
            fig_domain, fig_codomain = make_nullrange_figures(A, shape.vertices, shape.edges)
        else:
            assert isinstance(shape, Shape3D)
            fig_domain, fig_codomain = make_nullrange_figures_3d(
                A, shape.vertices, shape.edges, shape.faces
            )
    except ValueError as exc:
        st.error(f"Could not render Null space & Range figures: {exc}")
        return

    left_col, right_col = st.columns(2, gap="large")
    with left_col:
        st.plotly_chart(fig_domain, width="stretch", key=f"nr_domain_{dim}d")
    with right_col:
        st.plotly_chart(fig_codomain, width="stretch", key=f"nr_codomain_{dim}d")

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

    zero_vec = _format_vector(np.zeros(dim, dtype=np.float64))
    b_col1, b_col2 = st.columns(2)
    with b_col1:
        st.markdown(
            f"**Null space basis:** {_format_basis_vectors(null_basis, f'None — only {zero_vec}')}"
        )
    with b_col2:
        st.markdown(
            f"**Range basis:** {_format_basis_vectors(range_basis, f'None — only {zero_vec}')}"
        )

    if null_basis.shape[1] == 0:
        st.markdown(
            f"**Verification:** No non-zero null space vectors (only `A @ {zero_vec} = {zero_vec}`)."
        )
    else:
        st.markdown("**Verification (`A @ v ≈ 0`):**")
        for idx in range(null_basis.shape[1]):
            v = null_basis[:, idx]
            av = A @ v
            is_zero = bool(np.allclose(av, 0.0, atol=TOL))
            status = "✅ ≈ 0" if is_zero else "⚠️ non-zero"
            st.markdown(
                f"- `v{idx + 1} = {_format_vector(v)}` → "
                f"`A @ v{idx + 1} = {_format_vector(av)}` {status}"
            )

    st.divider()
    st.subheader("Watch rank-nullity happen")
    ctrl_col, test_col = st.columns([3, 1])
    with test_col:
        use_near_zero = st.checkbox(
            "Use near-zero s = 1e-12",
            value=False,
            key=f"near_zero_{dim}d",
        )
    with ctrl_col:
        help_text = (
            "Drags [[1, 0], [0, s]] from identity (s = 1.0) down to collapse (s = 0.0)."
            if dim == 2
            else "Drags diag(1, 1, s) from identity (s = 1.0) down to collapse (s = 0.0)."
        )
        s_slider = st.slider(
            "Collapse",
            min_value=0.0,
            max_value=1.0,
            value=1.0,
            step=0.02,
            disabled=use_near_zero,
            key=f"collapse_slider_{dim}d",
            help=help_text,
        )
        if use_near_zero:
            st.caption("Collapse slider is disabled while using s = 1e-12.")

    s_val = 1e-12 if use_near_zero else float(s_slider)
    collapse_A = scaling(1.0, s_val) if dim == 2 else scaling(1.0, 1.0, s_val)
    collapse_report = rank_nullity_report(collapse_A, tol=TOL)
    collapse_det = determinant(collapse_A)
    collapse_invertible = is_invertible(collapse_A, tol=TOL)

    c_r = int(collapse_report["rank"])
    c_k = int(collapse_report["nullity"])
    det_label = "0 (≤ TOL)" if not collapse_invertible else f"{collapse_det:.3f}"
    if dim == 2:
        mat_label = f"diag(1, {s_val:.2e})" if use_near_zero else f"diag(1, {s_val:.2f})"
    else:
        mat_label = f"diag(1, 1, {s_val:.2e})" if use_near_zero else f"diag(1, 1, {s_val:.2f})"

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Matrix", mat_label)
    m2.metric("det", det_label)
    m3.metric("Rank", c_r)
    m4.metric("Nullity", c_k)

    if not collapse_invertible:
        if dim == 2:
            st.warning("det = 0, rank dropped from 2 to 1, a dimension moved into the null space")
        else:
            st.warning("det = 0, rank dropped from 3 to 2, a dimension moved into the null space")

    if dim == 2:
        assert isinstance(shape, Shape2D)
        col_dom_fig, col_cod_fig = make_nullrange_figures(
            collapse_A, shape.vertices, shape.edges
        )
    else:
        assert isinstance(shape, Shape3D)
        col_dom_fig, col_cod_fig = make_nullrange_figures_3d(
            collapse_A, shape.vertices, shape.edges, shape.faces
        )

    c_left, c_right = st.columns(2, gap="large")
    with c_left:
        st.plotly_chart(col_dom_fig, width="stretch", key=f"collapse_domain_{dim}d")
    with c_right:
        st.plotly_chart(col_cod_fig, width="stretch", key=f"collapse_codomain_{dim}d")


def _render_learn_tab() -> None:
    """Render static study notes and guided demos in the Learn tab."""
    st.subheader("Study Notes: Linear Transformations & Rank-Nullity")

    with st.expander("1. What is a linear transformation?", expanded=True):
        st.markdown(
            "A function $T : \\mathbb{R}^n \\to \\mathbb{R}^m$ is **linear** if it preserves vector "
            "addition and scalar multiplication for **all** vectors $u, v$ and **all** scalars $c$:"
        )
        st.latex(r"T(u + v) = T(u) + T(v) \qquad\text{and}\qquad T(c u) = c\,T(u)")
        st.markdown(
            "Setting $c = 0$ gives an immediate consequence: every linear transformation must fix the origin:"
        )
        st.latex(r"T(0) = 0")
        st.markdown(
            "Geometrically, linear transformations keep grid lines **straight, parallel, and evenly spaced**, "
            "and they never move the origin. Because **translation** $T(x) = x + b$ (with $b \\neq 0$) moves "
            "the origin to $b$, translation is **not** a linear transformation."
        )

    with st.expander("2. Matrix representation"):
        st.markdown(
            "Every linear transformation $T : \\mathbb{R}^n \\to \\mathbb{R}^m$ is completely determined "
            "by where it sends the standard basis vectors $e_1, e_2$ (and $e_3$ in 3D). Placing those "
            "output vectors side by side gives the transformation matrix $A$:"
        )
        st.latex(r"A = \begin{bmatrix} \mid & \mid & & \mid \\ T(e_1) & T(e_2) & \cdots & T(e_n) \\ \mid & \mid & & \mid \end{bmatrix}, \qquad T(x) = Ax")
        st.markdown(
            "In the **Transform** tab, the orange (`A·e1`), purple (`A·e2`), and teal (`A·e3`) arrows show "
            "these columns directly."
        )

    with st.expander("3. Determinant"):
        st.markdown(
            "For a square matrix $A$, the **determinant** $\\det(A)$ measures how $A$ scales "
            "signed **area** (in 2D) or **volume** (in 3D):"
        )
        st.latex(r"\text{Area/Volume scale factor} = |\det(A)|")
        st.markdown(
            "- **$\\det(A) > 0$**: orientation is preserved (a right-handed frame stays right-handed).\n"
            "- **$\\det(A) < 0$**: orientation flips (the shape is mirrored/inside-out).\n"
            "- **$\\det(A) = 0$**: space collapses into a lower dimension (zero area or volume), "
            "so $A$ is **not invertible**."
        )

    with st.expander("4. Null space"):
        st.markdown(
            "The **null space** (or kernel) of $A$ is the set of all input vectors that $A$ crushes to the zero vector:"
        )
        st.latex(r"\operatorname{Null}(A) = \{ x \in \mathbb{R}^n : Ax = 0 \}")
        st.markdown(
            "Geometrically, $\\operatorname{Null}(A)$ is always a subspace passing through the origin: "
            "just the origin $\\{0\\}$ when $A$ is invertible (nothing collapses), a **line** through the origin "
            "(1D collapse), a **plane** through the origin in 3D (2D collapse), or all of $\\mathbb{R}^n$ for the zero matrix."
        )

    with st.expander("5. Range (column space)"):
        st.markdown(
            "The **range** (or column space) of $A$ is the set of all possible outputs $Ax$, which equals "
            "all linear combinations (the span) of the columns of $A$:"
        )
        st.latex(r"\operatorname{Range}(A) = \{ Ax : x \in \mathbb{R}^n \} = \operatorname{span}(A e_1, \dots, A e_n)")
        st.markdown(
            "Geometrically, $\\operatorname{Range}(A)$ is the space that your transformed shape actually lives in "
            "after applying $A$: the full codomain when $A$ has full rank, or a **plane**, **line**, or **point** at the origin when space collapses."
        )

    with st.expander("6. Rank, nullity, and the Rank-Nullity Theorem"):
        st.markdown(
            "The **rank** of $A$ is the dimension of $\\operatorname{Range}(A)$ (the dimensions that survive). "
            "The **nullity** of $A$ is the dimension of $\\operatorname{Null}(A)$ (the dimensions that collapse to $0$). "
            "The **Rank-Nullity Theorem** says these dimensions always add up to the input dimension $n$:"
        )
        st.latex(r"\operatorname{rank}(A) + \operatorname{nullity}(A) = n")
        st.markdown(
            "**Cube-collapse example:** Take $A = \\operatorname{diag}(1, 1, s)$ in 3D ($n = 3$). "
            "When $s > 0$, the cube stays 3D ($\\operatorname{rank} = 3, \\operatorname{nullity} = 0$). "
            "As $s$ reaches $0$, the cube squashes flat into a 2D square in the $xy$-plane: "
            "one surviving dimension is lost from the output ($\\operatorname{rank}$ drops from $3$ to $2$) "
            "and moves directly into the null space ($\\operatorname{nullity}$ rises from $0$ to $1$, the $z$-axis)."
        )

    with st.expander("7. How this app computes things"):
        st.markdown(
            "All matrix diagnostics in this app are computed using the **Singular Value Decomposition (SVD)** "
            "of $A$:"
        )
        st.latex(r"A = U \Sigma V^T")
        st.markdown(
            "- **Rank**: the number of singular values $\\sigma_i > \\text{TOL}$.\n"
            "- **Null space basis**: the right singular vectors (rows of $V^T$) whose singular values satisfy $\\sigma_i \\le \\text{TOL}$.\n"
            "- **Range basis**: the left singular vectors (columns of $U$) whose singular values satisfy $\\sigma_i > \\text{TOL}$.\n\n"
            "**Why a tolerance ($\\text{TOL} = 10^{-10}$)?** Computers represent real numbers in finite floating-point "
            "precision, so mathematically zero singular values (like after rotating or projecting) often appear as tiny numbers "
            "around $10^{-16}$. Comparing against $\\text{TOL}$ prevents floating-point rounding noise from being miscounted as an extra dimension."
        )

    with st.expander("8. Try this: 3 guided demos", expanded=True):
        st.markdown(
            "**(a) 2D Rotation by 45°** *(Sidebar: Dimension = 2D, Preset = Rotation, Angle = 45°)*\n"
            "- **What to look for:** In **Transform**, $\\det(A) = 1.0$, area is unchanged, orientation is preserved, and `A·e1` and `A·e2` stay perpendicular with unit length. In **Null space & Range**, Rank = 2, Nullity = 0 (only the red origin dot collapses), and Range is the whole green plane.\n\n"
            "**(b) 2D Custom matrix `[[1, 2], [2, 4]]`** *(Sidebar: Dimension = 2D, Custom matrix = `[1, 2]` / `[2, 4]`)*\n"
            "- **What to look for:** The second column is twice the first, so $\\det(A) = 0$, Rank = 1, Nullity = 1, and **Apply inverse** is disabled. In **Transform**, the shape squashes onto a single line. In **Null space & Range**, vectors along the red line $(-2, 1)$ collapse to the origin, while outputs lie along the green line $(1, 2)$.\n\n"
            "**(c) 3D Projection onto a plane with normal `(0, 0, 1)`** *(Sidebar: Dimension = 3D, Preset = Projection onto plane, normal = `(0, 0, 1)`)*\n"
            "- **What to look for:** With Unit cube selected, $\\det(A) = 0$, Rank = 2, Nullity = 1. In **Transform**, the 3D cube flattens onto the $xy$-plane. In **Null space & Range**, the red $z$-axis is the 1D null space (its sample arrows land as red dots at `(0, 0, 0)`), and the green $xy$-plane mesh is the 2D range."
        )


def _build_matrix_2d_from_sidebar(mode: str) -> np.ndarray:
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


def _sidebar_vector_3d(label: str, defaults: tuple[float, float, float], key_prefix: str) -> list[float]:
    """Render 3 sidebar number inputs for a 3D direction or normal vector."""
    st.sidebar.markdown(f"**{label}**")
    c1, c2, c3 = st.sidebar.columns(3)
    vx = c1.number_input("x", value=defaults[0], step=0.5, format="%.2f", key=f"{key_prefix}_x")
    vy = c2.number_input("y", value=defaults[1], step=0.5, format="%.2f", key=f"{key_prefix}_y")
    vz = c3.number_input("z", value=defaults[2], step=0.5, format="%.2f", key=f"{key_prefix}_z")
    return [float(vx), float(vy), float(vz)]


def _build_matrix_3d_from_sidebar(mode: str) -> np.ndarray:
    """Construct and validate the 3x3 transformation matrix A from sidebar widgets."""
    if mode == "Custom matrix":
        st.sidebar.markdown("**Matrix entries (3×3)**")
        defaults = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
        rows: list[list[float]] = []
        for r_idx in range(3):
            cols = st.sidebar.columns(3)
            row_vals = [
                cols[c_idx].number_input(
                    f"a{r_idx + 1}{c_idx + 1}",
                    value=defaults[r_idx][c_idx],
                    step=0.25,
                    format="%.3f",
                    key=f"custom_3d_{r_idx}_{c_idx}",
                )
                for c_idx in range(3)
            ]
            rows.append(row_vals)
        return parse_matrix(rows)

    preset = st.sidebar.selectbox(
        "Preset",
        [
            "Rotation",
            "Scaling",
            "Shear",
            "Reflection across plane",
            "Projection onto plane",
            "Projection onto line",
            "Singular example",
        ],
        key="preset_3d",
    )

    if preset == "Rotation":
        axis = st.sidebar.radio("Rotation axis", ["x", "y", "z"], horizontal=True, key="rot_axis_3d")
        angle = st.sidebar.slider(
            "Angle (degrees)", min_value=-180.0, max_value=180.0, value=45.0, step=5.0, key="rot_angle_3d"
        )
        return rotation_3d(axis, angle)

    if preset == "Scaling":
        sx = st.sidebar.slider("sx", min_value=-3.0, max_value=3.0, value=1.5, step=0.1, key="sx_3d")
        sy = st.sidebar.slider("sy", min_value=-3.0, max_value=3.0, value=0.8, step=0.1, key="sy_3d")
        sz = st.sidebar.slider("sz", min_value=-3.0, max_value=3.0, value=1.2, step=0.1, key="sz_3d")
        return scaling(sx, sy, sz)

    if preset == "Shear":
        axes = ["x", "y", "z"]
        axis_i = st.sidebar.selectbox("Shear axis (i)", axes, index=0, key="shear_i_3d")
        other_axes = [ax for ax in axes if ax != axis_i]
        axis_j = st.sidebar.selectbox("Direction axis (j)", other_axes, index=1, key="shear_j_3d")
        k_val = st.sidebar.slider(
            "Shear factor k", min_value=-3.0, max_value=3.0, value=1.0, step=0.1, key="shear_k_3d"
        )
        return shear_3d(axis_i, axis_j, k_val)

    if preset == "Reflection across plane":
        normal = _sidebar_vector_3d("Plane normal", (0.0, 0.0, 1.0), "ref_plane_3d")
        return reflection_3d(normal)

    if preset == "Projection onto plane":
        normal = _sidebar_vector_3d("Plane normal", (0.0, 0.0, 1.0), "proj_plane_3d")
        return project_onto_plane(normal)

    if preset == "Projection onto line":
        direction = _sidebar_vector_3d("Line direction", (1.0, 1.0, 0.0), "proj_line_3d")
        return project_onto_line(direction)

    return singular_example(3)


def main() -> None:
    """Render the Transformation Playground Streamlit application."""
    st.title("Transformation Playground")
    st.caption("Interactive Linear Algebra & Rank-Nullity Visualizer")

    st.sidebar.header("Controls")
    dimension = st.sidebar.radio("Dimension", ["2D", "3D"], index=0)
    dim = 2 if dimension == "2D" else 3

    matrix_error: str | None = None
    A: np.ndarray | None = None
    if dim == 2:
        mode = st.sidebar.radio("Matrix mode", ["Preset", "Custom matrix"], index=0)
        try:
            A = _build_matrix_2d_from_sidebar(mode)
        except ValueError as exc:
            matrix_error = str(exc)

        shape_name = st.sidebar.selectbox("Shape", ["Unit square", "Letter F", "House", "Circle"], index=1)
        t_anim = st.sidebar.slider(
            "Animation t: A(t) = (1 - t)I + tA",
            min_value=0.0,
            max_value=1.0,
            value=1.0,
            step=0.02,
        )
        show_basis = st.sidebar.checkbox("Show basis vectors", value=True)
        show_grid = st.sidebar.checkbox("Show grid", value=True)
        show_original = st.sidebar.checkbox("Show original shape", value=True)
    else:
        mode = st.sidebar.radio("Matrix mode", ["Preset", "Custom matrix"], index=0, key="mode_3d")
        try:
            A = _build_matrix_3d_from_sidebar(mode)
        except ValueError as exc:
            matrix_error = str(exc)

        shape_name = st.sidebar.selectbox(
            "Shape", ["Unit cube", "Tetrahedron", "Sphere", "3D Letter F"], index=0, key="shape_3d"
        )
        t_anim = st.sidebar.slider(
            "Animation t: A(t) = (1 - t)I + tA",
            min_value=0.0,
            max_value=1.0,
            value=1.0,
            step=0.02,
            key="t_anim_3d",
        )
        show_basis = st.sidebar.checkbox("Show basis vectors", value=True, key="show_basis_3d")
        show_grid = False
        show_original = st.sidebar.checkbox("Show original shape", value=True, key="show_original_3d")

    tabs = st.tabs(
        [
            "Transform",
            "Null space & Range",
            "Learn",
        ]
    )

    with tabs[0]:
        if matrix_error is not None or A is None:
            st.error(f"Invalid matrix input: {matrix_error}")
        else:
            matrix_sig = (dim, tuple(float(v) for v in A.ravel()))
            if st.session_state.get("last_matrix_sig") != matrix_sig:
                st.session_state["last_matrix_sig"] = matrix_sig
                st.session_state["inverse_applied"] = False

            invertible = is_invertible(A)
            inv_A = safe_inverse(A)
            inverse_active = bool(st.session_state.get("inverse_applied", False) and inv_A is not None)

            if inverse_active and inv_A is not None:
                A_display, _ = compose([A, inv_A])
            else:
                A_display = (1.0 - t_anim) * np.eye(dim, dtype=np.float64) + t_anim * A

            shape = _get_shape_2d(shape_name) if dim == 2 else _get_shape_3d(shape_name)

            plot_col, info_col = st.columns([2, 1], gap="large")

            with plot_col:
                try:
                    if dim == 2:
                        assert isinstance(shape, Shape2D)
                        fig = make_2d_figure(
                            shape.vertices,
                            shape.edges,
                            A_display,
                            show_basis=show_basis,
                            show_grid=show_grid,
                            show_original=show_original,
                        )
                    else:
                        assert isinstance(shape, Shape3D)
                        fig = make_3d_figure(
                            shape.vertices,
                            shape.edges,
                            shape.faces,
                            A_display,
                            show_basis=show_basis,
                            show_original=show_original,
                        )
                    st.plotly_chart(fig, width="stretch", key=f"transform_{dim}d")
                except ValueError as exc:
                    st.error(f"Could not render transformation: {exc}")

            with info_col:
                st.subheader("Matrix Analysis")
                st.markdown("**Matrix A**")
                st.table(_format_matrix_table(A))

                det_val = determinant(A)
                r_val = rank(A)
                n_val = nullity(A)

                st.markdown(f"**det(A):** {_det_description(det_val, invertible, dim)}")
                m1, m2, m3 = st.columns(3)
                m1.metric("Rank", r_val)
                m2.metric("Nullity", n_val)
                m3.metric("Invertible", "Yes" if invertible else "No")

                st.markdown(f"**Geometry:** {describe_geometry(A)}")

                st.divider()
                if not invertible or inv_A is None:
                    st.button("Apply inverse", disabled=True, width="stretch", key=f"apply_inv_dis_{dim}d")
                    st.caption("Disabled: det(A) = 0, so the matrix is singular and has no inverse.")
                elif not inverse_active:
                    if st.button("Apply inverse", width="stretch", key=f"apply_inv_{dim}d"):
                        st.session_state["inverse_applied"] = True
                        st.rerun()
                else:
                    st.success("Applied A⁻¹ to A·shape — returned to the original shape.")
                    if st.button("Return to transformed shape", width="stretch", key=f"ret_inv_{dim}d"):
                        st.session_state["inverse_applied"] = False
                        st.rerun()

    with tabs[1]:
        if matrix_error is not None or A is None:
            st.error(f"Invalid matrix input: {matrix_error}")
        else:
            shape = _get_shape_2d(shape_name) if dim == 2 else _get_shape_3d(shape_name)
            _render_nullrange_tab(A, shape, dim)

    with tabs[2]:
        _render_learn_tab()


if __name__ == "__main__":
    main()
