"""Pytest unit tests for Transformation Playground Phase 1 core modules."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.linalg

from core.analysis import (
    describe_geometry,
    determinant,
    eigen_report,
    is_invertible,
    null_space_basis,
    nullity,
    range_basis,
    rank,
    rank_nullity_report,
    safe_inverse,
    svd_report,
    trace,
)
from core.linearity import (
    abs_map,
    check_additivity,
    check_homogeneity,
    square_coordinates,
    translation,
)
from core.shapes import (
    circle,
    grid_lines,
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


def test_rotations_orthogonal_det_one() -> None:
    """Verify 2D and 3D rotation matrices are orthogonal with determinant +1."""
    for angle in (0.0, 37.5, 90.0, -135.0, 360.0):
        r2 = rotation_2d(angle)
        assert r2.shape == (2, 2)
        assert np.allclose(r2.T @ r2, np.eye(2), atol=1e-12)
        assert np.isclose(np.linalg.det(r2), 1.0, atol=1e-12)

        for axis in ("x", "y", "z"):
            r3 = rotation_3d(axis, angle)
            assert r3.shape == (3, 3)
            assert np.allclose(r3.T @ r3, np.eye(3), atol=1e-12)
            assert np.isclose(np.linalg.det(r3), 1.0, atol=1e-12)

    with pytest.raises(ValueError):
        rotation_3d("w", 45.0)


def test_reflections_scaling_and_shears() -> None:
    """Verify reflections, scaling, and shear constructors produce expected matrices."""
    ref2 = reflection_2d(45.0)
    assert np.allclose(ref2 @ np.array([1.0, 0.0]), np.array([0.0, 1.0]), atol=1e-12)
    assert np.allclose(ref2.T @ ref2, np.eye(2), atol=1e-12)
    assert np.isclose(np.linalg.det(ref2), -1.0, atol=1e-12)

    ref3 = reflection_3d([0.0, 0.0, 2.0])
    assert np.allclose(ref3 @ np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, -3.0]), atol=1e-12)
    assert np.allclose(ref3.T @ ref3, np.eye(3), atol=1e-12)
    assert np.isclose(np.linalg.det(ref3), -1.0, atol=1e-12)

    sc = scaling(2.0, -3.0, 0.5)
    assert np.allclose(sc, np.diag([2.0, -3.0, 0.5]))

    sh2 = shear_2d(1.5, -0.5)
    assert np.allclose(sh2, np.array([[1.0, 1.5], [-0.5, 1.0]]))

    sh3 = shear_3d("x", "z", 2.5)
    assert np.isclose(np.linalg.det(sh3), 1.0, atol=1e-12)
    assert np.allclose(sh3 @ np.array([1.0, 2.0, 3.0]), np.array([8.5, 2.0, 3.0]))


def test_projections_idempotent_and_symmetric() -> None:
    """Verify line and plane projection matrices satisfy P @ P == P and P.T == P."""
    p_line_2d = project_onto_line([3.0, 4.0])
    assert p_line_2d.shape == (2, 2)
    assert np.allclose(p_line_2d @ p_line_2d, p_line_2d, atol=1e-12)
    assert np.allclose(p_line_2d.T, p_line_2d, atol=1e-12)
    assert rank(p_line_2d) == 1

    p_line_3d = project_onto_line([1.0, -2.0, 2.0])
    assert p_line_3d.shape == (3, 3)
    assert np.allclose(p_line_3d @ p_line_3d, p_line_3d, atol=1e-12)
    assert np.allclose(p_line_3d.T, p_line_3d, atol=1e-12)
    assert rank(p_line_3d) == 1

    p_plane = project_onto_plane([1.0, 1.0, 1.0])
    assert p_plane.shape == (3, 3)
    assert np.allclose(p_plane @ p_plane, p_plane, atol=1e-12)
    assert np.allclose(p_plane.T, p_plane, atol=1e-12)
    assert rank(p_plane) == 2

    with pytest.raises(ValueError):
        project_onto_line([0.0, 0.0])


def test_rank_nullity_100_random_matrices() -> None:
    """Verify rank + nullity == n across 100 random full-rank and rank-deficient matrices."""
    rng = np.random.default_rng(42)
    matrices: list[np.ndarray] = []

    for i in range(50):
        m = int(rng.integers(2, 6))
        n = int(rng.integers(2, 6))
        if i % 3 == 0:
            m = n
        matrices.append(rng.normal(size=(m, n)))

    for i in range(50):
        m = int(rng.integers(2, 6))
        n = int(rng.integers(2, 6))
        if i % 2 == 0:
            m = n
        target_rank = 0 if i == 0 else int(rng.integers(1, min(m, n)))
        if target_rank == 0:
            matrices.append(np.zeros((m, n), dtype=float))
        else:
            left = rng.normal(size=(m, target_rank))
            right = rng.normal(size=(target_rank, n))
            matrices.append(left @ right)

    assert len(matrices) == 100
    for mat in matrices:
        report = rank_nullity_report(mat)
        assert report["holds"] is True
        assert report["rank"] + report["nullity"] == report["n"]
        assert rank(mat) + nullity(mat) == mat.shape[1]


def test_null_space_basis_annihilates_matrix() -> None:
    """Verify A @ v ~ 0 for every null space basis vector and cross-check against SciPy."""
    rng = np.random.default_rng(123)
    test_matrices = [
        singular_example(2),
        singular_example(3),
        project_onto_plane([0.0, 0.0, 1.0]),
        np.zeros((3, 3), dtype=float),
        rng.normal(size=(4, 1)) @ rng.normal(size=(1, 4)),
    ]

    for mat in test_matrices:
        n_basis = null_space_basis(mat)
        expected_nullity = nullity(mat)
        assert n_basis.shape == (mat.shape[1], expected_nullity)
        assert np.allclose(mat @ n_basis, 0.0, atol=1e-9)
        assert np.allclose(n_basis.T @ n_basis, np.eye(expected_nullity), atol=1e-9)

        scipy_basis = scipy.linalg.null_space(mat)
        assert scipy_basis.shape == n_basis.shape
        if expected_nullity > 0:
            assert np.allclose(n_basis @ (n_basis.T @ scipy_basis), scipy_basis, atol=1e-7)


def test_range_basis_spans_column_space() -> None:
    """Verify range_basis provides an orthonormal basis spanning all columns of A."""
    rng = np.random.default_rng(99)
    test_matrices = [
        singular_example(2),
        singular_example(3),
        project_onto_line([1.0, 2.0, -1.0]),
        rng.normal(size=(3, 2)) @ rng.normal(size=(2, 4)),
        rotation_3d("y", 25.0),
    ]

    for mat in test_matrices:
        r_basis = range_basis(mat)
        r = rank(mat)
        assert r_basis.shape == (mat.shape[0], r)
        assert np.allclose(r_basis.T @ r_basis, np.eye(r), atol=1e-9)
        reconstructed = r_basis @ (r_basis.T @ mat)
        assert np.allclose(reconstructed, mat, atol=1e-9)


def test_compose_order() -> None:
    """Verify compose multiplies left-ward (last on the left) and returns cumulative intermediates."""
    m1 = scaling(2.0, 1.0)
    m2 = rotation_2d(90.0)
    m3 = shear_2d(1.5, 0.0)

    product, intermediates = compose([m1, m2, m3])
    assert len(intermediates) == 3
    assert np.allclose(intermediates[0], m1)
    assert np.allclose(intermediates[1], m2 @ m1)
    assert np.allclose(intermediates[2], m3 @ m2 @ m1)
    assert np.allclose(product, m3 @ m2 @ m1)
    assert not np.allclose(product, m1 @ m2 @ m3)

    vec = np.array([1.0, 2.0])
    assert np.allclose(product @ vec, m3 @ (m2 @ (m1 @ vec)))


def test_linearity_checks_pass_for_matrices_and_fail_for_nonlinear_maps() -> None:
    """Verify linearity checks pass for linear matrices and fail for non-linear maps."""
    u = np.array([1.5, -2.0])
    v = np.array([-0.5, 3.0])
    c = -2.5

    for mat in (rotation_2d(30.0), shear_2d(2.0, -1.0), singular_example(2)):
        add_res = check_additivity(mat, u, v)
        hom_res = check_homogeneity(mat, u, c)
        assert add_res["passed"] is True
        assert hom_res["passed"] is True
        assert np.allclose(add_res["lhs"], add_res["rhs"])
        assert np.allclose(hom_res["lhs"], hom_res["rhs"])

    trans = translation([1.0, -2.0])
    assert check_additivity(trans, u, v)["passed"] is False
    assert check_homogeneity(trans, u, c)["passed"] is False

    assert check_additivity(square_coordinates, u, v)["passed"] is False
    assert check_homogeneity(square_coordinates, u, c)["passed"] is False

    assert check_additivity(abs_map, u, v)["passed"] is False
    assert check_homogeneity(abs_map, u, c)["passed"] is False


def test_parse_matrix_valid_and_invalid() -> None:
    """Verify parse_matrix accepts valid 2x2/3x3 inputs and rejects invalid ones."""
    expected_2x2 = np.array([[1.0, 2.0], [3.0, 4.0]])
    assert np.allclose(parse_matrix("1 2; 3 4"), expected_2x2)
    assert np.allclose(parse_matrix("1, 2\n3, 4"), expected_2x2)
    assert np.allclose(parse_matrix("[[1, 2], [3, 4]]"), expected_2x2)
    assert np.allclose(parse_matrix([[1, 2], [3, 4]]), expected_2x2)

    expected_3x3 = np.eye(3)
    assert np.allclose(parse_matrix("1 0 0; 0 1 0; 0 0 1"), expected_3x3)

    for bad_input in ("", "1 2; 3", "1 2 3; 4 5 6", "1 a; 3 4", [[True, False], [0, 1]], [[1, 2, 3, 4]]):
        with pytest.raises(ValueError):
            parse_matrix(bad_input)


def test_analysis_helpers_eigen_svd_and_geometry() -> None:
    """Verify determinant, trace, safe_inverse, eigen_report, svd_report, and describe_geometry."""
    s_mat = singular_example(3)
    assert is_invertible(s_mat) is False
    assert safe_inverse(s_mat) is None
    assert np.isclose(determinant(s_mat), 0.0)
    assert np.isclose(trace(s_mat), 2.0)
    assert "z-axis collapses to the origin" in describe_geometry(s_mat)

    inv_mat = np.array([[2.0, 1.0], [0.0, 3.0]])
    assert is_invertible(inv_mat) is True
    inv = safe_inverse(inv_mat)
    assert inv is not None
    assert np.allclose(inv @ inv_mat, np.eye(2))

    eig_rot = eigen_report(rotation_2d(90.0))
    assert eig_rot["has_complex"] is True
    assert eig_rot["real_eigenvalues"].size == 0

    eig_diag = eigen_report(scaling(3.0, 1.0))
    assert eig_diag["has_complex"] is False
    assert np.allclose(eig_diag["real_eigenvalues"], np.array([3.0, 1.0]))

    svd = svd_report(inv_mat)
    assert np.allclose(svd["U"] @ np.diag(svd["S"]) @ svd["Vt"], inv_mat)


def test_shapes_2d_and_3d_geometry() -> None:
    """Verify all 2D and 3D shape generators return valid dim x N arrays, edges, and faces."""
    for fn_2d in (unit_square, letter_f_2d, house, circle, grid_lines):
        verts, edges = fn_2d()
        assert verts.ndim == 2 and verts.shape[0] == 2 and verts.shape[1] > 0
        assert len(edges) > 0
        n_verts = verts.shape[1]
        assert all(0 <= i < n_verts and 0 <= j < n_verts for i, j in edges)

    for fn_3d in (unit_cube, tetrahedron, sphere_mesh, letter_f_3d):
        verts, edges, faces = fn_3d()
        assert verts.ndim == 2 and verts.shape[0] == 3 and verts.shape[1] > 0
        assert len(edges) > 0 and len(faces) > 0
        n_verts = verts.shape[1]
        assert all(0 <= i < n_verts and 0 <= j < n_verts for i, j in edges)
        assert all(all(0 <= idx < n_verts for idx in face) for face in faces)
