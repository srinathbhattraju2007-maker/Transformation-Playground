"""Matrix diagnostics: rank-nullity theorem, SVD, eigendecomposition, and geometry."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.linalg import null_space as scipy_null_space

TOL: float = 1e-10


def _as_2d_float(A: np.ndarray | list[list[float]], *, square: bool = False) -> np.ndarray:
    """Convert input matrix to a validated finite 2D float64 array."""
    arr = np.asarray(A, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2D matrix, got array with shape {arr.shape}.")
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"Matrix dimensions must be non-empty, got shape {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Matrix entries must be finite real numbers.")
    if square and arr.shape[0] != arr.shape[1]:
        raise ValueError(f"Expected a square matrix, got shape {arr.shape}.")
    return arr


def _validate_tol(tol: float) -> float:
    """Validate that tolerance is a finite non-negative float."""
    tol_val = float(tol)
    if not np.isfinite(tol_val) or tol_val < 0.0:
        raise ValueError(f"Tolerance must be a finite non-negative number, got {tol!r}.")
    return tol_val


def rank(A: np.ndarray, tol: float = TOL) -> int:
    """Return the numerical rank of matrix A as the count of singular values > tol."""
    arr = _as_2d_float(A)
    tol_val = _validate_tol(tol)
    singular_values = np.linalg.svd(arr, compute_uv=False)
    return int(np.sum(singular_values > tol_val))


def nullity(A: np.ndarray, tol: float = TOL) -> int:
    """Return the nullity (n - rank) of matrix A."""
    arr = _as_2d_float(A)
    n = int(arr.shape[1])
    return n - rank(arr, tol=tol)


def determinant(A: np.ndarray) -> float:
    """Return the determinant of square matrix A."""
    arr = _as_2d_float(A, square=True)
    return float(np.linalg.det(arr))


def trace(A: np.ndarray) -> float:
    """Return the trace (sum of diagonal entries) of square matrix A."""
    arr = _as_2d_float(A, square=True)
    return float(np.trace(arr))


def is_invertible(A: np.ndarray, tol: float = TOL) -> bool:
    """Return True if square matrix A has full numerical rank within tol."""
    arr = _as_2d_float(A, square=True)
    return rank(arr, tol=tol) == int(arr.shape[0])


def safe_inverse(A: np.ndarray, tol: float = TOL) -> np.ndarray | None:
    """Return the inverse of A if it is invertible within tol, otherwise return None."""
    arr = _as_2d_float(A, square=True)
    if not is_invertible(arr, tol=tol):
        return None
    return np.linalg.inv(arr)


def null_space_basis(A: np.ndarray, tol: float = TOL) -> np.ndarray:
    """Return an orthonormal basis for the null space of A as columns of an (n, nullity) array.

    Uses full SVD (right singular vectors whose singular values are <= tol) and
    cross-checks the resulting subspace against ``scipy.linalg.null_space``.
    """
    arr = _as_2d_float(A)
    tol_val = _validate_tol(tol)
    n = int(arr.shape[1])

    _, s, vt = np.linalg.svd(arr, full_matrices=True)
    s_full = np.zeros(n, dtype=np.float64)
    s_full[: len(s)] = s

    null_mask = s_full <= tol_val
    basis = vt[null_mask].T.copy()

    # Cross-check against scipy.linalg.null_space when threshold alignment is unambiguous
    if s.size == 0 or s[0] == 0.0:
        sp_basis = scipy_null_space(arr)
        if sp_basis.shape != basis.shape:
            raise RuntimeError(
                f"Null space cross-check failed: SVD gave {basis.shape}, SciPy gave {sp_basis.shape}."
            )
    elif s[0] > tol_val and np.all(np.abs(s - tol_val) > 1e-12 * max(1.0, float(s[0]))):
        rcond = tol_val / float(s[0])
        sp_basis = scipy_null_space(arr, rcond=rcond)
        if sp_basis.shape != basis.shape:
            raise RuntimeError(
                f"Null space dimension mismatch: SVD gave {basis.shape}, SciPy gave {sp_basis.shape}."
            )
        if basis.shape[1] > 0:
            proj_svd = basis @ basis.T
            proj_sp = sp_basis @ sp_basis.T
            if not np.allclose(proj_svd, proj_sp, atol=1e-7):
                raise RuntimeError("Null space subspace mismatch between SVD and SciPy.")

    return basis


def range_basis(A: np.ndarray, tol: float = TOL) -> np.ndarray:
    """Return an orthonormal basis for the range (column space) of A via SVD."""
    arr = _as_2d_float(A)
    tol_val = _validate_tol(tol)
    u, s, _ = np.linalg.svd(arr, full_matrices=True)
    mask = s > tol_val
    return u[:, : len(s)][:, mask].copy()


def eigen_report(A: np.ndarray, tol: float = TOL) -> dict[str, Any]:
    """Compute eigendecomposition of square matrix A, returning real eigenpairs and complex flag."""
    arr = _as_2d_float(A, square=True)
    tol_val = _validate_tol(tol)

    eigvals, eigvecs = np.linalg.eig(arr)
    is_real = np.abs(eigvals.imag) <= tol_val
    has_complex = bool(not np.all(is_real))

    real_vals = eigvals[is_real].real.astype(np.float64)
    real_vecs = eigvecs[:, is_real].real.astype(np.float64)

    # Normalize each real eigenvector column to unit Euclidean length
    for col in range(real_vecs.shape[1]):
        norm = float(np.linalg.norm(real_vecs[:, col]))
        if norm > 0.0:
            real_vecs[:, col] /= norm

    return {
        "has_complex": has_complex,
        "real_eigenvalues": real_vals,
        "real_eigenvectors": real_vecs,
        "complex_eigenvalues": eigvals[~is_real],
    }


def svd_report(A: np.ndarray) -> dict[str, np.ndarray]:
    """Return the full singular value decomposition A = U @ diag(S) @ Vt."""
    arr = _as_2d_float(A)
    u, s, vt = np.linalg.svd(arr, full_matrices=True)
    return {"U": u, "S": s, "Vt": vt}


def rank_nullity_report(A: np.ndarray, tol: float = TOL) -> dict[str, Any]:
    """Return a summary verifying the Rank-Nullity Theorem (rank + nullity == n)."""
    arr = _as_2d_float(A)
    tol_val = _validate_tol(tol)
    n = int(arr.shape[1])
    r = rank(arr, tol=tol_val)
    nul = nullity(arr, tol=tol_val)
    null_b = null_space_basis(arr, tol=tol_val)
    range_b = range_basis(arr, tol=tol_val)
    return {
        "n": n,
        "rank": r,
        "nullity": nul,
        "null_basis": null_b,
        "range_basis": range_b,
        "holds": bool(r + nul == n),
    }


def _describe_axis_or_direction(vec: np.ndarray, dim: int) -> str:
    """Format a unit direction vector as a coordinate axis name if aligned, else coordinates."""
    axis_names = ["x-axis", "y-axis", "z-axis"]
    if dim <= 3:
        for i in range(dim):
            if abs(abs(float(vec[i])) - 1.0) < 1e-6:
                return f"the {axis_names[i]}"
    coords = ", ".join(f"{float(x):.2f}" for x in vec)
    return f"the line along ({coords})"


def _describe_null_collapse(null_basis: np.ndarray, n: int) -> str:
    """Describe which subspace collapses to the origin for a singular transformation."""
    nul = null_basis.shape[1]
    if nul == 1:
        direction = _describe_axis_or_direction(null_basis[:, 0], n)
        return f"{direction} collapses to the origin"
    if n == 3 and nul == 2:
        normal = np.cross(null_basis[:, 0], null_basis[:, 1])
        norm = float(np.linalg.norm(normal))
        if norm > 1e-8:
            normal /= norm
            plane_names = ["yz-plane", "xz-plane", "xy-plane"]
            for i in range(3):
                if abs(abs(float(normal[i])) - 1.0) < 1e-6:
                    return f"the {plane_names[i]} collapses to the origin"
        return "a 2D plane collapses to the origin"
    return f"a {nul}D subspace collapses to the origin"


def describe_geometry(A: np.ndarray, tol: float = TOL) -> str:
    """Return a plain-English description of the geometric action of matrix A."""
    arr = _as_2d_float(A)
    tol_val = _validate_tol(tol)
    m, n = arr.shape
    r = rank(arr, tol=tol_val)

    if m != n:
        return (
            f"maps {n}D space into {m}D space with rank {r} "
            f"(nullity {n - r})"
        )

    if r == 0:
        return f"collapses all of {n}D space to the origin"

    if np.allclose(arr, np.eye(n, dtype=np.float64), atol=tol_val):
        return f"identity transformation: leaves {n}D space unchanged"

    if r < n:
        null_b = null_space_basis(arr, tol=tol_val)
        collapse_msg = _describe_null_collapse(null_b, n)
        if n == 2:
            target = "a line"
        elif n == 3 and r == 2:
            target = "a plane"
        elif n == 3 and r == 1:
            target = "a line"
        else:
            target = f"a {r}D subspace"

        is_ortho_proj = (
            np.allclose(arr @ arr, arr, atol=1e-7)
            and np.allclose(arr.T, arr, atol=1e-7)
        )
        verb = "projects" if is_ortho_proj else "squashes"
        qualifier = " orthogonally" if is_ortho_proj else ""
        return f"{verb} {n}D space{qualifier} onto {target}; {collapse_msg}"

    # Full-rank square matrix
    det = determinant(arr)
    is_ortho = np.allclose(arr.T @ arr, np.eye(n, dtype=np.float64), atol=1e-7)
    if is_ortho:
        if det > 0.0:
            if n == 2:
                angle = float(np.degrees(np.arctan2(arr[1, 0], arr[0, 0])))
                return (
                    f"rotates 2D space by {angle:.1f} deg "
                    "(preserves lengths and orientation)"
                )
            if n == 3:
                cos_t = float(np.clip((trace(arr) - 1.0) / 2.0, -1.0, 1.0))
                angle = float(np.degrees(np.arccos(cos_t)))
                return (
                    f"rotates 3D space by {angle:.1f} deg "
                    "(preserves lengths and orientation)"
                )
            return f"orthogonal rotation in {n}D space (preserves lengths and orientation)"
        if n == 2:
            return "reflects 2D space across a line through the origin (reverses orientation)"
        if n == 3:
            return "reflects or improperly rotates 3D space (reverses orientation)"
        return f"improper orthogonal map in {n}D space (reverses orientation)"

    if np.allclose(arr, np.diag(np.diag(arr)), atol=1e-7):
        factors = ", ".join(f"{float(v):.3g}" for v in np.diag(arr))
        measure = "area" if n == 2 else "volume"
        return f"scales {n}D space along coordinate axes by ({factors}) ({measure} factor {abs(det):.3g}x)"

    if (
        np.allclose(np.diag(arr), 1.0, atol=1e-7)
        and abs(det - 1.0) < 1e-7
        and (
            np.allclose(arr, np.triu(arr), atol=1e-7)
            or np.allclose(arr, np.tril(arr), atol=1e-7)
        )
    ):
        measure = "area" if n == 2 else "volume"
        return f"shears {n}D space while preserving {measure} (det = {det:.3g})"

    orientation = "preserves orientation" if det > 0.0 else "reverses orientation"
    measure = "area" if n == 2 else "volume"
    return f"invertible linear map on {n}D space: {orientation} and scales {measure} by {abs(det):.3g}x"
