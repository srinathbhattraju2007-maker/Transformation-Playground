"""Linearity property checks (additivity and homogeneity) and non-linear counterexamples."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

MapLike = Callable[[np.ndarray], np.ndarray] | np.ndarray


def _to_callable(T: MapLike) -> Callable[[np.ndarray], np.ndarray]:
    """Convert a matrix or callable into a vector-valued mapping function."""
    if isinstance(T, np.ndarray):
        mat = np.asarray(T, dtype=np.float64)
        if mat.ndim != 2:
            raise ValueError(f"Matrix T must be 2D, got shape {mat.shape}.")
        return lambda x: mat @ x
    if callable(T):
        return T
    raise TypeError(f"T must be a callable or 2D numpy ndarray, got {type(T).__name__}.")


def check_additivity(
    T: MapLike,
    u: Sequence[float] | np.ndarray,
    v: Sequence[float] | np.ndarray,
    tol: float = 1e-10,
) -> dict[str, Any]:
    """Check whether T(u + v) == T(u) + T(v) within tol, returning both sides and pass/fail."""
    fn = _to_callable(T)
    u_arr = np.asarray(u, dtype=np.float64)
    v_arr = np.asarray(v, dtype=np.float64)
    if u_arr.shape != v_arr.shape:
        raise ValueError(f"Vectors u and v must have the same shape, got {u_arr.shape} and {v_arr.shape}.")

    lhs = np.asarray(fn(u_arr + v_arr), dtype=np.float64)
    rhs = np.asarray(fn(u_arr), dtype=np.float64) + np.asarray(fn(v_arr), dtype=np.float64)
    passed = bool(lhs.shape == rhs.shape and np.allclose(lhs, rhs, atol=tol, rtol=tol))
    diff = float(np.linalg.norm(lhs - rhs)) if lhs.shape == rhs.shape else float("inf")
    return {"lhs": lhs, "rhs": rhs, "passed": passed, "diff": diff}


def check_homogeneity(
    T: MapLike,
    u: Sequence[float] | np.ndarray,
    c: float,
    tol: float = 1e-10,
) -> dict[str, Any]:
    """Check whether T(c * u) == c * T(u) within tol, returning both sides and pass/fail."""
    fn = _to_callable(T)
    u_arr = np.asarray(u, dtype=np.float64)
    scalar = float(c)

    lhs = np.asarray(fn(scalar * u_arr), dtype=np.float64)
    rhs = scalar * np.asarray(fn(u_arr), dtype=np.float64)
    passed = bool(lhs.shape == rhs.shape and np.allclose(lhs, rhs, atol=tol, rtol=tol))
    diff = float(np.linalg.norm(lhs - rhs)) if lhs.shape == rhs.shape else float("inf")
    return {"lhs": lhs, "rhs": rhs, "passed": passed, "diff": diff}


def check_linearity(
    T: MapLike,
    u: Sequence[float] | np.ndarray,
    v: Sequence[float] | np.ndarray,
    c: float,
    tol: float = 1e-10,
) -> dict[str, Any]:
    """Check both additivity and homogeneity for mapping T on sample inputs u, v, and scalar c."""
    add_res = check_additivity(T, u, v, tol=tol)
    hom_res = check_homogeneity(T, u, c, tol=tol)
    return {
        "additivity": add_res,
        "homogeneity": hom_res,
        "passed": bool(add_res["passed"] and hom_res["passed"]),
    }


def translation(shift: Sequence[float] | np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
    """Return a non-linear translation map x -> x + shift (fails linearity when shift != 0)."""
    shift_vec = np.asarray(shift, dtype=np.float64).reshape(-1)
    if shift_vec.size == 0:
        raise ValueError("Translation shift vector cannot be empty.")
    if not np.all(np.isfinite(shift_vec)):
        raise ValueError("Translation shift entries must be finite real numbers.")

    def _translate(x: np.ndarray) -> np.ndarray:
        """Translate a vector (dim,) or vertex array (dim, N) by shift."""
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim == 1:
            if arr.shape[0] != shift_vec.shape[0]:
                raise ValueError(
                    f"Expected vector of length {shift_vec.shape[0]}, got {arr.shape[0]}."
                )
            return arr + shift_vec
        if arr.ndim == 2:
            if arr.shape[0] != shift_vec.shape[0]:
                raise ValueError(
                    f"Expected vertex array with {shift_vec.shape[0]} rows, got {arr.shape[0]}."
                )
            return arr + shift_vec[:, np.newaxis]
        raise ValueError(f"Expected 1D vector or 2D vertex array, got shape {arr.shape}.")

    return _translate


def square_coordinates(x: np.ndarray) -> np.ndarray:
    """Non-linear map that squares each coordinate element-wise: T(x)_i = x_i^2."""
    arr = np.asarray(x, dtype=np.float64)
    return arr * arr


def abs_map(x: np.ndarray) -> np.ndarray:
    """Non-linear map that takes the absolute value of each coordinate: T(x)_i = |x_i|."""
    arr = np.asarray(x, dtype=np.float64)
    return np.abs(arr)
