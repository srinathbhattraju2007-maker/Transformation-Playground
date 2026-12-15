"""Linear transformation matrices, composition, and matrix input parsing."""

from __future__ import annotations

import ast
from collections.abc import Sequence

import numpy as np


def _as_vector(vec: Sequence[float] | np.ndarray, expected_dim: int | None = None) -> np.ndarray:
    """Convert an input sequence or array to a validated 1D finite float64 vector."""
    arr = np.asarray(vec, dtype=np.float64)
    if arr.ndim == 2 and 1 in arr.shape:
        arr = arr.reshape(-1)
    elif arr.ndim != 1:
        raise ValueError(f"Expected a 1D vector, got array with shape {arr.shape}.")

    if arr.size == 0:
        raise ValueError("Vector cannot be empty.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Vector entries must be finite real numbers.")
    if expected_dim is not None and arr.size != expected_dim:
        raise ValueError(f"Expected a {expected_dim}D vector, got length {arr.size}.")
    return arr


def _parse_axis_index(axis: int | str) -> int:
    """Resolve a 3D axis specifier (0/1/2 or 'x'/'y'/'z') to an integer index."""
    if isinstance(axis, bool):
        raise ValueError(f"Invalid 3D axis: {axis!r}.")
    if isinstance(axis, (int, np.integer)):
        idx = int(axis)
        if idx not in (0, 1, 2):
            raise ValueError(f"Axis index must be 0, 1, or 2; got {idx}.")
        return idx
    if isinstance(axis, str):
        mapping = {"x": 0, "y": 1, "z": 2}
        key = axis.strip().lower()
        if key not in mapping:
            raise ValueError(f"Axis name must be 'x', 'y', or 'z'; got {axis!r}.")
        return mapping[key]
    raise ValueError(f"Invalid 3D axis type: {type(axis).__name__}.")


def rotation_2d(theta_deg: float) -> np.ndarray:
    """Return the 2x2 counterclockwise rotation matrix for angle theta_deg in degrees."""
    theta = np.deg2rad(float(theta_deg))
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]], dtype=np.float64)


def rotation_3d(axis: str, theta_deg: float) -> np.ndarray:
    """Return the 3x3 right-handed rotation matrix around 'x', 'y', or 'z' by theta_deg."""
    idx = _parse_axis_index(axis)
    theta = np.deg2rad(float(theta_deg))
    c, s = np.cos(theta), np.sin(theta)

    if idx == 0:
        return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)
    if idx == 1:
        return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def scaling(*factors: float) -> np.ndarray:
    """Return a diagonal scaling matrix for the given per-axis scale factors."""
    if not factors:
        raise ValueError("At least one scaling factor must be provided.")
    for f in factors:
        if isinstance(f, bool) or not isinstance(f, (int, float, np.number)):
            raise ValueError(f"Scaling factors must be real numbers, got {f!r}.")
    arr = np.asarray(factors, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Scaling factors must be finite real numbers.")
    return np.diag(arr)


def shear_2d(kx: float = 0.0, ky: float = 0.0) -> np.ndarray:
    """Return the 2x2 shear matrix [[1, kx], [ky, 1]]."""
    return np.array([[1.0, float(kx)], [float(ky), 1.0]], dtype=np.float64)


def shear_3d(i: int | str, j: int | str, k: float) -> np.ndarray:
    """Return the 3x3 elementary shear matrix I + k * e_i e_j^T for distinct axes i and j."""
    row = _parse_axis_index(i)
    col = _parse_axis_index(j)
    if row == col:
        raise ValueError("Shear axes i and j must be distinct.")
    mat = np.eye(3, dtype=np.float64)
    mat[row, col] = float(k)
    return mat


def reflection_2d(angle_deg: float) -> np.ndarray:
    """Return the 2x2 reflection matrix across the line at angle_deg degrees from the x-axis."""
    two_theta = np.deg2rad(2.0 * float(angle_deg))
    c, s = np.cos(two_theta), np.sin(two_theta)
    return np.array([[c, s], [s, -c]], dtype=np.float64)


def reflection_3d(normal: Sequence[float] | np.ndarray) -> np.ndarray:
    """Return the 3x3 Householder reflection matrix across the plane with the given normal."""
    n = _as_vector(normal, expected_dim=3)
    norm_sq = float(np.dot(n, n))
    if norm_sq == 0.0:
        raise ValueError("Normal vector for reflection_3d cannot be the zero vector.")
    return np.eye(3, dtype=np.float64) - 2.0 * np.outer(n, n) / norm_sq


def project_onto_line(u: Sequence[float] | np.ndarray) -> np.ndarray:
    """Return the orthogonal projection matrix u u^T / (u^T u) onto the line spanned by u."""
    u_vec = _as_vector(u)
    denom = float(np.dot(u_vec, u_vec))
    if denom == 0.0:
        raise ValueError("Direction vector u cannot be the zero vector.")
    return np.outer(u_vec, u_vec) / denom


def project_onto_plane(n: Sequence[float] | np.ndarray) -> np.ndarray:
    """Return the orthogonal projection matrix I - n n^T / (n^T n) onto the plane with normal n."""
    n_vec = _as_vector(n)
    if n_vec.size < 2:
        raise ValueError("Normal vector must have dimension at least 2.")
    denom = float(np.dot(n_vec, n_vec))
    if denom == 0.0:
        raise ValueError("Normal vector n cannot be the zero vector.")
    return np.eye(n_vec.size, dtype=np.float64) - np.outer(n_vec, n_vec) / denom


def singular_example(dim: int) -> np.ndarray:
    """Return an illustrative rank-deficient dim x dim matrix for dim >= 2."""
    if isinstance(dim, bool) or not isinstance(dim, (int, np.integer)) or dim < 2:
        raise ValueError(f"dim must be an integer >= 2, got {dim!r}.")
    dim_int = int(dim)
    if dim_int == 2:
        return np.array([[1.0, 2.0], [2.0, 4.0]], dtype=np.float64)
    if dim_int == 3:
        return np.array(
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]],
            dtype=np.float64,
        )
    diag = [1.0] * (dim_int - 1) + [0.0]
    return np.diag(np.array(diag, dtype=np.float64))


def compose(matrices: Sequence[np.ndarray]) -> tuple[np.ndarray, list[np.ndarray]]:
    """Compose matrices in application order, returning (product, intermediate_products).

    The first matrix in ``matrices`` is applied first and the last is applied on the left:
    for ``[M1, M2, M3]``, the returned product is ``M3 @ M2 @ M1`` and the intermediate
    products are ``[M1, M2 @ M1, M3 @ M2 @ M1]``.
    """
    if not matrices:
        raise ValueError("At least one matrix is required to compose.")

    converted: list[np.ndarray] = []
    for idx, mat in enumerate(matrices):
        arr = np.asarray(mat, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"Matrix at index {idx} must be 2D, got shape {arr.shape}.")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Matrix at index {idx} contains non-finite values.")
        converted.append(arr.copy())

    current = converted[0]
    intermediates: list[np.ndarray] = [current.copy()]
    for idx, nxt in enumerate(converted[1:], start=1):
        if nxt.shape[1] != current.shape[0]:
            raise ValueError(
                f"Incompatible matrix shapes at index {idx}: "
                f"cannot multiply {nxt.shape} by {current.shape}."
            )
        current = nxt @ current
        intermediates.append(current.copy())

    return current.copy(), intermediates


def _parse_numeric_scalar(value: object) -> float:
    """Convert a single parsed entry to float, rejecting booleans and non-finite values."""
    if isinstance(value, bool):
        raise ValueError(f"Boolean values are not valid numeric matrix entries: {value!r}.")
    if isinstance(value, (int, float, np.integer, np.floating)):
        num = float(value)
    elif isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            raise ValueError("Empty entry in matrix input.")
        try:
            num = float(stripped)
        except ValueError as exc:
            raise ValueError(f"Non-numeric matrix entry: {value!r}.") from exc
    else:
        raise ValueError(f"Non-numeric matrix entry: {value!r}.")

    if not np.isfinite(num):
        raise ValueError(f"Matrix entries must be finite real numbers, got {value!r}.")
    return num


def _parse_matrix_text(text: str) -> list[list[float]]:
    """Parse a string matrix from nested list syntax, semicolon rows, or newline rows."""
    stripped = text.strip()
    if not stripped:
        raise ValueError("Matrix input string cannot be empty.")

    if stripped.startswith("["):
        try:
            parsed = ast.literal_eval(stripped)
        except (SyntaxError, ValueError) as exc:
            raise ValueError(f"Could not parse matrix literal: {exc}") from exc
        if not isinstance(parsed, (list, tuple)) or not parsed:
            raise ValueError("Matrix literal must be a non-empty list of rows.")
        rows: list[list[float]] = []
        for row in parsed:
            if not isinstance(row, (list, tuple)):
                raise ValueError("Matrix must be a 2D list of rows.")
            rows.append([_parse_numeric_scalar(item) for item in row])
        return rows

    if ";" in stripped:
        raw_rows = [r.strip() for r in stripped.split(";") if r.strip()]
    else:
        raw_rows = [r.strip() for r in stripped.splitlines() if r.strip()]

    if not raw_rows:
        raise ValueError("Matrix input string contains no rows.")

    parsed_rows: list[list[float]] = []
    for raw_row in raw_rows:
        normalized = raw_row.replace(",", " ")
        tokens = [tok for tok in normalized.split() if tok]
        if not tokens:
            raise ValueError("Matrix contains an empty row.")
        parsed_rows.append([_parse_numeric_scalar(tok) for tok in tokens])
    return parsed_rows


def parse_matrix(
    text_or_list: str | Sequence[Sequence[float]] | np.ndarray,
) -> np.ndarray:
    """Validate and parse a numeric square 2x2 or 3x3 matrix from text or nested sequences."""
    if isinstance(text_or_list, str):
        rows = _parse_matrix_text(text_or_list)
    elif isinstance(text_or_list, np.ndarray):
        if text_or_list.ndim != 2:
            raise ValueError(
                f"Matrix must be 2D square (2x2 or 3x3), got shape {text_or_list.shape}."
            )
        if text_or_list.dtype == np.bool_ or np.issubdtype(text_or_list.dtype, np.complexfloating):
            raise ValueError(f"Matrix entries must be real numbers, got dtype {text_or_list.dtype}.")
        rows = [[_parse_numeric_scalar(val) for val in row] for row in text_or_list.tolist()]
    elif isinstance(text_or_list, Sequence):
        if not text_or_list:
            raise ValueError("Matrix input cannot be empty.")
        rows = []
        for row in text_or_list:
            if not isinstance(row, Sequence) or isinstance(row, (str, bytes)):
                raise ValueError("Matrix input must be a 2D sequence of rows.")
            rows.append([_parse_numeric_scalar(val) for val in row])
    else:
        raise ValueError(
            f"Unsupported matrix input type: {type(text_or_list).__name__}."
        )

    row_lengths = {len(r) for r in rows}
    if len(row_lengths) != 1:
        raise ValueError("All rows in the matrix must have the same number of columns.")

    n_rows = len(rows)
    n_cols = len(rows[0])
    if n_rows != n_cols:
        raise ValueError(f"Matrix must be square (2x2 or 3x3), got {n_rows}x{n_cols}.")
    if n_rows not in (2, 3):
        raise ValueError(f"Matrix must be 2x2 or 3x3, got {n_rows}x{n_cols}.")

    return np.array(rows, dtype=np.float64)
