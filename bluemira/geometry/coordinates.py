# SPDX-FileCopyrightText: 2021-present M. Coleman, J. Cook, F. Franza
# SPDX-FileCopyrightText: 2021-present I.A. Maione, S. McIntosh
# SPDX-FileCopyrightText: 2021-present J. Morris, D. Short
#
# SPDX-License-Identifier: LGPL-2.1-or-later

"""
Utility for sets of coordinates
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable
from enum import Enum, auto
from itertools import count, starmap
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numba as nb
import numpy as np
from scipy.interpolate import interp1d
from scipy.spatial import ConvexHull
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation

from bluemira.base.constants import EPS
from bluemira.base.look_and_feel import bluemira_warn
from bluemira.geometry.constants import CROSS_P_TOL, DOT_P_TOL
from bluemira.geometry.error import CoordinatesError
from bluemira.utilities.tools import cross2d_numba, cross_2d, cross_2d_3d, json_writer

if TYPE_CHECKING:
    import numpy.typing as npt

    from bluemira.geometry.plane import BluemiraPlane


DIM = 3


# =============================================================================
# Pre-processing utilities
# =============================================================================
class RotationAxis(Enum):
    """Enumeration of rotation axes."""

    X = auto()
    Y = auto()
    Z = auto()

    @classmethod
    def _missing_(cls, value: object | str | RotationAxis) -> RotationAxis:
        if isinstance(value, str):
            try:
                return cls[value.upper()]
            except KeyError:
                pass
        raise CoordinatesError(
            f"Invalid rotation axis: {value}. Choose from: {(*cls._member_names_,)}"
        )


def xyz_process(func):
    """
    Decorator for parsing x, y, z coordinates to numpy float arrays and dimension
    checking.

    Returns
    -------
    :
        Decorator for parsing x, y, z coordinates to numpy float arrays and dimension
        checking.
    """

    def wrapper(x, y, z=None):
        _validate_coordinates(x, y, z)
        x = np.ascontiguousarray(x, dtype=np.float64)
        y = np.ascontiguousarray(y, dtype=np.float64)
        if z is not None:
            z = np.ascontiguousarray(z, dtype=np.float64)

        return func(x, y, z)

    return wrapper


def _validate_coordinates(x, y, z=None):
    if z is None:
        if len(x) != len(y):
            raise CoordinatesError(
                "All coordinates must have the same length but "
                f"got len(x) = {len(x)}, len(y) = {len(y)}"
            )
    elif not len(x) == len(y) == len(z):
        raise CoordinatesError(
            "All coordinates must have the same length but "
            f"got len(x) = {len(x)}, len(y) = {len(y)}, len(z) = {len(z)}"
        )


# =============================================================================
# Tools and calculations for sets of coordinates
# =============================================================================


def vector_lengthnorm(
    x: np.ndarray, y: np.ndarray, z: np.ndarray | None = None
) -> np.ndarray:
    """
    Get a normalised 1-D parameterisation of a set of x-y(-z) coordinates.

    Parameters
    ----------
    x:
        The x coordinates
    y:
        The y coordinates
    z:
        The z coordinates. If None, carries out the operation in 2-D

    Returns
    -------
    The normalised length vector

    Notes
    -----
    The normalized length vector is:

    .. math::
        \\text{Normalized Length} = \\frac{L}{L[-1]}

    where

    .. math::
        L = \\sum_{i=0}^{n-1} \\sqrt{(\\Delta x_i)^2 + (\\Delta y_i)^2 + (\\Delta z_i)^2}

    Where :math:`\\Delta x_i`, :math:`\\Delta y_i`, and :math:`\\Delta z_i` are the
    finite differences along the x, y, and z dimensions, respectively for the i-th
    index. n is the length of the array of coordinates.
    """
    coords = [x, y] if z is None else [x, y, z]
    dl_vectors = np.sqrt(np.sum([np.diff(ci) ** 2 for ci in coords], axis=0))
    length_ = np.append(0, np.cumsum(dl_vectors))
    return length_ / length_[-1]


def interpolate_points(
    x: np.ndarray, y: np.ndarray, z: np.ndarray, n_points: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Interpolate points.

    Parameters
    ----------
    x:
        The x coordinates
    y:
        The y coordinates
    z:
        The z coordinates
    n_points:
        number of points

    Returns
    -------
    x:
        The interpolated x coordinates
    y:
        The interpolated y coordinates
    z:
        The interpolated z coordinates
    """
    linterp = np.linspace(0, 1, int(n_points))
    return _interpolate_points(linterp, x, y, z)


def _interpolate_points(linterp, x, y, z) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ll = vector_lengthnorm(x, y, z)
    x = interp1d(ll, x)(linterp)
    y = interp1d(ll, y)(linterp)
    z = interp1d(ll, z)(linterp)
    return x, y, z


def interpolate_midpoints(
    x: np.ndarray, y: np.ndarray, z: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Interpolate the points adding the midpoint of each segment to the points.

    Parameters
    ----------
    x:
        The x coordinates
    y:
        The y coordinates
    z:
        The z coordinates

    Returns
    -------
    x:
        The interpolated x coordinates
    y:
        The interpolated y coordinates
    z:
        The interpolated z coordinates
    """
    xyz = np.c_[x, y, z]
    xyz_new = xyz[:, :-1] + np.diff(xyz) / 2
    xyz_new = np.insert(xyz_new, np.arange(len(x) - 1), xyz[:, :-1], axis=1)
    xyz_new = np.append(xyz_new, xyz[:, -1].reshape(3, 1), axis=1)
    return xyz_new[0], xyz_new[1], xyz_new[2]


@nb.jit(cache=True, nopython=True)
def get_normal_vector(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """
    Calculate the normal vector from a series of planar points.

    Parameters
    ----------
    x:
        The x coordinates
    y:
        The y coordinates
    z:
        The z coordinates

    Returns
    -------
    The normalised normal vector

    Raises
    ------
    CoordinatesError
        Cannot find normal vector or arrays not of equal length >= 3
    """
    if len(x) < DIM:
        raise CoordinatesError(
            "Cannot get a normal vector for a set of points with length less than 3."
        )

    if not (len(x) == len(y) == len(z)):
        raise CoordinatesError("Point coordinate vectors must be of equal length.")

    n_hat = np.array([0.0, 0.0, 0.0])  # Force numba to type to floats
    p1 = np.array([x[0], y[0], z[0]])
    p2 = np.array([x[1], y[1], z[1]])
    v1 = p2 - p1

    # Force length 3 vectors to access index 2 without raising IndexErrors elsewhere
    i_max = max(3, len(x) - 1)
    for i in range(2, i_max):
        p3 = np.array([x[i], y[i], z[i]])
        v2 = p3 - p2

        if np.all(np.abs(v2) < EPS):  # np.allclose not available in numba
            v2 = p3 - p1
            if np.all(np.abs(v2) < EPS):
                continue

        n_hat[:] = np.cross(v1, v2)

        if not np.all(np.abs(n_hat) < EPS):
            break
    else:
        raise CoordinatesError("Unable to find a normal vector from set of points.")

    return n_hat / np.linalg.norm(n_hat)


@xyz_process
def get_perimeter(x: np.ndarray, y: np.ndarray, z: np.ndarray | None = None) -> float:
    """
    Calculate the perimeter of a set of coordinates.

    Parameters
    ----------
    x:
        The x coordinates
    y:
        The y coordinates
    z:
        The z coordinates

    Returns
    -------
    The perimeter of the coordinates
    """
    if z is None:
        return get_perimeter_2d(x, y)
    return get_perimeter_3d(x, y, z)


@nb.jit(cache=True, nopython=True)
def get_perimeter_2d(x: np.ndarray, y: np.ndarray) -> float:
    """
    Calculate the perimeter of a 2-D set of coordinates.

    Parameters
    ----------
    x:
        The x coordinates
    y:
        The y coordinates

    Returns
    -------
    The perimeter of the coordinates
    """
    dx = x[1:] - x[:-1]
    dy = y[1:] - y[:-1]
    return np.sum(np.sqrt(dx**2 + dy**2))


@nb.jit(cache=True, nopython=True)
def get_perimeter_3d(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    """
    Calculate the perimeter of a set of 3-D coordinates.

    Parameters
    ----------
    x:
        The x coordinates
    y:
        The y coordinates
    z:
        The z coordinates

    Returns
    -------
    The perimeter of the coordinates
    """
    return np.sum(_get_perim_3d(x, y, z))


@nb.jit(cache=True, nopython=True)
def _get_perim_3d(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    """
    Calculate the perimeter of a set of 3-D coordinates.

    Parameters
    ----------
    x:
        The x coordinates
    y:
        The y coordinates
    z:
        The z coordinates

    Returns
    -------
    The perimeter of the coordinates
    """
    dx = x[1:] - x[:-1]
    dy = y[1:] - y[:-1]
    dz = z[1:] - z[:-1]
    return np.sqrt(dx**2 + dy**2 + dz**2)


@xyz_process
def get_area(x: np.ndarray, y: np.ndarray, z: np.ndarray | None = None) -> float:
    """
    Calculate the area inside a closed polygon with x, y coordinate vectors.
    `Link Shoelace method <https://en.wikipedia.org/wiki/Shoelace_formula>`_

    Parameters
    ----------
    x:
        The first set of coordinates [m]
    y:
        The second set of coordinates [m]
    z:
        The third set of coordinates or None (for a 2-D polygon)

    Returns
    -------
    The area of the polygon [m^2]
    """
    if z is None:
        return get_area_2d(x, y)
    return get_area_3d(x, y, z)


@nb.jit(cache=True, nopython=True)
def get_area_2d(x: np.ndarray, y: np.ndarray) -> float:
    """
    Calculate the area inside a closed polygon with x, y coordinate vectors.
    `Link Shoelace method <https://en.wikipedia.org/wiki/Shoelace_formula>`_

    Parameters
    ----------
    x:
        The first set of coordinates [m]
    y:
        The second set of coordinates [m]

    Returns
    -------
    The area of the polygon [m^2]
    """
    # No np.roll in numba
    x = np.ascontiguousarray(x)
    y = np.ascontiguousarray(y)
    x1 = np.append(x[-1], x[:-1])
    y1 = np.append(y[-1], y[:-1])
    return 0.5 * np.abs(np.dot(x, y1) - np.dot(y, x1))


@nb.jit(cache=True, nopython=True)
def get_area_3d(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    """
    Calculate the area inside a closed polygon.
    `Link Shoelace method <https://en.wikipedia.org/wiki/Shoelace_formula>`_

    Parameters
    ----------
    x:
        The first set of coordinates [m]
    y:
        The second set of coordinates [m]
    z:
        The third set of coordinates [m]

    Returns
    -------
    The area of the polygon [m^2]
    """
    if np.all(x == x[0]) and np.all(y == y[0]) and np.all(z == z[0]):
        # Basically a point, but avoid getting the normal vector..
        return 0

    v3 = get_normal_vector(x, y, z)
    m = np.zeros((3, len(x)))
    m[0, :] = x
    m[1, :] = y
    m[2, :] = z
    a = np.array([0.0, 0.0, 0.0])
    for i in range(len(z)):
        a += np.cross(m[:, i], m[:, (i + 1) % len(z)])
    a *= 0.5
    return abs(np.dot(a, v3))


@nb.jit(cache=True, nopython=True)
def check_ccw(x: np.ndarray, z: np.ndarray) -> bool:
    """
    Check that a set of x, z coordinates are counter-clockwise.

    Parameters
    ----------
    x:
        The x coordinates of the polygon
    z:
        The z coordinates of the polygon

    Returns
    -------
    True if polygon counterclockwise
    """
    a = 0
    for n in range(len(x) - 1):
        a += (x[n + 1] - x[n]) * (z[n + 1] + z[n])
    return a < 0


def check_ccw_3d(
    x: np.ndarray, y: np.ndarray, z: np.ndarray, normal: np.ndarray
) -> bool:
    """
    Check if a set of coordinates is counter-clockwise w.r.t a normal vector.

    Parameters
    ----------
    x:
        The first set of coordinates [m]
    y:
        The second set of coordinates [m]
    z:
        The third set of coordinates [m]
    normal:
        The normal vector about which to check for CCW

    Returns
    -------
    Whether or not the set is CCW about the normal vector
    """
    # Translate to centroid
    dx, dy, dz = get_centroid_3d(x, y, z)
    x, y, z = x - dx, y - dy, z - dz
    # Rotate to x-y plane
    r = rotation_matrix_v1v2([0, 0, 1], normal)
    x, y, z = r.T @ np.array([x, y, z])
    # Check projected x-y is CCW
    return check_ccw(x, y)


@xyz_process
def get_centroid(
    x: np.ndarray, y: np.ndarray, z: np.ndarray | None = None
) -> list[float]:
    """
    Calculate the centroid of a non-self-intersecting 2-D counter-clockwise polygon.

    Parameters
    ----------
    x:
        x coordinates of the coordinates to calculate on
    y:
        y coordinates of the coordinates to calculate on
    z:
        z coordinates of the coordinates to calculate on

    Returns
    -------
    The x, y, [z] coordinates of the centroid [m]
    """
    if z is None:
        return get_centroid_2d(x, y)
    return get_centroid_3d(x, y, z)


@nb.jit(cache=True, nopython=True)
def get_centroid_2d(x: np.ndarray, z: np.ndarray) -> list[float]:
    """
    Calculate the centroid of a non-self-intersecting 2-D counter-clockwise polygon.

    Parameters
    ----------
    x:
        x coordinates of the coordinates to calculate on
    z:
        z coordinates of the coordinates to calculate on

    Returns
    -------
    The x, z coordinates of the centroid [m]
    """
    if not check_ccw(x, z):
        x = np.ascontiguousarray(x[::-1])
        z = np.ascontiguousarray(z[::-1])
    area = get_area_2d(x, z)

    cx, cz = 0, 0
    for i in range(len(x) - 1):
        a = x[i] * z[i + 1] - x[i + 1] * z[i]
        cx += (x[i] + x[i + 1]) * a
        cz += (z[i] + z[i + 1]) * a

    if not np.isclose(area, 0.0):
        # Zero division protection
        cx /= 6 * area
        cz /= 6 * area

    return [cx, cz]


def get_centroid_3d(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> list[float]:
    """
    Calculate the centroid of a non-self-intersecting counterclockwise polygon
    in 3-D.

    Parameters
    ----------
    x:
        The x coordinates
    y:
        The y coordinates
    z:
        The z coordinates

    Returns
    -------
    The x, y, z coordinates of the centroid [m]
    """
    cx, cy = get_centroid_2d(x, y)
    if np.allclose(z, z[0]):
        return [cx, cy, z[0]]
    cx2, cz = get_centroid_2d(x, z)
    if np.allclose(y, y[0]):
        return [cx2, y[0], cz]
    cy2, cz2 = get_centroid_2d(y, z)
    if np.allclose(x, x[0]):
        return [x[0], cy2, cz2]

    # The following is an "elegant" but computationally more expensive way of
    # dealing with the 0-area edge cases
    # (of which there are more than you think)
    cx = np.array([cx, cx2])
    cy = np.array([cy, cy2])
    cz = np.array([cz, cz2])

    def get_rational(i, array):
        """
        Gets rid of infinity and nan coordinates

        Returns
        -------
        :
            Array without infinity and nan coordinates.
        """
        args = np.argwhere(np.isfinite(array))
        if len(args) == 0:
            # 2-D shape with a simple axis offset
            # Get the first value of the coordinate set which is equal to the
            # offset
            return [x, y, z][i][0]
        if len(args) == 1:
            return array[args[0][0]]
        if all(np.isclose(array, 0)):
            return 0
        if any(np.isclose(array, 0)):
            # Occasionally the two c values are not the same, and one is 0
            return array[np.argmax(np.abs(array))]
        return array[0]

    return list(starmap(get_rational, enumerate([cx, cy, cz])))


def get_angle_between_points(
    p0: npt.ArrayLike, p1: npt.ArrayLike, p2: npt.ArrayLike
) -> float:
    """
    Angle between points. P1 is vertex of angle. ONly tested in 2d

    Returns
    -------
    :
        The angle between points.
    """
    p0_arr = np.asarray(p0)
    p1_arr = np.asarray(p1)
    p2_arr = np.asarray(p2)
    ba = p0_arr - p1_arr
    bc = p2_arr - p1_arr
    return get_angle_between_vectors(ba, bc)


def get_angle_between_vectors(
    v1: npt.ArrayLike, v2: npt.ArrayLike, *, signed: bool = False
) -> float:
    """
    Angle between vectors. Will return the signed angle if specified.

    Parameters
    ----------
    v1:
        The first vector
    v2:
        The second vector
    signed:
        Whether or not to calculate the signed angle

    Returns
    -------
    The angle between the vectors [radians]
    """
    v1_arr = np.asarray(v1, dtype=float)
    v2_arr = np.asarray(v2, dtype=float)
    v1n = v1_arr / np.linalg.norm(v1_arr)
    v2n = v2_arr / np.linalg.norm(v2_arr)
    cos_angle = np.dot(v1n, v2n)
    # clip to dodge a NaN
    angle = np.arccos(np.clip(cos_angle, -1, 1))
    sign = 1
    if signed:
        det = np.linalg.det(np.stack((v1n[-2:], v2n[-2:])))
        # Vectors parallel
        sign = 1 if det == 0 else np.sign(det)

    return sign * angle


# =============================================================================
# Rotations
# =============================================================================


def rotation_matrix(
    theta: float, axis: str | RotationAxis | np.ndarray = RotationAxis.Z
) -> np.ndarray:
    """
    Old-fashioned rotation matrix: :math:`\\mathbf{R_{u}}(\\theta)`
    \t:math:`\\mathbf{x^{'}}=\\mathbf{R_{u}}(\\theta)\\mathbf{x}`

    \t:math:`\\mathbf{R_{u}}(\\theta)=cos(\\theta)\\mathbf{I}+sin(\\theta)[\\mathbf{u}]_{\\times}(1-cos(\\theta))(\\mathbf{u}\\otimes\\mathbf{u})`

    Parameters
    ----------
    theta:
        The rotation angle [radians] (counter-clockwise about axis!)
    axis:
        The rotation axis (specified by axis label or vector)

    Returns
    -------
    The (active) rotation matrix about the axis for an angle theta
    """
    if isinstance(axis, str | RotationAxis):
        axis = RotationAxis(axis)
        # I'm leaving all this in here, because it is easier to understand
        # what is going on, and that these are just "normal" rotation matrices
        if axis is RotationAxis.Z:
            r_matrix = np.array([
                [np.cos(theta), -np.sin(theta), 0],
                [np.sin(theta), np.cos(theta), 0],
                [0, 0, 1],
            ])
        elif axis is RotationAxis.Y:
            r_matrix = np.array([
                [np.cos(theta), 0, np.sin(theta)],
                [0, 1, 0],
                [-np.sin(theta), 0, np.cos(theta)],
            ])
        elif axis is RotationAxis.X:
            r_matrix = np.array([
                [1, 0, 0],
                [0, np.cos(theta), -np.sin(theta)],
                [0, np.sin(theta), np.cos(theta)],
            ])
        else:
            raise NotImplementedError
    else:
        # Cute, but hard to understand!
        axis = np.array(axis) / np.linalg.norm(axis)  # Unit vector
        cos = np.cos(theta)
        sin = np.sin(theta)
        x, y, z = axis
        u_x = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        u_o_u = np.outer(axis, axis)
        r_matrix = cos * np.eye(3) + sin * u_x + (1 - cos) * u_o_u
    return r_matrix


def rotation_matrix_v1v2(v1: npt.ArrayLike, v2: npt.ArrayLike) -> np.ndarray:
    """
    Get a rotation matrix based off two vectors.

    Returns
    -------
    :
        A roational matrix based off two vectors.
    """
    v1_arr = np.asarray(v1, dtype=float)
    v2_arr = np.asarray(v2, dtype=float)
    v1_arr /= np.linalg.norm(v1_arr)
    v2_arr /= np.linalg.norm(v2_arr)

    cos_angle = np.dot(v1_arr, v2_arr)
    d = cast("npt.NDArray", cross_2d_3d(v1_arr, v2_arr))
    sin_angle = np.linalg.norm(d)

    if sin_angle == 0:
        matrix = np.identity(3) if cos_angle > 0.0 else -np.identity(3)
    else:
        d /= sin_angle

        eye = np.eye(3)
        ddt = np.outer(d, d)
        skew = np.array(
            [[0, d[2], -d[1]], [-d[2], 0, d[0]], [d[1], -d[0], 0]], dtype=np.float64
        )

        matrix = ddt + cos_angle * (eye - ddt) + sin_angle * skew

    return matrix


def project_point_axis(point: npt.ArrayLike, axis: npt.ArrayLike) -> np.ndarray:
    """
    Project a 3-D point onto a 3-D axis.
    \t:math:`\\mathbf{p_{proj}} = \\dfrac{\\mathbf{p}\\cdot\\mathbf{a}}{\\mathbf{a}\\cdot\\mathbf{a}}\\mathbf{a}`

    Parameters
    ----------
    point:
        The point to project onto the axis
    axis:
        The axis onto which to project the point

    Returns
    -------
    The coordinates of the projected point
    """  # noqa: W505, E501
    point = np.array(point)
    axis = np.array(axis)
    return axis * np.dot(point, axis) / np.dot(axis, axis)


def principal_components(xyz_array: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Principal component analysis.

    Returns
    -------
    :
        Eigenvalues and eigenvectors or an xyz array.
    """
    mean = np.mean(xyz_array, axis=1)
    xyz_shift = xyz_array - mean.reshape((3, 1))

    cov = np.cov(xyz_shift)
    eigenvalues, eigenvectors = np.linalg.eig(cov)

    sort = eigenvalues.argsort()[::-1]
    eigenvalues = eigenvalues[sort]
    eigenvectors = eigenvectors[:, sort]
    return eigenvalues, eigenvectors


# =============================================================================
# Boolean checks
# =============================================================================


@nb.jit(cache=True, nopython=True)
def check_linesegment(
    point_a: np.ndarray, point_b: np.ndarray, point_c: np.ndarray
) -> bool:
    """
    Check that point C is on the line between points A and B.

    Parameters
    ----------
    point_a:
        The first line segment 2-D point
    point_b:
        The second line segment 2-D point
    point_c:
        The 2-D point which to check is on A--B

    Returns
    -------
    True: if C on A--B, else False
    """
    # Do some protection of numba against integers and lists
    a_c = np.array([point_c[0] - point_a[0], point_c[1] - point_a[1]], dtype=np.float64)
    a_b = np.array([point_b[0] - point_a[0], point_b[1] - point_a[1]], dtype=np.float64)

    distance = np.sqrt(np.sum(a_b**2))
    # Numba doesn't like doing cross-products of things with size 2
    cross = cross2d_numba(a_b, a_c)
    if np.abs(cross) > CROSS_P_TOL * distance:
        return False
    k_ac = np.dot(a_b, a_c)
    k_ab = np.dot(a_b, a_b)
    if k_ac < 0:
        return False
    return k_ac <= k_ab


@nb.jit(cache=True, nopython=True)
def in_polygon(
    x: float,
    z: float,
    poly: np.ndarray,
    include_edges: bool = False,  # noqa: FBT001, FBT002
) -> bool:
    """
    Determine if a point (x, z) is inside a 2-D polygon.

    Parameters
    ----------
    x:
        Point x coordinate
    z:
        Point z coordinate
    poly:
        The 2-D array of polygon point coordinates
    include_edges:
        Whether or not to return True if a point is on the perimeter of the
        polygon

    Returns
    -------
    Whether or not the point is in the polygon
    """
    n = len(poly)
    inside = False
    x1, z1, x_inter = 0, 0, 0
    x0, z0 = poly[0]
    for i in range(n + 1):
        x1, z1 = poly[i % n]

        if x == x1 and z == z1:
            return include_edges

        if z > min(z0, z1) and z <= max(z0, z1) and x <= max(x0, x1):
            if z0 != z1:
                x_inter = (z - z0) * (x1 - x0) / (z1 - z0) + x0
                if x == x_inter:
                    return include_edges
            if x0 == x1 or x <= x_inter:
                inside = not inside  # Beautiful
        elif z == min(z0, z1) and z0 == z1 and (x <= max(x0, x1)) and (x >= min(x0, x1)):
            return include_edges

        x0, z0 = x1, z1
    return inside


@nb.jit(cache=True, nopython=True)
def polygon_in_polygon(
    poly1: np.ndarray,
    poly2: np.ndarray,
    include_edges: bool = False,  # noqa: FBT001, FBT002
) -> np.ndarray:
    """
    Determine what points of a 2-D polygon are inside another 2-D polygon.

    Parameters
    ----------
    poly1:
        The array of 2-D polygon1 point coordinates
    poly2:
        The array of 2-D polygon2 point coordinates
    include_edges:
        Whether or not to return True if a point is on the perimeter of the
        polygon

    Returns
    -------
    The array of boolean values per index of polygon1
    """
    inside_array = np.empty(len(poly1), dtype=np.bool_)
    for i in range(len(poly1)):
        inside_array[i] = in_polygon(
            poly1[i][0], poly1[i][1], poly2, include_edges=include_edges
        )
    return inside_array


@nb.jit(nopython=True)
def on_polygon(x: float, z: float, poly: npt.NDArray[np.float64]) -> bool:
    """
    Determine if a point (x, z) is on the perimeter of a closed 2-D polygon.

    Parameters
    ----------
    x:
        Point x coordinate
    z:
        Point z coordinate
    poly:
        The array of 2-D polygon point coordinates

    Returns
    -------
    Whether or not the point is on the perimeter of the polygon
    """
    xz = np.array([x, z], dtype=nb.float64)  # type: ignore[ty:no-matching-overload]
    for ind in range(poly.shape[0] - 1):
        c = check_linesegment(poly[ind], poly[ind + 1], xz)

        if c is True:
            return True
    return False


def normal_vector(side_vectors: np.ndarray) -> npt.NDArray:
    """
    Find the anti-clockwise normal vector to the given side vectors.

    Parameters
    ----------
    side_vectors:
        The side vectors of a polygon (shape: (2, N)).

    Returns
    -------
    The array of 2-D normal vectors of each side of a polygon
    (shape: (2, N)).

    Notes
    -----
    The normal vector `a` is calculated using the formula:

    .. math::

            \\mathbf{a} = -\\frac{-[\\mathbf{v}[1],~
            \\mathbf{v}[0]]}{\\sqrt{\\mathbf{v}[0]^2~
            + \\mathbf{v}[1]^2}}

    where :math:`\\mathbf{v}` are the side vectors.
    """
    a = -np.array([-side_vectors[1], side_vectors[0]]) / np.sqrt(
        side_vectors[0] ** 2 + side_vectors[1] ** 2
    )
    nan = np.isnan(a)
    a[nan] = 0
    return a


def vector_intersect(
    p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, p4: np.ndarray
) -> np.ndarray:
    """
    Get the intersection point between two 2-D vectors.

    Parameters
    ----------
    p1:
        The first point on the first vector (shape: (2,)).
    p2:
        The second point on the first vector (shape: (2,)).
    p3:
        The first point on the second vector (shape: (2,)).
    p4:
        The second point on the second vector (shape: (2,)).

    Returns
    -------
    The point of the intersection between the two vectors (shape: (2,)).

    Notes
    -----
    If the vectors are parallel:
        - The vectors do not intersect.
        - The function returns p2

    Otherwise:
        - Calculates the intersection point using vector algebra:

        .. math::

            \\text{point} = \\frac{
                \\lVert \\mathbf{p2} - \\mathbf{p1} \\rVert~
                \\cdot (\\mathbf{p1} - \\mathbf{p3})
            }{
            \\lVert \\mathbf{p2} - \\mathbf{p1} \\rVert~
            \\cdot (\\mathbf{p4} - \\mathbf{p3})
            } (\\mathbf{p4} - \\mathbf{p3}) + \\mathbf{p3}
    """
    da = p2 - p1
    db = p4 - p3

    if np.isclose(cross_2d(da, db), 0):  # vectors parallel
        # NOTE: careful modifying this, different behaviour required...
        point = p2
    else:
        dp = p1 - p3
        dap = normal_vector(da)
        denom = np.dot(dap, db)
        num = np.dot(dap, dp)
        point = num / denom.astype(float) * db + p3
    return point


def get_bisection_line(
    p1: npt.NDArray, p2: npt.NDArray, p3: npt.NDArray, p4: npt.NDArray
) -> tuple[npt.NDArray, npt.NDArray]:
    """
    Find the bisection line between two lines.

    Parameters
    ----------
    p1:
        The first point on the first vector (shape: (2,)).
    p2:
        The second point on the first vector (shape: (2,)).
    p3:
        The first point on the second vector (shape: (2,)).
    p4:
        The second point on the second vector (shape: (2,)).

    Returns
    -------
    origin:
        A point on that bisection line. (shape: (2,))
    direction:
        A normal vector that the bisection line points in (shape: (2,))

    Notes
    -----
    The intersection point is calculated using vector algebra, and the
    direction is the normalized sum of the normalized vectors of da and db.

    """
    origin = vector_intersect(p1, p2, p3, p4)
    da = p2 - p1
    db = p4 - p3
    normed_da = da / np.linalg.norm(da)
    normed_db = db / np.linalg.norm(db)
    dc = normed_da + normed_db
    direction = dc / np.linalg.norm(dc)
    return origin, direction


# =============================================================================
# Coordinate class and parsers
# =============================================================================


def _parse_to_xyz_array(
    xyz_array: npt.ArrayLike | dict[str, npt.ArrayLike],
) -> npt.NDArray:
    """
    Make a 3, N xyz array out of just about anything.

    Returns
    -------
    :
        A 3, N xyz array.

    Raises
    ------
    CoordinatesError
        Cannot instantiate coordinates
    """
    if isinstance(xyz_array, np.ndarray):
        xyz_array = _parse_array(xyz_array)
    elif isinstance(xyz_array, dict):
        xyz_array = _parse_dict(xyz_array)
    elif isinstance(xyz_array, Iterable):
        # We temporarily set the dtype to object to avoid a VisibleDeprecationWarning
        xyz_array = _parse_array(np.array(xyz_array, dtype=object))
    else:
        raise CoordinatesError(f"Cannot instantiate Coordinates with: {type(xyz_array)}")
    return xyz_array


def _parse_array(xyz_array: npt.ArrayLike):
    try:
        xyz_array = np.atleast_2d(np.squeeze(np.array(xyz_array, dtype=np.float64)))
    except ValueError as ve:
        raise CoordinatesError(
            "Cannot instantiate Coordinates with a ragged (3, N | M) array."
        ) from ve

    shape = xyz_array.shape
    if len(shape) > 2:  # noqa: PLR2004
        raise NotImplementedError

    n, m = shape
    if n == DIM:
        if m == DIM:
            bluemira_warn(
                "You are creating Coordinates with a (3, 3) array, defaulting to (3, N)."
            )

    elif m == DIM:
        xyz_array = xyz_array.T

    else:
        raise CoordinatesError(
            "Cannot instantiate Coordinates where either n or m != 3."
        )

    if not np.allclose([len(xyz_array[i]) for i in range(3)], len(xyz_array[0])):
        raise CoordinatesError(
            "Cannot instantiate Coordinates with a ragged (3, N | M) array."
        )

    return xyz_array


def _parse_dict(xyz_dict):
    x = np.atleast_1d(xyz_dict.get("x", 0))
    y = np.atleast_1d(xyz_dict.get("y", 0))
    z = np.atleast_1d(xyz_dict.get("z", 0))

    shape_lengths = np.array([len(c.shape) for c in [x, y, z]])

    if np.any(shape_lengths > 1):
        raise CoordinatesError(
            "Cannot instantiate Coordinates from dict with coordinate vectors that are"
            " not 1-D."
        )

    lengths = [len(c) for c in [x, y, z]]
    if np.all(np.array(lengths) <= 1):
        # Vertex detected
        return np.array([x, y, z])

    usable_lengths = [length for length in lengths if length != 1]

    if not np.allclose(usable_lengths, usable_lengths[0]):
        raise CoordinatesError(
            "Cannot instantiate Coordinate from dict with a ragged set of vectors."
        )

    # Backfill single-value coordinates
    actual_length = usable_lengths[0]
    if len(x) == 1:
        x = x[0] * np.ones(actual_length)
    if len(y) == 1:
        y = y[0] * np.ones(actual_length)
    if len(z) == 1:
        z = z[0] * np.ones(actual_length)

    return np.array([x, y, z])


class Coordinates:
    """
    Coordinates object for storing ordered sets of coordinates.

    An array shape of (3, N) is enforced.

    Counter-clockwise direction can be set relative to a normal vector.

    Notes
    -----
    This is a utility class for dealing with sets of coordinates in a number of different
    contexts. It should not be used for the creation of CAD geometries.

    If a 3 x 3 array is provided it is assumed that the first axis is xyz and the second
    is the coordinate, this will output a warning to notify users.
    """

    __slots__ = ("_array", "_is_planar", "_normal_vector")

    def __init__(self, xyz_array: npt.ArrayLike | dict[str, npt.ArrayLike]):
        self._array = _parse_to_xyz_array(xyz_array)
        self._is_planar = None
        self._normal_vector = None

    @classmethod
    def from_json(cls, filename: str) -> Coordinates:
        """
        Load a Coordinates object from a JSON file.

        Parameters
        ----------
        filename:
            Full path file name of the data

        Returns
        -------
        :
            Coordinate object.

        Raises
        ------
        CoordinatesError
            Cannot read json file
        """
        try:
            with open(filename) as data:
                xyz_dict = json.load(data)
        except json.JSONDecodeError:
            raise CoordinatesError(
                f"Could not read the file: {filename}\n Please ensure it is a JSON file."
            ) from None

        # NOTE: Stabler than **xyz_dict
        x = xyz_dict.get("x", 0)
        y = xyz_dict.get("y", 0)
        z = xyz_dict.get("z", 0)
        return cls({"x": x, "y": y, "z": z})

    # =============================================================================
    # Checks
    # =============================================================================

    def _set_plane_props(self):
        """
        Set the planar properties of the Coordinates.
        """
        if self._is_planar is None and self._normal_vector is None:
            self._update_plane_props()

    def _update_plane_props(self):
        if len(self) > DIM:
            eigenvalues, eigenvectors = principal_components(self._array)

            self._is_planar = np.isclose(eigenvalues[-1], 0.0)
            self._normal_vector = eigenvectors[:, -1]
        else:
            bluemira_warn("Cannot set planar properties on Coordinates with length < 3.")
            self._is_planar = False
            self._normal_vector = None

    @property
    def is_planar(self) -> bool:
        """
        Whether or not the Coordinates are planar.
        """
        self._set_plane_props()
        return bool(self._is_planar)

    @property
    def normal_vector(self) -> np.ndarray | None:
        """
        The normal vector of the best-fit plane of the Coordinates.
        """
        self._set_plane_props()
        return self._normal_vector

    def check_ccw(self, axis: npt.ArrayLike | None = None) -> bool:
        """
        Whether or not the Coordinates are ordered in the counter-clockwise direction
        about a specified axis. If None is specified, the Coordinates normal vector will
        be used.

        Returns
        -------
        :
            The check for whether the Coordinates are ordered in counter-clockwise or
            not.

        Raises
        ------
        CoordinatesError
            axis must be of size 3
        """
        if len(self) < DIM:
            return False

        if axis is None:
            if self.normal_vector is None:
                return False
            axis = self.normal_vector
        else:
            axis = np.array(axis, dtype=float)
            if axis.size != DIM:
                raise CoordinatesError("Base vector must be of size 3.")
            axis /= np.linalg.norm(axis)

        return check_ccw_3d(self.x, self.y, self.z, axis)

    def set_ccw(self, axis: npt.ArrayLike | None = None):
        """
        Set the Coordinates to be counter-clockwise about a specified axis. If None is
        specified, the Coordinates normal vector will be used.
        """
        if len(self) < DIM:
            bluemira_warn("Cannot set Coordinates of length < 3 to CCW.")
            return

        if not self.check_ccw(axis=axis):
            self.reverse()

    def distance_to(self, point: npt.ArrayLike) -> np.ndarray:
        """
        Calculates the distances from each point in the Coordinates to the point.

        Parameters
        ----------
        point:
            The point (3-D) to which to calculate the distances

        Returns
        -------
        The vector of distances of the Coordinates to the point

        Notes
        -----
        Euclidean distance:

        .. math::
            d = \\sqrt{(x_2 - x_1)^2 + (y_2 - y_1)^2 + (z_2 - z_1)^2}

        where indices refer to the Coordinate and the given point.

        """
        point = np.array(point)
        point = point.reshape(3, 1).T
        return cdist(self.xyz.T, point, "euclidean")

    def argmin(self, point: npt.ArrayLike) -> int:
        """
        Parameters
        ----------
        point:
            The 3-D point to which to calculate the distances

        Returns
        -------
        The index of the closest point
        """
        return int(np.argmin(self.distance_to(point)))

    def interpolate(
        self,
        ndiscr: int | None = None,
        dl: float | None = None,
        *,
        preserve_points: bool = False,
    ):
        """
        Interpolate coordinates

        Parameters
        ----------
        ndiscr:
            number of points to discretise to
        dl:
            target discretisation length.
        preserve_points:
            will preserve the original coordinates in addition to the discretisation

        Returns
        -------
        :
            Array of points

        Raises
        ------
        ValueError
            if neither dl or ndiscr are specified
            If ndiscr < 2
            If dl <= 0.0

        Notes
        -----
        When preserving original points the dl will be <= the discretisation

        """
        if {None} == {ndiscr, dl}:
            raise ValueError("Either dl or ndsicr must be specified")
        if dl is None:
            if ndiscr is None or ndiscr < 2:  # noqa: PLR2004
                raise ValueError("ndiscr must be greater than 2.")
        else:
            ndiscr = max(math.ceil(self.length / dl + 1), 2)

        linterp = np.linspace(0, 1, int(ndiscr))

        if preserve_points:
            perim = _get_perim_3d(*self._array)
            linterp = np.sort(
                np.concatenate([linterp, np.cumsum(perim / np.sum(perim))])
            )
            linterp = np.clip(linterp, 0.0, 1.0)

        return Coordinates(_interpolate_points(linterp, *self._array))

    # =============================================================================
    # Property access
    # =============================================================================

    @property
    def x(self) -> np.ndarray:
        """
        The x coordinate vector
        """
        return self._array[0]

    @property
    def y(self) -> np.ndarray:
        """
        The y coordinate vector
        """
        return self._array[1]

    @property
    def z(self) -> np.ndarray:
        """
        The z coordinate vector
        """
        return self._array[2]

    @property
    def xy(self) -> np.ndarray:
        """
        The x-y coordinate array
        """
        return self._array[[0, 1], :]

    @property
    def xz(self) -> np.ndarray:
        """
        The x-z coordinate array
        """
        return self._array[[0, 2], :]

    @property
    def yz(self) -> np.ndarray:
        """
        The y-z coordinate array
        """
        return self._array[[1, 2], :]

    @property
    def xyz(self) -> np.ndarray:
        """
        The x-y-z coordinate array
        """
        return self._array

    @property
    def points(self) -> list[np.ndarray]:
        """
        A list of the individual points of the Coordinates.
        """
        return list(self.T)

    # =========================================================================
    # Conversions
    # =========================================================================

    def as_dict(self) -> dict[str, np.ndarray]:
        """
        Cast the Coordinates as a dictionary.

        Returns
        -------
        d: dict
            Dictionary with {'x': [], 'y': [], 'z':[]}
        """
        return {"x": self.x, "y": self.y, "z": self.z}

    def to_json(self, filename: str, **kwargs: dict[str, Any]) -> str | None:
        """
        Save the Coordinates as a JSON file.

        Returns
        -------
        :
            The Coordinates as a JSON file.
        """
        return json_writer(
            self.as_dict(),
            Path(filename).with_suffix("").with_suffix(".json"),
            **kwargs,  # type:ignore[ty:invalid-argument-type]
        )

    # =============================================================================
    # Useful properties
    # =============================================================================

    @property
    def closed(self) -> bool:
        """
        Whether or not this is a closed set of Coordinates.
        """
        return len(self) > 2 and np.allclose(  # noqa: PLR2004
            self[:, 0], self[:, -1], rtol=EPS, atol=0
        )

    @property
    def length(self) -> float:
        """
        Perimeter length of the coordinates.
        """
        return get_perimeter_3d(*self._array)

    @property
    def center_of_mass(self) -> tuple[float, float, float]:
        """
        Geometrical centroid of the Coordinates.
        """
        # [sic] coordinates do not have a "mass", but named such for consistency with
        # other geometry objects.
        if len(self) == 1:
            pt = self.xyz.T[0]
            return (float(pt[0]), float(pt[1]), float(pt[2]))

        if len(self) == 2:  # noqa: PLR2004
            avg = np.average(self.xyz.T, axis=0)
            return (float(avg[0]), float(avg[1]), float(avg[2]))

        c = get_centroid_3d(*self._array)
        return (c[0], c[1], c[2])

    # =============================================================================
    # Array-like behaviour
    # =============================================================================

    @property
    def T(self) -> np.ndarray:  # noqa: N802
        """
        Transpose of the Coordinates
        """
        return self._array.T

    @property
    def shape(self) -> tuple[int, ...]:
        """
        Shape of the Coordinates
        """
        return self._array.shape

    # =============================================================================
    # Modification
    # =============================================================================
    def reverse(self):
        """
        Reverse the direction of the Coordinates.
        """
        self._array = self._array[:, ::-1]

    def open(self):
        """
        Open the Coordinates (if they are closed)
        """
        if len(self) < DIM:
            bluemira_warn(f"Cannot open Coordinates of length {len(self)}")
            return

        if self.closed:
            self._array = self._array[:, :-1]

    def insert(self, point: np.ndarray, index: int = 0):
        """
        Insert a point to the Coordinates.

        Parameters
        ----------
        point:
            The 3-D point to insert into the Coordinates
        index:
            The position of the point in the Coordinates (order index)
        """
        if index > len(self):
            bluemira_warn(
                "Inserting a point in Coordinates at an index greater than the number of"
                " points."
            )
            index = -1
        if not np.isclose(self.xyz.T, point).all(axis=1).any():
            point = np.array(point).reshape((3, 1))
            if index == -1:
                self._array = np.hstack((self._array, point))
            else:
                self._array = np.hstack((
                    self._array[:, :index],
                    point,
                    self._array[:, index:],
                ))

    def close(self):
        """
        Close the Coordinates (if they are open)
        """
        if len(self) < DIM:
            bluemira_warn(f"Cannot close Coordinates of length {len(self)}")
            return

        if not self.closed:
            self._array = np.vstack((self._array.T, self._array[:, 0])).T

    def rotate(
        self,
        base: npt.ArrayLike = (0, 0, 0),
        direction: npt.ArrayLike = (0, 0, 1),
        degree: float = 0.0,
    ):
        """
        Rotate the Coordinates.

        Parameters
        ----------
        base:
            Origin location of the rotation
        direction:
            The direction vector
        degree:
            rotation angle [degrees]

        Raises
        ------
        CoordinatesError
            Base and direction must be of size 3
        """
        if degree == 0.0:  # noqa: RUF069
            return

        base_arr = np.asarray(base, dtype=float)
        if base_arr.size != DIM:
            raise CoordinatesError("Base vector must be of size 3.")

        dir_arr = np.asarray(direction, dtype=float)
        if dir_arr.size != DIM:
            raise CoordinatesError("Direction vector must be of size 3.")
        dir_arr /= np.linalg.norm(dir_arr)

        points = self._array - base_arr.reshape(DIM, 1)

        r_matrix = Rotation.from_rotvec(np.deg2rad(degree) * dir_arr).as_matrix()
        new_array = points.T @ r_matrix.T + base_arr
        self._array = new_array.T

        self._update_plane_props()

    def translate(self, vector: npt.ArrayLike = (0, 0, 0)):
        """
        Translate this shape with the vector. This function modifies the self
        object.

        Raises
        ------
        CoordinatesError
            vector must be of size 3
        """
        vector: npt.NDArray = np.array(vector)
        if vector.size != DIM:
            raise CoordinatesError("Translation vector must be of size 3.")

        self._array += vector.reshape(3, 1)
        self._update_plane_props()

    def simplify(
        self, max_angle: float, dx_min: float, dx_max: float = np.inf
    ) -> tuple[Coordinates, npt.NDArray[np.int64]]:
        """
        Generate a set of pivot points along the given boundary.

        Given a set of boundary points, some maximum angle, and minimum and
        maximum segment length, this function derives a set of pivot points
        along the boundary, that define a 'string'. You might picture a
        'string' as a thread wrapped around some nails (pivot points) on a
        board.

        Parameters
        ----------
        max_angle: float
            Maximum turning angle [degree]
        dx_min: float
            Minimum segment length
        dx_max: float
            Maximum segment length

        Returns
        -------
        new_points:
            The pivot points' coordinates.
        index:
            The indices of the pivot points into the input points.

        Raises
        ------
        ValueError
            dx_min > dx_maz
        """
        if dx_min > dx_max:
            raise ValueError(
                f"'dx_min' cannot be greater than 'dx_max': '{dx_min} > {dx_max}'"
            )
        points = self._array.copy().T

        if len(points) < 3:  # noqa: PLR2004
            return Coordinates(points), np.array([], dtype=int)

        t_vector = points[1:] - points[:-1]  # tangent vector
        t_vec_norm = np.linalg.norm(t_vector, axis=1)
        t_vec_norm[t_vec_norm == 0] = 1e-36  # protect zero division
        median_dt = np.median(t_vec_norm)  # average step length
        t_vector /= t_vec_norm.reshape(-1, 1) * np.ones((1, np.shape(t_vector)[1]))

        new_points = np.zeros_like(points)
        index = np.zeros(len(points), dtype=int)

        delta_x, delta_turn = np.zeros((2, len(points)))
        t0, p0 = t_vector[0], points[0]

        new_points[0] = p0
        angle_crit = np.sin(max_angle * np.pi / 180)

        k = count(1)
        for i, (p, t) in enumerate(zip(points[1:], t_vector, strict=False)):
            c_mag = np.linalg.norm(cross_2d_3d(t0, t))
            dx = np.linalg.norm(p - p0)  # segment length
            if (c_mag > angle_crit and dx > dx_min) or dx + median_dt > dx_max:
                j = next(k)
                new_points[j] = points[i]  # pivot point
                index[j] = i + 1  # pivot index

                delta_x[j - 1] = dx  # panel length
                delta_turn[j - 1] = np.arcsin(c_mag) * 180 / np.pi
                t0, p0 = t, p  # update

        if dx > dx_min:
            j = next(k)
            delta_x[j - 1] = dx  # last segment length
        else:
            delta_x[j - 1] += dx  # last segment length
        new_points[j] = p  # replace / append last point
        new_points = new_points[: j + 1]  # trim

        index[j] = i + 1  # replace/append last point index
        index = index[: j + 1]  # trim

        return Coordinates(new_points), index

    # =============================================================================
    # Dunders (with different behaviour to array)
    # =============================================================================

    def __eq__(self, other: object | Coordinates) -> bool:
        """
        Check the Coordinates for equality with other Coordinates.

        Parameters
        ----------
        other:
            The other Coordinates to compare against

        Returns
        -------
        :
            The check of the Coordinates for equality with other Coordinates.

        Notes
        -----
        Coordinates with identical coordinates but different orderings will not be
        counted as identical.
        """
        if isinstance(other, type(self)):
            return np.allclose(self._array, other._array, rtol=EPS, atol=0)
        return False

    def __hash__(self):
        """Hash of Coordinates

        Returns
        -------
        :
            The hash of Coordinates.
        """
        return hash((self._array, self._is_planar, self._normal_vector))

    def __len__(self) -> int:
        """
        The number of points in the Coordinates.

        Returns
        -------
        :
            The number of points in the Coordinates.
        """
        return self.shape[1]

    # =============================================================================
    # Array-like dunders
    # =============================================================================

    def __repr__(self) -> str:
        """
        Representation of the Coordinates.

        Returns
        -------
        :
            Representation of the Coordinates.
        """
        r = repr(self._array)
        return f"{self.__class__.__name__}{r[5:]}"

    def __getitem__(self, *args, **kwargs):
        """
        Array-like indexing and slicing.

        Returns
        -------
        :
            Indexed or sliced array.
        """
        return self._array.__getitem__(*args, **kwargs)

    def __iter__(self):
        """
        Array-like unpacking.

        Returns
        -------
        :
            Unpacked array.
        """
        return iter(self._array)

    def copy(self):
        """
        Copy of itself

        Returns
        -------
        An instance of Coordinates, with exactly the same class and coordinates,
        but sharing a different underlying copy of the data array.
        """
        return type(self)({"x": self.x.copy(), "y": self.y.copy(), "z": self.z.copy()})


# =============================================================================
# Intersection tools
# =============================================================================


def vector_intersect_3d(
    p_1: np.ndarray, p_2: np.ndarray, p_3: np.ndarray, p_4: np.ndarray
) -> np.ndarray:
    """
    Get the intersection point between two 3-D vectors.

    Parameters
    ----------
    p_1:
        The first point on the first vector
    p_2:
        The second point on the first vector
    p_3:
        The first point on the second vector
    p_4:
        The second point on the second vector

    Returns
    -------
    The point of the intersection between the two vectors

    Raises
    ------
    CoordinatesError
        If there is no intersection between the points

    Notes
    -----
    Credit: Paul Bourke at
    https://paulbourke.net/geometry/pointlineplane/#:~:text=The%20shortest%20line%20between%20two%20lines%20in%203D
    """
    p_13 = p_1 - p_3
    p_43 = p_4 - p_3

    if np.linalg.norm(p_13) < EPS:
        raise CoordinatesError("No intersection between 3-D lines.")
    p_21 = p_2 - p_1
    if np.linalg.norm(p_21) < EPS:
        raise CoordinatesError("No intersection between 3-D lines.")

    d1343 = np.dot(p_13, p_43)
    d4321 = np.dot(p_43, p_21)
    d1321 = np.dot(p_13, p_21)
    d4343 = np.dot(p_43, p_43)
    d2121 = np.dot(p_21, p_21)

    denom = d2121 * d4343 - d4321 * d4321

    if np.abs(denom) < EPS:
        raise CoordinatesError("No intersection between 3-D lines.")

    numer = d1343 * d4321 - d1321 * d4343

    mua = numer / denom
    return p_1 + mua * p_21


def coords_plane_intersect(
    coords: Coordinates, plane: BluemiraPlane
) -> np.ndarray | None:
    """
    Calculate the intersection of Coordinates with a plane.

    Parameters
    ----------
    coords:
        The coordinates to calculate the intersection on
    plane:
        The plane to calculate the intersection with

    Returns
    -------
    The xyz coordinates (3, n_intersections) of the intersections with the Coordinates.
    Returns None if there are no intersections detected
    """
    out = _coords_plane_intersect(coords.xyz.T[:-1], plane.base, plane.axis)
    if not out:
        return None
    return np.unique(out, axis=0)  # Drop occasional duplicates


@nb.jit(cache=True, nopython=True)
def _coords_plane_intersect(
    array: np.ndarray, p1: np.ndarray, vec2: np.ndarray
) -> list[float]:
    # JIT compiled utility of the above
    out = []
    for i in range(len(array)):
        vec1 = array[i + 1] - array[i]
        dot = np.dot(vec1, vec2)
        if abs(dot) > DOT_P_TOL:
            w = array[i] - p1
            fac = -(np.dot(vec2, w)) / dot
            if (fac >= 0) and (fac <= 1):
                out.append(array[i] + fac * vec1)
    return out


def get_segment_intersections(
    xy1: npt.ArrayLike, xy2: npt.ArrayLike
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Find the intersections between the segments of two 2-D polylines, and the
    segments on which they lie.

    Parameters
    ----------
    xy1:
        The first polyline. Shape = (2, N)
    xy2:
        The second polyline. Shape = (2, M)

    Returns
    -------
    seg1:
        Index of the segment of ``xy1`` on which each intersection lies
    t1:
        Fraction along that segment of each intersection, in [0, 1]
    seg2:
        Index of the segment of ``xy2`` on which each intersection lies
    t2:
        Fraction along that segment of each intersection, in [0, 1]

    Notes
    -----
    Parallel segments (including overlapping collinear ones) do not intersect.
    An intersection at a vertex shared by two segments is found on both of them.
    """
    return _get_segment_intersections(
        np.ascontiguousarray(xy1, dtype=np.float64),
        np.ascontiguousarray(xy2, dtype=np.float64),
    )


@nb.jit(cache=True, nopython=True)
def _get_segment_intersections(
    xy1: np.ndarray, xy2: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    seg1 = []
    t1 = []
    seg2 = []
    t2 = []
    for i in range(xy1.shape[1] - 1):
        x_start1, y_start1 = xy1[0, i], xy1[1, i]
        dx1, dy1 = xy1[0, i + 1] - x_start1, xy1[1, i + 1] - y_start1
        for j in range(xy2.shape[1] - 1):
            x_start2, y_start2 = xy2[0, j], xy2[1, j]
            dx2, dy2 = xy2[0, j + 1] - x_start2, xy2[1, j + 1] - y_start2

            # Cheap rejection of segments whose bounding boxes do not overlap
            if (
                max(x_start1, x_start1 + dx1) < min(x_start2, x_start2 + dx2)
                or min(x_start1, x_start1 + dx1) > max(x_start2, x_start2 + dx2)
                or max(y_start1, y_start1 + dy1) < min(y_start2, y_start2 + dy2)
                or min(y_start1, y_start1 + dy1) > max(y_start2, y_start2 + dy2)
            ):
                continue

            # Solve start1 + t * d1 = start2 + u * d2 (zero cross product: parallel)
            cross = dx1 * dy2 - dy1 * dx2
            if cross == 0:
                continue
            offset_x, offset_y = x_start2 - x_start1, y_start2 - y_start1
            t = (offset_x * dy2 - offset_y * dx2) / cross
            u = (offset_x * dy1 - offset_y * dx1) / cross
            if 0 <= t <= 1 and 0 <= u <= 1:
                seg1.append(i)
                t1.append(t)
                seg2.append(j)
                t2.append(u)
    return (
        np.array(seg1, dtype=np.int64),
        np.array(t1, dtype=np.float64),
        np.array(seg2, dtype=np.int64),
        np.array(t2, dtype=np.float64),
    )


def get_intersect(xy1: np.ndarray, xy2: np.ndarray) -> npt.NDArray:
    """
    Calculates the intersection points between two sets of 2-D coordinates. Will return
    a unique list of x, z intersections (no duplicates in x-z space).

    Parameters
    ----------
    xy1:
        The 2-D coordinates between which intersection points should be calculated.
        Shape = (2, N)
    xy2:
        The 2-D coordinates between which intersection points should be calculated.
        Shape = (2, N)

    Returns
    -------
    :
        The x, z coordinates of the intersection points. shape = (2, N)

    Notes
    -----
    See :func:`get_segment_intersections`, which also gives the segments on which the
    intersections lie.
    """
    xy1 = np.asarray(xy1, dtype=float)
    xy2 = np.asarray(xy2, dtype=float)
    points = _intersection_points(xy1, xy2, *get_segment_intersections(xy1, xy2))
    return np.unique(points.T, axis=0).T  # transposed from (unique(N), 2) to (2, N)


def _intersection_points(
    xy1: np.ndarray,
    xy2: np.ndarray,
    seg1: np.ndarray,
    t1: np.ndarray,
    seg2: np.ndarray,
    t2: np.ndarray,
) -> np.ndarray:
    """
    The 2-D points of intersections found by :func:`get_segment_intersections`.

    Each point is interpolated along its segment of ``xy1``, except for the
    coordinates in which its segment of ``xy2`` is constant, which are taken from
    ``xy2``: an intersection with a horizontal or vertical segment of either
    polyline then lies exactly on it.

    Returns
    -------
    :
        The intersection points, shape (2, n)
    """
    d1 = xy1[:, seg1 + 1] - xy1[:, seg1]
    d2 = xy2[:, seg2 + 1] - xy2[:, seg2]
    p1 = xy1[:, seg1] + t1 * d1
    p2 = xy2[:, seg2] + t2 * d2
    return np.where(d2 == 0, p2, p1)


def get_horizontal_crossings(
    x: np.ndarray, z: np.ndarray, z0: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Find where a 2-D polyline crosses the horizontal line z = z0, and the segments
    on which the crossings lie.

    A half-open rule is used for each segment, so that a vertex lying exactly on the
    line is counted once when the polyline passes through it.

    Parameters
    ----------
    x:
        The x coordinates of the polyline
    z:
        The z coordinates of the polyline
    z0:
        The height of the horizontal line

    Returns
    -------
    x_cross:
        The x coordinates of the crossings
    seg:
        The index of the segment on which each crossing lies
    t:
        The fraction along its segment of each crossing, in [0, 1]
    """
    x = np.asarray(x, dtype=float)
    d = np.asarray(z, dtype=float) - z0
    d0, d1 = d[:-1], d[1:]
    seg = np.flatnonzero(((d0 <= 0) & (d1 > 0)) | ((d0 > 0) & (d1 <= 0)))
    t = d0[seg] / (d0[seg] - d1[seg])
    x_cross = x[seg] + t * (x[seg + 1] - x[seg])
    return x_cross, seg, t


def join_intersect(
    tgt_poly: Coordinates, ref_poly: Coordinates, *, get_arg: bool = False
) -> tuple[Coordinates, list[int]] | Coordinates:
    """
    Add the intersection points between tgt_poly and ref_poly to tgt_poly.

    Parameters
    ----------
    tgt_poly:
        The target polygon's vertices expressed as Coordinates. The intersection
        points should be inserted into this polygon.
    ref_poly:
        The reference polygon's vertices expressed as Coordinates.
    get_arg:
        Whether or not to return the indices in the MODIFIED tgt_poly which are newly
        inserted (intersection) points.

    Returns
    -------
    dest_poly:
        Destination polygon, which is the union of the
        (target polygon) and (intersection points).
    insertion_locations:
        Only returned if get_arg is True: the sorted indices in dest_poly of the
        intersection points (including those that coincide with an existing vertex
        of tgt_poly).

    Notes
    -----
    The intersections are found in the x-z plane. Each one is inserted on the
    segment of tgt_poly where it was found, in order along tgt_poly, and is not
    inserted again where it coincides with an existing vertex.
    """
    xyz = tgt_poly.xyz
    tgt_xz, ref_xz = tgt_poly.xz, ref_poly.xz
    seg, t, ref_seg, ref_t = get_segment_intersections(tgt_xz, ref_xz)

    # Order the intersections along the target, and drop duplicates (a crossing at
    # a vertex is found on both of the segments that share it)
    order = np.argsort(seg + t, kind="stable")
    seg, t, ref_seg, ref_t = seg[order], t[order], ref_seg[order], ref_t[order]
    keep = np.ones(len(seg), dtype=bool)
    keep[1:] = np.diff(seg + t) > EPS
    seg, t, ref_seg, ref_t = seg[keep], t[keep], ref_seg[keep], ref_t[keep]

    # y is interpolated along the target, x and z as in get_intersect
    points = xyz[:, seg] + t * (xyz[:, seg + 1] - xyz[:, seg])
    points[[0, 2]] = _intersection_points(tgt_xz, ref_xz, seg, t, ref_seg, ref_t)
    at_start = np.isclose(points, xyz[:, seg]).all(axis=0)
    at_end = np.isclose(points, xyz[:, seg + 1]).all(axis=0) & ~at_start
    new = ~(at_start | at_end)

    insert_at = seg[new] + 1  # positions in the original array
    dest = np.insert(xyz, insert_at, points[:, new], axis=1)

    dest_poly = Coordinates({"x": dest[0], "y": dest[1], "z": dest[2]})
    if not get_arg:
        return dest_poly

    # Indices in dest: a point moves along by the number of points inserted before it
    vertex = np.where(at_start, seg, seg + 1)
    args = vertex + np.searchsorted(insert_at, vertex, side="right")
    args[new] = insert_at + np.arange(len(insert_at))
    return dest_poly, sorted({int(a) for a in args})


def convex_2d_hull_coordinates(coordinates: Coordinates) -> Coordinates:
    """
    Given a list of coordinates, simplify it so that only the points that makes up the
    convex hull of this coordinates set remains.

    Parameter
    ---------
    coordinates:
        Either a set of planar coordinates (in which case, a 2d convex hull is made),
        or a set of 3D, non-planar coordinates (in which case, a 3D convex hull is made.)

    Returns
    -------
    :
        ONLY the list of vertices that forms the convex hull. Those that doesn't form the
        convex hull are removed.

    Raises
    ------
    CoordinatesError
        Cannot process coplanar coordinates whose common plane is not perpendicular to
        one of the 3 cardinal axes.
    """
    if coordinates.is_planar:
        norm = coordinates.normal_vector
        abs_norm = np.abs(norm) if norm is not None else np.zeros(3)
        if np.array_equal(abs_norm, [1, 0, 0]):
            hull = ConvexHull(coordinates.yz.T)
            filtered_points = np.insert(hull.points[sorted(hull.vertices)], 0, 0, axis=1)
        elif np.array_equal(abs_norm, [0, 1, 0]):
            hull = ConvexHull(coordinates.xz.T)
            filtered_points = np.insert(hull.points[sorted(hull.vertices)], 1, 0, axis=1)
        elif np.array_equal(abs_norm, [0, 0, 1]):
            hull = ConvexHull(coordinates.xy.T)
            filtered_points = np.insert(hull.points[sorted(hull.vertices)], 2, 0, axis=1)
        else:
            raise CoordinatesError(
                "Cannot find the convex hull of a plane that isn't parallel to the"
                "x/y/z plane."
            )
    else:
        hull = ConvexHull(coordinates.xyz.T)
        filtered_points = hull.points[sorted(hull.vertices)]
    return Coordinates(filtered_points)


def choose_direction(
    vector: npt.NDArray, lower_pt: npt.NDArray, higher_pt: npt.NDArray
) -> npt.NDArray:
    """
    Flip the vector to the correct side (multiply by +1 or -1) so that
    when lower_pt is projected onto the vector, it has a smaller value than
    when higher_pt is projected onto the vector.

    Returns
    -------
    :
        The flipped vector.
    """
    if (vector @ lower_pt) > (vector @ higher_pt):
        return -vector
    return vector
