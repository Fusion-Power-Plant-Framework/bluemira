# SPDX-FileCopyrightText: 2021-present M. Coleman, J. Cook, F. Franza
# SPDX-FileCopyrightText: 2021-present I.A. Maione, S. McIntosh
# SPDX-FileCopyrightText: 2021-present J. Morris, D. Short
#
# SPDX-License-Identifier: LGPL-2.1-or-later

"""
Methods for finding O- and X-points and flux surfaces on 2-D arrays.
"""

from __future__ import annotations

from enum import Enum, auto
from typing import TYPE_CHECKING, cast

import matplotlib.pyplot as plt
import numba as nb
import numpy as np
from contourpy import LineType, contour_generator
from scipy.interpolate import RectBivariateSpline

from bluemira.base.constants import EPS
from bluemira.base.look_and_feel import bluemira_warn
from bluemira.equilibria.constants import B_TOLERANCE, X_TOLERANCE
from bluemira.equilibria.error import EquilibriaError
from bluemira.geometry.coordinates import Coordinates, get_area_2d, in_polygon
from bluemira.utilities.tools import floatify

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Sequence

    import numpy.typing as npt

    from bluemira.equilibria.grid import Grid
    from bluemira.equilibria.limiter import Limiter

__all__ = [
    "Lpoint",
    "OPointCalcOptions",
    "Opoint",
    "Xpoint",
    "find_LCFS_separatrix",
    "find_OX_points",
    "find_flux_surf",
    "get_contours",
    "grid_2d_contour",
    "in_plasma",
    "in_zone",
    "o_point_fallback_calculator",
]


# =============================================================================
# O-, X- and L-point classes and finding + sorting functions
# =============================================================================


class PsiPoint:
    """
    Abstract object for psi-points with list indexing and point behaviour.
    """

    __slots__ = ("psi", "x", "z")

    def __init__(self, x: float, z: float, psi: float):
        self.x, self.z = x, z
        self.psi = psi

    def __iter__(self) -> Iterator[float]:
        """
        Imbue PsiPoint with generator-like behaviour

        Yields
        ------
        :
            x z psi in order
        """
        yield self.x
        yield self.z
        yield self.psi

    def __getitem__(self, i: int) -> float:
        """
        Imbue PsiPoint with list-like behaviour
        """  # noqa: DOC201
        return [self.x, self.z, self.psi][i]

    def __str__(self) -> str:
        """
        A better string representation of the PsiPoint.
        """  # noqa: DOC201
        return (
            f"{self.__class__.__name__} x: {self.x:.2f}, z:{self.z:.2f}, "
            f"psi: {self.psi:.2f}"
        )


class Xpoint(PsiPoint):
    """
    X-point class.
    """

    __slots__ = ()


class Opoint(PsiPoint):
    """
    O-point class.
    """

    __slots__ = ()


class Lpoint(PsiPoint):
    """
    Limiter point class.
    """

    __slots__ = ()


def find_local_minima(f: npt.NDArray) -> tuple[npt.NDArray, ...]:
    """
    Finds all local minima in a 2-D function map

    Parameters
    ----------
    f:
        The 2-D field on which to find local minima

    Returns
    -------
    i:
        The radial indices of local minima on the field map
    j:
        The vertical indices of local minima on the field map

    Notes
    -----
    Cannot find minima on the corners of an array.
    Cannot find "plateau" minima.
    For our use case, neither limitation is relevant.
    """
    return np.nonzero(
        (f < np.roll(f, 1, 0))
        & (f < np.roll(f, -1, 0))
        & (f <= np.roll(f, 0, 1))
        & (f <= np.roll(f, 0, -1))
        & (f < np.roll(f, 1, 1))
        & (f < np.roll(f, -1, 1))
    )


@nb.jit(nopython=True, cache=True)
def inv_2x2_matrix(a: float, b: float, c: float, d: float) -> npt.NDArray:
    """
    Inverse of a 2 x 2 [[a, b], [c, d]] matrix.
    """  # noqa: DOC201
    return np.asarray([[d, -b], [-c, a]]) / (a * d - b * c)


def find_local_Bp_minima_cg(
    f_psi: RectBivariateSpline, x0: float, z0: float, radius: float
) -> list[float] | None:
    """
    Find local Bp minima on a grid (precisely) using a local Newton/Powell
    conjugate gradient search.

    Parameters
    ----------
    f_psi:
        The function handle for psi interpolation
    x0:
        The local grid minimum x coordinate
    z0:
        The local grid minimum z coordinate
    radius:
        The search radius

    Returns
    -------
    x:
        The x coordinate of the minimum. None if the minimum is not valid.
    z:
        The z coordinate of the minimum
    """
    xi, zi = x0, z0
    for _ in range(50):
        Bx = -f_psi(xi, zi, dy=1, grid=False) / xi
        Bz = f_psi(xi, zi, dx=1, grid=False) / xi
        if np.hypot(Bx, Bz) < B_TOLERANCE:
            return [xi, zi]
        a = -Bx / xi - f_psi(xi, zi, dy=1, dx=1)[0][0] / xi
        b = -f_psi(xi, zi, dy=2)[0][0] / xi
        c = -Bz / xi + f_psi(xi, zi, dx=2) / xi
        d = f_psi(xi, zi, dx=1, dy=1)[0][0] / xi
        inv_jac = inv_2x2_matrix(floatify(a), floatify(b), floatify(c), floatify(d))
        delta = np.dot(inv_jac, [Bx, Bz])
        xi -= delta[0]
        zi -= delta[1]
        if (xi - x0) ** 2 + (zi - z0) ** 2 > radius:
            return None
    return None


def drop_space_duplicates(
    points: Iterable, tol: float = X_TOLERANCE
) -> list[npt.NDArray]:
    """
    Drop duplicates from a list of points if closer together than tol
    """  # noqa: DOC201
    stack = []
    for p1 in points:
        duplicate = False
        for p2 in stack:
            if (p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2 < tol:
                duplicate = True
                break
        if not duplicate:
            stack.append(p1)
    return stack


def triage_OX_points(
    f_psi: RectBivariateSpline, points: Sequence[Sequence[float]] | list[npt.NDArray]
) -> tuple[list[Opoint], list[Xpoint]]:
    """
    Triage the local Bp minima into O- and X-points: sort the field minima by second
    derivative.

    Parameters
    ----------
    f_psi:
        The function handle for psi interpolation
    points:

    Returns
    -------
    o_points:
        The O-point locations
    x_points:
        The X-point locations

    Notes
    -----
    O-points have a positive 2nd derivative and X-points have a negative one:

    \t:math:`S=\\bigg(\\dfrac{{\\partial}{\\psi}^{2}}{{\\partial}X^{2}}\\bigg)`
    \t:math:`\\bigg(\\dfrac{{\\partial}{\\psi}^{2}}{{\\partial}Z^{2}}\\bigg)`
    \t:math:`-\\bigg(\\dfrac{{\\partial}{\\psi}^{2}}{{\\partial}X{\\partial}Z}`
    \t:math:`\\bigg)^{2}`
    """
    o_points, x_points = [], []
    for xi, zi in points:
        d2dx2 = f_psi(xi, zi, dx=2, grid=False)
        d2dz2 = f_psi(xi, zi, dy=2, grid=False)
        d2dxdz = f_psi(xi, zi, dx=1, dy=1, grid=False)
        s_value = d2dx2 * d2dz2 - d2dxdz**2

        if s_value < 0:
            x_points.append(Xpoint(xi, zi, f_psi(xi, zi)[0][0]))
        else:  # Note: Low positive values are usually dubious O-points, and
            # possibly should be labelled as X-points.
            o_points.append(Opoint(xi, zi, f_psi(xi, zi)[0][0]))

    return o_points, x_points


class OPointCalcOptions(Enum):
    """
    O point estimation fallback options
    """

    RAISE = auto()
    GRID_CENTRE = auto()
    MAJOR_RADIUS = auto()


def o_point_fallback_calculator(
    o_point_fallback: OPointCalcOptions,
    x: float | npt.NDArray,
    z: float | npt.NDArray,
    psi: Callable[[float, float], float] | npt.NDArray,
    R_0: float | None = None,
) -> list[Opoint]:
    """Calculate fallback options for O point finding.

    Parameters
    ----------
    o_point_fallback:
        Selection of fallback type
    x:
        x point(s) to use. If using psi callable the x point itself
    z:
        z point(s) to use. If using psi callable the z point itself
    psi:
        psi array or callable. When the callable is used psi is calculated
        with x and z as inputs,
    R_0:
        R_O value used for major radius fallback

    Returns
    -------
    :
        Calculated O-point

    Raises
    ------
    ValueError
        Raised when R_0 not provided for major radius fallback
    EquilibriaError
        Raised when raise fallback is used
    """
    as_points = callable(psi)

    match o_point_fallback:
        case OPointCalcOptions.GRID_CENTRE:
            if as_points:
                x = cast("float", x)
                z = cast("float", z)
                o_points = [Opoint(x, z, cast("float", psi(x, z)))]
            else:
                nx, nz = psi.shape
                x = cast("npt.NDArray", x)
                z = cast("npt.NDArray", z)
                o_points = [Opoint(x[nx // 2], z[nz // 2], psi[nx // 2, nz // 2])]
        case OPointCalcOptions.MAJOR_RADIUS:
            if R_0 is None:
                raise ValueError("R_0 not provided for major radius fallback")
            o_points = [
                Opoint(R_0, 0, cast("float", psi(R_0, 0)))
                if as_points
                else Opoint(
                    R_0,
                    0,
                    cast("npt.NDArray", psi)[
                        np.abs(x - R_0).argmin(), cast("npt.NDArray", z).argmin()
                    ],
                )
            ]
        case _:
            if not as_points:
                _f, ax = plt.subplots()
                ax.contour(x, z, psi, cmap="viridis")
            raise EquilibriaError("No O-points found!")

    return o_points


def find_OX_points(
    x: npt.NDArray[np.float64],
    z: npt.NDArray[np.float64],
    psi: npt.NDArray[np.float64],
    limiter: Limiter | None = None,
    *,
    field_cut_off: float = 1.0,
    o_point_fallback: OPointCalcOptions = OPointCalcOptions.GRID_CENTRE,
    R_0: float | None = None,
) -> tuple[list[Opoint], list[Xpoint | Lpoint]]:
    """
    Finds O-points and X-points by minimising the poloidal field.

    Parameters
    ----------
    x:
        The spatial x coordinates of the grid points [m]
    z:
        The spatial z coordinates of the grid points [m]
    psi:
        The poloidal magnetic flux map [V.s/rad]
    limiter:
        The limiter to use (if any)
    field_cut_off:
        The field above which local minima are not searched [T]. Must be > 0.1 T

    Returns
    -------
    o_points:
        The O-points in the psi map
    x_points: List[Union[Xpoint,LPoint]]
        The X-points and L-points in the psi map

    Notes
    -----
    \t:math:`\\lvert{\\nabla}{\\psi}{\\lvert}^{2} = 0`

    Local minima brute-forced, and subsequent accurate locations of the points
    found by local optimisation.

    For speed, does this on existing psi map (not exactly at optimum).

    Points are order w.r.t. central grid coordinates.
    """
    d_x, d_z = x[1, 0] - x[0, 0], z[0, 1] - z[0, 0]  # Grid resolution
    x_m, z_m = (x[0, 0] + x[-1, 0]) / 2, (z[0, 0] + z[0, -1]) / 2  # Grid centre
    nx, nz = psi.shape  # Grid shape
    radius = min(0.5, 2 * np.hypot(d_x, d_z))  # Search radius
    field_cut_off = max(100 * B_TOLERANCE, field_cut_off)

    # Splines for interpolation
    f_psi = RectBivariateSpline(x[:, 0], z[0, :], psi)

    def f_Bx(x, z):
        return -f_psi(x, z, dy=1, grid=False) / x

    def f_Bz(x, z):
        return f_psi(x, z, dx=1, grid=False) / x

    def f_Bp(x, z):
        return np.hypot(f_Bx(x, z), f_Bz(x, z))

    Bp2 = f_Bx(x, z) ** 2 + f_Bz(x, z) ** 2

    i_local, j_local = find_local_minima(Bp2)

    points = []
    for i, j in zip(i_local, j_local, strict=False):
        if i > nx - 3 or i < 3 or j > nz - 3 or j < 3:  # noqa: PLR2004
            continue  # Edge points uninteresting and mess up S calculation.

        if f_Bp(x[i, j], z[i, j]) > field_cut_off:
            continue  # Unlikely to be a field null

        point = find_local_Bp_minima_cg(f_psi, x[i, j], z[i, j], radius)

        if point:
            points.append(point)

    points = drop_space_duplicates(points)

    o_points, x_points = triage_OX_points(f_psi, points)
    x_points = cast("list[Xpoint | Lpoint]", x_points)
    if len(o_points) == 0:
        bluemira_warn(
            "EQUILIBRIA::find_OX: No O-points found during an iteration."
            f" Defaulting to {o_point_fallback.name.lower()}."
        )
        return o_point_fallback_calculator(o_point_fallback, x_m, z_m, f_psi, R_0), list[
            Xpoint | Lpoint
        ](x_points)

    # Sort O-points by centrality to the grid
    o_points.sort(key=lambda o: (o.x - x_m) ** 2 + (o.z - z_m) ** 2)

    if limiter is not None:
        limit_x = [Lpoint(l_x, l_z, f_psi(l_x, l_z)[0][0]) for (l_x, l_z) in limiter]
        x_points.extend(limit_x)

    if len(x_points) == 0:
        # There is an O-point, but no X-points or L-points, so we will take the grid
        # as a boundary
        bluemira_warn(
            "EQUILIBRIA::find_OX: No X-points found during an iteration, using grid"
            " boundary to limit the plasma."
        )
        x_grid_edge = np.concatenate([x[0, :], x[:, 0], x[-1, :], x[:, -1]])
        z_grid_edge = np.concatenate([z[0, :], z[:, 0], z[-1, :], z[:, -1]])
        x_points = [
            Lpoint(xi, zi, f_psi(xi, zi)[0][0])
            for xi, zi in zip(x_grid_edge, z_grid_edge, strict=False)
        ]

    x_op, z_op, psio = o_points[0]  # Primary O-point
    useful_x: list[Xpoint | Lpoint] = []
    useless_x: list[Xpoint | Lpoint] = []
    for xp in x_points:
        x_xp, z_xp, psix = xp
        d_l = np.hypot(x_xp - x_op, z_xp - z_op)
        n_line = max(2, int(d_l // radius) + 1)
        xx, zz = np.linspace(x_op, x_xp, n_line), np.linspace(z_op, z_xp, n_line)
        psi_ox = -f_psi(xx, zz, grid=False) if psix < psio else f_psi(xx, zz, grid=False)

        if np.argmin(psi_ox) > 1:
            useless_x.append(xp)
            continue  # Check O-point is within 1 gridpoint on line

        if (max(psi_ox) - psi_ox[-1]) / (max(psi_ox) - psi_ox[0]) > 0.025:  # noqa: PLR2004
            useless_x.append(xp)
            continue  # Not monotonic

        useful_x.append(xp)

    # Sort X-points by proximity to O-point psi
    useful_x.sort(key=lambda x: (x.psi - psio) ** 2)
    useful_x.extend(useless_x)
    return o_points, useful_x


def _parse_OXp(x, z, psi, o_points, x_points):  # noqa: N802
    """
    Handles Op and Xp retrieval, depending on combinations of None/not None

    Returns
    -------
    :
        The O points
    :
        The X points

    Raises
    ------
    EquilibriaError
        Not x-points and plasma not limited
    """
    if o_points is None and x_points is None:
        # The plasma is diverted
        o_points, x_points = find_OX_points(x, z, psi)

    if o_points is None and x_points is not None:
        # Keep specified Xp
        o_points, _ = find_OX_points(x, z, psi)

    if o_points is not None and x_points is None:
        # A circular plasma which is neither divertor nor limited?
        raise EquilibriaError(
            "There are no X-points and the plasma is not limited. Something strange is"
            " going on."
        )

    if not isinstance(o_points, list):
        o_points = [o_points]
    if not isinstance(x_points, list):
        x_points = [x_points]

    return o_points, x_points


# =============================================================================
# Contour finding functions
# =============================================================================


def get_contours(
    x: npt.NDArray, z: npt.NDArray, array: npt.NDArray, value: float
) -> list[npt.NDArray]:
    """
    Get the contours of a value in continuous array.

    Parameters
    ----------
    x:
        The x value array
    z:
        The z value array
    array:
        The value array
    value: f
        The value of the desired contour in the array

    Returns
    -------
    :
        The list of arrays of value contour(s) in the array
    """
    con_gen = contour_generator(
        x, z, array, name="mpl2014", line_type=LineType.SeparateCode
    )
    return cast("list[npt.NDArray]", con_gen.lines(value)[0])


def get_multiple_contours(
    x: npt.NDArray, z: npt.NDArray, array: npt.NDArray, values: npt.ArrayLike
) -> list[list[npt.NDArray]]:
    """
    Get the contours of many values in continuous array.

    Vectorised version of :func:`~bluemira.equilibria.find.get_contours`: the contour
    generator is built once and all the values are contoured in one call.

    Parameters
    ----------
    x:
        The x value array
    z:
        The z value array
    array:
        The value array
    values:
        The values of the desired contours in the array

    Returns
    -------
    :
        For each value, the list of arrays of value contour(s) in the array
    """
    con_gen = contour_generator(
        x, z, array, name="mpl2014", line_type=LineType.SeparateCode
    )
    return [
        cast("list[npt.NDArray]", lines)
        for lines, _ in con_gen.multi_lines(np.atleast_1d(values))
    ]


def find_flux_surfs(
    x: npt.NDArray,
    z: npt.NDArray,
    psi: npt.NDArray,
    psinorm: float,
    o_points: list[Opoint] | Opoint | None = None,
    x_points: list[Xpoint]
    | list[Lpoint]
    | list[Xpoint | Lpoint]
    | Xpoint
    | Lpoint
    | None = None,
) -> list[npt.NDArray]:
    """
    Finds all flux surfaces with a given normalised psi. If a flux loop goes off
    the grid, separate sets of coordinates will be produced.

    Parameters
    ----------
    x:
        The spatial x coordinates of the grid points [m]
    z:
        The spatial z coordinates of the grid points [m]
    psi:
        The poloidal magnetic flux map [V.s/rad]
    psinorm:
        The normalised psi value of the desired flux surface [-]
    o_points:
        O-points to use to calculate psinorm
    x_points:
        X-points to use to calculate psinorm (saves time if you
        have them)

    Returns
    -------
    :
        The coordinates of the loops that was found

    Raises
    ------
    EquilibriaError
        If equilibria solve failed
    """
    # NOTE: This may all fall over for multiple psi_norm islands with overlaps
    # on the grid edges...
    o_points, x_points = _parse_OXp(x, z, psi, o_points, x_points)
    psio = o_points[0].psi
    try:
        psix = x_points[0].psi
    except IndexError as ie:
        raise EquilibriaError("Unable to find x_point") from ie
    psinormed = psio - psinorm * (psio - psix)
    return get_contours(x, z, psi, floatify(psinormed))


def find_flux_surf(
    x: npt.NDArray[np.float64],
    z: npt.NDArray[np.float64],
    psi: npt.NDArray[np.float64],
    psinorm: float,
    o_points: list[Opoint] | Opoint | None = None,
    x_points: list[Xpoint]
    | list[Lpoint]
    | list[Xpoint | Lpoint]
    | Xpoint
    | Lpoint
    | None = None,
) -> npt.NDArray[np.float64]:
    """
    Picks a flux surface with a normalised psinorm relative to the separatrix.
    Uses least squares to retain only the most appropriate flux surface. This
    is taken to be the surface whose geometric centre is closest to the O-point

    Parameters
    ----------
    x:
        The spatial x coordinates of the grid points [m]
    z:
        The spatial z coordinates of the grid points [m]
    psi:
        The poloidal magnetic flux map [V.s/rad]
    psinorm:
        The normalised psi value of the desired flux surface [-]
    o_points:
        O-points to use to calculate psinorm
    x_points:
        X-points to use to calculate psinorm (saves time if you
        have them)

    Returns
    -------
    :
        The flux surface coordinate array


    Raises
    ------
    EquilibriaError
        No flux surface found at psi_norm
        Closed flux surface found but does not enclose O-point

    Notes
    -----
    \t:math:`{\\Psi}_{N} = {\\psi}_{O}-N({\\psi}_{O}-{\\psi}_{X})`

    Uses matplotlib hacks to pick contour surfaces on psi(X, Z).
    """

    def f_min(x_opt, z_opt):
        """
        Error function for point clusters relative to.base.O-point
        """  # noqa: DOC201
        return np.sum((np.mean(x_opt) - xo) ** 2 + (np.mean(z_opt) - zo) ** 2)

    o_points, x_points = _parse_OXp(x, z, psi, o_points, x_points)
    xo, zo, _ = o_points[0]
    psi_surfs = find_flux_surfs(x, z, psi, psinorm, o_points=o_points, x_points=x_points)

    if not psi_surfs:
        raise EquilibriaError(f"No flux surface found for psi_norm = {psinorm:.4f}")

    # Choose the most logical flux surface
    err = [f_min(*group.T) for group in psi_surfs]
    candidate = psi_surfs[np.argmin(err)].T

    is_closed = np.allclose(candidate[:, 0], candidate[:, -1], rtol=EPS, atol=0)

    if is_closed and psinorm < 0.05 and not in_polygon(xo, zo, candidate.T):  # noqa: PLR2004
        # psinorm check for speed (avoid calling in_polygon unless necessary)
        raise EquilibriaError(
            "Found a closed flux surface that does not enclose the equilibrium O-point. "
            "This is usually unintended and often indicates that the requested "
            f"psi-normalised value is too close to the magnetic axis ({psinorm=}). "
            "A contour near the O-point could not be identified, though other contours "
            "at this psinorm are present."
        )

    return candidate


def find_field_surf(
    x: npt.NDArray[np.float64],
    z: npt.NDArray[np.float64],
    Bp: npt.NDArray[np.float64],
    field: float,
) -> npt.NDArray[np.float64] | None:
    """
    Picks a field surface most likely to be the desired breakdown region

    Parameters
    ----------
    x:
        The spatial x coordinates of the grid points [m]
    z:
        The spatial z coordinates of the grid points [m]
    Bp:
        The field map
    field:
        The value of the desired field surfaces

    Returns
    -------
    :
        The coordinates of the field surface
    """
    m, n = x.shape
    xo, zo = x[m // 2, n // 2], z[m // 2, n // 2]

    def f_min(x_opt, z_opt):
        """
        Error function for point clusters relative to grid center
        """  # noqa: DOC201
        return np.sum((np.mean(x_opt) - xo) ** 2 + (np.mean(z_opt) - zo) ** 2)

    surfaces = get_contours(x, z, Bp, field)
    err = []
    areas = []
    for group in surfaces:  # Choose the most "logical" surface
        err.append(f_min(*group.T))
        areas.append(get_area_2d(*group.T))

    if areas:
        if np.argmax(areas) != np.argmin(err):
            bluemira_warn(
                "The most central field surface is not the largest one. You"
                "need to check that this is what you want."
            )
        return surfaces[np.argmin(err)].T

    bluemira_warn(f"No field surfaces at {field:.4f} T found.")
    return None


def find_flux_surface_through_point(
    x: npt.NDArray,
    z: npt.NDArray,
    psi: npt.NDArray,
    point_x: float,
    point_z: float,
    point_psi: float | npt.NDArray,
) -> npt.NDArray:
    """
    Get a flux surface passing through a point.

    Parameters
    ----------
    x:
        The spatial x coordinates of the grid points [m]
    z:
        The spatial z coordinates of the grid points [m]
    psi:
        The poloidal magnetic flux map [V.s/rad]
    point_x:
        The radial coordinate of the point [m]
    point_z:
        The vertical coordinate of the point [m]
    point_psi:
        The magnetic flux at the point [V.s/rad]

    Returns
    -------
    :
        The coordinates of the flux surface
    """

    def f_min(x_opt, z_opt):
        return np.min(np.hypot(x_opt - point_x, z_opt - point_z))

    if isinstance(point_psi, np.ndarray):
        point_psi = point_psi.item()
    flux_contours = get_contours(x, z, psi, cast("float", point_psi))

    error = [f_min(*group.T) for group in flux_contours]

    return flux_contours[np.argmin(error)].T


def find_flux_surfaces_through_points(
    x: np.ndarray,
    z: np.ndarray,
    psi: np.ndarray,
    points_x: np.ndarray,
    points_z: np.ndarray,
    points_psi: np.ndarray,
) -> list[np.ndarray | None]:
    """
    Get the flux surfaces passing through many points.

    Vectorised version of
    :func:`~bluemira.equilibria.find.find_flux_surface_through_point`: the contour
    generator is built once and all the levels are contoured in one call, instead
    of building a generator per point. (A candidate to move to
    ``bluemira.equilibria.find``.)

    Parameters
    ----------
    x:
        The spatial x coordinates of the grid points [m]
    z:
        The spatial z coordinates of the grid points [m]
    psi:
        The poloidal magnetic flux map [V.s/rad]
    points_x:
        The radial coordinates of the points [m]
    points_z:
        The vertical coordinates of the points [m]
    points_psi:
        The magnetic flux at the points [V.s/rad]

    Returns
    -------
    :
        For each point, the coordinates (2, n) of the flux surface contour closest to
        it, as returned by ``find_flux_surface_through_point``, or None if there is
        no contour at that flux value.
    """
    points_x = np.atleast_1d(np.asarray(points_x, dtype=float))
    points_z = np.atleast_1d(np.asarray(points_z, dtype=float))
    levels = np.atleast_1d(np.asarray(points_psi, dtype=float))
    if len(levels) == 0:
        return []
    out: list[np.ndarray | None] = []
    for px, pz, lines in zip(
        points_x, points_z, get_multiple_contours(x, z, psi, levels), strict=True
    ):
        if not lines:
            out.append(None)
            continue
        error = [np.min(np.hypot(ln[:, 0] - px, ln[:, 1] - pz)) for ln in lines]
        out.append(lines[int(np.argmin(error))].T)
    return out


def find_LCFS_separatrix(
    x: npt.NDArray[np.float64],
    z: npt.NDArray[np.float64],
    psi: npt.NDArray[np.float64],
    o_points: list[Opoint] | Opoint | None = None,
    x_points: list[Xpoint]
    | list[Lpoint]
    | list[Xpoint | Lpoint]
    | Xpoint
    | Lpoint
    | None = None,
    *,
    double_null: bool = False,
    psi_n_tol: float = 1e-6,
    delta_start: float = 0.01,
    rtol: float = 1e-3,
) -> tuple[Coordinates, Coordinates | list[Coordinates]]:
    """
    Find the "true" LCFS and separatrix(-ices) in an Equilibrium.

    Parameters
    ----------
    x:
        The spatial x coordinates of the grid points [m]
    z:
        The spatial z coordinates of the grid points [m]
    psi:
        The poloidal magnetic flux map [V.s/rad]
    o_points:
        The O-points in the psi map
    x_points:
        The X-points in the psi map
    double_null:
        Whether or not to search for a double null separatrix.
    psi_n_tol:
        The normalised psi tolerance to use
    delta_start:
        Search range value. Will search for the transition from a
        "closed" to "open" flux surface for normalised flux values
        between 1 - delta_start and 1 + delta_start.

    Returns
    -------
    lcfs:
        The last closed flux surface
    separatrix:
        The plasma separatrix (first open flux surface). Will return a
        list of Coordinates for double_null=True, with all four separatrix legs being
        captured.

    Notes
    -----
    We need to find the transition between the LCFS and the first "open" flux
    surface. In theory this would be for psi_norm = 1, however because of grids
    and interpolation this isn't exactly the case. So we search for the
    normalised flux value where the flux surface first goes from being open to
    closed.
    """

    def get_flux_loop(psi_norm: float) -> Coordinates:
        f_s = find_flux_surf(x, z, psi, psi_norm, o_points=o_points, x_points=x_points)
        return Coordinates({"x": f_s[0], "z": f_s[1]})

    low = 1 - delta_start  # Guaranteed (?) to be a closed flux surface
    high = 1 + delta_start  # Guaranteed (?) to be an open flux surface
    delta = 2.0 * delta_start
    perimeter = get_flux_loop(low).length

    while delta > psi_n_tol:
        middle = low + 0.5 * delta
        flux_surface = get_flux_loop(middle)

        if flux_surface.closed and flux_surface.length < 1.1 * perimeter:
            # NOTE: Perimeter check is for the case in which the separatrix
            # loops around coils on the grid, thus still technically closed.
            # 1.1 was chosen as it represents a 10 % increase in perimeter from
            # one small increment in flux value, something which is only likely to occur
            # in closed flux surfaces if the perimeter loops around X-point
            # coils
            low = middle
        else:
            # Middle flux surface is open, shift search bounds
            high = middle

        delta = high - low

    # NOTE: choosing "low" and "high" here is always right, and avoids more
    # "if" statements...
    lcfs = get_flux_loop(low)
    separatrix = get_flux_loop(high)
    if double_null:
        # We already have the LCFS, just need to find the two open Coordinates for
        # the separatrix
        # NOTE: This is required for "leg" processing, and to avoid issues in
        # quasi-DN situations, where the separatrix only has two legs, instead
        # of four.

        low = high
        high = low + 0.02
        delta = high - low
        # Need to find two open Coordinates, not just the first open one...
        z_ref = min(abs(min(lcfs.z)), abs(max(lcfs.z)))
        while delta > psi_n_tol:
            middle = low + delta / 2
            flux_surface = get_flux_loop(middle)
            z_new = min(abs(min(flux_surface.z)), abs(max(flux_surface.z)))
            if np.isclose(z_new, z_ref, rtol=rtol):
                # Flux surface only open at one end
                low = middle
            else:
                # Flux surface open at both ends
                high = middle

            delta = high - low

        coords = find_flux_surfs(x, z, psi, high, o_points=o_points, x_points=x_points)
        loops = [Coordinates({"x": c.T[0], "z": c.T[1]}) for c in coords]
        loops.sort(key=lambda loop: -loop.length)
        separatrix = loops[:2]

    return lcfs, separatrix


def find_first_closed_flux_surface_psi_n(
    x: npt.NDArray[np.float64],
    z: npt.NDArray[np.float64],
    psi: npt.NDArray[np.float64],
    o_points: list[Opoint] | Opoint | None = None,
    x_points: list[Xpoint]
    | list[Lpoint]
    | list[Xpoint | Lpoint]
    | Xpoint
    | Lpoint
    | None = None,
    *,
    psi_n_tol: float = 1e-6,
    psi_n_max: float = 0.05,
) -> float:
    """
    Find the smallest normalised psi value for which a flux surface around the
    O-point can be found (the "first" closed flux surface next to the magnetic axis).

    Parameters
    ----------
    x:
        The spatial x coordinates of the grid points [m]
    z:
        The spatial z coordinates of the grid points [m]
    psi:
        The poloidal magnetic flux map [V.s/rad]
    o_points:
        The O-points in the psi map
    x_points:
        The X-points in the psi map
    psi_n_tol:
        The normalised psi tolerance to use
    psi_n_max:
        Upper bound of the search range. A flux surface must be found at this value.

    Returns
    -------
    :
        The smallest normalised psi value (to within psi_n_tol) for which a flux
        surface can be found

    Raises
    ------
    EquilibriaError
        If no flux surface is found at psi_n >= 1.0

    Notes
    -----
    As psi_n -> 0, the flux surfaces shrink onto the O-point and, given the finite
    grid resolution, eventually can no longer be found (an EquilibriaError is
    raised by :func:`find_flux_surf`). This bisects on the transition between
    the two, assuming that every value above it succeeds and every value below it
    fails.
    """
    o_points, x_points = _parse_OXp(x, z, psi, o_points, x_points)

    def surface_found(psi_norm: float) -> bool:
        try:
            find_flux_surf(x, z, psi, psi_norm, o_points=o_points, x_points=x_points)
        except EquilibriaError:
            return False
        return True

    high = psi_n_max
    while not surface_found(high):
        high *= 2
        if high > 1.0:
            raise EquilibriaError("No flux surface found at psi_n >= 1.0.")

    low = 0.0  # Assumed to fail (contour collapses to the O-point)
    if surface_found(low):
        return low

    while high - low > psi_n_tol:
        middle = 0.5 * (low + high)
        if surface_found(middle):
            high = middle
        else:
            low = middle

    return high


def two_point_angled_line(
    centre_point: PsiPoint | Coordinates | np.ndarray,
    edge_point: PsiPoint | Coordinates | np.ndarray,
    length: float,
    theta: float = np.pi / 2,
):
    """
    Make a Coordinate object for a line of a given length that is at a given
    angle (default is tangent) to a surface with a reference radial vector
    specified by two points.

    Parameters
    ----------
    centre_point:
        Start point of reference vector
    edge_point:
        End point of reference vector, on the surface
        where we will take the tangent.
    length:
        Length to make the tangent line Coordinate
    theta:
        CCW angle in radians

    Returns
    -------
    :
        Coordinates of the tangent line with length=length
    """
    cp = (
        np.array([[centre_point.x], [0.0], [centre_point.z]])
        if isinstance(centre_point, PsiPoint | Coordinates)
        else centre_point
    )
    tp = (
        np.array([[edge_point.x], [0.0], [edge_point.z]])
        if isinstance(edge_point, PsiPoint | Coordinates)
        else edge_point
    )
    a = cp - tp
    a_hat = a / np.linalg.norm(a)

    rot_matrix = np.array([
        [np.cos(theta), 0, -np.sin(theta)],
        [0, 0, 0],
        [np.sin(theta), 0, np.cos(theta)],
    ])  # ccw rotation about y-axis

    b_hat = rot_matrix @ a_hat

    p1 = tp - b_hat * length / 2
    p2 = tp + b_hat * length / 2
    return Coordinates(np.array([p1, p2]).T)


def grid_2d_contour(x: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Grid a smooth contour and get the outline of the cells it encompasses.

    Parameters
    ----------
    x:
        The closed ccw x coordinates
    z:
        The closed ccw z coordinates

    Returns
    -------
    x_new:
        The x coordinates of the grid-coordinates
    z_new:
        The z coordinates of the grid-coordinates
    """
    x_new, z_new = [], []
    for i, (xi, zi) in enumerate(zip(x[:-1], z[:-1], strict=False)):
        x_new.append(xi)
        z_new.append(zi)
        if not np.isclose(xi, x[i + 1]) and not np.isclose(zi, z[i + 1]):
            # Add an intermediate point (ccw)
            if (x[i + 1] > xi and z[i + 1] < zi) or (x[i + 1] < xi and z[i + 1] > zi):
                x_new.append(x[i + 1])
                z_new.append(zi)
            else:
                x_new.append(xi)
                z_new.append(z[i + 1])

    x_new.append(x[0])
    z_new.append(z[0])
    return np.array(x_new), np.array(z_new)


# =============================================================================
# Boolean searching and masking
# =============================================================================


def in_plasma(
    x: npt.NDArray[np.float64],
    z: npt.NDArray[np.float64],
    psi: npt.NDArray[np.float64],
    o_points: list[Opoint] | Opoint | None = None,
    x_points: list[Xpoint]
    | list[Lpoint]
    | list[Xpoint | Lpoint]
    | Xpoint
    | Lpoint
    | None = None,
    *,
    include_edges: bool = False,
) -> npt.NDArray[np.float64]:
    """
    Get a psi-shaped mask of psi where 1 is inside the plasma, 0 outside.

    Parameters
    ----------
    x:
        The radial coordinates of the grid points
    z:
        The vertical coordinates of the grid points
    psi:
        The poloidal magnetic flux map [V.s/rad]
    o_points:
        O-points to use to calculate psinorm
    x_points:
        X-points to use to calculate psinorm (saves time if you
        have them)

    Returns
    -------
    Masking matrix for the location of the plasma [0 outside/1 inside]
    """
    mask = np.zeros_like(psi)
    lcfs, _ = find_LCFS_separatrix(x, z, psi, o_points=o_points, x_points=x_points)
    return _in_plasma(x, z, mask, lcfs.xz.T, include_edges=include_edges)


def in_zone(
    x: npt.NDArray[np.float64],
    z: npt.NDArray[np.float64],
    zone: npt.NDArray[np.float64],
    *,
    include_edges: bool = False,
):
    """
    Get a masking matrix for a specified zone.

    Parameters
    ----------
    x:
        The x coordinates array
    z:
        The z coordinates array
    zone:
        The array of point coordinates delimiting the zone

    Returns
    -------
    The masking array where 1 denotes inside the zone, and 0 outside
    """
    mask = np.zeros_like(x)
    return _in_plasma(x, z, mask, zone, include_edges=include_edges)


@nb.jit(nopython=True, cache=True)
def _in_plasma(
    x: npt.NDArray[np.float64],
    z: npt.NDArray[np.float64],
    mask: npt.NDArray[np.float64],
    sep: npt.NDArray[np.float64],
    *,
    include_edges: bool = False,
) -> npt.NDArray[np.float64]:
    """
    Get a masking matrix for a specified zone. JIT compilation utility.

    Parameters
    ----------
    x:
        The x coordinates matrix
    z:
        The z coordinates matrix
    mask:
        The masking matrix to populate with 0 or 1 values
    sep:
        The array of point coordinates delimiting the zone

    Returns
    -------
    The masking array where 1 denotes inside the zone, and 0 outside
    """
    n, m = x.shape
    for i in range(n):
        for j in range(m):
            if in_polygon(x[i, j], z[i, j], sep, include_edges):
                mask[i, j] = 1
    return mask


def interpolate_psi(psi, psi_grid: Grid, new_grid: Grid) -> npt.NDArray:
    """
    Interpolate psi over new comparison grid

    Returns
    -------
    :
        interpolated psi values

    """
    psi_func = RectBivariateSpline(psi_grid.x[:, 0], psi_grid.z[0, :], psi)
    return psi_func.ev(new_grid.x, new_grid.z)
