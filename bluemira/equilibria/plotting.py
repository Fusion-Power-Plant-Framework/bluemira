# SPDX-FileCopyrightText: 2021-present M. Coleman, J. Cook, F. Franza
# SPDX-FileCopyrightText: 2021-present I.A. Maione, S. McIntosh
# SPDX-FileCopyrightText: 2021-present J. Morris, D. Short
#
# SPDX-License-Identifier: LGPL-2.1-or-later

"""
Plot utilities for equilibria
"""

from __future__ import annotations

import warnings
from itertools import cycle
from typing import TYPE_CHECKING, Any, Literal, cast, overload

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from mpl_toolkits.axes_grid1.axes_divider import make_axes_locatable
from scipy.interpolate import RectBivariateSpline

from bluemira.base.constants import CoilType, raw_uc
from bluemira.base.error import BluemiraError
from bluemira.base.look_and_feel import bluemira_warn
from bluemira.display.plotter import Zorder, plot_coordinates
from bluemira.equilibria.constants import DPI_GIF, J_TOR_MIN, M_PER_MN, PLT_PAUSE
from bluemira.equilibria.diagnostics import (
    EqBPlotParam,
    EqPlotMask,
    EqSubplots,
    GridPlotType,
    InterpGrid,
    PsiPlotType,
)
from bluemira.equilibria.error import EquilibriaError
from bluemira.equilibria.find import (
    OPointCalcOptions,
    Xpoint,
    _in_plasma,
    get_contours,
    grid_2d_contour,
    interpolate_psi,
)
from bluemira.equilibria.grid import Grid
from bluemira.equilibria.physics import calc_psi
from bluemira.utilities.plot_tools import (
    save_figure,
    set_ax_for_psi_components,
    smooth_contour_fill,
    str_to_latex,
)

if TYPE_CHECKING:
    import numpy.typing as npt
    from matplotlib.axes import Axes

    from bluemira.equilibria import BetaIpProfile, Breakdown
    from bluemira.equilibria.diagnostics import EqDiagnosticOptions
    from bluemira.equilibria.equilibrium import Equilibrium, FixedPlasmaEquilibrium
    from bluemira.equilibria.flux_surfaces import CoreResults
    from bluemira.equilibria.profiles import Profile


__all__ = [
    "BreakdownPlotter",
    "CoilGroupPlotter",
    "ConstraintPlotter",
    "EquilibriumPlotter",
    "GridPlotter",
    "LimiterPlotter",
    "PlasmaCoilPlotter",
    "RegionPlotter",
    "XZLPlotter",
]

PLOT_DEFAULTS: dict[str, Any] = {
    "psi": {"nlevels": 15, "cmap": "viridis"},
    "field": {"nlevels": 15, "cmap": "magma"},
    "current": {"nlevels": 30, "cmap": "plasma"},
    "separatrix": {"color": "r", "linewidth": 1.5},
    "opoint": {"marker": "o", "color": "g"},
    "xpoint": {"marker": "x", "color": "k", "linewidth": 1.4, "size": 5},
    "grid": {"edgewidth": 2, "linewidth": 1, "color": "k"},
    "limiter": {"marker": "o", "color": "b"},
    "coil": {
        "facecolor": {
            "PF": "#0098D4",
            "CS": "#003688",
            "Plasma": "r",
            "NONE": "grey",
            "DUM": "green",
        },
        "edgecolor": "k",
        "linewidth": 1,
        "fontsize": 6,
        "alpha": 0.5,
    },
    "contour": {"linewidths": 1.5},
}


class Plotter:
    """
    Utility plotter abstract object
    """

    ax: Axes | list[Axes]

    @overload
    def __init__(
        self,
        ax: list[Axes] | None = None,
        *,
        subplots: Literal[
            EqSubplots.VS_PSI_NORM_STACK, EqSubplots.VS_X, EqSubplots.XZ_COMPONENT_PSI
        ],
        nrows: int = 1,
        ncols: int = 2,
        **kwargs,
    ): ...
    @overload
    def __init__(
        self,
        ax: Axes | None = None,
        *,
        subplots: Literal[EqSubplots.XZ, EqSubplots.VS_PSI_NORM],
        **kwargs,
    ): ...
    def __init__(
        self,
        ax: Axes | list[Axes] | None = None,
        *,
        subplots: EqSubplots = EqSubplots.XZ,
        nrows: int = 1,
        ncols: int = 2,
        **kwargs,
    ):
        for kwarg in kwargs:
            if kwarg not in PLOT_DEFAULTS:
                bluemira_warn(f"Unrecognised plot kwarg: {kwarg}")

        match subplots:
            case EqSubplots.XZ:
                if ax is None:
                    self.f, self.ax = plt.subplots()
                else:
                    self.ax = cast("Axes", ax)
                    self.f = self.ax.get_figure()
                self.ax.set_xlabel("$x$ [m]")
                self.ax.set_ylabel("$z$ [m]")
                self.ax.set_aspect("equal")

            case EqSubplots.VS_PSI_NORM:
                if ax is None:
                    self.f, self.ax = plt.subplots()
                else:
                    self.ax = cast("Axes", ax)
                    self.f = self.ax.get_figure()
                self.ax.set_xlabel(str_to_latex(r"\psi_n"))
                self.ax.set_aspect("equal")

            case EqSubplots.XZ_COMPONENT_PSI:
                if ax is None:
                    self.f, self.ax = plt.subplots(
                        nrows=nrows, ncols=ncols, sharex=True, sharey=True
                    )
                else:
                    self.ax = cast("list[Axes]", ax)
                    self.f = self.ax[0].get_figure()
                set_ax_for_psi_components(self.ax)

            case EqSubplots.VS_PSI_NORM_STACK:
                if ax is None:
                    self.f = plt.figure()
                    gs = GridSpec(nrows, ncols)
                    self.ax = []
                    for col in range(ncols):
                        i = col * nrows
                        ax = [plt.subplot(gs[i])]
                        [
                            ax.append(plt.subplot(gs[j], sharex=ax[0]))
                            for j in range(i + 1, i + nrows)
                        ]
                        [a.set_xticks([]) for a in ax[1:nrows]]
                        self.ax = [*self.ax, *ax]
                else:
                    self.ax = cast("list[Axes]", ax)
                    self.f = self.ax[0].get_figure()
                for c in range(1, ncols + 1):
                    self.ax[(nrows * ncols) - c].set_xlabel(str_to_latex(r"\psi_n"))

            case EqSubplots.VS_X:
                if ax is None:
                    self.f = plt.figure()
                    gs = GridSpec(nrows, ncols)
                    self.ax = [plt.subplot(gs[i]) for i in range(nrows * ncols)]
                else:
                    self.ax = cast("list[Axes]", ax)
                    self.f = self.ax[0].get_figure()
                for a in self.ax:
                    a.set_xlabel("$x$ [m]")

            case _:
                raise BluemiraError(f"{subplots} is not a valid option for subplots.")


class GridPlotter(Plotter):
    """
    Utility class for plotting Grid objects
    """

    ax: Axes  # type: ignore[ty:incompatible-mutable-override]

    def __init__(
        self,
        grid: Grid,
        ax=None,
        *,
        plot_type: GridPlotType = GridPlotType.GRID,
        **kwargs,
    ):
        super().__init__(ax, subplots=EqSubplots.XZ)
        self.grid = grid
        match plot_type:
            case GridPlotType.GRID:
                self.plot_grid(**kwargs)
            case GridPlotType.EDGE:
                self.plot_edge(**kwargs)
            case GridPlotType.GRID_WITH_EDGE:
                self.plot_grid(**kwargs)
                self.plot_edge(**kwargs)

    def plot_grid(self, **kwargs):
        """
        Plots the gridlines of the grid
        """
        lw = kwargs.get("linewidth", PLOT_DEFAULTS["grid"]["linewidth"])
        color = kwargs.get("color", PLOT_DEFAULTS["grid"]["color"])
        zorder = kwargs.get("zorder", Zorder.GRID.value)
        for i in self.grid.x_1d:
            self.ax.plot(
                [i, i],
                [self.grid.z_min, self.grid.z_max],
                color,
                linewidth=lw,
                zorder=zorder,
            )
        for i in self.grid.z_1d:
            self.ax.plot(
                [self.grid.x_min, self.grid.x_max],
                [i, i],
                color,
                linewidth=lw,
                zorder=zorder,
            )

    def plot_edge(self, **kwargs):
        """
        Plots a thicker boundary edge for the grid
        """
        lw = kwargs.get("edgewidth", PLOT_DEFAULTS["grid"]["edgewidth"])
        color = kwargs.get("color", PLOT_DEFAULTS["grid"]["color"])
        zorder = kwargs.get("zorder", Zorder.GRID.value)
        self.ax.plot(*self.grid.bounds, color, linewidth=lw, zorder=zorder)


class ConstraintPlotter(Plotter):
    """
    Utility class for Constraint plotting.
    """

    def __init__(self, constraint_set, ax=None):
        super().__init__(ax, subplots=EqSubplots.XZ)
        self.constraint_set = constraint_set

        for constraint in self.constraint_set.constraints:
            constraint.plot(self.ax)


class LimiterPlotter(Plotter):
    """
    Utility class for plotting Limiter objects
    """

    ax: Axes  # type: ignore[ty:incompatible-mutable-override]

    def __init__(self, limiter, ax=None, **kwargs):
        super().__init__(ax, subplots=EqSubplots.XZ)
        self.limiter = limiter
        self.plot_limiter(**kwargs)

    def plot_limiter(self, **kwargs):
        """
        Plot the limiter onto the Axes.
        """
        color = kwargs.get("color", PLOT_DEFAULTS["limiter"]["color"])
        marker = kwargs.get("marker", PLOT_DEFAULTS["limiter"]["marker"])
        self.ax.plot(self.limiter.x, self.limiter.z, "s", color=color, marker=marker)


class CoilGroupPlotter(Plotter):
    """
    Utility class for plotting individual Coils (for checking / testing only)

    Parameters
    ----------
    coil: CoilGroup
        The Coil to be plotted
    ax: Matplotlib axis object
        The ax on which to plot the Coil. (plt.gca() default)
    subcoil: bool
        Whether or not to plot the Coil subcoils
    label: bool
        Whether or not to plot labels on the coils
    force: None or np.array((1, 2))
        Whether to plot force vectors, and if so the array of force vectors
    """

    ax: Axes  # type: ignore[ty:incompatible-mutable-override]

    def __init__(
        self,
        coil,
        ax: Axes | None = None,
        *,
        subcoil: bool = True,
        label: bool = False,
        force=None,
        **kwargs,
    ):
        super().__init__(ax, subplots=EqSubplots.XZ)
        self._cg = coil

        self.facecolors = kwargs.pop("facecolor", None)
        self.edgecolor = kwargs.pop("edgecolor", PLOT_DEFAULTS["coil"]["edgecolor"])
        self.linewidth = kwargs.pop(
            "linewidth", PLOT_DEFAULTS["coil"]["linewidth"] + 0.5
        )
        self.mask = kwargs.pop("mask", True)

        alpha = kwargs.pop("alpha", PLOT_DEFAULTS["coil"]["alpha"])
        # Alpha can be provided as a list or cycle to other systems, so make sure we
        # support that here.
        if isinstance(alpha, cycle):
            self.alpha = next(alpha)
        elif isinstance(alpha, list):
            self.alpha = alpha[0]
        else:
            self.alpha = alpha

        self.plot_kwargs = kwargs

        self.plot_coil(subcoil=subcoil, label=label, force=force)
        if label:  # Margins and labels fighting
            self.ax.set_xlim(left=-2)
            ymin, ymax = self.ax.get_ylim()
            self.ax.set_ylim(bottom=ymin - 1, top=ymax + 1)

    def plot_coil(self, subcoil, *, label=False, force=None):
        """
        Plot a coil onto the Axes.
        """
        centre, *arrays = self._plotting_array_shaping()

        if subcoil:
            qb = self._cg._quad_boundary

            if isinstance(qb, tuple):
                qb = [qb]

        if force is not None:
            _d_fx, d_fz = force / M_PER_MN

        for i, (x, z, dx, x_b, z_b, ct, n, cur, ctrl) in enumerate(
            zip(*arrays, strict=False)
        ):
            ctype = CoilType(ct.name)
            if ctrl:
                current_fcolor = PLOT_DEFAULTS["coil"]["facecolor"].get(
                    ctype.name, "white"
                )
                if self.facecolors is not None:
                    if (
                        isinstance(self.facecolors, (list, tuple))
                        and len(self.facecolors) >= 2  # noqa: PLR2004
                    ):
                        if ctype is CoilType.PF:
                            current_fcolor = self.facecolors[0]
                        elif ctype is CoilType.CS:
                            current_fcolor = self.facecolors[1]
                    else:
                        current_fcolor = self.facecolors

                self._plot_coil(x_b, z_b, ct, fill=True, facecolor=current_fcolor)
                if subcoil:
                    _qx_b, _qz_b = qb[i]
                    for ind in range(_qx_b.shape[0]):
                        self._plot_coil(_qx_b[ind], _qz_b[ind], ct, fill=False)
                if label:
                    self._annotate_coil(x, z, dx, n, cur, ct, force=force, centre=centre)
                if force is not None:
                    self.ax.arrow(x, z, 0, d_fz[i], color="r", width=0.1)
            else:
                self._plot_coil(x_b, z_b, ct)

    def _plotting_array_shaping(self):
        """
        Shape arrays to account for single coils or groups of coils
        """  # noqa: DOC201
        xx = np.atleast_1d(self._cg.x)
        control_ind = np.zeros_like(xx, dtype=bool)

        if hasattr(self._cg, "_control_ind"):
            control = self._cg._control_ind
            centre = self._get_centre()
        else:
            control = slice(None)
            centre = None

        control_ind[control] = True

        return (
            centre,
            xx,
            np.atleast_1d(self._cg.z),
            np.atleast_1d(self._cg.dx),
            np.atleast_2d(self._cg.x_boundary),
            np.atleast_2d(self._cg.z_boundary),
            np.atleast_1d(self._cg.ctype).tolist(),
            np.atleast_1d(self._cg.name).tolist(),
            np.atleast_1d(self._cg.current),
            control_ind,
        )

    def _get_centre(self):
        """
        Returns
        -------
        :
            A "centre" position for the coils to arrange the labels.
        """
        try:
            x, z = self._cg.get_control_coils().position
            xc = (max(x) + min(x)) / 2
            zc = (max(z) + min(z)) / 2
        except (AttributeError, TypeError):
            # Not a coilset
            return None
        else:
            return xc, zc

    def _annotate_coil(self, x, z, dx, name, current, ctype, force=None, centre=None):
        """
        Single coil annotation utility function
        """
        off = max(0.2, dx + 0.02)
        ctype_name = CoilType(ctype.name)
        if ctype_name is CoilType.CS:
            drs = -1.5 * off
            ha = "right"
        else:
            drs = 2 * off
            ha = "left"
        text = "\n".join([str_to_latex(name), f"{raw_uc(current, 'A', 'MA'):.2f} MA"])
        if force is not None:
            text = "\n".join([text, f"{raw_uc(force[1], 'N', 'MN'):.2f} MN"])
        x = float(x) + drs
        z = float(z)
        if centre is not None and ctype_name is CoilType.PF:
            v = np.array([x - centre[0], z - centre[1]])
            v /= np.sqrt(sum(v**2))
            d = 1 + np.sqrt(2) * dx
            x += d * v[0] - drs * 1.5
            z += d * v[1]
        self.ax.text(
            x,
            z,
            text,
            fontsize=PLOT_DEFAULTS["coil"]["fontsize"],
            ha=ha,
            va="center",
            color="k",
            backgroundcolor="white",
            bbox={
                "boxstyle": "round",
                "facecolor": "white",
                "linewidth": 1,
                "edgecolor": "k",
            },
            zorder=Zorder.TEXT.value,
        )

    def _plot_coil(self, x_boundary, z_boundary, ctype, *, fill=True, facecolor=None):
        """
        Single coil plot utility
        """
        if facecolor is None:
            facecolor = PLOT_DEFAULTS["coil"]["facecolor"].get(ctype.name, "white")

        x = np.append(x_boundary, x_boundary[0])
        z = np.append(z_boundary, z_boundary[0])
        if all(x_boundary == x_boundary[0]) or all(z_boundary == z_boundary[0]):
            self.ax.plot(
                x[0],
                z[0],
                zorder=Zorder.WIRE.value,
                color="k",
                lw=self.linewidth,
                marker="+",
                **self.plot_kwargs,
            )
        else:
            self.ax.plot(
                x,
                z,
                zorder=Zorder.WIRE.value,
                color=self.edgecolor,
                linewidth=self.linewidth,
                **self.plot_kwargs,
            )

        if fill:
            if self.mask:
                self.ax.fill(x, z, color="w", zorder=Zorder.FACE.value, alpha=1)

            self.ax.fill(
                x, z, zorder=Zorder.FACE.value, color=facecolor, alpha=self.alpha
            )


class PlasmaCoilPlotter(Plotter):
    """
    Utility class for plotting PlasmaCoils

    Parameters
    ----------
    plasma_coil: PlasmaCoil
        The PlasmaCoil to be plotted
    ax: Matplotlib axis object
        The ax on which to plot the PlasmaCoil. (plt.gca() default)
    """

    ax: Axes  # type: ignore[ty:incompatible-mutable-override]

    def __init__(self, plasma_coil, ax=None, **kwargs):
        super().__init__(ax, subplots=EqSubplots.XZ)
        self.plasma_coil = plasma_coil
        if self.plasma_coil._j_tor is None:
            # No coils to plot
            pass
        else:
            contour = get_contours(
                self.plasma_coil._grid.x,
                self.plasma_coil._grid.z,
                self.plasma_coil._j_tor,
                J_TOR_MIN,
            )
            x, z = contour[0].T
            sq_x, sq_z = grid_2d_contour(x, z)

            nlevels = kwargs.pop("nlevels", PLOT_DEFAULTS["current"]["nlevels"])
            cmap = kwargs.pop("cmap", PLOT_DEFAULTS["current"]["cmap"])

            levels = np.linspace(J_TOR_MIN, np.amax(self.plasma_coil._j_tor), nlevels)
            self.ax.contourf(
                self.plasma_coil._grid.x,
                self.plasma_coil._grid.z,
                self.plasma_coil._j_tor,
                cmap=cmap,
                levels=levels,
                zorder=Zorder.PLASMACURRENT.value,
            )
            self.ax.plot(sq_x, sq_z, linewidth=1.5, color="k")


class EquilibriumPlotterMixin:
    """
    DRY plotting mixin class.
    """

    eq: Equilibrium | FixedPlasmaEquilibrium
    ax: Axes
    psi: float | npt.NDArray[np.float64]

    def plot_B_component(self, *, poloidal: bool = True, **kwargs):
        """
        Plots the poloidal or toroidal field onto the Axes.
        """
        nlevels = kwargs.pop("nlevels", PLOT_DEFAULTS["field"]["nlevels"])
        cmap = kwargs.pop("cmap", PLOT_DEFAULTS["field"]["cmap"])

        if not poloidal and type(self.eq).__name__ == "FixedPlasmaEquilibrium":
            raise NotImplementedError(
                "Toroidal field not available for FixedPlasmaEquilibrium"
            )
        B_comp = self.eq.Bt(self.eq.x) if not poloidal else self.eq.Bp()  # type: ignore[ty:missing-union-attribute]
        levels = np.linspace(1e-36, np.amax(B_comp), nlevels)
        c = self.ax.contourf(self.eq.x, self.eq.z, B_comp, levels=levels, cmap=cmap)
        cbar = plt.colorbar(c)
        cbar.set_label("$B_{p}$ [T]") if poloidal else cbar.set_label("$B_{t}$ [T]")

    def plot_psi(self, **kwargs):
        """
        Plot flux surfaces
        """
        nlevels = kwargs.pop("nlevels", PLOT_DEFAULTS["psi"]["nlevels"])
        cmap = kwargs.pop("cmap", PLOT_DEFAULTS["psi"]["cmap"])

        levels = np.linspace(np.amin(self.psi), np.amax(self.psi), nlevels)
        self.ax.contour(
            self.eq.x,
            self.eq.z,
            self.psi,
            levels=levels,
            cmap=cmap,
            zorder=Zorder.PSI.value,
            linewidths=kwargs.pop("linewidths", PLOT_DEFAULTS["contour"]["linewidths"]),
        )

    def plot_plasma_current(self, *, smooth: bool = True, **kwargs):
        """
        Plots flux surfaces inside plasma
        """
        if self.eq._jtor is None:
            return

        nlevels = kwargs.pop("nlevels", PLOT_DEFAULTS["current"]["nlevels"])
        cmap = kwargs.pop("cmap", PLOT_DEFAULTS["current"]["cmap"])

        levels = np.linspace(J_TOR_MIN, np.amax(self.eq._jtor), nlevels)
        cont = self.ax.contourf(
            self.eq.x,
            self.eq.z,
            self.eq._jtor,
            levels=levels,
            cmap=cmap,
            zorder=Zorder.PLASMACURRENT.value,
        )
        if smooth:
            try:
                smooth_contour_fill(self.ax, cont, self.eq.get_LCFS())
            except EquilibriaError:
                bluemira_warn("Unable to find lcfs")


class FixedPlasmaEquilibriumPlotter(EquilibriumPlotterMixin, Plotter):  # type: ignore[ty:incompatible-mutable-override]
    """
    Utility class for FixedPlasmaEquilibrium plotting
    """

    eq: FixedPlasmaEquilibrium  # type: ignore[ty:incompatible-mutable-override]

    def __init__(
        self,
        equilibrium: FixedPlasmaEquilibrium,
        ax=None,
        *,
        plasma=True,
        field: EqBPlotParam = EqBPlotParam.PSI,
    ):
        super().__init__(ax, subplots=EqSubplots.XZ)
        self.eq = equilibrium
        self.psi = self.eq.psi(self.eq.x, self.eq.z)

        if field not in EqBPlotParam.FIELD:
            self.plot_psi()
        elif field is EqBPlotParam.BP:
            self.plot_B_component()
        elif field is EqBPlotParam.BT:
            bluemira_warn(
                "Toroidal field plot not available for fixed plasma."
                "Plotting poloidal field."
            )
        if plasma:
            self.plot_plasma_current()
        self.plot_LCFS()

    def plot_LCFS(self):
        """
        Plot the last closed flux surface
        """
        try:
            lcfs = self.eq.get_LCFS()
        except (
            EquilibriaError
        ):  # TODO @geograham: - what is most appropriate error class?
            # 3797
            bluemira_warn("Unable to plot LCFS")
            return
        x, z = lcfs.xz
        self.ax.plot(
            x,
            z,
            color=PLOT_DEFAULTS["separatrix"]["color"],
            linewidth=PLOT_DEFAULTS["separatrix"]["linewidth"],
            zorder=Zorder.SEPARATRIX.value,
        )


class EquilibriumPlotter(EquilibriumPlotterMixin, Plotter):  # type: ignore[ty:incompatible-mutable-override]
    """
    Utility class for Equilibrium plotting
    """

    eq: Equilibrium  # type: ignore[ty:incompatible-mutable-override]

    def __init__(
        self,
        equilibrium: Equilibrium,
        ax: Axes | None = None,
        *,
        plasma=True,
        show_ox=True,
        field: EqBPlotParam = EqBPlotParam.PSI,
        nlevels: int = PLOT_DEFAULTS["psi"]["nlevels"],
        linewidths: float = PLOT_DEFAULTS["contour"]["linewidths"],
    ):
        super().__init__(ax, subplots=EqSubplots.XZ)
        self.eq = equilibrium

        # Do some housework
        self.psi = np.asarray(self.eq.psi())

        self.o_points, self.x_points = self.eq.get_OX_points(
            self.psi,
            force_update=True,
            o_point_fallback=OPointCalcOptions.GRID_CENTRE
            if self.eq._o_point_fallback is OPointCalcOptions.RAISE
            else self.eq._o_point_fallback,
        )

        if self.x_points:
            self.xp_psi = self.x_points[0][2]  # Psi at separatrix
        else:
            bluemira_warn(
                "No X-point found in plotted equilibrium. Cannot normalise psi."
            )
            self.xp_psi = np.amax(self.psi)

        if self.o_points:
            self.op_psi = self.o_points[0][2]  # Psi at O-point
        else:
            bluemira_warn(
                "No O-point found in plotted equilibrium. Cannot normalise psi."
            )
            self.op_psi = np.amin(self.psi)

        if field not in EqBPlotParam.FIELD:
            self.plot_psi(nlevels=nlevels, linewidth=linewidths)
        elif field is EqBPlotParam.BP:
            self.plot_B_component()
        elif field is EqBPlotParam.BT:
            self.plot_B_component(poloidal=False)

        if self.o_points and self.x_points:
            # Only plot if we can normalise psi
            self.plot_separatrix()
            self.plot_flux_surface(1.05, "pink")

        if show_ox:
            self.plot_X_points()
            self.plot_O_points()

        if plasma:
            self.plot_plasma_current()

    def plot_flux_surface(self, psi_norm, color="k"):
        """
        Plots a normalised flux surface relative to the separatrix with
        increasing values going outwards from plasma core.
        """
        psi = calc_psi(psi_norm, self.op_psi, self.xp_psi)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.ax.contour(
                self.eq.x,
                self.eq.z,
                self.psi,
                levels=np.asarray([psi]).ravel(),
                colors=color,
                zorder=Zorder.FLUXSURFACE.value,
                linewidths=PLOT_DEFAULTS["contour"]["linewidths"],
            )

    def plot_separatrix(self):
        """
        Plot the separatrix.
        """
        try:
            separatrix = self.eq.get_separatrix()
        except (
            EquilibriaError
        ):  # TODO @geograham: - what is most appropriate error class?
            # 3797
            bluemira_warn("Unable to plot separatrix")
            return

        coords = separatrix if isinstance(separatrix, list) else [separatrix]

        for coord in coords:
            x, z = coord.xz
            self.ax.plot(
                x,
                z,
                color=PLOT_DEFAULTS["separatrix"]["color"],
                linewidth=PLOT_DEFAULTS["separatrix"]["linewidth"],
                zorder=Zorder.SEPARATRIX.value,
            )

    def plot_X_points(self):  # noqa: N802
        """
        Plot X-points.
        """
        for p in self.x_points:
            if isinstance(p, Xpoint):
                self.ax.plot(
                    p.x,
                    p.z,
                    marker=PLOT_DEFAULTS["xpoint"]["marker"],
                    markersize=PLOT_DEFAULTS["xpoint"]["size"],
                    markeredgewidth=PLOT_DEFAULTS["xpoint"]["linewidth"],
                    color=PLOT_DEFAULTS["xpoint"]["color"],
                    zorder=Zorder.OXPOINT.value,
                )

    def plot_O_points(self):  # noqa: N802
        """
        Plot O-points.
        """
        for p in self.o_points:
            self.ax.plot(
                p.x,
                p.z,
                marker=PLOT_DEFAULTS["opoint"]["marker"],
                color=PLOT_DEFAULTS["opoint"]["color"],
                zorder=Zorder.OXPOINT.value,
            )

    def plot_plasma_coil(self):
        """
        Plot the plasma coil.
        """
        PlasmaCoilPlotter(self.eq.plasma, ax=self.ax)


class EquilibriumComparisonBasePlotter(Plotter):
    """
    Utility class for Equilibrium comparison plotting
    """

    cax: Axes
    cax1: Axes
    cax2: Axes

    def __init__(
        self,
        equilibrium: Equilibrium,
        reference_equilibrium: Equilibrium | FixedPlasmaEquilibrium,
        diag_ops: EqDiagnosticOptions,
        ax: list[Axes] | Axes | None = None,
    ):
        self.diag_ops = diag_ops
        self.eq = equilibrium
        self.reference = reference_equilibrium

        super().__init__(ax, subplots=self.diag_ops.split_psi_plots)  # type: ignore[ty:no-matching-overload]

        self.total_psi = self.eq.psi()
        eq = self.eq
        self.plasma_psi = eq.plasma.psi()
        self.coilset_psi = eq.coilset.psi(eq.x, eq.z)
        self.ref_total_psi = self.reference.psi()
        ref_eq = self.reference
        self.ref_plasma_psi = ref_eq.plasma.psi()
        if np.allclose(self.ref_total_psi, self.ref_plasma_psi):
            # Fill with zeros if there is no coilset
            self.ref_coilset_psi = 0.0 * self.reference.grid.x
        else:
            self.ref_coilset_psi = cast("Equilibrium", ref_eq).coilset.psi(
                ref_eq.x, ref_eq.z
            )

    def plot_reference_LCFS(self, ref_lcfs_label=None):
        """
        Plot the last closed flux surface for the reference equilibria
        """
        try:
            ref_lcfs = self.reference.get_LCFS()
        except (
            EquilibriaError
        ):  # TODO @geograham: - what is most appropriate error class?
            # 3797
            bluemira_warn("Unable to plot reference LCFS")
            return
        x, z = ref_lcfs.xz
        # If linewidth and reference lcfs colour are specified use these,
        # otherwise use defaults
        linewidth = (
            PLOT_DEFAULTS["separatrix"]["linewidth"]
            if self.diag_ops.linewidth is None
            else self.diag_ops.linewidth
        )
        reference_lcfs_colour = (
            "blue"
            if self.diag_ops.reference_lcfs_colour is None
            else self.diag_ops.reference_lcfs_colour
        )

        if self.diag_ops.split_psi_plots is EqSubplots.XZ_COMPONENT_PSI:
            ax = cast("list[Axes]", self.ax)
            for i in range(2):
                ax[i].plot(
                    x,
                    z,
                    color=reference_lcfs_colour,
                    linewidth=linewidth,
                    zorder=9,
                    linestyle="--",
                    label=ref_lcfs_label,
                )
        else:
            cast("Axes", self.ax).plot(
                x,
                z,
                color=reference_lcfs_colour,
                linewidth=linewidth,
                zorder=9,
                linestyle="--",
                label=ref_lcfs_label,
            )

    def plot_LCFS(self, lcfs_label=None):
        """
        Plot the last closed flux surface
        """
        try:
            lcfs = self.eq.get_LCFS()
        except (
            EquilibriaError
        ):  # TODO @geograham: - what is most appropriate error class?
            # 3797
            bluemira_warn("Unable to plot LCFS")
            return
        x, z = lcfs.xz
        # If linewidth and lcfs colour are specified use these,
        # otherwise use defaults
        linewidth = (
            PLOT_DEFAULTS["separatrix"]["linewidth"]
            if self.diag_ops.linewidth is None
            else self.diag_ops.linewidth
        )
        lcfs_colour = (
            PLOT_DEFAULTS["separatrix"]["color"]
            if self.diag_ops.lcfs_colour is None
            else self.diag_ops.lcfs_colour
        )

        if self.diag_ops.split_psi_plots is EqSubplots.XZ_COMPONENT_PSI:
            ax = cast("list[Axes]", self.ax)
            for i in range(2):
                ax[i].plot(
                    x,
                    z,
                    color=lcfs_colour,
                    linewidth=linewidth,
                    zorder=9,
                    label=lcfs_label,
                )
        else:
            cast("Axes", self.ax).plot(
                x, z, color=lcfs_colour, linewidth=linewidth, zorder=9, label=lcfs_label
            )

    def plot_psi_coilset(self, grid: Grid | None = None, **kwargs):
        """
        Plot flux surfaces - coilset contribution
        """
        nlevels = kwargs.pop("nlevels", PLOT_DEFAULTS["psi"]["nlevels"])
        cmap = kwargs.pop("cmap", PLOT_DEFAULTS["psi"]["cmap"])

        if self.coilset_psi is not None:
            levels = np.linspace(
                np.amin(self.coilset_psi), np.amax(self.coilset_psi), nlevels
            )

        if grid is None:
            x, z = self.eq.x, self.eq.z
        else:
            x, z = grid.x, grid.z

        if self.diag_ops.psi_diff is PsiPlotType.PSI_REL_DIFF:
            vmin = 0
            vmax = 1
        else:
            vmin = np.amin(self.coilset_psi)
            vmax = np.amax(self.coilset_psi)

        title_type = "Difference "
        cbar_label = "[V.s/rad]"
        if self.diag_ops.psi_diff is PsiPlotType.PSI_REL_DIFF:
            title_type = "Relative difference "
            cbar_label = " "
        if self.diag_ops.psi_diff is PsiPlotType.PSI_ABS_DIFF:
            title_type = "Absolute difference "
            cbar_label = "[V.s/rad]"

        ax = cast("list[Axes]", self.ax)
        if self.diag_ops.psi_diff in PsiPlotType.DIFF:
            if self.coilset_psi is None:
                bluemira_warn(
                    "Coilset_psi all 0s. Will only plot input and reference LCFS"
                )
            else:
                im = ax[0].contourf(
                    x,
                    z,
                    self.coilset_psi,
                    levels=levels,
                    cmap=cmap,
                    zorder=8,
                    vmin=vmin,
                    vmax=vmax,
                )
                cbar = plt.colorbar(
                    mappable=im, cax=self.cax1, ticks=np.linspace(vmin, vmax, 10)
                )
                cbar.set_label(cbar_label)
                plt.suptitle(
                    title_type + "in psi between reference equilibrium"
                    " and input equilibrium, \n split by contribution from"
                    " coilset and plasma"
                )
                plt.tight_layout()

        else:
            ax[0].contour(x, z, self.coilset_psi, levels=levels, cmap=cmap, zorder=8)
            plt.suptitle(
                "Psi split by contribution from coilset and plasma for current"
                " equilibrium"
            )
        # Plot current and reference lcfs
        self.plot_LCFS()
        self.plot_reference_LCFS()

    def plot_psi_plasma(self, grid: Grid | None = None, **kwargs):
        """
        Plot flux surfaces - plasma contribution
        """
        nlevels = kwargs.pop("nlevels", PLOT_DEFAULTS["psi"]["nlevels"])
        cmap = kwargs.pop("cmap", PLOT_DEFAULTS["psi"]["cmap"])

        if self.plasma_psi is not None:
            levels = np.linspace(
                np.amin(self.plasma_psi), np.amax(self.plasma_psi), nlevels
            )

        if grid is None:
            x, z = self.eq.x, self.eq.z
        else:
            x, z = grid.x, grid.z

        if self.diag_ops.psi_diff is PsiPlotType.PSI_REL_DIFF:
            vmin = 0
            vmax = 1
        else:
            vmin = np.amin(self.plasma_psi)
            vmax = np.amax(self.plasma_psi)

        ax = cast("list[Axes]", self.ax)
        if self.diag_ops.psi_diff in PsiPlotType.DIFF:
            if self.plasma_psi is None:
                bluemira_warn(
                    "Plasma_psi all 0s. Will only plot input and reference LCFS"
                )
            else:
                im = ax[1].contourf(
                    x,
                    z,
                    self.plasma_psi,
                    levels=levels,
                    cmap=cmap,
                    zorder=8,
                    vmin=vmin,
                    vmax=vmax,
                )
                plt.colorbar(
                    mappable=im, cax=self.cax2, ticks=np.linspace(vmin, vmax, 10)
                )
                plt.tight_layout()

        else:
            ax[1].contour(x, z, self.plasma_psi, levels=levels, cmap=cmap, zorder=8)
        # Plot current and reference lcfs
        self.plot_LCFS(lcfs_label=f"{self.eq.label} LCFS")
        self.plot_reference_LCFS(ref_lcfs_label=f"Reference {self.reference.label} LCFS")

    def plot_psi(self, grid: Grid | None = None, **kwargs):
        """
        Plot flux surfaces
        """
        nlevels = kwargs.pop("nlevels", PLOT_DEFAULTS["psi"]["nlevels"])
        cmap = kwargs.pop("cmap", PLOT_DEFAULTS["psi"]["cmap"])

        if self.total_psi is not None:
            levels = np.linspace(
                np.amin(self.total_psi), np.amax(self.total_psi), nlevels
            )

        if grid is None:
            x, z = self.eq.x, self.eq.z
        else:
            x, z = grid.x, grid.z

        if self.diag_ops.psi_diff is PsiPlotType.PSI_REL_DIFF:
            vmin = 0
            vmax = 1
        else:
            vmin = np.amin(self.total_psi)
            vmax = np.amax(self.total_psi)

        title_type = "Difference "
        if self.diag_ops.psi_diff is PsiPlotType.PSI_REL_DIFF:
            title_type = "Relative difference "
        if self.diag_ops.psi_diff is PsiPlotType.PSI_ABS_DIFF:
            title_type = "Absolute difference "

        ax = cast("Axes", self.ax)

        if self.diag_ops.psi_diff in PsiPlotType.DIFF:
            if self.total_psi is None:
                bluemira_warn(
                    "Total_psi all 0s. Will only plot input and reference LCFS"
                )
            else:
                im = ax.contourf(
                    x,
                    z,
                    self.total_psi,
                    levels=levels,
                    cmap=cmap,
                    zorder=8,
                    vmin=vmin,
                    vmax=vmax,
                )
                plt.colorbar(
                    mappable=im, cax=self.cax, ticks=np.linspace(vmin, vmax, 10)
                )
                plt.suptitle(
                    title_type + "in total psi between reference equilibrium and"
                    " input equilibrium"
                )
                plt.tight_layout()

        else:
            ax.contour(x, z, self.total_psi, levels=levels, cmap=cmap, zorder=8)
            plt.title("Total psi for input equilibrium")
        # Plot input and reference lcfs
        self.plot_LCFS(lcfs_label=f"{self.eq.label} LCFS")
        self.plot_reference_LCFS(ref_lcfs_label=f"Reference {self.reference.label} LCFS")


class EquilibriumComparisonPlotter(EquilibriumComparisonBasePlotter):
    """
    Utility class for Equilibrium plotting and comparing to a reference equilibrium

    Notes
    -----
    If diag_ops.psi_diff is True then plot the relative difference between the current
    plasma psi and the reference plasma psi, as calculated by:
    .. math::
        plasma_psi_diff = |reference_plasma_psi - current_plasma_psi| /
                                max(|reference_plasma_psi - current_plasma_psi|)
    """

    def __init__(
        self,
        equilibrium: Equilibrium,
        reference_equilibrium: Equilibrium,
        diag_ops: EqDiagnosticOptions,
        ax: list[Axes] | Axes | None = None,
    ):
        super().__init__(
            equilibrium=equilibrium,
            reference_equilibrium=reference_equilibrium,
            diag_ops=diag_ops,
            ax=ax,
        )

        if np.shape(self.eq.grid.x) != np.shape(self.reference.grid.x):
            bluemira_warn("Reference psi must have same grid size as input equilibria.")

        if np.min(self.eq.grid.x) != np.min(self.reference.grid.x):
            bluemira_warn(
                "The minimum value of x is not the same for the reference equilibrium"
                " and the input equilibrium."
            )

        if np.min(self.eq.grid.z) != np.min(self.reference.grid.z):
            bluemira_warn(
                "The minimum value of z is not the same for the reference equilibrium"
                " and the input equilibrium."
            )

        if np.max(self.eq.grid.x) != np.max(self.reference.grid.x):
            bluemira_warn(
                "The maximum value of x is not the same for the reference equilibrium"
                " and the input equilibrium."
            )

        if np.max(self.eq.grid.z) != np.max(self.reference.grid.z):
            bluemira_warn(
                "The maximum value of z is not the same for the reference equilibrium"
                " and the input equilibrium."
            )

        if self.diag_ops.psi_diff in PsiPlotType.DIFF:
            self._calculate_psi()

        self.i = 0

    def _calculate_psi(self):
        eq = self.eq
        diff_coilset_psi = self.ref_coilset_psi - eq.coilset.psi(eq.x, eq.z)
        # if all zeros
        if not np.all(diff_coilset_psi):
            self.coilset_psi = None
        elif self.diag_ops.psi_diff is PsiPlotType.PSI_ABS_DIFF:
            self.coilset_psi = np.abs(diff_coilset_psi)
        elif self.diag_ops.psi_diff is PsiPlotType.PSI_REL_DIFF:
            self.coilset_psi = np.abs(diff_coilset_psi) / np.max(
                np.abs(diff_coilset_psi)
            )
        else:
            self.coilset_psi = diff_coilset_psi

        diff_plasma_psi = self.ref_plasma_psi - self.eq.plasma.psi()
        # if all zeros
        if not np.all(diff_plasma_psi):
            self.plasma_psi = None
        elif self.diag_ops.psi_diff is PsiPlotType.PSI_ABS_DIFF:
            self.plasma_psi = np.abs(diff_plasma_psi)
        elif self.diag_ops.psi_diff is PsiPlotType.PSI_REL_DIFF:
            self.plasma_psi = np.abs(diff_plasma_psi) / np.max(np.abs(diff_plasma_psi))
        else:
            self.plasma_psi = diff_plasma_psi

        diff_total_psi = self.ref_total_psi - self.eq.psi()
        # if all zeros
        if not np.all(diff_total_psi):
            self.total_psi = None
        elif self.diag_ops.psi_diff is PsiPlotType.PSI_ABS_DIFF:
            self.total_psi = np.abs(diff_total_psi)
        elif self.diag_ops.psi_diff is PsiPlotType.PSI_REL_DIFF:
            self.total_psi = np.abs(diff_total_psi) / np.max(np.abs(diff_total_psi))
        else:
            self.total_psi = diff_total_psi

    def _clean_plots(self):
        ax = cast("list[Axes]", self.ax)
        if self.i == 0 and (self.diag_ops.psi_diff in PsiPlotType.DIFF):
            if self.diag_ops.split_psi_plots is EqSubplots.XZ_COMPONENT_PSI:
                self.cax1 = make_axes_locatable(ax[0]).append_axes(
                    "right", size="5%", pad="2%"
                )
                self.cax2 = make_axes_locatable(ax[1]).append_axes(
                    "right", size="5%", pad="2%"
                )
            else:
                self.cax = make_axes_locatable(ax).append_axes(
                    "right", size="5%", pad="2%"
                )
        else:
            if self.diag_ops.psi_diff in PsiPlotType.DIFF:
                if self.diag_ops.split_psi_plots is EqSubplots.XZ_COMPONENT_PSI:
                    self.cax1.clear()
                    self.cax2.clear()

                else:
                    self.cax.clear()

            if self.diag_ops.split_psi_plots is EqSubplots.XZ_COMPONENT_PSI:
                for _ax in ax:
                    _ax.clear()
                    if legend := _ax.get_legend():
                        legend.remove()
            else:
                self.ax.clear()
                if legend := cast("Axes", self.ax).get_legend():
                    legend.remove()

    def update_plot(self):
        self._calculate_psi()
        self._clean_plots()

        # update the plot
        if self.diag_ops.split_psi_plots is EqSubplots.XZ_COMPONENT_PSI:
            ax = cast("list[Axes]", self.ax)
            self.plot_psi_coilset()
            self.plot_psi_plasma()
            legend = ax[0].legend()
            legend.set_zorder(10)
            legend = ax[1].legend()
            legend.set_zorder(10)
            set_ax_for_psi_components(self.ax)
        else:
            ax = cast("Axes", self.ax)
            self.plot_psi()
            legend = ax.legend()
            legend.set_zorder(10)
            ax.set_xlabel("$x$ [m]")
            ax.set_ylabel("$z$ [m]")
            ax.set_aspect("equal")

        plt.pause(PLT_PAUSE)

        save_figure(
            fig=self.f,
            name=f"{self.diag_ops.plot_name}{self.i}",
            save=self.diag_ops.save,
            folder=self.diag_ops.folder,
            dpi=DPI_GIF,
        )
        self.i += 1


class EquilibriumComparisonPostOptPlotter(EquilibriumComparisonBasePlotter):
    """
    Class for comparing equilibria during post opt. analysis.
    Allows for different equilibrium types, grid sizes, etc.,
    to be compared to each other.
    """

    def __init__(
        self,
        equilibrium: Equilibrium,
        reference_equilibrium: Equilibrium | FixedPlasmaEquilibrium,
        diag_ops: EqDiagnosticOptions,
        ax: list[Axes] | None = None,
    ):
        super().__init__(
            equilibrium=equilibrium,
            reference_equilibrium=reference_equilibrium,
            diag_ops=diag_ops,
            ax=ax,
        )

        # Interpolation:
        if (
            (self.reference.grid.x_size != self.eq.grid.x_size)
            or (self.reference.grid.z_size != self.eq.grid.z_size)
            or (self.reference.grid.dx != self.eq.grid.dx)
            or (self.reference.grid.dz != self.eq.grid.dz)
        ):
            self.grid = self._make_comparison_grid()
            self._interpolate_psi_for_comparison()
        else:
            self.grid = self.reference.grid
        self.mask = self._make_lcfs_mask(self.diag_ops.plot_mask)
        if self.diag_ops.psi_diff in PsiPlotType.DIFF:
            self._calculate_psi_diff()
            if self.diag_ops.split_psi_plots is EqSubplots.XZ_COMPONENT_PSI:
                ax = cast("list[Axes]", self.ax)
                self.cax1 = make_axes_locatable(ax[0]).append_axes(
                    "right", size="5%", pad="2%"
                )
                self.cax2 = make_axes_locatable(ax[1]).append_axes(
                    "right", size="5%", pad="2%"
                )
            else:
                self.cax = make_axes_locatable(self.ax).append_axes(
                    "right", size="5%", pad="2%"
                )

    def _make_comparison_grid(self):
        """
        If the grids are different, make a new one to interpolate over.

        Returns
        -------
        :
            new Grid
        """
        ref_grid, input_grid = self.reference.grid, self.eq.grid
        no_overlap_check = (
            (ref_grid.x_max <= input_grid.x_min)
            or (input_grid.x_max <= ref_grid.x_min)
            or (ref_grid.z_max <= input_grid.z_min)
            or (input_grid.z_max <= ref_grid.z_min)
        )
        if no_overlap_check and self.diag_ops.interpolation_grid is InterpGrid.OVERLAP:
            bluemira_warn(
                "Input and reference equilibrium grids have no overlap. "
                "Using new grid size large enouth to cointain both old grid ranges. "
                "Setting diag_ops.interpolation_grid to BOTH."
            )
            self.diag_ops.interpolation_grid = InterpGrid.BOTH

        if self.diag_ops.interpolation_grid is InterpGrid.OVERLAP:
            x_min = np.max([ref_grid.x_min, input_grid.x_min])
            x_max = np.min([ref_grid.x_max, input_grid.x_max])
            z_min = np.max([ref_grid.z_min, input_grid.z_min])
            z_max = np.min([ref_grid.z_max, input_grid.z_max])
            nx = np.max([ref_grid.nx, input_grid.nx])
            nz = np.max([ref_grid.nz, input_grid.nz])
        else:
            x_min = np.min([ref_grid.x_min, input_grid.x_min])
            x_max = np.max([ref_grid.x_max, input_grid.x_max])
            z_min = np.min([ref_grid.z_min, input_grid.z_min])
            z_max = np.max([ref_grid.z_max, input_grid.z_max])
            nx = np.max([ref_grid.nx, input_grid.nx])
            nz = np.max([ref_grid.nz, input_grid.nz])
        return Grid(x_min, x_max, z_min, z_max, nx, nz)

    def _interpolate_psi_for_comparison(self):
        """Interpolate all psi components over new grid."""
        self.ref_coilset_psi = interpolate_psi(
            self.ref_coilset_psi, self.reference.grid, self.grid
        )
        self.ref_plasma_psi = interpolate_psi(
            self.ref_plasma_psi, self.reference.grid, self.grid
        )
        self.ref_total_psi = interpolate_psi(
            self.ref_total_psi, self.reference.grid, self.grid
        )
        self.coilset_psi = interpolate_psi(self.coilset_psi, self.eq.grid, self.grid)
        self.plasma_psi = interpolate_psi(self.plasma_psi, self.eq.grid, self.grid)
        self.total_psi = interpolate_psi(self.total_psi, self.eq.grid, self.grid)

    def _make_lcfs_mask(self, mask_type):
        """
        Make a LCFS shaped mask to use with equilibria comparisons.

        Returns
        -------
        mask:
            A mask array to be used in plotting. 1 inside the LCFS, 0 outside.

        """
        mask_matx = np.zeros_like(self.grid.x)
        try:
            ref_lcfs = self.reference.get_LCFS()
        except (
            EquilibriaError
        ):  # TODO @geograham: - what is most appropriate error class?
            # 3797
            bluemira_warn("Unable to find reference LCFS")
            return None
        try:
            input_lcfs = self.eq.get_LCFS()
        except (
            EquilibriaError
        ):  # TODO @geograham: - what is most appropriate error class?
            # 3797
            bluemira_warn("Unable to find input equilibrium LCFS")
            return None
        # if mask_type is exactly one of these options
        if mask_type in (EqPlotMask.INSIDE_REF_LCFS | EqPlotMask.OUTSIDE_REF_LCFS):
            return _in_plasma(
                self.grid.x, self.grid.z, mask_matx, ref_lcfs.xz.T, include_edges=False
            )

        if mask_type in (EqPlotMask.INSIDE_CHOSEN_LCFS | EqPlotMask.OUTSIDE_CHOSEN_LCFS):
            return _in_plasma(
                self.grid.x, self.grid.z, mask_matx, input_lcfs.xz.T, include_edges=False
            )

        # if mask_type is a combo
        if mask_type in {
            EqPlotMask.OUTSIDE_REF_LCFS | EqPlotMask.OUTSIDE_CHOSEN_LCFS,
            EqPlotMask.INSIDE_REF_LCFS | EqPlotMask.INSIDE_CHOSEN_LCFS,
        }:
            ref_mask = _in_plasma(
                self.grid.x, self.grid.z, mask_matx, ref_lcfs.xz.T, include_edges=False
            )
            input_mask = _in_plasma(
                self.grid.x, self.grid.z, mask_matx, input_lcfs.xz.T, include_edges=False
            )
            # Note use 'or' as we want any area in ref or input LCFS.
            return np.multiply(np.logical_or(ref_mask, input_mask), 1)

        if mask_type is EqPlotMask.NONE:
            return np.ones_like(mask_matx)

        raise NotImplementedError("Chosen mask combination is not implemented.")

    def apply_mask(self, mask_type):
        """Apply mask to psi."""
        if mask_type & (
            EqPlotMask.OUTSIDE_CHOSEN_LCFS
            | EqPlotMask.OUTSIDE_REF_LCFS
            | EqPlotMask.DIV_AREA
            | EqPlotMask.POLYGON
        ):
            self.coilset_psi *= self.mask
            self.plasma_psi *= self.mask
            self.total_psi *= self.mask
        elif mask_type & (EqPlotMask.INSIDE_CHOSEN_LCFS | EqPlotMask.INSIDE_REF_LCFS):
            self.coilset_psi *= abs(self.mask - 1)
            self.plasma_psi *= abs(self.mask - 1)
            self.total_psi *= abs(self.mask - 1)

    def _calculate_psi_diff(self):
        """
        Find the difference between the reference and input equilibrium psi values.
        """
        diff_coilset_psi = np.asarray(self.ref_coilset_psi) - np.asarray(
            self.coilset_psi
        )
        # if all zeros
        if not np.all(diff_coilset_psi):
            self.coilset_psi = None
        elif self.diag_ops.psi_diff is PsiPlotType.PSI_ABS_DIFF:
            self.coilset_psi = np.abs(diff_coilset_psi)
        elif self.diag_ops.psi_diff is PsiPlotType.PSI_REL_DIFF:
            self.coilset_psi = np.abs(diff_coilset_psi) / np.max(
                np.abs(diff_coilset_psi)
            )
        else:
            self.coilset_psi = diff_coilset_psi

        diff_plasma_psi = self.ref_plasma_psi - self.plasma_psi  # type: ignore[ty:unsupported-operator]
        # if all zeros
        if not np.all(diff_plasma_psi):
            self.plasma_psi = None
        elif self.diag_ops.psi_diff is PsiPlotType.PSI_ABS_DIFF:
            self.plasma_psi = np.abs(diff_plasma_psi)
        elif self.diag_ops.psi_diff is PsiPlotType.PSI_REL_DIFF:
            self.plasma_psi = np.abs(diff_plasma_psi) / np.max(np.abs(diff_plasma_psi))
        else:
            self.plasma_psi = diff_plasma_psi

        diff_total_psi = np.asarray(self.ref_total_psi) - np.asarray(self.total_psi)
        # if all zeros
        if not np.all(diff_total_psi):
            self.total_psi = None
        elif self.diag_ops.psi_diff is PsiPlotType.PSI_ABS_DIFF:
            self.total_psi = np.abs(diff_total_psi)
        elif self.diag_ops.psi_diff is PsiPlotType.PSI_REL_DIFF:
            self.total_psi = np.abs(diff_total_psi) / np.max(np.abs(diff_total_psi))
        else:
            self.total_psi = diff_total_psi

    def plot_compare_psi(self):
        """Plot flux differences"""
        # Apply mask
        if not self.diag_ops.plot_mask & (
            EqPlotMask.INSIDE_REF_LCFS
            | EqPlotMask.OUTSIDE_REF_LCFS
            | EqPlotMask.INSIDE_CHOSEN_LCFS
            | EqPlotMask.OUTSIDE_CHOSEN_LCFS
            | EqPlotMask.NONE
        ):
            raise NotImplementedError(
                "Chosen mask is not yet available please choose a LCFS mask type."
            )
        self.apply_mask(self.diag_ops.plot_mask)

        if self.diag_ops.split_psi_plots is EqSubplots.XZ_COMPONENT_PSI:
            ax = cast("list[Axes]", self.ax)
            self.plot_psi_coilset(self.grid)
            self.plot_psi_plasma(self.grid)
            legend = ax[0].legend()
            legend.set_zorder(10)
            legend = ax[1].legend()
            legend.set_zorder(10)
            set_ax_for_psi_components(self.ax)
            if self.diag_ops.interpolation_grid is InterpGrid.BOTH:
                for a in ax:
                    self.reference.grid.plot(
                        ax=a, plot_type=GridPlotType.EDGE, zorder=Zorder.CONSTRAINT.value
                    )
                    self.eq.grid.plot(
                        ax=a, plot_type=GridPlotType.EDGE, zorder=Zorder.CONSTRAINT.value
                    )
        else:
            ax = cast("Axes", self.ax)
            self.plot_psi(self.grid)
            legend = ax.legend()
            legend.set_zorder(10)
            ax.set_xlabel("$x$ [m]")
            ax.set_ylabel("$z$ [m]")
            ax.set_aspect("equal")
            if self.diag_ops.interpolation_grid is InterpGrid.BOTH:
                self.reference.grid.plot(
                    ax=ax, plot_type=GridPlotType.EDGE, zorder=Zorder.CONSTRAINT.value
                )
                self.eq.grid.plot(
                    ax=ax, plot_type=GridPlotType.EDGE, zorder=Zorder.CONSTRAINT.value
                )


class BreakdownPlotter(Plotter):
    """
    Utility class for Breakdown plotting
    """

    ax: Axes  # type: ignore[ty:incompatible-mutable-override]

    def __init__(
        self,
        breakdown: Breakdown,
        ax: Axes | None = None,
        *,
        Bp: bool = False,
        B_breakdown: float = 0.003,
    ):
        super().__init__(ax, subplots=EqSubplots.XZ)

        self.bd = breakdown

        self.psi = self.bd.psi()
        self.psi_bd = self.bd.breakdown_psi
        self.Bp = self.bd.Bp(self.bd.x, self.bd.z)

        self.plot_contour()
        self.plot_zone(B_breakdown)
        if Bp:
            self.plot_Bp()

    def plot_contour(self):
        """
        Plot flux surfaces.
        """
        levels = np.linspace(self.psi_bd - 0.1, self.psi_bd, 3)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.ax.contour(
                self.bd.x,
                self.bd.z,
                self.psi,
                levels=levels,
                colors="r",
                linewidths=PLOT_DEFAULTS["contour"]["linewidths"],
            )

    def plot_Bp(self, **kwargs):
        """
        Plots the poloidal field onto the Axes.
        """
        nlevels = kwargs.pop("nlevels", PLOT_DEFAULTS["field"]["nlevels"])
        cmap = kwargs.pop("cmap", PLOT_DEFAULTS["field"]["cmap"])
        levels = np.linspace(1e-36, np.amax(self.Bp), nlevels)
        c = self.ax.contourf(self.bd.x, self.bd.z, self.Bp, levels=levels, cmap=cmap)
        cbar = plt.colorbar(c)
        cbar.set_label("$B_{p}$ [T]")

    def plot_zone(self, field):
        """
        Plot the low field zones with a dashed line.
        """
        colors = ["b"]
        self.ax.contour(
            self.bd.x,
            self.bd.z,
            self.Bp,
            levels=[field],
            colors=colors,
            linestyles="dashed",
            linewidths=PLOT_DEFAULTS["contour"]["linewidths"],
        )

        if self.psi_bd is not None:
            self.ax.set_title("$\\psi_{b}$ = " + f"{2 * np.pi * self.psi_bd:.2f} V.s")


class XZLPlotter(Plotter):
    """
    Utility class for plotting L constraints
    """

    ax: Axes  # type: ignore[ty:incompatible-mutable-override]

    def __init__(self, xzl_mapper, ax: Axes | None = None):
        super().__init__(ax, subplots=EqSubplots.XZ)

        self.xzl = xzl_mapper

        for coords in self.xzl.excl_zones:
            plot_coordinates(
                coords, self.ax, fill=True, alpha=0.2, facecolor="r", edgecolor="r"
            )

        for coords in self.xzl.excl_loops:
            plot_coordinates(
                coords,
                self.ax,
                fill=False,
                edgecolor="r",
                zorder=Zorder.POSITION_1D.value,
                linestyle="--",
            )

        for coords in self.xzl.incl_loops:
            plot_coordinates(
                coords,
                self.ax,
                fill=False,
                edgecolor="k",
                zorder=Zorder.POSITION_1D.value,
                linestyle="--",
            )


class RegionPlotter(Plotter):
    """
    Utility class for plotting 2-D L constraints
    """

    ax: Axes  # type: ignore[ty:incompatible-mutable-override]

    def __init__(self, region_mapper, ax: Axes | None = None):
        super().__init__(ax, subplots=EqSubplots.XZ)
        self.rmp = region_mapper

        for intpltr in self.rmp.regions.values():
            plot_coordinates(
                intpltr.coords,
                self.ax,
                fill=True,
                alpha=0.2,
                zorder=Zorder.POSITION_2D.value,
                facecolor="g",
                edgecolor="g",
            )


class CorePlotter(Plotter):
    """
    Utility class for plotting equilibrium normalised radius characteristic
    profiles.
    """

    ax: list[Axes]  # type: ignore[ty:incompatible-mutable-override]

    def __init__(self, results: CoreResults, ax=None, eq_name: str | None = None):
        num_plots = len(results.__dict__)
        r, c = int((num_plots - 1) / 2) + 1, 2
        super().__init__(ax, subplots=EqSubplots.VS_PSI_NORM_STACK, nrows=r, ncols=c)
        self.plot_core(results, eq_name)
        for a in self.ax[num_plots:]:
            a.axis("off")

    def plot_core(self, results: CoreResults, eq_name: str | None = None):
        if eq_name is None:
            ccycle = cycle(plt.rcParams["axes.prop_cycle"].by_key()["color"])
            for i, (k, v) in enumerate(results.to_dict(latex_unit=True).items()):
                color = next(ccycle)
                self.ax[i].plot(np.asarray(results.psi_n), v, label=f"{k}", color=color)
                self.ax[i].legend()
        else:
            for i, (k, v) in enumerate(results.to_dict(latex_unit=True).items()):
                self.ax[i].plot(np.asarray(results.psi_n), v, label=eq_name)
                self.ax[i].set_ylabel(k)
            self.ax[0].legend()


class CorePlotter2(Plotter):
    """
    Utility class for plotting plasma equilibrium cross-core profiles.
    """

    ax: list[Axes]  # type: ignore[ty:incompatible-mutable-override]

    def __init__(self, eq: Equilibrium, ax=None, n: int = 50):
        super().__init__(ax, subplots=EqSubplots.VS_X, nrows=3, ncols=1)
        self.plot_core2(eq, n)

    def plot_core2(self, eq: Equilibrium, n: int = 50):
        """
        Plot the plasma equilibrium cross-core profiles.
        """
        jfunc = RectBivariateSpline(eq.x[:, 0], eq.z[0, :], eq._jtor)
        p = eq.pressure_map()
        pfunc = RectBivariateSpline(eq.x[:, 0], eq.z[0, :], p)
        o_points, _ = eq.get_OX_points()
        xmag, zmag = o_points[0].x, o_points[0].z
        _psia, psib = eq.get_OX_psis()
        xx = np.linspace(eq.grid.x_min, eq.grid.x_max, n)
        zz = np.linspace(zmag, zmag, n)
        psi = eq.psi(xx, zz) * 2 * np.pi
        ccycle = cycle(plt.rcParams["axes.prop_cycle"].by_key()["color"])
        self.ax[0].plot(xx, pfunc(xx, zz, grid=False), color=next(ccycle))
        self.ax[0].annotate("$p$", xy=(0.05, 0.8), xycoords="axes fraction")
        self.ax[0].set_ylabel("[Pa]")
        self.ax[1].plot(xx, jfunc(xx, zz, grid=False), color=next(ccycle))
        self.ax[1].set_ylabel("[A/m^2]")
        self.ax[1].annotate("$J_{\\phi}$", xy=(0.05, 0.8), xycoords="axes fraction")
        self.ax[2].plot(xx, psi, color=next(ccycle))
        self.ax[2].set_ylabel("[V.s]")
        self.ax[2].annotate("$\\psi$", xy=(0.05, 0.8), xycoords="axes fraction")
        self.ax[2].axhline(
            psib * 2 * np.pi, color="r", linestyle="--", label="Boundary $\\psi$"
        )
        for ax in self.ax:
            ax.axvline(xmag, color="r", label="magnetic axis")
        self.ax[2].legend(loc="best")


class ProfilePlotter(Plotter):
    """
    Utility class for plotting profile objects
    """

    ax: Axes  # type: ignore[ty:incompatible-mutable-override]

    def __init__(self, profiles: Profile, ax=None):
        super().__init__(ax, subplots=EqSubplots.VS_PSI_NORM)
        self.prof = profiles
        self.plot_profiles()

    def plot_profiles(self, n: int = 50):
        """
        Plot the plasma profiles.

        Parameters
        ----------
        n:
            the amount of discretisation in the profiles
        """
        x = np.linspace(0, 1, n)
        if hasattr(self.prof, "shape") and callable(self.prof.shape):
            self.ax.plot(
                x, cast("BetaIpProfile", self.prof).shape(x), label="shape function"
            )
        self.ax.plot(
            x, self.prof.fRBpol(x) / np.max(self.prof.fRBpol(x)), label="fRBpol"
        )
        self.ax.plot(
            x,
            self.prof.ffprime(x) / np.max(np.abs(self.prof.ffprime(x))),
            label="FFprime",
        )
        self.ax.plot(
            x, self.prof.pprime(x) / np.max(np.abs(self.prof.pprime(x))), label="pprime"
        )
        self.ax.plot(
            x,
            self.prof.pressure(x) / np.max(np.abs(self.prof.pressure(x))),
            label="pressure",
        )
        self.ax.legend()
