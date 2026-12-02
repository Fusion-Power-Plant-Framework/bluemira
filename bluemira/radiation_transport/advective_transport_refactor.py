# SPDX-FileCopyrightText: 2021-present M. Coleman, J. Cook, F. Franza
# SPDX-FileCopyrightText: 2021-present I.A. Maione, S. McIntosh
# SPDX-FileCopyrightText: 2021-present J. Morris, D. Short
#
# SPDX-License-Identifier: LGPL-2.1-or-later

"""
A simplified 2-D solver for calculating charged particle heat loads.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    from matplotlib.axes import Axes

    from bluemira.equilibria.equilibrium import Equilibrium
    from bluemira.equilibria.flux_surfaces import PartialOpenFluxSurface
    from bluemira.geometry.coordinates import Coordinates

__all__ = ["ChargedParticleSolver", "ChargedParticleSolverParams"]


@dataclass
class ChargedParticleSolverParams:
    """Parameters for use with :class:`~ChargedParticleSolver`."""

    P_sep_particle: float = 150
    """Separatrix power [MW]."""

    f_p_sol_near: float = 0.5
    """Near scrape-off layer power rate [dimensionless]."""

    fw_lambda_q_near_omp: float = 0.003
    """Lambda q near SOL at the outboard [m]."""

    fw_lambda_q_far_omp: float = 0.05
    """Lambda q far SOL at the outboard [m]."""

    fw_lambda_q_near_imp: float = 0.003
    """Lambda q near SOL at the inboard [m]."""

    fw_lambda_q_far_imp: float = 0.05
    """Lambda q far SOL at the inboard [m]."""

    f_lfs_lower_target: float = 0.9
    """Fraction of SOL power deposited on the LFS lower target [dimensionless]."""

    f_hfs_lower_target: float = 0.1
    """Fraction of SOL power deposited on the HFS lower target [dimensionless]."""

    f_lfs_upper_target: float = 0
    """
    Fraction of SOL power deposited on the LFS upper target (DN only)
    [dimensionless].
    """

    f_hfs_upper_target: float = 0
    """
    Fraction of SOL power deposited on the HFS upper target (DN only)
    [dimensionless].
    """


class ChargedParticleSolver:
    """
    A simplified charged particle transport model along open field lines.

    Parameters
    ----------
    config: Dict[str, float]
        The parameters for running the transport model. See
        :py:class:`~bluemira.radiation_transport.advective_transport.ChargedParticleSolverParams`
        for available parameters and their defaults.
    equilibrium: Equilibrium
        The equilibrium defining flux surfaces.
    dx_mp: float (optional)
        The midplane spatial resolution between flux surfaces [m]
        (default: 0.001).
    """

    first_wall: Coordinates
    flux_surfaces_ob_down: list[PartialOpenFluxSurface] | None
    flux_surfaces_ob_up: list[PartialOpenFluxSurface] | None
    flux_surfaces_ib_down: list[PartialOpenFluxSurface] | None
    flux_surfaces_ib_up: list[PartialOpenFluxSurface] | None
    x_sep_omp: float
    x_sep_imp: float
    result: tuple[np.ndarray, ...]

    def __init__(
        self,
        config: ChargedParticleSolverParams | dict[str, float],
        equilibrium: Equilibrium,
        dx_mp: float = 0.001,
        psi_n_tol: float = 1e-6,
    ):
        pass

    @property
    def flux_surfaces(self) -> list[PartialOpenFluxSurface]:
        """
        All flux surfaces in the ChargedParticleSolver.

        Returns
        -------
        flux_surfaces:
            The list of partially open flux surfaces.
        """
        raise NotImplementedError

    def analyse(self, first_wall: Coordinates):
        """
        Perform the calculation to obtain charged particle heat fluxes on the
        the specified first_wall

        Parameters
        ----------
        first_wall: Coordinates
            The closed first wall geometry on which to calculate the heat flux

        Returns
        -------
        x:
            The x coordinates of the flux surface intersections
        z:
            The z coordinates of the flux surface intersections
        heat_flux:
            The perpendicular heat fluxes at the intersection points [MW/m^2]

        Notes
        -----
        The heat flux model assumes pure parallel transport and fudges
        the perpendicular transport via the power decay length, lambda.
        This approach, while is widely used, leads to no power deposited
        on the wall at the mid-plane.
        _analyse_SN and _analyse_DN assume, in the area in proximity of
        the mid-plane, where the outermost flux tube is open, that the
        remaining power from the exponential decay is deposited on
        the wall perpendicularly.

        For each target branch, the implemented mapping is

        .. math::

            q_{\\perp,t}=f_t q_{\\parallel,u}
            \\frac{B_{p,t}}{B_u}\\sin\\alpha_t,

        where :math:`f_t` is the configured target power fraction,
        :math:`\\alpha_t` is the poloidal wall incidence angle [rad],
        and subscripts u and t denote midplane and wall values.
        See :meth:`_q_par` for the upstream exponential profile.
        Power not intercepted by traced tubes is spread uniformly over
        the unconnected midplane wall region using
        :math:`q_{\\perp,miss}=P_{miss}/(2\\pi R_{wall}L_{wall})`.
        The area uses the midplane wall radius and poloidal arc length,
        rather than an exact surface-of-revolution integral.
        """

    def plot(self, ax: Axes | None = None, *, show=False) -> Axes:
        """
        Plot the ChargedParticleSolver results.

        Returns
        -------
        :
            The axes object on which the ChargedParticleSolver is plotted.
        """
        raise NotImplementedError
