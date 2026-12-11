# SPDX-FileCopyrightText: 2021-present M. Coleman, J. Cook, F. Franza
# SPDX-FileCopyrightText: 2021-present I.A. Maione, S. McIntosh
# SPDX-FileCopyrightText: 2021-present J. Morris, D. Short
#
# SPDX-License-Identifier: LGPL-2.1-or-later

"""
Rabbit-FEM solver for a 2D magnetostatic problem with cylindrical symmetry.
"""

from __future__ import annotations

from itertools import starmap
from pathlib import Path
from subprocess import CalledProcessError  # noqa: S404
from typing import TYPE_CHECKING

from rabbit import run_rabbit

from bluemira.base.constants import MU_0
from bluemira.magnetostatics.error import MagnetostaticsError

if TYPE_CHECKING:
    from collections.abc import Mapping

_ORDERS = {1: "FIRST", 2: "SECOND"}


def _block(name: str, entries: str | dict[str, str]) -> str:
    """
    Format a MOOSE input section.

    Returns
    -------
    str
        A block with its entries indented by one level.
    """
    if isinstance(entries, dict):
        entries = "\n\n".join(starmap(_block, entries.items()))
    body = "\n".join(f"  {line}" if line else "" for line in entries.splitlines())
    return f"[{name}]\n{body}\n[]"


def _entries(**parameters: str | float) -> str:
    """
    Format MOOSE parameters.

    Returns
    -------
    str
        One assignment per line, with string values quoted.
    """
    return "\n".join(
        f"{name} = '{value}'" if isinstance(value, str) else f"{name} = {value}"
        for name, value in parameters.items()
    )


class FemMagnetostatic2dMoose:
    """
    Implementation of ``FemMagnetostatic2d`` using rabbit-fem.

    Parameters
    ----------
    p_order:
        Order of the approximating polynomial basis functions.

    Raises
    ------
    ValueError
        If the polynomial order is unsupported.
    """

    def __init__(self, p_order: int = 2):
        if p_order not in _ORDERS:
            raise ValueError("The MOOSE magnetostatic solver supports orders 1 and 2.")
        self._order = p_order
        self._mesh: Path | None = None
        self._solution: Path | None = None
        self._boundaries: dict[str | int, float] = {}
        self._current_density: dict[str | int, float] = {}
        self._line_samples: dict[str, str] = {}

    def set_mesh(self, mesh: str | Path, boundaries: Mapping[str | int, float]):
        """
        Set the mesh for the solver.

        Parameters
        ----------
        mesh
            Gmsh mesh file.
        boundaries
            Gmsh boundaries.
        """
        self._mesh = Path(mesh).resolve()
        self._boundaries = dict(boundaries)
        self._solution = None

    def define_g(self, current_density: Mapping[str | int, float]):
        """
        Define Dirichlet boundary conditions.

        Parameters
        ----------
        current_density
            Current density at each location in the mesh.
        """
        self._current_density = dict(current_density)
        self._solution = None

    def add_line_sample(
        self,
        name: str,
        start: tuple[float, float],
        end: tuple[float, float],
        num_points: int,
    ):
        """
        Sample ``psi`` between two (r, z) points and write a named CSV.

        MOOSE sorts the samples by the coordinate with the larger span.

        Raises
        ------
        ValueError
            If the endpoints coincide or fewer than two sample points are requested.
        """
        min_points = 2
        if num_points < min_points or start == end:
            raise ValueError(
                "Line sampling requires distinct endpoints and two or more points."
            )
        dr, dz = abs(end[0] - start[0]), abs(end[1] - start[1])
        self._line_samples[name] = _entries(
            type="LineValueSampler",
            variable="psi",
            start_point=f"{start[0]} {start[1]} 0",
            end_point=f"{end[0]} {end[1]} 0",
            num_points=num_points,
            sort_by="x" if dr >= dz else "y",
        )

    def _input_text(self) -> str:
        if self._mesh is None:
            raise MagnetostaticsError("Set the mesh before solving the MOOSE problem.")
        if not self._mesh.is_file():
            raise FileNotFoundError(self._mesh)

        kernels = {
            "diffusion": _entries(
                type="MatDiffusion", variable="psi", diffusivity="diffusion_coefficient"
            )
        }
        kernels.update(
            (
                f"current_{i}",
                _entries(type="BodyForce", variable="psi", block=block, value=density),
            )
            for i, (block, density) in enumerate(self._current_density.items())
        )
        bcs = {
            f"flux_{i}": _entries(
                type="DirichletBC", variable="psi", boundary=boundary, value=flux
            )
            for i, (boundary, flux) in enumerate(self._boundaries.items())
        }
        sections = {
            "Mesh": _entries(type="FileMesh", file=self._mesh.as_posix()),
            "Variables": {
                "psi": _entries(family="LAGRANGE", order=_ORDERS[self._order])
            },
            "Kernels": kernels,
            "Functions": {
                "diffusion_coefficient_function": _entries(
                    type="ParsedFunction", expression=f"1.0/(2.0*pi*{MU_0}*x)"
                )
            },
            "Materials": {
                "diffusion_coefficient": _entries(
                    type="GenericFunctionMaterial",
                    prop_names="diffusion_coefficient",
                    prop_values="diffusion_coefficient_function",
                )
            },
            "BCs": bcs,
            "VectorPostprocessors": self._line_samples,
            "Executioner": _entries(
                type="Steady",
                solve_type="NEWTON",
                nl_rel_tol=1e-10,
                nl_abs_tol=1e-12,
                nl_max_its=10,
                petsc_options_iname="-ksp_type -pc_type",
                petsc_options_value="preonly lu",
            ),
            "Outputs": _entries(exodus="true", csv="true", execute_on="TIMESTEP_END"),
        }
        return (
            "\n\n".join(
                _block(name, entries) for name, entries in sections.items() if entries
            )
            + "\n"
        )

    def solve(self, input_file: str | Path) -> Path:
        """
        Write the MOOSE input and solve the problem with Rabbit-FEM.

        Pass a path ending in ``.i``. The Exodus solution and any line sample CSVs
        are written next to that file with the ``<input_file>_out`` prefix.

        Returns
        -------
        Path
            The Exodus solution file containing ``psi``.

        Raises
        ------
        MagnetostaticsError
            If the mesh is unset or Rabbit-FEM fails to solve the problem.
        """
        self._solution = None
        input_file = Path(input_file).resolve()
        input_text = self._input_text()

        input_file.parent.mkdir(parents=True, exist_ok=True)
        input_file.write_text(input_text, encoding="utf-8")
        try:
            run_rabbit(input_file.name, cwd=input_file.parent)
        except CalledProcessError as error:
            raise MagnetostaticsError(
                f"Rabbit-FEM failed to solve {input_file}:\n{error.stdout}{error.stderr}"
            ) from error
        self._solution = input_file.with_name(f"{input_file.stem}_out.e")
        return self._solution
