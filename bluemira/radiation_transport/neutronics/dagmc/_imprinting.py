# SPDX-FileCopyrightText: 2021-present M. Coleman, J. Cook, F. Franza
# SPDX-FileCopyrightText: 2021-present I.A. Maione, S. McIntosh
# SPDX-FileCopyrightText: 2021-present J. Morris, D. Short
#
# SPDX-License-Identifier: LGPL-2.1-or-later
"""
Imprinting solids together using the active CAD backend.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from rich.progress import track

from bluemira.base.look_and_feel import bluemira_print
from bluemira.codes import _geometryapi as cadapi
from bluemira.geometry.overlap_checking import find_approx_overlapping_pairs
from bluemira.geometry.solid import BluemiraSolid
from bluemira.geometry.tools import make_compound

if TYPE_CHECKING:
    from collections.abc import Collection

    from bluemira.geometry.compound import BluemiraCompound


class ImprintableSolid:
    """Represents a solid that can be imprinted."""

    def __init__(self, label: str, bm_solid: BluemiraSolid):
        self._label = label
        self._original_solid = bm_solid
        self._solid = bm_solid
        self._has_imprinted = False

    @classmethod
    def from_bluemira_solid(
        cls, label: str, bm_solid: BluemiraSolid
    ) -> ImprintableSolid:
        """
        Creates an ImprintableSolid from a BluemiraSolid.

        Parameters
        ----------
        label : str
            The label of the solid.
        bm_solid : BluemiraSolid
            The BluemiraSolid to imprint.

        Returns
        -------
        ImprintableSolid
            The ImprintableSolid.

        Raises
        ------
        TypeError
            If bm_solid is not a BluemiraSolid.
        """
        if not isinstance(bm_solid, BluemiraSolid):
            raise TypeError(f"bm_solid must be a BluemiraSolid, got: {type(bm_solid)}")
        return cls(label, bm_solid)

    @property
    def label(self) -> str:
        """Returns the label of the solid."""
        return self._label

    @property
    def solid(self) -> BluemiraSolid:
        """Return the current Bluemira solid."""
        return self._solid

    def set_imprinted_solid(self, imprinted_solid: BluemiraSolid) -> None:
        """Update the current solid after a backend imprint operation."""
        self._solid = imprinted_solid
        self._has_imprinted = True

    def to_bluemira_solid(self) -> BluemiraSolid:
        """
        Returns the imprinted BluemiraSolid.
        If the solid has not been imprinted, it returns the original solid.

        Returns
        -------
        BluemiraSolid
            The imprinted BluemiraSolid.
        """
        if self._has_imprinted:
            return self._solid
        return self._original_solid


class ImprintResult:
    """Result of imprinting solids together."""

    def __init__(self, imprintables: list[ImprintableSolid], total_imprints: int):
        self._imprintables = imprintables
        self.total_imprints = total_imprints

    @property
    def imprintables(self) -> list[ImprintableSolid]:
        """Returns the imprintables."""
        return self._imprintables

    @property
    def labels(self) -> list[str]:
        """Returns the labels of the imprintables."""
        return [imp.label for imp in self._imprintables]

    @property
    def solids(self) -> list[BluemiraSolid]:
        """Returns the imprinted BluemiraSolids."""
        return [imp.to_bluemira_solid() for imp in self._imprintables]

    @property
    def as_compound(self) -> BluemiraCompound:
        """Returns the imprinted BluemiraCompound."""
        # will throw if only one solid
        return make_compound(self.solids)


def imprint_solids(
    solids: Collection[BluemiraSolid],
    labels: Collection[str] | str,
    *,
    use_cgal: bool = True,
) -> ImprintResult:
    """
    Imprints solids together.

    Imprinting is only supported with the CadQuery geometry backend.

    Parameters
    ----------
    solids:
        The solids to imprint together.
    labels:
        The labels to use for the solids. If None, the labels will be
        taken from the solids. Must be the same length as solids.
    use_cgal:
        Whether to use CGAL for improved overlap checking speed and precision.
        If True and CGAL is not available, a numpy based approach will be used
        as a fallback.
        If False, the numpy based approach will be used regardless of CGAL
        availability.

    Returns
    -------
    ImprintResult
        The imprintable solids.

    Raises
    ------
    NotImplementedError
        If the active geometry backend is FreeCAD.
    ValueError
        If the labels are not the same length as the solids.
    TypeError
        If the solids are not of type BluemiraSolid.
    RuntimeError
        Shapes are unsucessfully imprinted.
    """
    # An empty request is a no-op for CadQuery and raises NotImplementedError
    # for the FreeCAD backend.
    cadapi.imprint_shapes([])

    if isinstance(labels, str):
        labels = [labels] * len(solids)
    if len(labels) != len(solids):
        raise ValueError(
            "Labels must be the same length as the solids iterable: "
            f"{len(labels)} vs. {len(solids)}"
        )
    for sld, lbl in zip(solids, labels, strict=True):
        if not isinstance(sld, BluemiraSolid):
            raise TypeError(f"Solids must be BluemiraSolid only - {lbl} is {type(sld)}")

    bluemira_print(f"Imprinting {set(labels)}")

    pairs = find_approx_overlapping_pairs(solids, use_cgal=use_cgal)
    imprintables = [
        ImprintableSolid.from_bluemira_solid(lbl, sld)
        for sld, lbl in zip(solids, labels, strict=True)
    ]

    bluemira_print(f"{len(pairs)} potential pairs found.")
    total_imprints = 0

    for a, b in track(pairs):
        imprinted_shapes, pair_imprints = cadapi.imprint_shapes(
            [imprintables[a].solid.shape, imprintables[b].solid.shape],
            run_parallel=True,
            parallel_mode=True,
        )
        if len(imprinted_shapes) != 2:  # noqa: PLR2004
            raise RuntimeError(
                "The CAD backend must return one result for each input solid."
            )

        for index, shape in zip((a, b), imprinted_shapes, strict=True):
            if shape is not None:
                imprintables[index].set_imprinted_solid(
                    BluemiraSolid._create(shape, imprintables[index].label)
                )
        total_imprints += pair_imprints

    if pairs:
        bluemira_print(f"Total imprints performed: {total_imprints}")

    return ImprintResult(imprintables, total_imprints)
