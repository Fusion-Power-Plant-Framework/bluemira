# SPDX-FileCopyrightText: 2021-present M. Coleman, J. Cook, F. Franza
# SPDX-FileCopyrightText: 2021-present I.A. Maione, S. McIntosh
# SPDX-FileCopyrightText: 2021-present J. Morris, D. Short
#
# SPDX-License-Identifier: LGPL-2.1-or-later

import time
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from matproplib.library.fluids import Void

from bluemira.base.components import Component, PhysicalComponent
from bluemira.base.error import ComponentError
from bluemira.base.parameter_frame._parameter import Parameter
from bluemira.base.reactor import ComponentManager, Reactor
from bluemira.base.tools import CADConstructionType
from bluemira.builders.plasma import Plasma, PlasmaBuilder, PlasmaBuilderParams
from bluemira.builders.thermal_shield import VVTSBuilder
from bluemira.builders.tools import apply_component_display_options
from bluemira.geometry.base import BluemiraGeo
from bluemira.geometry.face import BluemiraFace
from bluemira.geometry.tools import make_circle, make_polygon, revolve_shape

REACTOR_NAME = "My Reactor"

test_void = Void(name="test")


class TFCoil(ComponentManager):
    """
    This component manager is purely for testing the reactor is still
    valid if this is not set, so we don't need to implement it.
    """


class VVTS(ComponentManager):
    """
    This component manager is purely for testing the reactor is still
    valid if this is not set, so we don't need to implement it.
    """


class MyReactor(Reactor):
    SOME_CONSTANT: str = "not a component"

    plasma: Plasma
    tf_coil: TFCoil
    vvts: VVTS


@pytest.mark.classplot
class TestReactor:
    @classmethod
    def setup_class(cls):
        cls.reactor = cls._make_reactor()

    def test_time_since_init(self):
        a = self.reactor.time_since_init()
        time.sleep(0.1)
        b = self.reactor.time_since_init()
        assert a > 0
        assert b >= a + 0.1

    def test_name_set_on_root_component(self):
        assert self.reactor.component().name == REACTOR_NAME

    def test_unset_components_are_not_part_of_component_tree(self):
        # Only the plasma and vvts components are in the tree, as we haven't set the
        # TF coil
        assert len(self.reactor.component().children) == 2

    def test_component_tree_built_from_class_properties(self):
        assert self.reactor.plasma.component().name == "Plasma"

    @pytest.mark.parametrize("dim", ["xz", "xy", "xyz"])
    def test_show_cad_displays_all_components(self, dim):
        with patch("bluemira.display.displayer.show_cad") as mock_show:
            self.reactor.show_cad(dim)

        call_arg = mock_show.call_args[0][0]
        assert all(isinstance(component, BluemiraGeo) for component in call_arg)

    def test_show_3d_cad_displays_components_set_by_with_components(self):
        with patch("bluemira.display.displayer.show_cad") as mock_show:
            self.reactor.show_cad(
                "xyz",
                construction_params={
                    "with_components": [self.reactor.plasma, self.reactor.vvts]
                },
            )

        call_arg = mock_show.call_args[0][0]
        assert len(call_arg) == 2

    def test_show_3d_cad_displays_components_set_by_without_components(self):
        with patch("bluemira.display.displayer.show_cad") as mock_show:
            self.reactor.show_cad(
                "xyz", construction_params={"without_components": [self.reactor.vvts]}
            )

        call_arg = mock_show.call_args[0][0]
        # would be len(call_arg) == 1,
        # but because it's a single component, gets extracted
        assert isinstance(call_arg, BluemiraGeo)

    @pytest.mark.parametrize("bad_dim", ["not_a_dim", 1, ["x"]])
    def test_ComponentError_given_invalid_plotting_dimension(self, bad_dim):
        with pytest.raises(ComponentError):
            self.reactor.show_cad(bad_dim)

    @pytest.mark.parametrize("dim", ["xz", "xy"])
    def test_plot_displays_all_components(self, dim):
        with patch("bluemira.display.plotter.BasePlotter.show"):
            self.reactor.plot(dim)

    @pytest.mark.parametrize("bad_dim", ["i", 1, ["x"]])
    def test_ComponentError_given_invalid_plot_dimension_plot(self, bad_dim):
        with pytest.raises(ComponentError):
            self.reactor.plot(bad_dim)

    @pytest.mark.parametrize("material_filter", [True, False])
    @pytest.mark.parametrize("dim", ["xz", "xy", "xyz"])
    def test_reactor_doesnt_show_void_material_by_default(self, dim, material_filter):
        reactor = self._make_reactor()

        reactor.plasma.component().get_component(dim).get_component(
            "LCFS"
        ).material = test_void

        with patch("bluemira.display.displayer.show_cad") as mock_show:
            if material_filter:
                reactor.show_cad(dim)
            else:
                reactor.show_cad(dim, {"component_filter": None})

        call_arg = mock_show.call_args[0][0]
        call_arg = [call_arg] if isinstance(call_arg, BluemiraGeo) else call_arg
        # when material_filter is True, the call_arg is
        # the BMSolid of the VVTS only (no plasma)
        assert len(call_arg) <= 2 if material_filter else len(call_arg) == 3

    def test_save_cad(self, tmp_path):
        self.reactor.save_cad(
            "xyz", directory=tmp_path, construction_params={"group_by_materials": True}
        )
        assert Path(tmp_path, f"{REACTOR_NAME}.stp").is_file()

    def test_save_cad_kwargs_api(self, tmp_path):
        self.reactor.save_cad("xyz", directory=tmp_path, group_by_materials=True)
        assert Path(tmp_path, f"{REACTOR_NAME}.stp").is_file()

    def test_show_cad_kwargs_api(self):
        self.reactor.show_cad("xyz", n_sectors=1)

    def test_show_cad_empty_reactor(self):
        reactor = Reactor(REACTOR_NAME, n_sectors=1)
        with pytest.raises(ComponentError):
            reactor.show_cad()

    def test_show_cad_illdefinded_reactor(self):
        class BadReactor(Reactor):
            A: int

        reactor = BadReactor(REACTOR_NAME, n_sectors=1)
        with pytest.raises(ComponentError):
            reactor.show_cad()

    @staticmethod
    def _make_reactor() -> MyReactor:
        reactor = MyReactor(REACTOR_NAME, n_sectors=1)
        # use a square plasma, as circle causes topological naming issue
        lcfs = make_polygon({"x": [1, 1, 5, 5], "z": [-2, 2, 2, -2]}, closed=True)
        reactor.plasma = Plasma(
            PlasmaBuilder(
                PlasmaBuilderParams(n_TF=Parameter(name="n_TF", value=1)), {}, lcfs
            ).build()
        )
        reactor.vvts = VVTS(
            VVTSBuilder(
                {
                    "g_vv_ts": {"value": 0.05, "unit": "m"},
                    "n_TF": {"value": 16, "unit": ""},
                    "tk_ts": {"value": 0.05, "unit": "m"},
                },
                {},
                make_circle(10, center=(15, 0, 0), axis=(0.0, 1.0, 0.0)),
            ).build()
        )
        return reactor


class TestComponentMananger:
    def setup_method(self):
        lcfs = make_polygon({"x": [1, 1, 5, 5], "z": [-2, 2, 2, -2]}, closed=True)

        self.p_comp = PlasmaBuilder(
            PlasmaBuilderParams(n_TF=Parameter(name="n_TF", value=1)), {}, lcfs
        ).build()

        self.plasma = Plasma(self.p_comp)

    def test_tree_contains_components(self):
        plasmatree = self.plasma.tree()
        assert all(dim in plasmatree for dim in ("xz", "xy", "xyz"))

    def test_save_cad(self, tmp_path):
        self.plasma.save_cad("xyz", directory=tmp_path)
        assert Path(tmp_path, "Plasma.stp").is_file()

    @pytest.mark.parametrize("dim", ["xz", "xy", "xyz"])
    def test_show_cad_contains_components(self, dim):
        with patch("bluemira.display.displayer.show_cad") as mock_show:
            self.plasma.show_cad(dim)

        assert len(mock_show.call_args[0]) == 3

    @pytest.mark.parametrize("material_filter", [True, False])
    @pytest.mark.parametrize("dim", ["xz", "xy", "xyz"])
    def test_show_cad_ignores_void_by_default(self, dim, material_filter):
        p_comp = deepcopy(self.p_comp)

        # the plasma's 3D CAD is revolved from its xz view
        view = "xz" if dim == "xyz" else dim
        p_comp.get_component(view).get_component("LCFS").material = test_void

        plasma = Plasma(p_comp)

        with patch("bluemira.display.displayer.show_cad") as mock_show:
            if material_filter:
                plasma.show_cad(dim)
            else:
                plasma.show_cad(dim, {"component_filter": None})

        call_arg = mock_show.call_args[0][0]
        assert (
            isinstance(call_arg, list)
            if material_filter
            else isinstance(call_arg, BluemiraGeo)
        )

    @pytest.mark.parametrize("dim", ["xz", "xy"])
    def test_plot_displays_all_components(self, dim):
        with patch("bluemira.display.plotter.BasePlotter.show"):
            self.plasma.plot(dim)


# a square section, as a circle causes topological naming issue
RING_SECTION = {"x": [4.5, 5.5, 5.5, 4.5], "z": [-0.5, -0.5, 0.5, 0.5]}
# a 1 m^2 section 5 m from the axis, revolved through 360 degrees
RING_VOLUME = 2 * np.pi * 5.0
COLOUR = "#1a334c"  # (0.1, 0.2, 0.3)


class FullRing(ComponentManager):
    """A part built as a full ring in its xyz view, used as it is."""

    @staticmethod
    def cad_construction_type() -> CADConstructionType:
        return CADConstructionType.NO_OP


class RevolvedRing(ComponentManager):
    """A part with only an xz view, revolved to make its 3D CAD."""

    @staticmethod
    def cad_construction_type() -> CADConstructionType:
        return CADConstructionType.REVOLVE_XZ


class SectorRing(ComponentManager):
    """A part built as one sector in its xyz view, patterned to make its 3D CAD."""


class RingReactor(Reactor):
    full: FullRing
    revolved: RevolvedRing
    sector: SectorRing


class TestShowCadConstructionType:
    N_SECTORS = 4

    def setup_method(self):
        def ring(name: str, view: str, degree: float | None = None) -> Component:
            section = BluemiraFace(make_polygon(RING_SECTION, closed=True))
            shape = section if degree is None else revolve_shape(section, degree=degree)
            part = PhysicalComponent(name, shape)
            apply_component_display_options(part, color=COLOUR)
            comp = Component(name)
            Component(view, parent=comp, children=[part])
            return comp

        self.reactor = RingReactor("Rings", n_sectors=self.N_SECTORS)
        self.reactor.full = FullRing(ring("full", "xyz", degree=360))
        self.reactor.revolved = RevolvedRing(ring("revolved", "xz"))
        self.reactor.sector = SectorRing(
            ring("sector", "xyz", degree=360 / self.N_SECTORS)
        )

    def _shown(self, manager: ComponentManager, **construction_params):
        with patch("bluemira.display.displayer.show_cad") as mock_show:
            self.reactor.show_cad(
                "xyz", {"with_components": [manager], **construction_params}
            )
        shapes, options, _ = mock_show.call_args[0]
        if not isinstance(shapes, list):
            shapes, options = [shapes], [options]
        return shapes, options

    @pytest.mark.parametrize(
        ("manager", "n_solids"), [("full", 1), ("revolved", 1), ("sector", N_SECTORS)]
    )
    def test_show_cad_builds_each_part_by_its_construction_type(self, manager, n_solids):
        shapes, options = self._shown(getattr(self.reactor, manager))

        assert len(shapes) == n_solids
        assert sum(s.volume for s in shapes) == pytest.approx(RING_VOLUME)
        assert all(o.colour == COLOUR for o in options)

    @pytest.mark.parametrize(
        ("manager", "fraction"), [("full", 1), ("revolved", 0.5), ("sector", 0.5)]
    )
    def test_show_cad_n_sectors_follows_the_construction_type(self, manager, fraction):
        shapes, _ = self._shown(getattr(self.reactor, manager), n_sectors=2)

        assert sum(s.volume for s in shapes) == pytest.approx(fraction * RING_VOLUME)
