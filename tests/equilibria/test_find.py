# SPDX-FileCopyrightText: 2021-present M. Coleman, J. Cook, F. Franza
# SPDX-FileCopyrightText: 2021-present I.A. Maione, S. McIntosh
# SPDX-FileCopyrightText: 2021-present J. Morris, D. Short
#
# SPDX-License-Identifier: LGPL-2.1-or-later

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from bluemira.base.file import get_bluemira_path
from bluemira.equilibria import find
from bluemira.equilibria.equilibrium import Equilibrium
from bluemira.equilibria.error import EquilibriaError
from bluemira.equilibria.find import (
    _in_plasma,
    find_LCFS_separatrix,
    find_first_closed_flux_surface_psi_n,
    find_flux_surface_through_point,
    find_flux_surfaces_through_points,
    find_local_minima,
    inv_2x2_matrix,
)
from bluemira.equilibria.find_legs import LegFlux, NumNull, SortSplit, split
from bluemira.geometry.coordinates import Coordinates

DATA = get_bluemira_path("equilibria/test_data", subfolder="tests")


def test_find_local_minima():
    rng = np.random.default_rng()
    for _ in range(10):
        array = np.ones((100, 100))
        i, j = rng.integers(0, 99, 2)
        array[i, j] = 0
        ii, jj = find_local_minima(array)
        assert len(ii) == 1
        assert len(jj) == 1
        assert ii[0] == i
        assert jj[0] == j

    array = np.ones((100, 100))
    array[1, 0] = 0
    array[-2, -2] = 0
    array[-2, 1] = 0
    array[1, -2] = 0
    array[0, 50] = 0
    array[50, 0] = 0

    ii, jj = find_local_minima(array)

    assert len(ii) == 6
    assert len(jj) == 6
    assert (np.sort(ii) == np.array([0, 1, 1, 50, 98, 98])).all()
    assert (np.sort(jj) == np.array([0, 0, 1, 50, 98, 98])).all()


def test_inv_2x2_jacobian():
    a, b, c, d = 3.523, 5.0, 6, 0.2
    inv_jac_true = np.linalg.inv(np.array([[a, b], [c, d]]))
    inv_jac = inv_2x2_matrix(a, b, c, d)
    assert np.allclose(inv_jac_true, inv_jac)


@pytest.mark.parametrize("n_null", [NumNull.SN, NumNull.DN])
def test_split(n_null):
    n = 1000
    theta = np.linspace(0, 2 * np.pi, n)
    x, z = np.cos(theta), np.sin(theta) + 1
    circle = Coordinates([x, np.zeros(n), z])
    circle.close()
    assert circle.closed
    sep = split(circle, n_null)
    if n_null == NumNull.DN:
        assert len(sep) == 2
        assert not sep[0].closed
        assert not sep[1].closed
        assert sep[0].z[0] == np.max(circle.z)
        assert sep[1].z[0] == circle.z[np.argmin(circle.z) + 1]
    else:
        assert not sep.closed
        assert sep.z[0] == np.max(circle.z)


class TestFindLCFSSeparatrix:
    def test_other_grid(self):
        sof = Equilibrium.from_eqdsk(Path(DATA, "eqref_OOB.json"), from_cocos=7)
        psi = sof.psi()
        o_points, x_points = sof.get_OX_points(psi)
        grid_tol = np.hypot(sof.grid.dx, sof.grid.dz)
        for tolerance in [1e-6, 1e-7, 1e-8, 1e-9]:
            lcfs, separatrix = find_LCFS_separatrix(
                sof.x,
                sof.z,
                sof.psi(),
                o_points=o_points,
                x_points=x_points,
                psi_n_tol=tolerance,
            )
            assert lcfs.closed
            assert not separatrix.closed
            primary_xp = x_points[0]
            distances = lcfs.distance_to([primary_xp.x, 0, primary_xp.z])
            assert np.amin(distances) <= grid_tol
            distances = separatrix.distance_to([primary_xp.x, 0, primary_xp.z])
            assert np.amin(distances) <= grid_tol

    def test_double_null(self):
        sof = Equilibrium.from_eqdsk(
            Path(DATA, "DN-DEMO_eqref.json"), from_cocos=3, qpsi_positive=False
        )
        psi = sof.psi()
        o_points, x_points = sof.get_OX_points(psi)
        grid_tol = np.hypot(sof.grid.dx, sof.grid.dz)
        for tolerance in [1e-6, 1e-7, 1e-8, 1e-9]:
            lcfs, separatrix = find_LCFS_separatrix(
                sof.x,
                sof.z,
                sof.psi(),
                o_points=o_points,
                x_points=x_points,
                psi_n_tol=tolerance,
                double_null=True,
            )

            assert lcfs.closed
            primary_xp = x_points[0]
            distances = lcfs.distance_to([primary_xp.x, 0, primary_xp.z])
            assert np.amin(distances) <= grid_tol

            assert isinstance(separatrix, list)
            for loop in separatrix:
                assert not loop.closed
                distances = loop.distance_to([primary_xp.x, 0, primary_xp.z])
                assert np.amin(distances) <= grid_tol

    @pytest.mark.parametrize(
        ("name", "lcfs_length", "sep_length"),
        [
            ("mastu_lcfs_sep_test.json", 5.1464133, 10.498305),
            ("sof_lcfs_sep_test.json", 25.1725887, 36.4210786),
            ("eof_lcfs_sep_test.json", 25.145622847, 52.396147128),
            ("steplike_lcfs_sep_test.json", 20.481355260848282, 25.990406336039094),
        ],
    )
    def test_regression(self, name, lcfs_length, sep_length):
        eq = Equilibrium.from_eqdsk(Path(DATA, name), from_cocos=3)
        lcfs = eq.get_LCFS()
        sep = eq.get_separatrix()
        if isinstance(sep, list):
            sep = sep[0]
        assert lcfs.closed
        assert np.isclose(lcfs.length, lcfs_length, rtol=1e-4)
        assert np.isclose(sep.length, sep_length, rtol=1e-4)


FIRST_CLOSED_EQS = ["EUDEMO_equilibrium.json", "SH_test_file.json"]


class TestFindFirstClosedFluxSurfacePsiN:
    @classmethod
    def setup_class(cls):
        cls.eqs = {}
        for name in FIRST_CLOSED_EQS:
            eq = Equilibrium.from_eqdsk(
                Path(DATA, name), from_cocos=3, qpsi_positive=False
            )
            psi = eq.psi()
            o_points, x_points = eq.get_OX_points(psi)
            cls.eqs[name] = (eq, psi, o_points, x_points)

    @pytest.mark.parametrize("name", FIRST_CLOSED_EQS)
    @pytest.mark.parametrize("tol", [1e-4, 1e-6, 1e-8])
    def test_transition_found(self, name, tol):
        eq, psi, o_points, x_points = self.eqs[name]
        psi_n = find_first_closed_flux_surface_psi_n(
            eq.x, eq.z, psi, o_points=o_points, x_points=x_points, psi_n_tol=tol
        )
        assert 0.0 < psi_n < 0.05

    @pytest.mark.parametrize("name", FIRST_CLOSED_EQS)
    def test_tolerances_converge(self, name):
        eq, psi, o_points, x_points = self.eqs[name]
        coarse = find_first_closed_flux_surface_psi_n(
            eq.x, eq.z, psi, o_points=o_points, x_points=x_points, psi_n_tol=1e-4
        )
        fine = find_first_closed_flux_surface_psi_n(
            eq.x, eq.z, psi, o_points=o_points, x_points=x_points, psi_n_tol=1e-8
        )
        assert fine <= coarse
        assert coarse - fine <= 1e-4

    @pytest.mark.parametrize("name", FIRST_CLOSED_EQS)
    def test_without_ox_points(self, name):
        eq, psi, o_points, x_points = self.eqs[name]
        with_points = find_first_closed_flux_surface_psi_n(
            eq.x, eq.z, psi, o_points=o_points, x_points=x_points
        )
        without_points = find_first_closed_flux_surface_psi_n(eq.x, eq.z, psi)
        assert np.isclose(with_points, without_points, rtol=0, atol=1e-6)

    @pytest.mark.parametrize("name", FIRST_CLOSED_EQS)
    def test_upper_bound_too_low_is_expanded(self, name):
        eq, psi, o_points, x_points = self.eqs[name]
        default = find_first_closed_flux_surface_psi_n(
            eq.x, eq.z, psi, o_points=o_points, x_points=x_points
        )
        expanded = find_first_closed_flux_surface_psi_n(
            eq.x, eq.z, psi, o_points=o_points, x_points=x_points, psi_n_max=1e-5
        )
        assert np.isclose(default, expanded, rtol=0, atol=1e-6)

    @pytest.mark.parametrize("name", FIRST_CLOSED_EQS)
    def test_returns_zero_if_surface_found_at_axis(self, name, monkeypatch):
        eq, psi, o_points, x_points = self.eqs[name]
        monkeypatch.setattr(find, "find_flux_surf", lambda *_, **__: None)
        assert (
            find_first_closed_flux_surface_psi_n(  # noqa: RUF069
                eq.x, eq.z, psi, o_points=o_points, x_points=x_points
            )
            == 0.0
        )

    @pytest.mark.parametrize("name", FIRST_CLOSED_EQS)
    def test_raises_if_no_surface_found(self, name, monkeypatch):
        eq, psi, o_points, x_points = self.eqs[name]

        def always_fail(*_, **__):
            raise EquilibriaError("no surface")

        monkeypatch.setattr(find, "find_flux_surf", always_fail)
        with pytest.raises(EquilibriaError):
            find_first_closed_flux_surface_psi_n(
                eq.x, eq.z, psi, o_points=o_points, x_points=x_points
            )


class TestInPlasma:
    def test_recursion(self):
        with open(Path(DATA, "in_plasma_test.json"), "rb") as f:
            data = json.load(f)
        x, z = np.array(data["X"]), np.array(data["Z"])
        lcfs = np.array(data["LCFS"])
        result = np.array(data["result"])
        mask = np.zeros_like(x)

        result2 = _in_plasma(x, z, mask, lcfs, include_edges=False)
        assert np.allclose(result, result2)


class TestGetLegs:
    @classmethod
    def setup_class(cls):
        cls.sn_eq = Equilibrium.from_eqdsk(Path(DATA, "eqref_OOB.json"), from_cocos=7)
        cls.dn_eq = Equilibrium.from_eqdsk(
            Path(DATA, "DN-DEMO_eqref.json"), from_cocos=3, qpsi_positive=False
        )
        cls.falsified_dn_eq = deepcopy(cls.sn_eq)

    def test_legflux(self):
        test_sn = LegFlux(self.sn_eq)
        test_dn = LegFlux(self.dn_eq)
        assert test_sn.n_null == NumNull.SN
        assert test_sn.sort_split == SortSplit.X
        assert test_dn.n_null == NumNull.DN
        assert test_dn.sort_split == SortSplit.X
        psi = self.falsified_dn_eq.psi()
        o_points, x_points = self.falsified_dn_eq.get_OX_points(psi=psi)
        _, separatrix = find_LCFS_separatrix(
            self.falsified_dn_eq.x,
            self.falsified_dn_eq.z,
            psi,
            o_points,
            x_points,
            double_null=True,
            psi_n_tol=1e-6,
        )
        test_falsified_dn_eq = LegFlux(self.falsified_dn_eq, rtol=1e-2)
        test_falsified_dn_eq.x_points = x_points[:2]
        test_falsified_dn_eq.separatrix = separatrix
        test_falsified_dn_eq.n_null = NumNull.DN
        assert test_falsified_dn_eq._which_legs() == SortSplit.Z

    @pytest.mark.parametrize("n_layers", [2, 3, 5])
    def test_single_null(self, n_layers):
        legs = LegFlux(eq=self.sn_eq, n_layers=n_layers, x_offsets=0.2).legs
        assert len(legs) == 2
        assert "lower_inner" in legs
        assert "lower_outer" in legs
        x_point = self.sn_eq.get_OX_points()[1][0]
        for leg_group in legs.values():
            assert len(leg_group) == n_layers
            for leg in leg_group:
                self.assert_valid_leg(leg, x_point)
                self.assert_valid_leg(leg, x_point)

    def test_single_one_layer(self):
        legflux = LegFlux(eq=self.sn_eq, n_layers=1, x_offsets=0.0)
        legs = legflux.legs
        assert len(legs) == 2
        assert "lower_inner" in legs
        assert "lower_outer" in legs
        assert len(legs["lower_inner"]) == 1
        assert len(legs["lower_outer"]) == 1
        x1 = legs["lower_inner"][0].x[0]
        legs = legflux.update_legs(eq=self.sn_eq, n_layers=1, x_offsets=0.0)
        assert len(legs) == 2
        assert "lower_inner" in legs
        assert "lower_outer" in legs
        assert len(legs["lower_inner"]) == 1
        assert len(legs["lower_outer"]) == 1
        x2 = legs["lower_inner"][0].x[0]
        assert np.isclose(x1, x2)

    @pytest.mark.parametrize("n_layers", [2, 3, 5])
    def test_double_null(self, n_layers):
        legs = LegFlux(eq=self.dn_eq, n_layers=n_layers, x_offsets=0.2).legs
        x_points = self.dn_eq.get_OX_points()[1][:2]
        x_points.sort(key=lambda xp: xp.z)
        assert len(legs) == 4
        assert "lower_inner" in legs
        assert "lower_outer" in legs
        assert "upper_inner" in legs
        assert "upper_outer" in legs
        for name, leg_group in legs.items():
            assert len(leg_group) == n_layers
            x_p = x_points[0] if "lower" in name else x_points[1]
            for leg in leg_group:
                self.assert_valid_leg(leg, x_p)

    def test_double_one_layer(self):
        legflux = LegFlux(eq=self.dn_eq, n_layers=1, x_offsets=0.0)
        legs = legflux.legs
        assert len(legs) == 4
        assert "lower_inner" in legs
        assert "lower_outer" in legs
        assert len(legs["lower_inner"]) == 1
        assert len(legs["lower_outer"]) == 1
        x1 = legs["lower_inner"][0].x[0]
        legs = legflux.update_legs(eq=self.dn_eq, n_layers=1, x_offsets=1.0)
        assert len(legs) == 4
        assert "lower_inner" in legs
        assert "lower_outer" in legs
        assert len(legs["lower_inner"]) == 1
        assert len(legs["lower_outer"]) == 1
        x2 = legs["lower_inner"][0].x[0]
        assert np.isclose(x1, x2)

    @pytest.mark.parametrize("n_layers", [2, 3, 5])
    def test_double_z_split(self, n_layers):
        psi = self.falsified_dn_eq.psi()
        o_points, x_points = self.falsified_dn_eq.get_OX_points(psi=psi)
        _, separatrix = find_LCFS_separatrix(
            self.falsified_dn_eq.x,
            self.falsified_dn_eq.z,
            psi,
            o_points,
            x_points,
            double_null=True,
            psi_n_tol=1e-6,
        )
        legflux = LegFlux(
            eq=self.falsified_dn_eq, rtol=1e-2, n_layers=n_layers, x_offsets=0.2
        )
        legflux.x_points = x_points[:2]
        legflux.separatrix = separatrix
        legflux.n_null = NumNull.DN
        legflux.sort_split = legflux._which_legs()
        legs = legflux._get_legs()
        x_points = self.dn_eq.get_OX_points()[1][:2]
        x_points.sort(key=lambda xp: xp.z)
        assert len(legs) == 4
        assert "lower_inner" in legs
        assert "lower_outer" in legs
        assert "upper_inner" in legs
        assert "upper_outer" in legs
        legs = legflux.update_legs(self.falsified_dn_eq)
        assert len(legs) == 4
        assert "lower_inner" in legs
        assert "lower_outer" in legs
        assert "upper_inner" in legs
        assert "upper_outer" in legs

    def test_double_z_split_one_layer(self):
        psi = self.falsified_dn_eq.psi()
        o_points, x_points = self.falsified_dn_eq.get_OX_points(psi=psi)
        _, separatrix = find_LCFS_separatrix(
            self.falsified_dn_eq.x,
            self.falsified_dn_eq.z,
            psi,
            o_points,
            x_points,
            double_null=True,
            psi_n_tol=1e-6,
        )
        legflux = LegFlux(self.falsified_dn_eq, rtol=1e-2)
        legflux.x_points = x_points[:2]
        legflux.separatrix = separatrix
        legflux.n_null = NumNull.DN
        legflux.sort_split = legflux._which_legs()
        legs = legflux._get_legs()
        assert len(legs) == 4
        assert "lower_inner" in legs
        assert "lower_outer" in legs
        assert len(legs["lower_inner"]) == 1
        assert len(legs["lower_outer"]) == 1
        x1 = legs["lower_inner"][0].x[0]
        legs = legflux.update_legs(eq=self.falsified_dn_eq, n_layers=1, x_offsets=1.0)
        assert len(legs) == 4
        assert "lower_inner" in legs
        assert "lower_outer" in legs
        assert len(legs["lower_inner"]) == 1
        assert len(legs["lower_outer"]) == 1
        x2 = legs["lower_inner"][0].x[0]
        assert np.isclose(x1, x2)

    def assert_valid_leg(self, leg, x_point, rtol=1e-05):
        assert np.isclose(leg.z[0], x_point.z, rtol=rtol)


EQ_PATH = get_bluemira_path("equilibria", subfolder="data")


class TestFindFluxSurfacesThroughPoints:
    @pytest.mark.parametrize("eq_name", ["EU-DEMO_EOF.json", "DN-DEMO_eqref.json"])
    def test_matches_single_point_version(self, eq_name):
        eq = Equilibrium.from_eqdsk(
            Path(EQ_PATH, eq_name), from_cocos=3, qpsi_positive=False
        )
        psi = np.asarray(eq.psi())
        xs = np.linspace(5, 14, 30)
        zs = np.linspace(-3, 3, 30)
        ps = eq.psi(xs, zs)
        vectorised = find_flux_surfaces_through_points(eq.x, eq.z, psi, xs, zs, ps)
        for x, z, p, surface in zip(xs, zs, ps, vectorised, strict=True):
            np.testing.assert_array_equal(
                surface, find_flux_surface_through_point(eq.x, eq.z, psi, x, z, p)
            )

    def test_no_contour_gives_none(self):
        x, z = np.meshgrid(np.linspace(0, 1, 5), np.linspace(0, 1, 5), indexing="ij")
        psi = x + z
        out = find_flux_surfaces_through_points(
            x, z, psi, [0.5, 0.5], [0.5, 0.5], [1.0, 10.0]
        )
        assert out[0] is not None
        assert out[1] is None
        assert find_flux_surfaces_through_points(x, z, psi, [], [], []) == []
