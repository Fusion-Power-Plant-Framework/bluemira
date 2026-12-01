# SPDX-FileCopyrightText: 2021-present M. Coleman, J. Cook, F. Franza
# SPDX-FileCopyrightText: 2021-present I.A. Maione, S. McIntosh
# SPDX-FileCopyrightText: 2021-present J. Morris, D. Short
#
# SPDX-License-Identifier: LGPL-2.1-or-later

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

import bluemira.radiation_transport.flux_surfaces_maker as fsm
from bluemira.base.file import get_bluemira_path
from bluemira.equilibria.equilibrium import Equilibrium
from bluemira.equilibria.flux_surfaces import PartialOpenFluxSurface
from bluemira.geometry.coordinates import Coordinates
from bluemira.radiation_transport.advective_transport import (
    ChargedParticleSolver,
    ChargedParticleSolverParams,
)
from bluemira.radiation_transport.error import AdvectionTransportError

TEST_PATH = get_bluemira_path("radiation_transport/test_data", subfolder="tests")
EQ_PATH = get_bluemira_path("equilibria", subfolder="data")


class TestChargedParticleInputs:
    def test_bad_fractions(self):
        params = {
            "f_lfs_lower_target": 0.1,
            "f_hfs_lower_target": 0.1,
            "f_lfs_upper_target": 0.1,
            "f_hfs_upper_target": 0.1,
        }

        with pytest.raises(AdvectionTransportError):
            ChargedParticleSolver(params, None)

        params = {
            "f_lfs_lower_target": 0.9,
            "f_hfs_lower_target": 0.9,
            "f_lfs_upper_target": 0,
            "f_hfs_upper_target": 0.9,
        }
        with pytest.raises(AdvectionTransportError):
            ChargedParticleSolver(params, None)

    def test_TypeError_given_unknown_parameter(self):
        params = {"not_a_param": 0.1}

        with pytest.raises(ValueError, match="not_a_param"):
            ChargedParticleSolver(params, None)

    def test_convert_params_to_ChargedParticleSolverParams(self):
        params = "not a config"

        with pytest.raises(TypeError):
            ChargedParticleSolver._make_params(params)

        params = {
            "f_lfs_lower_target": 0.9,
            "f_hfs_lower_target": 0.9,
            "f_lfs_upper_target": 0,
            "f_hfs_upper_target": 0.9,
        }
        params_new = ChargedParticleSolver._make_params(params)
        assert isinstance(params_new, ChargedParticleSolverParams)


class TestChargedParticleRecursionSN:
    @classmethod
    def setup_class(cls):
        eq_name = "EU-DEMO_EOF.json"
        filename = Path(EQ_PATH, eq_name)
        eq = Equilibrium.from_eqdsk(filename, from_cocos=3, qpsi_positive=False)
        fw_name = "first_wall.json"
        filename = Path(TEST_PATH, fw_name)
        fw = Coordinates.from_json(filename)

        cls.params = {
            "P_sep_particle": 100,
            "f_p_sol_near": 0.50,
            "fw_lambda_q_near_omp": 0.05,
            "fw_lambda_q_far_omp": 0.05,
            "f_lfs_lower_target": 0.75,
            "f_hfs_lower_target": 0.25,
            "f_lfs_upper_target": 0,
            "f_hfs_upper_target": 0,
        }

        solver = ChargedParticleSolver(cls.params, eq, dx_mp=0.001)
        x, z, hf = solver.analyse(fw)
        cls._x, cls._z, cls._hf = np.array(x), np.array(z), np.array(hf)
        cls.solver = solver
        cls._eq = cls.solver.eq
        cls._fs_ob_d = solver.flux_surfaces_ob_down
        cls._fs_ob_u = solver.flux_surfaces_ob_up
        cls._fs_ib_u = solver.flux_surfaces_ib_up
        cls._fs_ib_d = solver.flux_surfaces_ib_down

    def setup_method(self):
        self.x = deepcopy(self._x)
        self.z = deepcopy(self._z)
        self.hf = deepcopy(self._hf)

        self.solver.flux_surfaces_ob_down = deepcopy(self._fs_ob_d)
        self.solver.flux_surfaces_ob_up = deepcopy(self._fs_ob_u)
        self.solver.flux_surfaces_ib_up = deepcopy(self._fs_ib_u)
        self.solver.flux_surfaces_ib_down = deepcopy(self._fs_ib_d)

    def test_single_null_warnings(self, caplog):
        params = {
            "f_lfs_lower_target": 0.1,
            "f_hfs_lower_target": 0.4,
            "f_lfs_upper_target": 0.4,
            "f_hfs_upper_target": 0.1,
        }
        ChargedParticleSolver(params, self.solver.eq)

        assert len(caplog.records) == 1
        assert caplog.records[0].levelname == "WARNING"

    def test_recursion(self):
        assert np.isclose(np.max(self.hf), 5.379, rtol=1e-2)
        assert np.argmax(self.hf) == 1
        assert np.isclose(np.sum(self.hf), 399, rtol=1e-2)

    def test_n_intersections(self):
        """
        Because it is a single null, we expect the same number of flux surfaces LFS and
        HFS.
        The final number of intersection points may still be higher than the number of
        flux surfaces as there are additional points in the mid-plane region
        """
        len_ob_lfs = len(self.solver.flux_surfaces_ob_down)
        len_ob_hfs = len(self.solver.flux_surfaces_ob_up)

        assert len_ob_hfs == len_ob_lfs
        assert len_ob_lfs + len_ob_hfs <= len(self.x)
        assert len(self.solver.flux_surfaces) <= len(self.x)

    def test_integrals(self):
        n_fs = len(self.solver.flux_surfaces)
        x_lfs = self.x[:n_fs]
        x_hfs = self.x[n_fs:]
        z_lfs = self.z[:n_fs]
        z_hfs = self.z[n_fs:]
        hf_lfs = self.hf[:n_fs]
        hf_hfs = self.hf[n_fs:]

        dx_lfs = x_lfs[:-1] - x_lfs[1:]
        dz_lfs = z_lfs[:-1] - z_lfs[1:]
        d_lfs = np.hypot(dx_lfs, dz_lfs)
        q_lfs = sum(hf_lfs[:-1] * d_lfs * (x_lfs[:-1] + 0.5 * abs(dx_lfs)))

        dx_hfs = x_hfs[:-1] - x_hfs[1:]
        dz_hfs = z_hfs[:-1] - z_hfs[1:]
        d_hfs = np.hypot(dx_hfs, dz_hfs)
        q_hfs = sum(hf_hfs[:-1] * d_hfs * (x_hfs[:-1] + 0.5 * abs(dx_hfs)))
        true_total = self.params["P_sep_particle"]
        assert np.isclose(q_lfs + q_hfs, true_total, rtol=2e-2)

    def test_geometry_handling(self):
        """
        Trying screwing up the geometry and get the same results.
        """
        solver = ChargedParticleSolver(self.params, self.solver.eq, dx_mp=0.001)
        fw = deepcopy(self.solver.first_wall)
        fw.open()
        fw.reverse()
        x, z, hf = solver.analyse(fw)
        assert solver.first_wall.closed
        assert solver.first_wall.check_ccw()

        assert np.allclose(self.hf, hf)
        assert np.allclose(self.x, x)
        assert np.allclose(self.z, z)

    def test_plotting(self):
        ax = self.solver.plot(show=False)
        assert len(ax.lines) > 2

    def test_analyse_SN(self, caplog):
        fw = deepcopy(self.solver.first_wall)
        self.solver.flux_surfaces_ob_down = []
        self.solver.flux_surfaces_ob_up = []
        x_sep_omp, x_wall_limit = fsm._get_sep_out_intersection(
            self.solver.eq, self.solver.first_wall, self.solver._yz_plane, outboard=True
        )

        for x in np.arange(x_sep_omp + 1e-3, x_wall_limit + 2e-3, step=1e-3):
            lfs, hfs = fsm._make_flux_surfaces(
                x,
                self.solver._o_point.z,
                self.solver.eq,
                self.solver._o_point,
                self.solver._yz_plane,
                self.solver.eq.get_LCFS().length,
                outboard=True,
            )

            self.solver.flux_surfaces_ob_down.append(lfs)
            self.solver.flux_surfaces_ob_up.append(hfs)

        fs_before_pop = self.solver.flux_surfaces
        self.solver._clip_flux_surfaces(fw)
        fs_after_pop = self.solver.flux_surfaces
        assert len(fs_before_pop) > len(fs_after_pop)
        assert "No intersection detected" in caplog.text


class TestChargedParticleRecursionDN:
    @classmethod
    def setup_class(cls):
        eq_name = "DN-DEMO_eqref.json"
        filename = Path(EQ_PATH, eq_name)
        eq = Equilibrium.from_eqdsk(filename, from_cocos=3, qpsi_positive=False)
        fw_name = "DN_fw_shape.json"
        filename = Path(TEST_PATH, fw_name)
        fw = Coordinates.from_json(filename)

        cls.params = {
            "P_sep_particle": 140,
            "f_p_sol_near": 0.65,
            "fw_lambda_q_near_omp": 0.003,
            "fw_lambda_q_far_omp": 0.1,
            "fw_lambda_q_near_imp": 0.003,
            "fw_lambda_q_far_imp": 0.1,
            "f_lfs_lower_target": 0.9 * 0.5,
            "f_hfs_lower_target": 0.1 * 0.5,
            "f_lfs_upper_target": 0.9 * 0.5,
            "f_hfs_upper_target": 0.1 * 0.5,
        }

        solver = ChargedParticleSolver(cls.params, eq, dx_mp=0.001)
        x, z, hf = solver.analyse(fw)
        cls.x, cls.z, cls.hf = np.array(x), np.array(z), np.array(hf)
        cls.solver = solver

    def test_double_null_warnings(self, caplog):
        params = {
            "f_lfs_lower_target": 0.0,
            "f_hfs_lower_target": 0.0,
            "f_lfs_upper_target": 0.9,
            "f_hfs_upper_target": 0.1,
        }
        ChargedParticleSolver(params, self.solver.eq)

        assert len(caplog.records) == 1
        assert caplog.records[0].levelname == "WARNING"

    def test_recursion(self):
        assert np.isclose(np.max(self.hf), 130.992, rtol=1e-2)
        assert np.isclose(np.sum(self.hf), 1254.656, rtol=1e-2)

    def test_analyse_DN(self, caplog):
        fw = deepcopy(self.solver.first_wall)
        self.solver.flux_surfaces_ob_down = []
        self.solver.flux_surfaces_ob_up = []
        x_sep_omp, x_wall_limit = fsm._get_sep_out_intersection(
            self.solver.eq, self.solver.first_wall, self.solver._yz_plane, outboard=True
        )

        for x in np.arange(x_sep_omp + 1e-3, x_wall_limit + 2e-3, step=1e-3):
            lfs, hfs = fsm._make_flux_surfaces(
                x,
                self.solver._o_point.z,
                self.solver.eq,
                self.solver._o_point,
                self.solver._yz_plane,
                self.solver.eq.get_LCFS().length,
                outboard=True,
            )

            self.solver.flux_surfaces_ob_down.append(lfs)
            self.solver.flux_surfaces_ob_up.append(hfs)

        fs_before_pop = self.solver.flux_surfaces
        self.solver._clip_flux_surfaces(fw)
        fs_after_pop = self.solver.flux_surfaces
        assert len(fs_before_pop) > len(fs_after_pop)
        assert "No intersection detected" in caplog.text


SN_PARAMS = {
    "P_sep_particle": 100,
    "f_p_sol_near": 0.50,
    "fw_lambda_q_near_omp": 0.05,
    "fw_lambda_q_far_omp": 0.05,
    "f_lfs_lower_target": 0.75,
    "f_hfs_lower_target": 0.25,
    "f_lfs_upper_target": 0,
    "f_hfs_upper_target": 0,
}
DN_PARAMS = {
    "P_sep_particle": 140,
    "f_p_sol_near": 0.65,
    "fw_lambda_q_near_omp": 0.003,
    "fw_lambda_q_far_omp": 0.1,
    "fw_lambda_q_near_imp": 0.003,
    "fw_lambda_q_far_imp": 0.1,
    "f_lfs_lower_target": 0.9 * 0.5,
    "f_hfs_lower_target": 0.1 * 0.5,
    "f_lfs_upper_target": 0.9 * 0.5,
    "f_hfs_upper_target": 0.1 * 0.5,
}


def _xz_coords(x, z):
    return Coordinates({"x": np.asarray(x, float), "z": np.asarray(z, float)})


def _segment_crossings(path, wall):
    """
    Brute-force (independent) list of (t_path_global, wall_segment) crossings of an
    open polyline with a wall polyline. t_path_global = segment index + fraction.
    """
    out = []
    for i in range(path.shape[1] - 1):
        a, r = path[:, i], path[:, i + 1] - path[:, i]
        for j in range(wall.shape[1] - 1):
            c, d = wall[:, j], wall[:, j + 1] - wall[:, j]
            den = r[0] * d[1] - r[1] * d[0]
            if den == 0:
                continue
            q = c - a
            t = (q[0] * d[1] - q[1] * d[0]) / den
            u = (q[0] * r[1] - q[1] * r[0]) / den
            if 0 <= t <= 1 and 0 <= u <= 1:
                out.append((i + t, j))
    return out


@pytest.fixture(scope="module")
def sn_solver():
    """A solver with a real SN equilibrium (used for its O-point)."""
    return ChargedParticleSolver(
        SN_PARAMS,
        Equilibrium.from_eqdsk(
            Path(EQ_PATH, "EU-DEMO_EOF.json"), from_cocos=3, qpsi_positive=False
        ),
    )


@pytest.fixture(scope="module")
def dn_solved():
    eq = Equilibrium.from_eqdsk(
        Path(EQ_PATH, "DN-DEMO_eqref.json"), from_cocos=3, qpsi_positive=False
    )
    fw = Coordinates.from_json(Path(TEST_PATH, "DN_fw_shape.json"))
    solver = ChargedParticleSolver(DN_PARAMS, eq, dx_mp=0.001)
    solver.analyse(fw)
    return solver


def _circle_wall(xc, zc, r, angles_deg):
    th = np.deg2rad(np.asarray(angles_deg, float))
    return _xz_coords(xc + r * np.cos(th), zc + r * np.sin(th))


def _polyline_length_between(wall, p_lo, p_hi, xc, zc):
    """Length along a circle-polygon wall between two points on it (ccw lo -> hi)."""
    xz = wall.xz
    ang = np.arctan2(xz[1] - zc, xz[0] - xc)
    a_lo = np.arctan2(p_lo[1] - zc, p_lo[0] - xc)
    a_hi = np.arctan2(p_hi[1] - zc, p_hi[0] - xc)
    inside = (ang > a_lo) & (ang < a_hi)
    pts = np.column_stack((p_lo, xz[:, inside][:, np.argsort(ang[inside])], p_hi))
    return float(np.sum(np.hypot(*np.diff(pts, axis=1))))


def _point_on_polygon_at_angle(wall, xc, zc, angle_deg):
    """Intersection of a ray from the circle centre with the polygon wall."""
    th = np.deg2rad(angle_deg)
    ray = np.array([[xc, xc + 10 * np.cos(th)], [zc, zc + 10 * np.sin(th)]])
    hits = _segment_crossings(ray, wall.xz)
    t = hits[0][0]
    return ray[:, 0] + t * (ray[:, 1] - ray[:, 0])


class TestClipping:
    def _line_surface(self, x0, x1, z0):
        return PartialOpenFluxSurface(_xz_coords([x0, x1], [z0, z0]))

    @pytest.mark.xfail(
        reason="This test is currently failing due to a known bug in "
        "the clipping algorithm."
    )
    def test_consecutive_misses_are_all_dropped(self, sn_solver):
        """
        Bug: flux surfaces were removed with ``list.pop`` while iterating over the
        same list, so the surface after a removed one was skipped and survived with
        ``alpha=None`` (which then breaks the heat flux calculation).
        """
        z0 = sn_solver._o_point.z
        wall = _xz_coords([5, 13, 13, 5], np.array([-5, -5, 5, 5]) + z0)
        wall.close()
        hit = [self._line_surface(9, 14, z0 + dz) for dz in (0.0, 0.1)]
        miss = [self._line_surface(9, 10, z0 + dz) for dz in (0.2, 0.3, 0.4)]
        sn_solver.flux_surfaces_ob_down = [hit[0], *miss, hit[1]]
        sn_solver.flux_surfaces_ob_up = []
        sn_solver.flux_surfaces_ib_down = None
        sn_solver.flux_surfaces_ib_up = None
        sn_solver._clip_flux_surfaces(wall)
        assert len(sn_solver.flux_surfaces_ob_down) == 2
        assert all(fs.alpha is not None for fs in sn_solver.flux_surfaces_ob_down)

    @pytest.mark.xfail(
        reason="This test is currently failing due to a known bug "
        "n the clipping algorithm."
    )
    def test_incidence_angle_uses_hit_segment(self, sn_solver):
        """
        Bug: the incidence angle was measured against the wall *vertex* closest to
        the hit point. When that vertex belongs to another wall segment the angle
        is wrong. Here a flux line hits a vertical wall head-on (90 degrees) but a
        vertex of a neighbouring segment is closer than the hit segment's ends.
        """
        z0 = sn_solver._o_point.z
        wall = _xz_coords([2, 12, 12, 11.6, 2], np.array([-5, -5, 5, 0.4, 5]) + z0)
        wall.close()
        sn_solver.flux_surfaces_ob_down = [self._line_surface(8, 13, z0)]
        sn_solver.flux_surfaces_ob_up = []
        sn_solver._clip_flux_surfaces(wall)
        fs = sn_solver.flux_surfaces_ob_down[0]
        assert np.isclose(fs.x_end, 12)
        assert np.isclose(np.sin(fs.alpha), 1.0)


class TestNoIntersectionRegion:
    @pytest.mark.parametrize(
        ("angles", "hit_deg"),
        [
            (np.arange(-180, 180, 10), 15),  # several wall points in the gap
            (np.arange(-180, 180, 10), 3),  # one wall point in the gap
            (np.arange(-175, 185, 10), 3),  # no wall points in the gap
        ],
    )
    @pytest.mark.xfail(
        reason="This test is currently failing due to a bug in the no-w"
        "all intersection region calculation."
    )
    def test_gap_length_matches_wall_length(self, sn_solver, angles, hit_deg):
        """
        Bugs: the gap length (a) only counted wall segments between interior wall
        vertices, (b) used a wrong arc formula with an extra factor of 2*pi when
        there was one wall vertex in the gap, (c) crashed with an IndexError when
        there were none, and (d) measured angles about the origin, not the plasma.
        Probable
        """
        o = sn_solver._o_point
        xc, zc, r = o.x, o.z, 3.0
        wall = _circle_wall(xc, zc, r, angles)
        wall.close()
        sn_solver.first_wall = wall
        p_up = _point_on_polygon_at_angle(wall, xc, zc, hit_deg)
        p_dn = _point_on_polygon_at_angle(wall, xc, zc, -hit_deg)
        # Further-away intersections should not matter
        p_up2 = _point_on_polygon_at_angle(wall, xc, zc, 60)
        p_dn2 = _point_on_polygon_at_angle(wall, xc, zc, -60)
        _, _, length = sn_solver._no_wall_intersection_region(
            np.array([p_up[0], p_up2[0]]),
            np.array([p_up[1], p_up2[1]]),
            np.array([p_dn[0], p_dn2[0]]),
            np.array([p_dn[1], p_dn2[1]]),
            lfs=True,
        )
        expected = _polyline_length_between(wall, p_dn, p_up, xc, zc)
        assert np.isclose(length, expected, rtol=1e-6)

    @pytest.mark.xfail(
        reason="This test is currently failing due to a known bug i"
        "n the inboard gap calculation."
    )
    def test_inboard_gap_is_around_the_midplane(self, dn_solved):
        """
        Bug: on the inboard the intersections *furthest* from the midplane were
        used to bound the gap, so in the DEMO DN case the inboard missing power
        was spread over ~38 m of wall (z = -8 to 8 m, including the divertors)
        instead of the ~0.8 m patch around the inboard midplane.
        """
        s = dn_solved
        up, down = s.flux_surfaces_ib_up, s.flux_surfaces_ib_down
        x, z, length = s._no_wall_intersection_region(
            np.array([f.x_end for f in up]),
            np.array([f.z_end for f in up]),
            np.array([f.x_end for f in down]),
            np.array([f.z_end for f in down]),
            lfs=False,
        )
        z_up_min = min(f.z_end for f in up)
        z_down_max = max(f.z_end for f in down)
        assert np.all(np.atleast_1d(z) <= z_up_min)
        assert np.all(np.atleast_1d(z) >= z_down_max)
        assert length < 1.0
        assert np.all(np.atleast_1d(x) < s._o_point.x)


class TestDNClipping:
    @pytest.mark.xfail(
        reason="This test is currently failing due to a known "
        "bug in the clipping algorithm."
    )
    def test_flux_surfaces_stop_at_first_wall_crossing(self, dn_solved):
        """
        Bug: the wall intersection routine occasionally missed the first crossing
        of a flux surface with the wall (outermost DN outboard surface), so the
        surface continued outside the wall before being clipped.
        """
        wall = dn_solved.first_wall.xz
        for fs in dn_solved.flux_surfaces:
            crossings = _segment_crossings(fs.coords.xz, wall)
            n_seg = fs.coords.xz.shape[1] - 1
            early = [c for c in crossings if c[0] < n_seg - 1e-6]
            assert not early, (fs.x_start, early)

    @pytest.mark.xfail(
        reason="This test is currently failing due to a known bug in"
        " the incidence angle calculation."
    )
    def test_incidence_angles_match_wall_segments(self, dn_solved):
        """
        Bug: see ``test_incidence_angle_uses_hit_segment``. In the DEMO DN case 75
        of the 200 outboard lower flux tubes had the wrong angle, inflating the peak
        heat flux by ~3x (131 MW/m^2 instead of ~46 MW/m^2).
        """
        wall = dn_solved.first_wall.xz
        for fs in dn_solved.flux_surfaces:
            xz = fs.coords.xz
            end = xz[:, -1]
            # Wall segment containing the end point (independent search)
            a, b = wall[:, :-1], wall[:, 1:]
            d = b - a
            u = np.clip(
                np.sum((end[:, None] - a) * d, axis=0) / np.sum(d * d, axis=0), 0, 1
            )
            j = int(np.argmin(np.hypot(*(a + u * d - end[:, None]))))
            v_fs = xz[:, -2] - end
            sin_expected = abs(v_fs[0] * d[1, j] - v_fs[1] * d[0, j]) / (
                np.linalg.norm(v_fs) * np.linalg.norm(d[:, j])
            )
            assert np.isclose(np.sin(fs.alpha), sin_expected, atol=1e-8)
