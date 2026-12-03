# SPDX-FileCopyrightText: 2021-present M. Coleman, J. Cook, F. Franza
# SPDX-FileCopyrightText: 2021-present I.A. Maione, S. McIntosh
# SPDX-FileCopyrightText: 2021-present J. Morris, D. Short
#
# SPDX-License-Identifier: LGPL-2.1-or-later
"""Functions to present the results prettily
(Including both printed/logged texts and images)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, cast

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import openmc
from matplotlib.cm import ScalarMappable
from tabulate import tabulate

from bluemira.base.constants import raw_uc
from bluemira.base.look_and_feel import bluemira_debug, bluemira_print
from bluemira.base.parameter_frame._frame import ParameterFrame
from bluemira.base.parameter_frame._parameter import Parameter
from bluemira.plasma_physics.reactions import E_DT_fusion
from bluemira.radiation_transport.neutronics.constants import (
    FE_DPA_THRESHOLD_EV,
    get_dpa_coefficients,
)
from bluemira.utilities.tools import numpy_to_vtk

if TYPE_CHECKING:
    import numpy.typing as npt
    import pandas as pd
    from tokamak_neutron_source import TokamakNeutronSource

    from bluemira.codes.openmc.make_csg import CellStage
    from bluemira.radiation_transport.neutronics.zero_d_neutronics import (
        ZeroDNeutronicsResult,
    )


MEAN_W = "mean(W)"
FLUX_UNIT = "flux (m^-2)"


def _get_std_dev_iloc(df):
    return df["std. dev."].iloc[0] if "std. dev." in df else 0


def _get_std_dev_numpy(df):
    return df["std. dev."].to_numpy() if "std. dev." in df else 0


def get_percent_err(row):
    """
    Calculate a percentage error to the required row,
    assuming cells had been filled out.

    Parameters
    ----------
    row: pd.Series object
        It should have the "mean" and "std. dev."
        row['mean']: float
        row['std. dev.']: float

    Returns
    -------
    fractional_error: float

    Usage
    -----
    dataframe.apply(get_percent_err),
    where dataframe must have one row named "std. dev." and another named "mean".
    """
    # if percentage error > 1E7:)
    std_dev = row.get("std. dev.", 0)
    if np.isclose(row["mean"], 0.0, rtol=0.0, atol=std_dev / 100000):
        return np.nan
    # else: normal mode of operation: divide std by mean, then multiply by 100.
    return std_dev / row["mean"] * 100.0


class OpenMCResultBase:
    """Base class for openmc results"""

    @staticmethod
    def _load_dataframe_from_statepoint(
        statepoint: openmc.StatePoint, tally_name: str
    ) -> pd.DataFrame:
        return statepoint.get_tally(name=tally_name).get_pandas_dataframe()

    @staticmethod
    def _convert_dict_contents(
        dataset: dict[int, dict[str, float | str] | list[str] | npt.ArrayLike],
    ):
        for k, v in dataset.items():
            vals = list(v.values()) if isinstance(v, dict) else np.asarray(v)
            dataset[k] = (
                cast("list[str]", vals) if isinstance(vals[0], str) else np.asarray(vals)
            )
        return dataset

    @staticmethod
    def dt_neuton_power(src_triton_rate):
        """Calculate dt neutron power"""
        return 0.8 * E_DT_fusion() * src_triton_rate

    @staticmethod
    def energy_multiplication(dt_neutron_power, total_power):
        """Calculate energy multiplication"""
        return total_power / dt_neutron_power

    @staticmethod
    def multiplication_power(energy_multiplication, dt_neutron_power):
        """Calculate multiplication power"""
        return (energy_multiplication - 1.0) * dt_neutron_power

    @classmethod
    def _load_filter_power_err(
        cls, statepoint, src_rate: float, filter_name: str
    ) -> tuple[float, float]:
        """
        Power is initially loaded as eV/source particle. To convert to Watt, we need the
        source particle rate.

        Parameters
        ----------
        filter_name:
            the literal name that was used in tallying.py to refer to this tally.
        src_rate:
            source particle rate.

        Returns
        -------
        power:
            The total power [W].
        errors:
            The absolute error on the total power [W]. RMS of errors from each cell.
        """
        df = cls._load_dataframe_from_statepoint(statepoint, filter_name)
        powers = raw_uc(df["mean"].to_numpy() * src_rate, "eV/s", "W")
        errors = raw_uc(_get_std_dev_numpy(df) * src_rate, "eV/s", "W")
        return powers.sum(), np.sqrt((errors**2).sum())

    @classmethod
    def _load_tbr(cls, statepoint, source_rate: float, source_triton_rate: float):
        """
        Load the TBR value and uncertainty.

        Returns
        -------
        mean:
            average TBR, i.e. average (n,Xt) per source particle.
        error:
            absolute error, but since the table is only 1 row long, we can turn the array
            into a float by .sum().
        """
        scale = source_rate / source_triton_rate
        tbr_df = cls._load_dataframe_from_statepoint(statepoint, "TBR")
        # Single tally, so std dev scales linearly

        return scale * tbr_df["mean"].iloc[0], scale * _get_std_dev_iloc(tbr_df)


@dataclass
class OpenMCCSGResult(OpenMCResultBase):
    """
    Class that looks opens up the openmc universe from the statepoint file,
        so that the dataframes containing the relevant results
        can be generated and reformatted by its methods.
    """

    tbr: float
    tbr_err: float
    e_mult: float
    e_mult_err: float
    heating: dict
    blanket_power: float
    blanket_power_err: float
    divertor_power: float
    divertor_power_err: float
    vessel_power: float
    vessel_power_err: float
    total_power: float
    total_power_err: float
    mult_power: float

    fluxes: dict
    damage: dict

    universe: openmc.Universe

    src_rate: float
    statepoint: openmc.StatePoint
    statepoint_file: Path
    cell_names: dict
    cell_vols: dict  # [m^3]
    mat_names: dict
    peak_bb_fe_damage: float | None = None
    peak_bb_fe_damage_err: float | None = None

    photon_heat_flux: dict | None = None
    """Photon heat flux"""

    cell_arrays: CellStage | None = None
    """None for mcio workflow for now"""

    @classmethod
    def from_run(
        cls,
        universe: openmc.Universe,
        src_rate: float,
        src_triton_rate: float,
        statepoint_file: Path,
        cell_arrays: CellStage | None = None,
    ):
        """Create results class from run statepoint"""
        # Create cell and material name dictionaries to allow easy mapping to dataframe
        cell_names = {}
        mat_names = {}
        for cell_id, _cell in universe.cells.items():
            cell_names[cell_id] = _cell.name
            if _cell.fill is not None:  # if this cell is not a void
                mat_names[_cell.fill.id] = _cell.fill.name

        # Creating cell volume dictionary to allow easy mapping to dataframe
        # provided by openmc in cm^3, but we want to save it in m^3
        cell_vols = {
            cell_id: raw_uc(universe.cells[cell_id].volume, "cm^3", "m^3")
            if isinstance(universe.cells[cell_id].volume, float)
            else None
            for cell_id in universe.cells
        }

        # Loads up the output file from the simulation
        statepoint = openmc.StatePoint(statepoint_file.as_posix())
        tbr, tbr_err = cls._load_tbr(statepoint, src_rate, src_triton_rate)
        blanket_power, blanket_power_err = cls._load_filter_power_err(
            statepoint, src_rate, "breeding blanket power"
        )
        divertor_power, divertor_power_err = cls._load_filter_power_err(
            statepoint, src_rate, "divertor power"
        )
        vessel_power, vessel_power_err = cls._load_filter_power_err(
            statepoint, src_rate, "vacuum vessel power"
        )
        # TODO @CoronelBuendia: fix power to reinclude other components
        # 4353
        _fusion_power, _fusion_power_err = cls._load_filter_power_err(
            statepoint, src_rate, "total power"
        )
        # MC: There is power in the TF + CS, and probably the radiation shield
        # that I am ignoring here. Perhaps worth adding filters for these
        total_power = blanket_power + divertor_power + vessel_power
        total_power_err = blanket_power_err + divertor_power_err + vessel_power_err

        dt_n_power = cls.dt_neuton_power(src_triton_rate)
        e_mult = cls.energy_multiplication(dt_n_power, total_power)
        e_mult_err = cls.energy_multiplication(dt_n_power, total_power_err)
        mult_power = cls.multiplication_power(e_mult, dt_n_power)
        all_fluxes = cls._load_fluxes(statepoint, cell_names, cell_vols, src_rate)

        if cell_arrays is not None:
            damage = cls._load_damage(
                statepoint, cell_names, cell_vols, cell_arrays, src_rate
            )

            max_dmg_arg = np.argmax(damage["blanket damage"]["dpa/fpy"])
            peak_bb_fe_damage = damage["blanket damage"]["dpa/fpy"][max_dmg_arg]
            peak_bb_fe_damage_err = damage["blanket damage"]["%err."][max_dmg_arg]
        else:
            # TODO @athoynilimanew: damage post-processing for MCIO workflow. # noqa: TD003
            damage = {}
            peak_bb_fe_damage = None
            peak_bb_fe_damage_err = None

        return cls(
            universe=universe,
            cell_arrays=cell_arrays,
            src_rate=src_rate,
            statepoint_file=statepoint_file,
            statepoint=statepoint,
            cell_names=cell_names,
            cell_vols=cell_vols,
            mat_names=mat_names,
            damage=damage,
            tbr=tbr,
            tbr_err=tbr_err,
            e_mult=e_mult,
            e_mult_err=e_mult_err,
            heating=cls._load_heating(statepoint, mat_names, src_rate),
            total_power=total_power,
            total_power_err=total_power_err,
            blanket_power=blanket_power,
            blanket_power_err=blanket_power_err,
            divertor_power=divertor_power,
            divertor_power_err=divertor_power_err,
            vessel_power=vessel_power,
            vessel_power_err=vessel_power_err,
            fluxes=all_fluxes,
            mult_power=mult_power,
            peak_bb_fe_damage=peak_bb_fe_damage,
            peak_bb_fe_damage_err=peak_bb_fe_damage_err,
            # TODO @CoronelBuendia: Turn back on
            # 4352
            photon_heat_flux=None,  # cls._load_photon_heat_flux(
            # statepoint, cell_names, cell_vols, src_rate
            # ),
        )

    @staticmethod
    def _load_volume_calculation_from_file(
        volume_file_path: Path, cell_names: list[str]
    ):
        """
        Load the volume file to record as volume information.

        Parameters
        ----------
        volume_file_path:
            filepath to volume
        cell_names:
            indicative names to print.
        """
        if volume_file_path.is_file():
            vol_results = openmc.VolumeCalculation.from_hdf5(volume_file_path)
            vols = vol_results.volumes
            ids = list(vols.keys())
            cell_volumes = {
                "cell": ids,
                "cell_names": [cell_names[i] for i in ids],
                "Stochastic Volumes": list(raw_uc(list(vols.values()), "cm^3", "m^3")),
            }

        else:
            bluemira_debug("No volume file found")
            vol_results = None
            cell_volumes = None

        return vol_results, cell_volumes

    @classmethod
    def _load_heating(cls, statepoint, mat_names, src_rate):
        """Load the heating (sorted by material) dataframe"""
        # mean and std. dev. are given in eV per source particle,
        # so we don't need to show them to the user.
        # TODO @CoronelBuendia: do we want total power or total power in known materials
        # 4353
        heating_df = cls._load_dataframe_from_statepoint(
            statepoint, "total power in known materials"
        )
        heating_df["material_name"] = heating_df["material"].map(mat_names)
        heating_df["mean(W)"] = raw_uc(
            heating_df["mean"].to_numpy() * src_rate, "eV/s", "W"
        )
        heating_df["err."] = raw_uc(
            _get_std_dev_numpy(heating_df) * src_rate, "eV/s", "W"
        )
        heating_df["%err."] = heating_df.apply(get_percent_err, axis=1)
        # rearrange dataframe into this desired order
        heating_df = heating_df[
            ["material", "material_name", "nuclide", "mean(W)", "err.", "%err."]
        ]
        hdf = heating_df.to_dict()
        return cls._convert_dict_contents(hdf)

    @classmethod
    def _load_fluxes(cls, statepoint, cell_names, cell_vols, src_rate):
        """Load the neutron fluxes dataframe."""
        flux_df = cls._load_dataframe_from_statepoint(
            statepoint, "neutron flux in every cell"
        )  # this loads the track length per cell, given in [particle-cm].
        flux_df["cell_name"] = flux_df["cell"].map(cell_names)
        flux_df["vol (m^3)"] = flux_df["cell"].map(cell_vols)
        flux_df["flux (m^-2)"] = (
            raw_uc(flux_df["mean"].to_numpy(), "cm", "m")
            * src_rate
            / flux_df["vol (m^3)"]
        )
        flux_df["%err."] = flux_df.apply(get_percent_err, axis=1)

        flux_df = flux_df[
            [
                "cell",
                "cell_name",
                "particle",
                "nuclide",
                "vol (m^3)",
                "flux (m^-2)",
                "%err.",
            ]
        ]
        return cls._convert_dict_contents(flux_df.to_dict())

    @classmethod
    def _load_damage(cls, statepoint, cell_names, cell_vols, cell_arrays, src_rate):
        """
        Load the damage-energy tally dataframe, post-process them until we get:
        - Fe damage rate for the FW
        - Fe damage rate behind the FW
        - Cu damage rate in the divertor
        - Fe damage rate in the VV

        """
        all_damages = cls._load_dataframe_from_statepoint(statepoint, "damage")
        all_damages["cell_names"] = all_damages["cell"].map(cell_names)
        all_damages["vol (m^3)"] = all_damages["cell"].map(cell_vols)
        # volume integrated damage rate
        all_damages["damage (eV)/fpy"] = all_damages["mean"] * raw_uc(
            src_rate, "1/s", "1/yr"
        )
        all_damages["%err."] = all_damages.apply(get_percent_err, axis=1)
        density_g_cc, molar_mass_g = {}, {}
        for cell in cell_arrays.cells:
            if cell.fill:
                density_g_cc[cell.id] = cell.fill.density
                molar_mass_g[cell.id] = cell.fill.average_molar_mass
            else:
                density_g_cc[cell.id] = 0.0
                molar_mass_g[cell.id] = 0.0
        all_damages["density (g/cc)"] = all_damages["cell"].map(density_g_cc)
        all_damages["molar mass (g)"] = all_damages["cell"].map(molar_mass_g)

        # Finding all Eurofer cells
        eurofer_mask = dict.fromkeys(all_damages.cell.values, False)
        for cell in cell_arrays.cells:
            if cell.fill and any(("Fe" in nuc.name) for nuc in cell.fill.nuclides):
                eurofer_mask[cell.id] = True
        eurofer_selection = all_damages["cell"].map(eurofer_mask)
        eurofer_damage = cls._add_dpa_column(
            all_damages[eurofer_selection], dpa_threshold_eV=FE_DPA_THRESHOLD_EV
        )

        bb_mask = dict.fromkeys(all_damages.cell.values, False)
        vv_mask = dict.fromkeys(all_damages.cell.values, False)
        div_mask = dict.fromkeys(all_damages.cell.values, False)
        for cell_stack in cell_arrays.blanket:
            for cell in cell_stack[:-1]:
                bb_mask[cell.id] = True
            vv_mask[cell_stack[-1].id] = True
        for cell_stack in cell_arrays.divertor:
            for cell in cell_stack[:-1]:
                div_mask[cell.id] = True
            vv_mask[cell_stack[-1].id] = True
        bb_selection = all_damages["cell"].map(bb_mask)
        vv_selection = all_damages["cell"].map(vv_mask)
        div_selection = all_damages["cell"].map(div_mask)

        bb_damage = cls._add_dpa_column(
            all_damages[bb_selection], dpa_threshold_eV=FE_DPA_THRESHOLD_EV
        )
        vv_damage = cls._add_dpa_column(
            all_damages[vv_selection], dpa_threshold_eV=FE_DPA_THRESHOLD_EV
        )
        div_damage = cls._add_dpa_column(
            all_damages[div_selection],
            dpa_threshold_eV=40,  # Cu is also 40. In fact most metals are 40.
        )
        return {
            "eurofer damage": cls._convert_dict_contents(eurofer_damage.to_dict()),
            "blanket damage": cls._convert_dict_contents(bb_damage.to_dict()),
            "VV damage": cls._convert_dict_contents(vv_damage.to_dict()),
            "divertor damage": cls._convert_dict_contents(div_damage.to_dict()),
        }

    @staticmethod
    def _add_dpa_column(df, dpa_threshold_eV):
        """Add the data for number of atoms and number of displacements, which are then
        used to calculate the DPA/FPY.
        """
        density = df["density (g/cc)"].to_numpy()
        molar_mass = df["molar mass (g)"].to_numpy()
        volume = df["vol (m^3)"].to_numpy()
        damage_eV_fpy = df["damage (eV)/fpy"].to_numpy()

        atoms_per_cc, displacements_per_damage = get_dpa_coefficients(
            density, molar_mass, dpa_threshold_eV
        )
        num_atoms = volume * raw_uc(atoms_per_cc, "1/cm^3", "1/m^3")
        num_displacements = damage_eV_fpy * displacements_per_damage

        # NOTE: Avoid SettingWithCopyWarnings
        df = df.copy()
        df["num_atoms"] = num_atoms
        df["num_displacements"] = num_displacements
        df["dpa/fpy"] = num_displacements / num_atoms
        return df[["cell", "cell_names", "vol (m^3)", "num_atoms", "dpa/fpy", "%err."]]

    @classmethod
    def _load_photon_heat_flux(cls, statepoint, cell_names, cell_vols, src_rate):
        """Load the photon heaat flux dataframe"""
        p_hf_df = cls._load_dataframe_from_statepoint(statepoint, "photon heating")
        p_hf_df["cell_name"] = p_hf_df["cell"].map(cell_names)

        p_hf_df["%err."] = p_hf_df.apply(get_percent_err, axis=1)
        p_hf_df["vol (m^3)"] = p_hf_df["cell"].map(cell_vols)
        p_hf_df["heating (W)"] = photon_heating = raw_uc(
            p_hf_df["mean"].to_numpy() * src_rate, "eV/s", "W"
        )
        p_hf_df["heating std.dev."] = photon_heating_stddev = raw_uc(
            _get_std_dev_numpy(p_hf_df) * src_rate, "eV/s", "W"
        )
        p_hf_df["vol. heating (W/m3)"] = photon_heating / p_hf_df["vol (m^3)"]
        p_hf_df["vol. heating std.dev."] = photon_heating_stddev / p_hf_df["vol (m^3)"]

        # Scaling first wall results by factor to surface results
        surface_total = p_hf_df.loc[
            p_hf_df["cell_name"].str.contains("Surface"), "heating (W)"
        ].sum()
        cell_total = p_hf_df.loc[
            ~p_hf_df["cell_name"].str.contains("Surface"), "heating (W)"
        ].sum()

        surface_factor = surface_total / cell_total
        # in-place modification
        p_hf_df["vol. heating (W/m3)"] = np.where(
            ~p_hf_df["cell_name"].str.contains(
                "Surface"
            ),  # modify the matching entries,
            p_hf_df["heating (W)"] * surface_factor,
            p_hf_df["heating (W)"],  # otherwise leave it unchanged.
        )
        p_hf_df["vol. heating (W/m3)"] = np.where(
            ~p_hf_df["cell_name"].str.contains("Surface"),
            p_hf_df["heating std.dev."] * surface_factor,
            p_hf_df["heating std.dev."],
        )
        p_hf_df["vol. heating (W/m3)"] = np.where(
            ~p_hf_df["cell_name"].str.contains("Surface"),
            p_hf_df["vol. heating (W/m3)"] * surface_factor,
            p_hf_df["vol. heating (W/m3)"],
        )
        p_hf_df["vol. heating (W/m3)"] = np.where(
            ~p_hf_df["cell_name"].str.contains("Surface"),
            p_hf_df["vol. heating std.dev."] * surface_factor,
            p_hf_df["vol. heating std.dev."],
        )
        # DataFrame columns rearrangement
        p_hf_df = p_hf_df[
            [
                "cell",
                "cell_name",
                "particle",
                "nuclide",
                "score",
                "vol (m^3)",
                "heating (W)",
                "heating std.dev.",
                "vol. heating (W/m3)",
                "vol. heating std.dev.",
                "%err.",
            ]
        ]
        p_hf_dict = p_hf_df.to_dict()
        return cls._convert_dict_contents(p_hf_dict)

    def __str__(self):
        """String representation"""
        ret_str = f"TBR\n{self.tbr:.3f}±{self.tbr_err:.3f}"
        for title, data in zip(
            ("Heating (W)", "Photon Heat Flux (W m)"),
            (self.heating, self.photon_heat_flux),
            strict=True,
        ):
            if data is not None:
                ret_str += f"\n{title}\n{self._tabulate(data)}"

        return ret_str

    @staticmethod
    def _tabulate(
        records: dict[str, str | float],
        tablefmt: str = "fancy_grid",
        floatfmt: str = ".3g",
    ) -> str:
        return tabulate(
            zip(*records.values(), strict=False),
            headers=records.keys(),
            tablefmt=tablefmt,
            showindex=False,
            numalign="right",
            floatfmt=floatfmt,
        )


@dataclass
class OpenMCDAGMCResult(OpenMCResultBase):
    """
    Open up the openmc universe from the statepoint file,
    so that the dataframes containing the relevant results
    can be generated and reformatted by its methods.
    """

    tbr: float
    tbr_err: float
    e_mult: float
    e_mult_err: float
    mult_power: float
    src_rate: float

    statepoint: openmc.StatePoint
    statepoint_file: Path

    @classmethod
    def from_run(
        cls,
        universe: openmc.Universe,
        src_rate: float,
        src_triton_rate: float,
        statepoint_file: Path,
    ):
        """Create results class from run statepoint"""
        folder = statepoint_file.parent
        statepoint = openmc.StatePoint(statepoint_file.as_posix())

        # tbr_cell_tally = statepoint.get_tally(name="tbr")
        tbr_mesh_tally = statepoint.get_tally(name="tbr_on_mesh")
        tbr, tbr_err = cls._load_tbr(statepoint, src_rate, src_triton_rate)

        heating_mesh_tally = statepoint.get_tally(name="heating_on_mesh")
        flux_mesh_tally = statepoint.get_tally(name="flux_on_mesh")

        total_power, total_power_err = cls._load_filter_power_err(
            statepoint, src_rate, "heating"
        )
        mesh = tbr_mesh_tally.find_filter(openmc.MeshFilter).mesh
        mesh.write_data_to_vtk(
            filename=Path(folder, "tbr_mesh_mean.vtk").as_posix(),
            datasets={"mean": tbr_mesh_tally.mean},
        )

        model_w = universe.bounding_box.width

        size = int(np.round(heating_mesh_tally.mean.size ** (1 / 3)))

        heating_mesh_mean = heating_mesh_tally.mean.reshape(size, size, size)
        flux_mesh_mean = flux_mesh_tally.mean.reshape(size, size, size)
        scaling = tuple(
            round(t / c) for c, t in zip(heating_mesh_mean.shape, model_w, strict=False)
        )
        # If you want to view only the +ve x half of the tally, uncomment the next line
        # heating_mesh_mean[:, :, heating_mesh_mean.shape[2] // 2 : -1] = 0
        numpy_to_vtk(
            heating_mesh_mean, Path(folder, "heating_mesh_mean").as_posix(), scaling
        )
        numpy_to_vtk(flux_mesh_mean, Path(folder, "flux_mesh_mean").as_posix(), scaling)

        dt_n_power = cls.dt_neuton_power(src_triton_rate)
        e_mult = cls.energy_multiplication(dt_n_power, total_power)
        e_mult_err = cls.energy_multiplication(dt_n_power, total_power_err)
        mult_power = cls.multiplication_power(e_mult, dt_n_power)
        return cls(
            tbr=tbr,
            tbr_err=tbr_err,
            e_mult=e_mult,
            e_mult_err=e_mult_err,
            src_rate=src_rate,
            mult_power=mult_power,
            statepoint_file=statepoint_file,
            statepoint=statepoint,
        )


@dataclass
class OpenMCmcioCSGResult(OpenMCResultBase):
    """Results extracted from an MCIO-generated OpenMC CSG model."""

    tbr: float
    tbr_err: float

    e_mult: float
    e_mult_err: float
    mult_power: float

    power: dict
    fluxes: dict

    universe: openmc.Universe
    src_rate: float
    statepoint: openmc.StatePoint
    statepoint_file: Path

    model: openmc.Model

    cell_names: dict
    cell_vols: dict
    mat_names: dict

    @classmethod
    def from_run(
        cls,
        universe: openmc.Universe,
        src_rate: float,
        src_triton_rate: float,
        statepoint_file: Path,
        model: openmc.Model,
    ):
        """
        Create results from an MCIO OpenMC statepoint.

        Raises
        ------
        ValueError
            if total_power heating tally is missing
        """
        cell_names = {cell_id: cell.name for cell_id, cell in universe.cells.items()}

        mat_names = {
            cell.fill.id: cell.fill.name
            for cell in universe.cells.values()
            if cell.fill is not None
        }

        cell_vols = {
            cell_id: raw_uc(cell.volume, "cm^3", "m^3")
            if isinstance(cell.volume, float)
            else None
            for cell_id, cell in universe.cells.items()
        }

        statepoint = openmc.StatePoint(statepoint_file.as_posix())

        tbr, tbr_err = cls._load_tbr(statepoint, src_rate, src_triton_rate)

        power = {}
        fluxes = {}

        total_power = None
        total_power_err = None

        for tally in statepoint.tallies.values():
            df = tally.get_pandas_dataframe()
            scores = tally.scores

            if "heating" in scores:
                df["mean(W)"] = raw_uc(df["mean"].to_numpy() * src_rate, "eV/s", "W")
                df["err.(W)"] = raw_uc(_get_std_dev_numpy(df) * src_rate, "eV/s", "W")

                power[tally.name] = cls._convert_dict_contents(df.to_dict())

                if tally.name == "total_power":
                    total_power = df["mean(W)"].sum()
                    total_power_err = np.sqrt((df["err.(W)"] ** 2).sum())

            elif "flux" in scores:
                df["cell_name"] = df["cell"].map(cell_names)
                df["vol (m^3)"] = df["cell"].map(cell_vols)

                df["flux (m^-2)"] = (
                    raw_uc(df["mean"].to_numpy(), "cm", "m") * src_rate / df["vol (m^3)"]
                )

                df["%err."] = df.apply(get_percent_err, axis=1)

                fluxes[tally.name] = cls._convert_dict_contents(df.to_dict())

        if total_power is None:
            raise ValueError(
                "The total_power heating tally is missing from the statepoint."
            )

        dt_n_power = cls.dt_neuton_power(src_triton_rate)

        e_mult = cls.energy_multiplication(dt_n_power, total_power)

        e_mult_err = cls.energy_multiplication(dt_n_power, total_power_err)

        mult_power = cls.multiplication_power(e_mult, dt_n_power)

        return cls(
            universe=universe,
            src_rate=src_rate,
            statepoint_file=statepoint_file,
            statepoint=statepoint,
            model=model,
            cell_names=cell_names,
            cell_vols=cell_vols,
            mat_names=mat_names,
            tbr=tbr,
            tbr_err=tbr_err,
            e_mult=e_mult,
            e_mult_err=e_mult_err,
            mult_power=mult_power,
            power=power,
            fluxes=fluxes,
        )

    @staticmethod
    def get_cell_tally_data(tally):
        """
        Extract cell IDs and mean values from a CellFilter tally.

        Returns
        -------
        tuple[list[int], np.ndarray]
            Cell IDs and corresponding mean tally values.

        Raises
        ------
        ValueError
            If the tally does not contain a CellFilter or the number
            of cell IDs and values does not match.
        """
        cell_filter = tally.find_filter(openmc.CellFilter)

        if cell_filter is None:
            raise ValueError(f"Tally '{tally.name}' does not contain a CellFilter.")

        cell_ids = [int(b[0] if isinstance(b, tuple) else b) for b in cell_filter.bins]

        values = tally.get_values(scores=[tally.scores[0]], value="mean").flatten()

        if len(cell_ids) != len(values):
            raise ValueError(f"Tally '{tally.name}': mismatched cell IDs and values.")

        return cell_ids, values

    @staticmethod
    def get_cell_volumes(cell_vols, cell_ids):
        """
        Retrieve existing cell volumes.

        Returns
        -------
        :
            Cell volumes in m3.

        Raises
        ------
        ValueError
            If requested cell volumes are missing or invalid.
        """
        missing = [cid for cid in cell_ids if cid not in cell_vols]

        if missing:
            raise ValueError(f"Volume results missing for cells: {missing}")

        volumes = {cid: cell_vols[cid] for cid in cell_ids}

        invalid = [
            cid
            for cid, volume in volumes.items()
            if volume is None or not np.isfinite(volume) or volume <= 0
        ]

        if invalid:
            raise ValueError(f"Invalid volume results for cells: {invalid}")

        return volumes

    def plot_xz_tally(
        self, cell_ids, values, filename, title, units, cmap_name, pixels=1600
    ):
        """
        Plot cell tally values directly onto XZ CSG geometry.

        Raises
        ------
        ValueError
            If the length of tally values and cell IDs are different.
        """
        output_dir = self.statepoint_file.parent
        output_dir.mkdir(parents=True, exist_ok=True)

        cells = self.model.geometry.get_all_cells()

        cell_ids = np.asarray(cell_ids, dtype=int).ravel()
        values = np.asarray(values, dtype=float).ravel()

        if len(cell_ids) != len(values):
            raise ValueError(
                f"Number of cell IDs ({len(cell_ids)}) does not match "
                f"number of tally values ({len(values)})."
            )

        positive = values[np.isfinite(values) & (values > 0)]

        colours = dict.fromkeys(cells.values(), (200, 200, 200))

        norm = None
        cmap = None

        if positive.size:
            vmin = positive.min()
            vmax = positive.max()

            if np.isclose(vmin, vmax):
                vmax = vmin * 10.0

            norm = mcolors.LogNorm(vmin=vmin, vmax=vmax)
            cmap = plt.get_cmap(cmap_name)

        for cell_id, value in zip(cell_ids, values, strict=True):
            if norm is not None and np.isfinite(value) and value > 0:
                rgb = tuple(round(channel * 255) for channel in cmap(norm(value))[:3])
            else:
                rgb = (200, 200, 200)

            colours[cells[cell_id]] = rgb

        plot = openmc.Plot()
        plot.basis = "xz"
        plot.origin = (0.0, 0.0, 0.0)
        plot.width = (3000.0, 3000.0)
        plot.pixels = (pixels, pixels)
        plot.color_by = "cell"
        plot.colors = colours
        plot.background = "white"
        plot.filename = filename

        self.model.plots = openmc.Plots([plot])
        self.model.plot_geometry(cwd=str(output_dir))

        png_file = output_dir / f"{filename}.png"

        fig, ax = plt.subplots(figsize=(12, 9))
        ax.imshow(plt.imread(png_file))
        ax.axis("off")
        ax.set_title(title)

        if norm is not None:
            scalar_map = ScalarMappable(norm=norm, cmap=cmap)
            scalar_map.set_array([])

            fig.colorbar(scalar_map, ax=ax, fraction=0.035, pad=0.02).set_label(units)

        fig.savefig(png_file, dpi=200, bbox_inches="tight")
        plt.show()
        plt.close(fig)

        bluemira_print(f"Saved: {png_file}")

    def plot_neutronics_outputs(
        self, tally_names: dict, tokamak_source: TokamakNeutronSource | None = None
    ):
        """
        Generate XZ plots for selected neutronics tallies.

        Raises
        ------
        ValueError
            If a required tally or cell-volume data is unavailable or invalid.
        FileNotFoundError
            If OpenMC fails to create the geometry plot.
        """
        if tokamak_source is not None:
            output_dir = self.statepoint_file.parent
            output_dir.mkdir(parents=True, exist_ok=True)
            fig, _ = tokamak_source.plot()
            fig.tight_layout()
            fig.savefig(
                f"{output_dir}/tokamak_neutron_source.png", dpi=300, bbox_inches="tight"
            )

            bluemira_print(
                f"Neutron production rate: {tokamak_source.source_rate:.4e} neutrons/s"
            )
            bluemira_print(
                f"Tritium consumption rate (D-T reaction rate): "
                f"{tokamak_source.source_T_rate:.4e} reactions/s"
            )
            plt.show()

        with openmc.StatePoint(str(self.statepoint_file)) as sp:
            for plot_name, tally_name in tally_names.items():
                tally = sp.get_tally(name=tally_name)

                cell_ids, values = self.get_cell_tally_data(tally)

                cell_ids = np.asarray(cell_ids, dtype=int).ravel()
                values = np.asarray(values, dtype=float).ravel()

                title = plot_name.replace("_", " ").title()
                units = "eV/source particle"
                cmap_name = "inferno"

                if plot_name == "volume_averaged_flux":
                    # Select material-filled cells only.
                    material_cell_ids = {
                        cell.id
                        for cell in self.model.geometry.get_all_cells().values()
                        if isinstance(cell.fill, openmc.Material)
                    }

                    mask = np.isin(cell_ids, list(material_cell_ids))

                    cell_ids = cell_ids[mask]
                    values = values[mask]

                    if len(cell_ids) == 0:
                        raise ValueError(
                            "No material-filled cells found in the flux tally."
                        )

                    volumes = self.get_cell_volumes(self.cell_vols, cell_ids)

                    missing_volumes = [
                        cid
                        for cid in cell_ids
                        if cid not in volumes
                        or not np.isfinite(volumes[cid])
                        or volumes[cid] <= 0
                    ]

                    if missing_volumes:
                        raise ValueError(
                            f"Missing or invalid volumes for material cells: "
                            f"{missing_volumes}"
                        )

                    values = np.array([
                        flux / (volumes[cell_id] * 1e6)  # m3 to cm3
                        for cell_id, flux in zip(cell_ids, values, strict=True)
                    ])

                    units = "particle/cm2/source particle"
                    cmap_name = "viridis"

                if plot_name == "total_flux":
                    units = "particle·cm/source particle"

                self.plot_xz_tally(
                    cell_ids=cell_ids,
                    values=values,
                    filename=f"{plot_name}_xz",
                    title=title,
                    units=units,
                    cmap_name=cmap_name,
                )


@dataclass
class NeutronicsOutputParams(ParameterFrame):
    """
    Neutronics output parameters
    """

    e_mult: Parameter[float]
    TBR: Parameter[float]
    P_n_blanket: Parameter[float | None]
    P_n_divertor: Parameter[float | None]
    P_n_vessel: Parameter[float | None]
    P_n_aux: Parameter[float]
    P_n_e_mult: Parameter[float]
    P_n_decay: Parameter[float]
    peak_eurofer_dpa_rate: Parameter[float | None]
    peak_bb_iron_dpa_rate: Parameter[float | None]
    peak_vv_iron_dpa_rate: Parameter[float | None]
    peak_div_cu_dpa_rate: Parameter[float | None]

    @classmethod
    def from_openmc_dag_result(cls, result: OpenMCDAGMCResult):
        """
        Produce output parameters from an OpenMC DAGMC result
        """
        source = "OpenMC DAGMC"

        return cls(
            Parameter("e_mult", result.e_mult, unit="", source=source),
            Parameter("TBR", result.tbr, unit="", source=source),
            Parameter("P_n_blanket", None, unit="W", source=source),
            Parameter("P_n_divertor", None, unit="W", source=source),
            Parameter("P_n_vessel", None, unit="W", source=source),
            # No auxiliaries (e.g. HCD, port plugs modelled here)
            Parameter("P_n_aux", 0.0, unit="W", source=source),
            Parameter("P_n_e_mult", result.mult_power, unit="W", source=source),
            Parameter(  # can't get this without coupling to D1S/R2S/involving fispact
                "P_n_decay", 0.0, unit="W", source=source
            ),
            Parameter("peak_eurofer_dpa_rate", None, unit="dpa/fpy", source=source),
            Parameter("peak_bb_iron_dpa_rate", None, unit="dpa/fpy", source=source),
            Parameter("peak_vv_iron_dpa_rate", None, unit="dpa/fpy", source=source),
            Parameter("peak_div_cu_dpa_rate", None, unit="dpa/fpy", source=source),
        )

    @classmethod
    def from_openmc_mcio_csg_result(cls, result: OpenMCmcioCSGResult):
        """
        Produce output parameters from an OpenMC MCIO CSG result.
        """
        source = "OpenMC MCIO CSG"

        return cls(
            Parameter("e_mult", result.e_mult, unit="", source=source),
            Parameter("TBR", result.tbr, unit="", source=source),
            Parameter("P_n_blanket", None, unit="W", source=source),
            Parameter("P_n_divertor", None, unit="W", source=source),
            Parameter("P_n_vessel", None, unit="W", source=source),
            # No auxiliaries (e.g. HCD, port plugs modelled here)
            Parameter("P_n_aux", 0.0, unit="W", source=source),
            Parameter("P_n_e_mult", result.mult_power, unit="W", source=source),
            Parameter("P_n_decay", 0.0, unit="W", source=source),
            Parameter("peak_eurofer_dpa_rate", None, unit="dpa/fpy", source=source),
            Parameter("peak_bb_iron_dpa_rate", None, unit="dpa/fpy", source=source),
            Parameter("peak_vv_iron_dpa_rate", None, unit="dpa/fpy", source=source),
            Parameter("peak_div_cu_dpa_rate", None, unit="dpa/fpy", source=source),
        )

    @classmethod
    def from_openmc_csg_result(cls, result: OpenMCCSGResult):
        """
        Produce output parameters from an OpenMC CSG result
        """
        source = "OpenMC CSG"

        if result.cell_arrays is not None:
            peak_eurofer_dpa = result.damage["eurofer damage"]["dpa/fpy"].max()
            peak_bb_iron_dpa = result.damage["blanket damage"]["dpa/fpy"].max()
            peak_vv_iron_dpa = result.damage["VV damage"]["dpa/fpy"].max()
            peak_div_cu_dpa = result.damage["divertor damage"]["dpa/fpy"].max()
        else:
            # TODO @athoynilimanew: damage post-processing for MCIO workflow. # noqa: TD003
            peak_eurofer_dpa = None
            peak_bb_iron_dpa = None
            peak_vv_iron_dpa = None
            peak_div_cu_dpa = None

        return cls(
            Parameter("e_mult", result.e_mult, unit="", source=source),
            Parameter("TBR", result.tbr, unit="", source=source),
            Parameter("P_n_blanket", result.blanket_power, unit="W", source=source),
            Parameter("P_n_divertor", result.divertor_power, unit="W", source=source),
            Parameter("P_n_vessel", result.vessel_power, unit="W", source=source),
            # No auxiliaries (e.g. HCD, port plugs modelled here)
            Parameter("P_n_aux", 0.0, unit="W", source=source),
            Parameter("P_n_e_mult", result.mult_power, unit="W", source=source),
            Parameter(  # can't get this without coupling to D1S/R2S/involving fispact
                "P_n_decay", 0.0, unit="W", source=source
            ),
            Parameter(
                "peak_eurofer_dpa_rate", peak_eurofer_dpa, unit="dpa/fpy", source=source
            ),
            Parameter(
                "peak_bb_iron_dpa_rate", peak_bb_iron_dpa, unit="dpa/fpy", source=source
            ),
            Parameter(
                "peak_vv_iron_dpa_rate", peak_vv_iron_dpa, unit="dpa/fpy", source=source
            ),
            Parameter(
                "peak_div_cu_dpa_rate", peak_div_cu_dpa, unit="dpa/fpy", source=source
            ),
        )

    @classmethod
    def from_0d_result(cls, result: ZeroDNeutronicsResult):
        """
        Produce output parameters from simplified 0-D neutronics model
        """
        return cls.from_frame(result)
