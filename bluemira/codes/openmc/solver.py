# SPDX-FileCopyrightText: 2021-present M. Coleman, J. Cook, F. Franza
# SPDX-FileCopyrightText: 2021-present I.A. Maione, S. McIntosh
# SPDX-FileCopyrightText: 2021-present J. Morris, D. Short
#
# SPDX-License-Identifier: LGPL-2.1-or-later
"""OpenMC designer"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass, fields
from operator import attrgetter
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Literal,
    Protocol,
    Required,
    TypeAlias,
    TypeVar,
    TypedDict,
    cast,
    overload,
)

import numpy as np
import openmc
from matplotlib.figure import Figure

from bluemira.base.constants import raw_uc
from bluemira.base.parameter_frame import ParameterFrame, make_parameter_frame
from bluemira.base.tools import _timing
from bluemira.codes.interface import (
    BaseRunMode,
    CodesSetup,
    CodesSolver,
    CodesTask,
    CodesTeardown,
)
from bluemira.codes.openmc.make_csg import (
    BluemiraNeutronicsCSG,
    CellStage,
    make_cell_arrays,
)
from bluemira.codes.openmc.material import MaterialsLibrary
from bluemira.codes.openmc.output import (
    NeutronicsOutputParams,
    OpenMCCSGResult,
    OpenMCDAGMCResult,
    OpenMCmcioCSGResult,
)
from bluemira.codes.openmc.params import (
    OpenMCNeutronicsSolverParams,
    PlasmaSourceParameters,
)
from bluemira.codes.openmc.tallying import (
    csg_filter_cells,
    dagmc_tallys,
    openmc_tallies_using_mcio,
)
from bluemira.equilibria.equilibrium import Equilibrium

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matproplib.conditions import OperationalConditions

    from bluemira.base.parameter_frame.typed import ParameterFrameLike
    from bluemira.radiation_transport.axisymmetric_neutronics import (
        AxisymmetricNeutronicsReactor,
    )
    from bluemira.radiation_transport.neutronics.neutronics_axisymmetric import (
        NeutronicsReactor,
    )


class OpenMCRunModes(BaseRunMode):
    """OpenMC run modes"""

    RUN = openmc.settings.RunMode.FIXED_SOURCE.value
    # Explicit string instead of auto(): Python 3.13 changes auto()'s
    # generate_next_value to require sortable values that support +1, which
    # the OpenMC RunMode strings (e.g. "fixed source") don't satisfy.
    RUN_AND_PLOT = "run and plot"
    PLOT = openmc.settings.RunMode.PLOT.value
    VOLUME = openmc.settings.RunMode.VOLUME.value


OPENMC_NAME = "OpenMC"

ElectronTreatment = Literal["ttb", "led"]


@dataclass
class OpenMCSimulationRuntimeParameters:
    """Parameters used in the actual simulation

    Parameters
    ----------
    particles:
        Number of neutrons emitted by the plasma source per batch.
    cross_section_xml:
        Where the xml file for cross-section is stored locally.
    batches:
        How many batches to simulate.
    photon_transport:
        Whether to simulate the transport of photons (i.e. gamma-rays created) or not.
    electron_treatment:
        The way in which OpenMC handles secondary charged particles.
        'thick-target bremsstrahlung' or 'local energy deposition'
        'thick-target bremsstrahlung' accounts for the energy carried away by
        bremsstrahlung photons and deposited elsewhere, whereas 'local energy
        deposition' assumes electrons deposit all energies locally.
        (the latter is expected to be computationally faster.)
    run_mode:
        see below for details:
        https://docs.openmc.org/en/stable/usersguide/settings.html#run-modes
    openmc_write_summary:
        whether openmc should write a 'summary.h5' file or not.
    plot_axis:
        axis to use for openmc plotter
    plot_pixel_per_metre:
        number of pixels to plot in openmc plotter
    rel_max_lost_particles:
        relative max number of particles to lose before error
    max_lost_particles:
        max number of particles to lose before error
    """

    particles: int  # number of particles used in the neutronics simulation
    cross_section_xml: str | Path
    batches: int = 2
    photon_transport: bool = True
    # Bremsstrahlung only matters for very thin objects
    electron_treatment: ElectronTreatment = "led"
    run_mode: str = OpenMCRunModes.RUN.value
    openmc_write_summary: bool = False
    plot_axis: Literal["xy", "xz", "yz"] = "xz"
    plot_pixel_per_metre: int = 100
    rel_max_lost_particles: float = 1e-6
    max_lost_particles: int = 10
    tally_mesh_size: Sequence[float] = (100, 100, 100)
    threads: int | None = None


# Signature for a function that creates an OpenMC neutron source
NeutronSourceCreator: TypeAlias = Callable[
    [Equilibrium, PlasmaSourceParameters],
    tuple[openmc.SourceBase | Sequence[openmc.SourceBase], float, float],
]
CSGRunResult: TypeAlias = tuple[OpenMCCSGResult, ParameterFrame] | dict[int, float]
MCIORunResult: TypeAlias = tuple[OpenMCmcioCSGResult, ParameterFrame] | dict[int, float]
DAGMCRunResult: TypeAlias = tuple[OpenMCDAGMCResult, ParameterFrame] | dict[int, float]
NeutronicsRunResult: TypeAlias = (
    tuple[OpenMCCSGResult | OpenMCDAGMCResult | OpenMCmcioCSGResult, ParameterFrame]
    | dict[int, float]
)


class OpenMCBuildConfig(TypedDict, total=False):
    """OpenMC build config options"""

    neutronics_output_path: str | Path
    particles: Required[int]
    cross_section_xml: Required[str | Path]
    batches: int
    photon_transport: bool
    electron_treatment: ElectronTreatment
    run_mode: str
    openmc_write_summary: bool
    plot_axis: Literal["xy", "xz", "yz"]
    plot_pixel_per_metre: int
    rel_max_lost_particles: float
    max_lost_particles: int
    tally_mesh_size: tuple[int, int, int]
    threads: int | None


@dataclass
class PlotConfig:
    """Plot configuration helper"""

    width: list[float]
    pixels: list[int]
    basis: str = "xz"
    colour_by: str = "cell"
    show_overlaps: bool = True


@dataclass
class SourceInfo:
    """Source info storage"""

    rate: float
    triton_rate: float


@dataclass
class FigureData:
    """Figure data storage"""

    axis: Axes
    path: Path


class OpenMCBaseSetup(CodesSetup, ABC):
    """Setup task for OpenMC solver"""

    tally_mats: Sequence[openmc.Material]
    tally_geom: openmc.Geometry | CellStage
    universe: openmc.Universe

    def __init__(
        self,
        codes_name: str,
        cross_section_xml: str,
        eq: Equilibrium,
        source: NeutronSourceCreator,
        materials,
    ):
        super().__init__(None, codes_name)

        self.cross_section_xml = cross_section_xml
        self.eq = eq
        self.source = source
        self._source_rate = 1.0
        self._source_triton_rate = 1.0
        self.materials = materials
        # Keep original tokamak_neutron_source saved as well
        self.tokamak_neutron_source = None

    def _base_setup(
        self,
        run_mode,
        rel_max_lost_particles,
        max_lost_particles,
        *,
        debug: bool = False,
    ):
        from openmc.config import config  # noqa: PLC0415

        config["cross_sections"] = self.cross_section_xml

        settings = openmc.Settings(
            run_mode=run_mode.value,
            output={"summary": False},
            rel_max_lost_particles=rel_max_lost_particles,
            max_lost_particles=int(max_lost_particles),
        )

        self.universe, self.geometry = self._create_geometry()

        settings.verbosity = 10 if debug else 6

        return settings

    def _create_model(self, settings: openmc.Settings) -> openmc.Model:
        model = openmc.Model(geometry=self.geometry, settings=settings)
        if isinstance(self.materials, MaterialsLibrary):
            model.materials = self.materials.get_all_materials()
        else:
            model.materials = self.materials
        return model

    @abstractmethod
    def _create_geometry(self) -> tuple[openmc.Universe, openmc.Geometry]: ...

    def _create_tallies(self, tally_function: TallyFunctionType) -> openmc.Tallies:
        tallies_list = []
        for name, scores, filters in tally_function(self.tally_mats, self.tally_geom):  # type: ignore[ty:no-matching-overload]
            tally = openmc.Tally(name=name)
            tally.scores = [scores]
            if filters is not None:
                tally.filters = filters
            tallies_list.append(tally)

        return openmc.Tallies(tallies_list)

    @abstractmethod
    def plot(self, run_mode, runtime_params, *args, debug: bool = False):
        """Plot an openmc run"""

    @abstractmethod
    def volume(self, run_mode, runtime_params, *args, debug: bool = False):
        """Volume calculation on openmc run"""

    def run(
        self,
        run_mode,
        runtime_params,
        eq,
        source_params,
        tally_function,
        *,
        debug: bool = False,
        save_all_statepoints: bool = False,
    ) -> tuple[openmc.Model, SourceInfo]:
        """Run stage for setup openmc"""
        settings = self._base_setup(
            run_mode,
            runtime_params.rel_max_lost_particles,
            runtime_params.max_lost_particles,
            debug=debug,
        )
        settings.particles = runtime_params.particles

        # Save the tokamak neutron source object as well
        self.tokamak_neutron_source = self.source(eq, source_params)

        settings.source = self.tokamak_neutron_source.to_openmc_source()
        source_rate = self.tokamak_neutron_source.source_rate
        source_t_rate = self.tokamak_neutron_source.source_T_rate

        settings.batches = int(runtime_params.batches)
        settings.photon_transport = runtime_params.photon_transport
        settings.electron_treatment = runtime_params.electron_treatment
        if save_all_statepoints:
            # Useful for debugging e.g. if openmc runs for a long time
            settings.statepoint = {"batches": list(range(1, runtime_params.batches + 1))}

        model = self._create_model(settings)

        if model.tallies is not None:
            model.tallies.extend(self._create_tallies(tally_function))
        else:
            model.tallies = self._create_tallies(tally_function)

        return (model, SourceInfo(source_rate, source_t_rate))

    def _plot(
        self,
        run_mode,
        runtime_params,
        bounding_box: Sequence[float] | None = None,
        *,
        debug: bool = False,
    ) -> tuple[openmc.Model, PlotConfig]:
        """Plot stage for setup openmc"""
        settings = self._base_setup(
            run_mode,
            runtime_params.rel_max_lost_particles,
            runtime_params.max_lost_particles,
            debug=debug,
        )
        if bounding_box is None:
            r_max, _y_max, z_max = self.universe.bounding_box.upper_right
        else:
            z_max, _z_min, r_max, _r_min = bounding_box
        plot_width_0 = r_max * 2.1
        plot_width_1 = z_max * 3.1
        basis = runtime_params.plot_axis
        pixels = [
            int(plot_width_0 * runtime_params.plot_pixel_per_metre),
            int(plot_width_1 * runtime_params.plot_pixel_per_metre),
        ]
        width = raw_uc([plot_width_0, plot_width_1], "m", "cm")

        return (self._create_model(settings), PlotConfig(width, pixels, basis))

    def _volume(
        self, run_mode, runtime_params, domain, bounding_box, *, debug: bool = False
    ) -> tuple[openmc.Model, None]:
        """Stochastic volume stage for setup openmc"""
        z_max, z_min, r_max, r_min = bounding_box

        min_xyz = (r_min, r_min, z_min)
        max_xyz = (r_max, r_max, z_max)
        settings = self._base_setup(
            run_mode,
            runtime_params.rel_max_lost_particles,
            runtime_params.max_lost_particles,
            debug=debug,
        )
        settings.volume_calculations = openmc.VolumeCalculation(
            domain,
            runtime_params.particles,
            raw_uc(min_xyz, "m", "cm"),
            raw_uc(max_xyz, "m", "cm"),
        )

        return self._create_model(settings), None


class OpenMCCSGSetup(OpenMCBaseSetup):
    """Setup for openmc CSG run"""

    def __init__(
        self,
        codes_name: str,
        cross_section_xml: str,
        eq: Equilibrium,
        source,
        materials,
        cell_arrays,
        pre_cell_model,
    ):
        super().__init__(codes_name, cross_section_xml, eq, source, materials)
        self.cell_arrays = cell_arrays
        self.pre_cell_model = pre_cell_model
        self.mat_list = attrgetter(
            "outb_sf_mat",
            "outb_fw_mat",
            "outb_bz_mat",
            "outb_mani_mat",
            "outb_vv_mat",
            "divertor_mat",
            "div_fw_mat",
            "tf_coil_mat",
        )

    @property
    def tally_mats(self) -> Sequence[openmc.Material]:  # type: ignore[ty:incompatible-property-override]
        """Tally materials"""
        return list(self.mat_list(self.materials))

    @property
    def tally_geom(self) -> CellStage:  # type: ignore[ty:incompatible-property-override]
        """Tally geometry"""
        return self.cell_arrays

    def _create_geometry(self):
        universe = openmc.Universe(cells=self.cell_arrays.cells)
        geometry = openmc.Geometry(universe)
        return universe, geometry

    def plot(
        self, run_mode, runtime_params, *_args, debug: bool = False, **_kwargs
    ) -> tuple[openmc.Model, PlotConfig]:
        """Plot an openmc run"""
        return self._plot(
            run_mode, runtime_params, self.pre_cell_model.bounding_box, debug=debug
        )

    def volume(
        self, run_mode, runtime_params, *_args, debug: bool = False, **_kwargs
    ) -> tuple[openmc.Model, None]:
        """Volume calculation on openmc run"""
        return self._volume(
            run_mode,
            runtime_params,
            self.cell_arrays.cells,
            self.pre_cell_model.bounding_box,
            debug=debug,
        )


class OpenMCDAGSetup(OpenMCBaseSetup):
    """Setup for openmc DAGMC run"""

    def __init__(
        self,
        codes_name: str,
        cross_section_xml: str,
        eq: Equilibrium,
        source,
        materials,
        dag_model_path: Path,
    ):
        super().__init__(codes_name, cross_section_xml, eq, source, materials)
        self.dag_model_path = dag_model_path

    def _create_geometry(self):
        universe = openmc.DAGMCUniverse(
            filename=self.dag_model_path.as_posix(), auto_geom_ids=True
        ).bounded_universe()
        geometry = openmc.Geometry(universe)
        return universe, geometry

    @property
    def tally_mats(self) -> list[openmc.Material]:  # type: ignore[ty:incompatible-property-override]
        """Tally materials"""
        return self.materials

    @property
    def tally_geom(self) -> openmc.Geometry:  # type: ignore[ty:incompatible-property-override]
        """Tally geometry"""
        return self.geometry

    def plot(
        self, run_mode, runtime_params, *_args, debug: bool = False, **_kwargs
    ) -> tuple[openmc.Model, PlotConfig]:
        """Plot an openmc run"""
        return self._plot(run_mode, runtime_params, debug=debug)

    def volume(
        self, run_mode, runtime_params, *_args, debug: bool = False, **_kwargs
    ) -> tuple[openmc.Model, None]:
        """Volume calculation on openmc run"""
        return self._volume(
            run_mode,
            runtime_params,
            self.universe,
            self.universe.bounding_box,
            debug=debug,
        )


_OMCReturnT = TypeVar("_OMCReturnT")


class OpenMCRun(CodesTask):
    """Run task for OpenMC solver"""

    def __init__(self, out_path: Path, codes_name: str):
        super().__init__(None, codes_name)

        self.out_path = out_path

    @staticmethod
    def _run(
        run_mode: OpenMCRunModes, function: Callable[..., _OMCReturnT], **kwargs
    ) -> _OMCReturnT:
        """Run openmc"""
        folder = run_mode.name.lower()
        return _timing(
            function,
            "Executed in",
            f"Running OpenMC in {folder} mode",
            debug_info_str=False,
        )(openmc_exec="openmc", **kwargs)

    def run(
        self,
        run_mode,
        model: openmc.Model,
        _config: SourceInfo,
        *,
        debug: bool = False,
        threads: int | None = None,
    ):
        """Run stage for run task"""
        folder = run_mode.name.lower()
        cwd = Path(self.out_path, folder)
        cwd.mkdir(parents=True, exist_ok=True)

        return self._run(
            run_mode,
            model.run,
            cwd=cwd,
            path=cwd,
            output=debug,
            geometry_debug=False,
            restart_file=None,
            tracks=False,
            mpi_args=None,
            event_based=False,
            threads=threads,
        )

    def plot(self, run_mode, model: openmc.Model, config: PlotConfig, **_kwargs):
        """Plot stage for run task"""
        folder = run_mode.name.lower()
        cwd = Path(self.out_path, folder)
        cwd.mkdir(parents=True, exist_ok=True)
        return FigureData(
            self._run(
                run_mode,
                model.plot,
                width=config.width,
                pixels=config.pixels,
                basis=config.basis,
                color_by=config.colour_by,
                show_overlaps=config.show_overlaps,
            ),
            cwd / "geometry.png",
        )

    def volume(
        self, run_mode, model: openmc.Model, _config: None, *, debug: bool = False
    ):
        """Stochastic volume stage for run task"""
        folder = run_mode.name.lower()
        cwd = Path(self.out_path, folder)
        cwd.mkdir(parents=True, exist_ok=True)
        return self._run(
            run_mode,
            model.calculate_volumes,
            cwd=cwd,
            path=cwd,
            output=debug,
            mpi_args=None,
        )


class OpenMCCSGTeardown(CodesTeardown):
    """Teardown task for OpenMC solver"""

    def __init__(
        self,
        cell_arrays: CellStage,
        pre_cell_model: NeutronicsReactor,
        out_path: str,
        codes_name: str,
    ):
        super().__init__(None, codes_name)

        self.out_path = out_path
        self.cell_arrays = cell_arrays
        self.pre_cell_model = pre_cell_model

    def run(
        self, universe, source_info: SourceInfo, statepoint_file
    ) -> tuple[OpenMCCSGResult, NeutronicsOutputParams]:
        """Run stage for Teardown task"""
        result = OpenMCCSGResult.from_run(
            universe=universe,
            src_rate=source_info.rate,
            src_triton_rate=source_info.triton_rate,
            statepoint_file=Path(statepoint_file),
            cell_arrays=self.cell_arrays,
        )
        output_params = NeutronicsOutputParams.from_openmc_csg_result(result)

        return result, output_params

    @staticmethod
    def plot(_universe, _source_info, fig: FigureData, **_kwargs):
        """Plot stage for Teardown task"""
        fig_obj = fig.axis.get_figure()
        if isinstance(fig_obj, Figure):
            fig_obj.savefig(fig.path)
        return fig.axis

    def volume(self, _universe, _source_params, _statepoint_file) -> dict[int, float]:
        """Stochastic volume stage for teardown task"""
        return {
            cell.id: raw_uc(
                np.nan if cell.volume is None else cell.volume, "cm^3", "m^3"
            )
            for cell in self.cell_arrays.cells
        }


class OpenMCDAGTeardown(CodesTeardown):
    """Teardown for DAGMC run"""

    def __init__(self, out_path: Path, codes_name: str):
        super().__init__(None, codes_name)

        self.out_path = out_path

    @staticmethod
    def run(universe, source_info: SourceInfo, statepoint_file):
        """Run stage for Teardown task"""
        result = OpenMCDAGMCResult.from_run(
            universe, source_info.rate, source_info.triton_rate, Path(statepoint_file)
        )
        output_params = NeutronicsOutputParams.from_openmc_dag_result(result)

        return cast("NeutronicsRunResult", result), output_params

    @staticmethod
    def plot(_universe, _source_info, fig: FigureData, **_kwargs):
        """Plot stage for Teardown task"""
        fig_obj = fig.axis.get_figure()
        if isinstance(fig_obj, Figure):
            fig_obj.savefig(fig.path)
        return fig.axis

    def volume(self, _universe, _source_params, _statepoint_file) -> dict[int, float]:
        """Stochastic volume stage for teardown task"""
        raise NotImplementedError


TALLY_RETURN_TYPE = tuple[str, str, Sequence[openmc.Filter] | None]


class TallyFunctionType(Protocol):
    """Tallying function protocol"""

    @overload
    def __call__(
        self, material_list: list[openmc.Material], model: CellStage
    ) -> list[TALLY_RETURN_TYPE]: ...
    @overload
    def __call__(
        self, material_list: list[openmc.Material], model: openmc.Geometry
    ) -> list[TALLY_RETURN_TYPE]: ...
    def __call__(
        self, material_list: list[openmc.Material], model: CellStage | openmc.Geometry
    ) -> list[TALLY_RETURN_TYPE]:
        """Call Signature"""
        ...


class OpenMCNeutronicsSolver(CodesSolver, ABC):
    """OpenMC 2D neutronics solver"""

    params: OpenMCNeutronicsSolverParams  # type:ignore [ty:incompatible-attribute-override]
    setup_cls: type[OpenMCBaseSetup]
    teardown_cls: type[CodesTeardown]
    _setup: OpenMCBaseSetup

    name: str = OPENMC_NAME
    param_cls: type[OpenMCNeutronicsSolverParams] = OpenMCNeutronicsSolverParams
    run_mode_cls: type[OpenMCRunModes] = OpenMCRunModes
    run_cls: type[OpenMCRun] = OpenMCRun

    def __init__(
        self,
        params: ParameterFrameLike,
        build_config: OpenMCBuildConfig,
        eq: Equilibrium,
        source: NeutronSourceCreator,
    ):
        self.params = make_parameter_frame(params, self.param_cls)
        self.build_config = build_config

        self.out_path = Path(self.build_config.get("neutronics_output_path", Path.cwd()))

        self.eq = eq
        self.source = source

    @property
    def source(self) -> NeutronSourceCreator:
        """Source term for OpenMC"""
        return self._source

    @source.setter
    def source(self, value: NeutronSourceCreator):
        self._source = value

    @property
    def tally_function(self) -> TallyFunctionType:
        """Function used to set up tallies"""
        return self._tally_function

    @tally_function.setter
    def tally_function(self, value: TallyFunctionType):
        self._tally_function = value

    def execute(
        self, run_mode, *, debug=False
    ) -> (
        tuple[OpenMCCSGResult | OpenMCDAGMCResult | OpenMCmcioCSGResult, ParameterFrame]
        | dict[int, float]
        | None
    ):
        """Execute the setup, run, and teardown tasks, in order."""
        if isinstance(run_mode, str):
            run_mode = self.run_mode_cls.from_string(run_mode)

        source_params = PlasmaSourceParameters.from_parameterframe(self.params)
        runtime_params = OpenMCSimulationRuntimeParameters(**{
            k.name: self.build_config[k.name]  # type: ignore[ty:non-literal-typed-dict-key]
            for k in fields(OpenMCSimulationRuntimeParameters)
            if k.name in self.build_config
        })
        if run_mode is OpenMCRunModes.RUN_AND_PLOT:
            for run_mode in (OpenMCRunModes.PLOT, OpenMCRunModes.RUN):
                result = self._single_run(
                    run_mode, source_params, runtime_params, debug=debug
                )
            return result
        return self._single_run(run_mode, source_params, runtime_params, debug=debug)

    def _single_run(
        self,
        run_mode: OpenMCRunModes,
        source_params: PlasmaSourceParameters,
        runtime_params: OpenMCSimulationRuntimeParameters,
        *,
        debug=False,
    ) -> (
        tuple[OpenMCCSGResult | OpenMCDAGMCResult | OpenMCmcioCSGResult, ParameterFrame]
        | dict[int, float]
        | None
    ):
        result = None
        if setup := self._get_execution_method(self._setup, run_mode):
            model, config = setup(
                run_mode,
                runtime_params,
                self.eq,
                source_params,
                self.tally_function,
                debug=debug,
            )
        if run := self._get_execution_method(self._run, run_mode):
            result = run(
                run_mode, model, config, debug=debug, threads=runtime_params.threads
            )
        if teardown := self._get_execution_method(self._teardown, run_mode):
            result = teardown(self._setup.universe, config, result)
        return cast("NeutronicsRunResult", result)


class OpenMCCSGNeutronicsSolver(OpenMCNeutronicsSolver):
    """Solver for OpenMC CSG neutronics"""

    setup_cls: type[OpenMCCSGSetup] = OpenMCCSGSetup  # type: ignore[ty:incompatible-mutable-override]
    teardown_cls: type[OpenMCCSGTeardown] = OpenMCCSGTeardown  # type: ignore[ty:incompatible-mutable-override]

    def __init__(
        self,
        params: dict | ParameterFrame,
        build_config: OpenMCBuildConfig,
        eq: Equilibrium,
        source: NeutronSourceCreator,
        neutronics_model: NeutronicsReactor,
        op_cond: OperationalConditions,
        tally_function: TallyFunctionType | None = None,
    ):
        super().__init__(params, build_config, eq, source)
        self.neutronics_model = neutronics_model
        self.materials = MaterialsLibrary.from_neutronics_materials(
            self.neutronics_model.material_library, op_cond
        )

        self.cell_arrays = make_cell_arrays(
            self.neutronics_model,
            BluemiraNeutronicsCSG(),
            self.materials,
            control_id=True,
        )

        self.tally_function = (
            cast("TallyFunctionType", csg_filter_cells)
            if tally_function is None
            else cast("TallyFunctionType", tally_function)
        )

    def _single_run(
        self,
        run_mode: OpenMCRunModes,
        source_params: PlasmaSourceParameters,
        runtime_params: OpenMCSimulationRuntimeParameters,
        *,
        debug=False,
    ) -> tuple[OpenMCCSGResult, ParameterFrame] | dict[int, float] | None:
        self._setup = self.setup_cls(
            self.name,
            str(runtime_params.cross_section_xml),
            self.eq,
            self.source,
            self.materials,
            self.cell_arrays,  # type: ignore[ty:too-many-positional-arguments]
            self.neutronics_model,
        )

        self._run = self.run_cls(self.out_path, self.name)
        self._teardown = self.teardown_cls(
            self.cell_arrays,  # type: ignore[ty:invalid-argument-type]
            self.neutronics_model,  # type: ignore[ty:invalid-argument-type]
            self.out_path,
            self.name,
        )

        return cast(
            "CSGRunResult",
            super()._single_run(run_mode, source_params, runtime_params, debug=debug),
        )


class OpenMCDAGMCNeutronicsSolver(OpenMCNeutronicsSolver):
    """Solver for OpenMC DAGMC neutronics"""

    setup_cls: type[OpenMCDAGSetup] = OpenMCDAGSetup  # type: ignore[ty:incompatible-mutable-override]
    teardown_cls: type[CodesTeardown] = OpenMCDAGTeardown

    def __init__(
        self,
        params: dict | ParameterFrame,
        build_config: OpenMCBuildConfig,
        eq: Equilibrium,
        source: NeutronSourceCreator,
        dagmc_model_path: Path,
        materials,
        tally_function: TallyFunctionType | None = None,
    ):
        super().__init__(params, build_config, eq, source)
        self.dagmc_model_path = dagmc_model_path
        self.materials = materials

        def tally(
            materal_list: list[openmc.Material], model: openmc.Geometry
        ) -> list[TALLY_RETURN_TYPE]:
            return dagmc_tallys(
                materal_list,
                model,
                mesh_shape=tuple(build_config.get("tally_mesh_size", (100, 100, 100))),
            )

        self.tally_function = (
            cast("TallyFunctionType", tally)
            if tally_function is None
            else tally_function
        )

    def _single_run(
        self,
        run_mode: OpenMCRunModes,
        source_params: PlasmaSourceParameters,
        runtime_params: OpenMCSimulationRuntimeParameters,
        *,
        debug=False,
    ) -> tuple[OpenMCDAGMCResult, ParameterFrame] | dict[int, float] | None:
        self._setup = self.setup_cls(
            self.name,
            str(runtime_params.cross_section_xml),
            self.eq,
            self.source,
            self.materials,
            self.dagmc_model_path,  # type: ignore[ty:too-many-positional-arguments]
        )

        self._run = self.run_cls(self.out_path, self.name)
        self._teardown = self.teardown_cls(self.out_path, self.name)  # type: ignore[ty:invalid-argument-type]
        return cast(
            "DAGMCRunResult",
            super()._single_run(run_mode, source_params, runtime_params, debug=debug),
        )


MCIO_TallyFunctionType = Callable[[openmc.Model], list[TALLY_RETURN_TYPE]]


class OpenMCmcioCSGSetup(OpenMCBaseSetup, ABC):
    """Setup for OpenMC CSG run with MCIO."""

    def __init__(
        self,
        codes_name: str,
        cross_section_xml: str,
        eq: Equilibrium,
        source: NeutronSourceCreator,
        csg_model: openmc.Model,
        bounding_box: Sequence[float] | None = None,
    ):
        super().__init__(codes_name, cross_section_xml, eq, source, materials=None)
        self.mcio_model = csg_model
        self.bounding_box = bounding_box

    @staticmethod
    def _create_geometry():
        """Create an empty geometry; MCIO provides the actual geometry."""
        universe = openmc.Universe(name="Empty Universe")
        geometry = openmc.Geometry(universe)
        return universe, geometry

    def _create_model(self, settings: openmc.Settings) -> openmc.Model:
        """
        Return the pre-built MCIO model with settings applied.

        Raises
        ------
        ValueError
            if model does not have a geometry
        TypeError
            if model has a wrong geometry type
        """
        self.mcio_model.settings = settings

        if self.mcio_model.geometry is None:
            raise ValueError("MCIO model has no geometry")

        self.geometry = self.mcio_model.geometry

        if not isinstance(self.geometry.root_universe, openmc.Universe):
            raise TypeError("Expected an OpenMC CSG Universe")

        self.universe = self.geometry.root_universe
        self.materials = self.mcio_model.materials

        return self.mcio_model

    def _create_tallies(self, tally_function: TallyFunctionType) -> openmc.Tallies:
        """Create tallies from the solver's tally specifications."""
        tallies = openmc.Tallies()

        for name, score, filters in tally_function(self.mcio_model):  # type: ignore[ty:no-matching-overload]
            tally = openmc.Tally(name=name)
            tally.filters = filters
            tally.scores = [score]
            tallies.append(tally)

        return tallies

    def plot(
        self, run_mode, runtime_params, *_args, debug: bool = False, **_kwargs
    ) -> tuple[openmc.Model, PlotConfig]:
        """Plot an openmc run"""
        return self._plot(run_mode, runtime_params, self.bounding_box, debug=debug)

    def volume(self, run_mode, runtime_params, *_args, debug: bool = False):
        """
        Return
        ------
        :
            the volume.
        """
        return self._volume(
            run_mode=run_mode,
            runtime_params=runtime_params,
            domain=list(self.universe.get_all_cells().values()),
            bounding_box=self.bounding_box,
            debug=debug,
        )

    def run(
        self,
        run_mode,
        runtime_params,
        eq,
        source_params,
        tally_function,
        *,
        debug: bool = False,
        save_all_statepoints: bool = True,
    ) -> tuple[openmc.Model, SourceInfo]:
        """
        Run the OpenMC MCIO CSG setup.

        Overrides the base implementation to enable saving statepoints
        after every batch when requested, which is useful for debugging
        long-running simulations.

        Returns
        -------
        :
            A tuple containing the OpenMC model and source information.
        """
        model, source_info = OpenMCBaseSetup.run(
            self,
            run_mode,
            runtime_params,
            eq,
            source_params,
            tally_function,
            debug=debug,
            save_all_statepoints=False,
        )

        if save_all_statepoints:
            model.settings.statepoint = {
                "batches": list(range(1, int(runtime_params.batches) + 1))
            }

        return model, source_info


class OpenMCmcioCSGTeardown(CodesTeardown):
    """Teardown task for OpenMC solver using MCIO."""

    def __init__(self, out_path: str, codes_name: str, model: openmc.Model):
        super().__init__(None, codes_name)
        self.out_path = out_path
        self.model = model

    def run(
        self,
        universe: openmc.Universe,
        source_info: SourceInfo,
        statepoint_file: str | Path,
    ) -> tuple[OpenMCmcioCSGResult, NeutronicsOutputParams]:
        """Run stage for teardown task."""
        result = OpenMCmcioCSGResult.from_run(
            universe=universe,
            src_rate=source_info.rate,
            src_triton_rate=source_info.triton_rate,
            statepoint_file=Path(statepoint_file),
            model=self.model,
        )

        output_params = NeutronicsOutputParams.from_openmc_mcio_csg_result(result)

        return result, output_params

    @staticmethod
    def plot(_universe, _source_info, fig: FigureData, **_kwargs):
        """Plot stage for teardown task."""
        fig_obj = fig.axis.get_figure()

        if isinstance(fig_obj, Figure):
            fig_obj.savefig(fig.path)

        return fig.axis

    @staticmethod
    def volume(
        universe: openmc.Universe, _source_params, _statepoint_file
    ) -> dict[int, float]:
        """Stochastic volume stage for teardown task."""
        return {
            cell.id: raw_uc(
                np.nan if cell.volume is None else cell.volume, "cm^3", "m^3"
            )
            for cell in universe.get_all_cells().values()
        }


class OpenMCmcioCSGNeutronicsSolver(OpenMCNeutronicsSolver):
    """Solver for OpenMC CSG neutronics using MCIO."""

    setup_cls: type[OpenMCBaseSetup] = OpenMCmcioCSGSetup
    teardown_cls: type[CodesTeardown] = OpenMCmcioCSGTeardown

    def __init__(
        self,
        params: dict | ParameterFrame,
        build_config: OpenMCBuildConfig,
        eq: Equilibrium,
        source: NeutronSourceCreator,
        csg_reactor: AxisymmetricNeutronicsReactor,
        op_cond: OperationalConditions,
        customised_tallies: MCIO_TallyFunctionType | None = None,
    ):
        super().__init__(params, build_config, eq, source)

        self.csg_reactor = csg_reactor
        self.op_cond = op_cond
        self.mcio_model, self.bounding_box = self.csg_reactor.run_mcio(
            op_cond=self.op_cond
        )
        self.customised_tallies = customised_tallies
        self._tallies = self._create_tallies()

        self.tally_function = cast("TallyFunctionType", self._get_tally_function)

    def _get_tally_function(self, *_args) -> list[TALLY_RETURN_TYPE]:
        """Return cached tally specifications."""
        return self._tallies

    def _create_tallies(self) -> list[TALLY_RETURN_TYPE]:
        """Create default and customised MCIO tally specifications."""
        tallies = openmc_tallies_using_mcio(
            model=self.mcio_model,
            material_name_mapping=self.csg_reactor.material_name_mapping,
        )

        if self.customised_tallies is not None:
            tallies.extend(self.customised_tallies(self.mcio_model))

        return tallies

    def _single_run(
        self,
        run_mode: OpenMCRunModes,
        source_params: PlasmaSourceParameters,
        runtime_params: OpenMCSimulationRuntimeParameters,
        *,
        debug=False,
    ) -> tuple[OpenMCmcioCSGResult, ParameterFrame] | dict[int, float] | None:

        self._setup = self.setup_cls(
            self.name,
            str(runtime_params.cross_section_xml),
            self.eq,
            self.source,
            self.mcio_model,
            self.bounding_box,  # type: ignore[ty:too-many-positional-arguments]
        )
        self._run = self.run_cls(self.out_path, self.name)
        self._teardown = self.teardown_cls(self.out_path, self.name, self.mcio_model)  # type: ignore[ty:invalid-argument-type]

        outputs = cast(
            "MCIORunResult",
            super()._single_run(run_mode, source_params, runtime_params, debug=debug),
        )

        if run_mode in {OpenMCRunModes.RUN_AND_PLOT, OpenMCRunModes.RUN}:
            outputs[0].plot_neutronics_outputs(
                tally_names={
                    "total_power": "total_power",
                    "volume_averaged_flux": "total_neutron_flux",
                    # "total_flux": "total_neutron_flux",
                },
                tokamak_source=self._setup.tokamak_neutron_source,
            )

        return outputs
