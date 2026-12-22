"""
Instrument runs from a configuration file.
"""

from __future__ import annotations
import argparse
import contextlib
import io
import math
import os
import sys
import warnings
from itertools import product as itertools_product
from pathlib import Path
import astropy.units as u

from .config import (AluminiumFilter, Detector_SWC, Detector_EIS, Detector_LW,
                     Telescope_EUVST, Telescope_EIS, Telescope_EUVST_LW, Simulation,
                     check_pinhole_lists, _load_throughput_table)
from .config import _FOCAL_PLANE_SETTINGS, _old_names_used, _refuse_sw_settings, _same_setting
from .config import LW_BAND_COVERAGE, check_lw_wavelength, lw_band_of
from .data_processing import (_whole_pixels, _window_pixels, crop_to_the_slit, load_atmosphere,
                              rebin_atmosphere, create_uniform_intensity_cube,
                              pad_spectral_axis, rebin_spectra)
from .raster import AtmosphereSeries, RasterSynthesiser, SynthesisRaster, SynthesisSeries
from .atmosphere import _is_pickle
from .deprecated import _check_dynamic_mode_synthesis
from .readout import FocalPlane_SWC
from .synthesis_file import (is_synthesis_file, read_synthesis, read_synthesis_layout,
                             read_synthesis_products, synthesis_line_names)
from .fitting import FitConfig, FitComponent, ground_truth_summary
from .results_file import _to_json, save_results
from .monte_carlo import expected_dn_uncertainty, monte_carlo
from .pinhole_diffraction import _pinholes_on
from .radiometric import (across_slit_fwhm, spectral_optics_fwhm, spectral_psf_fwhm,
                          spectral_psf_margin)
from .utils import (
    parse_yaml_input, ensure_list, set_debug_mode, debug_on_error,
    deduplicate_list, get_git_commit_id, _get_software_version,
    _parse_section, _params_to_key, _extract_config_params,
    rebin_slit_offchip, check_config_keys, load_yaml_config,
)
import dataclasses
import numpy as np


# Top-level keys main() reads. Any other key is refused.
_TOP_LEVEL_KEYS = {
    "instrument", "n_iter", "ncpu",
    "uniform_intensity", "rest_wavelength", "thermal_width",
    "synthesis_file", "reference_line",
    "atmosphere_series", "synthesis_series", "synthesis", "raster",
    "pinhole_sizes", "pinhole_positions", "pinhole_positions_spectral", "pinhole_wavelengths",
    "offchip_bin_slit", "fit_signals",
    "simulation", "detector", "telescope", "filter", "fitting",
}

# Keys of the 'synthesis:' section, the synthesis settings for an atmosphere
# time series (as in synthesise-spectra), and of the 'raster:' section, the
# observing plan of a time series (eclipse.raster.RasterPlan).
_SYNTHESIS_KEYS = {"lines", "abundance", "vel_res", "vel_lim", "crop_y", "crop_z",
                   "precision", "mass_per_electron", "hdf5_dbase_root", "n_workers",
                   "goft_temperature_chunk"}
_RASTER_KEYS = {"start", "steps", "step", "repeats", "cadence", "centre", "direction"}

# Simulation settings a run sets to the dataclass default when the config
# leaves them out, so every combination has them.
_SIM_DEFAULTED = ("slit_width", "expos", "vis_sl", "psf", "psf_boundary", "spectral_psf",
                  "slit_mask", "focal_plane_dispersion", "noise", "readout_dark_current",
                  "enable_pinholes")

# Under MPI, a copy of a non-root rank's original stderr, taken before its
# output is silenced.
_STARTING_STDERR = None


def _cpu_list(text: str) -> list:
    """CPU numbers in a Linux CPU list such as `0-3,8,10-11`."""
    cpus = []
    for part in text.strip().split(","):
        if part:
            first, _, last = part.partition("-")
            cpus.extend(range(int(first), int(last or first) + 1))
    return cpus


def _cpuset():
    """CPUs allowed by this process's cgroup cpuset, or None if there is none to read."""
    try:
        for line in Path("/proc/self/cgroup").read_text().splitlines():
            hierarchy, controllers, path = line.split(":", 2)
            if hierarchy == "0" or "cpuset" in controllers.split(","):
                root = Path("/sys/fs/cgroup") if hierarchy == "0" else Path("/sys/fs/cgroup/cpuset")
                for name in ("cpuset.cpus.effective", "cpuset.cpus"):
                    listed = root / path.lstrip("/") / name
                    if listed.is_file() and listed.read_text().strip():
                        return _cpu_list(listed.read_text())
    except (OSError, ValueError):
        pass
    return None


def _allowed_cpus(environ, cpuset, affinity) -> list:
    """
    CPUs this job step has on its node, for its ranks to share.

    SLURM confines a step with a cpuset, which may be wider than the
    `affinity` an MPI library gave a rank. The `cpuset` is used if it is the
    step's: no more CPUs than SLURM_CPUS_ON_NODE, and containing the
    affinity. Otherwise, or with no cpuset or SLURM_CPUS_ON_NODE, the
    affinity is kept, as where SLURM does not confine steps the cpuset is
    the whole node and could include another job's CPUs.
    """
    on_node = environ.get("SLURM_CPUS_ON_NODE")
    if (cpuset and on_node is not None and on_node.isdigit()
            and len(cpuset) <= int(on_node) and set(affinity) <= set(cpuset)):
        return list(cpuset)
    return list(affinity)


def _rank_cpus(environ, allowed: list) -> list:
    """
    CPUs for this MPI rank: its share of `allowed`, by local task id.

    Each task gets SLURM_CPUS_PER_TASK of `allowed`, in order. All of
    `allowed` is returned if there are too few for each task on the node to
    have its own, and an empty list, which leaves the affinity alone, if
    SLURM does not give the CPUs per task.
    """
    per_task, local = environ.get("SLURM_CPUS_PER_TASK"), environ.get("SLURM_LOCALID")
    if per_task is None or local is None:
        return []
    per_task, local = int(per_task), int(local)
    share = allowed[local * per_task:(local + 1) * per_task]
    return share if len(share) == per_task else list(allowed)


# Keys main() takes from the 'simulation:' section. The other Simulation
# fields (instrument, n_iter, ncpu and the pinhole lists) are top-level keys.
_SIMULATION_KEYS = {"slit_width", "expos", "vis_sl", "psf", "psf_boundary",
                    "spectral_psf", "slit_mask", "focal_plane_dispersion", "noise",
                    "readout_dark_current", "enable_pinholes", "pinhole_visible_wavelength"}

_FITTING_KEYS = {"components", "primary_component",
                 "constrain_positive_intensity", "backend", "max_iter",
                 "bessel_correction", "save_iterations", "weighted", "start"}
_FITTING_COMPONENT_KEYS = {"wavelength", "tie_center", "tie_width",
                           "amplitude_greater_than", "name", "velocity_limits",
                           "width_limits"}


# The detector and telescope each instrument is observed with.
_INSTRUMENT_CLASSES = {
    "SWC": (Detector_SWC, Telescope_EUVST),
    "LW": (Detector_LW, Telescope_EUVST_LW),
    "EIS": (Detector_EIS, Telescope_EIS),
}


def _check_lw_config(det_fixed: dict, det_sweep: dict, tel_fixed: dict, tel_sweep: dict,
                     sim_fixed: dict, sim_sweep: dict, any_pinhole_key) -> None:
    """
    Check what only an LW config can get wrong, and give the detector and telescope one band.

    The band and diffraction order are fields of both Detector_LW and
    Telescope_EUVST_LW, since each needs them, but they describe one
    observation. Written in either section they are copied to the other, and
    written differently in both they are refused. They cannot be swept, as a
    line lands on one band in one order.
    """
    for key in ("band", "order"):
        if key in det_sweep or key in tel_sweep:
            raise ValueError(
                f"The LW {key} cannot be swept: a line lands on one band, in one order. "
                f"Run one config per band.")
        if key in det_fixed and key in tel_fixed:
            if str(det_fixed[key]).upper() != str(tel_fixed[key]).upper():
                raise ValueError(
                    f"detector.{key} is {det_fixed[key]!r} but telescope.{key} is "
                    f"{tel_fixed[key]!r}. They describe the same observation, so give "
                    f"it once, in either section.")
        elif key in det_fixed:
            tel_fixed[key] = det_fixed[key]
        elif key in tel_fixed:
            det_fixed[key] = tel_fixed[key]
    vis_sl = sim_sweep.get("vis_sl", [sim_fixed.get("vis_sl", 0)])
    if any(np.any(u.Quantity(value).value != 0) for value in vis_sl):
        raise ValueError("The LW detector does not respond to visible light, so vis_sl must be 0 "
                         "for LW.")
    _refuse_sw_settings(lambda key: sim_fixed.get(key) or True in sim_sweep.get(key, []))
    if (any_pinhole_key or sim_fixed.get("enable_pinholes")
            or any(sim_sweep.get("enable_pinholes", []))
            or "pinhole_visible_wavelength" in sim_fixed
            or "pinhole_visible_wavelength" in sim_sweep):
        raise ValueError(
            "Pinhole effects are not supported for LW: the pinholes are holes in the SW "
            "filter. Remove enable_pinholes, pinhole_sizes, pinhole_positions, "
            "pinhole_positions_spectral, pinhole_wavelengths and "
            "pinhole_visible_wavelength, or run this config against SWC.")


def _check_lw_sections(config: dict) -> None:
    """Check an LW configuration's settings, as a run does before it loads anything."""
    pinholes = _parse_pinhole_config(config)
    sim_fixed, sim_sweep = _parse_section(config.get("simulation", {}), "simulation")
    det_fixed, det_sweep = _parse_section(config.get("detector", {}), "detector")
    tel_fixed, tel_sweep = _parse_section(config.get("telescope", {}), "telescope")
    _check_lw_config(det_fixed, det_sweep, tel_fixed, tel_sweep, sim_fixed, sim_sweep,
                     any(pinholes))


def _lw_band_and_order(wavelength: u.Quantity, given: dict, hint: str = "") -> dict:
    """
    LW band and order a line lands on.

    A band or order in `given` is used instead, once checked against the
    line. `hint` is added to the message when the line lands on no LW
    detector.
    """
    wavelength = u.Quantity(wavelength).to(u.AA)
    found = lw_band_of(wavelength)
    if found is None:
        ranges = ", ".join(f"{band} in order {order} {low:.1f}-{high:.1f}"
                           for (band, order), (low, high) in LW_BAND_COVERAGE.items())
        raise ValueError(f"The observed line, {wavelength:.3f}, lands on no EUVST LW detector, "
                         f"which records {ranges} Angstrom.{hint}")
    band = {"band": given.get("band", found[0]), "order": given.get("order", found[1])}
    check_lw_wavelength(wavelength, band["band"], band["order"])
    return band


def _check_lw_window(wavelengths: u.Quantity, tel, det, slit_width: u.Quantity) -> None:
    """Refuse spectra at `wavelengths` that the LW observation would refuse, as it lays them out."""
    pixels = _window_pixels(wavelengths, tel, det, slit_width)
    try:
        check_lw_wavelength(pixels, tel.band, tel.order)
    except ValueError as error:
        raise ValueError(
            f"The observed window, {pixels[0].to_value(u.AA):.3f} to "
            f"{pixels[-1].to(u.AA):.3f}, reaches past where ECLIPSE can observe. {error} "
            f"Synthesise a narrower window, with a smaller vel_lim or a narrower band.") from None


def _accepted(check, values: list) -> list:
    """
    What `check` returns for each of `values` it accepts.

    If it refuses them all, the first ValueError is raised.
    """
    accepted, refusals = [], []
    for value in values:
        try:
            accepted.append(check(value))
        except ValueError as error:
            refusals.append(error)
    if not accepted:
        raise refusals[0]
    return accepted


def _dataclass_keys(cls) -> set:
    """Constructor argument names of a config dataclass."""
    return {f.name for f in dataclasses.fields(cls) if f.init}


def _type_name(value) -> str:
    """Type of a config value for an error message; an empty YAML entry is None."""
    return "nothing" if value is None else type(value).__name__


def _require_mapping(value, what: str) -> None:
    """Raise unless a config section or fitting component is a mapping."""
    if not isinstance(value, dict):
        raise ValueError(
            f"{what} must be a mapping of parameter names to values, "
            f"got {_type_name(value)}."
        )


def _validate_config_keys(config: dict, instrument: str) -> None:
    """
    Refuse any config key ECLIPSE does not read.

    Called before anything is loaded, so a bad config fails at once.

    Parameters
    ----------
    config : dict
        Parsed YAML config.
    instrument : str
        `"SWC"`, `"LW"` or `"EIS"`, each with its own detector and telescope
        parameters.

    Raises
    ------
    ValueError
        If the instrument is not supported, a key is not read, or a section
        that is present is not a mapping.
    """
    # First, as the valid keys depend on it.
    if instrument not in _INSTRUMENT_CLASSES:
        raise ValueError(
            f"Unknown instrument '{instrument}'. Supported values: 'SWC', 'LW', 'EIS'."
        )

    det_class, tel_class = _INSTRUMENT_CLASSES[instrument]
    # Old names, such as _dark_current_293k, still work, with a FutureWarning.
    det_keys = _dataclass_keys(det_class) | set(det_class._OLD_NAMES)
    tel_keys = _dataclass_keys(tel_class)
    fil_keys = _dataclass_keys(AluminiumFilter)

    # The filter comes from the top-level 'filter:' section, not this one.
    tel_keys.discard("filter")
    if instrument == "EIS":
        # main() warns about it and ignores it.
        tel_keys.add("microroughness_sigma")

    sections = {
        "simulation": _SIMULATION_KEYS,
        "detector": det_keys,
        "telescope": tel_keys,
        "filter": fil_keys,
    }
    # Other places a key could belong, for suggestions, including the top level
    # for a key at the wrong depth.
    elsewhere = {"": _TOP_LEVEL_KEYS, **sections}

    check_config_keys(config, _TOP_LEVEL_KEYS, "top-level", sections)

    # By presence, not value, so an empty heading (None) gets a clear message.
    for name, allowed in sections.items():
        if name not in config:
            continue
        _require_mapping(config[name], f"The '{name}:' section")
        others = {k: v for k, v in elsewhere.items() if k != name}
        check_config_keys(config[name], allowed, f"'{name}' section", others)

    for name, allowed in (("synthesis", _SYNTHESIS_KEYS), ("raster", _RASTER_KEYS)):
        if name in config:
            _require_mapping(config[name], f"The '{name}:' section")
            check_config_keys(config[name], allowed, f"'{name}' section")

    if "fitting" in config:
        fitting = config["fitting"]
        _require_mapping(fitting, "The 'fitting:' section")
        check_config_keys(fitting, _FITTING_KEYS, "'fitting' section")
        if "components" in fitting:
            components = fitting["components"]
            if not isinstance(components, list):
                raise ValueError(
                    f"'fitting.components' must be a list with one entry per "
                    f"Gaussian component, got {_type_name(components)}."
                )
            for idx, component in enumerate(components):
                where = f"'fitting.components[{idx}]'"
                _require_mapping(component, where)
                check_config_keys(component, _FITTING_COMPONENT_KEYS, where)


def _quantity_or_none(section: dict, key: str, unit, what: str):
    """Quantity in units equivalent to `unit` from a config section, or None if absent."""
    if key not in section or section[key] is None:
        return None
    value = parse_yaml_input(section[key])
    if not isinstance(value, u.Quantity) or not value.unit.is_equivalent(unit):
        raise ValueError(f"'{what}.{key}' must be {unit.physical_type} with units, "
                         f"e.g. '{section[key]}' is not; got {section[key]!r}.")
    return value


def _range_or_none(section: dict, key: str, what: str):
    """`[low, high]` range of lengths from a config section, or None if absent."""
    if key not in section or section[key] is None:
        return None
    bounds = section[key]
    if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
        raise ValueError(f"'{what}.{key}' must be a list of two lengths with units, "
                         f"e.g. ['0 Mm', '20 Mm'], got {bounds!r}.")
    low, high = (parse_yaml_input(b) for b in bounds)
    for value in (low, high):
        if not isinstance(value, u.Quantity) or not value.unit.is_equivalent(u.Mm):
            raise ValueError(f"'{what}.{key}' must hold lengths with units, got {bounds!r}.")
    return (low, high)


def _parse_synthesis_settings(config: dict):
    """Synthesis settings for a time series, from the 'synthesis:' section."""
    from .raster import SynthesisSettings

    section = config.get("synthesis")
    if section is None:
        raise ValueError("An 'atmosphere_series' needs a 'synthesis:' section naming at "
                         "least the 'lines' to synthesise.")
    lines = section.get("lines")
    if isinstance(lines, str):
        lines = [lines]
    if not isinstance(lines, list) or not lines or not all(isinstance(l, str) for l in lines):
        raise ValueError("'synthesis.lines' must be a list of line names such as "
                         "['Fe12_195.1190'].")
    settings = {"lines": tuple(lines)}
    if "abundance" in section:
        settings["abundance"] = str(section["abundance"])
    for key in ("vel_res", "vel_lim"):
        value = _quantity_or_none(section, key, u.km / u.s, "synthesis")
        if value is not None:
            settings[key] = value
    for key in ("crop_y", "crop_z"):
        settings[key] = _range_or_none(section, key, "synthesis")
    if "precision" in section:
        precision = str(section["precision"])
        if precision not in ("float32", "float64"):
            raise ValueError(f"'synthesis.precision' must be 'float32' or 'float64', "
                             f"got {precision!r}.")
        settings["precision"] = np.float32 if precision == "float32" else np.float64
    if section.get("mass_per_electron") is not None:
        value = section["mass_per_electron"]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"'synthesis.mass_per_electron' must be a number of atomic mass "
                             f"units, such as 1.16, got {value!r}.")
        settings["mass_per_electron"] = float(value)
    if section.get("hdf5_dbase_root") is not None:
        settings["hdf5_dbase_root"] = str(section["hdf5_dbase_root"])
    # Whole numbers only, as int() would truncate a fraction.
    for key, least in (("n_workers", 0), ("goft_temperature_chunk", 1)):
        value = section.get(key)
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, int) or value < least:
            raise ValueError(f"'synthesis.{key}' must be a whole number of {least} or more, "
                             f"got {value!r}.")
        settings[key] = value
    return SynthesisSettings(**settings)


def _parse_raster_plan(config: dict):
    """Observing plan from the 'raster:' section."""
    from .raster import RasterPlan

    section = config.get("raster")
    if section is None:
        raise ValueError("A time series needs a 'raster:' section saying at least when "
                         "the observation starts ('start').")
    start = _quantity_or_none(section, "start", u.s, "raster")
    if start is None:
        raise ValueError("'raster.start' is needed: the simulation time at which the "
                         "first exposure starts, with units, e.g. '3850 s'.")
    plan = {"start": start}
    for key in ("steps", "repeats"):
        if section.get(key) is not None:
            plan[key] = section[key]
    plan["step"] = _quantity_or_none(section, "step", u.arcsec, "raster")
    plan["cadence"] = _quantity_or_none(section, "cadence", u.s, "raster")
    plan["centre"] = _quantity_or_none(section, "centre", u.Mm, "raster")
    if section.get("direction") is not None:
        plan["direction"] = section["direction"]
    return RasterPlan(**plan)


def _series_paths(config: dict, key: str) -> list:
    """Files of 'atmosphere_series' or 'synthesis_series', given as a list or a glob pattern."""
    import glob

    value = config[key]
    if isinstance(value, str):
        paths = sorted(glob.glob(value))
        if not paths:
            raise FileNotFoundError(f"'{key}' matches no file: {value}")
        return paths
    if isinstance(value, list) and value and all(isinstance(p, str) for p in value):
        missing = [p for p in value if not Path(p).is_file()]
        if missing:
            raise FileNotFoundError(f"'{key}' names files that do not exist: {missing}")
        return list(value)
    kind = "atmosphere" if key == "atmosphere_series" else "synthesis"
    raise ValueError(f"'{key}' must be a glob pattern or a list of {kind} files, "
                     f"e.g. './data/bifrost/*.h5'.")


# Line observed when the config names none and the synthesis holds several.
DEFAULT_REFERENCE_LINE = "Fe12_195.1190"

# Where synthesise-spectra writes by default, and where older versions did.
DEFAULT_SYNTHESIS_FILE = "./run/input/synthesised_spectra.h5"
LEGACY_SYNTHESIS_FILE = "./run/input/synthesised_spectra.pkl"


def _reference_line(config: dict, synthesis_path) -> str:
    """
    Line to observe in a synthesis file.

    `reference_line` if set. If the key is present but empty, the file's
    first line. If the key is absent, the file's only line, or else the
    default line, which the file must then hold.
    """
    if config.get("reference_line") is not None:
        return config["reference_line"]
    names = synthesis_line_names(synthesis_path)
    if not names:
        # A file with no lines is refused when it is read.
        return DEFAULT_REFERENCE_LINE
    if "reference_line" in config or len(names) == 1:
        return names[0]
    if DEFAULT_REFERENCE_LINE not in names:
        raise ValueError(f"{synthesis_path} holds the lines {names} and no 'reference_line' "
                         f"says which to observe; the default, {DEFAULT_REFERENCE_LINE}, is "
                         f"not among them.")
    return DEFAULT_REFERENCE_LINE


def _parse_pinhole_config(config: dict) -> tuple:
    """
    Pinhole lists from a YAML config, checked.

    The lists have one entry per pinhole, so positions without sizes are
    refused.

    Parameters
    ----------
    config : dict
        Parsed YAML config.

    Returns
    -------
    tuple
        `(pinhole_sizes, pinhole_positions, pinhole_positions_spectral,
        pinhole_wavelengths)`.
    """
    pinhole_sizes = []
    pinhole_positions = []
    if "pinhole_sizes" in config:
        pinhole_sizes = ensure_list(parse_yaml_input(config["pinhole_sizes"]))
    if "pinhole_positions" in config:
        pinhole_positions = ensure_list(config["pinhole_positions"])

    # Fractions of the observed line's own spectral window, one per pinhole.
    pinhole_positions_spectral = []
    if "pinhole_positions_spectral" in config:
        pinhole_positions_spectral = ensure_list(
            config["pinhole_positions_spectral"])

    # The wavelength at each pinhole. Without either list, every pinhole is
    # at the middle of the spectral window.
    pinhole_wavelengths = []
    if "pinhole_wavelengths" in config:
        pinhole_wavelengths = ensure_list(parse_yaml_input(config["pinhole_wavelengths"]))

    pinhole_positions, pinhole_positions_spectral = check_pinhole_lists(
        pinhole_sizes, pinhole_positions, pinhole_positions_spectral, pinhole_wavelengths)

    return pinhole_sizes, pinhole_positions, pinhole_positions_spectral, pinhole_wavelengths


def _parse_fitting_config(config: dict) -> FitConfig | None:
    """
    Fit configuration from the `fitting:` block of a YAML config.

    A block with no components gives the single-Gaussian fit. `FitConfig`
    checks the values, including that there are no components or at least
    two.

    Parameters
    ----------
    config : dict
        Parsed YAML config.

    Returns
    -------
    FitConfig or None
        None if the config has no `fitting:` block.
    """
    fitting_cfg = config.get("fitting", None)
    if fitting_cfg is None:
        return None

    components = []
    for idx, comp_dict in enumerate(fitting_cfg.get("components", [])):
        if "wavelength" not in comp_dict:
            raise ValueError(
                f"fitting.components[{idx}] is missing required field "
                f"'wavelength' (rest wavelength of this Gaussian component, "
                f"e.g. 'wavelength: 195.119 angstrom')."
            )
        components.append(FitComponent(
            wavelength=parse_yaml_input(comp_dict["wavelength"]),
            tie_center=comp_dict.get("tie_center", None),
            tie_width=comp_dict.get("tie_width", None),
            amplitude_greater_than=comp_dict.get("amplitude_greater_than", None),
            name=comp_dict.get("name", None),
            velocity_limits=comp_dict.get("velocity_limits"),
            width_limits=comp_dict.get("width_limits"),
        ))

    return FitConfig(
        components=components,
        primary_component=fitting_cfg.get("primary_component", 0),
        constrain_positive_intensity=fitting_cfg.get(
            "constrain_positive_intensity", False),
        backend=fitting_cfg.get("backend", None),
        max_iter=fitting_cfg.get("max_iter", FitConfig.max_iter),
        bessel_correction=fitting_cfg.get("bessel_correction", False),
        save_iterations=fitting_cfg.get("save_iterations", False),
        weighted=fitting_cfg.get("weighted", True),
        start=fitting_cfg.get("start", "search"),
    )


@debug_on_error
def main() -> None:
    """
    Run the `eclipse` simulation with arguments from `sys.argv`.

    Reads the config file given by `--config`, runs every combination of its
    settings and writes the results to `run/result/<config name>.h5`. The
    `eclipse` command checks the arguments and handles errors.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, help="YAML config file", required=True)
    parser.add_argument("--debug", action="store_true", help="Enable debug mode")
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {args.config}")
    config = load_yaml_config(config_path.read_text())
    run_config(config, config_path.stem, source=args.config, debug=args.debug)


def _set_up_process(debug: bool) -> tuple:
    """
    Set up warnings, debug mode and, under MPI, this rank's CPUs and output.

    Returns this rank and the number of ranks.
    """
    global _STARTING_STDERR
    # Quieten astropy's WCS warnings.
    for msg in [
        "target cannot be converted to ICRS",
        "target cannot be converted to ICRS, so will not be set on SpectralCoord",
        "No observer defined on WCS, SpectralCoord will be converted without any velocity frame change",
    ]:
        warnings.filterwarnings("ignore", message=msg, category=UserWarning)
    warnings.filterwarnings("ignore", module="astropy.wcs.wcsapi.fitswcs", category=UserWarning)

    set_debug_mode(debug)
    if debug:
        print("Debug mode enabled - will break to IPython on errors")

    # Under srun or mpirun with several tasks, the Monte Carlo iterations are
    # split across the ranks.
    from .utils import _get_mpi_info
    _, _mpi_rank, _mpi_size = _get_mpi_info()
    if _mpi_size > 1:
        # Intel MPI pins each rank to cores, which breaks joblib/loky, so widen
        # the affinity to this rank's share of the step's CPUs on the node. Not
        # CPUs 0 to n, which every rank would share and which, on a shared
        # node, need not be this job's.
        _cpus = _rank_cpus(os.environ, _allowed_cpus(os.environ, _cpuset(),
                                                     sorted(os.sched_getaffinity(0))))
        if _cpus:
            os.sched_setaffinity(0, _cpus)

        if _mpi_rank == 0:
            print(f"MPI distributed mode: {_mpi_size} processes "
                  f"(MC iterations will be split across ranks)")
        elif _STARTING_STDERR is None:
            # Silence non-root ranks at the file descriptors, as SLURM captures
            # fd 1 and 2 directly and tqdm can bypass sys.stderr. The original
            # stderr is kept to report an error before the run is aborted. A
            # later run of the same run file finds them silenced already.
            _STARTING_STDERR = os.dup(2)
            _devnull_fd = os.open(os.devnull, os.O_WRONLY)
            os.dup2(_devnull_fd, 1)
            os.dup2(_devnull_fd, 2)
            os.close(_devnull_fd)
            # closefd=False avoids a ResourceWarning when these are
            # garbage-collected.
            sys.stdout = open(1, "w", closefd=False)
            sys.stderr = open(2, "w", closefd=False)
    return _mpi_rank, _mpi_size


def _top_level_settings(config, source: str, _mpi_rank: int, _mpi_size: int) -> tuple:
    """The configuration's instrument, iterations and CPUs, checked."""
    # An empty file parses to None.
    if config is None:
        raise ValueError(f"Config file is empty: {source}")
    if not isinstance(config, dict):
        raise ValueError(
            f"Config file must be a mapping of keys to values, got "
            f"{type(config).__name__}: {source}"
        )
    # The config is saved with the results, so refuse now a value the results
    # file cannot hold, such as a YAML alias that refers to itself.
    try:
        _to_json(config)
    except (TypeError, RecursionError) as error:
        reason = "a value holds itself" if isinstance(error, RecursionError) else error
        raise ValueError(f"{source} cannot be saved with the results: {reason}") from None

    # Top-level scalar settings. A 'simulation:' that is not a mapping is left
    # for _validate_config_keys to report.
    simulation_section = config.get("simulation")
    if isinstance(simulation_section, dict) and "instrument" in simulation_section:
        raise ValueError(
            "Set the instrument with the top-level 'instrument:' key, not "
            "inside the 'simulation:' section. Both Simulation objects are "
            "built from the top-level value, so one written here would be "
            "read and then ignored."
        )
    instrument = config.get("instrument", "SWC")
    if not isinstance(instrument, str):
        raise ValueError(f"'instrument' must be SWC, LW or EIS, got {instrument!r}.")
    instrument = instrument.upper()

    # Before anything is loaded, so a bad config fails at once.
    _validate_config_keys(config, instrument)

    n_iter = config.get("n_iter", 25)
    # Checked now: 0 would write empty results and report success, and '1e3',
    # a string to PyYAML, would fail only after the ground truth was fitted.
    if isinstance(n_iter, bool) or not isinstance(n_iter, int) or n_iter < 1:
        raise ValueError(f"'n_iter' must be a whole number of iterations, 1 or more, got "
                         f"{n_iter!r}.")
    ncpu = config.get("ncpu", -1)
    # joblib and reproject both use ncpu and agree only on these values. 0,
    # which means every CPU for the synthesis's n_workers, would fail at the
    # first fit.
    if isinstance(ncpu, bool) or not isinstance(ncpu, int) or (ncpu < 1 and ncpu != -1):
        raise ValueError(f"'ncpu' must be a whole number of CPUs, 1 or more, or -1 for all "
                         f"of them, got {ncpu!r}.")

    # Under MPI, cap ncpu at this rank's CPUs so joblib does not oversubscribe.
    # -1 is left alone, as joblib then uses the affinity mask, which
    # I_MPI_PIN_DOMAIN=auto sets correctly.
    if _mpi_size > 1:
        if ncpu != -1:
            slurm_cpus = os.environ.get("SLURM_CPUS_PER_TASK")
            if slurm_cpus is not None:
                available_cpus = int(slurm_cpus)
            else:
                available_cpus = os.cpu_count() or 1
            if ncpu > available_cpus:
                ncpu = available_cpus
        if _mpi_rank == 0:
            print(f"MPI: ncpu={ncpu} per rank")
    return instrument, n_iter, ncpu


def _observed_input(config: dict) -> tuple:
    """
    Whether the run observes a uniform intensity, an atmosphere or a synthesis series.

    Checks that only one input is given and that the sections given belong
    to it.
    """
    # A time series is atmosphere files, synthesised in this run, or synthesis
    # files made beforehand.
    uniform_intensity_mode = "uniform_intensity" in config
    if uniform_intensity_mode and "synthesis_file" in config:
        warnings.warn("'synthesis_file' is ignored: 'uniform_intensity' says what is observed.",
                      UserWarning, stacklevel=3)
    # These describe the line of a uniform intensity only.
    for key in ("rest_wavelength", "thermal_width"):
        if key in config and not uniform_intensity_mode:
            warnings.warn(f"'{key}' is ignored: it describes the line of a 'uniform_intensity', "
                          f"and this run observes the spectra it is given.",
                          UserWarning, stacklevel=3)
    atmosphere_series_mode = "atmosphere_series" in config
    synthesis_series_mode = "synthesis_series" in config
    raster_mode = atmosphere_series_mode or synthesis_series_mode
    given = [key for key in ("uniform_intensity", "synthesis_file", "atmosphere_series",
                             "synthesis_series") if key in config]
    if raster_mode and len(given) > 1:
        raise ValueError(f"Give only one of {given}: each says what is observed.")
    if not atmosphere_series_mode and "synthesis" in config:
        raise ValueError("The 'synthesis:' section belongs to an 'atmosphere_series' run "
                         "and would not be read here.")
    if not raster_mode and "raster" in config:
        raise ValueError("The 'raster:' section belongs to an 'atmosphere_series' or "
                         "'synthesis_series' run and would not be read here.")
    return uniform_intensity_mode, atmosphere_series_mode, synthesis_series_mode


def _noise_free_cubes(entries, dim_names) -> tuple:
    """
    Noise-free cubes keyed for the results, with the cubes seen and the combinations of each.

    Each entry is one noise-free cube, as a dict of its `key` of slit width
    and binning (with the exposure time in a time series), the `cube`, the
    `sweep` values of the first combination to make it, as
    `_params_to_key` gives them, the cube `seen` before the instrument (or
    None) and the keys of its `combinations`. A swept setting that tells
    apart cubes sharing a key, such as `detector.wvl_res`, has its value
    added to every key, in the order of `dim_names`. Otherwise the keys are
    those of slit width and binning alone.
    """
    entries = list(entries)
    groups = {}
    for entry in entries:
        groups.setdefault(entry["key"], []).append(entry["sweep"])
    # In each cube's first combination, a setting that does not change the
    # cube still has its first value, so only one that does can differ.
    extra = [name for name in dim_names
             if any(len({sweep.get(name) for sweep in group}) > 1 for group in groups.values())]
    cubes, seen, combinations = {}, {}, {}
    for entry in entries:
        key = entry["key"] + tuple(entry["sweep"].get(name) for name in extra)
        cubes[key], seen[key], combinations[key] = (entry["cube"], entry["seen"],
                                                    entry["combinations"])
    return cubes, seen, combinations


def _move_aside_an_older_pickle(output_file: Path) -> None:
    """
    Move aside a results pickle of the same name from an older version.

    This stops it being read in place of the results.
    """
    stale = output_file.with_suffix(".pkl")
    if stale.is_file():
        # Do not overwrite a file moved aside before, which may be the
        # only copy of even older results.
        aside = stale.with_name(stale.name + ".old")
        number = 0
        while aside.exists():
            number += 1
            aside = stale.with_name(f"{stale.name}.old.{number}")
        try:
            os.replace(stale, aside)
            print(f"Moved {stale}, from an older version, to {aside.name}")
        except OSError as error:
            print(f"Could not move {stale}, from an older version, aside ({error}); "
                  f"the results are {output_file}, not it")


def run_config(config: dict, name: str, *, source: str | None = None,
               debug: bool = False) -> Path:
    """
    Observe what a configuration describes and write the results.

    Runs every combination of the configuration's settings, as `eclipse
    observe` does for a run file.

    Parameters
    ----------
    config : dict
        Configuration, as read from its YAML file.
    name : str
        Name of the run; the results are written to `run/result/<name>.h5`.
    source : str, optional
        Where the configuration came from, for error messages. Default
        `name`.
    debug : bool, optional
        Open an IPython debugger where an error happens. Default False.

    Returns
    -------
    Path
        Results file.
    """
    return _run_config(config, name, source=source, debug=debug)


def _check_config(config: dict, source: str, *, to_synthesise=None) -> None:
    """
    Check a configuration's settings as `run_config` does, without observing.

    The configuration objects of every combination are built, so a value
    the observation would refuse is refused now. `to_synthesise` holds the
    arguments of the synthesis, from `synthesis.parse_arguments`, if
    ECLIPSE is still to make the `synthesis_file`. The checks that read the
    file then wait until it is observed.
    """
    # The observation reports its settings and warnings when it runs.
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        _run_config(config, source, source=source, check=True, to_synthesise=to_synthesise)


def _run_config(config: dict, name: str, *, source: str | None = None, debug: bool = False,
                check: bool = False, to_synthesise=None) -> Path | None:
    """`run_config`, or with `check` only its checks; see `_check_config`."""
    synthesis_made = to_synthesise is None
    source = name if source is None else source
    results_path = Path(f"run/result/{name}.h5")

    _mpi_rank, _mpi_size = (0, 1) if check else _set_up_process(debug)

    instrument, n_iter, ncpu = _top_level_settings(config, source, _mpi_rank, _mpi_size)

    uniform_intensity_mode, atmosphere_series_mode, synthesis_series_mode = (
        _observed_input(config))
    raster_mode = atmosphere_series_mode or synthesis_series_mode

    if atmosphere_series_mode:
        series_paths = _series_paths(config, "atmosphere_series")
        synthesis_settings = _parse_synthesis_settings(config)
        raster_plan = _parse_raster_plan(config)
        # Empty or absent: the first line.
        reference_line = config.get("reference_line") or synthesis_settings.lines[0]
        if reference_line not in synthesis_settings.lines:
            raise ValueError(f"'reference_line' {reference_line!r} is not one of "
                             f"'synthesis.lines' {list(synthesis_settings.lines)}.")
        print("TIME SERIES MODE")
        print(f"  Atmosphere files: {len(series_paths)}")
        print(f"  Lines: {list(synthesis_settings.lines)}, reference {reference_line}")
        print(f"  Raster: {raster_plan.steps} step(s), {raster_plan.repeats} repeat(s), "
              f"starting at {raster_plan.start}")
    elif synthesis_series_mode:
        series_paths = _series_paths(config, "synthesis_series")
        synthesis_settings = None
        raster_plan = _parse_raster_plan(config)
        reference_line = _reference_line(config, series_paths[0])
        print("TIME SERIES MODE")
        print(f"  Synthesis files: {len(series_paths)}")
        print(f"  Reference line: {reference_line}")
        print(f"  Raster: {raster_plan.steps} step(s), {raster_plan.repeats} repeat(s), "
              f"starting at {raster_plan.start}")
    elif uniform_intensity_mode:
        uniform_intensity = parse_yaml_input(config["uniform_intensity"])
        if not hasattr(uniform_intensity, "unit"):
            raise ValueError(
                "uniform_intensity must include units, e.g. '5000 erg / (s cm2 sr)'"
            )
        uniform_rest_wavelength = parse_yaml_input(config.get("rest_wavelength", "195.119 AA"))
        uniform_thermal_width = parse_yaml_input(config.get("thermal_width", "20 km/s"))
        # Each must be positive, in units of the right kind, as a zero or
        # negative width gives a meaningless fit.
        for key, value, kind, example in (
                ("uniform_intensity", uniform_intensity, u.erg / (u.s * u.cm**2 * u.sr),
                 "5000 erg / (s cm2 sr)"),
                ("rest_wavelength", uniform_rest_wavelength, u.AA, "195.119 AA"),
                ("thermal_width", uniform_thermal_width, u.km / u.s, "20 km/s")):
            if not (isinstance(value, u.Quantity) and value.unit.is_equivalent(kind)
                    and np.isfinite(value.value) and value.value > 0):
                raise ValueError(f"'{key}' must be a positive {kind.physical_type}, such as "
                                 f"'{example}', got {config.get(key)!r}.")
        print("UNIFORM INTENSITY MODE")
        print(f"  Intensity: {uniform_intensity}")
        print(f"  Rest wavelength: {uniform_rest_wavelength}")
        print(f"  Thermal width (1-sigma): {uniform_thermal_width}")
    elif not synthesis_made:
        # ECLIPSE writes the synthesis as a synthesis file.
        synthesis_file = config.get("synthesis_file", DEFAULT_SYNTHESIS_FILE)
        synthesis_is_hdf5 = True
        reference_line = config.get("reference_line")
        if reference_line is None and to_synthesise.lines:
            # An empty reference_line takes the file's first line, which is
            # the first one synthesised.
            reference_line = to_synthesise.lines[0]
    else:
        synthesis_file = config.get("synthesis_file", DEFAULT_SYNTHESIS_FILE)
        # Fall back to the pickle older versions wrote when the synthesis file
        # is left at its default.
        if "synthesis_file" not in config and Path(LEGACY_SYNTHESIS_FILE).is_file():
            if not Path(synthesis_file).is_file():
                synthesis_file = LEGACY_SYNTHESIS_FILE
            else:
                warnings.warn(f"Both {DEFAULT_SYNTHESIS_FILE} and {LEGACY_SYNTHESIS_FILE} exist "
                              f"and 'synthesis_file' names neither; observing "
                              f"{DEFAULT_SYNTHESIS_FILE}, where the synthesis now writes. "
                              f"Name the one to observe with 'synthesis_file'.",
                              UserWarning, stacklevel=2)
        if not Path(synthesis_file).is_file():
            raise FileNotFoundError(
                f"Synthesis file not found: {synthesis_file}. "
                "Please check the 'synthesis_file' path in your config file."
            )
        synthesis_is_hdf5 = is_synthesis_file(synthesis_file)
        if synthesis_is_hdf5:
            reference_line = _reference_line(config, synthesis_file)
        elif not _is_pickle(Path(synthesis_file)):
            raise ValueError(
                f"{synthesis_file} is neither a synthesis file, which is HDF5, nor a synthesis "
                f"pickle as older versions of ECLIPSE wrote. A synthesis from another code is "
                f"written as a synthesis file with eclipse.write_synthesis.")
        else:
            warnings.warn(
                f"{synthesis_file} is a synthesis pickle, as older versions of ECLIPSE "
                f"wrote them. Pickles are deprecated and will not be read in a future "
                f"release: re-run the synthesis, or convert the file with "
                f"eclipse.convert_synthesis_pickle.", FutureWarning, stacklevel=2)
            reference_line = config.get("reference_line", DEFAULT_REFERENCE_LINE)

    # Pinhole config (fixed paired lists, not swept)
    (pinhole_sizes, pinhole_positions, pinhole_positions_spectral,
     pinhole_wavelengths) = _parse_pinhole_config(config)

    # Parse config sections
    sim_fixed, sim_sweep = _parse_section(config.get("simulation", {}), "simulation")
    det_fixed, det_sweep = _parse_section(config.get("detector", {}), "detector")
    # An old name, such as _dark_current_293k, is recorded as the config gives
    # it and passed to the detector under its new one.
    det_renamed = _old_names_used(_INSTRUMENT_CLASSES[instrument][0],
                                  {**det_fixed, **det_sweep}, "detector.", error=ValueError)
    tel_fixed, tel_sweep = _parse_section(config.get("telescope", {}), "telescope")
    fil_fixed, fil_sweep = _parse_section(config.get("filter", {}), "filter")

    # The pixel width is taken where the observed line lands, read from a
    # synthesis file or the uniform-intensity settings.
    focal_plane_dispersion = (sim_fixed.get("focal_plane_dispersion")
                              or True in sim_sweep.get("focal_plane_dispersion", []))
    if focal_plane_dispersion and instrument == "SWC" and (atmosphere_series_mode or not (
            uniform_intensity_mode or synthesis_series_mode or synthesis_is_hdf5)):
        raise ValueError(
            "simulation.focal_plane_dispersion needs the observed line's rest wavelength, which "
            "ECLIPSE reads from a synthesis file or the uniform-intensity settings, not yet from "
            "an atmosphere series or a synthesis pickle.")

    # Without a shutter, every line in the band smears into the window while a
    # frame is cleared and read. A run synthesises only the window, so it
    # cannot model this.
    if "shutter" in det_sweep or det_fixed.get("shutter", True) is False:
        raise ValueError(
            "detector.shutter must be true for an instrument run, which models frames taken "
            "with the shutter closed outside the exposure. Frames taken without it are "
            "modelled by eclipse.readout, which takes the detector's settings.")
    # A run does not model charge transfer either, so a CTE below 1 would be ignored.
    for name in ("cte_parallel", "cte_serial"):
        if name in det_sweep or det_fixed.get(name, 1.0) != 1.0:
            raise ValueError(
                f"detector.{name} must be 1 for an instrument run, which does not model "
                f"charge transfer. Charge left behind as a frame is read is modelled by "
                f"eclipse.readout, which takes the detector's settings.")
    # Nor does it take its wavelengths from the SW focal plane, which it uses
    # only to find each wavelength's row, for the dark current, and, with
    # focal_plane_dispersion, the pixel width. Other values would disagree
    # with its wavelengths.
    if instrument == "SWC":
        focal_plane = {name: det_fixed[name] for name in _FOCAL_PLANE_SETTINGS
                       if name in det_fixed}
        default, given = Detector_SWC(), Detector_SWC(**focal_plane)
        for name in _FOCAL_PLANE_SETTINGS:
            same = _same_setting(getattr(given, name), getattr(default, name))
            if name in det_sweep or not same:
                raise ValueError(
                    f"detector.{name} must be left at its default for an instrument run, "
                    f"which takes its wavelengths from detector.wvl_res, not from the SW focal "
                    f"plane, and needs the two to agree. Full-CCD frames, made by "
                    f"eclipse.full_frame, do.")

    # The wavelength grids are cached by slit width and detector sampling and
    # sized for the spectral PSF, which also depends on psf_slit_width, so it
    # takes one value.
    if "psf_slit_width" in tel_sweep:
        raise ValueError(
            "telescope.psf_slit_width is the slit psf_params was measured with, "
            "so like psf_params it takes a single value and cannot be swept.")

    # Instrument-specific validation
    if instrument == "LW" and config.get("filter"):
        warnings.warn(
            "The 'filter:' section describes SWC's filter and is ignored for LW, which has "
            "no filter.",
            UserWarning,
        )
        fil_fixed, fil_sweep = {}, {}
    lw_windows = []
    if instrument == "LW":
        _check_lw_config(det_fixed, det_sweep, tel_fixed, tel_sweep, sim_fixed, sim_sweep,
                         pinhole_sizes or pinhole_positions or pinhole_positions_spectral
                         or pinhole_wavelengths)
        # Where the observed line can be: its rest wavelength, and the
        # wavelengths of its spectra where they are known.
        if uniform_intensity_mode:
            places = [(uniform_rest_wavelength, None)]
        elif synthesis_series_mode or (not raster_mode and synthesis_made
                                       and synthesis_is_hdf5):
            path = series_paths[0] if synthesis_series_mode else synthesis_file
            line = read_synthesis_layout(path, reference_line)["lines"][reference_line]
            places = [(line["rest_wavelength"], line["wavelength"])]
        else:
            from .synthesis import _parse_line_name, _windows_to_synthesise
            settings = synthesis_settings if atmosphere_series_mode else to_synthesise
            places = [] if settings is None else _windows_to_synthesise(reference_line, settings)
            if not places and reference_line is not None:
                # In a synthesis pickle, or without the CHIANTI database, only
                # the line's name says where it is.
                places = [(_parse_line_name(reference_line)[2] * u.AA, None)]
        hint = ("" if not uniform_intensity_mode or "rest_wavelength" in config else
                f" rest_wavelength was left at its default, {uniform_rest_wavelength}, an SW "
                f"line; give the LW line's.")
        # The band and order the line lands on, unless given; a given one is
        # checked against the line. The first line of a pickle, which an empty
        # reference_line takes, is not known until the pickle is read.
        if places:
            found = _accepted(
                lambda place: (_lw_band_and_order(place[0], det_fixed, hint), place[1]), places)
            band = found[0][0]
            lw_windows = [wavelengths for _, wavelengths in found if wavelengths is not None]
            det_fixed.update(band)
            tel_fixed.update(band)
            observed = "" if uniform_intensity_mode else f"{reference_line}, "
            at = f"at {u.Quantity(places[0][0]).to(u.AA):.3f}, " if len(places) == 1 else ""
            print(f"  Observing {observed}{at}in {band['band']}, order {band['order']}")
    if instrument == "EIS":
        if config.get("filter"):
            warnings.warn(
                "The 'filter:' section describes SWC's filter and is ignored for EIS, whose "
                "filters are folded into its effective area tables.",
                UserWarning,
            )
            fil_fixed, fil_sweep = {}, {}
        vis_sl = [sim_fixed["vis_sl"]] if "vis_sl" in sim_fixed else sim_sweep.get("vis_sl", [])
        if any(np.any(u.Quantity(value).value > 0) for value in vis_sl):
            warnings.warn(
                "EIS's filters are not modelled for visible light, so vis_sl reaches its CCD "
                "as given, where for SWC it is the flux before the filter. Give EIS the flux "
                "after its filters.",
                UserWarning,
            )
        for key in ("microroughness_sigma",):
            if key in tel_fixed or key in tel_sweep:
                warnings.warn(
                    f"EIS does not support '{key}'. This parameter will be ignored.",
                    UserWarning,
                )
                tel_fixed.pop(key, None)
                tel_sweep.pop(key, None)
        # Any pinhole key, as positions given alone would otherwise be ignored.
        if (pinhole_sizes or pinhole_positions or pinhole_positions_spectral
                or pinhole_wavelengths
                or sim_fixed.get("enable_pinholes")
                or any(sim_sweep.get("enable_pinholes", []))
                or "pinhole_visible_wavelength" in sim_fixed
                or "pinhole_visible_wavelength" in sim_sweep):
            raise ValueError(
                "Pinhole effects are not supported for EIS. Remove "
                "enable_pinholes, pinhole_sizes, pinhole_positions, "
                "pinhole_positions_spectral, pinhole_wavelengths and "
                "pinhole_visible_wavelength, or run this "
                "config against SWC."
            )

    # Parse fitting configuration
    fit_config = _parse_fitting_config(config)
    if fit_config is not None:
        if fit_config.backend == "mpfit":
            backend_label = "mpfit (forced)"
        elif fit_config.backend == "scipy":
            backend_label = "scipy (forced)"
        else:
            backend_label = "scipy (auto)"
        if fit_config.is_single:
            print(f"Single-Gaussian fitting: max_iter={fit_config.max_iter}, "
                  f"backend={backend_label}")
        else:
            print(f"Multi-component fitting enabled: {fit_config.n_components} components "
                  f"(primary={fit_config.primary_component}, "
                  f"{fit_config.n_full_params} params, "
                  f"backend={backend_label})")

    # Parse off-chip slit binning (ground-based spatial binning along the slit)
    offchip_bin_slits = ensure_list(config.get("offchip_bin_slit", [1]))

    # Parse which signals to fit (default: both DN and photon)
    fit_signals = config.get("fit_signals", "both")
    if fit_signals not in ("both", "dn", "photon"):
        raise ValueError(
            f"Unknown fit_signals value '{fit_signals}'. "
            f"Supported values: 'both', 'dn', 'photon'."
        )
    if fit_signals != "both":
        skipped = "photon" if fit_signals == "dn" else "dn"
        print(f"Fitting only '{fit_signals}' signal (skipping '{skipped}')")
    # Unless turned off, DN fits are weighted by each pixel's uncertainty and
    # photon fits maximise the Poisson likelihood. The ground truth is weighted
    # like the DN fits, except when only photons are fitted, as there is then
    # no DN uncertainty.
    weighted_fits = fit_config is None or fit_config.weighted
    weighted_truth = weighted_fits and fit_signals != "photon"
    print("DN fits weighted by each pixel's uncertainty, photon fits by their Poisson "
          "likelihood" if weighted_fits else "Fits unweighted")

    def _fit_ground_truth(cube_binned, offchip_bin_slit, uncertainty=None):
        """Fit to the noise-free spectra, reporting where it failed."""
        print(f"Fitting ground truth cube (offchip_bin_slit={offchip_bin_slit})...")
        truth = ground_truth_summary(cube_binned, fit_config, n_jobs=ncpu,
                                     uncertainty=uncertainty)
        truth_failed = truth["failed"]
        if truth_failed.any():
            print(f"  Ground truth fit failed in {np.count_nonzero(truth_failed)} "
                  f"of {truth_failed.size} pixels; their true velocity and "
                  f"width are NaN")
        return truth
    # Plain ints only, as int() would turn a fraction or a numeric string into
    # one.
    if not offchip_bin_slits or any(isinstance(v, bool) or not isinstance(v, int) or v < 1
                                    for v in offchip_bin_slits):
        raise ValueError(f"'offchip_bin_slit' must be whole numbers of rows, 1 or more, got "
                         f"{config.get('offchip_bin_slit')!r}.")
    offchip_bin_slits = deduplicate_list(offchip_bin_slits, "offchip_bin_slit")
    if any(b > 1 for b in offchip_bin_slits):
        print(f"Off-chip slit binning values: {offchip_bin_slits} "
              f"(ground-based, all noise per pixel before summation)")

    # Settings not given anywhere take the dataclasses' defaults.
    sim_defaults = {f.name: f.default for f in dataclasses.fields(Simulation)}
    for attr in _SIM_DEFAULTED:
        if attr not in sim_fixed and attr not in sim_sweep:
            sim_fixed[attr] = sim_defaults[attr]
    det_defaults = {f.name: f.default
                    for f in dataclasses.fields(_INSTRUMENT_CLASSES[instrument][0])}
    # The LW detector has an APS temperature instead, with its own default.
    if ("ccd_temperature" in det_defaults and "ccd_temperature" not in det_fixed
            and "ccd_temperature" not in det_sweep):
        det_fixed["ccd_temperature"] = det_defaults["ccd_temperature"]

    def _swept(*attrs):
        """List of values for each simulation attribute in `attrs`: swept, or the fixed one."""
        return [list(sim_sweep[attr]) if attr in sim_sweep else [sim_fixed[attr]]
                for attr in attrs]

    # Warnings
    psf_vals = list(sim_sweep.get("psf", [sim_fixed.get("psf", False)]))
    if any(psf_vals):
        if instrument == "SWC":
            warnings.warn(
                "The SWC PSF is the modelled PSF including simulations and some microroughness "
                "measurements. Final PSF will be measured before launch.",
                UserWarning,
            )
        elif instrument == "EIS":
            warnings.warn(
                "The EIS PSF is not well understood. We use a symmetrical Gaussian kernel with "
                "a FWHM of 3 pixels from Ugarte-Urra (2016) EIS Software Note 2.",
                UserWarning,
            )
        elif instrument == "LW":
            warnings.warn(
                "The LW PSF is a Gaussian with the band's worst-case spatial and spectral "
                "resolution from the optical design, RSC-2022021C. Final PSF will be measured "
                "before launch.",
                UserWarning,
            )

    noise_vals = list(sim_sweep.get("noise", [sim_fixed.get("noise", True)]))
    if not all(noise_vals) and n_iter > 1:
        warnings.warn(
            f"noise is False, so every Monte Carlo iteration is identical. "
            f"n_iter is {n_iter}; set it to 1 to avoid repeating the same "
            f"deterministic run.",
            UserWarning,
        )

    enable_ph_vals = list(sim_sweep.get("enable_pinholes", [sim_fixed.get("enable_pinholes", False)]))
    if any(enable_ph_vals):
        warnings.warn(
            "Pinhole effects are only intended for use by the instrument team. "
            "Please contact MSSL for more information.",
            UserWarning,
        )
        if not pinhole_sizes:
            warnings.warn(
                "enable_pinholes is True but no pinhole_sizes specified. "
                "Pinhole effects will be disabled.",
                UserWarning,
            )
            if "enable_pinholes" in sim_sweep:
                sim_sweep["enable_pinholes"] = [False]
            else:
                sim_fixed["enable_pinholes"] = False
    # The wavelength sets only the light through the pinholes.
    if "pinhole_visible_wavelength" in sim_sweep and not (pinhole_sizes and any(enable_ph_vals)):
        raise ValueError(
            "simulation.pinhole_visible_wavelength sets the light through the pinholes, which "
            "are off, so a sweep of it would repeat one run. Give it one value, or turn the "
            "pinholes on with enable_pinholes and pinhole_sizes.")

    # Each list-valued entry becomes a sweep dimension, named
    # "section.attribute".
    sweep_dims = {}
    for attr, vals in sim_sweep.items():
        sweep_dims[f"simulation.{attr}"] = vals
    for attr, vals in det_sweep.items():
        sweep_dims[f"detector.{attr}"] = vals
    for attr, vals in tel_sweep.items():
        sweep_dims[f"telescope.{attr}"] = vals
    for attr, vals in fil_sweep.items():
        if instrument == "SWC":
            sweep_dims[f"filter.{attr}"] = vals

    def _dimensions():
        """Names and values of the swept dimensions, and the number of combinations."""
        names = list(sweep_dims)
        values = [sweep_dims[n] for n in names]
        return names, values, math.prod(len(v) for v in values)

    dim_names, dim_values, total_combinations = _dimensions()
    print(f"\nRunning {total_combinations} parameter combination(s).")
    if sweep_dims:
        print("Swept dimensions:")
        for dim, vals in sweep_dims.items():
            print(f"  {dim}: {vals}")

    # Main sweep loop
    all_results = {}
    # cube_reb_cache: keyed by (slit_width_arcsec, plate_scale, wvl_res)
    cube_reb_cache = {}
    # rebin_cache: keyed by (slit_width_arcsec, plate_scale, wvl_res, offchip_bin_slit)
    rebin_cache = {}
    # observed_cache: cubes the Monte Carlo observes through the PSF, keyed by
    # sampling and PSF.
    observed_cache = {}
    # Synthesis-series raster, its metadata and its summed spectra, by sampling.
    raster_syntheses = {}
    # Each noise-free cube the truth is fitted to, by rebin_cache key, for
    # _noise_free_cubes.
    noise_free = {}

    # Add offchip_bin_slit as a sweep dimension if needed
    if len(offchip_bin_slits) > 1:
        sweep_dims["offchip_bin_slit"] = offchip_bin_slits
        dim_names, dim_values, total_combinations = _dimensions()
        print(f"\nUpdated to {total_combinations} parameter combination(s) (including offchip_bin_slit sweep).")

    # Each raster of a time series is observed on its own, so repeated
    # rasters, or the exposures of a sit-and-stare, are swept over.
    if raster_mode and raster_plan.repeats > 1:
        sweep_dims["raster.repeat"] = list(range(raster_plan.repeats))
        dim_names, dim_values, total_combinations = _dimensions()
        print(f"\nUpdated to {total_combinations} parameter combination(s) (one per raster repeat).")

    def _combinations():
        """New iterator over the sweep's combinations."""
        return itertools_product(*dim_values) if dim_names else iter([()])

    def _combination(combo_values):
        """Sweep values and config objects of one combination; the objects check the values."""
        combo = dict(zip(dim_names, combo_values)) if dim_names else {}
        offchip = combo.pop("offchip_bin_slit", offchip_bin_slits[0])
        repeat = combo.pop("raster.repeat", 0)

        # Merge sweep values with fixed values for this combination
        all_sim = {
            **sim_fixed,
            **{k[len("simulation."):]: v for k, v in combo.items() if k.startswith("simulation.")},
        }
        all_det = {
            **det_fixed,
            **{k[len("detector."):]: v for k, v in combo.items() if k.startswith("detector.")},
        }
        all_det = {det_renamed.get(k, k): v for k, v in all_det.items()}
        all_tel = {
            **tel_fixed,
            **{k[len("telescope."):]: v for k, v in combo.items() if k.startswith("telescope.")},
        }
        all_fil = {
            **fil_fixed,
            **{k[len("filter."):]: v for k, v in combo.items() if k.startswith("filter.")},
        }

        # Build config objects
        if instrument == "SWC":
            fil = AluminiumFilter(**all_fil) if all_fil else AluminiumFilter()
            tel_kwargs = {k: v for k, v in all_tel.items() if k != "filter"}
            tel_kwargs["filter"] = fil
            tel = Telescope_EUVST(**tel_kwargs)
            det = Detector_SWC(**all_det) if all_det else Detector_SWC()
        elif instrument == "LW":
            fil = None
            tel = Telescope_EUVST_LW(**all_tel)
            det = Detector_LW(**all_det)
        else:
            fil = None
            tel_kwargs = {k: v for k, v in all_tel.items() if k != "filter"}
            tel = Telescope_EIS(**tel_kwargs) if tel_kwargs else Telescope_EIS()
            det = Detector_EIS(**all_det) if all_det else Detector_EIS()

        enable = all_sim["enable_pinholes"]
        sim = Simulation(
            expos=all_sim["expos"],
            n_iter=n_iter,
            slit_width=all_sim["slit_width"],
            ncpu=ncpu,
            instrument=instrument,
            vis_sl=all_sim["vis_sl"],
            psf=all_sim["psf"],
            psf_boundary=all_sim["psf_boundary"],
            spectral_psf=all_sim["spectral_psf"],
            slit_mask=all_sim["slit_mask"],
            focal_plane_dispersion=all_sim["focal_plane_dispersion"],
            noise=all_sim["noise"],
            readout_dark_current=all_sim["readout_dark_current"],
            enable_pinholes=enable,
            pinhole_sizes=pinhole_sizes if enable else [],
            pinhole_positions=pinhole_positions if enable else [],
            pinhole_positions_spectral=pinhole_positions_spectral if enable else [],
            pinhole_wavelengths=pinhole_wavelengths if enable else [],
            pinhole_visible_wavelength=all_sim.get("pinhole_visible_wavelength",
                                                   Simulation.pinhole_visible_wavelength),
        )
        # Check the optics' spectral FWHM now, as it depends on the telescope
        # and detector together. It is needed when psf_params is for a given
        # slit, and always for the PSF convolved with the slit.
        if sim.focal_plane_dispersion:
            det = _with_focal_plane_width(det, all_det)
        if tel.psf_slit_width is not None or (sim.psf and sim.spectral_psf == "convolution"):
            spectral_optics_fwhm(tel, det)
        return combo, offchip, repeat, fil, tel, det, sim

    def _with_focal_plane_width(det, all_det):
        """
        `det` with the focal plane's pixel width where the observed line lands.

        `det` as it is if the line is not known yet.
        """
        if "wvl_res" in all_det:
            raise ValueError("simulation.focal_plane_dispersion takes the pixels' width from "
                             "the focal plane, so detector.wvl_res would be ignored; give one "
                             "or the other.")
        wavelength = _observed_wavelength()
        if wavelength is None:
            return det
        low, high = det.lit_band
        if not low <= wavelength <= high:
            raise ValueError(f"simulation.focal_plane_dispersion needs the observed line on the "
                             f"focal plane, but {wavelength} is outside the lit band, "
                             f"{low} to {high}.")
        try:
            width = FocalPlane_SWC.from_detector(det).pixel_width(wavelength)
        except ValueError as error:
            raise ValueError(f"simulation.focal_plane_dispersion needs the observed line on the "
                             f"focal plane: {error}") from None
        return dataclasses.replace(det, wvl_res=width.to(det.wvl_res.unit))

    observed_wavelength = []

    def _observed_wavelength():
        """Rest wavelength of the line the run observes, read once; None if not known yet."""
        if not observed_wavelength:
            if uniform_intensity_mode:
                found = uniform_rest_wavelength
            elif not (raster_mode or synthesis_made):
                # The synthesis is not made yet, so its line is not known.
                return None
            elif synthesis_series_mode or (not raster_mode and synthesis_is_hdf5):
                path = series_paths[0] if synthesis_series_mode else synthesis_file
                layout = read_synthesis_layout(path, reference_line)
                found = layout["lines"][reference_line]["rest_wavelength"]
            else:
                raise ValueError("simulation.focal_plane_dispersion needs a synthesis file or a "
                                 "uniform intensity.")
            observed_wavelength.append(u.Quantity(found).to(u.AA))
        return observed_wavelength[0]

    # Check every combination before running any, as results are saved only
    # at the end.
    for combo_values in _combinations():
        _, _, _, _, tel, det, sim = _combination(combo_values)
        if lw_windows:
            _accepted(lambda wavelengths: _check_lw_window(wavelengths, tel, det, sim.slit_width),
                      lw_windows)
    # Read the throughput tables now too. They cannot be swept, so the last
    # combination's are every combination's.
    if instrument == "SWC":
        for table in (tel.pm_table, tel.grating_table, tel.filter.al_table,
                      tel.filter.oxide_table, tel.filter.c_table):
            _load_throughput_table(table)
    elif instrument == "LW":
        tables = [tel.pm_table, tel.grating_table_1st, tel.grating_table_2nd]
        tables += [tel.contamination_table] if tel.contamination_factor is None else []
        tables += [det.qe_table] if det.qe_euv is None else []
        for table in tables:
            _load_throughput_table(table)

    # A uniform intensity has no position along the slit for the fiducials
    # to block.
    if uniform_intensity_mode and (sim_fixed.get("slit_mask")
                                   or True in sim_sweep.get("slit_mask", [])):
        raise ValueError("simulation.slit_mask needs a scene along the slit, from a "
                         "synthesis or an atmosphere, not a uniform intensity.")
    if check:
        return None

    # Load or create input cube
    raster = None
    raster_summed = {}
    synthesis = None
    # Metadata kept with the cubes from a single synthesis file: its dynamic
    # mode.
    file_meta = {}
    if uniform_intensity_mode:
        cube_sim = None
        print("\nSkipping atmosphere loading (uniform intensity mode).")
    elif atmosphere_series_mode:
        # The cubes are synthesised per combination in the loop, since the
        # slit width and exposure time decide what the slit sees.
        cube_sim = None
        print("\nReading the atmosphere series...")
        series = AtmosphereSeries(series_paths)
        print(f"  {len(series)} snapshots from {series.times[0]:.3f} to {series.times[-1]:.3f}")
        # Check the plan before computing the contribution functions, which
        # take minutes and gigabytes.
        RasterSynthesiser.check_plan(series, raster_plan, *_swept("slit_width", "expos"))
        raster = RasterSynthesiser(series, synthesis_settings, reference_line=reference_line)
    elif synthesis_series_mode:
        # The spectra are read per combination in the loop, a strip of
        # columns at a time, each column once.
        cube_sim = None
        print("\nReading the synthesis series...")
        series = SynthesisSeries(series_paths, reference_line)
        print(f"  {len(series)} snapshots from {series.times[0]:.3f} to {series.times[-1]:.3f}")
        print(f"  Lines in the window of {reference_line}: {', '.join(series.lines)}")
        SynthesisRaster.check_plan(series, raster_plan, *_swept("slit_width", "expos"))
        raster = SynthesisRaster(series)
    else:
        print(f"\nLoading the synthesis from {synthesis_file}...")
        print(f"Using '{reference_line}' as reference line for wavelength grid and metadata...")
        if synthesis_is_hdf5:
            # Read only the lines that reach the reference line's window and
            # sum them on its wavelengths. The sum is resampled onto the
            # detector grid per slit width in the loop.
            synthesis = read_synthesis(synthesis_file, reference_line)
            print(f"  Lines in its window: {', '.join(synthesis.lines)}")
            if synthesis.source:
                print(f"  Source: {synthesis.source}")
            products = read_synthesis_products(synthesis_file, keys=("dynamic_mode",))
            dynamic_mode_info = products.get("dynamic_mode", {"enabled": False})
            summed_input = synthesis.summed(reference_line)
            # Saved in the results as the spectra the instrument observed, if
            # their wavelengths are evenly spaced so a WCS can describe them.
            file_meta = {"dynamic_mode": dynamic_mode_info}
            cube_sim = (synthesis.summed_cube(reference_line, summed_input, file_meta)
                        if synthesis.evenly_spaced(reference_line) else None)
        else:
            cube_sim, dynamic_mode_info = load_atmosphere(synthesis_file, reference_line)

        _check_dynamic_mode_synthesis(dynamic_mode_info, sweep_dims, sim_fixed)

    def _check_offchip_bins(fov_along_slit):
        """Refuse an offchip_bin_slit that bins more rows than a combination's scene covers."""
        for combo_values in _combinations():
            _, n_bin, _, _, tel, det, sim = _combination(combo_values)
            # A masked run keeps only the rows along the slit.
            extent = min(fov_along_slit, tel.slit_length) if sim.slit_mask else fov_along_slit
            n_slit = _whole_pixels(extent, det.plate_scale_angle)
            if n_bin > n_slit:
                raise ValueError(
                    f"offchip_bin_slit {n_bin} bins more rows than the {n_slit} along the "
                    f"slit, so there would be nothing left; bin at most {n_slit}.")

    # The off-chip binning is checked against the scene when it is first
    # rebinned. A uniform intensity is made with the rows it bins.
    offchip_checked = uniform_intensity_mode

    for combination_idx, combo_values in enumerate(_combinations(), start=1):
        (combo, offchip_bin_slit, raster_repeat, filter_obj, TEL, DET,
         SIM) = _combination(combo_values)

        # Extract core simulation params
        slit_width = SIM.slit_width
        expos = SIM.expos
        vis_sl = SIM.vis_sl
        psf = SIM.psf
        slit_mask = SIM.slit_mask
        psf_boundary = SIM.psf_boundary
        spectral_psf = SIM.spectral_psf
        noise = SIM.noise
        enable_pinholes = SIM.enable_pinholes

        # Two-level cache: rebinning does not depend on offchip_bin_slit, so
        # cube_reb_cache is keyed by the sampling alone. The spectral PSF's
        # width is in the key, as it sets how far the wavelength grid reaches
        # and changes with the resolution budget, which may be swept.
        sampling_key = (
            slit_width.to_value(u.arcsec),
            DET.plate_scale_angle.to_value(u.arcsec / u.pixel),
            DET.wvl_res.to_value(u.cm / u.pixel),
            spectral_psf_fwhm(TEL, DET, slit_width),
        )
        # A uniform-intensity cube has offchip_bin_slit pixels along the slit,
        # with independent noise to sum, so the key includes it. A time series
        # is synthesised per exposure time as well as per slit width.
        if uniform_intensity_mode:
            cube_reb_key = (*sampling_key, offchip_bin_slit)
        elif raster_mode:
            cube_reb_key = (*sampling_key, expos.to_value(u.s), raster_repeat)
        else:
            cube_reb_key = sampling_key
        # The slit's mask cuts the truth to the slit's length, as well as the observation.
        slit_key = (TEL.slit_length.to_value(u.arcsec),) if slit_mask else ()
        rebin_cache_key = (*cube_reb_key, offchip_bin_slit, *slit_key)

        if atmosphere_series_mode and cube_reb_key not in cube_reb_cache:
            print(f"\nSynthesising the time series as observed "
                  f"(slit_width={slit_width}, expos={expos})...")
            cube_sim = raster.summed_cube(raster_plan, slit_width, expos, reference_line,
                                          repeat=raster_repeat)
            raster_summed[cube_reb_key] = cube_sim
            print(f"  {cube_sim.data.shape[1]} exposures, {raster.strips_synthesised} "
                  f"strips synthesised so far")
        if synthesis_series_mode and cube_reb_key not in cube_reb_cache:
            print(f"\nReading the time series as observed "
                  f"(slit_width={slit_width}, expos={expos})...")
            # The exposures form a synthesis, one column each, which goes onto
            # the detector like a single snapshot.
            synthesis, raster_meta = raster.synthesis(raster_plan, slit_width, expos,
                                                      repeat=raster_repeat)
            summed_input = synthesis.summed(reference_line)
            cube_sim = None
            if synthesis.evenly_spaced(reference_line):
                cube_sim = synthesis.summed_cube(reference_line, summed_input, raster_meta)
            raster_summed[cube_reb_key] = cube_sim
            raster_syntheses[cube_reb_key] = (synthesis, raster_meta, summed_input)
            print(f"  {len(raster_meta['positions'])} exposures, {raster.strips_read} "
                  f"strips read so far")

        if cube_reb_key not in cube_reb_cache:
            print(
                f"\nRebinning atmosphere "
                f"(slit_width={slit_width}, "
                f"plate_scale={DET.plate_scale_angle}, "
                f"wvl_res={DET.wvl_res})..."
            )
            SIM_rebin = Simulation(
                expos=1.0 * u.s,
                n_iter=n_iter,
                slit_width=slit_width,
                ncpu=ncpu,
                instrument=instrument,
                psf=False,
            )
            if uniform_intensity_mode:
                cube_reb_cache[cube_reb_key] = create_uniform_intensity_cube(
                    total_intensity=uniform_intensity,
                    rest_wavelength=uniform_rest_wavelength,
                    thermal_width=uniform_thermal_width,
                    det=DET,
                    sim=SIM_rebin,
                    n_slit_pixels=offchip_bin_slit,
                    tel=TEL,
                )
            else:
                # A slit wider than the one psf_params is for spreads each line
                # beyond the synthesis window's margin, so the window is padded
                # to hold it. The reference slit's window is unchanged.
                if synthesis is None:
                    rebinned = rebin_atmosphere(cube_sim, DET, SIM_rebin)
                else:
                    rebinned = rebin_spectra(
                        synthesis, reference_line, DET, SIM_rebin, summed=summed_input,
                        meta=raster_meta if synthesis_series_mode else file_meta)
                cube_reb_cache[cube_reb_key] = pad_spectral_axis(
                    rebinned, spectral_psf_margin(TEL, DET, slit_width))
                if not offchip_checked:
                    # The scene's length along the slit is the same for every
                    # combination, so all can be checked now.
                    _check_offchip_bins(cube_reb_cache[cube_reb_key].meta["fov_along_slit"])
                    offchip_checked = True

        cube_reb = cube_reb_cache[cube_reb_key]

        if rebin_cache_key not in rebin_cache:
            # Apply off-chip binning
            cube_reb_binned = rebin_slit_offchip(
                crop_to_the_slit(cube_reb, TEL, DET, slit_width) if slit_mask else cube_reb,
                offchip_bin_slit)

            # A weighted ground-truth fit uses the expected DN uncertainties,
            # which depend on the exposure and the instrument, so it is
            # fitted for each combination below.
            ground_truth = (None if weighted_truth
                            else _fit_ground_truth(cube_reb_binned, offchip_bin_slit))
            rebin_cache[rebin_cache_key] = (cube_reb_binned, ground_truth)
            # Key by (slit_width_arcsec, offchip_bin_slit) so a sweep over
            # binning keeps every cube. A time series adds the exposure time,
            # which changes the cube too.
            cube_key = ((sampling_key[0], expos.to_value(u.s), raster_repeat, offchip_bin_slit)
                        if raster_mode else (sampling_key[0], offchip_bin_slit))
            if "slit_mask" in sim_sweep or "slit_length" in tel_sweep:
                cube_key += slit_key
            noise_free[rebin_cache_key] = {
                "key": cube_key, "cube": cube_reb_binned, "sweep": dict(_params_to_key(combo)),
                "seen": raster_summed[cube_reb_key] if raster_mode else None,
                "combinations": []}

        cube_reb_binned, ground_truth = rebin_cache[rebin_cache_key]

        # The cube the Monte Carlo observes: the scene laid onto the pixels
        # through the telescope, each photon counted at its own wavelength.
        # With the PSF on, the scene is blurred before it is laid onto the
        # pixels, as blurring the pixels afterwards would move a narrow line
        # within its pixel. With slit_mask on, the slit's ends and fiducials
        # are cut out in the same step. The ground truth has none of these. A
        # uniform intensity is remade through the spectral response, which
        # depends on the slit, the telescope and spectral_psf.
        cube_obs = cube_reb
        # The observed cube includes the telescope's throughput and PSF, so
        # every telescope and filter setting is in the key except
        # visible_decade_thickness, as the Monte Carlo adds the visible light.
        # With the pinholes on, it also includes the light they let through.
        filter_params = (_extract_config_params(filter_obj, "filter")
                         if filter_obj is not None else {})
        filter_params.pop("filter.visible_decade_thickness", None)
        telescope_key = _params_to_key({**_extract_config_params(TEL, "telescope"),
                                        **filter_params})
        pinholes = _pinholes_on(SIM)
        if uniform_intensity_mode:
            if psf:
                psf_key = (*cube_reb_key, spectral_psf, telescope_key, pinholes)
                if psf_key not in observed_cache:
                    observed_cache[psf_key] = create_uniform_intensity_cube(
                        total_intensity=uniform_intensity,
                        rest_wavelength=uniform_rest_wavelength,
                        thermal_width=uniform_thermal_width,
                        det=DET,
                        sim=SIM,
                        n_slit_pixels=offchip_bin_slit,
                        tel=TEL,
                    )
                cube_obs = observed_cache[psf_key]
        else:
            psf_key = (*cube_reb_key, psf, slit_mask, spectral_psf, psf_boundary, telescope_key,
                       pinholes)
            if psf_key not in observed_cache:
                print("Laying the scene onto the detector through the telescope...")
                SIM_obs = Simulation(expos=1.0 * u.s, n_iter=n_iter, slit_width=slit_width,
                                     ncpu=ncpu, instrument=instrument, psf=psf,
                                     psf_boundary=psf_boundary, spectral_psf=spectral_psf,
                                     slit_mask=slit_mask,
                                     enable_pinholes=SIM.enable_pinholes,
                                     pinhole_sizes=list(SIM.pinhole_sizes),
                                     pinhole_positions=list(SIM.pinhole_positions),
                                     pinhole_positions_spectral=list(
                                         SIM.pinhole_positions_spectral),
                                     pinhole_wavelengths=list(SIM.pinhole_wavelengths))
                across = across_slit_fwhm(TEL) if psf else None
                extend = psf_boundary == "replicate"
                if atmosphere_series_mode:
                    scene = raster_summed[cube_reb_key] if across is None else raster.summed_cube(
                        raster_plan, slit_width, expos, reference_line, repeat=raster_repeat,
                        across_slit=across, extend=extend)
                    observed = rebin_atmosphere(scene, DET, SIM_obs, tel=TEL)
                elif synthesis_series_mode:
                    series_synthesis, series_meta, series_summed = raster_syntheses[cube_reb_key]
                    if across is not None:
                        series_synthesis, series_meta = raster.synthesis(
                            raster_plan, slit_width, expos, repeat=raster_repeat,
                            across_slit=across, extend=extend)
                        series_summed = None
                    observed = rebin_spectra(series_synthesis, reference_line, DET, SIM_obs,
                                             summed=series_summed, meta=series_meta, tel=TEL)
                elif synthesis is None:
                    observed = rebin_atmosphere(cube_sim, DET, SIM_obs, tel=TEL)
                else:
                    observed = rebin_spectra(synthesis, reference_line, DET, SIM_obs,
                                             summed=summed_input, meta=file_meta, tel=TEL)
                observed_cache[psf_key] = (crop_to_the_slit(observed, TEL, DET, slit_width)
                                           if slit_mask else observed)
            cube_obs = observed_cache[psf_key]

        # Progress output
        print(f"\n--- Combination {combination_idx}/{total_combinations} ---")
        for k, v in combo.items():
            print(f"  {k}: {v}")
        if offchip_bin_slit > 1:
            print(f"  offchip_bin_slit: {offchip_bin_slit}")
        if raster_mode and raster_plan.repeats > 1:
            print(f"  raster.repeat: {raster_repeat}")
        if not combo and offchip_bin_slit == 1 and not (raster_mode and raster_plan.repeats > 1):
            print("  (single combination - all parameters fixed)")
        print(f"  Calculated dark current: {DET.dark_current:.2e}")
        if instrument in ("SWC", "LW"):
            print(f"  Microroughness sigma: {TEL.microroughness_sigma}")
        if enable_pinholes and pinhole_sizes:
            print(f"  Pinhole sizes: {pinhole_sizes}")
            print(f"  Pinhole positions: {pinhole_positions}")

        if weighted_truth:
            # Weight the ground truth by the expected DN uncertainty, so it is
            # the same fit as for the measured spectra.
            expected = expected_dn_uncertainty(cube_obs, expos, DET, TEL, SIM, offchip_bin_slit,
                                               uniform_mode=uniform_intensity_mode)
            if expected.shape != cube_reb_binned.data.shape:
                raise RuntimeError(
                    f"The detector's pixels, shaped {expected.shape}, do not match the "
                    f"spectra the ground truth is fitted to, shaped "
                    f"{cube_reb_binned.data.shape}.")
            ground_truth = _fit_ground_truth(cube_reb_binned, offchip_bin_slit, expected)

        # Run Monte Carlo
        first_dn_signal, dn_fit_stats, first_photon_signal, photon_fit_stats = monte_carlo(
            cube_obs, expos, DET, TEL, SIM,
            n_iter=SIM.n_iter,
            fit_config=fit_config,
            offchip_bin_slit=offchip_bin_slit,
            fit_signals=fit_signals,
            uniform_mode=uniform_intensity_mode,
        )

        # Only store results on rank 0 (MPI-aware)
        if _mpi_rank == 0 and first_dn_signal is not None:
            # From the config objects, so defaults are recorded too.
            parameters = {}
            parameters.update(_extract_config_params(SIM, "simulation"))
            parameters.update(_extract_config_params(DET, "detector"))
            if instrument == "SWC":
                parameters.update(_extract_config_params(filter_obj, "filter"))
            parameters.update(_extract_config_params(TEL, "telescope"))
            parameters["offchip_bin_slit"] = offchip_bin_slit
            if raster_mode:
                parameters["raster.repeat"] = raster_repeat

            param_key = _params_to_key(parameters)
            noise_free[rebin_cache_key]["combinations"].append(param_key)

            all_results[param_key] = {
                "parameters": parameters,
                "config_objects": {
                    "detector": DET,
                    "telescope": TEL,
                    "simulation": SIM,
                },
                "first_dn_signal_data": first_dn_signal.data,
                "first_dn_signal_unit": first_dn_signal.unit,
                "first_photon_signal_data": first_photon_signal.data,
                "first_photon_signal_unit": first_photon_signal.unit,
                "first_signal_wcs": first_dn_signal.wcs,
                "dn_fit_stats": dn_fit_stats,
                "photon_fit_stats": photon_fit_stats,
                "ground_truth": ground_truth,
            }

            del first_dn_signal, first_photon_signal, dn_fit_stats, photon_fit_stats

    # Package results (rank 0 only in MPI mode)
    if _mpi_rank == 0:
        results = {
            "all_combinations": all_results,
            # All sweep dimensions and their value lists
            "sweep_dimensions": sweep_dims,
            # All fixed (non-swept) parameter values
            "fixed_params": {
                **{f"simulation.{k}": v for k, v in sim_fixed.items()},
                **{f"detector.{k}": v for k, v in det_fixed.items()},
                **{f"telescope.{k}": v for k, v in tel_fixed.items()},
                **(
                    {f"filter.{k}": v for k, v in fil_fixed.items()}
                    if instrument == "SWC"
                    else {}
                ),
                "offchip_bin_slit": offchip_bin_slits[0] if len(offchip_bin_slits) == 1 else None,
                **({"raster.repeat": 0} if raster_mode and raster_plan.repeats == 1 else {}),
            },
            "fit_config": fit_config,
            "fit_signals": fit_signals,
            # Whether the fits were weighted: DN by each pixel's uncertainty,
            # photons by their Poisson likelihood. Results without this key
            # were unweighted.
            "fit_weighted": weighted_fits,
        }

        # Save
        git_commit_id = get_git_commit_id()
        software_version = _get_software_version()

        output_file = results_path

        print(f"\nSaving results to {output_file}")
        cube_reb_dict, raster_cubes, cube_reb_combinations = _noise_free_cubes(
            noise_free.values(), dim_names)
        save_data = {
            "results": results,
            "config": config,
            "instrument": instrument,
            "cube_sim": cube_sim,
            "cube_reb_dict": cube_reb_dict,
            # The keys of the combinations whose truth is fitted to each cube.
            "cube_reb_combinations": cube_reb_combinations,
            "git_commit_id": git_commit_id,
            "software_version": software_version,
        }
        if raster_mode:
            # How the series was observed, and the cube each combination saw;
            # cube_sim is the last combination's.
            save_data["raster"] = {
                "plan": raster_plan,
                "settings": synthesis_settings,
                "series": [str(p) for p in series.paths],
                "times": series.times,
                "hdf5_dbase_root": raster.goft_dbase_root if atmosphere_series_mode else None,
                "cubes": raster_cubes,
            }

        output_file = save_results(output_file, save_data)

        print(f"Saved results to {output_file} ({os.path.getsize(output_file) / 1e6:.1f} MB)")
        _move_aside_an_older_pickle(output_file)
        print(f"Software version: {software_version}  |  Git commit: {git_commit_id}")
        print(f"Instrument response simulation complete! Total combinations: {total_combinations}")
    return results_path


if __name__ == "__main__":
    main()
