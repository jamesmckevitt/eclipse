"""
Settings for the instruments, detectors and simulation.
"""

from __future__ import annotations
import dataclasses
import functools
import os
import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar, List
import numpy as np
import astropy.units as u
import scipy.interpolate
import scipy.special
from . import eis_calibration
from .utils import _warn_outside, angle_to_distance
from importlib.resources import files


# ------------------------------------------------------------------
#  Detector materials and shared properties
# ------------------------------------------------------------------

# Properties of each detector material, the defaults for a detector's
# `fano_factor`, `pair_energy_300k` and `pair_energy_slope`. In silicon the
# pair energy is 3.66 eV at room temperature, taken as 300 K, for photons of 50 to
# 1500 eV (Scholze et al. 1998), and rises by 0.0131 per cent per kelvin of
# cooling (Lowe and Sareen 2007), about 0.00048 eV per kelvin.
DETECTOR_MATERIALS = {
    "silicon": {
        "fano_factor": 0.115,
        "pair_energy_300k": 3.66 * u.eV,
        "pair_energy_slope": -0.00048 * u.eV / u.K,
    }
}

# Wavelength in Angstrom as a polynomial in position along the dispersion, in
# mm from the SW focal plane centre (the middle of the gap), positive toward
# longer wavelength, lowest order first. Fitted to the detector edges, focal
# plane centre, chief ray and dispersion in RSC-2022021C, and to the ray-traced
# line positions in its SW footprint figure. The dispersion runs from 17.0 mA
# per row at the short end to 16.8 at the long end, so a linear scale at the
# nominal 16.9 would misplace a line by up to about seven rows.
DISPERSION_COEFFICIENTS = (198.885944, 1.2516577, -1.361114e-4)

# Row offsets of a line at 140 arcsec from the field centre, linear term then
# quadratic. The optics do not image the slit onto one row, so a line drifts
# along the dispersion from one end of the slit to the other. Measured from
# the ray-traced line positions in the SW footprint figure of RSC-2022021C;
# all eleven lines there agree to a few tenths of a row. Set them as
# `Detector_SWC.slit_image_tilt` to model the drift; by default a line lands
# on one row along the whole slit.
MEASURED_SLIT_IMAGE_TILT = (0.991, 0.605)

# Field angle the offsets are quoted at.
TILT_REFERENCE_ANGLE = 140.0 * u.arcsec

# Widths of the four SW slits, in arcsec, in the order of
# `Telescope_EUVST.fiducial_lengths`.
_SWC_SLIT_WIDTHS = (0.2, 0.4, 0.8, 1.6)


def _material_value(det, name: str):
    """Detector setting `name`, or the material's if it is None or missing."""
    value = getattr(det, name, None)
    material = getattr(det, "material", "silicon")
    return DETECTOR_MATERIALS[material][name] if value is None else value


def _pair_energy(det) -> u.Quantity:
    """Energy to free one electron-hole pair at the detector's CCD temperature."""
    temp_kelvin = det.ccd_temperature.to_value(u.K, equivalencies=u.temperature())
    at_300k = _material_value(det, "pair_energy_300k").to_value(u.eV)
    slope = _material_value(det, "pair_energy_slope").to_value(u.eV / u.K)
    return (at_300k + slope * (temp_kelvin - 300.0)) * u.eV


class _RenamedSetting:
    """Old name of a setting that reads and sets the new one, with a FutureWarning."""

    def __init__(self, old: str, new: str):
        self.old, self.new = old, new

    def warn(self, section: str = "") -> None:
        """Warn that the old name is used, prefixed by `section` such as "detector."."""
        _warn_outside(f"{section}{self.old} is renamed {self.new}; the old name will be "
                      f"removed in a future release.")

    def __get__(self, obj, owner=None):
        self.warn()
        return getattr(owner if obj is None else obj, self.new)

    def __set__(self, obj, value):
        self.warn()
        setattr(obj, self.new, value)


def _old_names_used(cls, given, section: str = "", replacing: bool = False,
                    error=TypeError) -> dict:
    """
    Old names of `cls`'s settings among the keys of `given`, mapped to the new names.

    Each warns with a FutureWarning. Both names of one setting raise `error`,
    unless `replacing`, when the old name's value is used.
    """
    used = {}
    for old, new in cls._OLD_NAMES.items():
        if old in given:
            if new in given and not replacing:
                raise error(f"Give {section}{new} only, not {section}{old} as well.")
            _RenamedSetting(old, new).warn(section)
            used[old] = new
    return used


def _keep_old_names(cls):
    """
    Accept the names in `cls._OLD_NAMES` for the new ones, with a FutureWarning.

    They work as constructor arguments and attributes, and an object pickled
    with an old name reads back with the new one. `dataclasses.replace` with
    an old name also passes the new one at its current value, so there the
    old name's value is used.
    """
    init = cls.__init__

    @functools.wraps(init)
    def __init__(self, *args, **kwargs):
        replacing = sys._getframe(1).f_globals.get("__name__") == "dataclasses"
        for old, new in _old_names_used(cls, kwargs, replacing=replacing).items():
            kwargs.pop(new, None)
            kwargs[new] = kwargs.pop(old)
        init(self, *args, **kwargs)

    def __setstate__(self, state):
        state = dict(state)
        for old, new in cls._OLD_NAMES.items():
            if old in state:
                state.setdefault(new, state.pop(old))
        self.__dict__.update(state)

    cls.__init__ = __init__
    cls.__setstate__ = __setstate__
    for old, new in cls._OLD_NAMES.items():
        setattr(cls, old, _RenamedSetting(old, new))
    return cls


def _check_detector_material(det, section: str) -> None:
    """Check the settings that default to the material's and fill in those left as None."""
    fano = det.fano_factor
    if fano is not None and (isinstance(fano, bool)
                             or not isinstance(fano, (int, float, np.integer, np.floating))
                             or not np.isfinite(fano) or fano < 0):
        raise ValueError(f"{section}.fano_factor must be a number, zero or more, or left out "
                         f"for the material's; got {fano!r}.")
    for name, unit, example in (("pair_energy_300k", u.eV, "3.66 eV"),
                                ("pair_energy_slope", u.eV / u.K, "-0.00048 eV / K")):
        value = getattr(det, name)
        if value is not None and not (isinstance(value, u.Quantity) and value.isscalar
                                      and value.unit.is_equivalent(unit)
                                      and np.isfinite(value.value)):
            raise ValueError(f"{section}.{name} must be in a unit of {unit.physical_type}, such "
                             f"as {example}, or left out for the material's; got {value!r}.")
    energy = _pair_energy(det)
    if not energy.value > 0:
        raise ValueError(f"{section}.pair_energy_300k and pair_energy_slope give {energy} per "
                         f"electron-hole pair at {det.ccd_temperature}; it must be above zero.")
    # Fill in, so a run records the values it used.
    for name in ("fano_factor", "pair_energy_300k", "pair_energy_slope"):
        setattr(det, name, _material_value(det, name))


def _numbers(value, count, section: str, name: str, example: str) -> tuple:
    """
    `value` as a tuple of finite floats.

    `count` tests how many there are. Raises ValueError if it fails or an
    item is not a finite number.
    """
    def number(item):
        if isinstance(item, u.Quantity) and item.unit == u.dimensionless_unscaled:
            item = item.value
        if isinstance(item, bool) or not isinstance(item, (int, float, np.integer, np.floating)):
            raise TypeError
        return float(item)

    try:
        numbers = tuple(number(item) for item in value)
    except TypeError:
        numbers = None
    if numbers is None or not count(len(numbers)) or not np.all(np.isfinite(numbers)):
        raise ValueError(f"{section}.{name} must be {example}; got {value!r}.")
    return numbers


# SW focal plane settings held by both a detector and a focal plane.
_FOCAL_PLANE_SETTINGS = ("dispersion", "wavelength_offset", "lit_band", "slit_image_tilt")


def _same_setting(first, second) -> bool:
    """Whether two values of a focal plane setting are the same, to a part in 1e12."""
    first, second = u.Quantity(first), u.Quantity(second)
    if first.shape != second.shape or not second.unit.is_equivalent(first.unit):
        return False
    return bool(np.allclose(first.value, second.to_value(first.unit), rtol=1e-12, atol=0.0))


def _one_length(value, zero: bool = False):
    """
    `value` as one length, read with `u.Quantity`, or None if it is not one.

    With `zero`, a plain zero is taken as 0 Angstrom, for an offset to a wavelength.
    """
    if isinstance(value, str) and not value.strip():
        return None
    try:
        items = ([] if isinstance(value, (str, u.Quantity))
                 else np.ravel(np.asarray(value, dtype=object)))
        if any(isinstance(item, (bool, np.bool_)) for item in items):
            return None
        value = u.Quantity(value)
    except (TypeError, ValueError):
        return None
    if value.size != 1:
        return None
    value = value.reshape(())
    if zero and value.unit == u.dimensionless_unscaled and value.value == 0:
        value = value.value * u.Angstrom
    if not (value.unit.is_equivalent(u.AA) and np.isfinite(value.value)):
        return None
    return value


def _check_focal_plane(det, section: str = "detector") -> None:
    """Check the SW focal plane settings of a detector or focal plane; store lists as tuples."""
    offset = _one_length(det.wavelength_offset, zero=True)
    if offset is None:
        raise ValueError(f"{section}.wavelength_offset must be one wavelength, such as "
                         f"0.1 Angstrom; got {det.wavelength_offset!r}.")
    det.wavelength_offset = offset
    det.dispersion = _numbers(det.dispersion, lambda n: n >= 2, section, "dispersion",
                              "two or more coefficients, lowest order first, such as "
                              "[198.9, 1.25]")
    det.slit_image_tilt = _numbers(det.slit_image_tilt, lambda n: n == 2, section,
                                   "slit_image_tilt", "two numbers of rows, such as [0.991, 0.605]")
    band = det.lit_band
    try:
        limits = None if isinstance(band, str) else tuple(_one_length(item) for item in band)
    except TypeError:
        limits = None
    if limits is None or len(limits) != 2 or any(limit is None for limit in limits):
        raise ValueError(f"{section}.lit_band must be two wavelengths, such as [170.0 Angstrom, "
                         f"212.3 Angstrom]; got {band!r}.")
    det.lit_band = tuple(sorted(limits, key=lambda limit: limit.to_value(u.AA)))


def _check_settings(obj, section: str, positive: tuple = (), non_negative: tuple = (),
                    fractions: tuple = (), optional: tuple = ()) -> None:
    """
    Raise ValueError for a setting of `obj` of the wrong kind or out of range.

    A quantity needs a unit of the same kind as its default, as a bare
    number would be read in the code's own unit (a `D_ap` of 0.28 meant in
    metres would give 1e4 times too few photons). A switch must be true or
    false, and a number a number. `positive`, `non_negative` and `fractions`
    name the fields that must be above zero, zero or more, or from 0 to 1.
    `optional` names those that may also be None.
    """
    for f in dataclasses.fields(obj):
        if not f.init:
            continue
        name, value = f"{section}.{f.name.lstrip('_')}", getattr(obj, f.name)
        if value is None and f.name in optional:
            continue
        default = None if f.default is dataclasses.MISSING else f.default
        if isinstance(default, u.Quantity):
            if not isinstance(value, u.Quantity):
                raise ValueError(f"{name} needs a unit, of {default.unit.physical_type}, such as "
                                 f"{default}; got {value!r}.")
            if not value.unit.is_equivalent(default.unit, equivalencies=u.temperature()):
                raise ValueError(f"{name} must be in a unit of {default.unit.physical_type}, "
                                 f"such as {default.unit}; got {value.unit}.")
            if not np.all(np.isfinite(value.value)):
                raise ValueError(f"{name} must be finite, got {value}.")
        elif isinstance(default, bool):
            if not isinstance(value, bool):
                raise ValueError(f"{name} must be true or false, got {value!r}.")
        elif isinstance(default, float):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a number, got {value!r}.")
        magnitude = getattr(value, "value", value)
        if f.name in positive and not np.all(magnitude > 0):
            raise ValueError(f"{name} must be more than zero, got {value}.")
        if f.name in non_negative and not np.all(magnitude >= 0):
            raise ValueError(f"{name} cannot be negative, got {value}.")
        if f.name in fractions and not (0 <= magnitude <= 1):
            raise ValueError(f"{name} is a fraction, from 0 to 1, got {value}.")


def _check_psf_params(tel, section: str = "telescope") -> None:
    """
    Check the PSF settings.

    `psf_type` must be "gaussian", `psf_params` two widths above zero in
    pixels (along the slit, then along the dispersion), and
    `psf_across_slit` None or an angle above zero.
    """
    if not isinstance(tel.psf_type, str) or tel.psf_type.lower() != "gaussian":
        raise ValueError(f"{section}.psf_type must be 'gaussian', the only PSF there is; got "
                         f"{tel.psf_type!r}.")
    value = tel.psf_params
    if (not isinstance(value, (list, tuple)) or len(value) != 2
            or not all(isinstance(q, u.Quantity) and q.unit.is_equivalent(u.pix)
                       and np.isfinite(q.value) and q.value > 0 for q in value)):
        raise ValueError(f"{section}.psf_params must be two FWHMs in pixels, along the slit "
                         f"and along the dispersion, such as [2.66 pix, 2.54 pix]; got {value!r}.")
    across = getattr(tel, "psf_across_slit", None)
    if across is not None and not (isinstance(across, u.Quantity) and across.isscalar
                                   and across.unit.is_equivalent(u.arcsec)
                                   and np.isfinite(across.value) and across.value > 0):
        raise ValueError(f"{section}.psf_across_slit must be a FWHM in an angle above zero, "
                         f"such as 1 arcsec, or left out for none; got {across!r}.")


def _check_fiducials(tel, section: str = "telescope") -> None:
    """
    Check the fiducial centres and lengths.

    `fiducial_centres` must be angles along the slit and `fiducial_lengths`
    one length for each of the four slits. At the longest of those lengths,
    each fiducial must lie inside the slit and clear of the others.
    """
    def angles(value):
        return (isinstance(value, (list, tuple))
                and all(isinstance(q, u.Quantity) and q.isscalar and q.unit.is_equivalent(u.arcsec)
                        and np.isfinite(q.value) for q in value))

    if not angles(tel.fiducial_centres):
        raise ValueError(f"{section}.fiducial_centres must be a list of angles along the slit "
                         f"from its centre, such as [-70 arcsec, 25 arcsec]; got "
                         f"{tel.fiducial_centres!r}.")
    lengths = tel.fiducial_lengths
    if not angles(lengths) or len(lengths) != 4 or not all(q.value > 0 for q in lengths):
        raise ValueError(f"{section}.fiducial_lengths must be four lengths above zero, one for "
                         f"each of the 0.2, 0.4, 0.8 and 1.6 arcsec slits, such as [0.8 arcsec, "
                         f"0.8 arcsec, 0.8 arcsec, 1.6 arcsec]; got {lengths!r}.")
    longest = max(q.to_value(u.arcsec) for q in lengths)
    centres = np.sort([q.to_value(u.arcsec) for q in tel.fiducial_centres])
    half = tel.slit_length.to_value(u.arcsec) / 2
    if centres.size and (centres[0] - longest / 2 <= -half or centres[-1] + longest / 2 >= half):
        raise ValueError(f"{section}.fiducial_centres must keep every fiducial inside the "
                         f"{tel.slit_length} slit; got {tel.fiducial_centres!r}.")
    if np.any(np.diff(centres) <= longest):
        raise ValueError(f"{section}.fiducial_centres must keep the fiducials apart; got "
                         f"{tel.fiducial_centres!r} for fiducials up to {longest} arcsec long.")


def _same_widths(given, widths) -> bool:
    try:
        return len(given) == len(widths) and all(
            u.Quantity(a).unit.is_equivalent(u.pix) and u.Quantity(a).to_value(u.pix) == b.value
            for a, b in zip(given, widths))
    except (TypeError, ValueError):
        return False


def _check_resolution_budget(tel, section: str = "telescope") -> None:
    """Check `resolution_budget` is a known budget and `pointing_jitter` None or an angle."""
    from .resolution_budget import BUDGETS

    if not isinstance(tel.resolution_budget, str) or tel.resolution_budget not in BUDGETS:
        raise ValueError(f"{section}.resolution_budget must be one of {', '.join(BUDGETS)}, "
                         f"got {tel.resolution_budget!r}.")
    jitter = tel.pointing_jitter
    if jitter is not None and not (isinstance(jitter, u.Quantity) and jitter.isscalar
                                   and jitter.unit.is_equivalent(u.arcsec)
                                   and np.isfinite(jitter.value) and jitter.value >= 0):
        raise ValueError(f"{section}.pointing_jitter must be a FWHM in an angle, zero or more, "
                         f"such as 0.2 arcsec, or left out for the budget's; got {jitter!r}.")


def _check_tables(obj, names: tuple, section: str) -> None:
    """
    Check each of `names` is a table path, turning text into a Path.

    Whether the table exists is checked only when it is read, as a results
    file made on another machine rebuilds these with that machine's paths.
    """
    for name in names:
        value = getattr(obj, name)
        if isinstance(value, (str, os.PathLike)):
            value = Path(value).expanduser()
            setattr(obj, name, value)
        if not hasattr(value, "is_file"):
            raise ValueError(f"{section}.{name} must be the path of a table, got {value!r}.")


def _check_quantity(value, unit: u.Unit, name: str, non_negative: bool = False) -> None:
    """Refuse `value` unless it is a finite quantity like `unit`, above zero or at least zero."""
    if not (isinstance(value, u.Quantity) and value.unit.is_equivalent(unit)
            and np.all(np.isfinite(value.value))):
        raise ValueError(f"{name} must be a finite quantity in a unit of "
                         f"{unit.physical_type}, such as {unit}; got {value!r}.")
    if not np.all(value.value >= 0 if non_negative else value.value > 0):
        raise ValueError(f"{name} must be {'zero or more' if non_negative else 'more than zero'}"
                         f", got {value}.")


def _check_optional_fraction(value, name: str, otherwise: str) -> None:
    """Refuse `value` unless it is None or a number from 0 to 1; `otherwise` says what None gives."""
    if value is None:
        return
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number))
            or not 0 <= value <= 1):
        raise ValueError(f"{name} is a fraction, from 0 to 1, or left out for {otherwise}; "
                         f"got {value!r}.")


def _check_detector(det, section: str = "detector") -> None:
    """Checks common to both detectors: kinds, ranges, temperature above 0 K, material."""
    _check_settings(det, section,
                    positive=("gain_e_per_dn", "max_dn", "full_well", "pix_size", "wvl_res",
                              "plate_scale_angle", "filter_distance", "ccd_gap",
                              "row_transfer_time", "pixel_period"),
                    non_negative=("read_noise_rms", "dark_current_293k"),
                    fractions=("qe_euv", "qe_vis"))
    if det.ccd_temperature.to_value(u.K, equivalencies=u.temperature()) <= 0:
        raise ValueError(f"{section}.ccd_temperature must be above absolute zero, got "
                         f"{det.ccd_temperature}; -60 K was perhaps meant as -60 C.")
    if det.material not in DETECTOR_MATERIALS:
        raise ValueError(f"{section}.material must be one of {sorted(DETECTOR_MATERIALS)}, got "
                         f"{det.material!r}.")
    _check_detector_material(det, section)


def calculate_dark_current(temp: u.Quantity, q_d0_293k: u.Quantity, ccd_type: str = "NIMO") -> u.Quantity:
    """
    Dark current at a CCD temperature.

    Temperatures below 198 K are taken as 198 K, from MSSL test results.

    Parameters
    ----------
    temp : u.Quantity
        CCD temperature, e.g. -60 * u.deg_C.
    q_d0_293k : u.Quantity
        Dark current at 293 K in electrons per pixel per second.
    ccd_type : str
        "NIMO" (non-inverted mode) or "AIMO" (advanced inverted mode).

    Returns
    -------
    dark_current : u.Quantity
        Dark current in electrons per pixel per second.

    Raises
    ------
    ValueError
        If the temperature is above 300 K (27 deg C) or `ccd_type` is unknown.
    """
    temp_kelvin = temp.to(u.Kelvin, equivalencies=u.temperature())
    max_temp = 300 * u.K
    min_temp = 198 * u.K
    
    if temp_kelvin > max_temp:
        raise ValueError(f"Cannot calculate dark current at {temp_kelvin}. "
                       f"Maximum temperature is {max_temp}")
    
    # Clamp at 198 K, from MSSL test results.
    if temp_kelvin < min_temp:
        temp_kelvin = min_temp
    
    Q_d0 = q_d0_293k.to_value(u.electron / (u.pixel * u.s))
    T = temp_kelvin.value
    
    if ccd_type.upper() == "NIMO":
        dark_current = Q_d0 * 122 * T**3 * np.exp(-6400/T)
    elif ccd_type.upper() == "AIMO":
        dark_current = Q_d0 * 1.14e6 * T**3 * np.exp(-9080/T)
    else:
        raise ValueError(f"Unknown CCD type: {ccd_type}. Must be 'NIMO' or 'AIMO'.")

    return dark_current * u.electron / (u.pixel * u.s)


# ------------------------------------------------------------------
#  Throughput helpers & AluminiumFilter
# ------------------------------------------------------------------
# Throughput tables already read, by path.
_THROUGHPUT_TABLES: dict = {}


def _starts_with_a_number(text: str) -> bool:
    try:
        float(text.split()[0])
    except ValueError:
        return False
    return True


def _load_throughput_table(path) -> tuple[u.Quantity, np.ndarray]:
    """
    Wavelength (nm) and throughput arrays from a two-column text table.

    Comment lines are skipped. Each table is read once and cached, as
    rereading the tables at every wavelength of a spectrum would take
    minutes. A file is cached by its absolute path, modification time and
    size, so a table edited in place is read again, and a relative path is
    the file it names from the current directory. The cached arrays are
    read-only.
    """
    if isinstance(path, (str, os.PathLike)):
        source = Path(path).resolve()
        stat = source.stat()
        key, stamp = str(source), (stat.st_mtime_ns, stat.st_size)
    else:
        # A packaged table may be a resource in an archive, which has
        # `read_text` but is not a file to look up.
        source, key, stamp = path, str(path), None
    held = _THROUGHPUT_TABLES.get(key)
    if held is None or held[0] != stamp:
        content = source.read_text()
        # The header is every line before the data, not a fixed count. A line
        # that is not two numbers once the data has begun is an error.
        data = []
        for number, line in enumerate(content.splitlines(), start=1):
            text = line.strip()
            if not text or text.startswith('#'):
                continue
            # A data line is all numbers, the first two wavelength and
            # throughput.
            try:
                row = [float(x) for x in text.split()]
            except ValueError:
                row = []
            if len(row) >= 2:
                # Refuse a throughput in per cent, or a NaN.
                wavelength, throughput = row[:2]
                if not (np.isfinite(wavelength) and wavelength > 0
                        and np.isfinite(throughput) and 0 <= throughput <= 1):
                    raise ValueError(f"{path}, line {number}: {text!r} needs a wavelength "
                                     f"above zero, in nm, and a throughput from 0 to 1.")
                data.append([wavelength, throughput])
            elif data:
                raise ValueError(f"{path}, line {number}: {text!r} is not a wavelength and a "
                                 f"throughput, and the table's data had begun.")
            elif _starts_with_a_number(text):
                # A header line starting with a number may be a first data
                # line with a slip in it.
                warnings.warn(f"{path}, line {number}: {text!r} is taken as a header, but it "
                              f"begins with a number. If it is a line of data, it has a slip "
                              f"in it; if it is a header, a # in front of it says so.",
                              stacklevel=2)
        if not data:
            raise ValueError(f"{path} has no lines of a wavelength and a throughput.")
        if len(data) < 2:
            raise ValueError(f"{path} has one line of a wavelength and a throughput, and "
                             f"needs two or more to interpolate between.")
        arr = np.array(data)
        wl = arr[:, 0] * u.nm
        tr = arr[:, 1]
        wl.flags.writeable = False
        tr.flags.writeable = False
        held = (stamp, (wl, tr))
        _THROUGHPUT_TABLES[key] = held
    return held[1]


def _interp_tr(wavelength_nm, wl_tab: np.ndarray, tr_tab: np.ndarray) -> float | np.ndarray:
    """Linear interpolation: a float for one wavelength, an array for several."""
    f = scipy.interpolate.interp1d(wl_tab, tr_tab, bounds_error=False, fill_value=np.nan)
    # Snap to the table's ends, as a change of unit can put an end a part in
    # 1e16 beyond it (214 Angstrom becomes 21.400000000000002 nm).
    wavelength_nm = np.asarray(wavelength_nm, dtype=float)
    ends = np.asarray(wl_tab.value if hasattr(wl_tab, "value") else wl_tab, dtype=float)
    for end in (ends[0], ends[-1]):
        wavelength_nm = np.where(np.isclose(wavelength_nm, end, rtol=1e-12, atol=0.0),
                                 end, wavelength_nm)
    out = f(wavelength_nm)
    return float(out) if np.ndim(out) == 0 else out


def _table_value(table, wavelength: u.Quantity) -> float | np.ndarray:
    """Value of the throughput `table` at `wavelength`, NaN outside its wavelengths."""
    wavelength_nm = wavelength.to_value(u.nm)
    wl_tab, values = _load_throughput_table(table)
    return _interp_tr(wavelength_nm, wl_tab, values)


def check_pinhole_lists(sizes: list, positions: list, spectral: list,
                        wavelengths: list = ()) -> tuple[list, list]:
    """
    Check the paired pinhole lists and return the positions as floats.

    Used for both configuration files and a directly built `Simulation`.
    Warns with a FutureWarning if `spectral` is given.

    Parameters
    ----------
    sizes, positions : list
        Pinhole diameters and positions along the slit, one per pinhole.
    spectral : list
        Positions along the spectral axis, one per pinhole, as fractions of
        the observed line's own window, or empty.
    wavelengths : list, optional
        Wavelength at each pinhole, one per pinhole, or empty. It cannot be
        given with `spectral`. With neither, every pinhole is at the middle
        of the spectral window. Default empty.

    Returns
    -------
    tuple of list
        `(positions, spectral)` as floats.
    """
    # Checked even with no sizes, as positions alone would give no pinholes.
    if len(sizes) != len(positions):
        raise ValueError(
            f"pinhole_sizes and pinhole_positions are a paired list, one entry "
            f"per pinhole, so they must have the same length. Got "
            f"{len(sizes)} size(s) and {len(positions)} position(s)."
        )
    if len(spectral) and len(wavelengths):
        raise ValueError(
            "pinhole_positions_spectral and pinhole_wavelengths both place the pinholes "
            "along the spectral axis, so give only one of them. pinhole_wavelengths places "
            "each pinhole by its wavelength, the same for every line observed."
        )
    if spectral and len(spectral) != len(sizes):
        raise ValueError(
            f"pinhole_positions_spectral, when given, must have the same "
            f"length as pinhole_sizes. Got {len(spectral)} spectral "
            f"position(s) and {len(sizes)} size(s)."
        )
    if len(wavelengths) and len(wavelengths) != len(sizes):
        raise ValueError(
            f"pinhole_wavelengths, when given, must have the same length as "
            f"pinhole_sizes. Got {len(wavelengths)} wavelength(s) and {len(sizes)} size(s)."
        )
    for idx, wavelength in enumerate(wavelengths):
        if not (isinstance(wavelength, u.Quantity) and wavelength.isscalar
                and wavelength.unit.is_equivalent(u.AA)
                and np.isfinite(wavelength.value) and wavelength.value > 0):
            raise ValueError(f"pinhole_wavelengths[{idx}] must be a wavelength, such as "
                             f"195.119 Angstrom; got {wavelength!r}.")
    checked = (_fractions(positions, "pinhole_positions"),
               _fractions(spectral, "pinhole_positions_spectral"))
    if spectral:
        from .deprecated import _warn
        _warn("pinhole_positions_spectral",
              "it is a fraction of the observed line's own spectral window, not of the "
              "detector, so it puts a pinhole at the same place next to every line. Give "
              "pinhole_wavelengths instead, the wavelength at each pinhole.")
    return checked


def _fractions(values: list, name: str) -> list:
    """`values` as floats, refusing any outside [0, 1].

    Both position lists are fractions, of the slit or of the spectral
    window, and a value outside would put the pinhole off it without a
    warning. Converting also stops a quoted YAML value such as '0.3'
    reaching the diffraction code as a string.
    """
    out = []
    for idx, value in enumerate(values):
        try:
            as_float = float(value)
        except (TypeError, ValueError):
            raise ValueError(
                f"{name}[{idx}] is {value!r}. Positions are a plain fraction, "
                f"so they carry no units."
            ) from None
        if not 0.0 <= as_float <= 1.0:
            raise ValueError(
                f"{name}[{idx}] is {as_float}. Positions are a fraction of the "
                f"way across and must lie in [0, 1]."
            )
        out.append(as_float)
    return out


# Each instrument setting's field metadata gives the `source` of its
# default, and for a quantity the `unit` to show it in.
# tools/update_instrument_sources.py writes them to docs/reference/instrument-sources.md.
# These sources are shared.
_FILTER_THICKNESS_SOURCE = ("Not recorded. SOLC-EUVST-MSSL-RP-0007 v1.2, Table 6-2, gives a "
                            "1500 Angstrom aluminium foil")
_HENKE = "Henke filter transmission calculator (henke.lbl.gov)"
_SENSITIVITY_BUDGET = "RSC-2022035A, Sensitivity Budget (13 Dec 2024)"
_SLIT_REQUIREMENTS = ("EUVST-CNR-REQ-001 v4.72, R-SA-GEO-30, 3.80 mm; TASI-SCE-SSS-0001 issue 1, "
                      "R-SA-SYS-REQ-1160, gives 4.07 mm")
_FIDUCIALS = ("TASI-SCE-SSS-0001 issue 1, R-SA-SYS-REQ-1170; EUVST-CNR-REQ-001 v4.72, "
              "R-SA-GEO-40; direction from RSC-2022020A, RSC-2022021C, RSC-2023006A and "
              "NAOJ-TI-21015d")
_SW_CCD_SPEC = "SOLC-EUVST-MSSL-SP-0001 v1.4"
_SW_QE_SOURCE = ("Not recorded. SOLC-EUVST-MSSL-RP-0007 v1.2, Table 6-1, expects an EUV QE of "
                 "0.75; SOLC-EUVST-MSSL-SP-0001 v1.4 CCD-4.5.3 requires more than 0.71")
_SCAN_SOURCE = ("SOLC-EUVST-MSSL-RS-0002 v2.0 for the range. The read-out times of "
                "SOLC-EUVST-MSSL-RP-0007 v1.2, Table 5-11, follow from 50 prescan and 16 "
                "overscan")
_CTE_SOURCE = ("Not recorded. SOLC-EUVST-MSSL-SP-0001 v1.4 CCD-4.5.1 requires more than "
               "0.999993; SOLC-EUVST-MSSL-RP-0007 v1.2, Table 6-1, gives 0.99999 as typical")
_PAIR_ENERGY_SOURCE = ("Scholze et al. (1998), J. Appl. Phys. 84, 2926, for photons of 50 to "
                       "1500 eV; slope of -0.0131 per cent per K from Lowe and Sareen (2007), "
                       "Nucl. Instrum. Methods A 576, 367")
_NOT_RECORDED = "Not recorded"
_LW_SPEC = "SSD-SPC-ET004, Table 2"
_LW_BUDGET = "RSC-2022035, Sensitivity Budget (29 May 2026), current best estimate"
_NRL_MODEL = "NRL's IAPS noise model"


@dataclass
class AluminiumFilter:
    """
    EUVST-SW filter: aluminium, aluminium oxide and carbon layers on a mesh.

    Each layer's transmission is the tabulated one raised to the power of
    the layer's thickness over `table_thickness`.

    Parameters
    ----------
    al_thickness, oxide_thickness, c_thickness : u.Quantity
        Thickness of each layer. Default 1485, 95 and 0 angstrom.
    mesh_throughput : float
        Fraction of light the supporting mesh lets through. Default 0.8.
    al_table, oxide_table, c_table : path
        Transmission table for each layer, two columns: wavelength in nm and
        transmission. Default the packaged tables.
    table_thickness : u.Quantity
        Thickness the tables are for. Default 1000 angstrom.
    visible_decade_thickness : u.Quantity
        Thickness of aluminium that cuts visible light by a factor of 10.
        Default 170 angstrom. Keyword only.
    """
    al_thickness: u.Quantity = field(
        default=1485 * u.angstrom,
        metadata={"source": _FILTER_THICKNESS_SOURCE, "unit": "Angstrom"})
    oxide_thickness: u.Quantity = field(
        default=95 * u.angstrom,
        metadata={"source": _FILTER_THICKNESS_SOURCE, "unit": "Angstrom"})
    c_thickness: u.Quantity = field(
        default=0 * u.angstrom,
        metadata={"source": _FILTER_THICKNESS_SOURCE, "unit": "Angstrom"})
    mesh_throughput: float = field(
        default=0.8,
        metadata={"source": "SOLC-EUVST-MSSL-RP-0007 v1.2, Table 6-2: 80% transmission, to be "
                            "confirmed. Its effective area in Sec. 7.1.3 uses 0.81"})
    al_table: Path = field(default_factory=lambda: files('eclipse') / 'data' / 'throughput' / 'throughput_aluminium_1000_angstrom.dat',
                           metadata={"source": _HENKE})
    oxide_table: Path = field(default_factory=lambda: files('eclipse') / 'data' / 'throughput' / 'throughput_aluminium_oxide_1000_angstrom.dat',
                              metadata={"source": _HENKE})
    c_table: Path = field(default_factory=lambda: files('eclipse') / 'data' / 'throughput' / 'throughput_carbon_1000_angstrom.dat',
                          metadata={"source": _HENKE})
    table_thickness: u.Quantity = field(default=1000 * u.angstrom,
                                        metadata={"source": _HENKE, "unit": "Angstrom"})
    visible_decade_thickness: u.Quantity = field(
        default=170.0 * u.angstrom, kw_only=True,
        metadata={"source": _NOT_RECORDED, "unit": "Angstrom"})

    def __post_init__(self):
        _check_settings(self, "filter", positive=("table_thickness", "visible_decade_thickness"),
                        non_negative=("al_thickness", "oxide_thickness", "c_thickness"),
                        fractions=("mesh_throughput",))
        _check_tables(self, ("al_table", "oxide_table", "c_table"), "filter")

    def total_throughput(self, wl0: u.Quantity) -> u.Quantity:
        """
        EUV transmission of the filter, including the mesh.

        Parameters
        ----------
        wl0 : u.Quantity
            Wavelength, or an array of them.

        Returns
        -------
        u.Quantity
            Dimensionless transmission, one value or one per wavelength. NaN
            outside the tables' wavelengths.
        """
        wl_nm = wl0.to_value(u.nm)
        wl_al, tr_al = _load_throughput_table(self.al_table)
        wl_ox, tr_ox = _load_throughput_table(self.oxide_table)
        wl_c,  tr_c  = _load_throughput_table(self.c_table)
        t_al = _interp_tr(wl_nm, wl_al, tr_al) ** (self.al_thickness.cgs / self.table_thickness.cgs)
        t_ox = _interp_tr(wl_nm, wl_ox, tr_ox) ** (self.oxide_thickness.cgs / self.table_thickness.cgs)
        t_c  = _interp_tr(wl_nm, wl_c,  tr_c)  ** (self.c_thickness.cgs / self.table_thickness.cgs)
        return t_al * t_ox * t_c * self.mesh_throughput

    def visible_light_throughput(self) -> float:
        """
        Visible-light transmission of the filter, including the mesh.

        It falls by a factor of 10 per `visible_decade_thickness` of
        aluminium.
        """
        thickness_aa = self.al_thickness.to(u.angstrom).value
        layers = thickness_aa / self.visible_decade_thickness.to_value(u.angstrom)
        return 10.0 ** (-layers) * self.mesh_throughput


# -----------------------------------------------------------------------------
# Configuration objects
# -----------------------------------------------------------------------------
@_keep_old_names
@dataclass
class Detector_SWC:
    """
    EUVST-SW detector.

    The dark current is computed from the CCD temperature when the detector
    is made, and stored as `dark_current`.

    Parameters
    ----------
    ccd_temperature : u.Quantity
        CCD temperature. Default -60 Celsius.
    qe_vis, qe_euv : float
        Quantum efficiency for visible stray light and for EUV. Default 1.0
        and 0.76.
    read_noise_rms : u.Quantity
        Read noise. Default 10 electron per pixel.
    dark_current_293k : u.Quantity
        Dark current at 293 K, scaled to `ccd_temperature` by the
        non-inverted mode law of :func:`calculate_dark_current`. Default
        20000 electron per pixel per second. The old name
        `_dark_current_293k` still works, with a FutureWarning.
    gain_e_per_dn : u.Quantity
        Electrons per DN. Default 2.78.
    max_dn : u.Quantity
        Digitiser maximum, where DN are clipped. Default 65535 DN per pixel.
    full_well : u.Quantity
        CCD full well, for comparison only: nothing is clipped at it.
        Default 150000 electron per pixel. Keyword only.
    pix_size : u.Quantity
        Pixel size. Default 13.5 um.
    wvl_res : u.Quantity
        Wavelength step from one pixel to the next. Default 16.9 mA.
    plate_scale_angle : u.Quantity
        Angle on the sky of one pixel along the slit. Default 0.159 arcsec.
    material : str
        Detector material. Only `"silicon"` is modelled.
    filter_distance : u.Quantity
        Distance from the filter to the detector, for pinhole diffraction.
        Default 250 mm.
    shutter : bool
        Whether frames are taken with the mechanical shutter, which keeps the
        CCDs dark while a frame is cleared and read. Default True. An
        instrument run refuses False; the read-out model,
        :mod:`eclipse.readout`, takes either. Keyword only, as are the
        settings below for the SW camera's CCDs and read-out.
    n_rows, n_columns : int
        Pixels of each CCD along the dispersion and along the slit. Default
        2048 by 2048 (SOLC-EUVST-MSSL-SP-0001 v1.4).
    ccd_gap : u.Quantity
        Gap between the two CCDs' imaging areas, along the dispersion.
        Default 1 mm.
    row_transfer_time : u.Quantity
        Time to move every row one step towards the serial register.
        Default 15 us, as in the SWC modes table and the read-out times of
        SOLC-EUVST-MSSL-RP-0007 v1.2 Table 5-11. Can be changed in flight.
    pixel_period : u.Quantity
        Time to move one pixel along the serial register and digitise it.
        Default 500 ns (SOLC-EUVST-MSSL-RS-0002 v2.0).
    serial_prescan, serial_overscan : int
        Samples each output digitises before and after the image pixels of
        each row. Default 50 and 20. Each can be set in flight, from 0 to
        200.
    parallel_overscan_rows : int
        Rows clocked and read after the last image row. Default 20.
    cte_parallel, cte_serial : float
        Charge transfer efficiency along the columns and along the serial
        register: the fraction of a packet's charge moved by one transfer,
        the rest being left to the next packet. Default 1, a perfect
        transfer. SOLC-EUVST-MSSL-SP-0001 v1.4 CCD-4.5.1 requires more than
        0.999993 at -60 Celsius at the start of the mission;
        SOLC-EUVST-MSSL-RP-0007 v1.2 Table 6-1 gives 0.99999 as typical for
        both.
    fano_factor : float or None
        Fano factor, which sets the spread in electrons per photon. Default
        None, for the material's in :data:`DETECTOR_MATERIALS` (0.115 for
        silicon).
    pair_energy_300k, pair_energy_slope : u.Quantity or None
        Energy to free one electron-hole pair at 300 K, and its change per
        kelvin, which set the electrons each photon frees. Default None, for
        the material's in :data:`DETECTOR_MATERIALS` (3.66 eV and -0.00048 eV
        per kelvin for silicon).
    dispersion : tuple of float
        Wavelength in Angstrom against position along the dispersion in mm
        from the focal plane centre: polynomial coefficients, lowest order
        first. Default :data:`DISPERSION_COEFFICIENTS`.
    wavelength_offset : u.Quantity
        Added to every row's wavelength, for a wavelength calibration of the
        camera as built or in flight. Default 0 Angstrom.
    lit_band : tuple of u.Quantity
        Wavelengths between which light reaches the CCDs; outside them a
        baffle blocks the beam. Default 170.0 and 212.3 Angstrom.
    slit_image_tilt : tuple of float
        Drift of a line along the dispersion, in rows, between the field
        centre and 140 arcsec from it: a linear and a quadratic term.
        Default (0, 0), a line on one row along the whole slit.
        :data:`MEASURED_SLIT_IMAGE_TILT` is measured from the ray-traced
        spots in the SW footprint figure of RSC-2022021C.

    Notes
    -----
    `dispersion`, `wavelength_offset`, `lit_band` and `slit_image_tilt`
    describe the SW focal plane, modelled by
    :class:`eclipse.readout.FocalPlane_SWC`. An instrument run takes its
    wavelengths from `wvl_res`. It uses the focal plane only to find the row
    of each wavelength, for the dark current, and, with
    `Simulation.focal_plane_dispersion`, the width of its pixels. It refuses
    values other than the defaults, which would disagree with its
    wavelengths.
    """
    _OLD_NAMES = {"_dark_current_293k": "dark_current_293k"}

    ccd_temperature: u.Quantity = field(
        default=-60 * u.deg_C,
        metadata={"source": "Not recorded. SOLC-EUVST-MSSL-RP-0007 v1.2, Sec. 5.5.2.1, gives a "
                            "goal of -50 to -60 Celsius", "unit": "Celsius"})
    qe_vis: float = field(default=1.0, metadata={"source": _SW_QE_SOURCE})
    qe_euv: float = field(default=0.76, metadata={"source": _SW_QE_SOURCE})
    read_noise_rms: u.Quantity = field(
        default=10.0 * u.electron / u.pixel,
        metadata={"source": "Not recorded. SOLC-EUVST-MSSL-SP-0001 v1.4 CCD-4.7.1 requires 6 "
                            "electrons rms; SOLC-EUVST-MSSL-RP-0007 v1.2, Table 6-1, predicts "
                            "11.0 electrons at most", "unit": "electrons"})
    dark_current: u.Quantity = field(init=False)
    dark_current_293k: u.Quantity = field(
        default=20000.0 * u.electron / (u.pixel * u.s),
        metadata={"source": "SOLC-EUVST-MSSL-SP-0001 v1.4 CCD-4.7.3 (requirement)",
                  "unit": "electrons per pixel per second"})
    gain_e_per_dn: u.Quantity = field(
        default=2.78 * u.electron / u.DN,
        metadata={"source": "MSSL engineering model test results; SOLC-EUVST-MSSL-RP-0012 v2.0, "
                            "Table 5-5, gives the same design value",
                  "unit": "electrons per DN"})
    max_dn: u.Quantity = field(
        default=65535 * u.DN / u.pixel,
        metadata={"source": "SOLC-EUVST-MSSL-RP-0012 v2.0, Table 5-5: a 16-bit converter",
                  "unit": "DN"})
    # Peak charge storage of the CCD42-40 in non-inverted mode, where
    # resolution begins to degrade: 150 ke- typical, 80 ke- minimum (Teledyne
    # e2v CCD42-40 BSI datasheet, 1B300000-A1A version 1, January 2024). It is
    # below the 182 ke- the FEE accepts, so a pixel fills before the digitiser
    # does. Nothing is clipped at it. Keyword only, so later fields keep their
    # places in the constructor.
    full_well: u.Quantity = field(
        default=150000 * u.electron / u.pixel, kw_only=True,
        metadata={"source": "Teledyne e2v CCD42-40 BSI datasheet, 1B300000-A1A version 1 "
                            "(January 2024); SOLC-EUVST-MSSL-SP-0001 v1.4 CCD-4.6.1 requires "
                            "more than 100000, typically 150000. SOLC-EUVST-MSSL-RP-0007 v1.2, "
                            "Table 6-1, gives 75000 typical for the image area",
                  "unit": "electrons"})
    pix_size: u.Quantity = field(default=(13.5 * u.um).cgs / u.pixel,
                                 metadata={"source": _SW_CCD_SPEC, "unit": "micron"})
    wvl_res: u.Quantity = field(
        default=(16.9 * u.mAA).cgs / u.pixel,
        metadata={"source": "RSC-2022021C: 1.253 mA per micron at the chief ray",
                  "unit": "mA per pixel"})
    plate_scale_angle: u.Quantity = field(
        default=0.159 * u.arcsec / u.pixel,
        metadata={"source": "RSC-2022021C: 0.0118 arcsec per micron", "unit": "arcsec per pixel"})
    material: str = "silicon"
    filter_distance: u.Quantity = field(default=250 * u.mm,
                                        metadata={"source": _NOT_RECORDED, "unit": "mm"})
    # CCD and read-out settings, modelled by eclipse.readout. An instrument
    # run uses only their timing, for the dark current during the clear and
    # read-out.
    shutter: bool = field(
        default=True, kw_only=True,
        metadata={"source": "SOLC-EUVST-MSSL-RP-0007 v1.2, Sec. 6.1.2: the SW CCD uses a "
                            "mechanical shutter"})
    n_rows: int = field(default=2048, kw_only=True, metadata={"source": _SW_CCD_SPEC})
    n_columns: int = field(default=2048, kw_only=True, metadata={"source": _SW_CCD_SPEC})
    ccd_gap: u.Quantity = field(
        default=1.0 * u.mm, kw_only=True,
        metadata={"source": "SOLC-EUVST-MSSL-RP-0007 v1.2, Sec. 7.1; RSC-2022021C", "unit": "mm"})
    row_transfer_time: u.Quantity = field(
        default=15.0 * u.us, kw_only=True,
        metadata={"source": "SWC modes table; it gives the read-out times of "
                            "SOLC-EUVST-MSSL-RP-0007 v1.2, Table 5-11", "unit": "us"})
    pixel_period: u.Quantity = field(
        default=500.0 * u.ns, kw_only=True,
        metadata={"source": "SOLC-EUVST-MSSL-RS-0002 v2.0", "unit": "ns"})
    serial_prescan: int = field(
        default=50, kw_only=True,
        metadata={"source": _SCAN_SOURCE})
    serial_overscan: int = field(
        default=20, kw_only=True,
        metadata={"source": _SCAN_SOURCE})
    parallel_overscan_rows: int = field(default=20, kw_only=True,
                                        metadata={"source": _NOT_RECORDED})
    cte_parallel: float = field(default=1.0, kw_only=True,
                                metadata={"source": _CTE_SOURCE})
    cte_serial: float = field(default=1.0, kw_only=True,
                              metadata={"source": _CTE_SOURCE})
    # Properties of the material, None for those in DETECTOR_MATERIALS.
    fano_factor: float | None = field(
        default=None, kw_only=True,
        metadata={"source": _NOT_RECORDED})
    pair_energy_300k: u.Quantity | None = field(
        default=None, kw_only=True,
        metadata={"source": _PAIR_ENERGY_SOURCE, "unit": "eV"})
    pair_energy_slope: u.Quantity | None = field(
        default=None, kw_only=True,
        metadata={"source": _PAIR_ENERGY_SOURCE, "unit": "eV per K"})
    # SW focal plane, modelled by eclipse.readout.
    dispersion: tuple = field(
        default=DISPERSION_COEFFICIENTS, kw_only=True,
        metadata={"source": "Fitted to RSC-2022021C: the detector edges, the focal plane "
                            "centre, the chief ray and the ray-traced line positions"})
    wavelength_offset: u.Quantity = field(
        default=0.0 * u.Angstrom, kw_only=True,
        metadata={"source": "SOLC-EUVST-MSSL-RP-0007 v1.2, page 45", "unit": "Angstrom"})
    lit_band: tuple = field(
        default=(170.0 * u.Angstrom, 212.3 * u.Angstrom), kw_only=True,
        metadata={"source": "The required range, RSC-2022021C REQ-103 and "
                            "SOLC-EUVST-MSSL-RP-0007 v1.2, Table 7-2. No document gives the "
                            "baffle's edges, so where the band stops to within a row or two is "
                            "a modelling choice", "unit": "Angstrom"})
    slit_image_tilt: tuple = field(
        default=(0.0, 0.0), kw_only=True,
        metadata={"source": "No document gives it. Measured from the ray-traced spots in the SW "
                            "footprint figure of RSC-2022021C, where a row is about a quarter "
                            "of a pixel of the figure"})

    def __post_init__(self):
        _check_detector(self)
        _check_focal_plane(self)
        for name in ("cte_parallel", "cte_serial"):
            value = getattr(self, name)
            if (isinstance(value, bool) or not isinstance(value, (int, float, np.floating))
                    or not 0 < value <= 1):
                raise ValueError(f"detector.{name} is the fraction of a packet's charge one "
                                 f"transfer moves, above 0 and at most 1, got {value!r}.")
        # Scan limits are the FEE's settable range (SOLC-EUVST-MSSL-RS-0002 v2.0).
        for name, least, most in (("n_rows", 1, None), ("n_columns", 1, None),
                                  ("serial_prescan", 0, 200), ("serial_overscan", 0, 200),
                                  ("parallel_overscan_rows", 0, None)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < least:
                raise ValueError(f"detector.{name} must be a whole number, {least} or more, "
                                 f"got {value!r}.")
            if most is not None and value > most:
                raise ValueError(f"detector.{name} can be set between {least} and {most}, "
                                 f"got {value}.")
        self.dark_current = self.calculate_dark_current(self.ccd_temperature,
                                                        self.dark_current_293k)

    @property
    def si_fano(self) -> float:
        """Fano factor: `fano_factor`, or the material's."""
        return _material_value(self, "fano_factor")

    @property
    def pair_energy(self) -> u.Quantity:
        """Energy to free one electron-hole pair at `ccd_temperature`."""
        return _pair_energy(self)

    @staticmethod
    def calculate_dark_current(temp: u.Quantity,
                               dark_current_293k: u.Quantity | None = None) -> u.Quantity:
        """
        Dark current of the EUVST-SW CCD at a given temperature.

        Parameters
        ----------
        temp : u.Quantity
            CCD temperature. Below 198 K the dark current at 198 K is used;
            above 300 K the temperature is refused.
        dark_current_293k : u.Quantity, optional
            Dark current at 293 K. Default 20000 electron per pixel per
            second.

        Returns
        -------
        u.Quantity
            Dark current in electron per pixel per second.
        """
        rate = Detector_SWC.dark_current_293k if dark_current_293k is None else dark_current_293k
        return calculate_dark_current(temp, rate, ccd_type="NIMO")

    @property
    def plate_scale_length(self) -> u.Quantity:
        """Length on the Sun, seen from 1 AU, of one pixel along the slit."""
        return angle_to_distance(self.plate_scale_angle * 1*u.pix) / u.pixel


@_keep_old_names
@dataclass
class Detector_EIS:
    """
    Hinode/EIS detector.

    The pixel, noise and gain settings of `Detector_SWC`, with EIS values:
    quantum efficiency 0.64 for EUV and 0.65 for visible light, read noise 5
    electron per pixel, 6.3 electron per DN, 22.3 mA per pixel and 1 arcsec
    per pixel along the slit. `dark_current_293k` is 250 electron per pixel
    per second, scaled by the advanced inverted mode law of
    :func:`calculate_dark_current`. `fano_factor`, `pair_energy_300k` and
    `pair_energy_slope` are as for `Detector_SWC`. There are no full-well,
    filter, shutter, focal plane or CCD read-out settings.
    """
    _OLD_NAMES = {"_dark_current_293k": "dark_current_293k"}

    ccd_temperature: u.Quantity = field(default=-60 * u.deg_C,
                                        metadata={"source": _NOT_RECORDED, "unit": "Celsius"})
    qe_euv: float = field(default=0.64, metadata={"source": "EIS Software Note 2"})
    qe_vis: float = field(default=0.65, metadata={"source": "MSSL engineering test report"})
    read_noise_rms: u.Quantity = field(default=5.0 * u.electron / u.pixel,
                                       metadata={"source": _NOT_RECORDED, "unit": "electrons"})
    dark_current: u.Quantity = field(init=False)
    dark_current_293k: u.Quantity = field(
        default=250.0 * u.electron / (u.pixel * u.s),
        metadata={"source": _NOT_RECORDED, "unit": "electrons per pixel per second"})
    gain_e_per_dn: u.Quantity = field(
        default=6.3 * u.electron / u.DN,
        metadata={"source": _NOT_RECORDED, "unit": "electrons per DN"})
    max_dn: u.Quantity = field(
        default=16383 * u.DN / u.pixel,
        metadata={"source": "eis_prep in SolarSoft, which marks 16383 DN, the top of EIS's "
                            "14-bit range, as saturated", "unit": "DN"})
    pix_size: u.Quantity = field(default=(13.5 * u.um).cgs / u.pixel,
                                 metadata={"source": _NOT_RECORDED, "unit": "micron"})
    wvl_res: u.Quantity = field(default=(22.3 * u.mAA).cgs / u.pixel,
                                metadata={"source": _NOT_RECORDED, "unit": "mA per pixel"})
    plate_scale_angle: u.Quantity = field(
        default=1 * u.arcsec / u.pixel,
        metadata={"source": _NOT_RECORDED, "unit": "arcsec per pixel"})
    material: str = "silicon"
    # Properties of the material, None for those in DETECTOR_MATERIALS.
    fano_factor: float | None = field(default=None, kw_only=True)
    pair_energy_300k: u.Quantity | None = field(default=None, kw_only=True)
    pair_energy_slope: u.Quantity | None = field(default=None, kw_only=True)

    @property
    def si_fano(self) -> float:
        """Fano factor: `fano_factor`, or the material's."""
        return _material_value(self, "fano_factor")

    @property
    def pair_energy(self) -> u.Quantity:
        """Energy to free one electron-hole pair at `ccd_temperature`."""
        return _pair_energy(self)

    def __post_init__(self):
        _check_detector(self)
        self.dark_current = self.calculate_dark_current(self.ccd_temperature,
                                                        self.dark_current_293k)

    @property
    def plate_scale_length(self) -> u.Quantity:
        """Length on the Sun, seen from 1 AU, of one pixel along the slit."""
        return angle_to_distance(self.plate_scale_angle * 1*u.pix) / u.pixel

    @staticmethod
    def calculate_dark_current(temp: u.Quantity,
                               dark_current_293k: u.Quantity | None = None) -> u.Quantity:
        """
        Dark current of the EIS CCD at a given temperature.

        Parameters
        ----------
        temp : u.Quantity
            CCD temperature. Below 198 K the dark current at 198 K is used;
            above 300 K the temperature is refused.
        dark_current_293k : u.Quantity, optional
            Dark current at 293 K. Default 250 electron per pixel per second.

        Returns
        -------
        u.Quantity
            Dark current in electron per pixel per second.
        """
        rate = Detector_EIS.dark_current_293k if dark_current_293k is None else dark_current_293k
        return calculate_dark_current(temp, rate, ccd_type="AIMO")


@dataclass
class Telescope_EUVST:
    """
    EUVST telescope, with the EUVST-SW grating and filter.

    Parameters
    ----------
    D_ap : u.Quantity
        Aperture diameter. Half of the aperture area feeds the SW channel.
        Default 0.28 m.
    microroughness_sigma : u.Quantity
        RMS roughness of the primary mirror. Default 0.3 nm.
    filter : AluminiumFilter
        Filter. Default `AluminiumFilter()`.
    psf_type : str
        PSF shape. Only `"gaussian"` is modelled.
    psf_params : list of u.Quantity or None
        FWHMs in pixels of the optical design's PSF, along the slit and in
        wavelength. Default None, which takes them from `field_of_view`.
    psf_slit_width : u.Quantity or None
        Slit the FWHM in wavelength was measured with. The FWHM for other
        slits is derived from it. Default 0.2 arcsec.
    field_of_view : str or None
        Field the optical design's PSF is the worst case over, in arcsec:
        `"280x280"`, `"100x100"` or `"70x70"`. It sets `psf_params` when
        that is not given. Default None, which is `"280x280"`, the full
        scan. Keyword only.
    resolution_budget : str
        Blur added in quadrature to the optical design's PSF, from the
        resolution budget RSC-2022033B: `"current_estimate"`, `"allocation"`
        or `"none"`. Default `"current_estimate"`. Keyword only.
    pointing_jitter : u.Quantity or None
        FWHM of the spacecraft's pointing jitter, in place of the budget's
        0.110 arcsec. It blurs along and across the slit, and the grating's
        micro-vibration is taken as 2/3 of it, as in the budget. It is added
        even with `resolution_budget="none"`. Default None, the budget's
        own. Keyword only.
    psf_across_slit : u.Quantity or None
        FWHM of the telescope optics' blur across the slit, which brings in
        light from either side of it. The budget's blur before the slit is
        added to it in quadrature. Default None, for none. Keyword only.
    slit_length : u.Quantity
        Length of the slits. Default 280 arcsec. Keyword only.
    fiducial_centres : list of u.Quantity
        Middle of each fiducial along the slit, from the slit's centre. A
        fiducial is a short gap in the slit, used to co-align observations
        made with different slits. Positive is towards increasing y of the
        synthesis, solar north in nominal observations. Default -70 and 25
        arcsec. Keyword only.
    fiducial_lengths : list of u.Quantity
        Fiducial length for the 0.2, 0.4, 0.8 and 1.6 arcsec slits, in that
        order. Default 0.8, 0.8, 0.8 and 1.6 arcsec. Keyword only.
    pm_table, grating_table : path
        Tables of primary mirror reflectance and grating efficiency, two
        columns: wavelength in nm and value. Default the packaged tables.
    """
    D_ap: u.Quantity = field(
        default=0.28 * u.m,
        metadata={"source": "RSC-2022021C, Optical Design Summary: entrance pupil 280 mm",
                  "unit": "m"})
    microroughness_sigma: u.Quantity = field(default=0.3 * u.nm,
                                             metadata={"source": _NOT_RECORDED, "unit": "nm"})
    filter: AluminiumFilter = field(default_factory=AluminiumFilter)
    psf_type: str = "gaussian"
    # [spatial_fwhm, spectral_fwhm] in pixels, or None to take them from
    # field_of_view (FIELDS_OF_VIEW).
    psf_params: list | None = field(default=None,
                                    metadata={"source": "RSC-2022021C"})
    # Slit width for the spectral FWHM in psf_params. RSC-2022021C gives the
    # spectral resolution for the 0.2 arcsec slit as the optics FWHM after the
    # slit (0.352 arcsec at 212.3 A) added in quadrature to the slit width
    # (0.405 arcsec, 43.00 mA). Other slits are derived from it in
    # radiometric.spectral_psf_fwhm.
    psf_slit_width: u.Quantity = field(
        default=0.2 * u.arcsec,
        metadata={"source": "RSC-2022021C, Appendix A.2", "unit": "arcsec"})
    # FWHM of the telescope's image at the slit, which sets how much light
    # from beside the slit falls into it. None leaves it out, but the
    # resolution budget's blur before the slit still applies
    # (radiometric.across_slit_fwhm). Not psf_params[0], the blur along the
    # slit at the detector, which includes the spectrograph.
    psf_across_slit: u.Quantity | None = field(
        default=None, kw_only=True,
        metadata={"source": _NOT_RECORDED, "unit": "arcsec"})
    field_of_view: str | None = field(default=None, kw_only=True,
                                      metadata={"source": "RSC-2022021C"})
    resolution_budget: str = field(
        default="current_estimate", kw_only=True,
        metadata={"source": "RSC-2022033B rev. B (28 Oct 2025), Tables 3-1 and 4-1"})
    pointing_jitter: u.Quantity | None = field(
        default=None, kw_only=True,
        metadata={"source": "RSC-2022033B rev. B, Table 3-1 row 20", "unit": "arcsec"})
    # The slits are 3.80 mm long, 280 arcsec at 13.57 um per arcsec
    # (EUVST-CNR-REQ-001 v4.72, R-SA-GEO-30). Each has two fiducials, gaps
    # 10.9 um (0.8 arcsec) long in the three narrow slits and 21.8 um (1.6
    # arcsec) in the widest (TASI-SCE-SSS-0001 issue 1, R-SA-SYS-REQ-1170),
    # centred -340 um (-25 arcsec) and +950 um (+70 arcsec) from the slit's
    # centre along the slit frame's y-axis (EUVST-CNR-REQ-001 v4.72,
    # R-SA-GEO-40).
    #
    # Here positive is increasing y of the synthesis, solar north in nominal
    # observations. The slit's +y is south, so the fiducials are at +25 and
    # -70 arcsec. The slit's +y points from the slit centre to the telescope's
    # Z-axis, which is global +Y (RSC-2022020A, Sects. 3.2 and 3.4; the slit's
    # rotation matrix in RSC-2022021C, Sect. 5). The slit's +x then points to
    # global -X, towards the slit-jaw imager (NAOJ-TI-21015d). The pointing
    # frame's +Y is the same direction and is solar north in nominal
    # observations (RSC-2023006A, Table 3-1A). The primary mirror inverts the
    # image, so north on the sky lands at the slit's -y.
    #
    # The grating's magnification of -6.239 (RSC-2022021C) inverts the image
    # again, so north is at the detector's +y, towards global +Y (RSC-2022020A,
    # Sect. 3.6). The left CCD's left output reads that end of the slit (EUVST
    # SWC FPGA Requirements Specification, SolC-FPGA-RS-060). The right CCD
    # faces the other way, with its serial register on its own outer edge, so
    # its right output reads it.
    slit_length: u.Quantity = field(default=280.0 * u.arcsec, kw_only=True,
                                    metadata={"source": _SLIT_REQUIREMENTS, "unit": "arcsec"})
    fiducial_centres: list = field(
        default_factory=lambda: [-70.0 * u.arcsec, 25.0 * u.arcsec], kw_only=True,
        metadata={"source": _FIDUCIALS, "unit": "arcsec"})
    fiducial_lengths: list = field(
        default_factory=lambda: [0.8 * u.arcsec, 0.8 * u.arcsec, 0.8 * u.arcsec, 1.6 * u.arcsec],
        kw_only=True,
        metadata={"source": _FIDUCIALS, "unit": "arcsec"})

    # Wavelength-dependent efficiency tables
    pm_table: Path = field(default_factory=lambda: files('eclipse') / 'data' / 'throughput' / 'primary_mirror_coating_reflectance.dat',
                           metadata={"source": _SENSITIVITY_BUDGET})
    grating_table: Path = field(default_factory=lambda: files('eclipse') / 'data' / 'throughput' / 'grating_reflection_efficiency.dat',
                                metadata={"source": _SENSITIVITY_BUDGET})

    # Worst-case FWHMs of the optical design's PSF in each field, in pixels
    # at 0.159 arcsec per pixel, from RSC-2022021C (Mar 2025). Along the slit,
    # 0.423, 0.195 and 0.161 arcsec, with the slit scanned across the field
    # (FOV2, FOV1 and FOV0). In wavelength, 43.00 mA with the 0.2 arcsec slit,
    # given for the 70 x 70 arcsec field only.
    FIELDS_OF_VIEW = {"280x280": [2.66 * u.pixel, 2.54 * u.pixel],
                      "100x100": [1.23 * u.pixel, 2.54 * u.pixel],
                      "70x70": [1.01 * u.pixel, 2.54 * u.pixel]}

    def __post_init__(self):
        _check_settings(self, "telescope", positive=("D_ap", "psf_slit_width", "slit_length"),
                        non_negative=("microroughness_sigma",), optional=("psf_slit_width",))
        if self.field_of_view is not None and (not isinstance(self.field_of_view, str)
                                               or self.field_of_view not in self.FIELDS_OF_VIEW):
            raise ValueError(f"telescope.field_of_view must be one of "
                             f"{', '.join(self.FIELDS_OF_VIEW)}, got {self.field_of_view!r}.")
        if self.psf_params is None:
            self.field_of_view = self.field_of_view or "280x280"
            self.psf_params = [q.copy() for q in self.FIELDS_OF_VIEW[self.field_of_view]]
        elif (self.field_of_view is not None
              and not _same_widths(self.psf_params, self.FIELDS_OF_VIEW[self.field_of_view])):
            raise ValueError(f"telescope.field_of_view sets psf_params, so give one or the "
                             f"other; got {self.field_of_view!r} and {self.psf_params!r}.")
        _check_psf_params(self)
        _check_resolution_budget(self)
        _check_fiducials(self)
        _check_tables(self, ("pm_table", "grating_table"), "telescope")

    def slit_openings(self, slit_width: u.Quantity) -> u.Quantity:
        """
        Open stretches of the slit: its length less the fiducials.

        Parameters
        ----------
        slit_width : u.Quantity
            Slit width, 0.2, 0.4, 0.8 or 1.6 arcsec, which sets the fiducial length.

        Returns
        -------
        u.Quantity
            `(n, 2)` start and end of each open stretch, along the slit from
            its centre, in increasing order.
        """
        width = u.Quantity(slit_width).to_value(u.arcsec)
        if width not in _SWC_SLIT_WIDTHS:
            raise ValueError(f"The fiducials are known for the 0.2, 0.4, 0.8 and 1.6 arcsec "
                             f"slits, not {slit_width}.")
        length = self.fiducial_lengths[_SWC_SLIT_WIDTHS.index(width)].to_value(u.arcsec)
        centres = np.sort([c.to_value(u.arcsec) for c in self.fiducial_centres])
        half = self.slit_length.to_value(u.arcsec) / 2
        edges = np.concatenate([[-half], np.ravel(np.column_stack(
            [centres - length / 2, centres + length / 2])), [half]])
        return edges.reshape(-1, 2) * u.arcsec

    @property
    def collecting_area(self) -> u.Quantity:
        """Aperture area feeding the SW channel: half, as the beam is split between SW and LW."""
        return 0.5 * np.pi * (self.D_ap / 2) ** 2

    def primary_mirror_efficiency(self, wl0: u.Quantity) -> float | np.ndarray:
        """
        Primary mirror reflectance from its table, without roughness.

        Parameters
        ----------
        wl0 : u.Quantity
            Wavelength, or an array of them.

        Returns
        -------
        float or np.ndarray
            Reflectance, one value or one per wavelength. NaN outside the
            table's wavelengths.
        """
        return _table_value(self.pm_table, wl0)

    def grating_efficiency(self, wl0: u.Quantity) -> float | np.ndarray:
        """
        Grating efficiency from its table.

        Parameters
        ----------
        wl0 : u.Quantity
            Wavelength, or an array of them.

        Returns
        -------
        float or np.ndarray
            Efficiency, one value or one per wavelength. NaN outside the
            table's wavelengths.
        """
        return _table_value(self.grating_table, wl0)

    def microroughness_efficiency(self, wl0: u.Quantity) -> float | np.ndarray:
        """
        Fraction of light the primary mirror's roughness leaves in the image.

        The Debye-Waller factor `exp(-(4 pi sigma / lambda)**2)` for RMS
        roughness sigma (`microroughness_sigma`) at wavelength lambda.

        Parameters
        ----------
        wl0 : u.Quantity
            Wavelength, or an array of them.

        Returns
        -------
        float or np.ndarray
            Fraction, one value or one per wavelength.
        """
        wl_nm = wl0.to(u.nm)
        sigma_nm = self.microroughness_sigma.to(u.nm)
        
        roughness_term = (4 * np.pi * sigma_nm / wl_nm) ** 2
        
        return np.exp(-roughness_term.value)

    def throughput(self, wl0: u.Quantity) -> u.Quantity:
        """
        Throughput of the primary mirror (with roughness), grating and filter.

        Parameters
        ----------
        wl0 : u.Quantity
            Wavelength, or an array of them.

        Returns
        -------
        u.Quantity
            Dimensionless throughput, one value or one per wavelength.
        """
        pm_eff_wl = self.primary_mirror_efficiency(wl0)
        grat_eff_wl = self.grating_efficiency(wl0)
        
        pm_eff_with_roughness = pm_eff_wl * self.microroughness_efficiency(wl0)
        
        return pm_eff_with_roughness * grat_eff_wl * self.filter.total_throughput(wl0)

    def ea_and_throughput(self, wl0: u.Quantity) -> u.Quantity:
        """
        Collecting area times throughput: the effective area before the detector.

        Multiplied by the detector's quantum efficiency, `qe_euv`, this gives
        the instrument's effective area.

        Parameters
        ----------
        wl0 : u.Quantity
            Wavelength, or an array of them.

        Returns
        -------
        u.Quantity
            Area, one value or one per wavelength.
        """
        return self.collecting_area * self.throughput(wl0)


@dataclass
class Telescope_EIS:
    """
    Hinode/EIS telescope.

    The effective area comes from the EIS calibration tables. It varies with
    wavelength and, for the in-flight calibrations, with the observation date.

    Parameters
    ----------
    psf_type : str
        PSF shape. Only `"gaussian"` is modelled.
    psf_params : list of u.Quantity
        PSF FWHMs in pixels, along the slit and in wavelength. Default 3 and 3
        pixels.
    psf_slit_width : u.Quantity or None
        Slit the FWHM in wavelength was measured with. Default None, which
        gives every slit the same FWHM.
    psf_across_slit : u.Quantity or None
        FWHM of the telescope's blur across the slit. Default None, for no
        blur. Keyword only.
    calibration : str
        `"ground"` (default), `"dz2013"`, `"warren2014"` or `"dz2025"`.
        `"ground"` is the pre-flight calibration, which needs no date.
        `"dz2025"` is the one to use for a real observation.
    date : str, optional
        Observation date, such as `"2012-06-03"`, needed by every calibration
        except `"ground"`. A `datetime` or an `astropy.time.Time` also works.

    Examples
    --------
    >>> tel = Telescope_EIS()                                  # pre-flight
    >>> tel = Telescope_EIS(calibration="dz2025", date="2012-06-03")
    """
    psf_type: str = "gaussian"
    psf_params: list = field(default_factory=lambda: [3.0 * u.pixel, 3.0 * u.pixel],  # [spatial_fwhm, spectral_fwhm] in pixels
                             metadata={"source": "Ugarte-Urra (2016), EIS Software Note 2",
                                       "unit": "pixels"})
    # None gives every slit the same spectral FWHM. Set it to the slit
    # psf_params was measured with to make the spectral PSF follow the slit,
    # as for SWC.
    psf_slit_width: u.Quantity | None = None
    # FWHM of the telescope's image at the slit, as for Telescope_EUVST. None
    # leaves it out.
    psf_across_slit: u.Quantity | None = field(default=None, kw_only=True)
    calibration: str = field(
        default="ground",
        metadata={"source": "Pre-flight MSSL calibration, April 2007 (Lang et al. 2006, Applied "
                            "Optics, 45, 8689); `dz2013`, `warren2014` and `dz2025` from Del "
                            "Zanna (2013), Warren, Ugarte-Urra & Landi (2014) and Del Zanna et "
                            "al. (2025)"})
    date: str | None = None

    def __post_init__(self):
        _check_psf_params(self)
        if self.calibration not in eis_calibration.CALIBRATIONS:
            raise ValueError(
                f"Unknown EIS calibration {self.calibration!r}. Choose from: "
                f"{', '.join(eis_calibration.CALIBRATIONS)}."
            )
        if self.psf_slit_width is not None and not (
                isinstance(self.psf_slit_width, u.Quantity) and self.psf_slit_width.isscalar
                and self.psf_slit_width.unit.is_equivalent(u.arcsec)
                and np.isfinite(self.psf_slit_width.value) and self.psf_slit_width.value > 0):
            raise ValueError(f"telescope.psf_slit_width must be a finite angle above zero, got "
                             f"{self.psf_slit_width!r}.")
        if self.date is not None:
            self.date = eis_calibration.normalise_date(self.date)
            # Parse now, not part-way through a run.
            try:
                eis_calibration._parse_date(self.date)
            except ValueError:
                raise ValueError(f"telescope.date {self.date!r} is not a date ECLIPSE can "
                                 f"read; give it in ISO form, such as 2012-06-03.") from None
        elif self.calibration in eis_calibration.TIME_DEPENDENT_CALIBRATIONS:
            raise ValueError(
                f"The {self.calibration!r} EIS calibration is time-dependent, "
                f"so Telescope_EIS needs a date, for example "
                f"Telescope_EIS(calibration='{self.calibration}', "
                f"date='2012-06-03'). Use calibration='ground' for the "
                f"epoch-independent pre-flight calibration."
            )

    def effective_area(self, wl0: u.Quantity) -> u.Quantity:
        """
        EIS effective area, including the detector quantum efficiency.

        As published by the EIS calibrations. Wavelengths outside the two EIS
        bands raise ValueError.

        Parameters
        ----------
        wl0 : u.Quantity
            Wavelength, or an array of them.

        Returns
        -------
        u.Quantity
            Area, one value or one per wavelength.
        """
        wl_aa = u.Quantity(wl0).to_value(u.AA)
        area = eis_calibration.effective_area(
            wl_aa, date=self.date, method=self.calibration
        )

        if np.any(~np.isfinite(area)):
            bad = np.atleast_1d(wl_aa)[~np.isfinite(area)]
            raise ValueError(
                f"EIS has no effective area at {bad[0]:.3f} Angstrom "
                f"({bad.size} wavelength(s) affected). Its bands are "
                f"{eis_calibration.SW_BAND} and {eis_calibration.LW_BAND} "
                f"Angstrom."
            )

        area = area * u.cm**2
        return area[0] if np.ndim(wl_aa) == 0 else area

    def ea_and_throughput(self, wl0: u.Quantity) -> u.Quantity:
        """
        EIS effective area without the detector quantum efficiency.

        ECLIPSE applies the quantum efficiency, `Detector_EIS.qe_euv`, in the
        detector, so this is the area the simulation uses.

        Parameters
        ----------
        wl0 : u.Quantity
            Wavelength, or an array of them.

        Returns
        -------
        u.Quantity
            Area, one value or one per wavelength.
        """
        # The tables include the QE the EIS calibration is quoted against,
        # divided out here as ECLIPSE applies the QE in the detector. It is the
        # tables' constant, not a setting, so changing qe_euv changes the
        # response.
        # https://hinode.nao.ac.jp/en/for-researchers/instruments/eis/fact-sheet/
        # https://solarb.mssl.ucl.ac.uk/SolarB/eis_docs/eis_notes/02_RADIOMETRIC_CALIBRATION/eis_swnote_02.pdf
        return self.effective_area(wl0) / eis_calibration.QE_IN_TABLES


# ------------------------------------------------------------------
#  The LW channel
# ------------------------------------------------------------------
# What each LW detector is expected to record in first order [A]
# (SSD-SPC-ET004 section 3.2.1, which also gives the narrower ranges the
# science requires: 720.36-846.98, 928.89-1043.08 and 1116.21-1217.70 A).
_LW_FIRST_ORDER_COVERAGE = {
    "LW1": (709.544, 851.396),
    "LW2": (919.095, 1048.973),
    "LW3": (1108.288, 1225.405),
}

# The wavelengths that land on each detector, per band and diffraction
# order [A]. Light of wavelength lambda in order m leaves the grating at the
# angle light of m * lambda does in first order, so second-order light
# covers half the first-order range: 459.5-524.5 A on LW2 and 554.1-612.7 A
# on LW3, which contain the 463.8-521.6 and 557.5-610.45 A the science
# requires (SSD-SPC-ET004 Table 1).
LW_BAND_COVERAGE = {
    (band, order): (lo / order, hi / order)
    for band, (lo, hi) in _LW_FIRST_ORDER_COVERAGE.items()
    for order in (1, 2)
    if not (band == "LW1" and order == 2)
}

# Where the sensitivity budget RSC-2022035 tabulates each band and order
# [A], and so where the LW throughput is known. It stops short of the
# detector in places, LW1 at 845 A for example.
LW_BAND_TABLE_RANGE = {
    ("LW1", 1): (709.0, 845.0),
    ("LW2", 1): (919.0, 1039.0),
    ("LW3", 1): (1108.0, 1224.0),
    ("LW2", 2): (460.0, 520.0),
    ("LW3", 2): (553.0, 609.0),
}

# Detector sampling per band and order (RSC-2022021C p.6): spectral
# [mA/pix] and spatial [arcsec/pix], for the 16.7 um pixel at the MCP.
LW_BAND_SAMPLING = {
    ("LW1", 1): (36.9, 0.162),
    ("LW2", 1): (33.6, 0.159),
    ("LW3", 1): (30.2, 0.155),
    ("LW2", 2): (16.8, 0.159),
    ("LW3", 2): (15.1, 0.155),
}

# Resolution per band and order (RSC-2022021C p.7), chosen as for the SW
# psf_params: the spatial FWHM in FOV2 with scanning [arcsec], and the
# spectral resolution with the 0.2 arcsec slit [mA], the largest across
# the band in each case. The spectral value is the optics and the slit
# added in quadrature, as for SW (Appendix A.2 of the same document).
LW_BAND_RESOLUTION = {
    ("LW1", 1): (0.429, 59.92),
    ("LW2", 1): (0.382, 64.49),
    ("LW3", 1): (0.381, 74.84),
    ("LW2", 2): (0.382, 25.38),
    ("LW3", 2): (0.381, 31.38),
}


def _lw_key(band: str, order: int) -> tuple:
    """The (band, order) key of the LW tables, checked."""
    try:
        whole = int(order)
        is_whole = whole == float(order)
    except (TypeError, ValueError, OverflowError):
        is_whole = False
    if not is_whole:
        raise ValueError(f"The LW diffraction order is a whole number, 1 or 2, got {order!r}.")
    key = (str(band).upper(), whole)
    if key not in LW_BAND_COVERAGE:
        raise ValueError(
            f"There is no LW band {band!r} in order {order}. EUVST observes "
            f"{', '.join(f'{b} in order {o}' for b, o in LW_BAND_COVERAGE)}.")
    return key


def check_lw_wavelength(wavelength: u.Quantity, band: str, order: int) -> None:
    """
    Refuse a wavelength whose LW throughput is not known.

    The LW throughput tables hold the five band and order segments one after
    another, so interpolating them between segments, 520 to 553 A say, would
    give a plausible number for light EUVST cannot record. Every wavelength
    must therefore land on the detector of `band` in `order`
    (`LW_BAND_COVERAGE`) and lie where the sensitivity budget tabulates it
    (`LW_BAND_TABLE_RANGE`). A wavelength that lands on the detector
    beyond the tables, such as Mg X 609.79 A in LW3 second order, is really
    recorded, but its throughput is not yet known, and it is refused with a
    message saying so.

    Parameters
    ----------
    wavelength : u.Quantity
        One wavelength or an array of them.
    band, order : str, int
        The LW band ("LW1", "LW2" or "LW3") and diffraction order.

    Raises
    ------
    ValueError
        If any wavelength is off the detector or outside the tables.
    """
    key = _lw_key(band, order)
    wl = np.atleast_1d(u.Quantity(wavelength).to_value(u.AA))
    lo, hi = LW_BAND_COVERAGE[key]
    off = wl[(wl < lo) | (wl > hi)]
    if off.size:
        first = off[0]
        covering = [f"{b} in order {o}" for (b, o), (l, h) in LW_BAND_COVERAGE.items()
                    if l <= first <= h]
        hint = (f" It lands on {' and '.join(covering)}." if covering
                else " It lands on no EUVST LW detector.")
        raise ValueError(
            f"{first:.3f} A is not recorded by {key[0]} in order {key[1]}, which "
            f"covers {lo:.2f}-{hi:.2f} A.{hint}")
    t_lo, t_hi = LW_BAND_TABLE_RANGE[key]
    untabulated = wl[(wl < t_lo) | (wl > t_hi)]
    if untabulated.size:
        raise ValueError(
            f"{untabulated[0]:.3f} A lands on {key[0]} in order {key[1]}, but the "
            f"sensitivity budget RSC-2022035 gives its throughput only over "
            f"{t_lo:.0f}-{t_hi:.0f} A, so the throughput there is not yet known "
            f"and ECLIPSE will not guess it.")


def check_lw_pair(det, tel) -> None:
    """
    Refuse an LW detector and telescope that are not set to the same band and order.

    The telescope gives the throughput and PSF, and the detector the
    sampling and detection efficiency, so both must describe the one band
    the line lands on. Anything other than an LW pair is let through.
    """
    lw = [isinstance(det, Detector_LW), isinstance(tel, Telescope_EUVST_LW)]
    if not any(lw):
        return
    if not all(lw):
        raise ValueError("The LW channel needs Detector_LW with Telescope_EUVST_LW; got "
                         f"{type(det).__name__} with {type(tel).__name__}.")
    if (det.band, det.order) != (tel.band, tel.order):
        raise ValueError(f"The detector is set to {det.band} in order {det.order} but the "
                         f"telescope to {tel.band} in order {tel.order}. Give both the band "
                         f"and order the line lands on.")


def lw_band_of(wavelength: u.Quantity) -> tuple | None:
    """The (band, order) whose LW detector records `wavelength`, or None if none does."""
    wl = u.Quantity(wavelength).to_value(u.AA)
    for key, (lo, hi) in LW_BAND_COVERAGE.items():
        if lo <= wl <= hi:
            return key
    return None


@dataclass
class Detector_LW:
    """
    Solar-C/EUVST LW detector: an intensified active pixel sensor (IAPS).

    Each of the three bands is recorded by a microchannel plate (MCP)
    intensifier coupled through a 1:1.675 fibre-optic taper to two
    1920 x 2048 APS with 10 um pixels, 3884 x 2048 pixels of 16.7 um at the
    MCP including a 44-pixel gap between the two (SSD-SPC-ET004 section
    3.2.2 and Table 2; RSC-2022021C p.6). The gap is not modelled.

    A detected photon frees one photoelectron from the photocathode on the
    MCP's front, CsI on LW1 and LW3 and KBr on LW2. The single-plate MCP
    multiplies it into a charge cloud of mean `gain_mcp` electrons, which
    a P43 phosphor turns into green light. The light passes the exit fibre
    optic, the taper, two bonds and a thin metal layer on the small end of
    the taper that passes `attenuation` of it, there so that the MCP can
    run at the high gain where the photocathode detects the most photons
    (RPR-SC-210013 section 3.2.2), and the APS detects it.

    The probability of detecting a photon comes from the sensitivity budget
    RSC-2022035 (`qe_table`) at each pixel's own wavelength. It steps from
    0.297 at 1208 A to 0.010 at 1212 A, where the LW3 MCP is left bare so
    that Lyman-alpha can be observed (SSD-SPC-ET004 Table 2 item 1-11). Set
    `qe_euv` to use one number at every wavelength instead.

    The APS read noise, dark current, temperature and full well are the
    values SSD-SPC-ET004 specifies, so each is a limit the flight detector
    must meet rather than a measurement of it. The intensifier's gains and
    transmissions, the conversion gain and the multiplexer noise are the
    values NRL's own IAPS noise model uses; SSD-SPC-ET004 does not give
    them. The conversion gain in particular is still to be decided.

    Parameters
    ----------
    band, order : str, int
        "LW1", "LW2" or "LW3", and the diffraction order, 1 or 2 (2 only for
        LW2 and LW3). They set the sampling, the wavelengths the detector
        records, and which throughput tables apply. The default is LW3 in
        first order. A run from a configuration file takes them from the
        line it observes, and `lw_band_of` gives them for a wavelength.
    dark_current : u.Quantity, optional
        Left unset, the 2 e-/pix/s SSD-SPC-ET004 allows at the start of the
        mission at -40 C (Table 2 item 2-07). That is the only temperature
        it is given at, so for any other `aps_temperature` it must be set.
    """
    band: str = "LW3"
    order: int = 1
    aps_temperature: u.Quantity = field(
        default=-40 * u.deg_C,
        metadata={"source": f"{_LW_SPEC}, item 2-18: target -40 Celsius, capability -75 to "
                            f"-20 Celsius", "unit": "Celsius"})
    qe_euv: float | None = None  # None: the qe_table at each pixel's wavelength
    read_noise_rms: u.Quantity = field(
        default=40.0 * u.electron / u.pixel,
        metadata={"source": f"{_LW_SPEC}, item 2-06 (requirement): at 4 Mpixel/s in low gain, "
                            f"at the start of the mission", "unit": "electrons"})
    # A constant added to every pixel's electrons, the offset NRL's model
    # draws its read noise about. SSD-SPC-ET004 specifies none.
    read_noise_pedestal: u.Quantity = 0.0 * u.electron / u.pixel
    dark_current: u.Quantity | None = field(
        default=None,
        metadata={"source": f"{_LW_SPEC}, item 2-07 (requirement): at -40 Celsius, at the "
                            f"start of the mission"})
    gain_e_per_dn: u.Quantity = field(
        default=6.0 * u.electron / u.DN,
        metadata={"source": f"{_NRL_MODEL}; still to be decided",
                  "unit": "electrons per DN"})
    max_dn: u.Quantity = field(default=65535 * u.DN / u.pixel,
                               metadata={"source": f"{_NRL_MODEL}: a 16-bit converter",
                                         "unit": "DN"})
    # Noise of the video chain, added after digitisation.
    mux_noise_dn: u.Quantity = field(default=1.891 * u.DN / u.pixel,
                                     metadata={"source": _NRL_MODEL, "unit": "DN"})
    # Linear full well in low gain. As for Detector_SWC, nothing is clipped
    # or spilled at it: it says which pixels a frame would fill. At 6 e-/DN
    # it is 14,333 DN, well below the digitiser's 65535.
    full_well: u.Quantity = field(
        default=86000 * u.electron / u.pixel,
        metadata={"source": f"{_LW_SPEC}, item 2-04 (requirement): linear, in low gain",
                  "unit": "electrons"})
    # Mean MCP gain at best focus, 950 V.
    gain_mcp: float = field(default=1000.0, metadata={"source": _NRL_MODEL})
    # Phosphor gain, 5.5 to 9 at best focus.
    gain_phosphor: float = field(default=7.25, metadata={"source": _NRL_MODEL})
    # Exit fibre optic 0.82, taper 0.81.
    efficiency_fiber_optic: float = field(default=0.66, metadata={"source": _NRL_MODEL})
    # Two bonds of 0.9.
    transmission_bonding: float = field(
        default=0.81,
        metadata={"source": f"{_NRL_MODEL}. {_LW_SPEC}, item 4-03, requires more than 0.9 "
                            f"each"})
    # The metal layer on the small end of the taper.
    attenuation: float = field(
        default=0.01,
        metadata={"source": f"{_NRL_MODEL}. RPR-SC-210013, Sec. 3.2.2, describes the layer"})
    qe_aps: float = field(
        default=0.34,
        metadata={"source": f"{_NRL_MODEL}. {_LW_SPEC}, item 2-08, requires at least 0.25 at "
                            f"540 nm"})
    pix_size: u.Quantity = field(
        default=(16.7 * u.um).cgs / u.pixel,
        metadata={"source": "SSD-SPC-ET004, Sec. 3.2.2, and RSC-2022021C: 10 micron APS "
                            "pixels through the 1:1.675 taper", "unit": "micron"})
    wvl_res: u.Quantity | None = field(  # from (band, order) if None
        default=None, metadata={"source": "RSC-2022021C: the sampling of each band"})
    plate_scale_angle: u.Quantity | None = field(  # from (band, order) if None
        default=None, metadata={"source": "RSC-2022021C: the sampling of each band"})
    qe_table: Path = field(
        default_factory=lambda: files('eclipse') / 'data' / 'throughput' / 'lw_detector_efficiency.dat',
        metadata={"source": _LW_BUDGET})

    # The MCP does not respond to visible light, which is why the LW channel
    # has no filter (SSD-SPC-ET004 section 3.2.2), so there is no visible
    # stray light to add. Not a field: it is what the detector is.
    visible_blind: ClassVar[bool] = True
    # No setting of the LW detector has been renamed.
    _OLD_NAMES: ClassVar[dict] = {}

    def __post_init__(self):
        key = _lw_key(self.band, self.order)
        self.band, self.order = key
        spectral_maa, spatial_arcsec = LW_BAND_SAMPLING[key]
        if self.wvl_res is None:
            self.wvl_res = (spectral_maa * u.mAA).cgs / u.pixel
        if self.plate_scale_angle is None:
            self.plate_scale_angle = spatial_arcsec * u.arcsec / u.pixel
        _check_settings(self, "detector",
                        positive=("gain_e_per_dn", "max_dn", "full_well", "pix_size",
                                  "gain_mcp", "gain_phosphor"),
                        non_negative=("read_noise_rms", "read_noise_pedestal", "mux_noise_dn"),
                        fractions=("efficiency_fiber_optic", "transmission_bonding",
                                   "attenuation", "qe_aps"),
                        optional=("qe_euv", "dark_current"))
        _check_quantity(self.wvl_res, u.cm / u.pixel, "detector.wvl_res")
        _check_quantity(self.plate_scale_angle, u.arcsec / u.pixel, "detector.plate_scale_angle")
        _check_optional_fraction(self.qe_euv, "detector.qe_euv", "the qe_table")
        if self.aps_temperature.to_value(u.K, equivalencies=u.temperature()) <= 0:
            raise ValueError(f"detector.aps_temperature must be above absolute zero, got "
                             f"{self.aps_temperature}; -40 K was perhaps meant as -40 C.")
        _check_tables(self, ("qe_table",), "detector")
        if self.dark_current is None:
            specified = -40 * u.deg_C
            temperature = u.Quantity(self.aps_temperature).to(
                u.deg_C, equivalencies=u.temperature())
            if not np.isclose(temperature.value, specified.value):
                raise ValueError(
                    f"The APS dark current is specified only at {specified} "
                    f"(SSD-SPC-ET004 Table 2 item 2-07), and no law gives it at "
                    f"{temperature}. Set dark_current for that temperature.")
            self.dark_current = 2.0 * u.electron / (u.pixel * u.s)
        _check_quantity(self.dark_current, u.electron / (u.pixel * u.s), "detector.dark_current",
                        non_negative=True)

    def qe_euv_at(self, wavelength: u.Quantity) -> float | np.ndarray:
        """
        Probability of detecting a photon, at one wavelength or at each of several.

        `qe_euv` when it is set, else the sensitivity budget's detector
        efficiency. Every wavelength must lie where the budget tabulates the
        band (:func:`check_lw_wavelength`).
        """
        check_lw_wavelength(wavelength, self.band, self.order)
        if self.qe_euv is not None:
            return self.qe_euv
        wl_tab, tr_tab = _load_throughput_table(self.qe_table)
        return _interp_tr(u.Quantity(wavelength).to_value(u.nm), wl_tab, tr_tab)

    @property
    def post_mcp_efficiency(self) -> float:
        """
        APS electrons per electron out of the MCP.

        The phosphor gain, the transmissions of the fibre optics, bonds and
        attenuating layer, and the APS QE, multiplied: 0.013178 with the
        defaults, so a detected photon gives 13.18 electrons in the APS at
        the mean MCP gain.
        """
        return float(self.gain_phosphor * self.efficiency_fiber_optic
                     * self.transmission_bonding * self.attenuation * self.qe_aps)

    @property
    def electrons_per_photon(self) -> float:
        """Mean APS electrons per detected photon, at every wavelength."""
        return self.gain_mcp * self.post_mcp_efficiency

    def photons_to_electrons(self, detected, *, noise: bool = True,
                             inverse_transform: bool = False) -> np.ndarray:
        """
        APS electrons from the photons the photocathode detected, per pixel.

        Each photoelectron leaves the single-plate MCP as a charge cloud
        whose size is exponentially distributed about `gain_mcp`, as NRL's
        model has it. A sum of n independent exponentials of mean G is a
        gamma distribution of shape n and scale G, so one gamma draw per
        pixel gives the sum. An exponential's variance is its mean squared,
        so the MCP doubles the variance of the photon count. The
        signal-to-noise of n detected photons is then sqrt(n / 2), not
        sqrt(n).

        The electrons do not depend on the photon's wavelength. There is no
        Fano spread, as the visible photons the APS detects each give one
        electron, and the spread comes from the MCP.

        Parameters
        ----------
        detected : np.ndarray
            Detected photons per pixel, whole numbers with `noise` True.
        noise : bool, optional
            When False, return the mean, `detected` times
            :attr:`electrons_per_photon`. Default True.
        inverse_transform : bool, optional
            Draw by inverse-transform sampling, one uniform per pixel, so
            that runs differing only in photon flux use the same random
            numbers. Default False.
        """
        detected = np.asarray(detected, dtype=float)
        if not noise:
            return detected * self.electrons_per_photon
        if inverse_transform:
            u_draw = np.random.random(size=detected.shape)
            np.maximum(u_draw, np.nextafter(0.0, 1.0), out=u_draw)
            charge = np.zeros_like(detected)
            lit = detected > 0
            charge[lit] = self.gain_mcp * scipy.special.gammaincinv(detected[lit], u_draw[lit])
            return self.post_mcp_efficiency * charge
        # A gamma of shape 0 is 0, so a pixel with no photons needs no care.
        return self.post_mcp_efficiency * np.random.gamma(detected, self.gain_mcp)

    @property
    def plate_scale_length(self) -> u.Quantity:
        return angle_to_distance(self.plate_scale_angle * 1*u.pix) / u.pixel


@dataclass
class Telescope_EUVST_LW:
    """
    Solar-C/EUVST telescope configuration for the LW channel.

    The LW channel shares the 28 cm primary mirror and the slit with SW, and
    half the light, which its own grating (1740 lines/mm, RSC-2022021C p.8)
    disperses onto the IAPS in first and second order. There is no filter.

    The throughput is that of the sensitivity budget RSC-2022035, current
    best estimate. It is the collecting area times the coating reflectance,
    the Debye-Waller loss of the mirror's microroughness, the grating
    efficiency in `order` and the contamination factor. The detector
    efficiency is applied by the detector, as a draw. With it, this
    reproduces the budget's effective area to 0.05 per cent on every row,
    such as 0.243 cm2 at H I 1215.67 A and 6.82 cm2 at H I 1025.72 A.

    band and order must match the detector's. They also set psf_params,
    from the resolution RSC-2022021C gives for the band.
    """
    band: str = "LW3"
    order: int = 1
    D_ap: u.Quantity = field(
        default=0.28 * u.m,
        metadata={"source": "RSC-2022021C, Optical Design Summary: entrance pupil 280 mm",
                  "unit": "m"})
    # 0.6 nm reproduces the budget's current best estimate, from the EM1
    # measurement; 1.0 nm reproduces its worst case.
    microroughness_sigma: u.Quantity = field(
        default=0.6 * u.nm,
        metadata={"source": f"{_LW_BUDGET}, whose throughput it reproduces; 1.0 nm "
                            f"reproduces its worst case", "unit": "nm"})
    contamination_factor: float | None = None  # None: the budget's table
    psf_type: str = "gaussian"
    # [spatial, spectral] FWHM in pixels; from (band, order) if None.
    psf_params: list | None = field(
        default=None,
        metadata={"source": "RSC-2022021C: the worst resolution of each band over the 280 x 280 "
                            "arcsec field, and with the 0.2 arcsec slit"})
    # The slit width psf_params' spectral FWHM is quoted with, as for SW.
    psf_slit_width: u.Quantity = field(
        default=0.2 * u.arcsec,
        metadata={"source": "RSC-2022021C, Appendix A.2", "unit": "arcsec"})

    pm_table: Path = field(
        default_factory=lambda: files('eclipse') / 'data' / 'throughput' / 'lw_primary_mirror_coating_reflectance.dat',
        metadata={"source": _LW_BUDGET})
    grating_table_1st: Path = field(
        default_factory=lambda: files('eclipse') / 'data' / 'throughput' / 'lw_grating_efficiency_1st_order.dat',
        metadata={"source": _LW_BUDGET})
    grating_table_2nd: Path = field(
        default_factory=lambda: files('eclipse') / 'data' / 'throughput' / 'lw_grating_efficiency_2nd_order.dat',
        metadata={"source": _LW_BUDGET})
    contamination_table: Path = field(
        default_factory=lambda: files('eclipse') / 'data' / 'throughput' / 'lw_contamination.dat',
        metadata={"source": _LW_BUDGET})

    def __post_init__(self):
        key = _lw_key(self.band, self.order)
        self.band, self.order = key
        if self.psf_params is None:
            spectral_maa, spatial_arcsec = LW_BAND_SAMPLING[key]
            spatial_fwhm, spectral_fwhm = LW_BAND_RESOLUTION[key]
            self.psf_params = [spatial_fwhm / spatial_arcsec * u.pixel,
                               spectral_fwhm / spectral_maa * u.pixel]
        _check_settings(self, "telescope", positive=("D_ap", "psf_slit_width"),
                        non_negative=("microroughness_sigma",))
        _check_optional_fraction(self.contamination_factor, "telescope.contamination_factor",
                                 "the contamination_table")
        _check_psf_params(self)
        _check_tables(self, ("pm_table", "grating_table_1st", "grating_table_2nd",
                             "contamination_table"), "telescope")

    @property
    def collecting_area(self) -> u.Quantity:
        # Half the light goes to SW ("Grating Geo. Area rate" 0.5 in RSC-2022035).
        return 0.5 * np.pi * (self.D_ap / 2) ** 2

    def _table(self, path, wavelength: u.Quantity) -> float | np.ndarray:
        wl_tab, tr_tab = _load_throughput_table(path)
        return _interp_tr(u.Quantity(wavelength).to_value(u.nm), wl_tab, tr_tab)

    def primary_mirror_efficiency(self, wl0: u.Quantity) -> float | np.ndarray:
        """Reflectance of the primary mirror's LW coating."""
        return self._table(self.pm_table, wl0)

    def grating_efficiency(self, wl0: u.Quantity) -> float | np.ndarray:
        """Efficiency of the LW grating in `order`."""
        return self._table(self.grating_table_1st if self.order == 1
                           else self.grating_table_2nd, wl0)

    def microroughness_efficiency(self, wl0: u.Quantity) -> float | np.ndarray:
        """The Debye-Waller specular efficiency, exp(-(4 pi sigma / lambda)^2)."""
        term = (4 * np.pi * self.microroughness_sigma.to(u.nm) / u.Quantity(wl0).to(u.nm)) ** 2
        return np.exp(-term.value)

    def contamination_efficiency(self, wl0: u.Quantity) -> float | np.ndarray:
        """`contamination_factor` when it is set, else the budget's."""
        if self.contamination_factor is not None:
            return self.contamination_factor
        return self._table(self.contamination_table, wl0)

    def throughput(self, wl0: u.Quantity) -> float | np.ndarray:
        """
        The LW optics' throughput, without the detector efficiency.

        Every wavelength must lie where the budget tabulates the band
        (:func:`check_lw_wavelength`).
        """
        check_lw_wavelength(wl0, self.band, self.order)
        return (self.primary_mirror_efficiency(wl0) * self.microroughness_efficiency(wl0)
                * self.grating_efficiency(wl0) * self.contamination_efficiency(wl0))

    def ea_and_throughput(self, wl0: u.Quantity) -> u.Quantity:
        return self.collecting_area * self.throughput(wl0)


def _refuse_sw_settings(is_on) -> None:
    """
    Refuse for LW the simulation settings that describe the SW slit and focal plane.

    `is_on(name)` says whether the setting called `name` is on.
    """
    for name in ("slit_mask", "focal_plane_dispersion"):
        if is_on(name):
            raise ValueError(f"simulation.{name} describes the SW slit and focal plane, so it "
                             f"is not supported for LW.")


@dataclass
class Simulation:
    """
    Settings of one simulation: exposure, slit, PSF and noise.

    Unlike in the configuration file, each setting takes one value here.

    Parameters
    ----------
    expos : u.Quantity
        Exposure time. Default 1 s.
    n_iter : int
        Number of Monte Carlo iterations. Default 10.
    slit_width : u.Quantity
        Slit width: 0.2, 0.4, 0.8 or 1.6 arcsec for SWC and LW, 1 or 2
        arcsec for EIS. Default 0.2 arcsec.
    ncpu : int
        Number of CPU cores to use; -1 for all of them. Default -1.
    instrument : str
        `"SWC"` (default), `"LW"` or `"EIS"`.
    vis_sl : u.Quantity
        Visible stray light, in photons per second per cm2: before the filter
        for SWC, and at the CCD for EIS. Must be 0 for LW. Default 0.
    psf : bool
        Whether to blur the spectra with the PSF. Default False.
    psf_boundary : str
        What the PSF brings in from beyond the edges of the atmosphere:
        `"replicate"` (default) or `"zero"`.
    spectral_psf : str
        How the slit is combined with the optics blur: `"quadrature"`
        (default) or `"convolution"`.
    slit_mask : bool
        Whether the slit's ends and fiducials block the light (SWC only). A
        run then keeps only the rows along the slit, and blanks the fits in
        the rows behind a fiducial. Default False. Keyword only.
    focal_plane_dispersion : bool
        Whether the pixels' width in wavelength is that of the SW focal
        plane where the observed line lands, from
        :meth:`eclipse.readout.FocalPlane_SWC.pixel_width`, rather than the
        detector's `wvl_res` (SWC only). An instrument run sets `wvl_res` to
        it; a `Simulation` given to the functions directly leaves `wvl_res`
        as it is. Default False. Keyword only.
    noise : bool
        If False, every random draw in the detector is replaced by its mean.
        Default True.
    readout_dark_current : bool
        Whether each pixel also collects dark current while the CCD is
        cleared before the exposure and while it waits to be read out
        afterwards, as in a full-CCD frame (SWC only). Without it, only over
        the exposure. Default True. Keyword only.
    enable_pinholes : bool
        Whether to model pinholes in the filter (SWC only). Default False.
    pinhole_sizes : list of u.Quantity
        Pinhole diameters.
    pinhole_positions : list of float
        Position of each pinhole along the slit, as a fraction from 0 to 1.
    pinhole_positions_spectral : list of float
        Position of each pinhole along the spectral axis, as a fraction from
        0 to 1 of the observed line's own spectral window, not of the
        detector, so a pinhole is at the same place next to every line.
        Deprecated, use `pinhole_wavelengths`. Default empty.
    pinhole_wavelengths : list of u.Quantity
        Wavelength at each pinhole, which places it on the SW focal plane
        where light of that wavelength lands, at the slit centre. It decides
        which lines a pinhole contaminates. Not with
        `pinhole_positions_spectral`. With neither, every pinhole is at the
        middle of the spectral window. Default empty. Keyword only.
    pinhole_visible_wavelength : u.Quantity
        Wavelength of the visible light through the pinholes, which sets its
        diffraction. Default 600 nm. Keyword only.
    """
    expos: u.Quantity = 1.0 * u.s
    n_iter: int = 10
    slit_width: u.Quantity = field(
        default=0.2 * u.arcsec,
        metadata={"source": "RSC-2022021C", "unit": "arcsec"})
    ncpu: int = -1
    instrument: str = "SWC"
    vis_sl: u.Quantity = 0 * u.photon / (u.s * u.cm**2)
    psf: bool = False
    # Beyond the ends of the slit, "replicate" extends the edge rows outward
    # and "zero" takes the Sun as dark, which removes signal from the
    # outermost rows. The spectral direction is zero-filled either way, as
    # the wavelength grid runs several sigma past the line.
    psf_boundary: str = "replicate"
    # "quadrature" keeps the PSF a Gaussian, adding the slit width to the
    # optics FWHM in quadrature, as RSC-2022021C quotes the spectral
    # resolution. "convolution" convolves the optics Gaussian with the slit's
    # rectangular image, as the same document defines the line profile; it
    # gives a wide slit's flat top, and a narrower profile than quadrature
    # for the 0.2 arcsec slit. See radiometric.spectral_line_spread.
    spectral_psf: str = "quadrature"
    # The slit's centre is the middle of the scene along the slit. The blur
    # along the slit comes before the slit, so a fiducial's edges are as sharp
    # as the pixels sampling them.
    slit_mask: bool = field(default=False, kw_only=True)
    # One width is used for the whole window; it changes by about 2 parts in
    # 10,000 across 60 pixels.
    focal_plane_dispersion: bool = field(default=False, kw_only=True)
    # With noise False, DN are still rounded and clipped at max_dn.
    noise: bool = True
    # A run reads only the rows of its own wavelengths, so the clear and
    # read-out add 0.03 to 0.05 s for 32 rows at the default timing.
    readout_dark_current: bool = field(default=True, kw_only=True)
    enable_pinholes: bool = False
    pinhole_sizes: List[u.Quantity] = field(default_factory=list)
    pinhole_positions: List[float] = field(default_factory=list)
    # A fraction of the observed line's own window, so the same for every line.
    pinhole_positions_spectral: List[float] = field(default_factory=list)
    pinhole_visible_wavelength: u.Quantity = field(
        default=600.0 * u.nm, kw_only=True, metadata={"source": _NOT_RECORDED, "unit": "nm"})
    pinhole_wavelengths: List[u.Quantity] = field(default_factory=list, kw_only=True)

    @property
    def slit_scan_step(self) -> u.Quantity:
        return self.slit_width

    def __post_init__(self):
        _check_settings(self, "simulation",
                        positive=("expos", "slit_width", "pinhole_visible_wavelength"),
                        non_negative=("vis_sl",))
        if isinstance(self.n_iter, bool) or not isinstance(self.n_iter, int) or self.n_iter < 1:
            raise ValueError(f"n_iter must be a whole number of iterations, 1 or more, got "
                             f"{self.n_iter!r}.")
        for index, size in enumerate(self.pinhole_sizes):
            if not (isinstance(size, u.Quantity) and size.unit.is_equivalent(u.um) and size > 0):
                raise ValueError(f"pinhole_sizes[{index}] must be a diameter, a positive "
                                 f"length, such as 5 um; got {size!r}.")
        # EIS also has 40 and 266 arcsec slots, which ECLIPSE does not model.
        allowed_slits = {
            "EIS": [1, 2],
            "SWC": _SWC_SLIT_WIDTHS,
        }
        inst = self.instrument.upper()
        slit_val = self.slit_width.to_value(u.arcsec)
        if inst == "EIS":
            if slit_val not in allowed_slits["EIS"]:
                raise ValueError("For EIS, slit_width must be 1 or 2 arcsec, its two slits.")
        elif inst in ("SWC", "LW"):
            # LW looks through the same slit as SW.
            if slit_val not in allowed_slits["SWC"]:
                raise ValueError(f"For {inst}, slit_width must be 0.2, 0.4, 0.8, or 1.6 arcsec.")
        else:
            raise ValueError(f"instrument must be SWC, LW or EIS, got {self.instrument!r}.")
        if inst == "LW":
            # The LW MCP does not see visible light (SSD-SPC-ET004 section
            # 3.2.2), and the pinholes are holes in the SW filter, which the
            # LW light does not pass through.
            if u.Quantity(self.vis_sl).value != 0:
                raise ValueError(
                    "The LW detector does not respond to visible light, so it has "
                    "no visible stray light. vis_sl must be 0 for LW.")
            if self.enable_pinholes or self.pinhole_sizes:
                raise ValueError(
                    "Pinholes are holes in the SW filter, which the LW light does "
                    "not pass through, so they are not supported for LW.")
            _refuse_sw_settings(lambda name: getattr(self, name))

        if self.psf_boundary not in ("replicate", "zero"):
            raise ValueError(
                f"psf_boundary must be 'replicate' or 'zero', got "
                f"{self.psf_boundary!r}."
            )
        if self.spectral_psf not in ("quadrature", "convolution"):
            raise ValueError(
                f"spectral_psf must be 'quadrature' or 'convolution', got "
                f"{self.spectral_psf!r}."
            )
        if self.slit_mask and inst == "EIS":
            raise ValueError("slit_mask is for SWC, whose slits' fiducials ECLIPSE knows; "
                             "EIS's slits are taken to be open along their length.")
        if self.focal_plane_dispersion and inst == "EIS":
            raise ValueError("focal_plane_dispersion describes the SW focal plane, so it is "
                             "for SWC only.")

        # The pinhole lists are zipped, so a length mismatch would drop
        # pinholes. Checked here as well as in main(), as a Simulation can be
        # built directly.
        self.pinhole_wavelengths = list(self.pinhole_wavelengths)
        self.pinhole_positions, self.pinhole_positions_spectral = check_pinhole_lists(
            self.pinhole_sizes, self.pinhole_positions,
            self.pinhole_positions_spectral, self.pinhole_wavelengths)
