"""
Full-CCD frames of the SW camera from a synthesis file at one slit position.

Every entry of the file is taken as a spectral radiance on its own
wavelengths, and the entries are added. A file with three lines gives
three lines on the CCDs, and a file synthesised over the whole band
(`eclipse.band`) gives every line in it.
"""

from __future__ import annotations

import collections
import dataclasses
import functools
import inspect
import itertools
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np
import astropy.units as u

from .band import BandLines
from .deprecated import _band_scene
from .config import Simulation
from .frame import (_response, _sorted_rows, detect, digitise,
                    expose_with_serial_overscan_with_wavelengths, expose_with_wavelengths,
                    pixel_solid_angle)
from .radiometric import (_binomial_inverse_transform, _poisson_inverse_transform,
                          _visible_stray_light_rate, across_slit_fwhm, photons_per_energy,
                          spatial_psf_fwhm)
from .config import _FOCAL_PLANE_SETTINGS, _same_setting
from .data_processing import _openings_along_the_slit
from .readout import (FocalPlane_SWC, ReadoutSequence, _along_register, _column_transfer,
                      dark_current_time, serial_dark_shares)
from .sampling import light_onto_pixels, pixel_weights, pixel_weights_through
from .utils import (_bin_edges, _fwhm_to_sigma, _get_software_version, distance_to_angle,
                    get_git_commit_id, usable_cpus)

CCDS = ("left", "right")


def _angle(edges: u.Quantity) -> np.ndarray:
    """Edges on the Sun, given as lengths or angles, in arcsec seen from 1 AU."""
    edges = u.Quantity(edges)
    if edges.unit.is_equivalent(u.arcsec):
        return edges.to_value(u.arcsec)
    return distance_to_angle(edges).to_value(u.arcsec)


def _scene_weights(cell_edges: np.ndarray, pixel_edges: np.ndarray, sigma: float,
                   extend: bool = False, openings: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Weight of each scene cell in each pixel, `(n_pixels, n_cells)`.

    With `extend` and a blur, the edge cells continue past the scene, and
    each pixel takes light only over its part inside the scene, to match a
    run, whose pixels all lie inside it. With `openings`, `(n, 2)` in the
    unit of the edges, light gets through only there, after the blur.
    """
    if not (extend and sigma > 0):
        if openings is None:
            return pixel_weights(cell_edges, pixel_edges, sigma)
        return pixel_weights_through(cell_edges, pixel_edges, openings, sigma)
    low, high = cell_edges[0], cell_edges[-1]
    inside = np.clip([[low, high]] if openings is None else openings, low, high)
    inside = inside[inside[:, 1] > inside[:, 0]]
    return pixel_weights_through(cell_edges, pixel_edges, inside, sigma, extend=True)


@dataclass
class _Scene:
    """Spectra under the slit, read from a synthesis file."""

    y_edges: np.ndarray             # arcsec along the slit, from the image centre
    names: List[str]                # entries of the file the spectra came from
    edges: List[np.ndarray]         # each entry's wavelength bin edges, in Angstrom
    radiance: List[np.ndarray]      # each entry's (image rows, n_wavelength), erg / (s cm2 sr cm)


def _slit_columns(x_edges: u.Quantity, slit_position: u.Quantity, slit_width: u.Quantity,
                  psf_across_slit: Optional[u.Quantity], extend: bool):
    """
    Image columns the slit takes light from, as a slice, and the weight of each.

    Raises ValueError if the slit is off the image.
    """
    slit_position = u.Quantity(slit_position)
    if not slit_position.isscalar:
        raise ValueError(f"slit_position must be one position, got {slit_position}.")
    x = _angle(x_edges)
    centre = _angle(slit_position[np.newaxis])[0]
    width = u.Quantity(slit_width).to_value(u.arcsec)
    sigma = (0.0 if psf_across_slit is None
             else _fwhm_to_sigma(u.Quantity(psf_across_slit).to_value(u.arcsec)))
    slit = np.array([centre - width / 2, centre + width / 2])
    across = _scene_weights(x, slit, sigma, extend)[0]
    columns = np.flatnonzero(across > 0)
    if columns.size == 0:
        raise ValueError(f"The slit at {slit_position} is off the image, which runs from "
                         f"{x_edges[0]} to {x_edges[-1]}.")
    columns = slice(columns[0], columns[-1] + 1)
    return columns, across[columns]


def _centred(y_edges: u.Quantity) -> np.ndarray:
    """Edges along the slit in arcsec, from the middle of the image."""
    y = _angle(y_edges)
    return y - 0.5 * (y[0] + y[-1])


def read_slit_spectra(path: str | Path, slit_position: u.Quantity, slit_width: u.Quantity,
                      psf_across_slit: Optional[u.Quantity] = None,
                      extend: bool = False) -> _Scene:
    """
    Spectra under the slit from a synthesis file, one per entry.

    Parameters
    ----------
    path : str or Path
        Synthesis file, from ECLIPSE or another code.
    slit_position : u.Quantity
        Position of the slit centre across the slit, in the file's x
        coordinates.
    slit_width : u.Quantity
        Slit width, as an angle.
    psf_across_slit : u.Quantity, optional
        FWHM of the telescope's blur across the slit. Default None, no blur.
    extend : bool, optional
        Take the Sun beyond the file's x edges to look like the edge cells,
        and the slit's light only from its part inside them. Default False,
        dark beyond.
    """
    from .atmosphere import _check_format, _open_to_read, _read_dataset
    from .synthesis_file import (EDGES, FORMAT_NAME, FORMAT_VERSION, RADIANCE_UNIT, UNITS,
                                 _synthesis_in)

    path = Path(path).expanduser()
    # One column at a time, as a band's spectrum is large.
    edges, radiance = {}, {}
    with _open_to_read(path, "synthesis") as f:
        _check_format(f, path, kind="synthesis", format_name=FORMAT_NAME,
                      format_version=FORMAT_VERSION)
        x_edges, y_edges = (_read_dataset(f, EDGES[axis], units=UNITS) for axis in ("x", "y"))
        columns, weights = _slit_columns(x_edges, slit_position, slit_width, psf_across_slit,
                                          extend)
        for column, weight in zip(range(columns.start, columns.stop), weights):
            synthesis = _synthesis_in(f, path, None, slice(column, column + 1))
            for name, line in synthesis.lines.items():
                # Skip converting spectra already in ECLIPSE's radiance unit,
                # which would copy a band's spectrum three times.
                values = (line.intensity.value if line.intensity.unit == RADIANCE_UNIT
                          else line.radiance().value)
                part = weight * values[:, 0, :]
                radiance[name] = radiance[name] + part if name in radiance else part
                edges[name] = _bin_edges(line.wavelength.to_value(u.Angstrom))
    return _Scene(y_edges=_centred(y_edges), names=list(radiance),
                  edges=list(edges.values()), radiance=list(radiance.values()))


def _scene_light(scene: _Scene, telescope, solid_angle: float) -> _Light:
    """
    Part of :func:`_rates` both CCDs share.

    Every spectrum's bins in one set of arrays, as a file can hold a
    spectrum for each of many thousand lines: their lower and upper edges
    and middles, and the photons per second per pixel per unit radiance in
    each bin.
    """
    sizes = [edges.size - 1 for edges in scene.edges]
    low = np.concatenate([edges[:-1] for edges in scene.edges]) if sizes else np.zeros(0)
    high = np.concatenate([edges[1:] for edges in scene.edges]) if sizes else np.zeros(0)
    middle = (low + high) / 2
    # Bin width in cm, through the pixel's solid angle.
    collected = solid_angle * (high - low) * 1e-8 * np.nan_to_num(
        photons_per_energy(telescope, middle * u.Angstrom).to_value(u.cm**2 / u.erg))
    offsets = np.concatenate([[0], np.cumsum(sizes)]).astype(int)
    return _Light(low, high, middle, collected, offsets)


@dataclass(frozen=True)
class _Light:
    """Bins of every spectrum of a scene; spectrum `i` holds `offsets[i]:offsets[i + 1]`."""
    low: np.ndarray
    high: np.ndarray
    middle: np.ndarray
    collected: np.ndarray
    offsets: np.ndarray


# Most bins, and most values of light (image rows times bins), laid onto the
# rows in one pass. Each bin's blurred light reaches a few tens of rows, so a
# pass holds a few hundred MB of working arrays.
_PASS_BINS = 2**17
_PASS_SIZE = 2**24

# Most threads laying passes onto the rows. More gained little on a frame of
# 163,000 lines, as reading the file runs in one thread, and each holds a pass.
_MOST_THREADS = 8


def _passes(sizes: list, n_image_rows: int):
    """
    Groups of neighbouring spectra, as (first, stop) indices, to lay onto the rows together.

    Each group holds at most `_PASS_BINS` bins and `_PASS_SIZE` values of
    light, or one spectrum that is larger. Laying many small spectra at once
    saves the work each pass repeats.
    """
    limit = max(1, min(_PASS_BINS, _PASS_SIZE // max(n_image_rows, 1)))
    first, count = 0, 0
    for index, size in enumerate(sizes):
        if index > first and count + size > limit:
            yield first, index
            first, count = index, 0
        count += size
    if sizes:
        yield first, len(sizes)


def _onto_rows(low, high, middle, collected, radiance, row_edges, sigma, box) -> list:
    """
    Light of a group of spectra in each row, and the same divided by each
    photon's wavelength and by its square. Rows in the order of `row_edges`.
    """
    onto_rows = light_onto_pixels(low, high, row_edges, sigma, box)   # (rows, bins)
    light = radiance * collected
    return [(onto_rows @ (light / middle**power).T).T for power in (0, 1, 2)]


def _in_threads(function, arguments, workers: int):
    """
    Results of `function` on each item of `arguments`, in order.

    At most `workers` items are prepared or running at once. Each result
    taken lets the next item start.
    """
    arguments = iter(arguments)
    with ThreadPoolExecutor(workers) as pool:
        running = collections.deque(pool.submit(function, *item)
                                    for item in itertools.islice(arguments, workers))
        while running:
            result = running.popleft().result()
            for item in itertools.islice(arguments, 1):
                running.append(pool.submit(function, *item))
            yield result


def _rates(scene: _Scene, light: _Light, focal_plane: FocalPlane_SWC, ccd: str, telescope,
           det, slit_width: u.Quantity, blur: Optional[str],
           n_workers: int = 1) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Photons per second in each row of one CCD from each image row under the slit.

    Each wavelength sample covers the bin halfway to its neighbours. The
    bin's light is spread evenly over it, blurred by the spectral response
    and integrated over the rows, in photons at the bin's wavelength.
    Wavelengths outside the throughput tables give no light.

    Many small spectra, as from a file of every line in a band, are laid in
    groups by up to `n_workers` threads, at most `_MOST_THREADS`, 0 for one
    per CPU. The groups are added in the same order for any number of
    threads.

    Returns
    -------
    photons, per_wavelength, per_square : np.ndarray
        `(n_image_rows, n_rows)`: photons per second per pixel, and the same
        divided by each photon's wavelength in Angstrom and by its square,
        for the mean and root mean square photon energies.
    """
    row_edges, order = _sorted_rows(focal_plane, ccd)
    n_image_rows = scene.y_edges.size - 1
    groups = list(_passes(list(np.diff(light.offsets)), n_image_rows))

    def inputs():
        for first, stop in groups:
            bins = slice(light.offsets[first], light.offsets[stop])
            radiance = (scene.radiance[first] if stop == first + 1
                        else np.concatenate(scene.radiance[first:stop], axis=1))
            middle = light.middle[bins]
            if blur is None:
                sigma = box = 0.0
            else:
                sigma, box = _response(focal_plane, ccd, None, telescope, det, slit_width, blur,
                                       middle)
            yield (light.low[bins], light.high[bins], middle, light.collected[bins], radiance,
                   row_edges, sigma, box)

    # Threads only for groups of bounded size, so a few large spectra, such
    # as a band's, are laid one at a time and held one at a time.
    bounded = all(n_image_rows * (light.offsets[stop] - light.offsets[first]) <= _PASS_SIZE
                  for first, stop in groups)
    n_workers = usable_cpus() if n_workers <= 0 else n_workers
    n_workers = min(n_workers, _MOST_THREADS, len(groups)) if bounded else 1
    parts = (_in_threads(_onto_rows, inputs(), n_workers) if n_workers > 1
             else (_onto_rows(*item) for item in inputs()))
    # Summed in the order of row_edges, and put in the CCD's row order once.
    sums = [np.zeros((n_image_rows, focal_plane.n_rows)) for _ in range(3)]
    for part in parts:
        for total, value in zip(sums, part):
            total += value
    totals = tuple(np.zeros_like(total) for total in sums)
    for total, value in zip(totals, sums):
        total[:, order] = value
    first, last = focal_plane.lit_rows(ccd)
    for total in totals:
        total[:, :first] = 0.0
        total[:, last + 1:] = 0.0
    return totals


@dataclass
class FullFrame:
    """
    Full-CCD frame of both SW CCDs, at one slit position.

    The dict attributes are keyed by CCD, `"left"` and `"right"`.

    Attributes
    ----------
    rate : dict
        EUV photons per second reaching each image pixel, (n_rows, n_columns).
    photons : dict
        EUV photons in each pixel, including the parallel overscan rows. The
        mean if `noise` was off. Visible stray light is not among them, as
        it is added to the electrons.
    dn : dict
        Frame as read out, in DN: the prescan, image and overscan of each
        output, (n_rows + parallel overscan, samples per row). NaN in rows
        outside the read-out windows.
    wavelength : dict
        Wavelength each image row records.
    photon_wavelength : dict
        Wavelength of the mean energy of the EUV photons in each pixel,
        including the parallel overscan rows. Sets the electrons they free.
    photon_rms_wavelength : dict
        Wavelength of the root mean square energy of the same photons. Sets
        how far their electrons spread.
    exposure : u.Quantity
    slit_position, slit_width : u.Quantity
    settings : dict
        Options the frame was made with, including `vis_sl`, the prescan and
        overscan sizes in `dn`, and the read-out `windows` and `dump_rows`.
    field_angle : dict
        Angle along the slit of each image column from the slit centre,
        positive toward solar north in nominal observations. Columns count
        from the left output, so on the left CCD the angle falls with column
        number. Default from a `FocalPlane_SWC` with the columns of `rate`.
    """

    rate: Dict[str, np.ndarray]
    photons: Dict[str, np.ndarray]
    dn: Dict[str, np.ndarray]
    wavelength: Dict[str, u.Quantity]
    photon_wavelength: Dict[str, u.Quantity]
    photon_rms_wavelength: Dict[str, u.Quantity]
    exposure: u.Quantity
    slit_position: u.Quantity
    slit_width: u.Quantity
    settings: dict = field(default_factory=dict)
    field_angle: Dict[str, u.Quantity] = field(default_factory=dict)

    def __post_init__(self):
        self.field_angle = dict(self.field_angle)
        for ccd, rate in self.rate.items():
            if ccd not in self.field_angle:
                focal_plane = FocalPlane_SWC(n_columns=np.shape(rate)[1])
                self.field_angle[ccd] = focal_plane.field_angle(
                    np.arange(focal_plane.n_columns), ccd)


def lay_out_register(image_dn: np.ndarray, det, noise: bool = True,
                     overscan_dn: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Frame samples as the two outputs read them, with prescan and overscan.

    Across the CCD, a row is: left prescan, first half of the image, left
    overscan, right overscan, second half of the image, right prescan
    (`ReadoutSequence`). The prescan samples read only read noise. So do
    the overscan samples unless `overscan_dn` is given: the light and dark
    charge the serial register carries past the image,
    `(n_rows, 2 * serial_overscan)` in that order. The serial register's
    own dark current is not modelled.
    """
    n_rows, n_columns = image_dn.shape
    half = (n_columns + 1) // 2
    prescan, overscan = det.serial_prescan, det.serial_overscan
    empty = np.zeros((n_rows, 2 * (prescan + overscan)))
    blank = digitise(detect(empty, np.full(n_rows, 200.0) * u.AA, 0.0 * u.s, det,
                            noise=noise), det)
    pieces = np.split(blank, np.cumsum([prescan, overscan, overscan]), axis=1)
    if overscan_dn is not None:
        if np.shape(overscan_dn) != (n_rows, 2 * overscan):
            raise ValueError(f"overscan_dn must be shaped {(n_rows, 2 * overscan)}, got "
                             f"{np.shape(overscan_dn)}.")
        pieces[1], pieces[2] = overscan_dn[:, :overscan], overscan_dn[:, overscan:]
    return np.concatenate([pieces[0], image_dn[:, :half], pieces[1], pieces[2],
                           image_dn[:, half:], pieces[3]], axis=1)


def _register_columns(n_columns: int, det) -> Tuple[np.ndarray, np.ndarray]:
    """Samples of the image columns and of the serial overscan in a row from `lay_out_register`."""
    half = (n_columns + 1) // 2
    prescan, overscan = det.serial_prescan, det.serial_overscan
    image = np.concatenate([np.arange(prescan, prescan + half),
                            np.arange(prescan + half + 2 * overscan,
                                      prescan + 2 * overscan + n_columns)])
    return image, np.arange(prescan + half, prescan + half + 2 * overscan)


def _stray_light_photons(visible_rate: float, focal_plane: FocalPlane_SWC, ccd: str,
                         exposure: u.Quantity, sequence: ReadoutSequence):
    """
    Mean visible stray light photons in each pixel of one CCD.

    `visible_rate` photons per second reach every pixel of the rows the
    baffle leaves lit. They are collected and carried down the columns and
    along the serial register as the EUV light is, during the exposure and,
    without a shutter, during the clear and read-out.

    Returns
    -------
    image : np.ndarray
        `(n_rows + parallel_overscan_rows, n_columns)`.
    overscan : np.ndarray or None
        Photons whose charge the serial register carries into its overscan,
        `(n_rows + parallel_overscan_rows, 2 * serial_overscan)`, or None
        with `cte_serial` 1 or no serial overscan.
    """
    rate = np.zeros((focal_plane.n_rows, focal_plane.n_columns))
    first, last = focal_plane.lit_rows(ccd)
    rate[first:last + 1] = visible_rate
    carried = _column_transfer(focal_plane.n_rows, exposure, sequence)(rate)
    if sequence.cte_serial != 1 and sequence.serial_overscan:
        return _along_register(carried, sequence, overscan=sequence.serial_overscan)
    return _along_register(carried, sequence), None


def _detected_visible(photons: np.ndarray, det, noise: bool,
                      common_random_numbers: bool) -> np.ndarray:
    """
    Electrons from visible photons with mean `photons`, one per detected photon.

    As in `eclipse.radiometric.add_visible_stray_light`, the photons are a
    Poisson draw, and each is detected with probability `det.qe_vis`.
    """
    if not noise:
        return photons * det.qe_vis
    if common_random_numbers:
        return _binomial_inverse_transform(_poisson_inverse_transform(photons),
                                           det.qe_vis).astype(float)
    return np.random.binomial(np.random.poisson(photons), det.qe_vis).astype(float)


# Arguments of `full_ccd_frame` that a `Simulation` sets.
_FROM_SIMULATION = ("slit_width", "psf", "spectral_psf", "noise", "psf_boundary",
                    "slit_mask", "vis_sl")

# `Simulation` fields a frame ignores. The `exposure` argument replaces
# `expos`, and the wavelengths come from the focal plane.
_IGNORED_SIMULATION_FIELDS = ("expos", "n_iter", "ncpu", "focal_plane_dispersion")

# Fields not checked one by one; the pinhole settings are checked through
# `enable_pinholes`.
_UNCHECKED_FIELDS = frozenset(_FROM_SIMULATION + _IGNORED_SIMULATION_FIELDS
                              + ("pinhole_sizes", "pinhole_positions",
                                 "pinhole_positions_spectral", "pinhole_wavelengths",
                                 "pinhole_visible_wavelength"))


def _same(a, b) -> bool:
    """Whether `a` and `b` are equal and of one shape, False if they cannot be compared."""
    try:
        return np.shape(a) == np.shape(b) and bool(np.all(a == b))
    except (TypeError, ValueError):
        return False


def _field_default(f: dataclasses.Field):
    """Default of a dataclass field, or `dataclasses.MISSING` if it has none."""
    if f.default is not dataclasses.MISSING:
        return f.default
    if f.default_factory is not dataclasses.MISSING:
        return f.default_factory()
    return dataclasses.MISSING


def _settings_from_simulation(sim: Simulation, given: Dict[str, object],
                              exposure: u.Quantity) -> dict:
    """
    Slit, PSF and noise settings for `full_ccd_frame` from a `Simulation`.

    `given` holds the arguments the call typed out. Raises TypeError if
    `sim` is not a `Simulation`, and one ValueError listing every given
    argument that differs from `sim` and every setting in `sim` the frame
    does not model, including fields a subclass adds. Warns if `sim.expos`
    differs from both its 1 s default and `exposure`.
    """
    from .pinhole_diffraction import _pinholes_on

    if not isinstance(sim, Simulation):
        raise TypeError(f"sim must be a Simulation, got {type(sim).__name__}.")
    problems = [f"{name} is {value!r} here and {getattr(sim, name)!r} in sim"
                for name, value in given.items() if not _same(value, getattr(sim, name))]
    # Defaults of `Simulation` itself, so a subclass cannot hide a setting by
    # changing its default.
    base = {f.name: f for f in dataclasses.fields(Simulation)}
    for f in dataclasses.fields(sim):
        name, value = f.name, getattr(sim, f.name)
        if name in _UNCHECKED_FIELDS:
            continue
        if name not in base:
            problems.append(f"{name}: the frame does not know this setting")
        elif name == "instrument":
            if str(value).upper() != "SWC":
                problems.append(f"instrument {value!r}: a frame is of SWC")
        elif name == "enable_pinholes":
            if _pinholes_on(sim):
                problems.append("enable_pinholes: the frame does not model pinholes in the "
                                "filter")
        elif not _same(value, _field_default(base[name])):
            problems.append(f"{name} {value!r}: the frame does not model it")
    if problems:
        raise ValueError("full_ccd_frame cannot take these settings: " + "; ".join(problems)
                         + ".")
    if not _same(sim.expos, _field_default(base["expos"])) and not _same(sim.expos, exposure):
        warnings.warn(f"The frame's exposure is {exposure}, from exposure; sim.expos, "
                      f"{sim.expos}, is not used.", UserWarning, stacklevel=3)
    return {name: getattr(sim, name) for name in _FROM_SIMULATION}


def _taking_simulation(function):
    """
    `function`, with its settings filled in from its `sim` argument first.

    Binding the call to the signature shows which arguments were typed out,
    which the function itself cannot tell from those left at their defaults.
    """
    signature = inspect.signature(function)

    @functools.wraps(function)
    def taking_simulation(*args, **kwargs):
        given = signature.bind(*args, **kwargs).arguments
        sim = given.get("sim")
        # Without an exposure the body raises its own error, which comes first.
        if sim is None or given.get("exposure") is None:
            return function(*args, **kwargs)
        typed = {name: given[name] for name in _FROM_SIMULATION if name in given}
        kwargs.update(_settings_from_simulation(sim, typed, given.get("exposure")), sim=None)
        return function(*args, **kwargs)

    return taking_simulation


def _readout_sequence(det, windows, dump_rows) -> ReadoutSequence:
    """Read-out of the frame, with `windows` and `dump_rows` checked against the CCD."""
    given = windows
    try:
        windows = [] if windows is None else [tuple(window) for window in windows]
    except TypeError:
        windows = None
    if windows is None or any(
            len(window) != 2 or not all(isinstance(row, (int, np.integer))
                                        and not isinstance(row, bool) for row in window)
            or not 0 <= window[0] <= window[1] < det.n_rows for window in windows):
        raise ValueError(f"windows are ranges of rows read out, each two rows from 0 to "
                         f"{det.n_rows - 1}, the first no later than the last, such as "
                         f"[(400, 520)]; got {given!r}.")
    if dump_rows is not None and (isinstance(dump_rows, bool)
                                  or not isinstance(dump_rows, (int, np.integer))
                                  or dump_rows < 0):
        raise ValueError(f"dump_rows is a number of row transfers, a whole number, zero or "
                         f"more; got {dump_rows!r}.")
    return ReadoutSequence.from_detector(det, windows=[(int(a), int(b)) for a, b in windows],
                                         dump_rows=None if dump_rows is None else int(dump_rows))


@_taking_simulation
def full_ccd_frame(synthesis_path: str | Path, lines: Optional[BandLines] = None,
                   slit_position: Optional[u.Quantity] = None,
                   exposure: Optional[u.Quantity] = None, *,
                   slit_width: u.Quantity = 0.2 * u.arcsec,
                   det=None, telescope=None, focal_plane: Optional[FocalPlane_SWC] = None,
                   psf: bool = True, spectral_psf: str = "quadrature",
                   continuum: Optional[Tuple[u.Quantity, np.ndarray, np.ndarray]] = None,
                   noise: bool = True, n_workers: int = 0,
                   sim: Optional[Simulation] = None,
                   psf_boundary: str = "replicate", slit_mask: bool = False,
                   windows: Optional[Sequence[Tuple[int, int]]] = (),
                   dump_rows: Optional[int] = None,
                   common_random_numbers: bool = False,
                   vis_sl: u.Quantity = 0 * u.photon / (u.s * u.cm**2)) -> FullFrame:
    """
    Full-CCD frame of the SW camera from the spectra of a synthesis file.

    Every entry of the file is laid onto both CCDs, and the entries are
    added. Give `slit_position` and `exposure` by name.

    Parameters
    ----------
    synthesis_path : str or Path
        Synthesis file, from ECLIPSE or another code.
    lines : BandLines, optional
        Deprecated. Every line in the band, from
        `eclipse.band.band_contribution_functions`, to compute the band's
        spectrum from the emission measure an ECLIPSE synthesis file keeps,
        in place of the file's own spectra. Synthesise the band into the
        file instead, with `synthesise-spectra --band`.
    slit_position : u.Quantity
        Position of the slit centre across the slit, in the file's x
        coordinates. Along the slit, the image centre is at the slit centre.
    exposure : u.Quantity
        Exposure time.
    slit_width : u.Quantity, optional
        Default 0.2 arcsec.
    det, telescope : optional
        Default `Detector_SWC()` and `Telescope_EUVST()`.
    focal_plane : FocalPlane_SWC, optional
        Default `FocalPlane_SWC.from_detector(det)`. Its `dispersion`,
        `wavelength_offset`, `lit_band` and `slit_image_tilt` must be the
        detector's.
    psf : bool, optional
        Blur with the telescope's PSF along the slit and in wavelength, and
        across the slit if the telescope gives that. Default True.
    spectral_psf : str, optional
        `"quadrature"` (default) or `"convolution"`, as in the configuration.
    continuum : tuple, optional
        Deprecated, and only with `lines`. Continuum per unit emission
        measure: wavelengths, free-free and free-bound emission (nT,
        n_wavelength) and two-photon emission (nN, nT, n_wavelength), as
        returned by `eclipse.continuum.compute_continuum_fiasco` on the
        grids of `lines`. Synthesise the continuum into the file instead,
        with `synthesise-spectra --continuum`.
    noise : bool, optional
        If False, every random draw is replaced by its mean. Default True.
    n_workers : int, optional
        Threads laying the spectra onto the rows, at most 8, and with
        `lines` the processes computing the band's spectrum. Default 0 uses
        every CPU this process may use.
    sim : Simulation, optional
        Source of `slit_width`, `psf`, `spectral_psf`, `noise`,
        `psf_boundary`, `slit_mask` and `vis_sl`. Any of these also given
        here must agree with it, even at its default. A `Simulation` has the
        PSF off unless made with `psf=True`. Its `expos`, `n_iter` and
        `ncpu` are not used, nor the pinhole settings with pinholes off.
        Default None.
    psf_boundary : str, optional
        What the PSF brings in from beyond the edges of the synthesis, as
        in a run. `"replicate"` (default) takes the Sun there to look like
        the edge cells. Each column and the slit then get light only over
        their part inside the scene, so a uniform scene gives every column
        inside it the same light and the columns beyond none. `"zero"` takes
        the Sun there as dark, so the end columns get up to about a third
        less light, which the blur carries to the columns just beyond.
        Keyword only.
    slit_mask : bool, optional
        Block the light beyond the ends of the slit and behind its
        fiducials, from `telescope.slit_openings`, as in a run. The slit
        centre is the middle column and the middle of the scene. The blur
        along the slit comes first, so a column partly behind a fiducial
        gets the light on its open part. Default False. Keyword only.
    windows : sequence of tuple of int, optional
        Rows read out, as inclusive ranges such as `[(400, 520)]`, on both
        CCDs. The other rows are dumped, which shortens the read-out and its
        smear, and their DN are NaN.
        :func:`eclipse.readout.windows_from_wavelengths` gives the rows of
        wavelength ranges. Default every row. Keyword only.
    dump_rows : int, optional
        Row transfers that clear the image area before the exposure.
        Default a whole CCD. Keyword only.
    common_random_numbers : bool, optional
        Use one random value per pixel for each noise draw. Frames that
        differ only in their light, such as with and without the shutter,
        then share their noise. Seed NumPy with the same value before each
        frame. Slower. Default False. Keyword only.
    vis_sl : u.Quantity, optional
        Visible stray light before the filter, in photons per second per
        cm2, as `Simulation.vis_sl`. It passes the filter's
        `visible_light_throughput` and falls evenly on every pixel of the
        rows the baffle leaves lit, during the exposure and, without a
        shutter, during the clear and read-out. Each photon is detected
        with probability `det.qe_vis` and frees one electron. It is added
        to the electrons, so `photons` and the photon wavelengths hold the
        EUV light alone. It is drawn after the rest of the frame, so with
        `common_random_numbers` the rest of the noise is that of the frame
        without it. Default 0. Keyword only.

    Returns
    -------
    FullFrame
        The synthesis's y is taken to increase towards solar north. Each
        CCD's columns count from its left output: from the north end of the
        slit on the left CCD, and from the south end on the right CCD (see
        `FullFrame.field_angle`).

    Raises
    ------
    TypeError
        If `slit_position` or `exposure` is missing, or `sim` is not a
        `Simulation`.
    ValueError
        Among others: if `exposure` or `slit_width` is not above zero,
        `psf_boundary` is not `"replicate"` or `"zero"`, `spectral_psf` is
        not `"quadrature"` or `"convolution"`, `slit_mask` is on
        and the telescope does not give the slit's openings for this slit
        width, the slit is off the synthesis, or `focal_plane` does not
        match `det` or has a tilted slit image. With `sim`, if an argument
        given differs from the `Simulation`, or the `Simulation` asks for
        something the frame does not model: an
        instrument other than SWC, pinholes, or a field a subclass adds.
        One error lists every such setting. Also if a window is not two
        rows on the CCD, the first no later than the last, `dump_rows` is
        not a whole number, zero or more, or `vis_sl` is not a photon flux,
        zero or more.

    Warns
    -----
    FutureWarning
        If `lines` is given.
    UserWarning
        If `sim.expos` differs from both 1 s, its default, and `exposure`,
        which is used.
    """
    from .config import Detector_SWC, Telescope_EUVST
    from .continuum import is_continuum

    if lines is not None and not isinstance(lines, BandLines):
        raise TypeError("Give slit_position and exposure by name, as in "
                        "full_ccd_frame(path, slit_position=..., exposure=...).")
    if slit_position is None or exposure is None:
        raise TypeError("full_ccd_frame needs a slit_position and an exposure.")
    if continuum is not None and lines is None:
        raise ValueError("continuum goes with lines, and both are deprecated: a frame holds "
                         "the spectra in the synthesis file, so synthesise the continuum "
                         "into it with synthesise-spectra --continuum.")
    if lines is not None:
        warnings.warn(
            "The lines and continuum arguments of full_ccd_frame are deprecated and will be "
            "removed in a future release. A frame holds the spectra in the synthesis file: "
            "synthesise the band into it with synthesise-spectra --band, or make the frame "
            "from a run file, and leave these arguments out.", FutureWarning, stacklevel=3)
    if not (isinstance(psf_boundary, str) and psf_boundary in ("replicate", "zero")):
        raise ValueError(f"psf_boundary must be 'replicate' or 'zero', got {psf_boundary!r}.")
    if not (isinstance(spectral_psf, str) and spectral_psf in ("quadrature", "convolution")):
        raise ValueError(f"spectral_psf must be 'quadrature' or 'convolution', got "
                         f"{spectral_psf!r}.")
    extend = psf_boundary == "replicate"
    if slit_mask not in (True, False):
        raise ValueError(f"slit_mask must be True or False, got {slit_mask!r}.")
    det = Detector_SWC() if det is None else det
    telescope = Telescope_EUVST() if telescope is None else telescope
    focal_plane = FocalPlane_SWC.from_detector(det) if focal_plane is None else focal_plane
    for name, value, unit in (("exposure", exposure, u.s), ("slit_width", slit_width, u.arcsec)):
        value = u.Quantity(value)
        if not (value.isscalar and value.unit.is_equivalent(unit) and np.isfinite(value.value)
                and value.value > 0):
            raise ValueError(f"{name} must be a finite {unit.physical_type} above zero, got "
                             f"{value}.")
    vis_sl = u.Quantity(vis_sl)
    flux = u.photon / (u.s * u.cm**2)
    if not (vis_sl.isscalar and vis_sl.unit.is_equivalent(flux) and np.isfinite(vis_sl.value)
            and vis_sl.value >= 0):
        raise ValueError(f"vis_sl must be a finite photon flux, zero or more, such as "
                         f"1e4 photon / (s cm2), got {vis_sl}.")
    vis_sl = vis_sl.to(flux)
    openings = _openings_along_the_slit(telescope, slit_width) if slit_mask else None
    sequence = _readout_sequence(det, windows, dump_rows)
    if (focal_plane.n_rows, focal_plane.n_columns) != (det.n_rows, det.n_columns):
        raise ValueError(
            f"The focal plane has {focal_plane.n_rows} rows and {focal_plane.n_columns} "
            f"columns and the detector {det.n_rows} and {det.n_columns}; they must match.")
    if any(value != 0.0 for value in focal_plane.slit_image_tilt):
        raise ValueError("The slit's image is tilted, so each column's rows have their own "
                         "wavelengths, which this frame does not yet work out.")
    differ = [name for name in _FOCAL_PLANE_SETTINGS
              if not _same_setting(getattr(det, name), getattr(focal_plane, name))]
    if differ:
        raise ValueError(
            f"The detector and the focal plane give different {', '.join(differ)}. Set them on "
            f"the detector, Detector_SWC, and leave out focal_plane, or make it with "
            f"FocalPlane_SWC.from_detector(det).")
    across = across_slit_fwhm(telescope) if psf else None
    if lines is None:
        scene = read_slit_spectra(synthesis_path, slit_position, slit_width, across, extend)
    else:
        scene = _band_scene(synthesis_path, lines, continuum, slit_position, slit_width,
                            across, extend, n_workers)

    # Along the slit: weight of each image row in each detector column. The
    # middle column, the middle of the scene and the slit's centre are at 0.
    columns = np.arange(focal_plane.n_columns + 1) - 0.5
    column_edges = focal_plane.field_angle(columns).to_value(u.arcsec)
    sigma = (_fwhm_to_sigma(spatial_psf_fwhm(telescope, det))
             * focal_plane.plate_scale.to_value(u.arcsec) if psf else 0.0)
    along = _scene_weights(scene.y_edges, column_edges, sigma, extend,
                           openings)                                # (columns, image rows)

    blur = spectral_psf if psf else None
    solid_angle = pixel_solid_angle(focal_plane, slit_width).to_value(u.sr)
    totals = tuple({} for _ in range(3))
    light = _scene_light(scene, telescope, solid_angle)
    for ccd in CCDS:
        parts = _rates(scene, light, focal_plane, ccd, telescope, det, u.Quantity(slit_width),
                       blur, n_workers)
        for total, part in zip(totals, parts):
            total[ccd] = along @ part                               # (columns, rows)
    rate, per_wavelength, per_square = totals
    # Count each CCD's columns from its left output, as the camera reads them.
    for ccd in CCDS:
        if focal_plane.field_angle(1, ccd) < focal_plane.field_angle(0, ccd):
            for total in totals:
                total[ccd] = total[ccd][::-1].copy()

    dark = dark_current_time(exposure, sequence, focal_plane.n_rows)
    # Each sample's share of its row's dark charge along the serial register.
    dark_image, dark_overscan = serial_dark_shares(sequence, focal_plane.n_columns)
    dark_time = dark[:, np.newaxis] * dark_image
    rows = np.arange(focal_plane.n_rows)
    unread = ~sequence.is_read(focal_plane.n_rows)
    draw = _poisson_inverse_transform if common_random_numbers else np.random.poisson
    frame = {"rate": {}, "photons": {}, "dn": {}, "wavelength": {}, "photon_wavelength": {},
             "photon_rms_wavelength": {}, "field_angle": {}}
    # Each CCD's electrons in the image and serial overscan, for the stray light.
    detected = {}
    for ccd in CCDS:
        image_rate = rate[ccd].T                                          # (rows, columns)
        wavelength = focal_plane.wavelength(rows, ccd)
        # Wavelengths of the mean and root mean square photon energies in
        # each pixel; an unlit pixel keeps its row's.
        own = np.broadcast_to(wavelength.to_value(u.Angstrom)[:, np.newaxis], image_rate.shape)
        lit = image_rate > 0
        reaching = np.divide(image_rate, per_wavelength[ccd].T, out=np.array(own, dtype=float),
                             where=lit & (per_wavelength[ccd].T > 0)) * u.Angstrom
        reaching_rms = np.sqrt(np.divide(image_rate, per_square[ccd].T,
                                         out=np.array(own, dtype=float) ** 2,
                                         where=lit & (per_square[ccd].T > 0))) * u.Angstrom
        overscan = None
        if sequence.cte_serial != 1:
            # Charge left in the serial register reaches the overscan; one
            # transfer gives both.
            (photons, mean_wavelength, rms_wavelength), overscan = (
                expose_with_serial_overscan_with_wavelengths(
                    image_rate, reaching, exposure, sequence, rms_wavelength=reaching_rms))
        else:
            photons, mean_wavelength, rms_wavelength = expose_with_wavelengths(
                image_rate, reaching, exposure, sequence, rms_wavelength=reaching_rms)
        drawn = draw(photons).astype(float) if noise else photons
        electrons = detect(drawn, mean_wavelength, dark_time, det, noise=noise,
                           rms_wavelength=rms_wavelength,
                           common_random_numbers=common_random_numbers)
        overscan_dn = trail_electrons = None
        if overscan is not None:
            trail, trail_wavelength, trail_rms = overscan
            trail = draw(trail).astype(float) if noise else trail
            trail_electrons = detect(trail, trail_wavelength,
                                     dark[:, np.newaxis] * dark_overscan, det, noise=noise,
                                     rms_wavelength=trail_rms,
                                     common_random_numbers=common_random_numbers)
            overscan_dn = digitise(trail_electrons, det)
        detected[ccd] = electrons, trail_electrons
        frame["rate"][ccd] = image_rate
        frame["photons"][ccd] = drawn
        dn = lay_out_register(digitise(electrons, det), det, noise=noise,
                              overscan_dn=overscan_dn)
        # Rows outside the windows are dumped, not read.
        dn[unread] = np.nan
        frame["dn"][ccd] = dn
        frame["wavelength"][ccd] = wavelength
        frame["photon_wavelength"][ccd] = mean_wavelength
        frame["photon_rms_wavelength"][ccd] = rms_wavelength
        frame["field_angle"][ccd] = focal_plane.field_angle(np.arange(focal_plane.n_columns),
                                                            ccd)
    visible_rate = _visible_stray_light_rate(vis_sl, det, telescope).to_value(
        u.photon / (u.s * u.pixel))
    if visible_rate > 0:
        # Drawn after the rest of the frame, whose draws are then those of the
        # frame without stray light.
        image_samples, overscan_samples = _register_columns(focal_plane.n_columns, det)
        for ccd in CCDS:
            electrons, trail_electrons = detected[ccd]
            image, trail = _stray_light_photons(visible_rate, focal_plane, ccd, exposure,
                                                sequence)
            dn = frame["dn"][ccd]
            dn[:, image_samples] = digitise(
                electrons + _detected_visible(image, det, noise, common_random_numbers), det)
            if trail is not None:
                dn[:, overscan_samples] = digitise(
                    trail_electrons + _detected_visible(trail, det, noise,
                                                        common_random_numbers), det)
            dn[unread] = np.nan
    return FullFrame(**frame, exposure=u.Quantity(exposure),
                     slit_position=u.Quantity(slit_position), slit_width=u.Quantity(slit_width),
                     settings={"psf": bool(psf), "spectral_psf": spectral_psf,
                               "noise": bool(noise), "psf_boundary": psf_boundary,
                               "slit_mask": bool(slit_mask),
                               "continuum": any(is_continuum(name) or name == "continuum"
                                                for name in scene.names),
                               "spectra": list(scene.names),
                               "serial_prescan": det.serial_prescan,
                               "serial_overscan": det.serial_overscan,
                               "parallel_overscan_rows": det.parallel_overscan_rows,
                               "windows": [list(window) for window in sequence.windows],
                               "dump_rows": sequence.dump_rows,
                               "common_random_numbers": bool(common_random_numbers),
                               "vis_sl": vis_sl})


FRAME_FORMAT = "eclipse-full-ccd-frame"


def write_full_frame(frame: FullFrame, path: str | Path) -> Path:
    """
    Write a full-CCD frame to an HDF5 file.

    The root attributes hold the settings, each quantity with its unit in
    `<name>_unit`, including the prescan and
    overscan sizes in `dn` (`serial_prescan`, `serial_overscan` and
    `parallel_overscan_rows`), the rows read out and the clear (`windows`,
    an array of first and last rows, empty for every row, and `dump_rows`),
    and the ECLIPSE version and git commit that wrote the file
    (`software_version` and `git_commit_id`). The dataset
    `spectra` names the synthesis file entries in the frame. Groups `left`
    and `right` hold these datasets, each with its unit:

    - `dn`: frame as read out, with its prescan and overscan.
    - `photons` and `rate`.
    - `wavelength`: wavelength each image row records.
    - `field_angle`: angle along the slit of each image column, positive
      towards solar north in nominal observations.
    - `photon_wavelength` and `photon_rms_wavelength`: wavelengths of the
      mean and root mean square energies of each pixel's photons.

    Parameters
    ----------
    frame : FullFrame
        Frame to write.
    path : str or Path
        File to write. An existing file is replaced.

    Returns
    -------
    Path
        File written.
    """
    from .atmosphere import _replacing

    path = Path(path).expanduser()
    with _replacing(path) as partial, h5py.File(partial, "w") as f:
        f.attrs["format"] = FRAME_FORMAT
        f.attrs["software_version"] = _get_software_version()
        f.attrs["git_commit_id"] = get_git_commit_id()
        for name in ("exposure", "slit_position", "slit_width"):
            value = getattr(frame, name)
            f.attrs[name] = value.value
            f.attrs[f"{name}_unit"] = str(value.unit)
        for key, value in frame.settings.items():
            if key == "windows":
                value = np.asarray(value, dtype=np.int64).reshape(-1, 2)
            if isinstance(value, u.Quantity):
                f.attrs[f"{key}_unit"] = str(value.unit)
                value = value.value
            if key != "spectra":
                f.attrs[key] = value
        # A file can hold more entries than an attribute has room for.
        f.create_dataset("spectra", data=list(frame.settings.get("spectra", [])),
                         dtype=h5py.string_dtype())
        for ccd in CCDS:
            group = f.create_group(ccd)
            for name, data, unit in (("dn", frame.dn[ccd], "DN"),
                                     ("photons", frame.photons[ccd], "photon"),
                                     ("rate", frame.rate[ccd], "photon / s"),
                                     ("wavelength", frame.wavelength[ccd].to_value(u.AA),
                                      "Angstrom"),
                                     ("field_angle", frame.field_angle[ccd].to_value(u.arcsec),
                                      "arcsec"),
                                     ("photon_wavelength",
                                      frame.photon_wavelength[ccd].to_value(u.AA), "Angstrom"),
                                     ("photon_rms_wavelength",
                                      frame.photon_rms_wavelength[ccd].to_value(u.AA),
                                      "Angstrom")):
                group.create_dataset(name, data=data, compression="gzip")
                group[name].attrs["unit"] = unit
    return path
