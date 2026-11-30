"""The atmosphere file, the HDF5 input to the synthesis.

A flat contribution function stands in for fiasco, so a cell's intensity
is its emission measure.
"""
import sys
import types

import astropy.constants as const
import astropy.units as u
import h5py
import numpy as np
import pytest
from plasmapy.particles import standard_atomic_weight

from eclipse import synthesis
from eclipse.atmosphere import (
    Atmosphere,
    edges_from_centres,
    main as eclipse_atmosphere,
    mass_per_electron,
    mass_per_electron_from_abundances,
    read_atmosphere,
    write_atmosphere,
)
from eclipse.synthesis import (
    along_line_of_sight,
    apply_cube_cropping,
    create_atmosphere_ndcube,
    load_cube,
)
from eclipse.synthesis_file import load_synthesis

LINE = "Fe12_195.1190"
REST = 195.119 * u.Angstrom
TEMPERATURE = 1.0e6 * u.K
ELECTRON_DENSITY = 1.0e9 / u.cm**3
MASS_PER_ELECTRON = 1.29
SHAPE = (6, 5, 4)  # (nz, ny, nx)
SPACING = {"x": 0.1 * u.Mm, "y": 0.15 * u.Mm, "z": 0.05 * u.Mm}
# Six z cells, and four x cells around zero, of growing size.
STRETCHED_Z = np.array([0.0, 0.05, 0.2, 0.45, 0.8, 1.25, 1.75]) * u.Mm
STRETCHED_X = np.array([-0.25, -0.15, -0.05, 0.1, 0.3]) * u.Mm


def _edges(shape=SHAPE, spacing=SPACING):
    """Cell edges with x and y centred on zero and the bottom cell centred on z = 0."""
    nz, ny, nx = shape
    return {
        "x_edges": (np.arange(nx + 1) - nx / 2) * spacing["x"],
        "y_edges": (np.arange(ny + 1) - ny / 2) * spacing["y"],
        "z_edges": (np.arange(nz + 1) - 0.5) * spacing["z"],
    }


def _mass_density(electron_density=ELECTRON_DENSITY):
    return (electron_density * MASS_PER_ELECTRON * const.u).to(u.g / u.cm**3)


def _atmosphere(shape=SHAPE, **overrides):
    """Uniform coronal box with no flow, with any field overridden."""
    fields = {
        "temperature": np.full(shape, TEMPERATURE.value) * TEMPERATURE.unit,
        "mass_density": np.full(shape, _mass_density().value) * _mass_density().unit,
        "velocity_z": np.zeros(shape) * u.cm / u.s,
        **_edges(shape),
    }
    fields.update(overrides)
    return Atmosphere(**fields)


def _flat_goft(lines, **kwargs):
    """Contribution function of 1 everywhere, in place of fiasco."""
    logT_grid = np.linspace(5.0, 7.0, 21)
    logN_grid = np.linspace(8.0, 10.0, 21)
    goft = {LINE: {
        "wl0": REST.to(u.cm),
        "g_tn": np.ones((logN_grid.size, logT_grid.size)),
        "atom": 26,
        "ion": 12,
        "hdf5_dbase_root": None,
    }}
    return goft, logT_grid, logN_grid


def _synthesise(tmp_path, monkeypatch, name, *options):
    """Run the synthesis `main()` with `options` and return the saved output."""
    argv = ["synthesise-spectra", "--output-dir", str(tmp_path / "out"),
            "--output-name", f"{name}.h5", "--lines", LINE, *options]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(synthesis, "compute_goft_fiasco", _flat_goft)
    synthesis.main()
    return load_synthesis(tmp_path / "out" / f"{name}.h5")


def _intensity(saved):
    """Wavelength-summed intensity of every pixel."""
    return saved["line_cubes"][LINE].data.sum(axis=-1)


def _world(cube, ctype):
    """World coordinates in Mm along the axis of `cube` named `ctype`."""
    wcs = cube.wcs.wcs
    axis = list(wcs.ctype).index(ctype)
    assert wcs.cunit[axis] == "Mm"
    # WCS axes are in reverse order to the array axes.
    n = cube.data.shape[::-1][axis]
    return wcs.crval[axis] + (np.arange(n) + 1 - wcs.crpix[axis]) * wcs.cdelt[axis]


def _write_muram_cube(path, data):
    """Write an (nz, ny, nx) cube in MURaM's (nx, nz, ny) Fortran layout."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.asarray(data, dtype=np.float32).transpose(2, 0, 1).ravel(order="F").tofile(path)


def _write_muram_files(root, atmosphere, suffix="0270000"):
    """Write `atmosphere` as MURaM files, for the deprecated route and dynamic mode."""
    _write_muram_cube(root / "temp" / f"eosT.{suffix}",
                      atmosphere.temperature.to_value(u.K))
    _write_muram_cube(root / "rho" / f"result_prim_0.{suffix}",
                      atmosphere.mass_density.to_value(u.g / u.cm**3))
    for axis, name in {"x": "vx/result_prim_1", "y": "vy/result_prim_3",
                       "z": "vz/result_prim_2"}.items():
        velocity = getattr(atmosphere, f"velocity_{axis}")
        if velocity is not None:
            _write_muram_cube(root / f"{name}.{suffix}", velocity.to_value(u.cm / u.s))


# ----------------------------------------------------------------------
# The file
# ----------------------------------------------------------------------
def test_a_file_round_trips(tmp_path):
    rng = np.random.default_rng(1)
    atmosphere = _atmosphere(
        temperature=rng.uniform(5e5, 3e6, SHAPE) * u.K,
        electron_density=rng.uniform(1e8, 1e10, SHAPE) / u.cm**3,
        proton_density=rng.uniform(1e8, 1e10, SHAPE) / u.cm**3,
        velocity_x=rng.normal(0, 10, SHAPE) * u.km / u.s,
        time=1234.5 * u.s, source="a test box")
    path = write_atmosphere(atmosphere, tmp_path / "box.h5")

    back = read_atmosphere(path)

    for name in ("temperature", "mass_density", "electron_density", "proton_density",
                 "velocity_x", "velocity_z", "x_edges", "y_edges", "z_edges", "time"):
        original = getattr(atmosphere, name)
        assert getattr(back, name).unit == original.unit
        assert np.array_equal(getattr(back, name).value, original.value)
    assert back.velocity_y is None
    assert back.source == "a test box"


def test_the_reader_reads_only_the_velocity_asked_for(tmp_path):
    atmosphere = _atmosphere(velocity_x=np.ones(SHAPE) * u.km / u.s)
    path = write_atmosphere(atmosphere, tmp_path / "box.h5")

    only_x = read_atmosphere(path, velocities=("x",))
    assert only_x.velocity_x is not None
    assert only_x.velocity_z is None

    with pytest.raises(ValueError, match="no velocity_y"):
        read_atmosphere(path, velocities=("y",))


def test_a_missing_velocity_is_refused_before_any_cube_is_read(tmp_path):
    """Cubes can be gigabytes, so the check must not read them."""
    path = tmp_path / "huge.h5"
    with h5py.File(path, "w") as f:
        f.attrs["format"] = "eclipse-atmosphere"
        f.attrs["version"] = 1
        for axis, edges in _edges().items():
            f.create_dataset(axis, data=edges.value).attrs["unit"] = str(edges.unit)
        # A cube stored in a missing external file, so reading it fails.
        missing = f.create_dataset("temperature", shape=SHAPE, dtype="f4",
                                   external=[(str(tmp_path / "missing.bin"), 0,
                                              4 * int(np.prod(SHAPE)))])
        missing.attrs["unit"] = "K"
    with pytest.raises(ValueError, match="no velocity_x"):
        read_atmosphere(path, velocities=("x",))


def test_the_reader_refuses_files_that_are_not_atmospheres(tmp_path):
    other = tmp_path / "other.h5"
    with h5py.File(other, "w") as f:
        f.create_dataset("temperature", data=np.ones(SHAPE))
    with pytest.raises(ValueError, match="not an ECLIPSE atmosphere file"):
        read_atmosphere(other)

    unitless = tmp_path / "unitless.h5"
    write_atmosphere(_atmosphere(), unitless)
    with h5py.File(unitless, "a") as f:
        del f["temperature"].attrs["unit"]
    with pytest.raises(ValueError, match="'temperature'.*no 'unit'"):
        read_atmosphere(unitless)

    newer = tmp_path / "newer.h5"
    write_atmosphere(_atmosphere(), newer)
    with h5py.File(newer, "a") as f:
        f.attrs["version"] = 99
    with pytest.raises(ValueError, match="version 99"):
        read_atmosphere(newer)


@pytest.mark.parametrize("version, message", [
    (None, "no 'version'"),
    (2, "version 2; this ECLIPSE reads version 1"),
    (1.5, "must be the integer 1"),
    # Values that read as 1 but are not the integer the format requires.
    (1.0, "must be the integer 1"),
    ("1", "must be the integer 1"),
    (b"1", "must be the integer 1"),
    ("one", "must be the integer 1"),
])
def test_the_version_must_be_the_one_this_eclipse_reads(tmp_path, version, message):
    path = write_atmosphere(_atmosphere(), tmp_path / "box.h5")
    with h5py.File(path, "a") as f:
        if version is None:
            del f.attrs["version"]
        else:
            f.attrs["version"] = version
    with pytest.raises(ValueError, match=message):
        read_atmosphere(path)


@pytest.mark.parametrize("version", [np.int32(1), np.array([1], dtype=np.int16)])
def test_an_integer_version_of_any_width_is_read(tmp_path, version):
    """Fortran and C writers may store the version as a small integer or a one-element array."""
    path = write_atmosphere(_atmosphere(), tmp_path / "box.h5")
    with h5py.File(path, "a") as f:
        f.attrs["version"] = version
    assert read_atmosphere(path).shape == SHAPE


def test_info_describes_a_file_without_loading_its_cubes(tmp_path, capsys):
    """Cubes are as large as the simulation, so the description must not read them."""
    from eclipse.atmosphere import describe_atmosphere_file
    path = tmp_path / "huge.h5"
    nz, ny, nx = SHAPE
    with h5py.File(path, "w") as f:
        f.attrs["format"] = "eclipse-atmosphere"
        f.attrs["version"] = 1
        f.attrs["source"] = "a box whose cubes are elsewhere"
        for axis, edges in _edges().items():
            dataset = f.create_dataset(axis, data=edges.value)
            dataset.attrs["unit"] = str(edges.unit)
        # A dataset stored in a missing external file: its shape and
        # attributes can be read, but not its values.
        missing = f.create_dataset("temperature", shape=SHAPE, dtype="f4",
                                   external=[(str(tmp_path / "missing.bin"), 0,
                                              4 * nz * ny * nx)])
        missing.attrs["unit"] = "K"
        density = f.create_dataset("mass_density", data=np.ones(SHAPE, dtype="f4"))
        density.attrs["unit"] = "g / cm3"

    description = describe_atmosphere_file(path)
    assert f"Shape (nz, ny, nx): {SHAPE}" in description
    assert "Density: mass_density" in description
    assert "Source: a box whose cubes are elsewhere" in description

    eclipse_atmosphere(["info", str(path)])
    assert f"Shape (nz, ny, nx): {SHAPE}" in capsys.readouterr().out

    with pytest.raises((OSError, RuntimeError)):
        read_atmosphere(path)


def test_the_mass_per_electron_must_be_finite_and_positive(tmp_path, monkeypatch):
    from eclipse.atmosphere import require_mass_per_electron
    for bad in (0.0, -1.0, float("nan"), float("inf"), "many"):
        with pytest.raises(ValueError, match="finite, positive"):
            require_mass_per_electron(bad)
    assert require_mass_per_electron(1.16) == 1.16

    atmosphere = _atmosphere()
    with pytest.raises(ValueError, match="finite, positive"):
        atmosphere.electron_density_from(0.0)
    # Not needed, so not checked, when the electron density is given.
    given = _atmosphere(mass_density=None,
                        electron_density=np.ones(SHAPE) * ELECTRON_DENSITY)
    assert given.electron_density_from(0.0) is given.electron_density

    path = write_atmosphere(atmosphere, tmp_path / "box.h5")
    for bad in ("0", "-1.2", "nan"):
        with pytest.raises(ValueError, match="--mass-per-electron.*finite, positive"):
            _synthesise(tmp_path, monkeypatch, "bad", "--atmosphere", str(path),
                        "--mass-per-electron", bad)


def test_the_downsampling_factor_must_be_a_whole_number_of_one_or_more(tmp_path, monkeypatch):
    from eclipse.utils import require_downsample_divides
    # True equals 1, so it must be refused before any shortcut for a factor of 1.
    for bad in (0, -2, 2.0, True):
        with pytest.raises(ValueError, match="whole number of 1 or more"):
            require_downsample_divides((4, 4, 4), bad)
        with pytest.raises(ValueError, match="whole number of 1 or more"):
            _atmosphere((4, 4, 4)).downsampled(bad)
    require_downsample_divides((4, 4, 4), 2)

    path = write_atmosphere(_atmosphere(), tmp_path / "box.h5")
    with pytest.raises(ValueError, match="--downsample must be 1 or more"):
        _synthesise(tmp_path, monkeypatch, "bad", "--atmosphere", str(path),
                    "--downsample", "0")


@pytest.mark.parametrize("field, value, message", [
    ("temperature", None, "needs a temperature"),
    ("temperature", np.ones((4, 5, 6)) * u.K, "shape"),
    ("temperature", np.ones(SHAPE), "Quantity"),
    ("temperature", np.ones(SHAPE) * u.m, "unit of temperature, such as K"),
    ("mass_density", None, "needs a mass_density, an electron_density or a proton_density"),
    ("proton_density", -np.ones(SHAPE) / u.cm**3, "proton_density cannot be negative"),
    ("z_edges", np.arange(SHAPE[0] + 1)[::-1] * u.Mm, "must increase"),
    ("x_edges", np.arange(1) * u.Mm, "at least 1 cell"),
    ("time", np.arange(2) * u.s, "0 dimensions"),
])
def test_an_atmosphere_checks_what_it_is_given(field, value, message):
    with pytest.raises((ValueError, TypeError, u.UnitConversionError), match=message):
        _atmosphere(**{field: value})


def test_a_velocity_the_atmosphere_lacks_is_asked_for_by_name():
    with pytest.raises(ValueError, match="no velocity_x"):
        _atmosphere().velocity("x")


# ----------------------------------------------------------------------
# Geometry
# ----------------------------------------------------------------------
def test_cell_sizes_come_from_the_edges():
    atmosphere = _atmosphere()
    for axis in ("x", "y", "z"):
        assert atmosphere.is_uniform(axis)
        assert atmosphere.spacing(axis).to_value(u.Mm) == pytest.approx(
            SPACING[axis].to_value(u.Mm))
        assert np.allclose(atmosphere.cell_thickness(axis).to_value(u.Mm),
                           SPACING[axis].to_value(u.Mm))
    assert np.allclose(atmosphere.coordinate("z").to_value(u.Mm),
                       np.arange(SHAPE[0]) * 0.05)
    assert np.allclose(atmosphere.coordinate("x").to_value(u.Mm),
                       [-0.15, -0.05, 0.05, 0.15])

    stretched = _atmosphere(z_edges=STRETCHED_Z)
    assert not stretched.is_uniform("z")
    thickness = stretched.cell_thickness("z").to_value(u.Mm)
    assert np.allclose(thickness, [0.05, 0.15, 0.25, 0.35, 0.45, 0.5])
    assert np.allclose(stretched.coordinate("z").to_value(u.Mm),
                       [0.025, 0.125, 0.325, 0.625, 1.025, 1.5])
    with pytest.raises(ValueError, match="evenly spaced"):
        stretched.spacing("z")


def test_edges_are_placed_halfway_between_centres():
    even = edges_from_centres(np.arange(4) * 0.5 * u.Mm)
    assert np.allclose(even.to_value(u.Mm), [-0.25, 0.25, 0.75, 1.25, 1.75])

    stretched = edges_from_centres(np.array([0.0, 1.0, 3.0]) * u.Mm)
    assert np.allclose(stretched.to_value(u.Mm), [-0.5, 0.5, 2.0, 4.0])
    assert stretched.unit == u.Mm

    with pytest.raises(ValueError, match="At least 2"):
        edges_from_centres(np.array([1.0]) * u.Mm)


@pytest.mark.parametrize("crop_x, crop_y, crop_z", [
    (["-0.16 Mm", "0.16 Mm"], ["-0.26 Mm", "0.26 Mm"], ["0 Mm", "0.2 Mm"]),
    (["-0.14 Mm", "0.14 Mm"], None, ["0.12 Mm", "0.3 Mm"]),
    (["-0.05 Mm", "0.05 Mm"], ["-0.15 Mm", "0.15 Mm"], None),
    (None, None, ["0.024 Mm", "0.026 Mm"]),
])
def test_cropping_keeps_the_cells_ndcube_cropping_keeps(crop_x, crop_y, crop_z):
    """The same crop options select the same cells on either route."""
    atmosphere = _atmosphere()
    cubes = [create_atmosphere_ndcube(np.zeros(SHAPE) * unit, **{
        f"voxel_d{axis}": SPACING[axis] for axis in "xyz"})
        for unit in (u.K, u.g / u.cm**3, u.cm / u.s)]
    reference, _, _ = apply_cube_cropping(*cubes, crop_x, crop_y, crop_z)

    cropped = atmosphere.cropped(x=crop_x, y=crop_y, z=crop_z)

    assert cropped.shape == reference.data.shape
    for k, axis in enumerate(("z", "y", "x")):
        expected = reference.axis_world_coords(k)[0].to_value(u.Mm)
        assert np.allclose(cropped.coordinate(axis).to_value(u.Mm), expected)


def test_cropping_a_stretched_axis_keeps_every_cell_the_range_touches():
    atmosphere = _atmosphere(z_edges=STRETCHED_Z)
    # This range touches only the cells from 0.2 to 0.45 and 0.45 to 0.8 Mm.
    cropped = atmosphere.cropped(z=("0.25 Mm", "0.5 Mm"))
    assert np.allclose(cropped.z_edges.to_value(u.Mm), [0.2, 0.45, 0.8])
    assert cropped.shape == (2, SHAPE[1], SHAPE[2])
    with pytest.raises(ValueError, match="No cells lie within"):
        atmosphere.cropped(z=("2 Mm", "3 Mm"))
    with pytest.raises(ValueError, match="low < high"):
        atmosphere.cropped(z=("1 Mm", "0 Mm"))


def test_a_bound_on_a_cell_boundary_does_not_keep_that_cell_on_rounding():
    """Round bounds fall on round grid edges, where rounding error must not decide the cell."""
    nudged = _edges()["x_edges"] + 1e-13 * u.Mm
    atmosphere = _atmosphere(x_edges=nudged)
    cropped = atmosphere.cropped(x=("-0.1 Mm", "0.1 Mm"))
    assert cropped.shape[2] == 2
    assert np.allclose(cropped.x_edges.to_value(u.Mm), [-0.1, 0.0, 0.1])
    other_way = _atmosphere(x_edges=_edges()["x_edges"] - 1e-13 * u.Mm)
    assert other_way.cropped(x=("-0.1 Mm", "0.1 Mm")).shape[2] == 2


def test_downsampling_keeps_the_extent_of_the_box():
    # y has 5 cells, not divisible by 2.
    with pytest.raises(ValueError, match="does not divide"):
        _atmosphere().downsampled(2)

    even = _atmosphere((6, 4, 4))
    coarse = even.downsampled(2)
    assert coarse.shape == (3, 2, 2)
    for axis in ("x", "y", "z"):
        assert coarse.spacing(axis).to_value(u.Mm) == pytest.approx(
            2 * SPACING[axis].to_value(u.Mm))
        assert np.allclose(coarse.edges(axis).to_value(u.Mm),
                           even.edges(axis).to_value(u.Mm)[::2])
    # Each coarse cell takes the edges and centre of its block of fine cells.
    assert np.allclose(coarse.coordinate("x").to_value(u.Mm), [-0.1, 0.1])
    assert np.allclose(coarse.coordinate("z").to_value(u.Mm), [0.025, 0.125, 0.225])
    assert even.downsampled(1) is even


def test_downsampling_a_stretched_axis_adds_up_the_cells():
    atmosphere = _atmosphere((6, 4, 4), z_edges=STRETCHED_Z)
    fine = atmosphere.cell_thickness("z").to_value(u.Mm)
    coarse = atmosphere.downsampled(2)
    assert np.allclose(coarse.cell_thickness("z").to_value(u.Mm),
                       fine.reshape(3, 2).sum(axis=1))


def test_along_line_of_sight_lays_the_sizes_along_the_right_axis():
    sizes = np.array([1.0, 2.0, 3.0])
    assert along_line_of_sight(sizes, "z").shape == (3, 1, 1)
    assert along_line_of_sight(sizes, "y").shape == (1, 3, 1)
    assert along_line_of_sight(sizes, "x").shape == (1, 1, 3)
    assert along_line_of_sight(2.5, "z").shape == ()
    with pytest.raises(ValueError, match="one value per cell"):
        along_line_of_sight(np.ones((2, 2)), "z")


# ----------------------------------------------------------------------
# Mass per electron
# ----------------------------------------------------------------------
def test_the_mass_per_electron_follows_from_the_abundances():
    hydrogen = standard_atomic_weight("H").to_value(u.u)
    assert mass_per_electron_from_abundances({"H": 1.0}) == pytest.approx(hydrogen)

    helium = standard_atomic_weight("He").to_value(u.u)
    expected = (hydrogen + 0.085 * helium) / (1.0 + 0.085 * 2)
    assert mass_per_electron_from_abundances({"H": 1.0, "He": 0.085}) == pytest.approx(expected)
    # Well between 1, for pure hydrogen, and the neutral-gas value of 1.29.
    assert 1.1 < expected < 1.2

    with pytest.raises(ValueError, match="hydrogen"):
        mass_per_electron_from_abundances({"He": 0.085})


def test_the_default_mass_per_electron_reads_the_abundance_set_through_fiasco(
        tmp_path, monkeypatch):
    """
    Every element in the database is read through one of its ions.

    Elements left out of the abundance set have zero abundance.
    """
    listed = {"H": 1.0, "He": 0.085, "O": 4.9e-4}  # a set with no iron
    asked = []
    database, default = tmp_path / "chianti.h5", tmp_path / "default.h5"
    database.touch()
    default.touch()

    class MissingDatasetException(Exception):
        pass

    class Ion:
        """Minimal `fiasco.Ion` that reads an abundance and records its arguments."""

        def __init__(self, name, temperature, abundance=None, hdf5_dbase_root=None):
            asked.append((name, abundance, hdf5_dbase_root))
            self.symbol = name.split()[0]

        @property
        def abundance(self):
            if self.symbol not in listed:
                raise MissingDatasetException(self.symbol)
            return listed[self.symbol] * u.dimensionless_unscaled

    fiasco = types.ModuleType("fiasco")
    fiasco.list_elements = lambda hdf5_dbase_root=None: ["H", "He", "O", "Fe"]
    fiasco.list_ions = lambda hdf5_dbase_root=None: ["H 1", "H 2", "He 1", "He 2", "He 3",
                                                     "O 1", "O 9", "Fe 1", "Fe 27"]
    fiasco.Ion = Ion
    fiasco.defaults = {"hdf5_dbase_root": str(default)}
    exceptions = types.ModuleType("fiasco.util.exceptions")
    exceptions.MissingDatasetException = MissingDatasetException
    util = types.ModuleType("fiasco.util")
    util.exceptions = exceptions
    offered = []
    util.check_database = lambda hdf5_dbase_root, **kwargs: offered.append(hdf5_dbase_root)
    fiasco.util = util
    for name, module in (("fiasco", fiasco), ("fiasco.util", util),
                         ("fiasco.util.exceptions", exceptions)):
        monkeypatch.setitem(sys.modules, name, module)

    # Clear the cache, kept per set and database, before and after, so real
    # and fake results stay apart.
    mass_per_electron.cache_clear()
    try:
        value = mass_per_electron("a set", str(database))
        asked_with_database = list(asked)
        asked.clear()
        mass_per_electron("a set")
        asked_with_default = list(asked)
        listed.clear()
        with pytest.raises(ValueError, match="is the name right"):
            mass_per_electron("a misspelt set")
    finally:
        mass_per_electron.cache_clear()

    assert value == pytest.approx(
        mass_per_electron_from_abundances({"H": 1.0, "He": 0.085, "O": 4.9e-4}))
    assert asked_with_database == [(f"{symbol} 1", "a set", str(database))
                                   for symbol in ("H", "He", "O", "Fe")]
    assert [root for _, _, root in asked_with_default] == [None] * 4
    # Building a new database is offered before it is read; fiasco itself
    # offers only once an Ion is made.
    assert offered[:2] == [str(database), str(default)]

    # A database the user declined to build stops the run with an error.
    mass_per_electron.cache_clear()
    try:
        with pytest.raises(FileNotFoundError, match="no CHIANTI database.*not built"):
            mass_per_electron("a set", str(tmp_path / "declined.h5"))
    finally:
        mass_per_electron.cache_clear()


def test_the_database_is_offered_before_workers_that_cannot_ask_are_spawned(
        tmp_path, monkeypatch):
    """Spawned workers have no terminal, so a fiasco prompt there would end the run."""
    import fiasco.util

    class Asked(Exception):
        pass

    def check_database(hdf5_dbase_root, **kwargs):
        raise Asked(str(hdf5_dbase_root))

    monkeypatch.setattr(fiasco.util, "check_database", check_database)
    missing = tmp_path / "chianti_dbase.h5"
    with pytest.raises(Asked, match="chianti_dbase.h5"):
        synthesis.compute_goft_fiasco(["Fe12_195.1190", "Fe09_171.0730"], n_workers=2,
                                      hdf5_dbase_root=str(missing))


# ----------------------------------------------------------------------
# The synthesis
# ----------------------------------------------------------------------
def _structured_atmosphere():
    """Atmosphere whose temperature, density and flow vary with position."""
    nz, ny, nx = SHAPE
    k, j, i = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
    density = _mass_density() * (1.0 + 0.1 * i + 0.05 * j + 0.02 * k)
    velocity = (10.0 * (i - 1.5) + 5.0 * (j - 2)) * u.km / u.s
    return _atmosphere(
        temperature=np.full(SHAPE, TEMPERATURE.value) * (1.0 + 0.1 * k) * u.K,
        mass_density=density,
        velocity_z=velocity)


def test_the_units_in_the_file_do_not_matter(tmp_path, monkeypatch):
    """The same atmosphere in SI units gives the same spectra, flows included."""
    atmosphere = _structured_atmosphere()
    cgs = write_atmosphere(atmosphere, tmp_path / "cgs.h5")
    si = write_atmosphere(Atmosphere(
        temperature=atmosphere.temperature.to(u.MK),
        mass_density=atmosphere.mass_density.to(u.kg / u.m**3),
        velocity_z=atmosphere.velocity_z.to(u.m / u.s),
        x_edges=atmosphere.x_edges.to(u.km), y_edges=atmosphere.y_edges.to(u.m),
        z_edges=atmosphere.z_edges.to(u.km)), tmp_path / "si.h5")

    from_cgs = _synthesise(tmp_path, monkeypatch, "cgs", "--atmosphere", str(cgs),
                           "--mass-per-electron", str(MASS_PER_ELECTRON))
    from_si = _synthesise(tmp_path, monkeypatch, "si", "--atmosphere", str(si),
                          "--mass-per-electron", str(MASS_PER_ELECTRON))

    cgs_cube = from_cgs["line_cubes"][LINE]
    si_cube = from_si["line_cubes"][LINE]
    assert np.all(_intensity(from_cgs) > 0)
    # The flows shift the lines, so comparing spectra, not summed intensity,
    # checks the velocity unit.
    assert not np.allclose(cgs_cube.data[0, 0], cgs_cube.data[0, -1])
    assert si_cube.data == pytest.approx(cgs_cube.data, rel=1e-6)
    for k in range(3):
        assert np.allclose(si_cube.axis_world_coords(k)[0].value,
                           cgs_cube.axis_world_coords(k)[0].value)
    assert from_si["dem_map"] == pytest.approx(from_cgs["dem_map"], rel=1e-6)


def test_an_electron_density_is_used_as_given(tmp_path, monkeypatch):
    """With the electron density in the file, no mass per electron is needed."""
    with_mass = write_atmosphere(_atmosphere(), tmp_path / "mass.h5")
    with_electrons = write_atmosphere(
        _atmosphere(mass_density=None,
                    electron_density=np.full(SHAPE, ELECTRON_DENSITY.value) * ELECTRON_DENSITY.unit),
        tmp_path / "electrons.h5")

    def never(*args, **kwargs):
        raise AssertionError("the abundances were not needed")
    monkeypatch.setattr(synthesis, "mass_per_electron", never)

    from_electrons = _synthesise(tmp_path, monkeypatch, "electrons",
                                 "--atmosphere", str(with_electrons))
    from_mass = _synthesise(tmp_path, monkeypatch, "mass", "--atmosphere",
                            str(with_mass), "--mass-per-electron", str(MASS_PER_ELECTRON))

    assert np.all(_intensity(from_electrons) > 0)
    assert _intensity(from_electrons) == pytest.approx(_intensity(from_mass), rel=1e-6)
    assert from_electrons["config"]["mass_per_electron"] is None
    assert "electron density" in from_electrons["config"]["mass_per_electron_source"]
    assert from_electrons["atmosphere"]["electron_density_given"] is True


def test_a_proton_density_is_divided_by_the_ratio_of_protons_to_electrons(tmp_path,
                                                                          monkeypatch):
    """The ratio is fiasco's at each cell's temperature; here a stand-in that varies with it."""
    from eclipse import atmosphere as atmosphere_module

    def ratios(abundance, hdf5_dbase_root=None):
        assert abundance == "sun_coronal_2021_chianti"
        return np.interp(np.log10(atmosphere_module._RATIO_TEMPERATURES), [4.0, 6.0, 9.0],
                         [0.7, 0.8, 0.85])

    monkeypatch.setattr(atmosphere_module, "_proton_electron_ratios", ratios)
    rng = np.random.default_rng(2)
    temperature = rng.uniform(5e5, 2e6, SHAPE) * u.K
    electrons = rng.uniform(5e8, 2e9, SHAPE) / u.cm**3
    ratio = np.interp(np.log10(temperature.to_value(u.K)), [4.0, 6.0, 9.0], [0.7, 0.8, 0.85])
    with_electrons = write_atmosphere(
        _atmosphere(temperature=temperature, mass_density=None, electron_density=electrons),
        tmp_path / "electrons.h5")
    with_protons = write_atmosphere(
        _atmosphere(temperature=temperature, mass_density=None, proton_density=electrons * ratio),
        tmp_path / "protons.h5")
    assert "proton_density" in read_atmosphere(with_protons).describe()

    from_electrons = _synthesise(tmp_path, monkeypatch, "electrons",
                                 "--atmosphere", str(with_electrons))
    from_protons = _synthesise(tmp_path, monkeypatch, "protons", "--atmosphere", str(with_protons))

    assert np.all(_intensity(from_protons) > 0)
    assert _intensity(from_protons) == pytest.approx(_intensity(from_electrons), rel=1e-4)
    assert from_protons["config"]["mass_per_electron"] is None
    assert "proton density" in from_protons["config"]["mass_per_electron_source"]
    assert from_protons["atmosphere"]["proton_density_given"] is True
    assert from_electrons["atmosphere"]["proton_density_given"] is False


@pytest.mark.chianti
def test_the_ratio_of_protons_to_electrons_is_fiascos():
    import fiasco

    from eclipse.atmosphere import electron_density_from_protons

    temperature = 10.0 ** np.random.default_rng(3).uniform(3.5, 9.5, 200)
    protons = np.full(temperature.shape, 1e9)
    expected = protons / fiasco.proton_electron_ratio(
        temperature * u.K, abundance="sun_coronal_2021_chianti").value
    assert electron_density_from_protons(temperature, protons) == pytest.approx(expected,
                                                                                rel=1e-12)


def test_the_mass_per_electron_comes_from_the_abundances_by_default(tmp_path, monkeypatch):
    path = write_atmosphere(_atmosphere(), tmp_path / "box.h5")
    asked = []

    def from_abundances(abundance, hdf5_dbase_root=None):
        asked.append((abundance, hdf5_dbase_root))
        return 1.17
    monkeypatch.setattr(synthesis, "mass_per_electron", from_abundances)

    derived = _synthesise(tmp_path, monkeypatch, "derived", "--atmosphere",
                          str(path), "--abundance", "sun_photospheric_2021_asplund")
    given = _synthesise(tmp_path, monkeypatch, "given", "--atmosphere",
                        str(path), "--mass-per-electron", str(MASS_PER_ELECTRON))

    assert asked == [("sun_photospheric_2021_asplund", None)]
    assert derived["config"]["mass_per_electron"] == 1.17
    assert "sun_photospheric_2021_asplund" in derived["config"]["mass_per_electron_source"]
    # Intensity scales as electron density squared, so as the inverse square
    # of the mass per electron.
    assert _intensity(derived) == pytest.approx(
        _intensity(given) * (MASS_PER_ELECTRON / 1.17) ** 2, rel=1e-6)


def test_the_old_option_name_still_sets_the_mass_per_electron(tmp_path, monkeypatch):
    path = write_atmosphere(_atmosphere(), tmp_path / "box.h5")
    saved = _synthesise(tmp_path, monkeypatch, "old", "--atmosphere", str(path),
                        "--mean-mol-wt", "1.2")
    assert saved["config"]["mass_per_electron"] == 1.2
    assert saved["config"]["mass_per_electron_source"] == "given on the command line"


def test_a_stretched_line_of_sight_integrates_the_true_cell_sizes(tmp_path, monkeypatch):
    """Emission measure of a uniform column is density squared times depth."""
    stretched = _atmosphere(z_edges=STRETCHED_Z)
    path = write_atmosphere(stretched, tmp_path / "stretched.h5")

    saved = _synthesise(tmp_path, monkeypatch, "stretched", "--atmosphere",
                        str(path), "--mass-per-electron", str(MASS_PER_ELECTRON))

    depth_cm = stretched.cell_thickness("z").sum().to_value(u.cm)
    logT_grid = saved["logT_grid"]
    emission_measure = saved["dem_map"].sum(axis=-1) * (logT_grid[1] - logT_grid[0])
    assert emission_measure == pytest.approx(ELECTRON_DENSITY.value ** 2 * depth_cm, rel=1e-6)

    uniform = _synthesise(tmp_path, monkeypatch, "uniform", "--atmosphere",
                          str(write_atmosphere(_atmosphere(), tmp_path / "uniform.h5")),
                          "--mass-per-electron", str(MASS_PER_ELECTRON))
    uniform_depth = _atmosphere().cell_thickness("z").sum().to_value(u.cm)
    assert _intensity(saved) == pytest.approx(
        _intensity(uniform) * depth_cm / uniform_depth, rel=1e-6)

    assert saved["atmosphere"]["nonuniform_axes"] == ["z"]
    assert saved["voxel_sizes"]["dz"] is None
    assert saved["voxel_sizes"]["dx"].to_value(u.Mm) == pytest.approx(
        SPACING["x"].to_value(u.Mm))


def test_heights_rounded_to_single_precision_can_be_seen_from_the_side(tmp_path, monkeypatch):
    """Float32 heights, as in the docs' MURaM recipe, still count as evenly spaced."""
    heights = (np.float32(41.9) + np.arange(SHAPE[0] + 1, dtype=np.float32)
               * np.float32(0.064)) * u.Mm
    assert np.ptp(np.diff(heights.value.astype(float))) > 1e-6 * 0.064
    atmosphere = _atmosphere(z_edges=heights, velocity_x=np.zeros(SHAPE) * u.km / u.s)
    assert atmosphere.nonuniform_axes() == []
    path = write_atmosphere(atmosphere, tmp_path / "float32_z.h5")
    saved = _synthesise(tmp_path, monkeypatch, "side", "--atmosphere", str(path),
                        "--integration-axis", "x",
                        "--mass-per-electron", str(MASS_PER_ELECTRON))
    assert saved["atmosphere"]["nonuniform_axes"] == []
    # At 42 Mm, float32 holds the heights to about 4e-6 Mm.
    assert saved["voxel_sizes"]["dz"].to_value(u.Mm) == pytest.approx(0.064, rel=1e-4)


def test_a_stretched_image_axis_is_refused(tmp_path, monkeypatch):
    path = write_atmosphere(_atmosphere(x_edges=STRETCHED_X,
                                        velocity_x=np.zeros(SHAPE) * u.km / u.s),
                            tmp_path / "stretched_x.h5")
    with pytest.raises(ValueError, match="x axis.*not evenly spaced"):
        _synthesise(tmp_path, monkeypatch, "refused", "--atmosphere", str(path),
                    "--mass-per-electron", str(MASS_PER_ELECTRON))
    # When integrating along x, x is the line of sight, which may be stretched.
    saved = _synthesise(tmp_path, monkeypatch, "side", "--atmosphere", str(path),
                        "--integration-axis", "x",
                        "--mass-per-electron", str(MASS_PER_ELECTRON))
    assert np.all(_intensity(saved) > 0)


def test_the_synthesis_crops_an_atmosphere_file(tmp_path, monkeypatch):
    atmosphere = _structured_atmosphere()
    path = write_atmosphere(atmosphere, tmp_path / "box.h5")
    # x cells span -0.2 to 0.2 in steps of 0.1, so this keeps the middle two.
    crop = ["--crop-x", "-0.09 Mm", "0.09 Mm", "--crop-z", "0.12 Mm", "0.3 Mm"]
    # Compare with a pre-cropped atmosphere, whose cropping is tested against
    # NDCube's rule above.
    cropped = write_atmosphere(
        atmosphere.cropped(x=("-0.09 Mm", "0.09 Mm"), z=("0.12 Mm", "0.3 Mm")),
        tmp_path / "cropped.h5")

    beforehand = _synthesise(tmp_path, monkeypatch, "beforehand", "--atmosphere",
                             str(cropped), "--mass-per-electron", str(MASS_PER_ELECTRON))
    from_file = _synthesise(tmp_path, monkeypatch, "file", "--atmosphere",
                            str(path), *crop, "--mass-per-electron", str(MASS_PER_ELECTRON))
    assert _intensity(from_file).shape == (5, 2)
    assert from_file["line_cubes"][LINE].data == pytest.approx(
        beforehand["line_cubes"][LINE].data, rel=1e-6)


def test_muram_files_given_directly_synthesise_as_the_same_atmosphere_file_with_a_warning(
        tmp_path, monkeypatch):
    """The deprecated MURaM options give the same cube and placement as an atmosphere file."""
    atmosphere = _structured_atmosphere()
    _write_muram_files(tmp_path / "muram", atmosphere, suffix="0300000")
    nz, ny, nx = SHAPE
    layout = ["--data-dir", str(tmp_path / "muram"),
              "--cube-shape", str(nx), str(nz), str(ny),
              "--voxel-dx", str(SPACING["x"]), "--voxel-dy", str(SPACING["y"]),
              "--voxel-dz", str(SPACING["z"])]
    options = ["--crop-x", "-0.09 Mm", "0.19 Mm", "--crop-z", "0.12 Mm", "0.3 Mm",
               "--mass-per-electron", str(MASS_PER_ELECTRON)]

    # The MURaM values in their units and precision, on the MURaM grid: x and
    # y centred on zero, the bottom cell centred on z = 0.
    as_written = write_atmosphere(Atmosphere(
        temperature=atmosphere.temperature.to(u.K).astype(np.float32),
        mass_density=atmosphere.mass_density.to(u.g / u.cm**3).astype(np.float32),
        velocity_z=atmosphere.velocity_z.to(u.cm / u.s).astype(np.float32),
        **_edges()), tmp_path / "as_written.h5")
    from_file = _synthesise(tmp_path, monkeypatch, "file", "--atmosphere",
                            str(as_written), *options)
    with pytest.warns(FutureWarning, match="deprecated.*files/atmosphere.*--atmosphere"):
        direct = _synthesise(tmp_path, monkeypatch, "direct", *layout, *options,
                             "--temp-file", "temp/eosT.0300000",
                             "--rho-file", "rho/result_prim_0.0300000",
                             "--vz-file", "vz/result_prim_2.0300000")

    direct_cube = direct["line_cubes"][LINE]
    file_cube = from_file["line_cubes"][LINE]
    assert np.all(_intensity(direct) > 0)
    assert np.array_equal(direct_cube.data, file_cube.data)
    assert list(direct_cube.wcs.wcs.ctype) == list(file_cube.wcs.wcs.ctype)
    for attribute in ("crval", "cdelt", "crpix"):
        assert np.array_equal(getattr(direct_cube.wcs.wcs, attribute),
                              getattr(file_cube.wcs.wcs, attribute))
    assert np.array_equal(direct["dem_map"], from_file["dem_map"])

    # The image axes match those of the MURaM cube loader used by dynamic mode.
    raw_cube = load_cube(tmp_path / "muram" / "temp" / "eosT.0300000",
                         shape=(nx, nz, ny), unit=u.K, voxel_dx=SPACING["x"],
                         voxel_dy=SPACING["y"], voxel_dz=SPACING["z"],
                         create_ndcube=True)
    kept = slice(1, 4)  # the three x cells the crop keeps
    assert _world(direct_cube, "SOLX") == pytest.approx(_world(raw_cube, "SOLX")[kept])
    assert _world(direct_cube, "SOLY") == pytest.approx(_world(raw_cube, "SOLY"))

    assert direct["config"]["atmosphere"] is None
    assert direct["config"]["data_dir"] == str(tmp_path / "muram")
    assert direct["config"]["cube_shape"] == [nx, nz, ny]
    assert direct["atmosphere"]["path"] is None
    assert direct["atmosphere"]["source"] == "MURaM"


def test_without_an_atmosphere_file_the_missing_muram_files_are_named(tmp_path, monkeypatch):
    """Without `--atmosphere`, the deprecated MURaM route warns before it fails."""
    with pytest.warns(FutureWarning, match="--atmosphere"):
        with pytest.raises(FileNotFoundError, match="temperature file not found"):
            _synthesise(tmp_path, monkeypatch, "none", "--data-dir", str(tmp_path / "empty"))


def test_the_atmosphere_option_excludes_the_muram_layout_options(tmp_path, monkeypatch):
    path = write_atmosphere(_atmosphere(), tmp_path / "box.h5")
    with pytest.raises(ValueError, match="--cube-shape would not be used"):
        _synthesise(tmp_path, monkeypatch, "both", "--atmosphere", str(path),
                    "--cube-shape", "4", "6", "5")
    with pytest.raises(ValueError, match="--voxel-dx.*--voxel-dz would not be used"):
        _synthesise(tmp_path, monkeypatch, "both", "--atmosphere", str(path),
                    "--voxel-dx", "0.1 Mm", "--voxel-dz", "0.1 Mm")
    with pytest.raises(ValueError, match="--temp-file would not be used"):
        _synthesise(tmp_path, monkeypatch, "both", "--atmosphere", str(path),
                    "--temp-file", "temp/eosT.0300000")
    # Given at its default value, it is still an unused MURaM option.
    with pytest.raises(ValueError, match="--data-dir.*--cube-shape would not be used"):
        _synthesise(tmp_path, monkeypatch, "both", "--atmosphere", str(path),
                    "--data-dir", "data/atmosphere", "--cube-shape", "512", "768", "256")
    with pytest.raises(ValueError, match="Dynamic mode"):
        _synthesise(tmp_path, monkeypatch, "dynamic", "--atmosphere", str(path),
                    "--slit-rest-time", "40 s", "--slit-width", "0.2 arcsec")


def test_the_atmosphere_option_excludes_the_dynamic_mode_options(tmp_path, monkeypatch):
    path = write_atmosphere(_atmosphere(), tmp_path / "box.h5")
    with pytest.raises(ValueError, match="--temp-dir would not be used"):
        _synthesise(tmp_path, monkeypatch, "static", "--atmosphere", str(path),
                    "--temp-dir", "other")
    with pytest.raises(ValueError, match="--slit-width would not be used"):
        _synthesise(tmp_path, monkeypatch, "static", "--atmosphere", str(path),
                    "--slit-width", "0.2 arcsec")
    # Given at their default values, they are still unused.
    with pytest.raises(ValueError, match="--time-dir, --time-filename would not be used"):
        _synthesise(tmp_path, monkeypatch, "static", "--atmosphere", str(path),
                    "--time-dir", "header", "--time-filename", "Header")


def test_the_line_cube_refuses_a_stretched_image_axis_whatever_calls_it():
    """The check is in the line cube itself, not only on the command line route."""
    atmosphere = _atmosphere(x_edges=STRETCHED_X)
    reference = atmosphere.to_ndcube(atmosphere.temperature)
    assert reference.meta["nonuniform_axes"] == ["x"]
    wl_grid = (REST + np.linspace(-0.5, 0.5, 11) * u.Angstrom).to(u.cm)
    line = {"si": np.zeros((SHAPE[1], SHAPE[2], wl_grid.size)),
            "wl_grid": wl_grid, "wl0": REST.to(u.cm), "atom": 26, "ion": 12}
    with pytest.raises(ValueError, match="x axis.*not evenly spaced"):
        synthesis.create_line_cube(LINE, line, reference,
                                   u.erg / u.s / u.cm**2 / u.sr / u.cm, "z")


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_a_crop_on_cell_edges_keeps_only_the_cells_between_them(dtype):
    """Single-precision edges far from zero round by more than a millionth of a cell."""
    nz, ny, nx = 400, 2, 2
    z_edges = (np.arange(nz + 1) * 0.192).astype(dtype) * u.Mm
    xy = np.arange(3) * 0.192 * u.Mm
    atmosphere = Atmosphere(temperature=np.full((nz, ny, nx), 1e6) * u.K,
                            electron_density=np.full((nz, ny, nx), 1e9) / u.cm**3,
                            x_edges=xy, y_edges=xy, z_edges=z_edges)
    for cells in (50, 100, 260, 333):
        kept = atmosphere.cropped(z=(0 * u.Mm, cells * 0.192 * u.Mm))
        assert kept.shape[0] == cells
