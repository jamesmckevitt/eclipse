"""Rasters of a time series: each strip of the box is seen when it is exposed.

Small series with known plasma and a flat contribution function let each
exposure's signal be worked out by hand. Series of synthesis files are
observed the same way.
"""
import subprocess
import sys

import astropy.constants as const
import astropy.units as u
import h5py
import numpy as np
import pytest
import yaml

from eclipse import raster as raster_module
from eclipse.atmosphere import Atmosphere, write_atmosphere
from eclipse.results_file import load_results
from eclipse.raster import (
    AtmosphereSeries,
    RasterPlan,
    RasterSynthesiser,
    SynthesisRaster,
    SynthesisSeries,
    SynthesisSettings,
)
from eclipse.synthesis_file import (RADIANCE_UNIT, SpectralLine, Synthesis, load_synthesis,
                                    read_synthesis, write_synthesis)
from eclipse.utils import angle_to_distance

LINE = "Fe12_195.1190"
REST = 195.119 * u.Angstrom
TEMPERATURE = 1.0e6 * u.K
ELECTRON_DENSITY = 1.0e9 / u.cm**3
SHAPE = (4, 6, 12)  # (nz, ny, nx)
# Cells 0.2 arcsec wide, so a 0.4 arcsec slit covers two of them exactly.
CELL = angle_to_distance(0.2 * u.arcsec).to(u.Mm)


def _edges(shape=SHAPE):
    nz, ny, nx = shape
    return {"x_edges": (np.arange(nx + 1) - nx / 2) * CELL,
            "y_edges": (np.arange(ny + 1) - ny / 2) * CELL,
            "z_edges": np.arange(nz + 1) * 0.1 * u.Mm}


def _snapshot(time, density_scale=1.0, velocity=0.0, columns=None):
    """Uniform box at `time`.

    `columns` maps x indices to their own (density scale, velocity in km/s).
    """
    nz, ny, nx = SHAPE
    density = np.full(SHAPE, ELECTRON_DENSITY.value * density_scale)
    vz = np.full(SHAPE, velocity)
    for column, (scale, speed) in (columns or {}).items():
        density[:, :, column] = ELECTRON_DENSITY.value * scale
        vz[:, :, column] = speed
    return Atmosphere(temperature=np.full(SHAPE, TEMPERATURE.value) * u.K,
                      electron_density=density / u.cm**3,
                      velocity_z=vz * u.km / u.s, time=time * u.s, **_edges())


def _series(tmp_path, snapshots):
    paths = []
    for index, atmosphere in enumerate(snapshots):
        paths.append(write_atmosphere(atmosphere, tmp_path / f"snap_{index}.h5"))
    return paths


GOFT = 1.0e-24  # erg cm^3 / s, the order of a strong coronal line's peak


def _flat_goft(lines, logN_min=8.0, logN_max=10.0, nN=21, **kwargs):
    """Contribution function flat in temperature and density, replacing fiasco.

    A column's intensity then follows its emission measure. The value is
    realistic, so an instrument run does not saturate the detector."""
    logT_grid = np.linspace(5.0, 7.0, 21)
    logN_grid = np.linspace(logN_min, logN_max, nN)
    goft = {name: {"wl0": REST.to(u.cm), "g_tn": np.full((logN_grid.size, logT_grid.size), GOFT),
                   "atom": 26, "ion": 12, "hdf5_dbase_root": None} for name in lines}
    return goft, logT_grid, logN_grid


@pytest.fixture
def flat_goft(monkeypatch):
    monkeypatch.setattr(raster_module, "compute_goft_fiasco", _flat_goft)


def _settings(**overrides):
    return SynthesisSettings(lines=(LINE,), **overrides)


def _centroid_velocity(spectrum, wl_grid):
    """Velocity of a spectrum's intensity-weighted centre, in km/s, positive away."""
    wl = wl_grid.to_value(u.Angstrom)
    centre = (spectrum * wl).sum(-1) / spectrum.sum(-1)
    return (centre - REST.value) / REST.value * const.c.to_value(u.km / u.s)


# ----------------------------------------------------------------------
# The series
# ----------------------------------------------------------------------
def test_a_series_orders_its_files_by_time_and_needs_one_in_each(tmp_path):
    paths = _series(tmp_path, [_snapshot(20.0), _snapshot(0.0), _snapshot(10.0)])
    series = AtmosphereSeries(paths)
    assert list(series.times.to_value(u.s)) == [0.0, 10.0, 20.0]
    assert [p.name for p in series.paths] == ["snap_1.h5", "snap_2.h5", "snap_0.h5"]
    assert np.allclose(series.valid_until().to_value(u.s), [10.0, 20.0, 30.0])

    untimed = write_atmosphere(Atmosphere(
        temperature=np.full(SHAPE, TEMPERATURE.value) * u.K,
        electron_density=np.full(SHAPE, ELECTRON_DENSITY.value) / u.cm**3,
        velocity_z=np.zeros(SHAPE) * u.km / u.s, **_edges()), tmp_path / "untimed.h5")
    with pytest.raises(ValueError, match="records no time"):
        AtmosphereSeries(paths + [untimed])
    with pytest.raises(ValueError, match="same time"):
        AtmosphereSeries(paths + [write_atmosphere(_snapshot(10.0), tmp_path / "twin.h5")])
    # A non-finite time would slip through the ordering.
    for bad in (np.nan, np.inf):
        broken = write_atmosphere(_snapshot(30.0), tmp_path / "broken.h5")
        with h5py.File(broken, "r+") as f:
            f["time"][()] = bad
        with pytest.raises(ValueError, match="broken.h5: time contains NaN or infinite"):
            AtmosphereSeries(paths + [broken])
    with pytest.raises(ValueError, match="at least two"):
        AtmosphereSeries(paths[:1]).valid_until()


def test_an_exposure_is_shared_between_the_snapshots_it_spans(tmp_path):
    series = AtmosphereSeries(_series(tmp_path, [_snapshot(0.0), _snapshot(10.0), _snapshot(30.0)]))
    # Within one snapshot's span.
    assert series.coverage(2 * u.s, 8 * u.s) == [(0, 1.0)]
    # A quarter in the first, three quarters in the second.
    shares = series.coverage(5 * u.s, 25 * u.s)
    assert [index for index, _ in shares] == [0, 1]
    assert [fraction for _, fraction in shares] == pytest.approx([0.25, 0.75])
    # The last snapshot lasts as long as the gap before it.
    assert series.coverage(40 * u.s, 50 * u.s) == [(2, 1.0)]
    for start, end in ((-1, 5), (45, 51), (5, 5)):
        with pytest.raises(ValueError):
            series.coverage(start * u.s, end * u.s)


# ----------------------------------------------------------------------
# The plan
# ----------------------------------------------------------------------
def test_a_plan_places_its_exposures_in_space_and_time():
    plan = RasterPlan(start=100 * u.s, steps=3, repeats=2, cadence=5 * u.s)
    step = angle_to_distance(0.4 * u.arcsec).to_value(u.Mm)
    # Each raster is its own set of exposures; the second follows the first.
    for repeat, starts in ((0, [100, 105, 110]), (1, [115, 120, 125])):
        exposures = plan.exposures(0.4 * u.arcsec, 2 * u.s, atmosphere_centre=0 * u.Mm,
                                   repeat=repeat)
        assert [e.position.to_value(u.Mm) for e in exposures] == pytest.approx([-step, 0.0, step])
        assert [e.start.to_value(u.s) for e in exposures] == pytest.approx(starts)
        assert all((e.end - e.start).to_value(u.s) == pytest.approx(2.0) for e in exposures)
        assert [e.index for e in exposures] == [3 * repeat + i for i in range(3)]
    with pytest.raises(ValueError, match="say which one"):
        plan.exposures(0.4 * u.arcsec, 2 * u.s, 0 * u.Mm)
    with pytest.raises(ValueError, match="between 0 and 1"):
        plan.exposures(0.4 * u.arcsec, 2 * u.s, 0 * u.Mm, repeat=2)
    for bad in (0.5, True):
        with pytest.raises(ValueError, match="whole number"):
            plan.exposures(0.4 * u.arcsec, 2 * u.s, 0 * u.Mm, repeat=bad)

    # The step and cadence default to the slit width and exposure time, and
    # each sit-and-stare exposure is a raster of one position.
    stare = RasterPlan(start=0 * u.s, repeats=3)
    for repeat in range(3):
        exposures = stare.exposures(0.4 * u.arcsec, 10 * u.s, atmosphere_centre=1 * u.Mm,
                                    repeat=repeat)
        assert [e.position.to_value(u.Mm) for e in exposures] == pytest.approx([1.0])
        assert [e.start.to_value(u.s) for e in exposures] == pytest.approx([10 * repeat])

    with pytest.raises(ValueError, match="overlap"):
        RasterPlan(start=0 * u.s, cadence=1 * u.s).exposures(0.4 * u.arcsec, 2 * u.s, 0 * u.Mm)
    for bad in (dict(steps=0), dict(repeats=-1), dict(step=-1 * u.arcsec),
                dict(cadence=0 * u.s), dict(centre=3 * u.s), dict(start=5 * u.Mm)):
        with pytest.raises(ValueError):
            RasterPlan(**{"start": 0 * u.s, **bad})


# ----------------------------------------------------------------------
# Synthesising what the slit sees
# ----------------------------------------------------------------------
def test_the_slit_covers_the_columns_under_it(tmp_path, flat_goft):
    series = AtmosphereSeries(_series(tmp_path, [_snapshot(0.0), _snapshot(10.0)]))
    synthesiser = RasterSynthesiser(series, _settings())
    # A slit two cells wide centred on the boundary between cells 6 and 7.
    first, last, fractions = synthesiser.columns_under(CELL, 0.4 * u.arcsec)
    assert (first, last) == (6, 8)
    assert fractions == pytest.approx([0.5, 0.5])
    # Centred on cell 6, it covers half of 5, all of 6 and half of 7.
    first, last, fractions = synthesiser.columns_under(0.5 * CELL, 0.4 * u.arcsec)
    assert (first, last) == (5, 8)
    assert fractions == pytest.approx([0.25, 0.5, 0.25])
    with pytest.raises(ValueError, match="outside the atmosphere"):
        synthesiser.columns_under(10 * CELL, 0.4 * u.arcsec)


def test_an_exposure_averages_over_the_slit_and_over_time(tmp_path, flat_goft):
    """An exposure averages two columns and two snapshots of different brightness."""
    first = _snapshot(0.0, columns={6: (1.0, 0.0), 7: (2.0, 0.0)})
    second = _snapshot(10.0, density_scale=3.0)
    series = AtmosphereSeries(_series(tmp_path, [first, second]))
    synthesiser = RasterSynthesiser(series, _settings())
    wl_grid = None

    # Whole exposure in the first snapshot: the mean of the two columns'
    # emission measures, which go as the density squared.
    exposure = raster_module.Exposure(0, CELL, 2 * u.s, 8 * u.s)
    spectra = synthesiser.exposure_spectra(exposure, 0.4 * u.arcsec)[LINE]
    col6 = synthesiser.column_spectra(0, 6)[LINE]
    col7 = synthesiser.column_spectra(0, 7)[LINE]
    assert col7.sum() == pytest.approx(4 * col6.sum(), rel=1e-6)
    assert spectra == pytest.approx(0.5 * col6 + 0.5 * col7, rel=1e-6)

    # Half the exposure in each snapshot: the second is nine times brighter.
    exposure = raster_module.Exposure(0, CELL, 5 * u.s, 15 * u.s)
    spectra = synthesiser.exposure_spectra(exposure, 0.4 * u.arcsec)[LINE]
    later = synthesiser.column_spectra(1, 6)[LINE]
    assert later.sum() == pytest.approx(9 * col6.sum(), rel=1e-6)
    assert spectra == pytest.approx(0.5 * (0.5 * col6 + 0.5 * col7) + 0.5 * later, rel=1e-6)
    # Each column of each snapshot was synthesised once.
    assert synthesiser.strips_synthesised == 2


def test_a_wider_slit_synthesises_only_the_columns_a_narrower_one_has_not(tmp_path, flat_goft, monkeypatch):
    series = AtmosphereSeries(_series(tmp_path, [_snapshot(0.0), _snapshot(10.0)]))
    synthesiser = RasterSynthesiser(series, _settings())
    strips = []
    synthesise_strip = synthesiser._synthesise_strip

    def recording(snapshot, first, last):
        strips.append((snapshot, first, last))
        synthesise_strip(snapshot, first, last)

    monkeypatch.setattr(synthesiser, "_synthesise_strip", recording)
    # Centred on cell 6, a 0.2 arcsec slit covers only that cell, and a
    # 0.4 arcsec slit also covers half of each neighbour.
    exposure = raster_module.Exposure(0, 0.5 * CELL, 2 * u.s, 8 * u.s)
    synthesiser.exposure_spectra(exposure, 0.2 * u.arcsec)
    synthesiser.exposure_spectra(exposure, 0.4 * u.arcsec)
    assert strips == [(0, 6, 7), (0, 5, 6), (0, 7, 8)]


def test_a_flow_seen_from_above_is_blueshifted_in_the_exposure(tmp_path, flat_goft):
    rising = _snapshot(0.0, velocity=20.0)
    series = AtmosphereSeries(_series(tmp_path, [rising, _snapshot(10.0, velocity=20.0)]))
    synthesiser = RasterSynthesiser(series, _settings())
    exposure = raster_module.Exposure(0, 0 * u.Mm, 1 * u.s, 3 * u.s)
    spectrum = synthesiser.exposure_spectra(exposure, 0.4 * u.arcsec)[LINE]
    velocity = _centroid_velocity(spectrum, synthesiser._wl_grids[LINE])
    assert velocity == pytest.approx(-20.0, abs=0.1)


def test_every_snapshot_must_share_the_first_ones_grid(tmp_path, flat_goft):
    """The slit's columns are chosen on the first file's x grid, so the others must match it."""
    shifted = _snapshot(10.0)
    shifted = Atmosphere(**{**{k: getattr(shifted, k) for k in ("temperature", "electron_density",
                                                                "velocity_z", "time")},
                            "x_edges": shifted.x_edges + 0.5 * CELL,
                            "y_edges": shifted.y_edges, "z_edges": shifted.z_edges})
    series = AtmosphereSeries(_series(tmp_path, [_snapshot(0.0), shifted]))
    synthesiser = RasterSynthesiser(series, _settings())
    exposure = raster_module.Exposure(0, 0 * u.Mm, 5 * u.s, 15 * u.s)
    with pytest.raises(ValueError, match="different x grid"):
        synthesiser.exposure_spectra(exposure, 0.4 * u.arcsec)


def test_the_rebinning_keeps_the_raster_where_it_is(tmp_path, flat_goft):
    """Spatial rebinning keeps the columns at their slit positions."""
    from eclipse.config import Detector_SWC, Simulation
    from eclipse.data_processing import rebin_atmosphere
    from eclipse.utils import distance_to_angle

    series = AtmosphereSeries(_series(tmp_path, [_snapshot(0.0), _snapshot(10.0)]))
    synthesiser = RasterSynthesiser(series, _settings())
    plan = RasterPlan(start=0 * u.s, steps=4, centre=0.5 * CELL)
    cube = synthesiser.summed_cube(plan, 0.4 * u.arcsec, 2 * u.s, LINE)
    rebinned = rebin_atmosphere(cube, Detector_SWC(),
                                Simulation(instrument="SWC", slit_width=0.4 * u.arcsec, ncpu=1))

    assert rebinned.data.shape[1] == 4
    expected = distance_to_angle(cube.meta["positions"]).to_value(u.arcsec)
    # The two sky axes are coupled, so the coordinates come as a grid; every
    # row has the same scan positions.
    scan = rebinned.axis_world_coords(1)[0]
    assert scan.Tx.to_value(u.arcsec)[0] == pytest.approx(expected, abs=1e-6)

    # A strip cropped to one 0.2 arcsec row is smaller than a 1 arcsec EIS
    # pixel, and the rebinning raises rather than returning nothing. Two
    # 1 arcsec slit positions keep the raster inside the box.
    from eclipse.config import Detector_EIS
    one_row = RasterSynthesiser(series, _settings(crop_y=(0 * u.Mm, 0.5 * CELL)))
    narrow = one_row.summed_cube(RasterPlan(start=0 * u.s, steps=2, centre=0.5 * CELL),
                                 1 * u.arcsec, 2 * u.s, LINE)
    assert narrow.data.shape[0] == 1
    with pytest.raises(ValueError, match="smaller than one detector pixel"):
        rebin_atmosphere(narrow, Detector_EIS(),
                         Simulation(instrument="EIS", slit_width=1 * u.arcsec, ncpu=1))


def test_a_static_atmosphere_one_cell_wide_synthesises(tmp_path, monkeypatch):
    """A single column takes its width from its edges, so the line cube still has a WCS."""
    from eclipse import synthesis
    column = Atmosphere(temperature=np.full((4, 6, 1), TEMPERATURE.value) * u.K,
                        electron_density=np.full((4, 6, 1), ELECTRON_DENSITY.value) / u.cm**3,
                        velocity_z=np.zeros((4, 6, 1)) * u.km / u.s,
                        x_edges=np.array([-0.5, 0.5]) * CELL, y_edges=(np.arange(7) - 3) * CELL,
                        z_edges=np.arange(5) * 0.1 * u.Mm)
    path = write_atmosphere(column, tmp_path / "column.h5")
    monkeypatch.setattr(sys, "argv", ["synthesise-spectra", "--atmosphere", str(path),
                                      "--lines", LINE, "--output-dir", str(tmp_path / "out"),
                                      "--output-name", "column.h5"])
    monkeypatch.setattr(synthesis, "compute_goft_fiasco", _flat_goft)
    synthesis.main()
    cube = load_synthesis(tmp_path / "out" / "column.h5")["line_cubes"][LINE]
    assert cube.data.shape[:2] == (6, 1)
    assert cube.wcs.wcs.cdelt[1] == pytest.approx(CELL.value)
    assert cube.axis_world_coords(1)[0].to_value(u.Mm) == pytest.approx([0.0])


def test_the_raster_cube_has_one_column_per_exposure_at_its_position(tmp_path, flat_goft):
    snapshots = [_snapshot(t, density_scale=1.0 + t / 10) for t in (0.0, 10.0, 20.0, 30.0)]
    series = AtmosphereSeries(_series(tmp_path, snapshots))
    synthesiser = RasterSynthesiser(series, _settings())
    plan = RasterPlan(start=0 * u.s, steps=3, repeats=1)

    cubes = synthesiser.line_cubes(plan, 0.4 * u.arcsec, 10 * u.s)
    cube = cubes[LINE]
    assert cube.data.shape == (SHAPE[1], 3, synthesiser.vel_grid.size)
    step = angle_to_distance(0.4 * u.arcsec).to_value(u.Mm)
    x = cube.axis_world_coords(1)[0].to_value(u.Mm)
    assert x == pytest.approx([-step, 0.0, step])
    assert cube.meta["raster"] is True
    assert cube.meta["starts"].to_value(u.s) == pytest.approx([0.0, 10.0, 20.0])
    assert cube.meta["velocity_convention"]
    # Each exposure falls in one snapshot and the density grows with time, so
    # the columns brighten along the raster as the density squared.
    columns = cube.data.sum(axis=(0, 2))
    assert columns / columns[0] == pytest.approx([1.0, 4.0, 9.0], rel=1e-6)

    summed = synthesiser.summed_cube(plan, 0.4 * u.arcsec, 10 * u.s, LINE)
    assert summed.data == pytest.approx(cube.data)
    assert summed.meta["combined_lines"] == [LINE]

    # As in a static line cube, the reference pixel is at the middle of the
    # raster, with the grid's coordinate there.
    assert cube.wcs.wcs.crpix[1] == pytest.approx(2.0)
    assert cube.wcs.wcs.crval[1] == pytest.approx(0.0)
    assert cube.wcs.wcs.crpix[2] == pytest.approx((SHAPE[1] + 1) / 2)
    y = cube.axis_world_coords(0)[0].to_value(u.Mm)
    assert y == pytest.approx(synthesiser.series.y_edges.to_value(u.Mm)[:-1] + CELL.value / 2)

    # A sit-and-stare of two exposures is two cubes of one column each, at
    # the same position, one exposure apart.
    stare = RasterPlan(start=0 * u.s, repeats=2)
    for repeat in range(2):
        one = synthesiser.line_cubes(stare, 0.4 * u.arcsec, 10 * u.s, repeat=repeat)[LINE]
        assert one.data.shape[1] == 1
        assert one.wcs.wcs.cdelt[1] == pytest.approx(step)
        assert one.axis_world_coords(1)[0].to_value(u.Mm) == pytest.approx([0.0])
        assert one.meta["starts"].to_value(u.s) == pytest.approx([10.0 * repeat])
        assert one.meta["repeat"] == repeat
    with pytest.raises(ValueError, match="say which one"):
        synthesiser.line_cubes(stare, 0.4 * u.arcsec, 10 * u.s)

    with pytest.raises(ValueError, match="outside the series"):
        synthesiser.line_cubes(RasterPlan(start=35 * u.s), 0.4 * u.arcsec, 10 * u.s)
    with pytest.raises(ValueError, match="not among the synthesised lines"):
        synthesiser.summed_cube(plan, 0.4 * u.arcsec, 10 * u.s, "Fe09_171.0730")


def test_a_raster_can_step_towards_decreasing_x(tmp_path, flat_goft):
    """A raster stepping towards decreasing x, as the deprecated dynamic mode did.

    The image is the same way round, with its times reversed.
    """
    snapshots = [_snapshot(t, density_scale=1.0 + t / 10) for t in (0.0, 10.0, 20.0, 30.0)]
    synthesiser = RasterSynthesiser(AtmosphereSeries(_series(tmp_path, snapshots)), _settings())
    step = angle_to_distance(0.4 * u.arcsec).to_value(u.Mm)

    plan = RasterPlan(start=0 * u.s, steps=3, direction="decreasing")
    assert [e.position.to_value(u.Mm) for e in plan.exposures(
        0.4 * u.arcsec, 10 * u.s, 0 * u.Mm)] == pytest.approx([step, 0.0, -step])
    cube = synthesiser.line_cubes(plan, 0.4 * u.arcsec, 10 * u.s)[LINE]
    assert cube.axis_world_coords(1)[0].to_value(u.Mm) == pytest.approx([-step, 0.0, step])
    assert cube.wcs.wcs.cdelt[1] == pytest.approx(step)
    assert cube.meta["starts"].to_value(u.s) == pytest.approx([20.0, 10.0, 0.0])
    columns = cube.data.sum(axis=(0, 2))
    assert columns / columns[-1] == pytest.approx([9.0, 4.0, 1.0], rel=1e-6)

    with pytest.raises(ValueError, match="'increasing' or 'decreasing'"):
        RasterPlan(start=0 * u.s, direction="-x")


def test_a_plan_the_series_cannot_hold_is_refused_before_anything_is_synthesised(tmp_path):
    """Every slit width and exposure time of the sweep is checked, not only the first."""
    series = AtmosphereSeries(_series(tmp_path, [_snapshot(t) for t in (0.0, 10.0, 20.0)]))
    plan = RasterPlan(start=0 * u.s, steps=3)
    RasterSynthesiser.check_plan(series, plan, [0.2 * u.arcsec], [5 * u.s, 10 * u.s])
    with pytest.raises(ValueError, match="outside the series"):
        RasterSynthesiser.check_plan(series, plan, [0.2 * u.arcsec], [5 * u.s, 20 * u.s])
    with pytest.raises(ValueError, match="reaches outside the atmosphere"):
        RasterSynthesiser.check_plan(series, RasterPlan(start=0 * u.s, steps=12),
                                     [0.2 * u.arcsec, 0.4 * u.arcsec], [1 * u.s])
    alone = AtmosphereSeries(_series(tmp_path / "one", [_snapshot(0.0)]))
    with pytest.raises(ValueError, match="series of one snapshot"):
        RasterSynthesiser.check_plan(alone, plan, [0.2 * u.arcsec], [1 * u.s])


# ----------------------------------------------------------------------
# Through the instrument run
# ----------------------------------------------------------------------
def _config(tmp_path, series_glob, **extra):
    config = {
        "instrument": "SWC",
        "atmosphere_series": series_glob,
        "reference_line": LINE,
        "n_iter": 2,
        "ncpu": 1,
        "fit_signals": "dn",
        "synthesis": {"lines": [LINE]},
        "raster": {"start": "0 s", "steps": 2, "repeats": 2},
        "simulation": {"slit_width": "0.4 arcsec", "expos": ["5 s", "10 s"], "psf": False},
        **extra,
    }
    path = tmp_path / "series.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


def test_the_contribution_functions_can_be_computed_in_temperature_chunks(tmp_path, monkeypatch):
    """The `synthesis` section accepts `goft_temperature_chunk`, as synthesise-spectra does."""
    from eclipse.main import _parse_synthesis_settings
    received = {}

    def recording_goft(lines, **kwargs):
        received.update(kwargs)
        return _flat_goft(lines, **kwargs)

    monkeypatch.setattr(raster_module, "compute_goft_fiasco", recording_goft)
    settings = _parse_synthesis_settings({"synthesis": {"lines": [LINE],
                                                        "goft_temperature_chunk": 10}})
    synthesiser = RasterSynthesiser(AtmosphereSeries(_series(tmp_path, [_snapshot(0.0)])), settings)
    synthesiser._synthesise_strip(0, 0, 1)
    assert received["temperature_chunk"] == 10


def test_an_instrument_run_sweeps_the_exposure_over_a_series(tmp_path, monkeypatch, flat_goft):
    snapshots = [_snapshot(t, density_scale=1.0 + t / 10) for t in (0.0, 10.0, 20.0, 30.0)]
    _series(tmp_path / "series", snapshots)
    config = _config(tmp_path, str(tmp_path / "series" / "*.h5"))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["eclipse", "--config", str(config)])
    from eclipse.main import main as run_main
    run_main()

    saved = load_results(tmp_path / "run" / "result" / "series.h5")
    # Two exposure times and two rasters: four observations.
    assert len(saved["results"]["all_combinations"]) == 4
    raster = saved["raster"]
    assert raster["plan"].steps == 2
    assert [str(p) for p in raster["series"]] == sorted(str(p) for p in raster["series"])
    assert raster["times"].to_value(u.s) == pytest.approx([0.0, 10.0, 20.0, 30.0])
    keys = sorted(raster["cubes"])
    assert [(k[1], k[2]) for k in keys] == [(5.0, 0), (5.0, 1), (10.0, 0), (10.0, 1)]
    # The second exposure of the 10 s raster (10 to 20 s) sees the second
    # snapshot, and that of the 5 s raster (5 to 10 s) still sees the first,
    # so the second column is brighter at 10 s.
    short, long = (raster["cubes"][k].data.sum(axis=(0, 2)) for k in (keys[0], keys[2]))
    assert long[1] > short[1]
    assert long[0] == pytest.approx(short[0], rel=1e-6)
    # The second raster of the 5 s sweep starts 10 s in and sees the second snapshot.
    second = raster["cubes"][keys[1]]
    assert second.meta["repeat"] == 1
    assert second.meta["starts"].to_value(u.s) == pytest.approx([10.0, 15.0])
    assert second.data.sum() > raster["cubes"][keys[0]].data.sum()
    assert saved["cube_sim"].meta["raster"] is True

    from eclipse import get_results_for_combination, load_instrument_response_results
    results = load_instrument_response_results(tmp_path / "run" / "result" / "series.h5")
    chosen = get_results_for_combination(results, **{
        "simulation.slit_width": 0.4 * u.arcsec, "simulation.expos": 5 * u.s,
        "offchip_bin_slit": 1, "raster.repeat": 1})
    assert chosen["parameters"]["raster.repeat"] == 1


def test_a_series_run_refuses_what_it_cannot_do(tmp_path, monkeypatch, flat_goft):
    _series(tmp_path / "series", [_snapshot(0.0), _snapshot(10.0)])
    glob_pattern = str(tmp_path / "series" / "*.h5")
    monkeypatch.chdir(tmp_path)
    from eclipse.main import main as run_main

    def run(**extra):
        config = _config(tmp_path, glob_pattern, **extra)
        monkeypatch.setattr(sys, "argv", ["eclipse", "--config", str(config)])
        run_main()

    with pytest.raises(ValueError, match="only one of"):
        run(synthesis_file="x.pkl")
    with pytest.raises(ValueError, match="'raster.start' is needed"):
        run(raster={"steps": 2})
    with pytest.raises(ValueError, match="Unrecognised 'raster' section"):
        run(raster={"start": "0 s", "cadance": "5 s"})
    with pytest.raises(ValueError, match="not one of 'synthesis.lines'"):
        run(reference_line="Fe09_171.0730")
    for key, value, match in (("n_workers", 2.7, "whole number of 0 or more"),
                              ("goft_temperature_chunk", 0, "whole number of 1 or more"),
                              ("mass_per_electron", "1.29 u", "number of atomic mass units")):
        with pytest.raises(ValueError, match=f"'synthesis.{key}' must be a {match}"):
            run(synthesis={"lines": [LINE], key: value})
    # The plan is checked before the contribution functions are computed, for
    # every exposure time of the sweep.
    monkeypatch.setattr(raster_module, "compute_goft_fiasco", None)
    with pytest.raises(ValueError, match="outside the series"):
        run(simulation={"slit_width": "0.4 arcsec", "expos": ["5 s", "15 s"], "psf": False})
    # An empty reference_line means the first line (docs/observe/rasters.md), so
    # the run gets as far.
    with pytest.raises(ValueError, match="outside the series"):
        run(reference_line=None)
    with pytest.raises(FileNotFoundError, match="matches no file"):
        run(atmosphere_series=str(tmp_path / "nowhere" / "*.h5"))
    with pytest.raises(ValueError, match="belongs to an 'atmosphere_series' or 'synthesis_series' run"):
        config = tmp_path / "plain.yaml"
        config.write_text(yaml.safe_dump({"instrument": "SWC", "uniform_intensity": "100 erg / (s cm2 sr)",
                                          "raster": {"start": "0 s"}}))
        monkeypatch.setattr(sys, "argv", ["eclipse", "--config", str(config)])
        run_main()


# ----------------------------------------------------------------------
# A series of synthesis files
# ----------------------------------------------------------------------
# On the detector, the two routes get their wavelengths from WCSs with
# different reference pixels, which differ in the last bit (about 4e-22 cm at
# 195 Angstrom). That is about 1e-11 of a 5 km/s synthesis bin (3e-11 cm), and
# the resampled spectra can differ by as much.
DETECTOR_ROUNDING = 1e-10


def _assert_close(found, expected, rel=1e-12):
    """Equal to rounding: no element further from `expected` than `rel` of its largest."""
    found, expected = np.asarray(found), np.asarray(expected)
    assert found.shape == expected.shape
    assert np.max(np.abs(found - expected)) <= rel * np.max(np.abs(expected))


def _synthesise(out_dir, atmospheres, monkeypatch):
    """Synthesise each atmosphere file with ECLIPSE and the flat contribution function."""
    from eclipse import synthesis
    monkeypatch.setattr(synthesis, "compute_goft_fiasco", _flat_goft)
    paths = []
    for index, atmosphere in enumerate(atmospheres):
        name = f"synth_{index}.h5"
        monkeypatch.setattr(sys, "argv", ["synthesise-spectra", "--atmosphere", str(atmosphere),
                                          "--lines", LINE, "--output-dir", str(out_dir),
                                          "--output-name", name])
        synthesis.main()
        paths.append(out_dir / name)
    return paths


def _ramp(times=(0.0, 10.0, 20.0, 30.0)):
    """Snapshots that brighten and speed up with time, with two distinct columns."""
    return [_snapshot(t, density_scale=1.0 + t / 10, velocity=t / 2,
                      columns={5: (2.0 + t / 10, -10.0), 8: (0.5, 30.0)}) for t in times]


def test_a_series_of_eclipse_syntheses_is_seen_as_the_atmospheres_they_came_from(tmp_path, monkeypatch, flat_goft):
    """Observing a synthesis file per snapshot matches synthesising under the slit."""
    from eclipse.config import Detector_SWC, Simulation
    from eclipse.data_processing import rebin_atmosphere, rebin_spectra

    atmospheres = _series(tmp_path / "atmospheres", _ramp())
    syntheses = _synthesise(tmp_path / "syntheses", atmospheres, monkeypatch)
    # The synthesis keeps each snapshot's time, which places it in the series.
    assert read_synthesis(syntheses[2]).time == 20.0 * u.s

    from_atmospheres = RasterSynthesiser(AtmosphereSeries(atmospheres), _settings())
    from_syntheses = SynthesisRaster(SynthesisSeries(syntheses, LINE))
    # Exposures of 7 s from 2 s, some within one snapshot and some across two.
    plan = RasterPlan(start=2 * u.s, steps=4, centre=0.5 * CELL)
    for slit_width in (0.2 * u.arcsec, 0.4 * u.arcsec):
        cube = from_atmospheres.summed_cube(plan, slit_width, 7 * u.s, LINE)
        synthesis, meta = from_syntheses.synthesis(plan, slit_width, 7 * u.s)
        _assert_close(synthesis.summed(LINE).to_value(RADIANCE_UNIT), cube.data)
        assert meta["positions"].to_value(u.Mm) == pytest.approx(cube.meta["positions"].to_value(u.Mm))
        assert meta["starts"].to_value(u.s) == pytest.approx(cube.meta["starts"].to_value(u.s))

        # And on the detector, where the columns stay one per exposure.
        sim = Simulation(instrument="SWC", slit_width=slit_width, ncpu=1)
        expected = rebin_atmosphere(cube, Detector_SWC(), sim)
        found = rebin_spectra(synthesis, LINE, Detector_SWC(), sim, meta=meta)
        assert found.data.shape[1] == 4
        _assert_close(found.data, expected.data, rel=DETECTOR_ROUNDING)
        assert list(found.wcs.wcs.ctype) == list(expected.wcs.wcs.ctype)
        for field in ("crpix", "crval", "cdelt"):
            assert getattr(found.wcs.wcs, field) == pytest.approx(getattr(expected.wcs.wcs, field),
                                                                  rel=1e-12)


def test_an_instrument_run_observes_a_synthesis_series_as_its_atmosphere_series(tmp_path, monkeypatch, flat_goft):
    atmospheres = _series(tmp_path / "atmospheres", _ramp())
    _synthesise(tmp_path / "syntheses", atmospheres, monkeypatch)
    noise_free = {"slit_width": "0.4 arcsec", "expos": ["5 s", "10 s"], "psf": False, "noise": False}
    by_atmosphere = _config(tmp_path, str(tmp_path / "atmospheres" / "*.h5"), simulation=noise_free,
                            n_iter=1)
    config = yaml.safe_load(by_atmosphere.read_text())
    del config["atmosphere_series"], config["synthesis"]
    config["synthesis_series"] = str(tmp_path / "syntheses" / "*.h5")
    by_synthesis = tmp_path / "syntheses.yaml"
    by_synthesis.write_text(yaml.safe_dump(config))

    monkeypatch.chdir(tmp_path)
    from eclipse.main import main as run_main
    saved = {}
    for path in (by_atmosphere, by_synthesis):
        monkeypatch.setattr(sys, "argv", ["eclipse", "--config", str(path)])
        run_main()
        saved[path.stem] = load_results(tmp_path / "run" / "result" / f"{path.stem}.h5")
    atmosphere_run, synthesis_run = saved["series"], saved["syntheses"]

    assert sorted(synthesis_run["cube_reb_dict"]) == sorted(atmosphere_run["cube_reb_dict"])
    for key, cube in atmosphere_run["cube_reb_dict"].items():
        _assert_close(synthesis_run["cube_reb_dict"][key].data, cube.data, rel=DETECTOR_ROUNDING)
        seen = synthesis_run["raster"]["cubes"][key]
        _assert_close(seen.data, atmosphere_run["raster"]["cubes"][key].data)
        assert seen.meta["starts"].to_value(u.s) == pytest.approx(
            atmosphere_run["raster"]["cubes"][key].meta["starts"].to_value(u.s))
    for key, combo in atmosphere_run["results"]["all_combinations"].items():
        assert np.array_equal(synthesis_run["results"]["all_combinations"][key]["first_dn_signal_data"],
                              combo["first_dn_signal_data"])
    raster = synthesis_run["raster"]
    assert raster["times"].to_value(u.s) == pytest.approx([0.0, 10.0, 20.0, 30.0])
    assert [p.split("/")[-1] for p in raster["series"]] == [f"synth_{i}.h5" for i in range(4)]
    assert raster["settings"] is None and raster["hdf5_dbase_root"] is None


# A line profile on wavelengths denser in the core, as from optically thick
# codes, and bright enough for the detector to count.
UNEVEN = REST + np.concatenate([np.linspace(-0.3, -0.05, 6), np.linspace(-0.04, 0.04, 17),
                                np.linspace(0.05, 0.3, 6)]) * u.Angstrom
PEAK = 2.0e4 * u.erg / (u.s * u.cm**2 * u.sr * u.Angstrom)


def _other_code_file(path, time, scale, wavelength=UNEVEN, x_edges=None, extra=None):
    """Synthesis file as another code might write it.

    Each column is the line profile times its value in `scale`.
    """
    ny = SHAPE[1]
    profile = np.exp(-0.5 * ((wavelength - REST) / (0.02 * u.Angstrom)).decompose().value ** 2)
    intensity = np.ones((ny, 1, 1)) * np.asarray(scale, float)[None, :, None] * profile
    lines = {LINE: SpectralLine(intensity=intensity * PEAK, wavelength=wavelength,
                                rest_wavelength=REST), **(extra or {})}
    edges = _edges()
    synthesis = Synthesis(lines=lines, x_edges=edges["x_edges"] if x_edges is None else x_edges,
                          y_edges=edges["y_edges"], source="another code",
                          time=None if time is None else time * u.s)
    return write_synthesis(synthesis, path)


def test_an_exposure_of_a_synthesis_series_averages_over_the_slit_and_over_time(tmp_path):
    nx = SHAPE[2]
    first = np.ones(nx)
    first[7] = 2.0
    paths = [_other_code_file(tmp_path / "a.h5", 0.0, first),
             _other_code_file(tmp_path / "b.h5", 10.0, 3.0 * np.ones(nx))]
    raster = SynthesisRaster(SynthesisSeries(paths, LINE))
    profile = raster.column_spectra(0, 6)[LINE]
    # In ECLIPSE's radiance unit, per cm rather than per Angstrom.
    assert profile.max() == pytest.approx(PEAK.to_value(RADIANCE_UNIT))

    # A slit two cells wide on the boundary of columns 6 and 7, with half its
    # exposure in each snapshot.
    exposure = raster_module.Exposure(0, CELL, 5 * u.s, 15 * u.s)
    spectra = raster.exposure_spectra(exposure, 0.4 * u.arcsec)[LINE]
    expected = 0.5 * (0.5 * 1.0 + 0.5 * 2.0) + 0.5 * 3.0
    assert spectra == pytest.approx(expected * profile, rel=1e-12)
    # Column 6 of the first snapshot was already read; then column 7 of the
    # first, and 6 and 7 of the second as one strip.
    assert raster.strips_read == 3
    with pytest.raises(ValueError, match="outside the image"):
        raster.columns_under(10 * CELL, 0.4 * u.arcsec)


def test_a_synthesis_series_goes_onto_the_detector_one_column_per_exposure(tmp_path):
    from eclipse.config import Detector_SWC, Simulation
    from eclipse.data_processing import rebin_spectra
    from eclipse.utils import distance_to_angle

    nx = SHAPE[2]
    paths = [_other_code_file(tmp_path / f"{i}.h5", t, (1.0 + t / 10) * np.ones(nx))
             for i, t in enumerate((0.0, 10.0, 20.0))]
    raster = SynthesisRaster(SynthesisSeries(paths, LINE))
    synthesis, meta = raster.synthesis(RasterPlan(start=0 * u.s, steps=2, centre=0.5 * CELL),
                                       0.4 * u.arcsec, 10 * u.s)
    assert synthesis.shape == (SHAPE[1], 2)
    assert not synthesis.evenly_spaced(LINE)
    rebinned = rebin_spectra(synthesis, LINE, Detector_SWC(),
                             Simulation(instrument="SWC", slit_width=0.4 * u.arcsec, ncpu=1),
                             meta=meta)
    assert rebinned.data.shape[1] == 2
    assert rebinned.meta["raster"] is True
    assert rebinned.meta["combined_lines"] == [LINE] and rebinned.meta["summed_intensity"]
    assert rebinned.meta["integration_axis"] == "z"
    scan = rebinned.axis_world_coords(1)[0]
    expected = distance_to_angle(meta["positions"]).to_value(u.arcsec)
    assert scan.Tx.to_value(u.arcsec)[0] == pytest.approx(expected, abs=1e-6)
    # The second exposure, from 10 to 20 s, sees the second snapshot, twice as bright.
    columns = rebinned.data.sum(axis=(0, 2))
    assert columns[1] / columns[0] == pytest.approx(2.0, rel=1e-9)

    # The raster keeps the integration axis of its files.
    import dataclasses
    along_x = [write_synthesis(dataclasses.replace(read_synthesis(path), integration_axis="x"),
                               tmp_path / f"along_x_{i}.h5") for i, path in enumerate(paths)]
    synthesis, _ = SynthesisRaster(SynthesisSeries(along_x, LINE)).synthesis(
        RasterPlan(start=0 * u.s, steps=2, centre=0.5 * CELL), 0.4 * u.arcsec, 10 * u.s)
    assert synthesis.integration_axis == "x"

    # Each line keeps the atom and ion given in its files.
    identified = []
    for i, path in enumerate(paths):
        base = read_synthesis(path)
        identified.append(write_synthesis(dataclasses.replace(base, lines={
            LINE: dataclasses.replace(base.lines[LINE], atom=26, ion=12)}),
            tmp_path / f"identified_{i}.h5"))
    synthesis, _ = SynthesisRaster(SynthesisSeries(identified, LINE)).synthesis(
        RasterPlan(start=0 * u.s, steps=2, centre=0.5 * CELL), 0.4 * u.arcsec, 10 * u.s)
    assert synthesis.summed_meta(LINE)["atom"] == 26 and synthesis.summed_meta(LINE)["ion"] == 12


def test_a_synthesis_series_refuses_files_that_do_not_fit_together(tmp_path):
    import dataclasses

    from eclipse.utils import distance_to_angle

    nx = SHAPE[2]
    ones = np.ones(nx)
    good = [_other_code_file(tmp_path / "a.h5", 0.0, ones),
            _other_code_file(tmp_path / "b.h5", 10.0, ones)]
    with pytest.raises(ValueError, match="records no time"):
        SynthesisSeries(good + [_other_code_file(tmp_path / "untimed.h5", None, ones)], LINE)
    with pytest.raises(ValueError, match="same time"):
        SynthesisSeries(good + [_other_code_file(tmp_path / "twin.h5", 10.0, ones)], LINE)
    shifted = _edges()["x_edges"] + 0.5 * CELL
    with pytest.raises(ValueError, match="different x grid"):
        SynthesisSeries(good + [_other_code_file(tmp_path / "shifted.h5", 20.0, ones,
                                                 x_edges=shifted)], LINE)
    with pytest.raises(ValueError, match="different wavelengths"):
        SynthesisSeries(good + [_other_code_file(tmp_path / "regridded.h5", 20.0, ones,
                                                 wavelength=UNEVEN * (1 + 1e-6))], LINE)
    blend = SpectralLine(intensity=np.ones((SHAPE[1], nx, UNEVEN.size)) * PEAK,
                         wavelength=UNEVEN, rest_wavelength=REST + 0.06 * u.Angstrom)
    with pytest.raises(ValueError, match="must have the same"):
        SynthesisSeries(good + [_other_code_file(tmp_path / "blended.h5", 20.0, ones,
                                                 extra={"Fe12_195.1790": blend})], LINE)
    dynamic = dataclasses.replace(read_synthesis(good[1]), time=20.0 * u.s)
    with pytest.raises(ValueError, match="dynamic mode"):
        SynthesisSeries(good + [write_synthesis(dynamic, tmp_path / "dynamic.h5",
                                                products={"dynamic_mode": {"enabled": True}})],
                        LINE)
    along_x = dataclasses.replace(read_synthesis(good[1]), time=20.0 * u.s, integration_axis="x")
    with pytest.raises(ValueError, match="share one view"):
        SynthesisSeries(good + [write_synthesis(along_x, tmp_path / "along_x.h5")], LINE)
    base = read_synthesis(good[1])
    identified = dataclasses.replace(base, time=20.0 * u.s, lines={
        LINE: dataclasses.replace(base.lines[LINE], atom=26, ion=12)})
    with pytest.raises(ValueError, match="the atom and ion"):
        SynthesisSeries(good + [write_synthesis(identified, tmp_path / "identified.h5")], LINE)
    # A series of one file cannot say how long that file lasts.
    with pytest.raises(ValueError, match="as a single snapshot, with 'synthesis_file'"):
        SynthesisSeries(good[:1], LINE).valid_until()
    # The slit is laid over pixels of one size, from the first file on.
    uneven = _other_code_file(tmp_path / "uneven.h5", -10.0, ones)
    with h5py.File(uneven, "r+") as f:
        f["x_edges"][1] += 0.25 * CELL.to_value(f["x_edges"].attrs["unit"])
    with pytest.raises(ValueError, match="uneven.h5: x_edges must be evenly spaced"):
        SynthesisSeries([uneven] + good, LINE)
    # The same image given in arcsec is the same image.
    in_arcsec = distance_to_angle(_edges()["x_edges"]).to(u.arcsec)
    series = SynthesisSeries(good + [_other_code_file(tmp_path / "arcsec.h5", 20.0, ones,
                                                      x_edges=in_arcsec)], LINE)
    assert len(series) == 3

    # The same lines in another order are the same lines; the first file's order is kept.
    def with_blend(path, time, blend_first):
        base = read_synthesis(_other_code_file(tmp_path / f"base_{time}.h5", time, ones))
        lines = [(LINE, base.lines[LINE]), ("Fe12_195.1790", blend)]
        return write_synthesis(dataclasses.replace(
            base, lines=dict(lines[::-1] if blend_first else lines)), path)

    series = SynthesisSeries([with_blend(tmp_path / "in_order.h5", 0.0, False),
                              with_blend(tmp_path / "reversed.h5", 10.0, True)], LINE)
    assert series.lines == [LINE, "Fe12_195.1790"]


def test_an_instrument_run_observes_another_codes_series(tmp_path, monkeypatch):
    nx = SHAPE[2]
    for index, time in enumerate((0.0, 10.0, 20.0, 30.0)):
        _other_code_file(tmp_path / "other" / f"snap_{index}.h5", time,
                         (1.0 + time / 10) * np.ones(nx))
    config = {"instrument": "SWC", "synthesis_series": str(tmp_path / "other" / "*.h5"),
              "n_iter": 2, "ncpu": 1, "fit_signals": "dn",
              "raster": {"start": "0 s", "steps": 2, "repeats": 2},
              "simulation": {"slit_width": "0.4 arcsec", "expos": "10 s", "psf": False}}
    path = tmp_path / "other.yaml"
    path.write_text(yaml.safe_dump(config))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["eclipse", "--config", str(path)])
    from eclipse.main import main as run_main
    run_main()

    saved = load_results(tmp_path / "run" / "result" / "other.h5")
    # The files hold one line, which is observed without a reference_line.
    assert len(saved["results"]["all_combinations"]) == 2
    for cube in saved["cube_reb_dict"].values():
        assert cube.data.shape[1] == 2
        assert cube.meta["line_name"] == LINE
    # The second raster starts at 20 s and sees the third and fourth snapshots.
    keys = sorted(saved["cube_reb_dict"])
    first, second = (saved["cube_reb_dict"][k].data.sum(axis=(0, 2)) for k in keys)
    assert second / first == pytest.approx([3.0 / 1.0, 4.0 / 2.0], rel=1e-9)
    # Uneven wavelengths have no WCS, so the spectra before the instrument are
    # not kept as a cube, as for a single synthesis file.
    assert all(cube is None for cube in saved["raster"]["cubes"].values())


def test_a_synthesis_series_run_refuses_what_it_cannot_do(tmp_path, monkeypatch):
    nx = SHAPE[2]
    for index, time in enumerate((0.0, 10.0)):
        _other_code_file(tmp_path / "other" / f"snap_{index}.h5", time, np.ones(nx))
    monkeypatch.chdir(tmp_path)
    from eclipse.main import main as run_main

    def run(**changes):
        config = {"instrument": "SWC", "synthesis_series": str(tmp_path / "other" / "*.h5"),
                  "n_iter": 2, "ncpu": 1, "raster": {"start": "0 s"},
                  "simulation": {"slit_width": "0.4 arcsec", "expos": "5 s", "psf": False}}
        config.update(changes)
        config = {key: value for key, value in config.items() if value is not None}
        path = tmp_path / "refused.yaml"
        path.write_text(yaml.safe_dump(config))
        monkeypatch.setattr(sys, "argv", ["eclipse", "--config", str(path)])
        run_main()

    with pytest.raises(ValueError, match="only one of"):
        run(atmosphere_series=str(tmp_path / "other" / "*.h5"))
    with pytest.raises(ValueError, match="belongs to an 'atmosphere_series' run"):
        run(synthesis={"lines": [LINE]})
    with pytest.raises(ValueError, match="needs a 'raster:' section"):
        run(raster=None)
    with pytest.raises(ValueError, match="is not in"):
        run(reference_line="Fe09_171.0730")
    with pytest.raises(ValueError, match="outside the image"):
        run(raster={"start": "0 s", "centre": "5 Mm"})


def test_a_plan_of_an_even_number_of_steps_is_centred_between_two_of_them():
    steps = 2
    step = angle_to_distance(0.4 * u.arcsec).to_value(u.Mm)
    exposures = RasterPlan(start=0 * u.s, steps=steps).exposures(
        0.4 * u.arcsec, 2 * u.s, atmosphere_centre=1 * u.Mm, repeat=0)
    expected = 1.0 + (np.arange(steps) - (steps - 1) / 2) * step
    assert [e.position.to_value(u.Mm) for e in exposures] == pytest.approx(expected)


def test_a_series_given_as_mass_density_is_seen_as_its_electron_density(tmp_path, flat_goft):
    """The electron density is the mass density over the mass per free electron."""
    amu = 1.2
    electron = [_snapshot(t, density_scale=1.0 + t / 10, columns={5: (2.0, -10.0)})
                for t in (0.0, 10.0)]
    massive = [Atmosphere(temperature=a.temperature, velocity_z=a.velocity_z, time=a.time,
                          mass_density=(a.electron_density * amu * const.u).to(u.g / u.cm**3),
                          x_edges=a.x_edges, y_edges=a.y_edges, z_edges=a.z_edges)
               for a in electron]
    plan = RasterPlan(start=2 * u.s, steps=3)
    (tmp_path / "ne").mkdir()
    (tmp_path / "rho").mkdir()
    expected = RasterSynthesiser(AtmosphereSeries(_series(tmp_path / "ne", electron)),
                                 _settings()).summed_cube(plan, 0.4 * u.arcsec, 5 * u.s, LINE)
    found = RasterSynthesiser(AtmosphereSeries(_series(tmp_path / "rho", massive)),
                              _settings(mass_per_electron=amu)).summed_cube(
                                  plan, 0.4 * u.arcsec, 5 * u.s, LINE)
    assert np.max(np.abs(found.data - expected.data)) <= 1e-12 * np.max(expected.data)


def test_a_series_given_as_proton_density_is_seen_as_its_electron_density(tmp_path, flat_goft,
                                                                          monkeypatch):
    """The electron density is the proton density over the ratio of protons to electrons."""
    from eclipse import atmosphere as atmosphere_module

    monkeypatch.setattr(atmosphere_module, "_proton_electron_ratios",
                        lambda abundance, hdf5_dbase_root=None: np.full(
                            atmosphere_module._RATIO_TEMPERATURES.shape, 0.8))
    electron = [_snapshot(t, density_scale=1.0 + t / 10, columns={5: (2.0, -10.0)})
                for t in (0.0, 10.0)]
    protons = [Atmosphere(temperature=a.temperature, velocity_z=a.velocity_z, time=a.time,
                          proton_density=0.8 * a.electron_density,
                          x_edges=a.x_edges, y_edges=a.y_edges, z_edges=a.z_edges)
               for a in electron]
    plan = RasterPlan(start=2 * u.s, steps=3)
    (tmp_path / "ne").mkdir()
    (tmp_path / "np").mkdir()
    expected = RasterSynthesiser(AtmosphereSeries(_series(tmp_path / "ne", electron)),
                                 _settings()).summed_cube(plan, 0.4 * u.arcsec, 5 * u.s, LINE)
    found = RasterSynthesiser(AtmosphereSeries(_series(tmp_path / "np", protons)),
                              _settings()).summed_cube(plan, 0.4 * u.arcsec, 5 * u.s, LINE)
    assert np.max(np.abs(found.data - expected.data)) <= 1e-6 * np.max(expected.data)


def test_a_raster_cube_is_labelled_with_the_wavelengths_it_was_synthesised_on(tmp_path, flat_goft):
    series = AtmosphereSeries(_series(tmp_path, [_snapshot(0.0), _snapshot(10.0)]))
    synthesiser = RasterSynthesiser(series, _settings())
    cube = synthesiser.line_cubes(RasterPlan(start=0 * u.s, steps=2), 0.4 * u.arcsec, 5 * u.s)[LINE]
    labelled = cube.axis_world_coords(2)[0].to_value(u.AA)
    assert labelled == pytest.approx(synthesiser._wl_grids[LINE].to_value(u.AA), rel=1e-12)


def test_the_telescopes_blur_across_the_slit_brings_in_the_columns_beside_it(tmp_path, flat_goft):
    from eclipse.sampling import pixel_weights
    from eclipse.utils import _fwhm_to_sigma

    series = AtmosphereSeries(_series(tmp_path, [_snapshot(0.0), _snapshot(10.0)]))
    synthesiser = RasterSynthesiser(series, _settings())
    assert synthesiser.columns_seen(CELL, 0.4 * u.arcsec)[:2] == (6, 8)
    first, last, weights = synthesiser.columns_seen(CELL, 0.4 * u.arcsec, 0.6 * u.arcsec)
    edges = series.x_edges.to_value(u.Mm)
    sigma = angle_to_distance(_fwhm_to_sigma(0.6 * u.arcsec)).to_value(u.Mm)
    slit = [CELL.to_value(u.Mm) - CELL.to_value(u.Mm), CELL.to_value(u.Mm) + CELL.to_value(u.Mm)]
    expected = pixel_weights(edges, slit, sigma, extend=True)[0]
    assert (first, last) == (np.flatnonzero(expected)[0], np.flatnonzero(expected)[-1] + 1)
    assert weights == pytest.approx(expected[first:last], rel=1e-12)
    assert first < 6 and last > 8 and weights.sum() == pytest.approx(1.0)
    # At the edge of the box, with nothing beyond it, the slit gets less.
    edge = series.x_edges[0] + 1.01 * CELL
    assert synthesiser.columns_seen(edge, 0.4 * u.arcsec, 0.6 * u.arcsec, extend=False)[2].sum() < 0.95


def test_an_instrument_run_observes_a_series_through_the_psf(tmp_path, monkeypatch, flat_goft):
    """Exposures are collected through the telescope's blur and put onto the pixels by the PSF."""
    import importlib

    from eclipse.config import Detector_SWC, Simulation, Telescope_EUVST
    from eclipse.data_processing import rebin_atmosphere
    from eclipse.radiometric import across_slit_fwhm

    snapshots = [_snapshot(t, columns={6: (3.0, 0.0)}) for t in (0.0, 10.0)]
    paths = _series(tmp_path / "series", snapshots)
    config = _config(tmp_path, str(tmp_path / "series" / "*.h5"),
                     raster={"start": "0 s", "steps": 2},
                     simulation={"slit_width": "0.4 arcsec", "expos": "5 s", "psf": True},
                     telescope={"psf_across_slit": "1 arcsec"})
    main_module = importlib.import_module("eclipse.main")
    observed = []
    real = main_module.monte_carlo

    def recording(cube, *args, **kwargs):
        observed.append(cube)
        return real(cube, *args, **kwargs)

    monkeypatch.setattr(main_module, "monte_carlo", recording)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["eclipse", "--config", str(config)])
    main_module.main()

    assert len(observed) == 1 and observed[0].meta["psf_applied"]
    # The resolution budget's blur across the slit adds to the optics'.
    across = across_slit_fwhm(Telescope_EUVST(psf_across_slit=1 * u.arcsec))
    synthesiser = RasterSynthesiser(AtmosphereSeries(paths), _settings())
    scene = synthesiser.summed_cube(RasterPlan(start=0 * u.s, steps=2), 0.4 * u.arcsec, 5 * u.s,
                                    LINE, across_slit=across)
    expected = rebin_atmosphere(
        scene, Detector_SWC(),
        Simulation(instrument="SWC", slit_width=0.4 * u.arcsec, psf=True, ncpu=1),
        tel=Telescope_EUVST(psf_across_slit=1 * u.arcsec))
    _assert_close(observed[0].data, expected.data, rel=1e-10)


def test_the_contribution_functions_are_worked_out_at_more_densities_as_later_snapshots_need(
        tmp_path, monkeypatch):
    """Snapshots are read as exposures need them, and the density grid grows as they are read."""
    calls = []

    def density_goft(lines, logN_min, logN_max, nN, **kwargs):
        calls.append((round(logN_min, 6), round(logN_max, 6)))
        goft, logT_grid, logN_grid = _flat_goft(lines, logN_min, logN_max, nN)
        for info in goft.values():
            info["g_tn"] = np.repeat(logN_grid[:, np.newaxis], logT_grid.size, axis=1)
        return goft, logT_grid, logN_grid

    monkeypatch.setattr(raster_module, "compute_goft_fiasco", density_goft)
    series = AtmosphereSeries(_series(tmp_path, [
        _snapshot(0.0), _snapshot(10.0, density_scale=10.0), _snapshot(20.0, density_scale=0.01)]))
    synthesiser = RasterSynthesiser(series, _settings())
    assert calls == [] and synthesiser.goft is None
    for snapshot in range(3):
        synthesiser._synthesise_strip(snapshot, 0, 1)
    # 1e9 needs 10^8.8 to 10^9.1, 1e10 needs 10^9.7 to 10^10.3 and 1e7
    # 10^6.7 to 10^7.3, and the grid grows without gaps.
    assert calls == [(8.8, 9.1), (9.4, 10.3), (6.7, 8.5)]
    assert np.allclose(synthesiser.logN_grid, np.arange(6.7, 10.35, 0.3))
    assert np.array_equal(synthesiser.goft[LINE]["g_tn"][:, 0], synthesiser.logN_grid)
    # Nothing new is needed a second time.
    synthesiser._synthesise_strip(1, 1, 2)
    assert len(calls) == 3


def test_each_transition_of_a_line_is_worked_out_at_the_densities_later_snapshots_need(
        tmp_path, monkeypatch):
    def blend_goft(lines, logN_min, logN_max, nN, **kwargs):
        goft, logT_grid, logN_grid = _flat_goft(lines, logN_min, logN_max, nN)
        for info in goft.values():
            parts = np.stack([np.repeat(scale * logN_grid[:, np.newaxis], logT_grid.size,
                                        axis=1) for scale in (1.0, 2.0)])
            info["g_tn"] = parts.sum(axis=0)
            info["blend"] = {"wl0": u.Quantity([REST, REST + 0.002 * u.AA]).to(u.cm),
                             "g_tn": parts, "transition": np.array([0, 1])}
        return goft, logT_grid, logN_grid

    monkeypatch.setattr(raster_module, "compute_goft_fiasco", blend_goft)
    series = AtmosphereSeries(_series(tmp_path, [
        _snapshot(0.0), _snapshot(10.0, density_scale=10.0), _snapshot(20.0, density_scale=0.01)]))
    synthesiser = RasterSynthesiser(series, _settings())
    for snapshot in range(3):
        synthesiser._synthesise_strip(snapshot, 0, 1)
    blend = synthesiser.goft[LINE]["blend"]["g_tn"]
    assert np.array_equal(blend[0][:, 0], synthesiser.logN_grid)
    assert np.array_equal(blend[1][:, 0], 2 * synthesiser.logN_grid)
    assert np.array_equal(synthesiser.goft[LINE]["g_tn"], blend.sum(axis=0))


def test_a_small_cache_drops_columns_and_gives_the_same_raster(tmp_path, flat_goft):
    """Columns dropped from a full cache are fetched again, and the cubes do not change."""
    snapshots = [_snapshot(t, density_scale=1.0 + t / 10) for t in (0.0, 10.0, 20.0, 30.0)]
    series = AtmosphereSeries(_series(tmp_path, snapshots))
    plan = RasterPlan(start=0 * u.s, steps=3, repeats=1)
    roomy = RasterSynthesiser(series, _settings())
    tight = RasterSynthesiser(series, _settings())
    tight.cache_bytes = 1
    for width in (0.4 * u.arcsec, 0.2 * u.arcsec, 0.4 * u.arcsec):
        expected = roomy.line_cubes(plan, width, 10 * u.s)[LINE].data
        got = tight.line_cubes(plan, width, 10 * u.s)[LINE].data
        assert np.array_equal(got, expected)
    # One column is kept at the least; the roomy cache kept every one.
    assert len(tight._columns) == 1 and len(roomy._columns) > 1
    assert tight.strips_synthesised > roomy.strips_synthesised


def test_a_raster_fetches_its_columns_before_its_exposures(tmp_path, flat_goft, monkeypatch):
    """Each snapshot's columns for the whole raster come in one strip, not one per exposure."""
    snapshots = [_snapshot(t) for t in (0.0, 30.0)]
    series = AtmosphereSeries(_series(tmp_path, snapshots))
    synthesiser = RasterSynthesiser(series, _settings())
    strips = []
    synthesise_strip = synthesiser._synthesise_strip

    def recording(snapshot, first, last):
        strips.append((snapshot, first, last))
        synthesise_strip(snapshot, first, last)

    monkeypatch.setattr(synthesiser, "_synthesise_strip", recording)
    synthesiser.line_cubes(RasterPlan(start=0 * u.s, steps=3, repeats=1), 0.4 * u.arcsec,
                           10 * u.s)
    # One strip per snapshot, the first covering all three slit positions.
    assert len(strips) == len({snapshot for snapshot, _, _ in strips})
    assert strips[0][0] == 0 and strips[0][2] - strips[0][1] >= 3


def _goft_at_named_wavelengths(lines, logN_min=8.0, logN_max=10.0, nN=21, **kwargs):
    """As `_flat_goft`, with each line at the wavelength in its name."""
    goft, logT_grid, logN_grid = _flat_goft(lines, logN_min, logN_max, nN)
    for name, info in goft.items():
        info["wl0"] = (float(name.split("_")[1]) * u.Angstrom).to(u.cm)
    return goft, logT_grid, logN_grid


def test_a_raster_synthesises_only_the_lines_reaching_the_window(tmp_path, monkeypatch):
    """Lines outside the reference window are left out, and the summed cube is unchanged."""
    monkeypatch.setattr(raster_module, "compute_goft_fiasco", _goft_at_named_wavelengths)
    series = AtmosphereSeries(_series(tmp_path, [_snapshot(0.0), _snapshot(30.0)]))
    lines = (LINE, "Fe12_195.1790", "Fe09_171.0730")
    plan = RasterPlan(start=0 * u.s, steps=2, repeats=1)
    every = RasterSynthesiser(series, SynthesisSettings(lines=lines))
    reaching = RasterSynthesiser(series, SynthesisSettings(lines=lines), reference_line=LINE)
    expected = every.summed_cube(plan, 0.4 * u.arcsec, 10 * u.s, LINE)
    got = reaching.summed_cube(plan, 0.4 * u.arcsec, 10 * u.s, LINE)
    assert np.array_equal(got.data, expected.data)
    assert reaching.lines == [LINE, "Fe12_195.1790"] and every.lines == list(lines)
    assert set(reaching.line_cubes(plan, 0.4 * u.arcsec, 10 * u.s)) == {LINE, "Fe12_195.1790"}
    with pytest.raises(ValueError, match="cannot sum"):
        reaching.summed_cube(plan, 0.4 * u.arcsec, 10 * u.s, "Fe12_195.1790")


@pytest.mark.parametrize("version", [1, 2])
def test_the_column_cache_keeps_to_the_jobs_own_memory_limit(tmp_path, version):
    """Slurm limits the job's cgroup and leaves the root unlimited."""
    from eclipse.raster import _cgroup_memory_limit
    job = "slurm/uid_1/job_2/step_batch"
    unlimited = "9223372036854771712" if version == 1 else "max"
    base = tmp_path / "cgroup" / ("memory" if version == 1 else "")
    name = "memory.limit_in_bytes" if version == 1 else "memory.max"
    limits = (("", unlimited), ("slurm", unlimited), ("slurm/uid_1/job_2", "8589934592"),
              (job, "8589934592"))
    for path, value in limits:
        (base / path).mkdir(parents=True, exist_ok=True)
        (base / path / name).write_text(value + "\n")
    proc = tmp_path / "proc_cgroup"
    proc.write_text(f"5:cpuacct,cpu:/{job}\n4:memory:/{job}\n" if version == 1
                    else f"0::/{job}\n")
    assert _cgroup_memory_limit(str(proc), str(tmp_path / "cgroup")) == 8589934592
    assert _cgroup_memory_limit(str(tmp_path / "missing"), str(tmp_path / "cgroup")) is None


def test_a_cgroup_above_the_namespace_root_is_not_followed(tmp_path):
    """A cgroup namespace can show a path above its own root, with nothing to read."""
    from eclipse.raster import _cgroup_memory_limit
    (tmp_path / "cgroup").mkdir()
    (tmp_path / "cgroup" / "memory.max").write_text("max\n")
    proc = tmp_path / "proc_cgroup"
    proc.write_text("0::/../../job\n")
    assert _cgroup_memory_limit(str(proc), str(tmp_path / "cgroup")) is None
