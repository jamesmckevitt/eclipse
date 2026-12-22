"""Every transition a line name matches is summed into the line, each at its own wavelength.

Which of two close transitions is brighter can depend on density, as for Fe X
257.259 and 257.261, and an instrument cannot tell them apart.
"""
import sys
import types
import warnings

import astropy.units as u
import numpy as np
import pytest

from eclipse import synthesis
from eclipse.band import BandLines, IonLines, band_spectra
from eclipse.synthesis import _line_as_band, compute_goft_fiasco, synthesise_cubes
from eclipse.utils import element_data, velocity_grid

GRID = {"nT": 3, "logT_min": 5.6, "logT_max": 6.4, "nN": 5, "logN_min": 8.0,
        "logN_max": 10.0, "n_workers": 1}
INTENSITY_UNIT = u.erg / u.s / u.cm**2 / u.sr / u.cm
# Protons per electron, as the stand-in for fiasco gives it.
PE_RATIO = 0.83
# Observed transitions, and a theoretical one, which an observed match leaves out.
WAVELENGTHS = np.array([256.6, 257.259, 257.261, 257.263])
OBSERVED = np.array([True, True, True, False])


def _g(density):
    """
    G of each transition at each density in cm^-3, shape (densities, transitions).

    257.259 grows with density and 257.261 does not, so 257.261 is the
    brighter below 1.5e9 cm^-3 and 257.259 above.
    """
    density = np.atleast_1d(density)
    return 1e-24 * np.stack([np.full(density.shape, 1e-2), density / 1e9,
                             np.full(density.shape, 1.5), np.full(density.shape, 1e-3)],
                            axis=-1)


class _Transitions:
    def __init__(self):
        self.wavelength = WAVELENGTHS * u.AA
        self.is_bound_bound = np.ones(WAVELENGTHS.size, dtype=bool)
        self.is_observed = OBSERVED


class _Ion:
    """Enough of fiasco.Ion for Fe X; its G does not depend on temperature."""

    ion_name = "Fe 10"

    def __init__(self, name, temperature, abundance=None, hdf5_dbase_root=None):
        self.temperature = temperature
        self.atomic_number = 26
        self.hdf5_dbase_root = hdf5_dbase_root or "default.h5"
        self.transitions = _Transitions()

    def contribution_function(self, density):
        g = _g(density.to_value(u.cm**-3))
        return np.broadcast_to(g, (self.temperature.size, *g.shape)) * u.erg * u.cm**3 / u.s

    @property
    def proton_electron_ratio(self):
        return np.full(self.temperature.size, PE_RATIO)

    @property
    def ionization_fraction(self):
        return np.full(self.temperature.size, 0.5)


@pytest.fixture
def fake_fiasco(tmp_path, monkeypatch):
    # Import the real fiasco first, so it sets up its own "fiasco" logger.
    import fiasco  # noqa: F401
    module = types.ModuleType("fiasco")
    module.Ion = _Ion
    (tmp_path / "chianti_dbase.h5").touch()
    module.defaults = {"hdf5_dbase_root": str(tmp_path / "chianti_dbase.h5")}
    util = types.ModuleType("fiasco.util")
    util.check_database = lambda hdf5_dbase_root, **kwargs: None
    module.util = util
    monkeypatch.setitem(sys.modules, "fiasco", module)
    monkeypatch.setitem(sys.modules, "fiasco.util", util)


def _tables(logN_grid, nT, transitions):
    """G of the transitions on the grid, shape (transitions, densities, temperatures)."""
    g = PE_RATIO * _g(10.0 ** logN_grid)[:, transitions]
    return np.repeat(g.T[:, :, np.newaxis], nT, axis=2)


def test_every_transition_a_name_matches_is_summed_at_the_brightest_ones_wavelength(
        fake_fiasco, capsys):
    goft, logT_grid, logN_grid = compute_goft_fiasco(["Fe10_257.26"], **GRID)
    line = goft["Fe10_257.26"]
    parts = _tables(logN_grid, logT_grid.size, [1, 2])
    # 257.259 peaks highest on the grid, at 1e10 cm^-3.
    assert line["wl0"].to_value(u.AA) == pytest.approx(257.259)
    assert line["transition"] == 1
    np.testing.assert_allclose(line["g_tn"], parts.sum(axis=0), rtol=1e-12)
    np.testing.assert_allclose(line["blend"]["g_tn"], parts, rtol=1e-12)
    np.testing.assert_allclose(line["blend"]["wl0"].to_value(u.AA), [257.259, 257.261])
    assert "257.2590, 257.2610 Angstrom match to the digits given, and are summed" in (
        capsys.readouterr().out)


def test_a_line_matching_one_transition_holds_it_alone(fake_fiasco):
    goft, logT_grid, logN_grid = compute_goft_fiasco(["Fe10_257.261"], **GRID)
    line = goft["Fe10_257.261"]
    assert "blend" not in line
    np.testing.assert_allclose(line["g_tn"], _tables(logN_grid, logT_grid.size, [2])[0],
                               rtol=1e-12)


def test_two_names_sharing_a_transition_are_refused(fake_fiasco):
    with pytest.raises(ValueError, match="both hold CHIANTI's line at 257.2610"):
        compute_goft_fiasco(["Fe10_257.26", "Fe10_257.261"], **GRID)


def _box(log_ne):
    """Temperature, electron density and velocity in cm/s of a uniform (3, 2, 2) box."""
    shape = (3, 2, 2)
    return np.full(shape, 1.0e6), np.full(shape, 10.0 ** log_ne), np.full(shape, 30e5)


@pytest.mark.parametrize("keep_em_tv", [True, False])
def test_a_line_of_two_transitions_is_the_sum_of_their_spectra_where_the_other_is_brighter(
        fake_fiasco, keep_em_tv, monkeypatch):
    """At 10^8.5 cm^-3 the transition at 257.261 gives most of the light."""
    goft, logT_grid, logN_grid = compute_goft_fiasco(["Fe10_257.26"], **GRID)
    vel_grid = velocity_grid(5 * u.km / u.s, 150 * u.km / u.s)
    temperature, density, velocity = _box(8.5)
    lines, _, em_tv = synthesise_cubes(temperature, density, velocity, 1.0e8, goft, logT_grid,
                                       logN_grid, vel_grid, "z", np.float64)
    if not keep_em_tv:
        monkeypatch.setattr(synthesis, "EM_BLOCK_BYTES", 1)
        lines, _, _ = synthesise_cubes(temperature, density, velocity, 1.0e8, goft, logT_grid,
                                       logN_grid, vel_grid, "z", np.float64, keep_em_tv=False)
    line = lines["Fe10_257.26"]
    assert "blend_g" not in line
    # Both transitions as the lines of a band, each a Gaussian at its own wavelength.
    band = BandLines(band=(257.259, 257.261), logT_grid=logT_grid, logN_grid=logN_grid,
                     abundance="sun_coronal_2021_chianti", hdf5_dbase_root="",
                     ions=[IonLines(name="26 10", atom=26, stage=10, mass=element_data(26)[1],
                                    wavelength=np.array([257.259, 257.261]),
                                    observed=np.array([True, True]),
                                    temperatures=np.arange(logT_grid.size),
                                    g=_tables(logN_grid, logT_grid.size, [1, 2]))])
    expected = band_spectra(band, em_tv, 10.0 ** 8.5, vel_grid, line["wl_grid"],
                            n_workers=1).to_value(INTENSITY_UNIT)
    np.testing.assert_allclose(line["si"], expected, rtol=1e-9, atol=1e-12 * expected.max())
    # All of the light, G n_e^2 dh / (4 pi) of both transitions.
    step = np.diff(line["wl_grid"].to_value(u.cm)).mean()
    total = PE_RATIO * _g(10.0 ** 8.5)[0, 1:3].sum() * 10.0 ** 17 * 3 * 1.0e8 / (4 * np.pi)
    assert line["si"][0, 0].sum() * step == pytest.approx(total, rel=1e-6)


def test_a_line_of_two_transitions_from_an_emission_measure_is_that_from_an_atmosphere(
        fake_fiasco):
    goft, logT_grid, logN_grid = compute_goft_fiasco(["Fe10_257.26"], **GRID)
    vel_grid = velocity_grid(5 * u.km / u.s, 150 * u.km / u.s)
    temperature, density, velocity = _box(8.5)
    lines, _, em_tv = synthesise_cubes(temperature, density, velocity, 1.0e8, goft, logT_grid,
                                       logN_grid, vel_grid, "z", np.float64)
    line = lines["Fe10_257.26"]
    from_measure = band_spectra(
        _line_as_band(goft["Fe10_257.26"], logT_grid, logN_grid, "sun_coronal_2021_chianti"),
        em_tv, 10.0 ** 8.5, vel_grid, line["wl_grid"], n_workers=1).to_value(INTENSITY_UNIT)
    np.testing.assert_allclose(line["si"], from_measure, rtol=1e-9,
                               atol=1e-12 * from_measure.max())


def test_a_transition_summed_into_a_line_beyond_its_wavelengths_is_warned_of(fake_fiasco):
    """`Fe10_257` matches 256.6 too, 0.66 Angstrom away, beyond 150 km/s."""
    goft, logT_grid, logN_grid = compute_goft_fiasco(["Fe10_257"], **GRID)
    vel_grid = velocity_grid(5 * u.km / u.s, 150 * u.km / u.s)
    with pytest.warns(UserWarning, match="transitions at 256.6000 Angstrom summed into it lie "
                                         "beyond its wavelengths"):
        synthesise_cubes(*_box(8.5), 1.0e8, goft, logT_grid, logN_grid, vel_grid, "z",
                         np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        goft, logT_grid, logN_grid = compute_goft_fiasco(["Fe10_257.26"], **GRID)
        synthesise_cubes(*_box(8.5), 1.0e8, goft, logT_grid, logN_grid, vel_grid, "z",
                         np.float64)


# ---------------------------------------------------------------------------
# Against CHIANTI itself
# ---------------------------------------------------------------------------
# Skipped where fiasco's database is not built; see conftest.
@pytest.mark.chianti
@pytest.mark.parametrize("name, alone", [("Fe10_257.26", ["Fe10_257.259", "Fe10_257.261"]),
                                         ("Fe13_203.8", ["Fe13_203.795", "Fe13_203.826"])])
def test_a_blend_of_chianti_lines_is_the_sum_of_its_lines(name, alone):
    grid = {"nT": 5, "logT_min": 5.8, "logT_max": 6.4, "nN": 3, "logN_min": 9.0,
            "logN_max": 10.0, "n_workers": 1}
    goft, _, _ = compute_goft_fiasco([name], **grid)
    parts, _, _ = compute_goft_fiasco(alone, **grid)
    assert len(goft[name]["blend"]["transition"]) == 2
    np.testing.assert_allclose(goft[name]["g_tn"], sum(parts[n]["g_tn"] for n in alone),
                               rtol=1e-12)
