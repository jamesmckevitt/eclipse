"""A line name matches the line at its wavelength, or else the nearest observed line.

Matching the nearest of all CHIANTI's lines, theoretical ones included, can
pick a line up to 1e12 times fainter.
"""
import sys
import types

import astropy.units as u
import numpy as np
import pytest

from eclipse.synthesis import compute_goft_fiasco

# A few temperatures and densities are enough to tell the lines apart.
GRID = {"nT": 3, "logT_min": 5.6, "logT_max": 6.4, "nN": 2, "logN_min": 9.0,
        "logN_max": 9.5, "n_workers": 1}


# ---------------------------------------------------------------------------
# A stand-in for fiasco
# ---------------------------------------------------------------------------
class _Transitions:
    """
    A strong observed line, a weak theoretical one 1.5 mA away, two
    theoretical transitions at one wavelength, the second brighter, and a
    bright observed line 5 mA from a faint observed one.
    """

    def __init__(self, any_observed):
        self.wavelength = np.array([195.119, 195.1205, 186.883, 186.883, 219.437, 219.442,
                                    180.0]) * u.AA
        self.is_bound_bound = np.array([True, True, True, True, True, True, False])
        self.is_observed = np.array([True, False, False, False, True, True, False]) & any_observed


class _Ion:
    """Enough of fiasco.Ion for the matching; its Ca XIV has no observed lines."""

    def __init__(self, name, temperature, abundance=None, hdf5_dbase_root=None):
        self.temperature = temperature
        self.atomic_number = 20 if name.startswith("Ca") else 26
        self.hdf5_dbase_root = hdf5_dbase_root or "default.h5"
        self.transitions = _Transitions(any_observed=not name.startswith("Ca"))

    def contribution_function(self, density):
        strength = np.array([1.0, 1e-5, 1e-10, 1e-5, 1.0, 1e-4])
        ones = np.ones((self.temperature.size, density.size, 1))
        return 1e-24 * ones * strength * u.erg * u.cm**3 / u.s

    @property
    def proton_electron_ratio(self):
        return np.full(self.temperature.size, 0.83)

    @property
    def ionization_fraction(self):
        return np.full(self.temperature.size, 0.5)

    @property
    def ion_name(self):
        return "Fe 12"


@pytest.fixture
def fake_fiasco(tmp_path, monkeypatch):
    # Import the real fiasco first, so it sets up its own "fiasco" logger. A
    # logger made under the stand-in would break the real fiasco in later tests.
    import fiasco  # noqa: F401
    module = types.ModuleType("fiasco")
    module.Ion = _Ion
    (tmp_path / "chianti_dbase.h5").touch()
    module.defaults = {"hdf5_dbase_root": str(tmp_path / "chianti_dbase.h5")}
    # The database exists, so there is no prompt to build it.
    util = types.ModuleType("fiasco.util")
    util.check_database = lambda hdf5_dbase_root, **kwargs: None
    module.util = util
    monkeypatch.setitem(sys.modules, "fiasco", module)
    monkeypatch.setitem(sys.modules, "fiasco.util", util)


def test_a_name_at_both_to_its_digits_gets_the_observed_line(fake_fiasco):
    """195.12 is nearer the weak transition at 195.1205 than the observed line at 195.119."""
    goft, _, _ = compute_goft_fiasco(["Fe12_195.12"], **GRID)
    assert goft["Fe12_195.12"]["transition"] == 0
    assert goft["Fe12_195.12"]["wl0"].to_value(u.AA) == pytest.approx(195.119)


def test_a_theoretical_line_named_at_its_wavelength_is_synthesised(fake_fiasco, recwarn):
    goft, _, _ = compute_goft_fiasco(["Fe12_195.1205"], **GRID)
    assert goft["Fe12_195.1205"]["transition"] == 1
    assert goft["Fe12_195.1205"]["wl0"].to_value(u.AA) == pytest.approx(195.1205)
    assert not [w for w in recwarn if "Fe12_195.1205" in str(w.message)]


def test_two_transitions_at_one_wavelength_are_summed_there(fake_fiasco):
    goft, _, _ = compute_goft_fiasco(["Fe12_186.883"], **GRID)
    assert goft["Fe12_186.883"]["transition"] == 3
    np.testing.assert_allclose(goft["Fe12_186.883"]["g_tn"], 0.83e-24 * (1e-10 + 1e-5),
                               rtol=1e-12)


def test_two_lines_matching_a_name_to_its_digits_are_summed_at_the_brighter(fake_fiasco,
                                                                            capsys):
    """219.44 is nearer the faint line at 219.442 than the bright one at 219.437."""
    goft, _, _ = compute_goft_fiasco(["Fe12_219.44"], **GRID)
    assert goft["Fe12_219.44"]["transition"] == 4
    assert goft["Fe12_219.44"]["wl0"].to_value(u.AA) == pytest.approx(219.437)
    np.testing.assert_allclose(goft["Fe12_219.44"]["g_tn"], 0.83e-24 * (1.0 + 1e-4),
                               rtol=1e-12)
    assert "lines at 219.4370, 219.4420 Angstrom match" in capsys.readouterr().out


def test_a_name_with_more_digits_gets_the_fainter_of_two_close_lines(fake_fiasco, capsys):
    goft, _, _ = compute_goft_fiasco(["Fe12_219.442"], **GRID)
    assert goft["Fe12_219.442"]["transition"] == 5
    assert "match to the digits given" not in capsys.readouterr().out


def test_a_name_off_every_line_gets_the_nearest_observed_with_a_warning(fake_fiasco):
    """195.125, like a literature wavelength off CHIANTI's, is nearer the theoretical 195.1205."""
    with pytest.warns(UserWarning, match="nearest line CHIANTI has observed .* 195.1190"):
        goft, _, _ = compute_goft_fiasco(["Fe12_195.125"], **GRID)
    assert goft["Fe12_195.125"]["transition"] == 0


def test_one_line_named_twice_is_refused_whatever_the_names(fake_fiasco):
    """Both would be synthesised and summed, which doubles the line."""
    with pytest.raises(ValueError, match="both hold CHIANTI's line"):
        compute_goft_fiasco(["Fe12_195.1190", "Fe12_195.12"], **GRID)


def test_an_ion_with_no_observed_lines_falls_back_to_a_theoretical_one_saying_so(fake_fiasco):
    with pytest.warns(UserWarning) as caught:
        goft, _, _ = compute_goft_fiasco(["Ca14_195.125"], **GRID)
    messages = [str(w.message) for w in caught]
    assert any("observed none of its lines" in m and "195.1205" in m for m in messages)
    assert goft["Ca14_195.125"]["transition"] == 1


# ---------------------------------------------------------------------------
# Against CHIANTI itself
# ---------------------------------------------------------------------------
# Skipped where fiasco's database is not built; see conftest.
chianti = pytest.mark.chianti


@chianti
def test_a_name_to_fewer_digits_gets_the_observed_line_it_names():
    """Fe IX has a weak theoretical transition at 177.590, and the observed line at 177.592."""
    short, _, _ = compute_goft_fiasco(["Fe09_177.59"], **GRID)
    exact, _, _ = compute_goft_fiasco(["Fe09_177.5920"], **GRID)
    assert np.array_equal(short["Fe09_177.59"]["g_tn"], exact["Fe09_177.5920"]["g_tn"])
    # The line is synthesised at CHIANTI's wavelength, not the name's.
    assert short["Fe09_177.59"]["wl0"].to_value(u.AA) == pytest.approx(177.592)


@chianti
def test_a_name_off_the_observed_wavelength_gets_it_with_a_warning():
    """193.874 is the EIS literature's Ca XIV wavelength; CHIANTI observed it at 193.866."""
    with pytest.warns(UserWarning, match="nearest line CHIANTI has observed .* 193.8660"):
        goft, _, _ = compute_goft_fiasco(["Ca14_193.874"], **GRID)
    assert goft["Ca14_193.874"]["wl0"].to_value(u.AA) == pytest.approx(193.866)
    assert goft["Ca14_193.874"]["g_tn"].max() > 1e-27


@chianti
def test_a_theoretical_line_of_chianti_is_synthesised_where_it_is_named():
    """Fe XII has a theoretical line at 193.526, at most 2e-26, beside the observed 193.509."""
    goft, _, _ = compute_goft_fiasco(["Fe12_193.526", "Fe12_195.12"], **GRID)
    assert goft["Fe12_193.526"]["wl0"].to_value(u.AA) == pytest.approx(193.526)
    assert goft["Fe12_195.12"]["wl0"].to_value(u.AA) == pytest.approx(195.119)


@chianti
def test_a_name_to_two_decimals_is_placed_at_the_brightest_line_it_matches():
    """Fe XII has the strong 219.437 and a line 1e4 times fainter at 219.442, nearer 219.44."""
    goft, _, _ = compute_goft_fiasco(["Fe12_219.44"], **GRID)
    assert goft["Fe12_219.44"]["wl0"].to_value(u.AA) == pytest.approx(219.437)
