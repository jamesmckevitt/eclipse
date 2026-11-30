"""Values of a parameter sweep, which are the same setting."""
import warnings

import astropy.units as u
import pytest

from eclipse.utils import _params_to_key, _parse_section


def _sweep(section, settings):
    """Swept values of `settings`, and whether duplicates were reported."""
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        _, sweep = _parse_section(settings, section)
    return sweep, any("Duplicate values" in str(w.message) for w in seen)


@pytest.mark.parametrize("section, key, values", [
    ("simulation", "vis_sl", ["1e10 photon / (s cm2)", "1e10 photon / (s m2)"]),
    ("detector", "plate_scale_angle", ["0.159 arcsec / pix", "0.159 deg / pix"]),
    ("detector", "wvl_res", ["16.9 mAA / pix", "16.9 AA / pix"]),
    ("detector", "dark_current_293k", ["1 electron / (pix s)", "1 electron / (pix min)"]),
])
def test_values_in_units_with_pixels_or_photons_are_told_apart(section, key, values):
    sweep, warned = _sweep(section, {key: values})
    assert len(sweep[key]) == 2 and not warned
    keys = {_params_to_key({f"{section}.{key}": value}) for value in sweep[key]}
    assert len(keys) == 2


@pytest.mark.parametrize("section, key, values", [
    ("detector", "ccd_temperature", ["-60 Celsius", "213.15 K"]),
    ("simulation", "expos", ["40 s", "40000 ms"]),
    ("detector", "wvl_res", ["16.9 mAA / pix", "1.69e-10 cm / pix"]),
    ("simulation", "vis_sl", ["1e10 photon / (s cm2)", "1e14 photon / (s m2)"]),
])
def test_one_value_written_in_two_units_runs_once(section, key, values):
    sweep, warned = _sweep(section, {key: values})
    assert len(sweep[key]) == 1 and warned


def test_the_keys_of_settings_in_si_units_are_as_earlier_versions_wrote_them():
    """Results files keep these keys, so a run of the same settings gives the same ones."""
    params = {"simulation.expos": 40000 * u.ms, "simulation.slit_width": 0.2 * u.arcsec,
              "detector.ccd_temperature": -60 * u.deg_C, "simulation.psf": True,
              "detector.fano_factor": 0.115, "telescope.pointing_jitter": None,
              "telescope.psf_params": [2.66 * u.pix, 2.54 * u.pix],
              "telescope.microroughness_sigma": 0.3 * u.nm}
    assert _params_to_key(params) == (
        ("detector.ccd_temperature", 213.14999999999998), ("detector.fano_factor", 0.115),
        ("simulation.expos", 40.0), ("simulation.psf", True),
        ("simulation.slit_width", (0.2 * u.arcsec).si.value),
        ("telescope.microroughness_sigma", (0.3 * u.nm).si.value),
        ("telescope.pointing_jitter", None), ("telescope.psf_params", (2.66, 2.54)))
