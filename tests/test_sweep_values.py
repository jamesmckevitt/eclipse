"""Values of a parameter sweep, which are the same setting, and optional settings swept."""
import sys
import warnings

import astropy.units as u
import pytest
import yaml

from eclipse.config import Detector_EIS, Detector_SWC, Telescope_EIS, Telescope_EUVST
from eclipse.main import main
from eclipse.utils import _params_to_key, _parse_section

UNIFORM = {"instrument": "SWC", "n_iter": 1, "uniform_intensity": "5000 erg / (s cm2 sr)"}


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


@pytest.mark.parametrize("section, key, value, build", [
    ("telescope", "pointing_jitter", "1 arcsec", Telescope_EUVST),
    ("telescope", "psf_across_slit", "0.5 arcsec", Telescope_EUVST),
    ("telescope", "psf_across_slit", "0.5 arcsec", Telescope_EIS),
    ("detector", "pair_energy_300k", "3.65 eV", Detector_SWC),
    ("detector", "pair_energy_slope", "-0.0005 eV / K", Detector_EIS),
    ("detector", "fano_factor", 0.12, Detector_SWC),
])
def test_an_optional_setting_is_swept_with_and_without_a_value(section, key, value, build):
    sweep, warned = _sweep(section, {key: [None, value]})
    assert sweep[key][0] is None and not warned
    expected = u.Quantity(value) if isinstance(value, str) else value
    assert sweep[key][1] == expected
    for one in sweep[key]:
        build(**{key: one})


def test_a_run_sweeps_the_pointing_jitter_off_and_on(tmp_path, monkeypatch):
    main_module = sys.modules["eclipse.main"]
    saved, save = {}, main_module.save_results

    def keep(path, payload, **kwargs):
        saved["payload"] = payload
        return save(path, payload, **kwargs)

    monkeypatch.setattr(main_module, "save_results", keep)
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump({**UNIFORM, "simulation": {"noise": False},
                                    "telescope": {"pointing_jitter": [None, "1 arcsec"]}}))
    monkeypatch.setattr(sys, "argv", ["eclipse", "--config", str(path)])
    monkeypatch.chdir(tmp_path)
    main()
    combinations = saved["payload"]["results"]["all_combinations"].values()
    jitters = [c["parameters"]["telescope.pointing_jitter"] for c in combinations]
    assert len(jitters) == 2 and None in jitters and 1 * u.arcsec in jitters
