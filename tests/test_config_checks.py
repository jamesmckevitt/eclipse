"""A configuration that cannot run is refused before anything runs.

This covers a quantity without a unit or of the wrong kind, a value out of
range, a repeated YAML key, an empty value and a sweep value that cannot run.
"""
import sys

import astropy.units as u
import numpy as np
import pytest
import yaml

from eclipse.atmosphere import Atmosphere
from eclipse.config import (AluminiumFilter, Detector_EIS, Detector_SWC, Simulation,
                            Telescope_EIS, Telescope_EUVST, _load_throughput_table)
from eclipse.fitting import FitComponent, FitConfig
from eclipse.main import main

UNIFORM = {"instrument": "SWC", "n_iter": 1, "uniform_intensity": "5000 erg / (s cm2 sr)"}


def _run(tmp_path, monkeypatch, config, text=None):
    path = tmp_path / "run.yaml"
    path.write_text(text if text is not None else yaml.safe_dump(config))
    monkeypatch.setattr(sys, "argv", ["eclipse", "--config", str(path)])
    monkeypatch.chdir(tmp_path)
    main()


@pytest.mark.parametrize("build, message", [
    (lambda: Telescope_EUVST(D_ap=0.28), "telescope.D_ap needs a unit, of length"),
    (lambda: Telescope_EUVST(D_ap=28 * u.arcsec), "telescope.D_ap must be in a unit of length"),
    (lambda: Detector_SWC(qe_euv=76), "detector.qe_euv is a fraction"),
    (lambda: Detector_SWC(gain_e_per_dn=0 * u.electron / u.DN), "gain_e_per_dn must be more than zero"),
    (lambda: Detector_SWC(ccd_temperature=-60 * u.K), "above absolute zero.*-60 C"),
    (lambda: Detector_SWC(row_transfer_time=15), "detector.row_transfer_time needs a unit, of time"),
    (lambda: Detector_SWC(pixel_period=0 * u.ns), "detector.pixel_period must be more than zero"),
    (lambda: Detector_SWC(shutter="no"), "detector.shutter must be true or false"),
    (lambda: Detector_SWC(serial_prescan=-1), "detector.serial_prescan must be a whole number, 0 or"),
    (lambda: Detector_SWC(serial_overscan=201), "detector.serial_overscan can be set between 0 and 200"),
    (lambda: Detector_SWC(n_rows=2.5), "detector.n_rows must be a whole number, 1 or more"),
    (lambda: Detector_SWC(n_columns=True), "detector.n_columns must be a whole number"),
    (lambda: Detector_SWC(cte_parallel=0), "detector.cte_parallel is the fraction"),
    (lambda: Detector_SWC(cte_serial=1.000001), "detector.cte_serial is the fraction"),
    (lambda: Detector_EIS(material="silicn"), "detector.material must be one of"),
    (lambda: AluminiumFilter(mesh_throughput=80), "filter.mesh_throughput is a fraction"),
    (lambda: AluminiumFilter(al_thickness=-5 * u.AA), "al_thickness cannot be negative"),
    (lambda: Simulation(expos=0 * u.s), "simulation.expos must be more than zero"),
    (lambda: Simulation(expos=-5 * u.s), "simulation.expos must be more than zero"),
    (lambda: Simulation(noise=None), "simulation.noise must be true or false"),
    (lambda: Simulation(n_iter=0), "n_iter must be a whole number of iterations"),
    (lambda: Simulation(instrument="EIS", slit_width=4 * u.arcsec), "1 or 2 arcsec, its two slits"),
    (lambda: Simulation(enable_pinholes=True, pinhole_sizes=[-5 * u.um], pinhole_positions=[0.5]),
     r"pinhole_sizes\[0\] must be a diameter"),
    (lambda: Telescope_EIS(calibration="dz2025", date="03-Jun-2012"),
     "telescope.date '03-Jun-2012' is not a date ECLIPSE can read"),
    (lambda: Telescope_EIS(calibration="dz2025", date="2012-06-03+garbage"),
     r"telescope.date '2012-06-03\+garbage' is not a date ECLIPSE can read"),
    (lambda: Telescope_EIS(psf_slit_width=np.inf * u.arcsec),
     "psf_slit_width must be a finite angle above zero"),
    (lambda: FitComponent(195.119), "wavelength must be the wavelength of a line"),
    (lambda: FitConfig(components=[FitComponent(195.119 * u.AA), FitComponent(195.179 * u.AA)],
                       primary_component=1.0), "primary_component is 1.0"),
])
def test_a_setting_of_the_wrong_kind_or_out_of_range_is_refused(build, message):
    with pytest.raises(ValueError, match=message):
        build()


def test_a_table_named_in_a_configuration_reads_whatever_its_header(tmp_path):
    """A path given as text is read, and a one-line header costs no row."""
    rows = "17.0 0.097\n17.2 0.103\n17.4 0.110\n"
    for name, text in (("one.dat", "# reflectance\n" + rows), ("none.dat", rows)):
        (tmp_path / name).write_text(text)
        wavelength, _ = _load_throughput_table(tmp_path / name)
        assert wavelength.to_value(u.nm).tolist() == [17.0, 17.2, 17.4]
    telescope = Telescope_EUVST(pm_table=str(tmp_path / "one.dat"))
    assert np.isfinite(telescope.primary_mirror_efficiency(172.0 * u.AA))


def test_a_table_inside_an_archive_is_read_as_a_packaged_one_may_be(tmp_path):
    """`importlib.resources` gives a zipped package's tables as resources, not paths."""
    import zipfile

    with zipfile.ZipFile(tmp_path / "package.zip", "w") as archive:
        archive.writestr("reflectance.dat", "Wavelength (nm), Reflectance\n17.0 0.097\n17.4 0.110\n")
    table = zipfile.Path(tmp_path / "package.zip", "reflectance.dat")
    telescope = Telescope_EUVST(pm_table=table)
    assert telescope.pm_table is table
    assert telescope.primary_mirror_efficiency(172.0 * u.AA) == pytest.approx(0.1035)


def test_a_slip_in_a_tables_data_is_refused_not_skipped(tmp_path):
    """Skipping 0.l03 would interpolate the curve across its row."""
    (tmp_path / "slip.dat").write_text("# reflectance\n17.0 0.097\n17.2 0.l03\n17.4 0.110\n")
    with pytest.raises(ValueError, match=r"slip.dat, line 3: '17.2 0.l03' is not a wavelength"):
        _load_throughput_table(tmp_path / "slip.dat")
    (tmp_path / "empty.dat").write_text("# nothing here\n")
    with pytest.raises(ValueError, match="has no lines of a wavelength and a throughput"):
        _load_throughput_table(tmp_path / "empty.dat")
    (tmp_path / "one.dat").write_text("# reflectance\n17.0 0.097\n")
    with pytest.raises(ValueError, match="has one line of a wavelength and a throughput, and "
                                         "needs two or more"):
        _load_throughput_table(tmp_path / "one.dat")
    # An extra column of numbers is accepted; a word after the numbers is a slip.
    (tmp_path / "three.dat").write_text("17.0 0.097 0.001\n17.2 0.103 0.001\n")
    assert _load_throughput_table(tmp_path / "three.dat")[1].tolist() == [0.097, 0.103]
    (tmp_path / "word.dat").write_text("17.0 0.097\n17.2 0.103 garbage\n")
    with pytest.raises(ValueError, match="line 2: '17.2 0.103 garbage'"):
        _load_throughput_table(tmp_path / "word.dat")


def test_a_table_edited_in_place_is_read_again_and_an_unchanged_one_is_not(tmp_path):
    """A trial grating efficiency written over the table in one session is the one used."""
    import os

    table = tmp_path / "grating.dat"
    table.write_text("# efficiency\n17.0 0.097\n17.4 0.110\n")
    first = _load_throughput_table(table)
    assert _load_throughput_table(str(table)) is first
    # The same number of characters, so only the modification time tells. It is
    # set a second on, as a filesystem may keep times to the second.
    before = table.stat()
    table.write_text("# efficiency\n17.0 0.197\n17.4 0.210\n")
    os.utime(table, ns=(before.st_atime_ns, before.st_mtime_ns + 1_000_000_000))
    assert _load_throughput_table(table)[1].tolist() == [0.197, 0.210]
    telescope = Telescope_EUVST(grating_table=table)
    assert telescope.grating_efficiency(172.0 * u.AA) == pytest.approx(0.2035)


def test_a_relative_table_path_is_the_file_it_names_from_the_current_directory(
        tmp_path, monkeypatch):
    for name, value in (("one", "0.097"), ("two", "0.197")):
        (tmp_path / name).mkdir()
        (tmp_path / name / "mirror.dat").write_text(f"17.0 {value}\n17.4 {value}\n")
    monkeypatch.chdir(tmp_path / "one")
    assert _load_throughput_table("mirror.dat")[1].tolist() == [0.097, 0.097]
    monkeypatch.chdir(tmp_path / "two")
    assert _load_throughput_table("mirror.dat")[1].tolist() == [0.197, 0.197]


@pytest.mark.parametrize("row", ["17.2 10.3", "17.2 -0.1", "17.2 nan", "17.2 inf", "0 0.103",
                                 "-17.2 0.103", "nan 0.103"])
def test_a_table_row_out_of_range_is_refused(tmp_path, row):
    """A reflectance in per cent would give 100 times the signal, and a nan none."""
    (tmp_path / "range.dat").write_text(f"# reflectance\n17.0 0.097\n{row}\n17.4 0.110\n")
    with pytest.raises(ValueError, match=rf"line 3: '{row}' needs a wavelength above zero, "
                                         rf"in nm, and a throughput from 0 to 1"):
        _load_throughput_table(tmp_path / "range.dat")


def test_a_line_before_the_data_that_begins_with_a_number_is_said_to_be_taken_as_a_header(
        tmp_path):
    """It may be a data line with a slip in it. The packaged tables' headers are words."""
    import shutil
    import warnings
    from importlib.resources import files

    (tmp_path / "first.dat").write_text("17.0 0.l03\n17.2 0.103\n17.4 0.110\n")
    with pytest.warns(UserWarning, match=r"line 1: '17.0 0.l03' is taken as a header, but it "
                                         r"begins with a number"):
        assert _load_throughput_table(tmp_path / "first.dat")[1].tolist() == [0.103, 0.110]
    for table in (files("eclipse") / "data" / "throughput").iterdir():
        if not table.name.endswith(".dat"):
            continue
        copy = tmp_path / table.name
        shutil.copyfile(table, copy)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            _load_throughput_table(copy)


@pytest.mark.parametrize("build, message", [
    (lambda: Telescope_EUVST(psf_params=[2.66, 2.54]), "psf_params must be two FWHMs in pixels"),
    (lambda: Telescope_EUVST(psf_params=[2.66 * u.pix]), "psf_params must be two FWHMs in pixels"),
    (lambda: Telescope_EIS(psf_params=[3 * u.pix, -3 * u.pix]), "psf_params must be two FWHMs"),
    (lambda: Telescope_EUVST(psf_type="airy"), "psf_type must be 'gaussian'"),
    (lambda: Telescope_EIS(psf_type="moffat"), "psf_type must be 'gaussian'"),
    (lambda: Telescope_EUVST(psf_across_slit=1.0), "psf_across_slit must be a FWHM in an angle"),
    (lambda: Telescope_EUVST(psf_across_slit=2 * u.pix), "psf_across_slit must be a FWHM"),
    (lambda: Telescope_EIS(psf_across_slit=-1 * u.arcsec), "psf_across_slit must be a FWHM"),
    (lambda: Telescope_EUVST(psf_across_slit=np.inf * u.arcsec), "psf_across_slit must be"),
    (lambda: Telescope_EUVST(pm_table=3), "telescope.pm_table must be the path of a table"),
    (lambda: AluminiumFilter(al_table=None), "filter.al_table must be the path of a table"),
])
def test_the_psf_widths_and_the_tables_are_checked_when_built(build, message):
    """They come from a default factory, which bypasses the checks on other settings."""
    with pytest.raises(ValueError, match=message):
        build()


@pytest.mark.parametrize("text, error, message", [
    (None, FileNotFoundError, "missing.dat"),
    ("# reflectance\n17.0 0.097\n17.2 0.l03\n", ValueError, "line 3: '17.2 0.l03'"),
])
def test_a_table_that_cannot_be_read_is_refused_before_the_first_combination_runs(
        tmp_path, monkeypatch, capsys, text, error, message):
    """The table is read up front, not when the first photons are counted."""
    table = tmp_path / "missing.dat"
    if text is not None:
        table.write_text(text)
    with pytest.raises(error, match=message):
        _run(tmp_path, monkeypatch, {**UNIFORM, "telescope": {"grating_table": str(table)}})
    assert "Combination 1" not in capsys.readouterr().out


def test_a_list_of_tables_is_refused_rather_than_swept(tmp_path, monkeypatch):
    """Result parameters omit the tables, so a sweep would give both tables the same key."""
    with pytest.raises(ValueError, match="'telescope.pm_table' names one table"):
        _run(tmp_path, monkeypatch, {**UNIFORM, "telescope": {"pm_table": ["a.dat", "b.dat"]}})


@pytest.mark.parametrize("shutter", [False, [True, False]], ids=["off", "swept"])
def test_a_run_without_the_shutter_is_refused_rather_than_taken_as_with_it(
        tmp_path, monkeypatch, shutter):
    """
    A run models the window with the shutter closed during read-out.

    Smear of the band is left to the read-out model.
    """
    with pytest.raises(ValueError, match="detector.shutter must be true for an instrument run"):
        _run(tmp_path, monkeypatch, {**UNIFORM, "detector": {"shutter": shutter}})


@pytest.mark.parametrize("name", ["cte_parallel", "cte_serial"])
def test_a_run_with_charge_left_behind_is_refused_rather_than_taken_as_without(
        tmp_path, monkeypatch, name):
    """A CTE other than 1 or the default is refused, as a run does not model charge transfer."""
    with pytest.raises(ValueError, match=f"detector.{name} must be 1 or its default"):
        _run(tmp_path, monkeypatch, {**UNIFORM, "detector": {name: 0.99999}})
    for accepted in (1.0, getattr(Detector_SWC, name)):
        _run(tmp_path, monkeypatch, {**UNIFORM, "detector": {name: accepted}})


def test_the_cameras_read_out_settings_are_taken_from_the_configuration():
    """They describe the camera for the read-out model; a run accepts them and builds it."""
    from eclipse.main import _validate_config_keys
    from eclipse.utils import _parse_section, load_yaml_config

    config = load_yaml_config(yaml.safe_dump({**UNIFORM, "detector": {
        "shutter": True, "n_rows": 1024, "ccd_gap": "2 mm", "row_transfer_time": "20 us",
        "pixel_period": "1 us", "serial_prescan": 0, "parallel_overscan_rows": 0}}))
    _validate_config_keys(config, "SWC")
    fixed, sweep = _parse_section(config["detector"], "detector")
    assert not sweep
    det = Detector_SWC(**fixed)
    assert (det.shutter, det.n_rows, det.serial_prescan, det.parallel_overscan_rows) == (
        True, 1024, 0, 0)
    assert det.ccd_gap == 2 * u.mm
    assert det.row_transfer_time == 20 * u.us and det.pixel_period == 1 * u.us


def test_a_yaml_merge_key_is_read_as_yaml_reads_it():
    from eclipse.utils import load_yaml_config

    text = "a: &a {x: 1, y: 1}\nb:\n  <<: *a\n  y: 2\n"
    assert load_yaml_config(text) == yaml.safe_load(text) == {"a": {"x": 1, "y": 1},
                                                              "b": {"x": 1, "y": 2}}
    with pytest.raises(yaml.constructor.ConstructorError, match="'y' is given twice"):
        load_yaml_config(text + "  y: 3\n")


@pytest.mark.parametrize("text, message", [
    ("instrument: SWC\nuniform_intensity: 5000 erg / (s cm2 sr)\n"
     "simulation:\n  expos: 10 s\nsimulation:\n  slit_width: 0.4 arcsec\n", "'simulation' is given twice"),
    ("instrument: SWC\nuniform_intensity: 5000 erg / (s cm2 sr)\n"
     "simulation:\n  expos: [5 s, 10 s]\n  expos: 10 s\n", "'expos' is given twice"),
])
def test_a_key_given_twice_is_refused(tmp_path, monkeypatch, text, message):
    with pytest.raises(yaml.constructor.ConstructorError, match=message):
        _run(tmp_path, monkeypatch, None, text)


@pytest.mark.parametrize("section, message", [
    ({"expos": []}, "'simulation.expos' is empty"),
    ({"noise": None}, "'simulation.noise' is empty"),
])
def test_an_empty_value_is_refused(tmp_path, monkeypatch, section, message):
    with pytest.raises(ValueError, match=message):
        _run(tmp_path, monkeypatch, {**UNIFORM, "simulation": section})


@pytest.mark.parametrize("extra, message", [
    ({"n_iter": 0}, "'n_iter' must be a whole number"),
    ({"n_iter": "1e3"}, "'n_iter' must be a whole number"),
    ({"instrument": None}, "'instrument' must be SWC or EIS"),
    ({"offchip_bin_slit": 2.7}, "'offchip_bin_slit' must be whole numbers"),
    ({"thermal_width": "-20 km/s"}, "'thermal_width' must be a positive speed"),
    ({"thermal_width": "0 km/s"}, "'thermal_width' must be a positive speed"),
    ({"uniform_intensity": "-5000 erg / (s cm2 sr)"}, "'uniform_intensity' must be a positive"),
])
def test_a_top_level_value_that_cannot_be_run_is_refused(tmp_path, monkeypatch, extra, message):
    with pytest.raises(ValueError, match=message):
        _run(tmp_path, monkeypatch, {**UNIFORM, **extra})


def test_every_combination_of_a_sweep_is_checked_before_the_first_runs(tmp_path, monkeypatch,
                                                                         capsys):
    """There is no 0.3 arcsec slit; found at its turn, it would end the sweep and lose the rest."""
    with pytest.raises(ValueError, match="slit_width must be 0.2, 0.4, 0.8, or 1.6"):
        _run(tmp_path, monkeypatch, {**UNIFORM, "simulation": {
            "expos": ["5 s", "10 s"], "slit_width": ["0.2 arcsec", "0.3 arcsec"]}})
    assert "Combination 1" not in capsys.readouterr().out


@pytest.mark.parametrize("config, message", [
    # At 0.05 arcsec per pixel, the 0.2 arcsec slit that psf_params assumes
    # is 4 pixels wide, more than its 2.54-pixel spectral FWHM.
    ({**UNIFORM, "detector": {"plate_scale_angle": ["0.159 arcsec / pix", "0.05 arcsec / pix"]}},
     "leaves nothing for the optics"),
    ({**UNIFORM, "instrument": "EIS", "simulation": {
        "slit_width": "1 arcsec", "psf": True, "spectral_psf": ["quadrature", "convolution"]}},
     "Telescope_EIS has no psf_slit_width"),
])
def test_a_spectral_psf_the_telescope_and_detector_cannot_give_is_refused_before_the_first_runs(
        tmp_path, monkeypatch, capsys, config, message):
    with pytest.raises(ValueError, match=message):
        _run(tmp_path, monkeypatch, config)
    assert "Combination 1" not in capsys.readouterr().out


def test_off_chip_binning_beyond_the_scene_is_refused_before_the_first_combination_runs(
        tmp_path, monkeypatch, capsys):
    """A one-row scene can be binned by 1 but not 2, and 2 is refused before 1 runs."""
    from eclipse.synthesis_file import SpectralLine, Synthesis, write_synthesis

    edges = np.arange(3) * 0.1 * u.Mm
    wavelength = 195.119 * u.AA + np.arange(-30, 31) * 0.003 * u.AA
    line = SpectralLine(intensity=np.ones((2, 2, 61)) * 1e13 * u.erg / (u.s * u.cm**2 * u.sr * u.cm),
                        wavelength=wavelength, rest_wavelength=195.119 * u.AA)
    write_synthesis(Synthesis(lines={"Fe12_195.1190": line}, x_edges=edges, y_edges=edges),
                    tmp_path / "file.h5")
    with pytest.raises(ValueError, match="offchip_bin_slit 2 bins more rows than the 1"):
        _run(tmp_path, monkeypatch, {"instrument": "SWC", "n_iter": 1,
                                     "synthesis_file": str(tmp_path / "file.h5"),
                                     "offchip_bin_slit": [1, 2]})
    assert "Combination 1" not in capsys.readouterr().out


def test_the_line_of_a_uniform_intensity_is_said_to_be_ignored_elsewhere(tmp_path, monkeypatch):
    from eclipse.synthesis_file import SpectralLine, Synthesis, write_synthesis

    edges = np.arange(3) * 0.1 * u.Mm
    wavelength = 195.119 * u.AA + np.arange(-30, 31) * 0.003 * u.AA
    line = SpectralLine(intensity=np.ones((2, 2, 61)) * 1e13 * u.erg / (u.s * u.cm**2 * u.sr * u.cm),
                        wavelength=wavelength, rest_wavelength=195.119 * u.AA)
    write_synthesis(Synthesis(lines={"Fe12_195.1190": line}, x_edges=edges, y_edges=edges),
                    tmp_path / "file.h5")
    with pytest.warns(UserWarning, match="'thermal_width' is ignored"):
        _run(tmp_path, monkeypatch, {"instrument": "SWC", "n_iter": 1,
                                     "synthesis_file": str(tmp_path / "file.h5"),
                                     "thermal_width": "30 km/s"})


def test_an_atmosphere_below_absolute_zero_or_of_negative_density_is_refused():
    """Such cells would be silently left out of the synthesis."""
    edges = {axis: np.arange(3) * u.Mm for axis in ("x_edges", "y_edges", "z_edges")}
    temperature = np.full((2, 2, 2), 1e6) * u.K
    density = np.full((2, 2, 2), 1e9) / u.cm**3
    with pytest.raises(ValueError, match="temperature must be above zero"):
        Atmosphere(temperature=-temperature, electron_density=density, **edges)
    with pytest.raises(ValueError, match="electron_density cannot be negative"):
        Atmosphere(temperature=temperature, electron_density=-density, **edges)
    # An empty cell may have no density.
    Atmosphere(temperature=temperature, electron_density=0 * density, **edges)


@pytest.mark.parametrize("name, message", [
    ("FeXII_195.119", "Cannot parse line name 'FeXII_195.119'"),
    ("Xx12_195.119", "'Xx12_195.119': Xx is not an element"),
    ("Fe0_195.119", "Fe has ionisation stages 1 to 27, got 0"),
    ("Fe28_195.119", "Fe has ionisation stages 1 to 27, got 28"),
    ("Fe12_0", "'Fe12_0': the wavelength must be above zero"),
    ("Fe12_" + "9" * 400, "the wavelength must be above zero"),
])
def test_a_line_name_that_cannot_be_read_is_refused_before_the_atmosphere_is(monkeypatch, name,
                                                                             message):
    from eclipse import synthesis

    def never(*args, **kwargs):
        raise AssertionError("the atmosphere was read")

    monkeypatch.setattr(synthesis, "read_atmosphere", never)
    monkeypatch.setattr(sys, "argv", ["synthesise-spectra", "--atmosphere", "box.h5",
                                      "--lines", "Fe12_195.119", name])
    with pytest.raises(ValueError, match=message):
        synthesis.main()


def test_a_line_name_is_read_as_its_element_stage_and_wavelength():
    from eclipse.synthesis import _parse_line_name

    assert _parse_line_name("Fe12_195.1190") == ("Fe", 12, 195.119)
    assert _parse_line_name("H1_1215.67") == ("H", 1, 1215.67)
    assert _parse_line_name("Fe27_1.78") == ("Fe", 27, 1.78)


def test_each_element_is_looked_up_once(monkeypatch):
    import plasmapy.particles

    from eclipse import utils
    from eclipse.synthesis import _parse_line_name

    looked_up = []
    real_symbol = plasmapy.particles.atomic_symbol

    def counting_symbol(symbol_or_number):
        looked_up.append(symbol_or_number)
        return real_symbol(symbol_or_number)

    monkeypatch.setattr(plasmapy.particles, "atomic_symbol", counting_symbol)
    monkeypatch.setattr(utils, "_ELEMENTS", {})
    for _ in range(3):
        _parse_line_name("Fe12_195.1190")
        _parse_line_name("Fe9_171.073")
    iron = (26, plasmapy.particles.standard_atomic_weight("Fe").to_value(u.u))
    assert utils.element_data("Fe") == iron
    assert utils.element_data(26) == iron
    assert looked_up == ["Fe"]
    with pytest.raises(ValueError, match="Xx is not an element"):
        _parse_line_name("Xx1_100.0")


def test_a_gaussian_named_in_capitals_and_a_blur_across_the_slit_are_accepted():
    Telescope_EUVST(psf_type="Gaussian", psf_across_slit=1 * u.arcsec)
    Telescope_EIS(psf_across_slit=0.5 * u.arcmin)


def test_an_unknown_instrument_is_refused():
    with pytest.raises(ValueError, match="instrument must be SWC or EIS"):
        Simulation(instrument="SW", slit_width=0.4 * u.arcsec)
