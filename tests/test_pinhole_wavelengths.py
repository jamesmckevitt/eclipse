"""A pinhole is placed along the dispersion by its wavelength, the same for every line."""
import warnings

import astropy.units as u
import numpy as np
import pytest
from astropy.wcs import WCS
from ndcube import NDCube

from eclipse.config import Detector_SWC, Simulation, Telescope_EUVST
from eclipse.main import _parse_pinhole_config
from eclipse.pinhole_diffraction import (airy_peak_fraction_per_pixel,
                                         apply_euv_pinhole_diffraction,
                                         calculate_pinhole_diffraction_pattern)
from eclipse.radiometric import add_pinhole_visible_light
from eclipse.readout import FocalPlane_SWC

FE12 = 195.119 * u.AA
FE10 = 184.537 * u.AA
N_SLIT, N_SCAN, N_SPECTRAL = 33, 2, 41
# Half the light is blocked by the filter everywhere, so every pixel's
# blocked light equals its photons.
PASSED = 0.5
SIZE = 20 * u.um


def _window(rest, det, unit=u.photon / u.pixel):
    """Detector cube of ones, its pixels as wide as the focal plane's at `rest`."""
    width = FocalPlane_SWC.from_detector(det).pixel_width(rest) * u.pixel
    wcs = WCS(naxis=3)
    wcs.wcs.ctype = ["WAVE", "SOLX", "SOLY"]
    wcs.wcs.cunit = ["Angstrom", "arcsec", "arcsec"]
    wcs.wcs.crpix = [(N_SPECTRAL + 1) / 2, (N_SCAN + 1) / 2, (N_SLIT + 1) / 2]
    wcs.wcs.crval = [rest.to_value(u.AA), 0.0, 0.0]
    wcs.wcs.cdelt = [width.to_value(u.AA), 0.4, 0.1]
    shape = (N_SLIT, N_SCAN, N_SPECTRAL)
    return NDCube(np.ones(shape), wcs=wcs, unit=unit,
                  meta={"rest_wav": rest, "photon_filter_transmission": np.full(shape, PASSED)})


def _sim(**spectral):
    return Simulation(instrument="SWC", enable_pinholes=True, pinhole_sizes=[SIZE],
                      pinhole_positions=[0.5], noise=False, **spectral)


def _added(sim, rest, det):
    """EUV photons a pinhole adds to each pixel of a window on `rest`."""
    return apply_euv_pinhole_diffraction(_window(rest, det), det, sim, Telescope_EUVST()).data - 1.0


def test_a_pinhole_at_a_lines_wavelength_lights_that_line_and_not_one_far_away():
    det = Detector_SWC()
    sim = _sim(pinhole_wavelengths=[FE12])
    on_fe12, on_fe10 = _added(sim, FE12, det), _added(sim, FE10, det)
    # Over Fe XII it is centred on the line, the middle pixel, and adds the
    # light the filter blocked over its area, times the pattern's peak.
    middle = N_SPECTRAL // 2
    assert np.unravel_index(on_fe12.argmax(), on_fe12.shape)[2] == middle
    area_ratio = (np.pi * (SIZE / 2) ** 2 / (det.pix_size * u.pix) ** 2).decompose().value
    peak = (1 - PASSED) / PASSED * area_ratio * airy_peak_fraction_per_pixel(
        SIZE, det.filter_distance, FE12, det.pix_size * u.pix)
    assert on_fe12.max() == pytest.approx(peak, rel=1e-9)
    # Fe X is some 620 pixels away, where the Airy pattern at EUV wavelengths
    # is a few millionths of its peak.
    assert on_fe10.max() < 1e-5 * on_fe12.max()


def test_a_pinhole_is_placed_where_its_wavelength_lands_in_the_window():
    from eclipse.pinhole_diffraction import _spectral_places

    det = Detector_SWC()
    cube = _window(FE12, det)
    column = 30
    wavelength = u.Quantity(cube.axis_world_coords_values(2)[0])[column]
    sim = _sim(pinhole_wavelengths=[wavelength])
    place = _spectral_places(sim, cube, det)[0]["pinhole_pixel_spectral"]
    # The window's pixels are as wide as the focal plane's at the line, which
    # changes by about 2 parts in 10,000 across 60 pixels.
    assert place == pytest.approx(column, abs=0.01)
    added = _added(sim, FE12, det)
    assert np.unravel_index(added.argmax(), added.shape)[2] == column


def test_visible_light_through_a_pinhole_is_centred_where_its_wavelength_lands():
    det = Detector_SWC()
    cube = _window(FE12, det, unit=u.electron / u.pixel)
    column = 8
    wavelength = u.Quantity(cube.axis_world_coords_values(2)[0])[column]
    sim = Simulation(instrument="SWC", enable_pinholes=True, pinhole_sizes=[SIZE],
                     pinhole_positions=[0.5], noise=False, pinhole_wavelengths=[wavelength],
                     vis_sl=1e16 * u.photon / (u.s * u.cm ** 2))
    added = add_pinhole_visible_light(cube, 1 * u.s, det, sim, Telescope_EUVST(),
                                      noise=False).data - 1.0
    assert np.unravel_index(added.argmax(), added.shape)[2] == column


def test_a_pinhole_beyond_the_focal_plane_is_refused():
    det = Detector_SWC()
    sim = _sim(pinhole_wavelengths=[300 * u.AA])
    with pytest.raises(ValueError, match="not on the SW focal plane"):
        _added(sim, FE12, det)


def test_a_fraction_of_the_window_warns():
    with pytest.warns(FutureWarning, match="fraction of the observed line's own spectral window"):
        _sim(pinhole_positions_spectral=[0.1])


def test_a_fraction_of_the_window_places_a_pinhole_as_before():
    det = Detector_SWC()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        sim = _sim(pinhole_positions_spectral=[0.1])
    on_fe12, on_fe10 = _added(sim, FE12, det), _added(sim, FE10, det)
    pattern = calculate_pinhole_diffraction_pattern(
        detector_shape=(N_SLIT, N_SPECTRAL), pixel_size=det.pix_size * u.pix,
        pinhole_diameter=SIZE, pinhole_position_slit=0.5, slit_width=sim.slit_width,
        plate_scale=det.plate_scale_angle, distance=det.filter_distance, wavelength=FE12,
        pinhole_position_spectral=0.1)
    area_ratio = (np.pi * (SIZE / 2) ** 2 / (det.pix_size * u.pix) ** 2).decompose().value
    expected = (1 - PASSED) / PASSED * area_ratio * airy_peak_fraction_per_pixel(
        SIZE, det.filter_distance, FE12, det.pix_size * u.pix) * pattern
    assert on_fe12 == pytest.approx(np.broadcast_to(expected[:, None, :], on_fe12.shape),
                                    rel=1e-12)
    # The fraction is of each line's own window, so every line gets the same
    # light, apart from the pattern's size changing with wavelength.
    assert (np.unravel_index(on_fe12.argmax(), on_fe12.shape)[2]
            == np.unravel_index(on_fe10.argmax(), on_fe10.shape)[2]
            == round(0.1 * (N_SPECTRAL - 1)))


def test_a_fraction_of_the_window_and_a_wavelength_together_are_refused():
    with pytest.raises(ValueError, match="give only one of them"):
        _sim(pinhole_positions_spectral=[0.1], pinhole_wavelengths=[FE12])
    with pytest.raises(ValueError, match="give only one of them"):
        _parse_pinhole_config({"pinhole_sizes": ["20 um"], "pinhole_positions": [0.5],
                               "pinhole_positions_spectral": [0.1],
                               "pinhole_wavelengths": ["195.119 Angstrom"]})


def test_a_run_file_gives_each_pinholes_wavelength_with_its_unit():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sizes, positions, spectral, wavelengths = _parse_pinhole_config(
            {"pinhole_sizes": ["20 um", "5 um"], "pinhole_positions": [0.3, 0.7],
             "pinhole_wavelengths": ["195.119 Angstrom", "18.4537 nm"]})
    assert spectral == []
    assert [w.to_value(u.AA) for w in wavelengths] == pytest.approx([195.119, 184.537])


def test_a_run_file_warns_of_a_fraction_of_the_window():
    with pytest.warns(FutureWarning, match="Give pinhole_wavelengths instead"):
        _parse_pinhole_config({"pinhole_sizes": ["20 um"], "pinhole_positions": [0.5],
                               "pinhole_positions_spectral": [0.1]})


@pytest.mark.parametrize("bad", [[195.119], ["0.3 arcsec"], ["-195 Angstrom"]])
def test_a_pinhole_wavelength_must_be_a_wavelength(bad):
    with pytest.raises(ValueError, match="must be a wavelength"):
        _parse_pinhole_config({"pinhole_sizes": ["20 um"], "pinhole_positions": [0.5],
                               "pinhole_wavelengths": bad})


def test_pinhole_wavelengths_must_match_the_sizes():
    with pytest.raises(ValueError, match="same length as pinhole_sizes"):
        _sim(pinhole_wavelengths=[FE12, FE10])


def test_a_results_file_from_a_run_with_the_old_setting_reads_back_without_a_warning(tmp_path):
    from eclipse.results_file import load_results, save_results
    with pytest.warns(FutureWarning, match="pinhole_positions_spectral"):
        sim = Simulation(enable_pinholes=True, pinhole_sizes=[20 * u.um],
                         pinhole_positions=[0.5], pinhole_positions_spectral=[0.5])
    path = save_results(tmp_path / "run.h5", {"instrument": "SWC", "sim": sim})
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        read = load_results(path)
    assert read["sim"].pinhole_positions_spectral == [0.5]
