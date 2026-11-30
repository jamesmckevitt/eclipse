"""The spectral PSF depends on the slit width (issue #31).

ECLIPSE's 43.00 mA (2.54 SWC pixels) is the RSC-2022021C value for the
0.2 arcsec slit: the 0.352 arcsec optics FWHM at 212.3 A and the slit in
quadrature, 0.405 arcsec. `spectral_psf: convolution` convolves the optics
Gaussian with the slit's image instead.
"""
import sys

import astropy.constants as const
import astropy.units as u
import numpy as np
import pytest
import yaml
from astropy.wcs import WCS
from ndcube import NDCube

from eclipse.analysis import analyse_fit_statistics, load_instrument_response_results
from eclipse.config import (Detector_EIS, Detector_SWC, Simulation,
                            Telescope_EIS, Telescope_EUVST)
from eclipse.data_processing import (_spectra_on_the_detector,
                                     create_uniform_intensity_cube, pad_spectral_axis)
from eclipse.frame import _response, _row_bounds
from eclipse.main import _validate_config_keys
from eclipse.radiometric import (_kernel_reach, _spectral_kernel, _spectral_response,
                                 apply_focusing_optics_psf, slit_image_width,
                                 spectral_blur_fwhm, spectral_line_spread,
                                 spectral_optics_fwhm,
                                 spectral_psf_fwhm, spectral_psf_margin,
                                 spectral_psf_reach)
from eclipse.readout import FocalPlane_SWC
from eclipse.synthesis_file import write_line_cubes
from eclipse.utils import VELOCITY_CONVENTION, _fwhm_to_sigma

# The optical design alone, whose widths these tests check.
TEL = Telescope_EUVST(resolution_budget="none")
DET = Detector_SWC()
REST = 195.119 * u.Angstrom
SLITS = [0.2, 0.4, 0.8, 1.6]  # arcsec, every SWC slit
N_SLIT, N_WAVE = 5, 81


def _frame(slit_width, spectral_psf="quadrature", profile=None):
    """One exposure of a line uniform along the slit, one pixel wide unless `profile` is given."""
    if profile is None:
        profile = np.zeros(N_WAVE)
        profile[N_WAVE // 2] = 1.0
    data = np.tile(profile, (N_SLIT, 1, 1))
    n_wave = profile.size
    wcs = WCS(naxis=3)
    wcs.wcs.ctype = ["WAVE", "HPLN-TAN", "HPLT-TAN"]
    wcs.wcs.cunit = ["Angstrom", "arcsec", "arcsec"]
    wcs.wcs.cdelt = [0.0169, slit_width, 0.159]
    wcs.wcs.crpix = [(n_wave + 1) / 2, 1.0, (N_SLIT + 1) / 2]
    wcs.wcs.crval = [REST.to_value(u.Angstrom), 0.0, 0.0]
    cube = NDCube(data, wcs=wcs, unit=u.photon / u.pix, meta={"rest_wav": REST})
    sim = Simulation(slit_width=slit_width * u.arcsec, spectral_psf=spectral_psf)
    return cube, sim


def _profile(slit_width, spectral_psf="quadrature"):
    """Line profile along the dispersion after the PSF."""
    cube, sim = _frame(slit_width, spectral_psf)
    out = apply_focusing_optics_psf(cube, TEL, DET, sim, convolve_spatial=False)
    return out.data[N_SLIT // 2, 0]


def _fwhm(profile):
    """Full width at half maximum of a single-peaked profile, in pixels."""
    half = profile.max() / 2
    above = np.nonzero(profile >= half)[0]
    left, right = above[0], above[-1]
    # Interpolate each crossing between the last pixel above half and the next.
    x_left = left - (profile[left] - half) / (profile[left] - profile[left - 1])
    x_right = right + (profile[right] - half) / (profile[right] - profile[right + 1])
    return x_right - x_left


def _variance(profile):
    x = np.arange(profile.size)
    mean = (x * profile).sum() / profile.sum()
    return ((x - mean) ** 2 * profile).sum() / profile.sum()


# ----------------------------------------------------------------------
# The widths
# ----------------------------------------------------------------------
def test_the_optics_part_is_the_one_rsc_2022021c_gives():
    """0.352 arcsec, or 0.405 arcsec with the 0.2 arcsec slit added in quadrature."""
    plate_scale = DET.plate_scale_angle.to_value(u.arcsec / u.pixel)
    # The document's own convolved value is the quadrature sum.
    assert np.hypot(0.352, 0.2) == pytest.approx(0.405, abs=5e-4)
    # The derived optics part agrees within the rounding of 43.00 mA to 2.54
    # pixels and of 0.0118 arcsec per micron times 13.5 micron pixels to 0.159
    # arcsec per pixel.
    assert spectral_optics_fwhm(TEL, DET) * plate_scale == pytest.approx(0.352, abs=0.002)
    assert slit_image_width(0.2 * u.arcsec, DET) == pytest.approx(0.2 / plate_scale)


def test_the_reference_slit_keeps_the_spectral_fwhm_it_was_given():
    """Bit for bit, so a 0.2 arcsec run is unchanged."""
    assert spectral_psf_fwhm(TEL, DET, 0.2 * u.arcsec) == 2.54
    other = Telescope_EUVST(psf_params=[2.66 * u.pixel, 3.1 * u.pixel], resolution_budget="none")
    assert spectral_psf_fwhm(other, DET, 0.2 * u.arcsec) == 3.1


@pytest.mark.parametrize("slit, expected", [(0.4, 3.35), (0.8, 5.49), (1.6, 10.30)])
def test_wider_slits_add_their_width_in_quadrature(slit, expected):
    plate_scale = DET.plate_scale_angle.to_value(u.arcsec / u.pixel)
    optics_squared = 2.54**2 - (0.2 / plate_scale) ** 2
    fwhm = spectral_psf_fwhm(TEL, DET, slit * u.arcsec)
    assert fwhm == pytest.approx(np.sqrt(optics_squared + (slit / plate_scale) ** 2))
    assert fwhm == pytest.approx(expected, abs=0.005)


def test_the_reference_slit_blurs_exactly_as_one_fixed_psf_did():
    """The 0.2 arcsec slit gets the same PSF as a telescope with no `psf_slit_width`."""
    fixed = Telescope_EUVST(psf_slit_width=None, resolution_budget="none")
    for convolve_spatial in (True, False):
        cube, sim = _frame(0.2)
        cube.data[0, 0, 10] = 3.0  # something that is not uniform along the slit
        now = apply_focusing_optics_psf(cube, TEL, DET, sim, convolve_spatial=convolve_spatial)
        before = apply_focusing_optics_psf(cube, fixed, DET, sim,
                                           convolve_spatial=convolve_spatial)
        assert np.array_equal(now.data, before.data)


@pytest.mark.parametrize("slit", [0.8, 1.6])
def test_a_wide_slit_broadens_the_line_to_the_quadrature_width(slit):
    profile = _profile(slit)
    assert profile.sum() == pytest.approx(1.0, rel=1e-12)
    assert _fwhm(profile) == pytest.approx(spectral_psf_fwhm(TEL, DET, slit * u.arcsec),
                                           rel=0.01)


# ----------------------------------------------------------------------
# The exact convolution
# ----------------------------------------------------------------------
@pytest.mark.parametrize("slit", SLITS)
def test_the_convolution_is_the_optics_gaussian_across_the_slit_image(slit):
    """Compared with a numerical convolution on a grid a thousand times finer."""
    kernel = spectral_line_spread(TEL, DET, slit * u.arcsec)
    sigma = _fwhm_to_sigma(spectral_optics_fwhm(TEL, DET))
    half = 0.5 * slit_image_width(slit * u.arcsec, DET)

    x = np.arange(-(kernel.size // 2), kernel.size // 2 + 1)
    # Average the Gaussian across the rectangle at each pixel centre by the
    # midpoint rule.
    n = 20000
    offsets = -half + (2 * half / n) * (np.arange(n) + 0.5)
    numerical = np.array([np.exp(-0.5 * ((centre - offsets) / sigma) ** 2).sum()
                          for centre in x])
    numerical /= numerical.sum()
    assert kernel.sum() == pytest.approx(1.0, rel=1e-12)
    assert kernel == pytest.approx(numerical, rel=1e-4, abs=1e-9)


def test_a_wide_slit_gives_a_flat_topped_profile():
    """The 1.6 arcsec slit is ten pixels wide, against an optics FWHM of 2.2."""
    kernel = spectral_line_spread(TEL, DET, 1.6 * u.arcsec)
    centre = kernel.size // 2
    top = kernel[centre - 2:centre + 3]
    assert top.min() == pytest.approx(top.max(), rel=1e-3)
    # Its FWHM is the width of the slit image, while the Gaussian is rounder
    # and wider at the top.
    assert _fwhm(_profile(1.6, "convolution")) == pytest.approx(
        slit_image_width(1.6 * u.arcsec, DET), rel=0.03)
    gaussian = _profile(1.6)
    assert gaussian[centre - 2:centre + 3].min() < 0.95 * gaussian.max()


def test_the_convolution_is_narrower_than_quadrature_for_the_narrow_slit():
    """A rectangle adds less to the width than a Gaussian of the same FWHM."""
    convolved = _profile(0.2, "convolution")
    quadrature = _profile(0.2)
    assert convolved.sum() == pytest.approx(1.0, rel=1e-12)
    assert _variance(convolved) < _variance(quadrature)


# ----------------------------------------------------------------------
# EIS and the configuration
# ----------------------------------------------------------------------
@pytest.mark.parametrize("slit", [1, 2, 4])
def test_eis_keeps_one_spectral_psf_for_every_slit(slit):
    assert spectral_psf_fwhm(Telescope_EIS(), Detector_EIS(), slit * u.arcsec) == 3.0


def test_eis_cannot_convolve_a_psf_that_is_not_split_into_optics_and_slit():
    with pytest.raises(ValueError, match="psf_slit_width"):
        spectral_line_spread(Telescope_EIS(), Detector_EIS(), 1 * u.arcsec)


def test_a_spectral_fwhm_narrower_than_its_own_slit_is_refused():
    narrow = Telescope_EUVST(psf_params=[2.66 * u.pixel, 1.0 * u.pixel])
    with pytest.raises(ValueError, match="leaves nothing for the optics"):
        spectral_psf_fwhm(narrow, DET, 0.4 * u.arcsec)


def test_the_configuration_takes_the_new_settings():
    _validate_config_keys({"instrument": "SWC", "uniform_intensity": "5000 erg / (s cm2 sr)",
                           "simulation": {"spectral_psf": "convolution"},
                           "telescope": {"psf_slit_width": "0.2 arcsec"}}, "SWC")
    with pytest.raises(ValueError, match="spectral_psf must be"):
        Simulation(spectral_psf="gaussian")


def test_the_uniform_intensity_grid_holds_a_wide_slit_line():
    """The grid is sized for the line after this slit's PSF.

    The size is the same with `psf` on or off, so a sweep of `psf` sees one
    grid per slit.
    """
    widths = []
    for slit in (0.2, 1.6):
        cube = create_uniform_intensity_cube(
            total_intensity=5000 * u.erg / (u.s * u.cm**2 * u.sr),
            rest_wavelength=REST, thermal_width=20 * u.km / u.s, det=DET,
            sim=Simulation(slit_width=slit * u.arcsec), tel=TEL)
        widths.append(cube.data.shape[-1])
    assert widths[1] > 3 * widths[0]


# ----------------------------------------------------------------------
# The wavelength window of a synthesis
# ----------------------------------------------------------------------
@pytest.mark.parametrize("slit, margin", [(0.2, 0), (0.4, 1), (0.8, 4), (1.6, 10)])
def test_a_wider_slit_widens_the_window_by_its_extra_reach(slit, margin):
    assert spectral_psf_margin(TEL, DET, slit * u.arcsec) == margin
    assert spectral_psf_margin(Telescope_EIS(), Detector_EIS(), 4 * u.arcsec) == 0


def test_a_widened_window_keeps_a_doppler_shifted_line():
    """The default synthesis window, 300 km/s either side, is 25 pixels at 195 A.

    The 1.6 arcsec PSF spreads about a seventh of a line at +200 km/s, five
    pixels from the end, off that window. The widened window holds all of
    it but the Gaussian's far wing, a few parts in ten thousand, which is
    also lost when the light is laid onto the pixels. The existing pixels
    keep their wavelengths.
    """
    pixel = (DET.wvl_res * u.pixel).to(u.AA)
    shift = (200 * u.km / u.s / const.c * REST / pixel).to_value(u.dimensionless_unscaled)
    sigma = (20 * u.km / u.s / const.c * REST / pixel).to_value(u.dimensionless_unscaled)
    x = np.arange(25) - 12
    cube, sim = _frame(1.6, profile=np.exp(-0.5 * ((x - shift) / sigma) ** 2))
    total = cube.data.sum()

    margin = spectral_psf_margin(TEL, DET, sim.slit_width)
    widened = pad_spectral_axis(cube, margin)
    assert np.array_equal(widened.data[..., margin:-margin], cube.data)
    assert widened.wcs.wcs.crpix[0] == cube.wcs.wcs.crpix[0] + margin

    cut = apply_focusing_optics_psf(cube, TEL, DET, sim, convolve_spatial=False)
    kept = apply_focusing_optics_psf(widened, TEL, DET, sim, convolve_spatial=False)
    assert cut.data.sum() < 0.9 * total
    assert kept.data.sum() == pytest.approx(total, rel=1e-3)


def test_the_window_is_widened_only_along_wavelength():
    """Wavelength must be the last data axis, which is the first WCS axis."""
    wcs = WCS(naxis=3)
    wcs.wcs.ctype = ["HPLN-TAN", "HPLT-TAN", "WAVE"]
    cube = NDCube(np.zeros((4, 3, 2)), wcs=wcs)
    with pytest.raises(ValueError, match="last data axis, which is the first WCS axis"):
        pad_spectral_axis(cube, 1)


def test_the_reference_slit_cannot_be_swept(tmp_path, monkeypatch):
    """The grids are cached and sized by slit width."""
    from eclipse.main import main

    config = tmp_path / "sweep.yaml"
    config.write_text(yaml.safe_dump({
        "instrument": "SWC", "uniform_intensity": "5000 erg / (s cm2 sr)",
        "n_iter": 1, "ncpu": 1,
        "telescope": {"psf_slit_width": ["0.2 arcsec", "0.4 arcsec"]},
    }))
    monkeypatch.setattr(sys, "argv", ["eclipse", "--config", str(config)])
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="psf_slit_width.*cannot be swept"):
        main()


def test_an_instrument_run_widens_a_synthesis_window_for_a_wide_slit(tmp_path, monkeypatch):
    """End to end, from a synthesis file with the default window to the saved rebinned cubes."""
    from eclipse.main import main

    n_spec, n_cells = 121, 8  # 300 km/s either side at 5 km/s; 1.5 Mm square
    step = (5 * u.km / u.s / const.c * REST).to_value(u.cm)
    sigma = (20 * u.km / u.s / const.c * REST).to_value(u.cm)
    offsets = (np.arange(n_spec) - n_spec // 2) * step
    wcs = WCS(naxis=3)
    wcs.wcs.ctype = ["WAVE", "SOLX", "SOLY"]
    wcs.wcs.cunit = ["cm", "Mm", "Mm"]
    wcs.wcs.cdelt = [step, 0.192, 0.192]
    wcs.wcs.crpix = [(n_spec + 1) / 2, (n_cells + 1) / 2, (n_cells + 1) / 2]
    wcs.wcs.crval = [REST.to_value(u.cm), 0.0, 0.0]
    line = 1e13 * np.exp(-0.5 * (offsets / sigma) ** 2)
    cube = NDCube(np.tile(line, (n_cells, n_cells, 1)), wcs=wcs,
                  unit=u.erg / (u.s * u.cm**3 * u.sr),
                  meta={"rest_wav": REST, "integration_axis": "z",
                        "velocity_convention": VELOCITY_CONVENTION})
    synthesis_file = write_line_cubes({"Fe12_195.1190": cube}, tmp_path / "synthesis.h5")

    config = tmp_path / "window.yaml"
    config.write_text(yaml.safe_dump({
        "instrument": "SWC", "synthesis_file": str(synthesis_file),
        "reference_line": "Fe12_195.1190", "n_iter": 1, "ncpu": 1,
        "simulation": {"slit_width": ["0.2 arcsec", "1.6 arcsec"], "expos": "10 s",
                       "psf": True, "noise": False},
    }))
    monkeypatch.setattr(sys, "argv", ["eclipse", "--config", str(config)])
    monkeypatch.chdir(tmp_path)
    main()

    cubes = load_instrument_response_results(tmp_path / "run" / "result" / "window.h5")[
        "cube_reb_dict"]
    narrow, wide = cubes[(0.2, 1)], cubes[(1.6, 1)]
    margin = spectral_psf_margin(TEL, DET, 1.6 * u.arcsec)
    assert wide.data.shape[-1] == narrow.data.shape[-1] + 2 * margin
    assert wide.wcs.wcs.crpix[0] == narrow.wcs.wcs.crpix[0] + margin


def test_an_instrument_run_measures_the_width_each_slit_gives(tmp_path, monkeypatch):
    """End to end, from a configuration to fitted widths, with the noise off."""
    from eclipse.main import main

    config = tmp_path / "slits.yaml"
    config.write_text(yaml.safe_dump({
        "instrument": "SWC",
        "uniform_intensity": "5000 erg / (s cm2 sr)",
        "n_iter": 1,
        "ncpu": 1,
        "simulation": {"slit_width": ["0.2 arcsec", "1.6 arcsec"], "expos": "10 s",
                       "psf": True, "noise": False,
                       "spectral_psf": ["quadrature", "convolution"]},
        "telescope": {"resolution_budget": "none"},
    }))
    monkeypatch.setattr(sys, "argv", ["eclipse", "--config", str(config)])
    monkeypatch.chdir(tmp_path)
    main()

    results = load_instrument_response_results(tmp_path / "run" / "result" / "slits.h5")
    measured = {}
    for combination in results["results"]["all_combinations"].values():
        parameters = combination["parameters"]
        slit = parameters["simulation.slit_width"].to_value(u.arcsec)
        stats = analyse_fit_statistics(combination)
        fitted = np.nanmean(stats["w_mean"].to_value(u.AA))
        true = np.nanmean(stats["w_true"].to_value(u.AA))
        measured[slit, parameters["simulation.spectral_psf"]] = (fitted, true)
    assert len(measured) == 4

    # A Gaussian PSF adds its sigma to the line's in quadrature.
    dispersion = DET.wvl_res.to_value(u.AA / u.pixel)
    for slit in (0.2, 1.6):
        fitted, true = measured[slit, "quadrature"]
        sigma_psf = _fwhm_to_sigma(spectral_psf_fwhm(TEL, DET, slit * u.arcsec)) * dispersion
        assert np.sqrt(fitted**2 - true**2) == pytest.approx(sigma_psf, rel=0.05)
    assert measured[1.6, "convolution"][0] > 2 * measured[0.2, "convolution"][0]


@pytest.mark.parametrize("jitter", [0.0, 0.110, 0.5, 1.0])
def test_a_widened_window_keeps_a_line_blurred_by_the_budget(jitter):
    """The reference slit's window widens with the budget and jitter.

    A line at +200 km/s, five pixels from the end of the window, keeps its
    light but for the Gaussian's far wing, a few parts in ten thousand.
    """
    pixel = (DET.wvl_res * u.pixel).to(u.AA)
    shift = (200 * u.km / u.s / const.c * REST / pixel).to_value(u.dimensionless_unscaled)
    sigma = (20 * u.km / u.s / const.c * REST / pixel).to_value(u.dimensionless_unscaled)
    x = np.arange(25) - 12
    cube, sim = _frame(0.2, profile=np.exp(-0.5 * ((x - shift) / sigma) ** 2))
    total = cube.data.sum()
    tel = Telescope_EUVST(pointing_jitter=jitter * u.arcsec)

    margin = spectral_psf_margin(tel, DET, sim.slit_width)
    assert margin == max(0, spectral_psf_reach(tel, DET, sim.slit_width)
                         - spectral_psf_reach(TEL, DET, sim.slit_width))
    kept = apply_focusing_optics_psf(pad_spectral_axis(cube, margin), tel, DET, sim,
                                     convolve_spatial=False)
    assert kept.data.sum() == pytest.approx(total, rel=1e-3)


@pytest.mark.parametrize("tel, det, spectral_psf", [
    (TEL, DET, "quadrature"), (TEL, DET, "convolution"),
    (Telescope_EIS(), Detector_EIS(), "quadrature")])
def test_the_spectral_response_is_the_slit_in_the_gaussian_or_convolved_with_it(
        tel, det, spectral_psf):
    """The shared response: the slit in the Gaussian, or the Gaussian convolved with the slit."""
    slit = (1.0 if isinstance(det, Detector_EIS) else 0.4) * u.arcsec
    sigma, width = _spectral_response(tel, det, slit, spectral_psf)
    kernel = _spectral_kernel(tel, det, slit, spectral_psf)
    reach = _kernel_reach(spectral_psf_fwhm(tel, det, slit))
    if spectral_psf == "quadrature":
        assert sigma == _fwhm_to_sigma(spectral_psf_fwhm(tel, det, slit)) and width == 0.0
        np.testing.assert_array_equal(
            kernel, np.exp(-0.5 * (np.arange(-reach, reach + 1) / sigma) ** 2))
    else:
        assert sigma == _fwhm_to_sigma(spectral_blur_fwhm(tel, det))
        assert width == slit_image_width(slit, det)
        np.testing.assert_array_equal(kernel, spectral_line_spread(tel, det, slit))
        assert kernel.size == 2 * reach + 1


def test_an_unknown_spectral_response_is_refused():
    for function in (_spectral_response, _spectral_kernel):
        with pytest.raises(ValueError, match="spectral_psf must be"):
            function(TEL, DET, 0.2 * u.arcsec, "gaussian")
    cube, sim = _frame(0.2)
    sim.spectral_psf = "gaussian"
    with pytest.raises(ValueError, match="spectral_psf must be"):
        apply_focusing_optics_psf(cube, TEL, DET, sim)


@pytest.mark.parametrize("convolve_spatial", [False, True], ids=["spectral", "both"])
@pytest.mark.parametrize("spectral_psf", ["quadrature", "convolution"])
def test_a_cube_on_the_pixels_is_blurred_with_the_shared_kernel(spectral_psf, convolve_spatial):
    """`apply_focusing_optics_psf` blurs a line by the shared kernel, normalised.

    The line is uniform along the slit, so blurring along it changes nothing.
    """
    cube, sim = _frame(0.4, spectral_psf)
    profile = apply_focusing_optics_psf(cube, TEL, DET, sim,
                                        convolve_spatial=convolve_spatial).data[N_SLIT // 2, 0]
    kernel = _spectral_kernel(TEL, DET, 0.4 * u.arcsec, spectral_psf)
    half = kernel.size // 2
    centre = N_WAVE // 2
    np.testing.assert_allclose(profile[centre - half:centre + half + 1], kernel / kernel.sum(),
                               rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("slit", SLITS)
@pytest.mark.parametrize("spectral_psf", ["quadrature", "convolution"])
def test_a_cube_on_the_pixels_is_widened_by_the_whole_variance_of_the_psf(spectral_psf, slit):
    """Variances add under convolution, so a line one pixel wide takes the PSF's.

    That is the Gaussian's variance, plus the slit image's for
    `"convolution"`. A kernel cut at three sigma falls 1 per cent short for
    the 0.2 arcsec slit.
    """
    sigma, width = _spectral_response(TEL, DET, slit * u.arcsec, spectral_psf)
    assert _variance(_profile(slit, spectral_psf)) == pytest.approx(
        sigma**2 + width**2 / 12, rel=1e-6)


@pytest.mark.parametrize("spectral_psf", ["quadrature", "convolution"])
def test_a_frame_takes_the_shared_response_in_its_rows(spectral_psf):
    """The frame's response is the shared one, converted at the width of each wavelength's row."""
    focal_plane = FocalPlane_SWC()
    wavelength = np.array([175.0, 195.119])
    sigma, box = _response(focal_plane, "left", None, TEL, DET, 0.4 * u.arcsec,
                           spectral_psf, wavelength)
    sigma_rows, box_rows = _spectral_response(TEL, DET, 0.4 * u.arcsec, spectral_psf)
    bounds = _row_bounds(focal_plane, "left")
    row = [np.diff(bounds[(bounds[:, 0] <= w) & (w < bounds[:, 1])][0])[0] for w in wavelength]
    # The row width changes by less than a part in 1e4 within a row.
    np.testing.assert_allclose(sigma / sigma_rows, row, rtol=1e-4)
    if spectral_psf == "convolution":
        np.testing.assert_allclose(box / box_rows, sigma / sigma_rows, rtol=1e-12)
    else:
        assert np.all(box == 0)


def test_eis_cannot_convolve_its_psf_with_a_slit():
    """EIS's measured PSF is not split into the optics and the slit."""
    cube, _ = _frame(0.4)
    sim = Simulation(instrument="EIS", slit_width=1.0 * u.arcsec, spectral_psf="convolution")
    with pytest.raises(ValueError, match="psf_slit_width"):
        apply_focusing_optics_psf(cube, Telescope_EIS(), Detector_EIS(), sim)


def test_rebinning_a_synthesis_refuses_an_unknown_spectral_response():
    sim = Simulation(psf=True)
    sim.spectral_psf = "gaussian"
    wavelength = (195.0 + 0.002 * np.arange(50)) * u.Angstrom
    with pytest.raises(ValueError, match="spectral_psf must be"):
        _spectra_on_the_detector(np.ones((1, 50)), wavelength, DET, sim, TEL)
