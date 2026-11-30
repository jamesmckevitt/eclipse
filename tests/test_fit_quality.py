"""Fits converge, and fits that cannot have measured a line count as failed.

A spectrum with no line, a width wider than the window or a component
outside it must not come back as a successful fit.
"""
import astropy.constants as const
import astropy.units as u
import numpy as np
import pytest
from astropy.wcs import WCS
from ndcube import NDCube

from eclipse.fitting import FitComponent, FitConfig, _unmeasurable, fit_cube_gauss

REST = 195.119 * u.Angstrom
BLEND = 195.179 * u.Angstrom
STEP = 0.0169 * u.Angstrom
N_WAVE = 31
CENTRE = 195.149 * u.Angstrom


def _cube(profile):
    """`profile` in every pixel of a (2, 3, N_WAVE) cube."""
    wcs = WCS(naxis=3)
    wcs.wcs.ctype = ["WAVE", "HPLN-TAN", "HPLT-TAN"]
    wcs.wcs.cunit = ["cm", "arcsec", "arcsec"]
    wcs.wcs.cdelt = [STEP.to_value(u.cm), 0.4, 0.16]
    wcs.wcs.crpix = [(N_WAVE + 1) / 2, 1.0, 1.0]
    wcs.wcs.crval = [CENTRE.to_value(u.cm), 0.0, 0.0]
    return NDCube(np.tile(profile, (2, 3, 1)), wcs=wcs, unit=u.DN / u.pix)


def _wave():
    return CENTRE + (np.arange(N_WAVE) - (N_WAVE - 1) / 2) * STEP


def _gaussian(peak, centre, sigma):
    return peak * np.exp(-0.5 * ((_wave() - centre) / sigma).decompose().value ** 2)


def _shifted(rest, velocity):
    return rest * (1 + velocity / const.c)


@pytest.mark.parametrize("backend, positive", [(None, False), (None, True), ("mpfit", False)])
def test_a_noiseless_blend_is_fitted_to_where_it_is(backend, positive):
    """
    A noiseless untied pair is fitted to within 1e-3 km/s.

    With loose tolerances scipy's lm, the default, stops over 4 km/s short.
    Positive amplitudes switch the fit to trf, so it is checked too.
    """
    velocity = 10 * u.km / u.s
    sigma = 0.03 * u.Angstrom
    profile = (_gaussian(1000.0, _shifted(REST, velocity), sigma)
               + _gaussian(300.0, _shifted(BLEND, velocity), sigma) + 10.0)
    config = FitConfig(components=[FitComponent(REST), FitComponent(BLEND)], backend=backend,
                       constrain_positive_intensity=positive)
    data, _, failed = fit_cube_gauss(_cube(profile), n_jobs=1, fit_config=config,
                                     return_failed=True)
    assert not failed.any()
    for index, rest in ((1, REST), (4, BLEND)):
        fitted = (data[..., index] * u.cm / rest.to(u.cm) - 1) * const.c
        assert np.abs(fitted - velocity).max() < 1e-3 * u.km / u.s
    assert data[..., 0] == pytest.approx(1000.0, rel=1e-6)
    assert data[..., 3] == pytest.approx(300.0, rel=1e-6)


def test_a_spectrum_with_no_line_is_a_failed_fit_not_a_perfect_one():
    """A spectrum with no line fails, as one with no photons does."""
    profile = _gaussian(50.0, REST, 0.03 * u.Angstrom)
    cube = _cube(profile)
    cube.data[0, 1] = 0.0
    cube.data[1, 2] = 7.0
    _, _, failed = fit_cube_gauss(cube, n_jobs=1, return_failed=True)
    assert failed.tolist() == [[False, True, False], [False, False, True]]


def test_widths_are_positive_and_one_wider_than_the_window_fails():
    wavelength = _wave().to_value(u.cm)
    span = np.ptp(wavelength)
    middle = wavelength[N_WAVE // 2]
    params = np.array([[[10.0, middle, -0.2 * span, 0.0], [10.0, middle, 2 * span, 0.0]]])
    spectra = np.arange(2 * N_WAVE, dtype=float).reshape(1, 2, N_WAVE)
    failed = _unmeasurable(params, spectra, wavelength, 1)
    assert params[0, 0, 2] == pytest.approx(0.2 * span)
    assert failed.tolist() == [[False, True]]


@pytest.mark.parametrize("dtype", [float, int])
def test_a_centre_past_the_outer_edge_of_a_fully_kept_window_fails(dtype):
    """
    Any component's centre more than half a pixel beyond the window fails.

    Half a pixel past the end pixel's centre is that pixel's outer edge. The
    spectra keep every pixel, and are floats or, as photon counts, integers.
    Each row puts the primary or the secondary centre 0.4 or 0.6 pixels
    beyond either end, with the other in the middle.
    """
    wavelength = _wave().to_value(u.cm)
    step = STEP.to_value(u.cm)
    middle = wavelength[N_WAVE // 2]
    offsets = [wavelength[0] - 0.4 * step, wavelength[0] - 0.6 * step,
               wavelength[-1] + 0.4 * step, wavelength[-1] + 0.6 * step]
    rows = ([[10.0, centre, step, 3.0, middle, step, 0.0] for centre in offsets]
            + [[10.0, middle, step, 3.0, centre, step, 0.0] for centre in offsets])
    params = np.array([rows])
    spectra = np.tile(np.arange(N_WAVE).astype(dtype), (1, len(rows), 1))
    assert _unmeasurable(params, spectra, wavelength, 2).tolist() == [
        [False, True, False, True] * 2]


@pytest.mark.parametrize("backend", [None, "mpfit"])
def test_a_line_centred_beyond_the_window_is_a_failed_fit(backend):
    """
    A line centred 1.5 pixels past the last pixel is fitted there, and fails.

    Its wing in the window is enough for a noiseless fit to find the centre,
    but the centre lies where there is no data.
    """
    edge = _wave()[-1] + 0.5 * STEP
    centre = _wave()[-1] + 1.5 * STEP
    profile = _gaussian(1000.0, centre, 2 * STEP) + 10.0
    config = None if backend is None else FitConfig(backend=backend)
    data, units, failed = fit_cube_gauss(_cube(profile), n_jobs=1, fit_config=config,
                                         return_failed=True)
    assert np.all(data[..., 1] * units[1] > edge)
    assert failed.all()


def test_a_component_outside_the_window_is_refused():
    """Otherwise it comes back at its guess with no spread, like a perfect measurement."""
    profile = _gaussian(1000.0, REST, 0.03 * u.Angstrom) + 10.0
    config = FitConfig(components=[FitComponent(159.119 * u.Angstrom), FitComponent(BLEND)])
    with pytest.raises(ValueError, match=r"fitting.components\[0\] is at 159.119 Angstrom, "
                                         r"outside the observed window"):
        fit_cube_gauss(_cube(profile), n_jobs=1, fit_config=config)
