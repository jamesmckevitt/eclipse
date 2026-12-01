"""The blend starts `model` and `data`, which place the components by least squares.

The noisy cases follow the comparison of starts in issue #185, with peaks of
300 DN on a background of 3 DN, each pixel weighted by its noise.
"""
import astropy.constants as const
import astropy.units as u
import numpy as np
import pytest
import yaml
from astropy.wcs import WCS
from ndcube import NDCube
from scipy.optimize import lsq_linear

from eclipse.fitting import FitComponent, FitConfig, _guess_multi_params, fit_cube_gauss
from eclipse.results_file import load_results, save_results
from eclipse.utils import _fwhm_to_sigma, pixel_mean_gaussians

C_KM_S = const.c.to_value(u.km / u.s)
STEP = 0.0169e-8
SIGMA = 0.03e-8
STRONG, FAINT = 195.119e-8, 195.179e-8
# A free component 2 sigma from the strong line, where there is no line.
ABSENT = (STRONG, STRONG + 2 * SIGMA)
# Four lines 5 pixels apart, each 2 pixels wide (sigma), in a window of 31 pixels.
CROWD = tuple(STRONG + k * 5 * STEP for k in range(-1, 3))


def _wave(n, centre):
    return centre + (np.arange(n) - (n - 1) / 2) * STEP


def _spectrum(wave, lines, background):
    """`background` plus a Gaussian for each `(peak, rest, velocity in km/s, sigma)` in `lines`."""
    total = np.full(wave.size, float(background))
    for peak, rest, velocity, sigma in lines:
        total += peak * np.exp(-0.5 * ((wave - rest * (1 + velocity / C_KM_S)) / sigma) ** 2)
    return total


def _fit(wave, spectra, config, **kwargs):
    """Fits of `spectra`, shaped (n, len(wave)), and which failed."""
    wcs = WCS(naxis=3)
    wcs.wcs.ctype = ["WAVE", "HPLN-TAN", "HPLT-TAN"]
    wcs.wcs.cunit = ["cm", "arcsec", "arcsec"]
    wcs.wcs.cdelt = [STEP, 0.4, 0.16]
    wcs.wcs.crpix = [1.0, 1.0, 1.0]
    wcs.wcs.crval = [wave[0], 0.0, 0.0]
    cube = NDCube(np.asarray(spectra)[np.newaxis], wcs=wcs, unit=u.DN / u.pix)
    data, _, failed = fit_cube_gauss(cube, n_jobs=1, fit_config=config, return_failed=True,
                                     **kwargs)
    return data[0], failed[0]


def _velocity(centre, rest):
    return (centre / rest - 1) * C_KM_S


def _config(rests, start, **settings):
    return FitConfig(components=[FitComponent(rest * u.cm) for rest in rests], start=start,
                     **settings)


def _noisy(wave, lines_at, n, seed, speed):
    """`n` noisy spectra, their noise and true velocities, uniform within +/- `speed` km/s."""
    rng = np.random.default_rng(seed)
    velocities = rng.uniform(-speed, speed, n)
    clean = np.array([_spectrum(wave, lines_at(v), 3.0) for v in velocities])
    return rng.poisson(clean).astype(float), np.sqrt(clean + 9.0), velocities


@pytest.mark.parametrize("start", ["model", "data"])
def test_a_run_file_takes_the_start_and_a_results_file_keeps_it(start, tmp_path):
    from eclipse.main import _parse_fitting_config

    text = f"""
fitting:
  start: {start}
  components:
    - wavelength: 195.119 angstrom
    - wavelength: 195.179 angstrom
"""
    config = _parse_fitting_config(yaml.safe_load(text))
    assert config.start == start
    save_results(tmp_path / "run.h5", {"config_objects": {"fit": config}})
    assert load_results(tmp_path / "run.h5")["config_objects"]["fit"].start == start


@pytest.mark.parametrize("start", ["model", "data"])
def test_a_start_for_one_gaussian_is_refused(start):
    with pytest.raises(ValueError, match="only applied to multi-component fits"):
        FitConfig(start=start)


@pytest.mark.parametrize("backend", ["scipy", "mpfit"])
def test_a_model_start_fits_a_strong_line_with_no_neighbour_where_it_is(backend):
    """
    With a free component 2 sigma away and no line there, the search starts
    the two either side of the line, and both backends end with the line in
    the second component. The model start puts the primary on the line.
    """
    wave = _wave(41, STRONG)
    spectrum = _spectrum(wave, [(300.0, STRONG, 12.0, SIGMA)], 3.0)
    for start in ("search", "model"):
        params, failed = _fit(wave, [spectrum], _config(ABSENT, start, backend=backend))
        assert not failed[0]
        velocity = _velocity(params[0, 1], STRONG)
        if start == "search":
            assert abs(velocity - 12.0) > 10.0
        else:
            assert velocity == pytest.approx(12.0, abs=0.01)
            assert params[0, 0] * params[0, 2] == pytest.approx(300.0 * SIGMA, rel=1e-4)


@pytest.mark.parametrize("backend", ["scipy", "mpfit"])
def test_a_data_start_fits_a_crowded_window_of_equal_lines(backend):
    """The search and model starts put components on the wrong lines; the data start does not."""
    wave = _wave(31, STRONG + 2.5 * STEP)
    spectrum = _spectrum(wave, [(300.0, rest, 15.0, 2 * STEP) for rest in CROWD], 3.0)
    params, failed = _fit(wave, [spectrum], _config(CROWD, "data", backend=backend))
    assert not failed[0]
    for i, rest in enumerate(CROWD):
        assert _velocity(params[0, 3 * i + 1], rest) == pytest.approx(15.0, abs=0.01)
        assert params[0, 3 * i] == pytest.approx(300.0, rel=1e-4)
    for start in ("search", "model"):
        params, _ = _fit(wave, [spectrum], _config(CROWD, start, backend=backend))
        assert not all(abs(_velocity(params[0, 3 * i + 1], rest) - 15.0) < 0.01
                       for i, rest in enumerate(CROWD))


@pytest.mark.parametrize("backend", ["scipy", "mpfit"])
def test_a_data_start_fits_a_crowded_window_with_a_faint_primary(backend):
    """A primary a tenth as bright as the other three lines is found where it is."""
    wave = _wave(31, STRONG + 2.5 * STEP)
    peaks = (30.0, 300.0, 300.0, 300.0)
    spectrum = _spectrum(wave, [(peak, rest, 15.0, 2 * STEP) for peak, rest in zip(peaks, CROWD)],
                         3.0)
    params, failed = _fit(wave, [spectrum], _config(CROWD, "data", backend=backend))
    assert not failed[0]
    assert _velocity(params[0, 1], CROWD[0]) == pytest.approx(15.0, abs=0.01)
    assert params[0, 0:12:3] == pytest.approx(np.array(peaks), rel=1e-4)


def test_a_component_the_fit_gives_no_light_starts_at_a_fraction_of_the_peak():
    """
    For a strong line with a free component 2 sigma away and no line there,
    the linear fit of the data start gives the primary no light in some
    noisy spectra, with the line in the other component. From zero
    amplitude the fit could not move the primary's centre or width, and at
    the whole peak it would add to light already fitted. It starts at the
    share of the peak the search gives a component not known to be bright.
    """
    rng = np.random.default_rng(185)
    wave = _wave(41, STRONG)
    at_fraction = 0
    for velocity in rng.uniform(-20.0, 20.0, 100):
        spectrum = rng.poisson(_spectrum(wave, [(300.0, STRONG, velocity, SIGMA)], 3.0))
        data = _guess_multi_params(wave, spectrum.astype(float), _config(ABSENT, "data"))
        search = _guess_multi_params(wave, spectrum.astype(float), _config(ABSENT, "search"))
        assert np.all(data[0:6:3] > 0)
        at_fraction += data[0] == search[3]
    assert at_fraction > 0


def test_a_model_start_puts_the_primary_on_the_strongest_line():
    """
    The model start keeps the primary brightest, so it is for a blend whose
    primary is the strongest line. With 195.179 as the primary and 195.119
    three times brighter, it starts the primary on 195.119, one line spacing
    (92 km/s) to the blue. The data start puts it on its own line.
    """
    wave = _wave(41, 195.14e-8)
    spectrum = _spectrum(wave, [(300.0, STRONG, 10.0, SIGMA), (100.0, FAINT, 10.0, SIGMA)], 3.0)
    spacing = _velocity(STRONG, FAINT)
    half_pixel = _velocity(FAINT + STEP / 2, FAINT)
    for primary, start, velocity in ((0, "model", 10.0), (1, "model", 10.0 + spacing),
                                     (1, "data", 10.0)):
        config = FitConfig(components=[FitComponent(STRONG * u.cm), FitComponent(FAINT * u.cm)],
                           primary_component=primary, start=start)
        guess = _guess_multi_params(wave, spectrum, config)
        found = _velocity(guess[3 * primary + 1], (STRONG, FAINT)[primary])
        assert found == pytest.approx(velocity, abs=half_pixel)


def test_over_noisy_spectra_a_model_start_keeps_a_strong_line_whole():
    """
    A line of peak 300 DN within 20 km/s, with a free component 2 sigma
    away and no line there. In the comparison for issue #185, over 400
    spectra, 17% of fits from this start were more than 10 km/s off and the
    median intensity was 0.8% low, against 52% and 62% low from the search.
    The limits allow for the noise of 200 spectra.
    """
    wave = _wave(41, STRONG)
    spectra, noise, velocities = _noisy(wave, lambda v: [(300.0, STRONG, v, SIGMA)], 200,
                                        185, 20.0)
    for start in ("search", "model"):
        params, failed = _fit(wave, spectra, _config(ABSENT, start), uncertainty=noise[None])
        off = np.abs(_velocity(params[:, 1], STRONG) - velocities)[~failed] > 10.0
        intensity = np.median(params[~failed, 0] * params[~failed, 2]) / (300.0 * SIGMA)
        if start == "search":
            assert np.mean(off) > 0.4 and intensity < 0.8
        else:
            assert np.mean(off) < 0.25 and intensity == pytest.approx(1.0, abs=0.02)


def test_over_noisy_spectra_a_data_start_fits_a_crowded_window():
    """
    Four equal free lines within 30 km/s. In the comparison for issue #185,
    all 400 fits from this start succeeded, and 74% of them were within
    10 km/s, against 182 and 15% from the search. The limits allow for the
    noise of 200 spectra.
    """
    wave = _wave(31, STRONG + 2.5 * STEP)
    spectra, noise, velocities = _noisy(
        wave, lambda v: [(300.0, rest, v, 2 * STEP) for rest in CROWD], 200, 185, 30.0)
    params, failed = _fit(wave, spectra, _config(CROWD, "data"), uncertainty=noise[None])
    near = (np.abs(_velocity(params[:, 1], CROWD[0]) - velocities) < 10.0) & ~failed
    assert np.count_nonzero(~failed) >= 196
    assert np.mean(near) > 2 / 3


@pytest.mark.parametrize("backend", ["scipy", "mpfit"])
def test_a_photon_fit_from_a_data_start_starts_its_background_inside_its_bound(backend):
    """
    In the expected counts on a background of 1, the start's linear fit with
    a free background puts it below zero, outside the bound of a Poisson fit.
    The photon start keeps it at zero or above, and the fit finds the lines.
    """
    tied = FitConfig(components=[FitComponent(CROWD[0] * u.cm)] + [
        FitComponent(rest * u.cm, tie_center=0, tie_width=0) for rest in CROWD[1:]],
        start="data", backend=backend)
    wave = _wave(31, STRONG + 2.5 * STEP)
    peaks = (300.0, 180.0, 240.0, 120.0)
    counts = _spectrum(wave, [(peak, rest, 15.0, 2 * STEP) for peak, rest in zip(peaks, CROWD)],
                       1.0)
    assert _guess_multi_params(wave, counts, tied)[-1] < 0
    assert _guess_multi_params(wave, counts, tied, poisson=True)[-1] >= 0
    params, failed = _fit(wave, [counts], tied, poisson=True)
    assert not failed[0]
    assert _velocity(params[0, 1], CROWD[0]) == pytest.approx(15.0, abs=0.01)
    assert params[0, 0:12:3] == pytest.approx(np.array(peaks), rel=1e-4)


@pytest.mark.parametrize("start", ["model", "data"])
def test_limits_that_do_not_bind_give_the_same_start_as_none(start):
    """The limits only remove trial places and widths, so where they do not bind nothing moves."""
    rng = np.random.default_rng(250)
    wave = _wave(41, 195.14e-8)
    limits = dict(velocity_limits=(-200 * u.km / u.s, 200 * u.km / u.s),
                  width_limits=(0.001 * u.AA, 1.0 * u.AA))
    free = _config((STRONG, FAINT), start)
    limited = FitConfig(components=[FitComponent(rest * u.cm, **limits)
                                    for rest in (STRONG, FAINT)], start=start)
    for velocity in rng.uniform(-60.0, 60.0, 30):
        spectrum = rng.poisson(_spectrum(wave, [(300.0, STRONG, velocity, SIGMA),
                                                (90.0, FAINT, velocity, SIGMA)], 3.0))
        assert np.array_equal(_guess_multi_params(wave, spectrum.astype(float), limited),
                              _guess_multi_params(wave, spectrum.astype(float), free))


@pytest.mark.parametrize("start", ["model", "data"])
@pytest.mark.parametrize("limits", [
    dict(velocity_limits=(-61.5 * u.km / u.s, 61.5 * u.km / u.s),
         width_limits=(0.0191 * u.AA, 0.0510 * u.AA)),
    # Under half a pixel wide, so no trial place lies within them.
    dict(velocity_limits=(10 * u.km / u.s, 20 * u.km / u.s),
         width_limits=(0.05 * u.AA, 0.06 * u.AA)),
])
def test_a_start_stays_within_limits_that_bind(start, limits):
    config = FitConfig(components=[FitComponent(STRONG * u.cm, **limits),
                                   FitComponent(FAINT * u.cm, tie_center=0, tie_width=0)],
                       start=start)
    low, high = (v.to_value(u.km / u.s) for v in limits["velocity_limits"])
    narrow, wide = (w.to_value(u.cm) for w in limits["width_limits"])
    wave = _wave(41, 195.14e-8)
    for velocity in (-80.0, 15.0, 80.0):
        spectrum = _spectrum(wave, [(100.0, STRONG, velocity, SIGMA),
                                    (30.0, FAINT, velocity, SIGMA)], 5.0)
        guess = _guess_multi_params(wave, spectrum, config)
        assert low - 1e-9 <= _velocity(guess[1], STRONG) <= high + 1e-9
        assert narrow * (1 - 1e-12) <= guess[2] <= wide * (1 + 1e-12)


@pytest.mark.parametrize("start", ["model", "data"])
def test_width_limits_leave_the_whole_pixel_widths_within_them(start):
    """
    A line of sigma 0.03 Angstrom starts at a FWHM of 4 pixels. With width
    limits from 0.032 Angstrom it starts at 5 pixels, the trial width within
    them, rather than at the limit.
    """
    wave = _wave(41, STRONG)
    spectrum = _spectrum(wave, [(300.0, STRONG, 0.0, SIGMA)], 3.0)
    for limits, fwhm in ((None, 4), ((0.032 * u.AA, 0.06 * u.AA), 5)):
        config = FitConfig(components=[FitComponent(STRONG * u.cm, width_limits=limits),
                                       FitComponent(FAINT * u.cm, tie_center=0, tie_width=0)],
                           start=start)
        assert _guess_multi_params(wave, spectrum, config)[2] == pytest.approx(
            _fwhm_to_sigma(fwhm * STEP), rel=1e-12)


@pytest.mark.parametrize("start", ["model", "data"])
def test_width_limits_that_remove_every_trial_width_give_the_width_that_is_fitted(start):
    """
    No whole-pixel width of the line lies within limits from 0.05 Angstrom,
    so the start takes the limit, and the place, amplitudes and background
    are fitted at that width.
    """
    wave = _wave(41, 195.14e-8)
    spectrum = _spectrum(wave, [(300.0, STRONG, 15.0, SIGMA), (45.0, FAINT, 15.0, SIGMA)], 3.0)
    config = FitConfig(components=[
        FitComponent(STRONG * u.cm, width_limits=(0.05 * u.AA, 0.06 * u.AA)),
        FitComponent(FAINT * u.cm, tie_width=0)], start=start)
    guess = _guess_multi_params(wave, spectrum, config)
    assert guess[2] == pytest.approx(0.05e-8, rel=1e-12)
    lines = [np.exp(-0.5 * ((wave - guess[3 * i + 1]) / guess[2]) ** 2) for i in range(2)]
    if start == "model":
        lines = [lines[0] + 0.15 * lines[1]]
    lower = np.append(np.zeros(len(lines)), -np.inf)
    fitted = lsq_linear(np.column_stack(lines + [np.ones(wave.size)]), spectrum,
                        bounds=(lower, np.inf), method="bvls").x
    amplitudes = fitted[0] * np.array([1.0, 0.15]) if start == "model" else fitted[:2]
    # A component given no light starts at the search's share of the peak.
    searched = _guess_multi_params(wave, spectrum, FitConfig(components=config.components))
    amplitudes = np.where(amplitudes > 0, amplitudes, searched[3])
    assert guess[[0, 3, 6]] == pytest.approx(np.append(amplitudes, fitted[-1]), rel=1e-6)


@pytest.mark.parametrize("start", ["model", "data"])
def test_with_pixel_means_the_start_finds_lines_narrower_than_a_pixel_exactly(start):
    """
    Lines of FWHM 2 pixels averaged over each pixel, placed at a trial place
    and width. With the pixel width, the start's profiles are the fitted
    model's and the start is the truth. Without it, it is not.
    """
    wave = _wave(41, 195.14e-8)
    centre = wave[18]
    width = _fwhm_to_sigma(2 * STEP)
    truth = [300.0, centre, width, 45.0, FAINT * centre / STRONG, width, 3.0]
    spectrum = pixel_mean_gaussians(wave, *truth, n_components=2, pixel=STEP)
    config = _config((STRONG, FAINT), start)
    assert _guess_multi_params(wave, spectrum, config, pixel=STEP) == pytest.approx(
        np.array(truth), rel=1e-6)
    assert not np.allclose(_guess_multi_params(wave, spectrum, config), truth, rtol=1e-3)


def test_only_the_data_start_weights_each_pixel_by_its_uncertainty():
    """
    A line twice as bright as the blend's, 13 pixels to its blue, draws an
    unweighted start onto it. With an uncertainty of 1e6 DN in its pixels,
    the data start stays within a pixel of the blend. The model start is
    unweighted, so the uncertainty does not change it.
    """
    wave = _wave(41, 195.14e-8)
    spectrum = _spectrum(wave, [(300.0, STRONG, 0.0, SIGMA), (45.0, FAINT, 0.0, SIGMA)], 3.0)
    noise = np.sqrt(spectrum + 9.0)
    spectrum += 600.0 * np.exp(-0.5 * ((wave - wave[6]) / SIGMA) ** 2)
    noise[1:12] = 1e6
    data = _config((STRONG, FAINT), "data")
    pixel = _velocity(STRONG + STEP, STRONG)
    weighted = _guess_multi_params(wave, spectrum, data, uncertainty=noise)
    unweighted = _guess_multi_params(wave, spectrum, data)
    assert abs(_velocity(weighted[1], STRONG)) < pixel
    assert abs(_velocity(unweighted[1], STRONG)) > 10 * pixel
    model = _config((STRONG, FAINT), "model")
    assert np.array_equal(_guess_multi_params(wave, spectrum, model, uncertainty=noise),
                          _guess_multi_params(wave, spectrum, model))


@pytest.mark.parametrize("backend", ["scipy", "mpfit"])
def test_a_fit_gives_the_start_its_pixel_width_and_uncertainty(backend, monkeypatch):
    from eclipse import fitting

    seen = []
    real = fitting._guess_multi_params

    def recording(*args):
        seen.append(args)
        return real(*args)

    monkeypatch.setattr(fitting, "_guess_multi_params", recording)
    wave = _wave(41, 195.14e-8)
    spectrum = _spectrum(wave, [(300.0, STRONG, 0.0, SIGMA), (45.0, FAINT, 0.0, SIGMA)], 3.0)
    noise = np.sqrt(spectrum + 9.0)
    _fit(wave, [spectrum], _config((STRONG, FAINT), "data", backend=backend), pixel_mean=True,
         uncertainty=noise[None])
    (*_, pixel, uncertainty), = seen
    assert pixel == pytest.approx(STEP, rel=1e-9)
    assert np.array_equal(uncertainty, noise)


@pytest.mark.parametrize("start", ["model", "data"])
def test_a_decreasing_wavelength_axis_starts_as_an_increasing_one(start):
    wave = _wave(41, 195.14e-8)
    spectrum = _spectrum(wave, [(300.0, STRONG, 25.0, SIGMA), (90.0, FAINT, 25.0, SIGMA)], 3.0)
    noise = np.linspace(10.0, 30.0, wave.size)
    config = _config((STRONG, FAINT), start)
    assert _guess_multi_params(wave[::-1], spectrum[::-1], config,
                               uncertainty=noise[::-1]) == pytest.approx(
        _guess_multi_params(wave, spectrum, config, uncertainty=noise), rel=1e-12)


# A noisy blend of Fe XII 195.119, 195.179 and a line at 195.06 Angstrom,
# peaks 120, 40 and 25 counts at 25 km/s, sigma 0.028 Angstrom.
COUNTS = [3, 2, 3, 4, 7, 5, 5, 9, 5, 2, 3, 6, 2, 9, 17, 21, 41, 64, 103, 117, 126, 120, 88, 55,
          37, 31, 9, 4, 1, 6, 5, 3, 9, 8, 7, 2, 1, 3, 7, 2, 3]
EISPAC = dict(velocity_limits=(-61.5 * u.km / u.s, 61.5 * u.km / u.s),
              width_limits=(0.0191 * u.AA, 0.0510 * u.AA))
FREE = [FitComponent(195.119 * u.AA), FitComponent(195.179 * u.AA)]
LIMITED = [FitComponent(195.119 * u.AA, **EISPAC),
           FitComponent(195.179 * u.AA, tie_center=0, tie_width=0)]
SEARCHED = [125.0, 1.951062e-06, 3.588384606216116e-10, 18.75, 1.951661960639405e-06,
            3.588384606216116e-10]


@pytest.mark.parametrize("config, poisson, start", [
    (FitConfig(components=FREE), False, SEARCHED + [1.0]),
    (FitConfig(components=FREE), True, SEARCHED + [4.9687817473798495]),
    (FitConfig(components=LIMITED), False, SEARCHED + [1.0]),
    (FitConfig(components=LIMITED, start="rest"), False,
     [125.0, 1.95119e-06, 3.588384606216116e-10, 18.75, 1.9517900000000002e-06,
      3.588384606216116e-10, 1.0]),
    (FitConfig(components=FREE + [FitComponent(195.06 * u.AA)]), False,
     [125.0, 1.9516512196247305e-06, 3.588384606216116e-10, 18.75, 1.9522513614519103e-06,
      3.588384606216116e-10, 18.75, 1.9510610801613374e-06, 3.588384606216116e-10, 1.0]),
])
def test_the_search_and_rest_starts_are_unchanged(config, poisson, start):
    """The starts are those from before the model and data starts were added."""
    wave = _wave(41, 195.14e-8)
    assert np.array_equal(_guess_multi_params(wave, np.array(COUNTS, dtype=float), config,
                                              poisson), start)
