"""Gaussian fits are not thrown by the last bits of a spectrum or its wavelengths.

The spectra are from the Cheung et al. (2019) flare at snapshot 300000, on
SW's pixels with the 0.2 and 0.4 arcsec slits. Fitted in cgs units, a factor
of 1 + 1e-14 moved their velocities by 0.51 and 0.24 km/s. Each spectral axis
is (CRVAL, CRPIX, CDELT) in m.
"""
import astropy.units as u
import numpy as np
import pytest
from astropy.wcs import WCS
from ndcube import NDCube

from eclipse.fitting import (FitComponent, FitConfig, _build_scipy_multi, _line_profile,
                             _line_profile_jacobian, fit_cube_gauss)
from eclipse.utils import gaussian, pixel_mean_gaussians

C_KM_S = 299792.458
REST = 192.028 * u.AA

SPECTRA = [
    # 0.2 arcsec slit, pixel (297, 514)
    (1.9202966353927e-08, 39.0, 1.6899999999979e-12, [
        3.583178140057851e-51, 7.737633572297449e-47, 5.336450665625188e-43,
        2.1575016960136574e-39, 1.5172571043667713e-35, 2.0218821755752807e-32,
        7.366668631589168e-29, 1.6044658804735687e-25, 9.5489835282674e-23,
        1.3774688583132337e-19, 9.614365059124807e-17, 3.198584305718956e-14,
        1.6332947475903943e-11, 3.894249763557787e-09, 7.327303434099392e-07,
        0.00013294660013504257, 0.010917401564652445, 1.0308819515416248, 62.98121063648963,
        2128.3839188476354, 74836.9153776156, 1575963.1222218766, 22982814.64762704,
        273966492.9317199, 2086980002.8091052, 12032628973.63068, 50146428150.62907,
        148085034760.97086, 349887944903.18713, 643534067214.1691, 989722296407.7676,
        1317341490034.1882, 1478099887288.3638, 1424863419711.3186, 1247613981738.7373,
        1291974065798.1865, 1994176369916.9673, 3492013960258.5713, 5121220299671.771,
        5867889263947.647, 5040972425239.574, 3260054609907.8486, 1482607809420.9453,
        508860032935.9503, 119536985797.51602, 18984064151.69966, 2289457480.792698,
        169086582.68470722, 9450994.602508474, 372843.8383033238, 8246.201027233838,
        180.49937718391107, 2.211052659812231, 0.014549215985212383, 0.00013900500255347603,
        5.217493075006575e-07, 1.582248234891881e-09, 4.982604319777867e-12,
        6.183923142840487e-15, 1.1164837822776878e-17, 1.1475152708847843e-20,
        5.379788263994673e-24, 6.1940701153155194e-27, 2.1974975802712585e-30,
        3.74203383193548e-34, 2.492601562625743e-37, 2.76165354507639e-41,
        3.4815065319474157e-45, 5.381905847153491e-49, 1.7804218844326174e-53,
        1.8670645949882257e-57, 5.592900838718907e-62, 5.570582855323634e-67,
        3.789519482378303e-71, 2.8391596484263145e-76, 9.001555318053616e-82,
        3.7770675634687556e-86,
    ]),
    # 0.4 arcsec slit, pixel (303, 251)
    (1.9202966353927e-08, 40.0, 1.6899999999979e-12, [
        0.0, 1.092508039403476e-72, 1.6486152050616353e-67, 6.929476739376016e-63,
        1.1132460363803905e-58, 4.97256069123581e-54, 2.741631799639074e-50,
        5.420598931593754e-46, 7.030113102801141e-42, 1.4967505792806342e-38,
        1.2679888450193432e-34, 4.662962783046214e-31, 5.482203419253121e-28,
        1.4413516399794128e-24, 1.4726511535539123e-21, 9.95105546197952e-19,
        8.321549127542352e-16, 2.419706697277292e-13, 1.0074580632398625e-10,
        2.985000057710421e-08, 3.828769996268289e-06, 0.0007690220118217678,
        0.08584712611723744, 5.693534310607942, 389.3112387908835, 14462.114463406471,
        401588.7022425375, 8453404.007849278, 105767560.02131855, 1085203730.8484876,
        7413460977.3763685, 34418531759.07742, 125029552434.96332, 314128016809.615,
        611326092627.7535, 1018619569126.022, 1662058069990.1062, 2927219537334.6943,
        4802784399678.27, 6304276402837.511, 6233736037806.9795, 4495579117778.107,
        2382930583674.5566, 873883983590.0072, 249593372514.61316, 49908435616.00487,
        7093584813.105293, 811065029.6197948, 59856465.72239092, 3522488.8662958154,
        153508.56381022726, 3973.07860997145, 102.76977544201404, 1.5796801002421526,
        0.013672157140017292, 0.00016399125355218554, 8.324129425485262e-07,
        3.3150168050664227e-09, 1.3477618230440337e-11, 2.1740177073685607e-14,
        4.6327082631231616e-17, 5.483894228514931e-20, 2.759366417618512e-23,
        3.186128531609209e-26, 1.0803024725543537e-29, 1.684040656356318e-33,
        1.0382982595734958e-36, 1.0184121723955359e-40, 1.1560496472426592e-44,
        1.5849346094359445e-48, 4.569126601658978e-53, 4.337452436855921e-57,
        1.1315365780354052e-61, 9.731649527449038e-67, 5.958360124156753e-71,
        3.7845577411752646e-76, 9.830431899593043e-82, 3.4756270359240034e-86, 0.0,
    ]),
]


def _cube(crval, crpix, cdelt, spectrum):
    wcs = WCS(naxis=3)
    wcs.wcs.ctype = ["WAVE", "HPLN-TAN", "HPLT-TAN"]
    wcs.wcs.cunit = ["m", "deg", "deg"]
    wcs.wcs.crval = [crval, 0.0, 0.0]
    wcs.wcs.crpix = [crpix, 1.0, 1.0]
    wcs.wcs.cdelt = [cdelt, 1e-4, 4e-5]
    return NDCube(np.array(spectrum)[np.newaxis, np.newaxis, :], wcs=wcs,
                  unit=u.erg / (u.s * u.sr * u.cm**3), meta={"rest_wav": REST})


@pytest.mark.parametrize("backend", ["scipy", "mpfit"])
@pytest.mark.parametrize("crval, crpix, cdelt, spectrum", SPECTRA, ids=["0.2 arcsec", "0.4 arcsec"])
def test_a_change_in_the_last_bits_of_a_spectrum_does_not_move_its_fitted_velocity(
        crval, crpix, cdelt, spectrum, backend):
    cube = _cube(crval, crpix, cdelt, spectrum)
    fit_config = FitConfig(backend=backend)
    centres = []
    for factor in (1.0, 1.0 + 1e-14):
        data, _, failed = fit_cube_gauss(cube * factor if factor != 1.0 else cube, n_jobs=1,
                                         fit_config=fit_config, return_failed=True,
                                         pixel_mean=True)
        assert not failed.any()
        centres.append(data[0, 0, 1])
    moved = C_KM_S * abs(centres[1] - centres[0]) / REST.to_value(u.cm)
    assert moved < 1e-3


# 0.2 arcsec slit, pixel (172, 104): a faint pixel with two peaks and no
# background.
TWO_PEAKS = [
    3.5240412553738085e-133, 5.502352898629078e-125, 1.7920164997490668e-117,
    2.7495150475142544e-111, 7.821591391455607e-104, 9.342943137459042e-98,
    2.899795986250206e-91, 1.4508867035151007e-84, 1.6498147640168586e-79,
    4.137467372739445e-73, 3.428390753824021e-67, 1.6895240588907881e-62, 8.01643430904731e-57,
    9.743558083837522e-52, 2.389080960437267e-47, 2.1253521618657855e-42,
    2.7067429429993584e-38, 4.730001688472618e-34, 7.82413387924685e-30,
    1.6746262325256696e-26, 1.3389216153736704e-22, 4.115424841998828e-19,
    3.4849691069227273e-16, 5.585582730900622e-13, 3.283301633362455e-10,
    1.0847367759233913e-07, 3.5891683693670606e-05, 0.004475459133655001, 0.5251201404470377,
    37.95214466091547, 1296.2909509518327, 41901.73578871536, 724653.4778835078,
    7774584.330015497, 60348456.57722908, 280493259.168303, 893163246.4315746,
    1903551940.609458, 2784654208.211096, 2987439765.4726534, 2489311788.1182046,
    1793723365.544159, 1255226834.1286108, 1049168322.1253409, 1062810246.1545924,
    1179228736.2898161, 1340990239.1421428, 1631526412.5793128, 2139568300.4185774,
    2721745197.043469, 2964359814.423864, 2447854751.9031477, 1462912862.717746,
    574967455.2539195, 161496515.19139853, 29168197.153725013, 3306751.9254502174,
    282338.82041753764, 13563.522440180242, 474.3624978254738, 11.503168678061986,
    0.1417351560848015, 0.001790465864371321, 1.1718092905457904e-05, 3.739615888997578e-08,
    1.9239655549260357e-10, 3.226886316055133e-13, 3.8519118814609063e-16,
    5.592329204825781e-19, 2.246995395100998e-22, 1.382315333872998e-25,
    3.8825464095688717e-29, 3.5968285368426405e-33, 1.0779340204226946e-36,
    6.004774802569748e-41, 1.2708050566899307e-45, 1.7546051304490277e-49,
]


@pytest.mark.parametrize("backend", ["scipy", "mpfit"])
def test_a_spectrum_with_no_background_is_fitted_the_same_after_a_change_in_its_last_bits(
        backend):
    """
    The background of a noise-free spectrum is near zero, and a derivative found by stepping
    it by a fraction of its value is lost in the rounding. A fit using that derivative stops
    short of the best fit, and for this spectrum a factor of 1 + 1e-14 then moves the
    velocity by 134 km/s.
    """
    cube = _cube(*SPECTRA[0][:3], TWO_PEAKS)
    centres = []
    for factor in (1.0, 1.0 + 1e-14, 1.0 - 1e-14):
        data, _, failed = fit_cube_gauss(cube * factor if factor != 1.0 else cube, n_jobs=1,
                                         fit_config=FitConfig(backend=backend),
                                         return_failed=True, pixel_mean=True)
        assert not failed.any()
        centres.append(data[0, 0, 1])
    moved = C_KM_S * np.ptp(centres) / REST.to_value(u.cm)
    assert moved < 1e-3


def _central_differences(model, x, params, step=1e-6):
    """Derivatives of `model(x, *params)` by each parameter, from central differences."""
    columns = []
    for index in range(len(params)):
        up, down = list(params), list(params)
        up[index] += step
        down[index] -= step
        columns.append((model(x, *up) - model(x, *down)) / (2 * step))
    return np.stack(columns, axis=1)


@pytest.mark.parametrize("pixel", [None, 1.0], ids=["centres", "pixel mean"])
def test_the_derivatives_of_a_line_profile_match_its_differences(pixel):
    x = np.arange(1.0, 31.0)
    params = [0.8, 14.3, 1.7, 0.05]
    expected = _central_differences(lambda x, *p: _line_profile(x, *p, pixel=pixel), x, params)
    assert np.allclose(_line_profile_jacobian(x, *params, pixel=pixel), expected,
                       rtol=1e-6, atol=1e-9)


def test_the_derivatives_of_a_blend_follow_its_ties_and_ratios():
    """The second line is tied to the first and held fainter than it, and the third is
    held fainter than the second, so its amplitude is a ratio of a ratio."""
    fit_config = FitConfig(components=[
        FitComponent(195.119 * u.AA, amplitude_greater_than=1),
        FitComponent(195.179 * u.AA, tie_center=0, tie_width=0, amplitude_greater_than=2),
        FitComponent(195.25 * u.AA),
    ])
    model, *_, jacobian = _build_scipy_multi(fit_config, pixel_angstrom=0.0169)
    x = 195.0 + 0.0169 * np.arange(30)
    # Amplitude, centre and width of the first line, the second's ratio, the
    # third's ratio, centre and width, and the background.
    params = [1000.0, 195.13, 0.03, 0.6, 0.4, 195.26, 0.025, 5.0]
    expected = _central_differences(model, x, params)
    assert np.allclose(jacobian(x, *params), expected, rtol=1e-5,
                       atol=1e-7 * np.abs(expected).max())


# Ca XIV 193.874 in a uniform-intensity run: 31 pixels centred on the line,
# whose middle pixel is 2.5e-12 pixels from the window's midpoint.
CA14_AXIS = (1.9387400000000005e-08, 16.0, 1.6900000000000005e-12)


@pytest.mark.parametrize("backend", ["scipy", "mpfit"])
@pytest.mark.parametrize("model", ["centres", "pixel mean", "poisson"])
def test_a_line_brightest_in_the_middle_pixel_is_fitted_where_it_is(backend, model):
    """The fit starts at the brightest pixel, the middle one, and finds the line 0.3 pixels
    from it, for the Gaussian at the pixels' centres, its mean over each pixel, and a
    Poisson fit of counts."""
    wavelength = _cube(*CA14_AXIS, np.zeros(31)).axis_world_coords_values(2)[0].to_value(u.cm)
    pixel = CA14_AXIS[2] * 100
    centre = wavelength[15] + 0.3 * pixel
    line = (120.0, centre, 0.03e-8, 5.0)
    spectrum = (pixel_mean_gaussians(wavelength, *line, pixel=pixel) if model == "pixel mean"
                else gaussian(wavelength, *line))
    assert np.argmax(spectrum) == 15
    data, _, failed = fit_cube_gauss(_cube(*CA14_AXIS, spectrum), n_jobs=1,
                                     fit_config=FitConfig(backend=backend), return_failed=True,
                                     pixel_mean=model == "pixel mean",
                                     poisson=model == "poisson")
    assert not failed.any()
    assert abs(data[0, 0, 1] - centre) < 1e-3 * pixel
