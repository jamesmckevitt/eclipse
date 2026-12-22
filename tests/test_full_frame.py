"""The full-CCD frame of the SW camera, from the spectra of a synthesis file."""
import inspect
import sys
import warnings

import astropy.constants as const
import astropy.units as u
import numpy as np
import pytest

import eclipse
from eclipse import synthesis
from eclipse.atmosphere import Atmosphere, write_atmosphere
from eclipse.band import BandLines, IonLines, _density_shares
from eclipse.config import Detector_SWC, Simulation, Telescope_EUVST
from eclipse.frame import photons_from_lines
from eclipse.full_frame import (FullFrame, _settings_from_simulation, full_ccd_frame,
                                lay_out_register, read_slit_spectra, write_full_frame)
from eclipse.readout import FocalPlane_SWC
from eclipse.synthesis_file import read_synthesis, read_synthesis_products

REST = 195.119
G0 = 1e-24  # erg cm3 / s, at every temperature and density
PERFECT = dict(cte_parallel=1.0, cte_serial=1.0)  # no charge left behind


def _flat_goft_at(rest):
    def flat_goft(lines, **kwargs):
        logT_grid, logN_grid = np.linspace(5.0, 7.0, 21), np.linspace(8.0, 10.0, 21)
        return ({lines[0]: {"wl0": (rest * u.AA).to(u.cm),
                            "g_tn": np.full((logN_grid.size, logT_grid.size), G0),
                            "atom": 26, "ion": 12, "hdf5_dbase_root": None}},
                logT_grid, logN_grid)
    return flat_goft


def _synthesise(tmp_path, temperature, velocity=0.0, rest=REST, keep_vdem=True):
    """Synthesis of a corona at 1e9 cm^-3, 6 arcsec along the slit, moving at `velocity` km/s.

    One line, at `rest` Angstrom, with contribution function `G0`.
    """
    nz, ny, nx = temperature.size, 44, 6
    density = (1.0e9 / u.cm**3 * 1.2 * const.u).to(u.g / u.cm**3)
    atmosphere = Atmosphere(
        temperature=np.broadcast_to(temperature[:, None, None], (nz, ny, nx)).copy() * u.K,
        mass_density=np.full((nz, ny, nx), density.value) * density.unit,
        velocity_z=np.full((nz, ny, nx), velocity) * u.km / u.s,
        x_edges=np.arange(nx + 1) * 0.1 * u.Mm, y_edges=np.arange(ny + 1) * 0.1 * u.Mm,
        z_edges=np.arange(nz + 1) * 0.1 * u.Mm)
    path = write_atmosphere(atmosphere, tmp_path / "atmosphere.h5")
    patch = pytest.MonkeyPatch()
    patch.setattr(sys, "argv", [
        "synthesise-spectra", "--atmosphere", str(path), "--output-dir", str(tmp_path),
        "--output-name", "synthesis.h5", "--mass-per-electron", "1.2",
        *(["--keep-vdem"] if keep_vdem else []), "--lines", f"Fe12_{rest:.4f}"])
    patch.setattr(synthesis, "compute_goft_fiasco", _flat_goft_at(rest))
    synthesis.main()
    patch.undo()
    return tmp_path / "synthesis.h5"


@pytest.fixture(scope="module")
def uniform_synthesis(tmp_path_factory):
    """Uniform corona at 1 MK."""
    return _synthesise(tmp_path_factory.mktemp("frame"), np.full(4, 1e6))


@pytest.fixture(scope="module")
def fast_synthesis(tmp_path_factory):
    """Uniform corona at 1 MK moving at 500 km/s, beyond the velocity grid of +/-300 km/s."""
    return _synthesise(tmp_path_factory.mktemp("fast"), np.full(4, 1e6), velocity=500.0)


@pytest.fixture(scope="module")
def right_synthesis(tmp_path_factory):
    """Uniform corona at 1 MK, with its line at 203.8 Angstrom, on the right CCD."""
    return _synthesise(tmp_path_factory.mktemp("right"), np.full(4, 1e6), rest=203.8)


@pytest.fixture(scope="module")
def two_temperature_synthesis(tmp_path_factory):
    """Corona at 1 MK in front and 2 MK behind, so the workers have temperatures to share."""
    return _synthesise(tmp_path_factory.mktemp("frame2"), np.array([1e6, 1e6, 2e6, 2e6]))


@pytest.fixture(scope="module")
def sharp_frame(uniform_synthesis):
    """Frame of the uniform corona for 1 s, without the PSF or noise. Tests must not change it."""
    return full_ccd_frame(uniform_synthesis, slit_position=0.3 * u.Mm, exposure=1 * u.s,
                          telescope=Telescope_EUVST(resolution_budget="none"), psf=False,
                          noise=False, n_workers=1)


@pytest.fixture(scope="module")
def blurred_frame(uniform_synthesis):
    """Frame of the uniform corona with the PSF, no noise and perfect transfers.

    Tests must not change it.

    The 1000 s exposure keeps the read-out smear small. The resolution budget
    is left out, as its blur across the slit would carry light past the edges
    of this small scene.
    """
    return full_ccd_frame(uniform_synthesis, slit_position=0.3 * u.Mm, exposure=1000 * u.s,
                          telescope=Telescope_EUVST(resolution_budget="none"), noise=False,
                          det=Detector_SWC(**PERFECT), n_workers=1)


def _one_line(products, logN=None, g_off_the_synthesis=None, rest=REST):
    logT = products["logT_grid"]
    logN = products["logN_grid"] if logN is None else logN
    ion = IonLines(name="Fe 12", atom=26, stage=12, mass=55.845, wavelength=np.array([rest]),
                   observed=np.array([True]), temperatures=np.arange(logT.size),
                   g=np.full((1, logN.size, logT.size), G0))
    if g_off_the_synthesis is not None:
        # Densities the synthesis lacks get a different G, which must not
        # reach the frame.
        off = ~np.isin(np.round(logN, 6), np.round(products["logN_grid"], 6))
        ion.g[:, off, :] = g_off_the_synthesis
    return BandLines(band=(rest - 1.0, rest + 1.0), logT_grid=logT, logN_grid=logN,
                     abundance=products["config"]["abundance"], hdf5_dbase_root="test",
                     ions=[ion])


@pytest.mark.parametrize("psf", [False, True])
def test_a_line_lands_on_the_rows_close_to_where_photons_from_lines_lays_it(uniform_synthesis,
                                                                           psf, request):
    """Rows match the line's exact integrals to 1% of its peak, and in total.

    The synthesis samples the line every 5 km/s (3.3 mA), and spreads each sample over its bin.
    """
    products = read_synthesis_products(uniform_synthesis)
    # The rate does not depend on the exposure, so the 1000 s frame serves.
    frame = request.getfixturevalue("blurred_frame" if psf else "sharp_frame")
    det, tel = Detector_SWC(), Telescope_EUVST(resolution_budget="none")
    focal_plane = FocalPlane_SWC.from_detector(det)
    # A column in the middle of the scene sees one pixel's emission measure,
    # all at 1 MK and at rest.
    em = products["em_tv"][0, 0]                                     # (nT, nv)
    temperature = 10 ** products["logT_grid"]
    width = (REST * np.sqrt(const.k_B * temperature * u.K / (55.845 * const.u)) / const.c
             ).to_value(u.dimensionless_unscaled) * u.AA
    expected = sum(
        photons_from_lines(focal_plane, "left", tel, 0.2 * u.arcsec, [REST] * u.AA,
                           [em[t].sum() * G0 / (4 * np.pi)] * u.erg / (u.s * u.cm**2 * u.sr),
                           [width[t].value] * u.AA, det=det,
                           spectral_psf="quadrature" if psf else None).to_value(1 / u.s)
        for t in range(temperature.size) if em[t].sum() > 0)
    middle = focal_plane.n_columns // 2
    rate = frame.rate["left"][:, middle]
    assert np.allclose(rate, expected, rtol=0, atol=1e-2 * expected.max())
    assert rate.sum() == pytest.approx(expected.sum(), rel=1e-4)
    assert expected.sum() > 0
    # The right CCD does not reach 195 Angstrom, and the scene does not reach
    # the columns at the ends of the slit.
    assert not frame.rate["right"].any()
    assert not frame.rate["left"][:, 0].any()


def test_the_frame_is_read_out_with_its_prescan_and_overscan(sharp_frame, tmp_path):
    det = Detector_SWC()
    frame = sharp_frame
    rows = det.n_rows + det.parallel_overscan_rows
    samples = 2 * (det.serial_prescan + det.n_columns // 2 + det.serial_overscan)
    assert frame.dn["left"].shape == (rows, samples)
    path = write_full_frame(frame, tmp_path / "frame.h5")
    import h5py

    with h5py.File(path) as f:
        assert f["left/dn"].shape == (rows, samples) and f.attrs["noise"] == np.False_
        assert f["left/photon_wavelength"].shape == (rows, det.n_columns)
        assert f["left/photon_rms_wavelength"].shape == (rows, det.n_columns)
        assert [name.decode() for name in f["spectra"][()]] == ["Fe12_195.1190"]
        assert f.attrs["continuum"] == np.False_
        assert f.attrs["psf_boundary"] == "replicate" and f.attrs["slit_mask"] == np.False_
        assert (f.attrs["serial_prescan"], f.attrs["serial_overscan"],
                f.attrs["parallel_overscan_rows"]) == (det.serial_prescan, det.serial_overscan,
                                                       det.parallel_overscan_rows)
        assert f.attrs["software_version"] == eclipse.__version__
        assert f.attrs["git_commit_id"] == eclipse.utils.get_git_commit_id()
        for ccd in ("left", "right"):
            assert np.array_equal(f[f"{ccd}/field_angle"][()],
                                  frame.field_angle[ccd].to_value(u.arcsec))
            assert f[f"{ccd}/field_angle"].attrs["unit"] == "arcsec"


def test_each_ccds_columns_count_from_its_left_output():
    """The left output is at the north end of the slit on the left CCD and at the south end on
    the right CCD, which is turned half a turn."""
    focal_plane = FocalPlane_SWC.from_detector(Detector_SWC())
    columns = np.arange(focal_plane.n_columns)
    plain = focal_plane.field_angle(columns)
    assert plain[0] < 0 < plain[-1]
    assert np.array_equal(focal_plane.field_angle(columns, "right"), plain)
    assert np.array_equal(focal_plane.field_angle(columns, "left"), -plain)
    with pytest.raises(ValueError, match="ccd must be"):
        focal_plane.field_angle(columns, "middle")


@pytest.mark.parametrize("ccd, other", [("left", "right"), ("right", "left")])
def test_each_ccds_columns_run_from_its_left_output(uniform_synthesis, right_synthesis, ccd,
                                                    other):
    """Each column's rate follows the open part of a short slit with uneven fiducials, at the
    column's angle from the CCD's left output (north end on the left CCD, south on the right)."""
    path = uniform_synthesis if ccd == "left" else right_synthesis
    telescope = Telescope_EUVST(resolution_budget="none", slit_length=5 * u.arcsec,
                                fiducial_centres=[-1.5 * u.arcsec, 0.8 * u.arcsec])
    frame = full_ccd_frame(path, slit_position=0.3 * u.Mm, exposure=1000 * u.s,
                           telescope=telescope, psf=False, noise=False, slit_mask=True)
    focal_plane = FocalPlane_SWC.from_detector(Detector_SWC())
    openings = telescope.slit_openings(0.2 * u.arcsec).to_value(u.arcsec)
    rate = frame.rate[ccd]
    assert rate.any() and not frame.rate[other].any()
    peak = rate.max(axis=1, keepdims=True)
    tolerance = dict(rtol=1e-9, atol=1e-12 * peak.max())
    assert np.allclose(rate, peak * _columns_in_the_scene(focal_plane, openings, ccd),
                       **tolerance)
    assert not np.allclose(rate, peak * _columns_in_the_scene(focal_plane, openings, other),
                           **tolerance)
    assert np.array_equal(frame.field_angle[ccd],
                          focal_plane.field_angle(np.arange(focal_plane.n_columns), ccd))
    assert (frame.field_angle[ccd][0] > 0) == (ccd == "left")


def test_a_frame_made_without_column_angles_takes_the_focal_planes(sharp_frame):
    fields = {name: getattr(sharp_frame, name) for name in
              ("rate", "photons", "dn", "wavelength", "photon_wavelength",
               "photon_rms_wavelength", "exposure", "slit_position", "slit_width")}
    frame = FullFrame(**fields)
    for ccd in ("left", "right"):
        assert np.array_equal(frame.field_angle[ccd], sharp_frame.field_angle[ccd])


def test_the_prescan_and_overscan_hold_only_the_read_noise():
    det = Detector_SWC()
    image = np.full((5, 8), 7.0)
    laid = lay_out_register(image, det, noise=False)
    pre, over = det.serial_prescan, det.serial_overscan
    assert laid.shape == (5, 8 + 2 * (pre + over))
    assert np.all(laid[:, pre:pre + 4] == 7.0)
    assert np.all(laid[:, pre + 4 + 2 * over:pre + 8 + 2 * over] == 7.0)
    assert np.all(laid[:, :pre] == 0.0) and np.all(laid[:, -pre:] == 0.0)


def test_the_overscan_holds_what_the_register_leaves_behind():
    det = Detector_SWC()
    image = np.full((5, 8), 7.0)
    pre, over = det.serial_prescan, det.serial_overscan
    overscan = np.arange(5 * 2 * over, dtype=float).reshape(5, 2 * over)
    laid = lay_out_register(image, det, noise=False, overscan_dn=overscan)
    assert np.array_equal(laid[:, pre + 4:pre + 4 + 2 * over], overscan)
    with pytest.raises(ValueError, match="overscan_dn must be shaped"):
        lay_out_register(image, det, noise=False, overscan_dn=overscan[:, 1:])


def test_a_frame_with_imperfect_serial_transfer_trails_into_the_overscan(uniform_synthesis):
    """The line and the dark charge in each half's last image pixels trail into the overscan.

    A long exposure gives the line hundreds of DN. In rows the line does not
    reach, the overscan holds the dark charge alone.
    """
    from eclipse.readout import ReadoutSequence, dark_current_time, serial_dark_shares

    det = Detector_SWC(cte_parallel=1.0, cte_serial=0.999)
    frame = full_ccd_frame(uniform_synthesis, slit_position=0.3 * u.Mm, exposure=500 * u.s,
                           det=det, noise=False, n_workers=1)
    perfect = full_ccd_frame(uniform_synthesis, slit_position=0.3 * u.Mm, exposure=500 * u.s,
                             det=Detector_SWC(**PERFECT), noise=False, n_workers=1)
    pre, over, half = det.serial_prescan, det.serial_overscan, det.n_columns // 2
    sequence = ReadoutSequence.from_detector(det)
    dark = (det.dark_current * dark_current_time(500 * u.s, sequence, det.n_rows)).to_value(
        u.electron / u.pix)[:det.n_rows]
    _, shares = serial_dark_shares(sequence, det.n_columns)
    gain = det.gain_e_per_dn.to_value(u.electron / u.DN)
    photons = perfect.photons["left"][:det.n_rows]
    for column, sample, share in ((half - 1, pre + half, shares[0]),
                                  (half, pre + half + 2 * over - 1, shares[-1])):
        assert photons[:, column].max() > 0
        dn = frame.dn["left"][:det.n_rows, sample]
        dark_only = np.round(dark * share / gain)
        lit = photons[:, column] >= photons[:, column].max() / 2
        assert np.all(dn[lit] > dark_only[lit])
        unlit = photons[:, column] == 0
        assert np.array_equal(dn[unlit], dark_only[unlit])
        assert np.all(perfect.dn["left"][:, sample] == 0)


def test_the_default_camera_leaves_charge_behind(sharp_frame):
    """The line's charge arrives late by (row + 1) * (1 - cte) / cte rows on average.

    This is the mean of the negative binomial number of packets it is late by.
    """
    rate, photons = sharp_frame.rate["left"], sharp_frame.photons["left"]
    rows = np.arange(photons.shape[0])
    sent = np.average(rows[:rate.shape[0]], weights=rate.sum(axis=1))
    late = np.average(rows, weights=photons.sum(axis=1)) - sent
    assert late == pytest.approx((sent + 1) * (1 - 0.999993) / 0.999993, rel=1e-3)


def test_a_pixels_emission_measure_is_shared_between_the_densities_either_side():
    grid = np.array([8.0, 9.0, 10.0])
    lower, upper, low_share, high_share = _density_shares(np.array([8.25, 10.0, 11.0, np.nan]),
                                                          grid)
    assert list(lower[:2]) == [0, 2] and list(upper[:2]) == [1, 2]
    assert np.allclose(low_share, [0.75, 1.0, 0.0, 0.0])
    assert np.allclose(high_share, [0.25, 0.0, 0.0, 0.0])


def test_lines_on_a_wider_density_grid_give_the_same_frame(uniform_synthesis):
    products = read_synthesis_products(uniform_synthesis)
    grid = products["logN_grid"]
    step = grid[1] - grid[0]
    wider = np.concatenate([grid[0] - step * np.arange(3, 0, -1), grid,
                            grid[-1] + step * np.arange(1, 4)])
    settings = dict(slit_position=0.3 * u.Mm, exposure=1 * u.s, psf=False, noise=False,
                    n_workers=1)
    with pytest.warns(FutureWarning, match="deprecated"):
        own = full_ccd_frame(uniform_synthesis, _one_line(products), **settings)
        frame = full_ccd_frame(uniform_synthesis,
                               _one_line(products, wider, g_off_the_synthesis=5 * G0),
                               **settings)
    assert own.rate["left"].any()
    assert np.allclose(frame.rate["left"], own.rate["left"], rtol=1e-12, atol=0)


def test_the_band_from_lines_needs_the_synthesis_grids_and_abundances(uniform_synthesis):
    products = read_synthesis_products(uniform_synthesis)
    lines = _one_line(products)
    settings = dict(slit_position=0.3 * u.Mm, exposure=1 * u.s, n_workers=1)
    other = BandLines(band=lines.band, logT_grid=lines.logT_grid + 0.01,
                      logN_grid=lines.logN_grid, abundance=lines.abundance,
                      hdf5_dbase_root="test", ions=lines.ions)
    # Half a step off the synthesis's densities.
    shifted = _one_line(products, products["logN_grid"] + 0.05)
    feldman = BandLines(band=lines.band, logT_grid=lines.logT_grid,
                        logN_grid=lines.logN_grid, abundance="sun_coronal_1992_feldman",
                        hdf5_dbase_root="test", ions=lines.ions)
    wavelength = np.linspace(190.0, 200.0, 11) * u.AA
    continuum = (wavelength, np.zeros((lines.logT_grid.size, 11)),
                 np.zeros((lines.logN_grid.size - 1, lines.logT_grid.size, 11)))
    descending = (wavelength[::-1], np.zeros((lines.logT_grid.size, 11)),
                  np.zeros((lines.logN_grid.size, lines.logT_grid.size, 11)))
    with pytest.warns(FutureWarning, match="deprecated"):
        with pytest.raises(ValueError, match="another grid of temperature"):
            full_ccd_frame(uniform_synthesis, other, **settings)
        with pytest.raises(ValueError, match="not all on the band's grid"):
            full_ccd_frame(uniform_synthesis, shifted, **settings)
        with pytest.raises(ValueError, match="abundances"):
            full_ccd_frame(uniform_synthesis, feldman, **settings)
        with pytest.raises(ValueError, match="work it out on the band's grids"):
            full_ccd_frame(uniform_synthesis, lines, continuum=continuum, **settings)
        with pytest.raises(ValueError, match="finite and increase"):
            full_ccd_frame(uniform_synthesis, lines, continuum=descending, **settings)
    with pytest.raises(ValueError, match="continuum goes with lines"):
        full_ccd_frame(uniform_synthesis, continuum=continuum, **settings)


def test_a_synthesis_keeps_its_vdem_only_when_asked(tmp_path, uniform_synthesis):
    path = _synthesise(tmp_path, np.full(4, 1e6), keep_vdem=False)
    products = read_synthesis_products(path)
    assert "em_tv" not in products and "dem_map" in products
    assert products["config"]["keep_vdem"] is False
    with pytest.raises(KeyError, match="--keep-vdem"):
        read_synthesis_products(path, keys=["dem_map", "em_tv"])
    assert "em_tv" in read_synthesis_products(uniform_synthesis)
    lines = _one_line(products)
    with pytest.warns(FutureWarning, match="deprecated"):
        with pytest.raises(ValueError, match="--keep-vdem"):
            full_ccd_frame(path, lines, slit_position=0.3 * u.Mm, exposure=1 * u.s,
                           n_workers=1)


def test_a_frame_needs_a_slit_position_an_exposure_and_a_matching_focal_plane(
        uniform_synthesis):
    with pytest.raises(TypeError, match="by name"):
        full_ccd_frame(uniform_synthesis, 0.3 * u.Mm, 1 * u.s)
    with pytest.raises(TypeError, match="needs a slit_position and an exposure"):
        full_ccd_frame(uniform_synthesis, slit_position=0.3 * u.Mm)
    for settings in ({"exposure": -1 * u.s}, {"exposure": 1.0}, {"slit_width": 0 * u.arcsec}):
        settings = {"exposure": 1 * u.s, **settings}
        with pytest.raises(ValueError, match="above zero"):
            full_ccd_frame(uniform_synthesis, slit_position=0.3 * u.Mm, **settings)
    with pytest.raises(ValueError, match="one position"):
        full_ccd_frame(uniform_synthesis, slit_position=[0.3, 0.4] * u.Mm, exposure=1 * u.s)
    common = dict(slit_position=0.3 * u.Mm, exposure=1 * u.s)
    smaller = FocalPlane_SWC.from_detector(Detector_SWC(n_columns=1024))
    with pytest.raises(ValueError, match="they must match"):
        full_ccd_frame(uniform_synthesis, focal_plane=smaller, **common)
    tilted = FocalPlane_SWC.from_detector(Detector_SWC(), slit_image_tilt=(0.5, 0.0))
    with pytest.raises(ValueError, match="tilted"):
        full_ccd_frame(uniform_synthesis, focal_plane=tilted, **common)
    # The detector and the focal plane must agree on the focal plane settings.
    shifted = FocalPlane_SWC.from_detector(Detector_SWC(), wavelength_offset=0.1 * u.AA)
    with pytest.raises(ValueError, match="different wavelength_offset"):
        full_ccd_frame(uniform_synthesis, focal_plane=shifted, **common)
    det = Detector_SWC(dispersion=(199.0, 1.25), lit_band=(171 * u.AA, 211 * u.AA))
    with pytest.raises(ValueError, match="different dispersion, lit_band"):
        full_ccd_frame(uniform_synthesis, det=det, focal_plane=FocalPlane_SWC(), **common)


def test_each_pixel_takes_the_wavelength_of_the_photons_reaching_it(uniform_synthesis,
                                                                    blurred_frame):
    from scipy.stats import norm

    from eclipse.frame import _response

    products = read_synthesis_products(uniform_synthesis)
    det, tel = Detector_SWC(), Telescope_EUVST(resolution_budget="none")
    frame = blurred_frame
    focal_plane = FocalPlane_SWC.from_detector(det)
    middle = focal_plane.n_columns // 2
    peak = int(np.argmax(frame.rate["left"][:, middle]))
    edges = focal_plane.row_edges("left").to_value(u.AA)
    row = peak + 3
    low, high = sorted(edges[row:row + 2])
    # The plasma is at one temperature, so the line has one thermal width.
    (t,) = np.flatnonzero(products["em_tv"][0, 0].sum(axis=-1))
    thermal = REST * np.sqrt(const.k_B * 10 ** products["logT_grid"][t] * u.K
                             / (55.845 * const.u)).to_value(u.km / u.s) / const.c.to_value(u.km / u.s)
    psf, _ = _response(focal_plane, "left", None, tel, det, 0.2 * u.arcsec, "quadrature",
                       np.array([REST]))
    # The synthesis holds the line's mean over each bin, so the photons'
    # wavelengths, the bins' middles, spread as the thermal width with a
    # bin's spread, step**2 / 12, added. The frame spreads each bin's light
    # evenly over it, which adds as much again to where they land.
    wavelength = read_synthesis(uniform_synthesis).lines["Fe12_195.1190"].wavelength
    step = np.diff(wavelength.to_value(u.AA)).mean()
    carried = np.sqrt(thermal**2 + step**2 / 12)
    total = np.sqrt(carried**2 + step**2 / 12 + psf[0] ** 2)
    # The row three away gets light the blur brings from the line, more from
    # its nearer side. Its mean wavelength is the line's, moved toward the
    # row by the share of the line's spread its photons carry.
    a, b = (low - REST) / total, (high - REST) / total
    landed = REST + total * (norm.pdf(a) - norm.pdf(b)) / (norm.cdf(b) - norm.cdf(a))
    expected = REST + (carried / total) ** 2 * (landed - REST)
    reaching = frame.photon_wavelength["left"][row, middle].to_value(u.AA)
    assert frame.wavelength["left"][row].to_value(u.AA) == pytest.approx((low + high) / 2)
    assert reaching == pytest.approx(expected, abs=0.01 * abs(expected - REST))
    assert abs(reaching - REST) < 0.5 * abs((low + high) / 2 - REST)
    # The RMS energy gives the spread of the photons' wavelengths: the
    # carried share of the spread the bins and blur add, plus the shift in
    # their mean with where they land in the row.
    z = norm.cdf(b) - norm.cdf(a)
    landing = total**2 * (1 + (a * norm.pdf(a) - b * norm.pdf(b)) / z
                          - ((norm.pdf(a) - norm.pdf(b)) / z) ** 2)
    added = np.sqrt(total**2 - carried**2)
    spread = (carried * added / total) ** 2 + (carried / total) ** 4 * landing
    rms = frame.photon_rms_wavelength["left"][row, middle].to_value(u.AA)
    assert 1 / rms**2 - 1 / reaching**2 == pytest.approx(spread / expected**4, rel=2e-2)


@pytest.mark.parametrize("psf", [False, True])
def test_the_continuum_lands_on_the_rows_as_photons_from_spectrum_lays_it(uniform_synthesis,
                                                                           psf):
    from eclipse.frame import photons_from_spectrum

    products = read_synthesis_products(uniform_synthesis)
    grid = products["logN_grid"]
    step = grid[1] - grid[0]
    wider = np.concatenate([grid[0] - step * np.arange(3, 0, -1), grid,
                            grid[-1] + step * np.arange(1, 4)])
    lines = _one_line(products, wider)
    lines.ions[0].g[:] = 0.0
    wavelength = np.linspace(194.0, 196.0, 801)
    n_t = lines.logT_grid.size
    free = np.tile(1e-30 * wavelength / REST, (n_t, 1))
    # Two-photon emission differs at each density of the band's grid, so only
    # the synthesis's own density gives the expected frame.
    two_photon = (1e-30 * (1 + np.arange(wider.size))[:, None, None]
                  * (REST / wavelength) ** 2 * np.ones((1, n_t, 1)))
    with pytest.warns(FutureWarning, match="deprecated"):
        frame = full_ccd_frame(uniform_synthesis, lines, slit_position=0.3 * u.Mm,
                               exposure=1 * u.s, psf=psf,
                               continuum=(wavelength * u.AA, free, two_photon), noise=False,
                               n_workers=1, telescope=Telescope_EUVST(resolution_budget="none"))
    det, tel = Detector_SWC(), Telescope_EUVST(resolution_budget="none")
    focal_plane = FocalPlane_SWC.from_detector(det)
    # A column in the middle of the scene sees one pixel's emission measure,
    # all at 1e9 cm^-3, from the DEM per unit log T. The continuum is per unit
    # emission measure and per cm.
    logT = products["logT_grid"]
    em = products["dem_map"][0, 0] * (logT[1] - logT[0])            # (nT,)
    density = int(np.argmin(np.abs(wider - 9.0)))
    radiance = (em[:, None] * (free + two_photon[density])).sum(axis=0) * 1e-8
    expected = photons_from_spectrum(
        focal_plane, "left", tel, 0.2 * u.arcsec, wavelength * u.AA,
        radiance * u.erg / (u.s * u.cm**2 * u.sr * u.AA), det=det,
        spectral_psf="quadrature" if psf else None).to_value(1 / u.s)
    middle = focal_plane.n_columns // 2
    rate = frame.rate["left"][:, middle]
    # The frame takes each sample to cover the bin halfway to its neighbours,
    # and photons_from_spectrum the intervals between samples, so they
    # differ only at the ends of the window, by half a bin.
    row = focal_plane.wavelength(np.arange(focal_plane.n_rows), "left").to_value(u.AA)
    inside = (row > 194.2) & (row < 195.8)
    assert np.allclose(rate[inside], expected[inside], rtol=1e-5, atol=0)
    assert rate.sum() == pytest.approx(expected.sum(), rel=2e-3)
    assert expected[inside].min() > 0
    assert frame.settings["continuum"] and frame.settings["spectra"] == ["band", "continuum"]


def test_the_workers_give_the_frame_one_process_gives(two_temperature_synthesis, monkeypatch):
    import multiprocessing

    products = read_synthesis_products(two_temperature_synthesis)
    lines = _one_line(products)
    settings = dict(slit_position=0.3 * u.Mm, exposure=1 * u.s, psf=False, noise=False)
    with pytest.warns(FutureWarning, match="deprecated"):
        one = full_ccd_frame(two_temperature_synthesis, lines, n_workers=1, **settings)
        two = full_ccd_frame(two_temperature_synthesis, lines, n_workers=2, **settings)
    assert np.count_nonzero(products["em_tv"][0, 0].sum(axis=-1)) > 1
    assert one.rate["left"].any()
    for name in ("rate", "photon_wavelength", "photon_rms_wavelength"):
        assert np.array_equal(u.Quantity(getattr(two, name)["left"]).value,
                              u.Quantity(getattr(one, name)["left"]).value)
    # Where processes cannot be forked, one process computes every temperature.
    monkeypatch.setattr(multiprocessing, "get_all_start_methods", lambda: ["spawn"])
    with pytest.warns(UserWarning, match="cannot be forked"):
        alone = full_ccd_frame(two_temperature_synthesis, lines, n_workers=2, **settings)
    assert np.array_equal(alone.rate["left"], one.rate["left"])


def test_the_continuum_holds_plasma_faster_than_the_velocity_grid(uniform_synthesis,
                                                                  fast_synthesis):
    products = read_synthesis_products(uniform_synthesis)
    fast = read_synthesis_products(fast_synthesis)
    # The fast plasma is beyond the velocity grid, so it has no lines.
    assert not fast["em_tv"].any() and products["em_tv"].any()
    lines = _one_line(products)
    lines.ions[0].g[:] = 0.0
    wavelength = np.linspace(194.0, 196.0, 201)
    n_t, n_n = lines.logT_grid.size, lines.logN_grid.size
    continuum = (wavelength * u.AA, np.full((n_t, wavelength.size), 1e-30),
                 np.full((n_n, n_t, wavelength.size), 1e-30))
    settings = dict(slit_position=0.3 * u.Mm, exposure=1 * u.s, psf=False, noise=False,
                    continuum=continuum, n_workers=1)
    with pytest.warns(FutureWarning, match="deprecated"):
        at_rest = full_ccd_frame(uniform_synthesis, lines, **settings)
        moving = full_ccd_frame(fast_synthesis, lines, **settings)
    assert at_rest.rate["left"].any()
    assert np.allclose(moving.rate["left"], at_rest.rate["left"], rtol=1e-12, atol=0)


def test_a_frame_takes_its_settings_from_a_simulation(uniform_synthesis, blurred_frame):
    """A `Simulation` with the keyword arguments' values gives the same frame."""
    sim = Simulation(slit_width=0.2 * u.arcsec, psf=True, noise=False)
    frame = full_ccd_frame(uniform_synthesis, slit_position=0.3 * u.Mm, exposure=1000 * u.s,
                           telescope=Telescope_EUVST(resolution_budget="none"), sim=sim,
                           det=Detector_SWC(**PERFECT), n_workers=1)
    _same_frames(frame, blurred_frame)


def _same_frames(a, b):
    assert a.settings == b.settings
    assert a.slit_width == b.slit_width
    for name in ("rate", "photons", "dn", "wavelength", "photon_wavelength",
                 "photon_rms_wavelength"):
        for ccd in ("left", "right"):
            assert np.array_equal(u.Quantity(getattr(a, name)[ccd]).value,
                                  u.Quantity(getattr(b, name)[ccd]).value)


def test_a_frame_from_a_non_default_simulation_matches_the_keyword_arguments(
        uniform_synthesis):
    """With the same seed, noise, convolution, a dark boundary and a 0.4 arcsec slit give the
    same frame."""
    common = dict(slit_position=0.3 * u.Mm, exposure=10 * u.s,
                  telescope=Telescope_EUVST(resolution_budget="none"))
    sim = Simulation(slit_width=0.4 * u.arcsec, psf=True, psf_boundary="zero",
                     spectral_psf="convolution", noise=True)
    np.random.seed(170)
    from_sim = full_ccd_frame(uniform_synthesis, sim=sim, **common)
    np.random.seed(170)
    from_keywords = full_ccd_frame(uniform_synthesis, slit_width=0.4 * u.arcsec,
                                   spectral_psf="convolution", psf_boundary="zero", **common)
    assert from_sim.slit_width == 0.4 * u.arcsec
    assert from_sim.settings["spectral_psf"] == "convolution" and from_sim.settings["noise"]
    assert from_sim.settings["psf_boundary"] == "zero"
    _same_frames(from_sim, from_keywords)


def test_psf_none_gives_the_frame_without_the_psf(uniform_synthesis, sharp_frame, tmp_path):
    """`psf=None` and `noise=None` are taken as false, so the frame can be written."""
    frame = full_ccd_frame(uniform_synthesis, slit_position=0.3 * u.Mm, exposure=1 * u.s,
                           telescope=Telescope_EUVST(resolution_budget="none"), psf=None,
                           noise=None, n_workers=1)
    assert frame.settings["psf"] is False and frame.settings["noise"] is False
    _same_frames(frame, sharp_frame)
    import h5py

    with h5py.File(write_full_frame(frame, tmp_path / "frame.h5")) as f:
        assert f.attrs["psf"] == np.False_ and f.attrs["noise"] == np.False_
    with pytest.raises(ValueError, match="spectral_psf must be"):
        full_ccd_frame(uniform_synthesis, slit_position=0.3 * u.Mm, exposure=1 * u.s,
                       psf=False, spectral_psf=None)


def test_the_signature_keeps_its_plain_defaults():
    """The defaults read from the signature are those of a call without `sim`."""
    parameters = inspect.signature(full_ccd_frame).parameters
    assert parameters["slit_width"].default == 0.2 * u.arcsec
    assert parameters["psf"].default is True
    assert parameters["spectral_psf"].default == "quadrature"
    assert parameters["noise"].default is True
    assert parameters["n_workers"].default == 0
    assert parameters["sim"].default is None
    assert parameters["psf_boundary"].default == "replicate"
    assert parameters["psf_boundary"].kind is inspect.Parameter.KEYWORD_ONLY
    assert parameters["slit_mask"].default is False
    assert parameters["slit_mask"].kind is inspect.Parameter.KEYWORD_ONLY
    assert parameters["psf"].annotation == "bool"


@pytest.mark.parametrize("settings, message", [
    ({"enable_pinholes": True, "pinhole_sizes": [5 * u.um], "pinhole_positions": [0.5]},
     "pinholes"),
    ({"instrument": "EIS", "slit_width": 1 * u.arcsec}, "instrument 'EIS'"),
])
def test_a_frame_refuses_a_simulation_asking_for_what_it_does_not_model(settings, message):
    """The settings are checked before the synthesis is read, so no file is needed."""
    with pytest.raises(ValueError, match=message):
        full_ccd_frame("no_such_file.h5", None, 0.3 * u.Mm, 1 * u.s,
                       sim=Simulation(**settings))


def test_one_error_lists_every_unsupported_setting_and_conflict():
    sim = Simulation(psf=True, vis_sl=1 * u.photon / (u.s * u.cm**2), readout_dark_current=False)
    with pytest.raises(ValueError) as error:
        full_ccd_frame("no_such_file.h5", None, 0.3 * u.Mm, 1 * u.s, sim=sim,
                       noise=False, spectral_psf="convolution", psf_boundary="zero",
                       slit_mask=True, vis_sl=2 * u.photon / (u.s * u.cm**2))
    for name in ("psf_boundary", "slit_mask", "vis_sl", "noise", "spectral_psf",
                 "readout_dark_current"):
        assert name in str(error.value)


def test_a_simulation_field_the_frame_does_not_know_is_refused():
    """A field a subclass adds is refused whatever its value, as the frame cannot tell
    whether it changes the frame."""
    import dataclasses

    @dataclasses.dataclass
    class Extended(Simulation):
        new_effect: bool = dataclasses.field(default=False, kw_only=True)

    for sim in (Extended(), Extended(new_effect=True)):
        with pytest.raises(ValueError, match="new_effect"):
            _settings_from_simulation(sim, {}, 1 * u.s)


def test_a_subclass_cannot_hide_a_setting_by_changing_its_default():
    import dataclasses

    @dataclasses.dataclass
    class ExposureOnly(Simulation):
        readout_dark_current: bool = dataclasses.field(default=False, kw_only=True)
        expos: u.Quantity = 5 * u.s

    with pytest.raises(ValueError, match="readout_dark_current"):
        _settings_from_simulation(ExposureOnly(), {}, 1 * u.s)
    with pytest.warns(UserWarning, match="sim.expos"):
        _settings_from_simulation(ExposureOnly(readout_dark_current=True), {}, 1 * u.s)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _settings_from_simulation(ExposureOnly(readout_dark_current=True), {}, 5 * u.s)


def test_settings_a_frame_does_not_use_are_accepted():
    """Pinholes switched on without any, the PSF boundary with the PSF off, and the
    iterations and CPUs of a run change nothing in a frame."""
    sim = Simulation(enable_pinholes=True, psf_boundary="replicate", n_iter=3, ncpu=2,
                     pinhole_positions_spectral=[], pinhole_visible_wavelength=500 * u.nm)
    assert _settings_from_simulation(sim, {}, 1 * u.s)["psf"] is False


def test_a_simulation_gives_the_frame_its_slit_width_psf_noise_and_stray_light():
    sim = Simulation(slit_width=0.4 * u.arcsec, psf=True, psf_boundary="zero",
                     spectral_psf="convolution", noise=False,
                     vis_sl=3e16 * u.photon / (u.s * u.cm**2))
    assert _settings_from_simulation(sim, {}, 1 * u.s) == {
        "slit_width": 0.4 * u.arcsec, "psf": True, "spectral_psf": "convolution", "noise": False,
        "psf_boundary": "zero", "slit_mask": False,
        "vis_sl": 3e16 * u.photon / (u.s * u.cm**2)}


def test_an_argument_set_both_ways_must_agree_with_the_simulation():
    """An argument left out takes the `Simulation`'s value; one typed out must match it, even
    at its default."""
    sim = Simulation(slit_width=0.4 * u.arcsec, psf=False, spectral_psf="convolution",
                     noise=False)
    expected = {"slit_width": 0.4 * u.arcsec, "psf": False, "spectral_psf": "convolution",
                "noise": False, "psf_boundary": "replicate", "slit_mask": False,
                "vis_sl": 0 * u.photon / (u.s * u.cm**2)}
    assert _settings_from_simulation(sim, {}, 1 * u.s) == expected
    assert _settings_from_simulation(sim, {"slit_width": 400 * u.mas, "psf": False,
                                           "noise": False, "psf_boundary": "replicate",
                                           "slit_mask": False}, 1 * u.s) == expected
    for given in ({"slit_width": 0.8 * u.arcsec}, {"psf": None}, {"noise": None},
                  {"slit_width": None}, {"slit_width": [0.2] * u.arcsec},
                  {"slit_width": 0.2 * u.arcsec}, {"psf": True},
                  {"spectral_psf": "quadrature"}, {"noise": True},
                  {"vis_sl": 1 * u.photon / (u.s * u.cm**2)}):
        with pytest.raises(ValueError, match=f"{next(iter(given))} is"):
            full_ccd_frame("no_such_file.h5", None, 0.3 * u.Mm, 1 * u.s, sim=sim, **given)
    with pytest.raises(TypeError, match="must be a Simulation"):
        full_ccd_frame("no_such_file.h5", None, 0.3 * u.Mm, 1 * u.s, sim={"psf": False})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(TypeError, match="needs a slit_position and an exposure"):
            full_ccd_frame("no_such_file.h5", slit_position=0.3 * u.Mm,
                           sim=Simulation(expos=5 * u.s))


def test_a_frame_warns_that_the_simulation_exposure_is_not_used():
    with pytest.warns(UserWarning, match="sim.expos"):
        _settings_from_simulation(Simulation(expos=5 * u.s), {}, 10 * u.s)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _settings_from_simulation(Simulation(expos=10 * u.s), {}, 10 * u.s)
        _settings_from_simulation(Simulation(), {}, 10 * u.s)


def test_the_frame_api_is_exported_from_the_package():
    """The frame API is importable from both the package and its modules."""
    import eclipse
    from eclipse import band, full_frame, readout

    for module, names in ((full_frame, ("full_ccd_frame", "write_full_frame", "FullFrame")),
                          (readout, ("FocalPlane_SWC", "ReadoutSequence")),
                          (band, ("BandLines", "IonLines", "band_contribution_functions",
                                  "band_spectra", "read_band_lines", "write_band_lines"))):
        for name in names:
            assert getattr(eclipse, name) is getattr(module, name)
            assert name in eclipse.__all__


def _columns_in_the_scene(focal_plane, openings=None, ccd="left"):
    """Fraction of each column of `ccd` along the slit inside the 4.4 Mm scene, centred on the
    field, and inside `openings` (arcsec) if given."""
    from eclipse.utils import distance_to_angle

    half = distance_to_angle(4.4 * u.Mm).to_value(u.arcsec) / 2
    edges = focal_plane.field_angle(np.arange(focal_plane.n_columns + 1) - 0.5,
                                    ccd).to_value(u.arcsec)
    lower, upper = np.minimum(edges[:-1], edges[1:]), np.maximum(edges[:-1], edges[1:])
    inside = 0.0
    for low, high in [(-half, half)] if openings is None else openings:
        low, high = max(low, -half), min(high, half)
        inside = inside + np.clip(np.minimum(upper, high) - np.maximum(lower, low), 0.0, None)
    return inside / (upper - lower)


def test_replicate_gives_the_ends_of_a_uniform_scene_the_middle_rate(blurred_frame):
    """With the Sun beyond the scene like its edges, the blur along the slit brings in as much
    light as it takes out, so every column inside the scene gets the middle column's rate and
    a column part inside gets that share of it."""
    focal_plane = FocalPlane_SWC.from_detector(Detector_SWC())
    rate = blurred_frame.rate["left"]
    fraction = _columns_in_the_scene(focal_plane)
    middle = rate[:, focal_plane.n_columns // 2]
    assert middle.sum() > 0 and 0 < fraction[fraction < 1].max()
    assert np.allclose(rate, middle[:, np.newaxis] * fraction, rtol=1e-9,
                       atol=1e-12 * middle.max())
    assert blurred_frame.settings["psf_boundary"] == "replicate"


def test_zero_takes_light_out_of_the_ends_of_the_scene(uniform_synthesis, blurred_frame):
    """With the Sun beyond the scene dark, the end columns lose light to the columns beyond,
    and the blur keeps the total."""
    frame = full_ccd_frame(uniform_synthesis, slit_position=0.3 * u.Mm, exposure=1000 * u.s,
                           telescope=Telescope_EUVST(resolution_budget="none"), noise=False,
                           n_workers=1, psf_boundary="zero")
    focal_plane = FocalPlane_SWC.from_detector(Detector_SWC())
    fraction = _columns_in_the_scene(focal_plane)
    zero, replicate = frame.rate["left"].sum(axis=0), blurred_frame.rate["left"].sum(axis=0)
    middle = focal_plane.n_columns // 2
    assert zero[middle] == pytest.approx(replicate[middle], rel=1e-12)
    ends = np.flatnonzero(fraction == 1)[[0, -1]]
    assert np.all(zero[ends] < 0.8 * replicate[ends])
    beyond = np.flatnonzero(fraction > 0)[[0, -1]] + [-1, 1]
    assert np.all(zero[beyond] > 0) and not replicate[fraction == 0].any()
    assert zero.sum() == pytest.approx(replicate.sum(), rel=1e-6)
    assert frame.settings["psf_boundary"] == "zero"
    with pytest.raises(ValueError, match="psf_boundary must be"):
        full_ccd_frame(uniform_synthesis, slit_position=0.3 * u.Mm, exposure=1 * u.s,
                       psf_boundary="reflect")


def test_replicate_keeps_the_light_the_blur_across_the_slit_takes_past_the_scene(
        uniform_synthesis):
    """The scene is 0.8 arcsec across, so a 1 arcsec blur across the slit carries light past its
    edges. With the edges extended a uniform scene gives the slit what it gives without blur,
    also with the slit half past the edge, where both take light only from its inner half."""
    def under(position, blur=None, extend=False):
        return read_slit_spectra(uniform_synthesis, position, 0.2 * u.arcsec, blur,
                                 extend=extend).radiance[0]

    sharp = under(0.3 * u.Mm)
    zero, replicate = (under(0.3 * u.Mm, 1.0 * u.arcsec, extend) for extend in (False, True))
    assert sharp.sum() > 0
    assert np.allclose(replicate, sharp, rtol=1e-12, atol=0)
    assert zero.sum() < 0.95 * sharp.sum()
    edge, sharp_edge = (under(0.6 * u.Mm, blur, True) for blur in (1.0 * u.arcsec, None))
    assert np.allclose(edge, sharp_edge, rtol=1e-12, atol=0)
    assert np.allclose(edge, sharp / 2, rtol=1e-6, atol=0)
    with pytest.raises(ValueError, match="off the image"):
        under(0.9 * u.Mm, 1.0 * u.arcsec, True)


# A slit 4 arcsec long with fiducials 1 arcsec either side of its centre, so the 6 arcsec
# scene reaches both its ends and both fiducials.
_SHORT_SLIT = dict(resolution_budget="none", slit_length=4 * u.arcsec,
                   fiducial_centres=[-1 * u.arcsec, 1 * u.arcsec])


def test_the_slit_mask_darkens_the_columns_beyond_the_slit_and_behind_the_fiducials(
        uniform_synthesis, blurred_frame):
    """The blur comes before the slit, so in a uniform scene with its edges extended each column
    gets the middle column's rate times its open part inside the scene."""
    telescope = Telescope_EUVST(**_SHORT_SLIT)
    frame = full_ccd_frame(uniform_synthesis, slit_position=0.3 * u.Mm, exposure=1000 * u.s,
                           telescope=telescope, noise=False, n_workers=1, slit_mask=True)
    focal_plane = FocalPlane_SWC.from_detector(Detector_SWC())
    openings = telescope.slit_openings(0.2 * u.arcsec).to_value(u.arcsec)
    for ccd in ("right", "left"):
        fraction = _columns_in_the_scene(focal_plane, openings, ccd)
        # The blurred frame's middle column is open, as the slit's centre is between the
        # fiducials.
        middle = blurred_frame.rate[ccd][:, focal_plane.n_columns // 2]
        assert np.allclose(frame.rate[ccd], middle[:, np.newaxis] * fraction, rtol=1e-9,
                           atol=1e-12 * middle.max())
    scene = _columns_in_the_scene(focal_plane)
    assert np.count_nonzero((fraction == 0) & (scene == 1)) >= 6
    assert np.count_nonzero((fraction < 1) & (fraction > 0)) == 6
    open_columns = fraction == 1
    assert np.array_equal(frame.rate["left"][:, open_columns],
                          blurred_frame.rate["left"][:, open_columns])
    assert frame.settings["slit_mask"] is True
    with pytest.raises(ValueError, match="known for the 0.2, 0.4, 0.8 and 1.6"):
        full_ccd_frame(uniform_synthesis, slit_position=0.3 * u.Mm, exposure=1 * u.s,
                       slit_width=0.3 * u.arcsec, slit_mask=True)
    with pytest.raises(ValueError, match="slit_mask must be True or False"):
        full_ccd_frame(uniform_synthesis, slit_position=0.3 * u.Mm, exposure=1 * u.s,
                       slit_mask="yes")


def test_a_simulation_with_the_slit_mask_and_a_dark_boundary_gives_the_keyword_frame(
        uniform_synthesis):
    common = dict(telescope=Telescope_EUVST(**_SHORT_SLIT), n_workers=1)
    sim = Simulation(psf=True, psf_boundary="zero", slit_mask=True, noise=False)
    from_sim = full_ccd_frame(uniform_synthesis, slit_position=0.3 * u.Mm, exposure=1000 * u.s,
                              sim=sim, **common)
    from_keywords = full_ccd_frame(uniform_synthesis, slit_position=0.3 * u.Mm, exposure=1000 * u.s, noise=False, psf_boundary="zero", slit_mask=True,
                                   **common)
    assert from_sim.settings["slit_mask"] is True and from_sim.settings["psf_boundary"] == "zero"
    _same_frames(from_sim, from_keywords)
    focal_plane = FocalPlane_SWC.from_detector(Detector_SWC())
    openings = common["telescope"].slit_openings(0.2 * u.arcsec).to_value(u.arcsec)
    middles = focal_plane.field_angle(np.arange(focal_plane.n_columns), "left").to_value(u.arcsec)
    closed = ~np.any((middles[:, None] > openings[:, 0] - 0.08)
                     & (middles[:, None] < openings[:, 1] + 0.08), axis=1)
    assert closed.sum() > 6 and not from_sim.rate["left"][:, closed].any()
    assert from_sim.rate["left"].any()


def test_a_frame_with_the_psf_and_noise_draws_its_photons(uniform_synthesis):
    """No rate is below zero, so the Poisson draw takes them all."""
    np.random.seed(0)
    frame = full_ccd_frame(uniform_synthesis, slit_position=0.3 * u.Mm, exposure=1 * u.s,
                           telescope=Telescope_EUVST(resolution_budget="none"),
                           det=Detector_SWC(**PERFECT), n_workers=1)
    for ccd in ("left", "right"):
        assert (frame.rate[ccd] >= 0).all()
        lit = frame.rate[ccd] > 0
        image = frame.photon_wavelength[ccd][:lit.shape[0]]
        assert np.all(image[~lit] == np.broadcast_to(
            frame.wavelength[ccd].to_value(u.AA)[:, np.newaxis], lit.shape)[~lit] * u.AA)


def test_a_windowed_frame_reads_only_its_rows(uniform_synthesis, sharp_frame, tmp_path):
    """Rows outside the windows are dumped, so their DN are NaN; the light is the same."""
    det = Detector_SWC()
    with pytest.warns(UserWarning, match="dump_rows is 50"):
        frame = full_ccd_frame(uniform_synthesis, slit_position=0.3 * u.Mm, exposure=1 * u.s,
                               telescope=Telescope_EUVST(resolution_budget="none"), psf=False,
                               noise=False, n_workers=1, windows=[(100, 300)], dump_rows=50)
    read = np.zeros(det.n_rows + det.parallel_overscan_rows, dtype=bool)
    read[100:301] = True
    read[det.n_rows:] = True                  # the parallel overscan is always read
    for ccd in ("left", "right"):
        assert np.isnan(frame.dn[ccd][~read]).all()
        assert np.isfinite(frame.dn[ccd][read]).all()
        assert np.array_equal(frame.rate[ccd], sharp_frame.rate[ccd])
    assert frame.settings["windows"] == [[100, 300]] and frame.settings["dump_rows"] == 50
    assert sharp_frame.settings["windows"] == []
    assert sharp_frame.settings["dump_rows"] == det.n_rows
    import h5py

    for made in (frame, sharp_frame):
        path = write_full_frame(made, tmp_path / "frame.h5")
        with h5py.File(path) as f:
            assert np.array_equal(f.attrs["windows"].reshape(-1, 2),
                                  np.reshape(made.settings["windows"], (-1, 2)))
            assert f.attrs["dump_rows"] == made.settings["dump_rows"]


def test_a_window_over_every_row_gives_the_full_frame(uniform_synthesis, sharp_frame):
    frame = full_ccd_frame(uniform_synthesis, slit_position=0.3 * u.Mm, exposure=1 * u.s,
                           telescope=Telescope_EUVST(resolution_budget="none"), psf=False,
                           noise=False, n_workers=1, windows=[(0, Detector_SWC().n_rows - 1)])
    for ccd in ("left", "right"):
        assert np.array_equal(frame.dn[ccd], sharp_frame.dn[ccd])


@pytest.mark.parametrize("readout", [{"windows": [(300, 100)]}, {"windows": [(0, 2048)]},
                                     {"windows": [(-1, 10)]}, {"windows": [(10,)]},
                                     {"windows": [(1.5, 10)]}, {"windows": 5},
                                     {"dump_rows": -1}, {"dump_rows": 1.5}])
def test_windows_and_the_clear_are_checked_before_the_synthesis_is_read(readout):
    with pytest.raises(ValueError, match="windows|dump_rows"):
        full_ccd_frame("not_there.h5", slit_position=0 * u.arcsec, exposure=1 * u.s, **readout)


def test_no_windows_reads_every_row():
    from eclipse.full_frame import _readout_sequence

    for windows in (None, (), []):
        assert _readout_sequence(Detector_SWC(), windows, None).windows == []


def test_frames_differing_only_in_light_share_their_noise(uniform_synthesis):
    """With common random numbers, a 1 per cent longer exposure leaves most dark pixels alone.

    Without them, the quantum efficiency's binomial draw takes a varying
    number of random values, so every later draw differs.
    """
    det = Detector_SWC(n_columns=64)          # narrow, to keep the slower draws quick

    def frames(common):
        made = []
        for exposure in (1.0, 1.01):
            np.random.seed(5)
            made.append(full_ccd_frame(uniform_synthesis, slit_position=0.3 * u.Mm,
                                       exposure=exposure * u.s, det=det, n_workers=1,
                                       telescope=Telescope_EUVST(resolution_budget="none"),
                                       common_random_numbers=common))
        return made

    def same_fraction(a, b):
        return np.mean(a.dn["left"] == b.dn["left"])

    assert same_fraction(*frames(True)) > 0.9
    assert same_fraction(*frames(False)) < 0.5


# Electrons per second the stray light frees in each lit pixel, in the tests
# below: some 7200 DN a second, far above the 1 DN of rounding.
_STRAY_ELECTRONS = 2e4


def _stray_light(det, telescope):
    """`vis_sl` giving `_STRAY_ELECTRONS` per second in each lit pixel."""
    area = (det.pix_size * u.pix) ** 2
    detected = det.qe_vis * telescope.filter.visible_light_throughput()
    return (_STRAY_ELECTRONS / (detected * area.to_value(u.cm**2))) * u.photon / (u.s * u.cm**2)


def _stray_frames(path, det, **options):
    """Frames without and with the stray light of `_stray_light`, from one seed."""
    telescope = Telescope_EUVST(resolution_budget="none")
    made = []
    for vis_sl in (0.0 * u.photon / (u.s * u.cm**2), _stray_light(det, telescope)):
        np.random.seed(11)
        made.append(full_ccd_frame(path, slit_position=0.3 * u.Mm, exposure=1 * u.s, det=det,
                                   telescope=telescope, psf=False, n_workers=1, vis_sl=vis_sl,
                                   **options))
    return made


def _image_samples(det):
    """Samples of the image columns in a row of `dn`, for a CCD of 64 columns."""
    pre, over = det.serial_prescan, det.serial_overscan
    return np.r_[pre:pre + 32, pre + 32 + 2 * over:pre + 64 + 2 * over]


def _overscan_samples(det):
    """Serial overscan samples in a row of `dn`, for a CCD of 64 columns."""
    pre, over = det.serial_prescan, det.serial_overscan
    return np.arange(pre + 32, pre + 32 + 2 * over)


def _stray_seconds(det, ccd, exposure):
    """
    Seconds each packet of one CCD spends on lit rows, summed directly.

    The exposure, with a shutter. Without one, also a row transfer on each
    lit row the packet crosses in the clear, and the dwell after each row
    transfer of the read-out while it is on a lit row.
    """
    from eclipse.readout import ReadoutSequence

    focal_plane = FocalPlane_SWC.from_detector(det)
    sequence = ReadoutSequence.from_detector(det)
    n_rows = det.n_rows
    first, last = focal_plane.lit_rows(ccd)
    lit = np.zeros(n_rows, dtype=bool)
    lit[first:last + 1] = True
    seconds = np.zeros(n_rows + det.parallel_overscan_rows)
    seconds[:n_rows] = exposure * lit
    if det.shutter:
        return seconds
    dwell = sequence.dwell(n_rows)
    transfer = det.row_transfer_time.to_value(u.s)
    for packet in range(seconds.size):
        # The clear brings the packet down from the rows above its own.
        above = np.arange(packet + 1, min(packet + sequence.dump_rows, n_rows - 1) + 1)
        seconds[packet] += transfer * lit[above].sum()
        # Read-out transfer k leaves it on row packet - k for dwell[k - 1].
        for k in range(1, packet + 1):
            if packet - k < n_rows and lit[packet - k]:
                seconds[packet] += dwell[k - 1]
    return seconds


@pytest.mark.parametrize("shutter", [True, False])
def test_uniform_stray_light_adds_its_electrons_to_every_lit_pixel(uniform_synthesis, shutter):
    """With a shutter only over the exposure; without one also in the clear and read-out.

    Without noise, each packet's DN rise by the stray electrons over its time
    on lit rows, to within the 1 DN of rounding both frames. The line, on
    the left CCD, is the same in both frames.
    """
    det = Detector_SWC(n_columns=64, shutter=shutter, **PERFECT)
    without, with_stray = _stray_frames(uniform_synthesis, det, noise=False)
    gain = det.gain_e_per_dn.to_value(u.electron / u.DN)
    image, overscan = _image_samples(det), _overscan_samples(det)
    for ccd in ("left", "right"):
        seconds = _stray_seconds(det, ccd, 1.0)
        rise = with_stray.dn[ccd] - without.dn[ccd]
        expected = _STRAY_ELECTRONS * seconds / gain
        assert np.all(np.abs(rise[:, image] - expected[:, np.newaxis]) <= 1.0)
        assert np.all(rise[:, :det.serial_prescan] == 0) and np.all(rise[:, overscan] == 0)
        assert np.array_equal(with_stray.photons[ccd], without.photons[ccd])
        assert np.array_equal(with_stray.photon_wavelength[ccd], without.photon_wavelength[ccd])
        exposed = _stray_seconds(Detector_SWC(n_columns=64), ccd, 1.0)
        if shutter:
            assert np.array_equal(seconds, exposed) and np.any(seconds == 0)
        else:
            # Each packet exposed on a lit row gains at least 0.011 s in the
            # clear and read-out, some 80 DN.
            assert np.all((seconds - exposed)[exposed > 0] > 0.011)
    assert without.photons["left"].any() and not without.photons["right"].any()
    assert with_stray.settings["vis_sl"] == _stray_light(det, Telescope_EUVST())
    assert without.settings["vis_sl"] == 0 * u.photon / (u.s * u.cm**2)


def test_stray_light_trails_along_the_serial_register_into_the_overscan(uniform_synthesis):
    """Each row's stray charge is kept, shared between its image pixels and the overscan.

    Each of the 104 samples summed can be 1 DN off from rounding both frames.
    """
    det = Detector_SWC(n_columns=64, cte_parallel=1.0, cte_serial=0.999)
    without, with_stray = _stray_frames(uniform_synthesis, det, noise=False)
    gain = det.gain_e_per_dn.to_value(u.electron / u.DN)
    seconds = _stray_seconds(det, "right", 1.0)
    rise = with_stray.dn["right"] - without.dn["right"]
    lit = seconds > 0
    assert np.all(rise[lit][:, _overscan_samples(det)].sum(axis=1) > 100)
    samples = np.concatenate([_image_samples(det), _overscan_samples(det)])
    assert np.all(np.abs(rise[:, samples].sum(axis=1) - 64 * _STRAY_ELECTRONS * seconds / gain)
                  <= samples.size)


def test_stray_light_written_to_a_frame_file_keeps_its_unit(uniform_synthesis, tmp_path):
    import h5py

    det = Detector_SWC(n_columns=64)
    _, frame = _stray_frames(uniform_synthesis, det, noise=False)
    path = write_full_frame(frame, tmp_path / "frame.h5")
    with h5py.File(path) as f:
        vis_sl = f.attrs["vis_sl"] * u.Unit(f.attrs["vis_sl_unit"])
    assert u.isclose(vis_sl, frame.settings["vis_sl"], rtol=1e-15)


def test_stray_light_is_drawn_after_the_rest_of_the_frame(uniform_synthesis):
    """From one seed, the frame with stray light has the other's noise and its own Poisson noise.

    A detected visible photon frees one electron, so the stray electrons have
    a variance equal to their mean, here some 2600 DN^2 against the 1/6 DN^2
    of rounding. Some 48,000 lit pixels on the right CCD, where the line is
    not, give the variance to 0.7 per cent.
    """
    det = Detector_SWC(n_columns=64)
    for common in (False, True):
        without, with_stray = _stray_frames(uniform_synthesis, det,
                                            common_random_numbers=common)
        gain = det.gain_e_per_dn.to_value(u.electron / u.DN)
        assert np.array_equal(with_stray.dn["left"][:, :det.serial_prescan],
                              without.dn["left"][:, :det.serial_prescan])
        assert np.array_equal(with_stray.photons["left"], without.photons["left"])
        lit = _stray_seconds(det, "right", 1.0) > 0
        rise = (with_stray.dn["right"] - without.dn["right"])[lit][:, _image_samples(det)] * gain
        assert rise.mean() == pytest.approx(_STRAY_ELECTRONS, rel=3e-3)
        assert rise.var() == pytest.approx(_STRAY_ELECTRONS, rel=0.04)


def test_a_frame_without_stray_light_is_unchanged(uniform_synthesis):
    """A zero `vis_sl`, given or not, makes the same draws, so the next draw is the same too."""
    det = Detector_SWC(n_columns=64, shutter=False)
    common = dict(slit_position=0.3 * u.Mm, exposure=1 * u.s, det=det, n_workers=1,
                  telescope=Telescope_EUVST(resolution_budget="none"),
                  common_random_numbers=True)
    np.random.seed(3)
    plain = full_ccd_frame(uniform_synthesis, **common)
    after_plain = np.random.random()
    np.random.seed(3)
    dark = full_ccd_frame(uniform_synthesis, vis_sl=0 * u.photon / (u.s * u.m**2),
                          sim=Simulation(psf=True, vis_sl=0 * u.photon / (u.s * u.cm**2)),
                          **common)
    assert np.random.random() == after_plain
    _same_frames(plain, dark)


@pytest.mark.parametrize("vis_sl", [-1 * u.photon / (u.s * u.cm**2), 1 * u.photon / u.s,
                                    np.inf * u.photon / (u.s * u.cm**2), 5.0])
def test_stray_light_is_checked_before_the_synthesis_is_read(vis_sl):
    with pytest.raises(ValueError, match="vis_sl must be a finite photon flux"):
        full_ccd_frame("not_there.h5", slit_position=0 * u.arcsec, exposure=1 * u.s,
                       vis_sl=vis_sl)
