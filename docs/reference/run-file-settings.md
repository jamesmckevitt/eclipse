# Run file settings

This page lists every setting of a run file, with its default. You give a value with units as a number and a unit, such as `0.4 arcsec`. A list of values sweeps a setting, as [The run file](../observe/simulate.md#the-run-file) shows. [Instrument sources](instrument-sources.md) gives where each instrument default comes from.

## Top level

| Key | What it sets | Default |
| --- | --- | --- |
| `instrument` | `SWC`, `LW` or `EIS`; see [The instruments](../instrument-model.md#the-instruments) | `SWC` |
| `synthesis_file` | The synthesis file to observe | `./run/input/synthesised_spectra.h5` |
| `reference_line` | The line whose window is observed, named as in [Naming spectral lines](line-names.md); blends in the window are included | the file's only line, or `Fe12_195.1190` |
| `n_iter` | Monte Carlo iterations | `25` |
| `ncpu` | CPU cores; `-1` for all | `-1` |
| `offchip_bin_slit` | Pixels along the slit added after read-out; see [Off-chip slit binning](../observe/simulate.md#off-chip-slit-binning) | `1` |
| `fit_signals` | `dn`, `photon` or `both`; see [Which signals are fitted](../observe/fitting.md#which-signals-are-fitted) | `both` |
| `uniform_intensity` | A single line of this total intensity; see [A single intensity](../observe/simulate.md#a-single-intensity) | none |
| `rest_wavelength` | That line's rest wavelength | `195.119 AA` |
| `thermal_width` | That line's 1-sigma width, as a velocity | `20 km/s` |
| `pinhole_sizes` | Pinhole diameters (SWC); see [Pinholes](#pinholes) | none |
| `pinhole_positions` | Each pinhole's place along the slit, from 0 to 1 | none |
| `pinhole_wavelengths` | Each pinhole's place along the dispersion, as the wavelength that lands there | the middle of the window |
| `pinhole_positions_spectral` | Deprecated. Each pinhole's place as a fraction of the line's own spectral window, from 0 to 1 | the middle |
| `atmosphere_series` | A time series of atmosphere files; see [Rasters and sit-and-stares](../observe/rasters.md) | none |
| `synthesis_series` | A time series of synthesis files; see [Rasters and sit-and-stares](../observe/rasters.md#from-synthesis-files) | none |
| `atmosphere` | An atmosphere file to synthesise first; see [Run files](../run-files.md) | none |
| `runs` | Several runs from one file; see [Several runs in one file](../run-files.md#several-runs-in-one-file) | none |

## simulation

| Key | What it sets | Default |
| --- | --- | --- |
| `slit_width` | 0.2, 0.4, 0.8 or 1.6 arcsec for SWC and LW, 1 or 2 arcsec for EIS | `0.2 arcsec` |
| `expos` | Exposure time | `1 s` |
| `vis_sl` | Visible stray light, in photons per second per cm2, before the filter for SWC and at the CCD for EIS, and 0 for LW | `0 photon / (s cm2)` |
| `psf` | Blur with the [PSF](../instrument-model.md#the-point-spread-function) | `False` |
| `psf_boundary` | What the PSF brings in from beyond the atmosphere, `replicate` or `zero` | `replicate` |
| `spectral_psf` | How the slit adds to the optics' blur, `quadrature` or `convolution` | `quadrature` |
| `slit_mask` | Block the light at the [slit's ends and fiducials](../instrument-model.md#the-slits-fiducials) (SWC) | `False` |
| `focal_plane_dispersion` | Take [each pixel's width in wavelength](../instrument-model.md#the-pixels-width-in-wavelength) from the focal plane (SWC) | `False` |
| `noise` | `False` replaces every random draw by its mean; see [Turning the noise off](../observe/simulate.md#turning-the-noise-off) | `True` |
| `readout_dark_current` | Also collect [dark current](../instrument-model.md#dark-current) while the CCD is cleared and read (SWC) | `True` |
| `enable_pinholes` | Model the pinholes (SWC) | `False` |
| `pinhole_visible_wavelength` | Wavelength of the visible light through the pinholes (SWC) | `600 nm` |

## detector

This table is for SWC and EIS. You can find the settings for LW under [LW](#lw).

| Key | What it sets | SWC | EIS |
| --- | --- | --- | --- |
| `ccd_temperature` | CCD temperature, for the dark current; from 198 K to 300 K | `-60 Celsius` | `-60 Celsius` |
| `dark_current_293k` | Dark current at 293 K | `20000 electron / (pix s)` | `250 electron / (pix s)` |
| `qe_euv` | Quantum efficiency for EUV | `0.76` | `0.64` |
| `qe_vis` | Quantum efficiency for visible light | `1.0` | `0.65` |
| `read_noise_rms` | Read noise | `10 electron / pix` | `5 electron / pix` |
| `gain_e_per_dn` | Electrons per DN | `2.78 electron / DN` | `6.3 electron / DN` |
| `max_dn` | Where DN are clipped | `65535 DN / pix` | `16383 DN / pix` |
| `full_well` | Full well, for comparison only; nothing is clipped at it | `150000 electron / pix` | - |
| `pix_size` | Pixel size | `13.5 um / pix` | `13.5 um / pix` |
| `wvl_res` | Wavelength step per pixel | `16.9 mAA / pix` | `22.3 mAA / pix` |
| `plate_scale_angle` | Angle per pixel along the slit | `0.159 arcsec / pix` | `1 arcsec / pix` |
| `material` | Only `silicon` | `silicon` | `silicon` |
| `fano_factor` | Fano factor | `0.115` | `0.115` |
| `pair_energy_300k` | Energy per electron-hole pair at 300 K | `3.66 eV` | `3.66 eV` |
| `pair_energy_slope` | Change in that energy per kelvin | `-0.00048 eV / K` | `-0.00048 eV / K` |
| `filter_distance` | Filter to detector, for the pinholes' diffraction | `250 mm` | - |
| `shutter` | Frames taken with the shutter; `false` is refused | `true` | - |
| `n_rows`, `n_columns` | Pixels of each CCD along the dispersion and along the slit | `2048` | - |
| `ccd_gap` | Space between the two CCDs | `1 mm` | - |
| `row_transfer_time` | Time per row transfer | `15 us` | - |
| `pixel_period` | Time per pixel along the serial register | `500 ns` | - |
| `serial_prescan`, `serial_overscan` | Samples read before and after a row's image pixels | `50`, `20` | - |
| `parallel_overscan_rows` | Rows read after the last image row | `20` | - |
| `cte_parallel`, `cte_serial` | Charge transfer efficiency; a run refuses values below 1 | `1` | - |
| `dispersion` | Wavelength in Angstrom against mm from the middle of the CCD gap, as polynomial coefficients | `[198.885944, 1.2516577, -1.361114e-4]` | - |
| `wavelength_offset` | Shift added to every row's wavelength | `0 Angstrom` | - |
| `lit_band` | Wavelengths that reach the CCDs | `[170.0 Angstrom, 212.3 Angstrom]` | - |
| `slit_image_tilt` | Rows a line moves between the slit's middle and 140 arcsec from it, as linear and quadratic terms | `[0, 0]` | - |

A run takes each pixel's wavelength from `wvl_res`, and refuses focal plane settings other than the defaults. [Full-CCD frames](../observe/full-ccd-frames.md) use the focal plane settings, but not `slit_image_tilt`.

## telescope

This table is for SWC and EIS. You can find the settings for LW under [LW](#lw).

| Key | What it sets | SWC | EIS |
| --- | --- | --- | --- |
| `D_ap` | Aperture diameter; half its area feeds SW | `0.28 m` | - |
| `microroughness_sigma` | RMS roughness of the primary mirror | `0.3 nm` | - |
| `psf_type` | Only `gaussian` | `gaussian` | `gaussian` |
| `psf_params` | PSF FWHMs in pixels, along the slit and in wavelength | from `field_of_view` | `[3 pix, 3 pix]` |
| `field_of_view` | `280x280`, `100x100` or `70x70` arcsec; sets `psf_params`; see [The SW PSF along the slit](../instrument-model.md#the-sw-psf-along-the-slit) | `280x280` | - |
| `resolution_budget` | `current_estimate`, `allocation` or `none` | `current_estimate` | - |
| `pointing_jitter` | Pointing jitter FWHM, in place of the budget's | `0.110 arcsec` | - |
| `psf_slit_width` | Slit the wavelength FWHM was measured with | `0.2 arcsec` | none |
| `psf_across_slit` | FWHM of the blur across the slit | none | none |
| `slit_length` | Slit length | `280 arcsec` | - |
| `fiducial_centres` | Middle of each fiducial along the slit, positive towards solar north | `[-70 arcsec, 25 arcsec]` | - |
| `fiducial_lengths` | Fiducial lengths for the 0.2, 0.4, 0.8 and 1.6 arcsec slits | `[0.8, 0.8, 0.8, 1.6] arcsec` | - |
| `pm_table`, `grating_table` | Primary mirror reflectance and grating efficiency tables | packaged | - |
| `calibration` | `ground`, `dz2013`, `warren2014` or `dz2025`; see [EIS effective area](../instrument-model.md#eis-effective-area) | - | `ground` |
| `date` | Date of the observation, for in-flight calibrations | - | none |

`psf_params`, `psf_slit_width`, `fiducial_centres` and `fiducial_lengths` each take one value, and cannot be swept. A table has two columns, the wavelength in nm and the throughput from 0 to 1. Lines starting with `#` are skipped.

## LW

The LW channel has detector and telescope settings of its own, which are listed here. The others in those two sections, such as `slit_length`, do not apply to it.

| Key | What it sets | Default |
| --- | --- | --- |
| `band` | `LW1`, `LW2` or `LW3`, in `detector:` or `telescope:` | the observed line's |
| `order` | Diffraction order, 1, or 2 for LW2 and LW3, in either section | the observed line's |
| `detector.aps_temperature` | APS temperature | `-40 Celsius` |
| `detector.dark_current` | Dark current; needed at any other temperature | `2 electron / (pix s)` |
| `detector.read_noise_rms` | Read noise | `40 electron / pix` |
| `detector.read_noise_pedestal` | Constant added to every pixel's electrons | `0 electron / pix` |
| `detector.gain_e_per_dn` | Electrons per DN | `6 electron / DN` |
| `detector.max_dn` | Where DN are clipped | `65535 DN / pix` |
| `detector.mux_noise_dn` | Noise added after the conversion to DN | `1.891 DN / pix` |
| `detector.full_well` | Full well, for comparison only; nothing is clipped at it | `86000 electron / pix` |
| `detector.gain_mcp` | MCP mean gain, in electrons per detected photon | `1000` |
| `detector.gain_phosphor`, `detector.efficiency_fiber_optic`, `detector.transmission_bonding`, `detector.attenuation`, `detector.qe_aps` | Phosphor gain, transmissions of the fibre optics, bonds and attenuator, and APS QE, which give the APS electrons per MCP electron | `7.25`, `0.66`, `0.81`, `0.01`, `0.34` |
| `detector.qe_euv` | One detection probability for every wavelength, in place of `qe_table` | none |
| `detector.qe_table` | Detection probability table | packaged |
| `detector.pix_size` | Pixel size at the MCP | `16.7 um / pix` |
| `detector.wvl_res`, `detector.plate_scale_angle` | Wavelength step per pixel, and angle per pixel along the slit | the band's |
| `telescope.D_ap` | Aperture diameter; half its area feeds LW | `0.28 m` |
| `telescope.microroughness_sigma` | RMS roughness of the primary mirror | `0.6 nm` |
| `telescope.contamination_factor` | One contamination throughput for every wavelength, in place of `contamination_table` | none |
| `telescope.psf_type`, `telescope.psf_params`, `telescope.psf_slit_width` | PSF, as for SWC | `gaussian`, the band's, `0.2 arcsec` |
| `telescope.pm_table`, `telescope.grating_table_1st`, `telescope.grating_table_2nd`, `telescope.contamination_table` | Primary mirror reflectance, grating efficiency in each order, and contamination throughput tables | packaged |

`band` and `order` each take one value, and cannot be swept.

## filter

These settings describe the SWC filter. For LW and EIS they are ignored, with a warning.

| Key | What it sets | Default |
| --- | --- | --- |
| `al_thickness` | Aluminium thickness | `1485 angstrom` |
| `oxide_thickness` | Aluminium oxide thickness | `95 angstrom` |
| `c_thickness` | Carbon thickness | `0 angstrom` |
| `mesh_throughput` | Fraction the mesh lets through | `0.8` |
| `al_table`, `oxide_table`, `c_table` | Transmission tables of a layer `table_thickness` thick | packaged |
| `table_thickness` | Thickness the tables are for | `1000 angstrom` |
| `visible_decade_thickness` | Aluminium that cuts visible light tenfold | `170 angstrom` |

## fitting

| Key | What it sets | Default |
| --- | --- | --- |
| `components` | The Gaussians to fit; see [Fitting the lines](../observe/fitting.md) | one Gaussian |
| `primary_component` | The component whose velocity is reported | `0` |
| `constrain_positive_intensity` | Keep amplitudes at zero or above | `False` |
| `backend` | `scipy` or `mpfit` | `scipy` |
| `max_iter` | Optimiser iterations per spectrum | `1000` |
| `bessel_correction` | Use n - 1 in standard deviations | `False` |
| `save_iterations` | Keep every iteration's fit | `False` |
| `weighted` | Weight DN fits by each pixel's uncertainty, and fit photons by their Poisson likelihood | `True` |
| `start` | `search`, `rest`, `model` or `data`; see [A faint blend](../observe/fitting.md#a-faint-blend) and [Where a fit starts](../observe/fitting.md#where-a-fit-starts) | `search` |

Each component also takes `velocity_limits` and `width_limits`. These are the lowest and highest velocity and Gaussian sigma that the fit may give it.

## Pinholes

Pinholes are defects in the SWC filter, and are modelled for filter engineering. `pinhole_sizes` and `pinhole_positions` have one entry per pinhole, and so does `pinhole_wavelengths` if you give it. `simulation.enable_pinholes` switches them on.

A pinhole given by its wavelength sits where light of that wavelength lands on the SW focal plane. So it affects each line differently. `pinhole_positions_spectral` instead puts a pinhole at the same place in every line's window. It is deprecated, and cannot be given with `pinhole_wavelengths`.

## atmosphere and synthesis { data-routes="mhd dem" }

`atmosphere` names the [atmosphere file](../files/atmosphere.md) to synthesise. The `synthesis:` section takes the [options of `synthesise-spectra`](../emission/mhd.md#command-line-options), with underscores in place of dashes. An option with two values takes them as a list, and an on-or-off option takes `True` or `False`.

## raster { data-routes="mhd spectra" }

[The observing plan](../observe/rasters.md#the-observing-plan) lists its keys.

## frame { data-routes="spectra mhd dem" }

[A full-CCD frame](../run-files.md#a-full-ccd-frame) lists its keys.

## runs

[Several runs in one file](../run-files.md#several-runs-in-one-file) explains them.
