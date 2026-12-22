# Instrument model

This page describes the parts of the instrument model that have settings of their own. ECLIPSE follows the light from the Sun through the telescope, the point spread function (PSF) and the slit, to the detector. The detector turns the photons into electrons with their noise, adds dark current and read noise, and digitises them. You can find every setting in [Run file settings](reference/run-file-settings.md), and where each default comes from in [Instrument sources](reference/instrument-sources.md).

## The instruments

You choose the instrument with `instrument:`. `SWC` is the short wavelength channel of SOLAR-C/EUVST, and is the default. `EIS` is Hinode/EIS.

### EUVST-SW

The default settings describe EUVST-SW, using the model of [McKevitt et al. (2026), PASJ 78, 1524](https://academic.oup.com/pasj/article/78/4/1524/8731000). Some values have been updated since the paper. Its slits are 0.2, 0.4, 0.8 and 1.6 arcsec wide. A wider slit gives coarser pixels across the slit:

![The core of the active region, 30 arcsec across, through the 0.2, 0.4, 0.8 and 1.6 arcsec slits](images/example-slits.png)

### Hinode/EIS

The EIS slits are 1 and 2 arcsec wide. Its slots are not modelled. For EIS, the `filter:` section and `telescope.microroughness_sigma` are ignored with a warning, and pinholes are refused. Its PSF is a Gaussian 3 pixels wide (Ugarte-Urra 2016, EIS Software Note 8).

By default a pixel is 22.317 mA wide, which is right for the short wavelength CCD. For a line on the long wavelength CCD, set `detector.wvl_res: 22.332 mAA / pix`.

#### EIS effective area

You choose the EIS effective area with `telescope.calibration`. The in-flight calibrations also need the observation's `date`:

```yaml
instrument: EIS
telescope:
  calibration: dz2025
  date: "2012-06-03"    # quoted, so YAML keeps it a string
```

These calibrations are available:

| `calibration` | Source |
|---|---|
| `ground` (default) | Pre-flight MSSL tables, `eis_ea.pro` |
| `dz2013` | Del Zanna (2013), `eis_ltds.pro` |
| `warren2014` | Warren, Ugarte-Urra & Landi (2014) |
| `dz2025` | Del Zanna et al. (2025), `interpol_eis_ea.pro` |

## The point spread function

To blur the spectra with the PSF, set `simulation.psf: True`. This blurs them along the slit and in wavelength. The PSF is off by default.

![Fe XII 195.12 over 20 by 20 arcsec of the active region's core, without and with the PSF](images/example-psf.png)

### The SW PSF along the slit

The SW PSF is the worst case over the field of view. You set the field with `telescope.field_of_view`, which is `280x280` (default), `100x100` or `70x70` arcsec:

```yaml
telescope:
  field_of_view: 70x70
simulation:
  psf: True
```

### The spectral PSF and the slit

In wavelength, the blur of the optics is combined with the image of the slit. By default the two are added in quadrature (`spectral_psf: quadrature`). For SWC only, you can convolve them instead (`convolution`):

```yaml
simulation:
  slit_width: [0.2 arcsec, 1.6 arcsec]
  psf: True
  spectral_psf: convolution
```

### The edges of the atmosphere

Near the edges, the blur brings in light from beyond the atmosphere. `simulation.psf_boundary` sets what that light is. With `replicate`, the default, it is more of the edge cells. With `zero` it is nothing, which darkens the pixels near the edges.

## The slit's fiducials

Each SWC slit is 280 arcsec long. It has two fiducials that block the light, 25 arcsec north and 70 arcsec south of its centre. `simulation.slit_mask: True` darkens the pixels behind the fiducials and beyond the slit's ends, and leaves the fits there blank:

```yaml
simulation:
  slit_width: 0.4 arcsec
  psf: True
  slit_mask: True
```

![The active region without and with the slit's mask, which cuts the map to the slit's length and adds two dark rows at the fiducials](images/example-slit-mask.png)

## Visible light

`simulation.vis_sl` adds visible stray light, in photons per second per cm2. For SWC this is the light before the filter, and for EIS the light at the CCD. `simulation.enable_pinholes` adds light through pinholes in the SWC filter. See [Pinholes](reference/run-file-settings.md#pinholes).

## Dark current

For SWC, dark current is counted over the clear before the exposure, the exposure, and the wait to be read out, for the CCD rows of the observed window. To count it over the exposure only, as for EIS, set `readout_dark_current: False`.

## The pixels' width in wavelength

A pixel's width in wavelength changes slowly along the CCD, from 16.98 mA at 171 Angstrom to 16.86 mA at 211 Angstrom. By default a run gives every pixel the width set by `detector.wvl_res`, which is 16.9 mA. For SWC, `simulation.focal_plane_dispersion: True` takes the width where the line lands instead.
