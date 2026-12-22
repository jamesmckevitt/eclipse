---
search:
  exclude: true
---

# Reading out without a shutter

This page shows how to simulate what the SW camera records without its shutter. The camera has a mechanical shutter that keeps the CCDs dark while a frame is cleared and read. Without it, or if it does not close, light keeps falling on the chip the whole time. Each packet of charge then picks up light from every row it is moved through on its way to the serial register. So a bright line also shows up faintly in other rows. During the read-out, the packets of the rows beyond the line pass through it on their way to the register. During the clear before the exposure, the packets that end up in the rows between the line and the register pass through it too. `eclipse.readout` models this smear.

There is no configuration key for it, only a Python API. That's because the read-out depends on the window layout of a particular observation, which the configuration file does not describe.

## The focal plane

The two CCDs sit side by side along the dispersion, with their serial registers on the outer edges. So a row is one wavelength, and the columns of a row run along the slit. Charge is moved along the dispersion. Rows are counted from the register. Row 0 is the outermost row of each CCD, and row 2047 is at the edge where the two CCDs meet.

`Detector_SWC` in `eclipse.config` describes the camera itself, which is its CCDs' format and pixels, its shutter and its read-out timing. The `detector` section of a configuration file sets it. The two classes below take those settings from a detector with `from_detector`. When you make them on their own, they use its defaults. Here we make the focal plane of the default camera:

```python
import astropy.units as u
from eclipse.config import Detector_SWC
from eclipse.readout import FocalPlane_SWC

det = Detector_SWC()
fp = FocalPlane_SWC.from_detector(det)          # the same as FocalPlane_SWC() for the default camera

fp.wavelength(0, "left")                        # 163.55 A, the outermost row
fp.row_of_wavelength(195.119 * u.Angstrom)      # ('left', 1861.7)
fp.lit_rows("right")                            # (1290, 2047)
fp.row_edges("left")                            # 2049 wavelengths, for binning a spectrum onto rows
```

The wavelength of each row comes from a quadratic fitted to the focal plane positions in RSC-2022021C. The spacing changes along the chip, from 17.0 mA per row at the short-wavelength end to 16.8 at the long one. A single spacing of 16.9, taken from the middle, would put a line up to about seven rows out at the ends.

The wavelength scale, `dispersion`, and the settings below belong to the detector, `Detector_SWC`, and `from_detector` takes them from it. You can also give them to `FocalPlane_SWC` directly.

- `wavelength_offset`: added to every row's wavelength, for a wavelength calibration of the camera as built or in flight. The design positions are good to about a row. But the camera's alignment to the beam is quoted at +/-0.79 Angstrom, which is some 47 rows.
- `lit_band`: the wavelengths between which light reaches the chip. Outside them a baffle blocks the beam. This leaves 380 dark rows on the left CCD and 1290 on the right. Charge from the lit rows is moved across all of them.
- `slit_image_tilt`: how far a line moves along the dispersion between the middle of the slit and its ends. By default a line falls on the same row all along the slit, so the `column` argument these methods take makes no difference. To model the shift the optical design shows, about two rows from end to end, pass `MEASURED_SLIT_IMAGE_TILT`:

```python
from eclipse.config import MEASURED_SLIT_IMAGE_TILT

tilted = FocalPlane_SWC.from_detector(Detector_SWC(slit_image_tilt=MEASURED_SLIT_IMAGE_TILT))
tilted.row_of_wavelength(195.119 * u.Angstrom, column=1904)   # ('left', 1863.3)
```

!!! warning "The dark rows are an assumption, not a measurement"

    The drawings do not give the baffle's dimensions, only that its edge is within a few rows of the band limits. `lit_rows` is therefore uncertain by about four rows on the left CCD and seven on the right. The real vignetting is also gradual rather than a step.

## The read-out

`ReadoutSequence` describes how a frame is read out. Here we read out only the rows between 194.9 and 195.3 Angstrom, without the shutter:

```python
from eclipse.readout import ReadoutSequence, windows_from_wavelengths

windows = windows_from_wavelengths(fp, [(194.9 * u.Angstrom, 195.3 * u.Angstrom)])
sequence = ReadoutSequence.from_detector(det, windows=windows, shutter=False)

sequence.line_read_time       # 545 us, the register read of one row
sequence.readout_duration(2048)
```

A frame is cleared, exposed, then read row by row. Rows inside a window are read through the serial register. The rest are dumped through the dump drain, which only takes the time of a row transfer.

The shutter, the timing and the register layout are the camera's, so they come from the detector:

- `shutter`: `True` keeps the chip dark outside the exposure, which is what an instrument run assumes. A configuration file with `shutter: false` is refused. `False` is the case this module is for, so `from_detector` also takes it as an argument.
- `row_transfer_time`: 15 us by default, and can be changed in flight.
- `pixel_period`, `serial_prescan`, `serial_overscan`: the register read, 50 + 1024 + 16 samples per output at 500 ns. The 1024 image pixels are half the detector's columns. Each output reads one half of the register. Both scans can be set between 0 and 200 in flight.
- `parallel_overscan_rows`: rows moved and read after the last image row. Without a shutter they hold the smear, because their charge crosses the whole lit area on the way out, and little else. They therefore measure the smear almost directly.
- `cte_parallel`, `cte_serial`: the charge transfer efficiency of a row transfer and of a transfer along the serial register, 0.999993 by default. See [Charge left behind](#charge-left-behind).

The windows and the clear belong to an observation, so you give them to `from_detector`:

- `windows`: the ranges of rows to read, including both ends. An empty list reads every row.
- `dump_rows`: the row transfers that clear the image area before the exposure. The default clears a whole CCD. A frame here always starts from an empty chip. So with fewer transfers, the charge that a partial clear would leave behind is missing, and ECLIPSE warns you about it.

!!! warning "One row timeline covers both CCDs"

    The front-end electronics (FEE) clock the two CCDs together, so a row wanted on either CCD is read on both. Window rows are therefore just row numbers, with no CCD. A window placed for a line on one CCD also slows the read-out of the other.

## Putting light on it

`eclipse.frame` turns a spectrum into the photons per second that each row receives. It uses the same radiometric equation as the rest of ECLIPSE. But it integrates the radiance between each row's edges, rather than multiplying it by one pixel's bandwidth. That matters here, because the rows are not evenly spaced and a frame spans the whole band. Here we lay one line onto the rows of the left CCD:

```python
from eclipse.config import Detector_SWC, Telescope_EUVST
from eclipse.frame import photons_from_lines, thermal_width

telescope, det, slit = Telescope_EUVST(), Detector_SWC(), 0.4 * u.arcsec
width = thermal_width(192.030 * u.Angstrom, 1.8e7 * u.K, 55.845 * u.u)     # Fe XXIV where it forms

rows = photons_from_lines(fp, "left", telescope, slit,
                          [192.030] * u.Angstrom,
                          [5.3e4] * u.erg / (u.s * u.cm**2 * u.sr), [width],
                          det=det, spectral_psf="quadrature").to_value(1 / u.s)
```

- `photons_from_lines`: a list of lines, each a Gaussian with the given 1-sigma width, as the Sun emits it. Each line is integrated between the rows' edges, so its total is kept wherever it falls.
- `photons_from_spectrum`: a spectrum already on a wavelength grid, such as a continuum, integrated between the rows' edges by the trapezium rule.
- Both take a `column`, for a focal plane with the slit image tilt switched on. Both give zero in the rows the baffle keeps dark, unless you pass `lit_only=False`.
- Given `spectral_psf` and `det`, both blur the light as they lay it onto the rows, with the same spectral PSF that a synthesis through the same slit gets. A line narrower than a row then keeps its place within the row. The PSF includes the slit's image, so it widens with the slit. It is 2.54 rows (FWHM) for the 0.2 arcsec slit and 3.35 for the 0.4 arcsec one. `spectral_psf` is `"quadrature"` or `"convolution"`, as in the configuration file. A line just off the chip, such as one in the gap between the two CCDs, still reaches the edge rows through the PSF.
- `apply_spectral_psf` is deprecated. It blurs the rows after the light is laid on them, which moves a narrow line toward the middle of its row.

`expose` then takes the photon rate reaching each pixel. It returns the photons a frame records, from the exposure and the smear together:

```python
import numpy as np
from eclipse.readout import expose

rate = np.repeat(rows[:, np.newaxis], fp.n_columns, axis=1)   # the same along the slit

frame = expose(rate, 1.0 * u.s, sequence)       # photons, including the parallel overscan rows
```

The frame has `parallel_overscan_rows` more rows than the image area. With a shutter, the smear is zero and those rows hold only the charge [left behind](#charge-left-behind) by the last image rows.

`dark_current_time` gives how long each packet collects dark current, which is the time it spends in the image area. For an image row, that is its part of the clear, the exposure, and the wait while the rows before it are read. For a parallel overscan row, it is the time it takes to cross the chip during the read-out. It is the same with a shutter as without one, and longest for the rows read last.

`detect` and `digitise` in `eclipse.frame` take the frame through the same detector stages as the rest of ECLIPSE, to electrons and then to DN. A full-band frame also needs a dark current time for each row, and photon energies for each pixel. That's because a 170 A photon frees a quarter more electrons than a 212 A one. Without a shutter, a pixel holds photons from every row its charge crossed, so they have a spread of energies. `expose_with_wavelengths` works this out. Alongside the photons, it exposes the rate weighted by the photon energy, and by its square. It then gives each pixel the wavelengths of the mean and root mean square energies of its photons. The first sets the electrons the photons free, and the second sets how far those spread. Here we take a frame through to DN:

```python
from eclipse.frame import detect, digitise, expose_with_wavelengths
from eclipse.readout import dark_current_time

wavelength = fp.wavelength(np.arange(fp.n_rows), "left")
frame, mean, rms = expose_with_wavelengths(rate, wavelength, 1.0 * u.s, sequence)

photons = np.random.poisson(frame)
electrons = detect(photons, mean, dark_current_time(1.0 * u.s, sequence, fp.n_rows), det,
                   rms_wavelength=rms)
dn = digitise(electrons, det)
```

The Poisson draw is exact only for perfect transfers. [Charge left behind](#charge-left-behind) says what it leaves out.

## Charge left behind

No transfer moves all of a packet's charge. Each transfer moves a fraction of it, called the charge transfer efficiency. The rest stays in the well the packet left, where the packet behind picks it up. So charge trails behind bright rows, towards the rows read after them, and is lost from the bright rows themselves. The CCD specification asks for an efficiency above 0.999993 at -60 C at the start of the mission (SOLC-EUVST-MSSL-SP-0001 v1.4 CCD-4.5.1), and this is the default. The design reports give 0.99999 as typical for both directions (SOLC-EUVST-MSSL-RP-0007 v1.2 Table 6-1). The charge of the far rows makes about 2,000 transfers to reach the register. At 0.999993, about 1.4 percent of it therefore arrives in later packets. To use other efficiencies, give them to the detector:

```python
det = Detector_SWC(cte_parallel=0.99999, cte_serial=0.99999)
sequence = ReadoutSequence.from_detector(det, shutter=False)
frame = expose(rate, 1.0 * u.s, sequence)
```

Every electron is taken to be left behind independently, with the same chance at every transfer. Charge collected at row `x`, during the clear, the exposure or the read-out, has `x + 1` row transfers to go. `transfer_probabilities` gives the probability that it arrives `k` packets late, which is `C(x + k, k) * cte**(x + 1) * (1 - cte)**k`. `expose`, `smear_photons` and `dark_current_time` weight everything a packet collects by those probabilities. This includes the charge of packets that the clear sends into the dump drain, some of which ends up in the first rows read. Along the serial register, each half is read from its own end through the prescan. A pixel `j` image pixels from the end of its half then has `serial_prescan + j + 1` transfers to go, and what it leaves behind trails towards the middle of the register. This needs every column of the frame, to know each column's distance from its output. What the last image pixels of each half leave behind arrives in the serial overscan samples. `expose_serial_overscan` gives these samples, and `full_ccd_frame` writes them there. Dark charge is carried along the register in the same way. The dark current is the same in every column of a row, so `serial_dark_shares` gives each sample's share of its row's dark charge.

`expose` gives the mean. A frame drawn from it with `np.random.poisson` has the right mean. But its noise leaves out how the charge left behind varies from frame to frame. `expose_variance` gives each pixel's variance with this included. A pixel that receives a fraction `P` of a charge `Q` gets `P**2` of its variance and `P * (1 - P)` of its mean.

An instrument run does not model charge transfer and takes both efficiencies as 1. It refuses a configuration file that sets either to anything but 1 or the default.

## What is not modelled

- **Blooming.** A saturated pixel's charge spills along the column, the same direction as the smear. The CCDs have no anti-blooming. Their full well, `Detector_SWC.full_well`, is 150 ke- (typical in non-inverted mode; 80 ke- at the least). This is below the 182 ke- the FEE accepts, so in a flare a pixel fills before the digitiser does. ECLIPSE does not clip or spill charge at the full well. You can use the full well to find which pixels a frame would saturate.
- **The shutter in motion.** The shutter takes about 30 ms to open and the same to close, and light falls during both.
- **Vignetting shape.** The edge of the illuminated area is treated as a step.
- **Dark current in the serial register.** A packet collects dark current while it is in the image area, not while it is read.
- **Traps.** Charge is left behind in the same fraction whatever the packet holds. Real losses come from traps in the silicon. They take a larger fraction of a small packet than of a large one. There are also fewer of them once a packet's own charge, or a background such as the smear, has filled them. The traps that radiation damage adds in flight are not modelled either.
- **Charge still in the register after the overscan.** Each row is read from an empty serial register, so charge that would only arrive with the next row is left out. `ReadoutSequence` warns when this is more than 1e-6 of the last image pixel's charge. With the camera's 16 overscan samples it is far below that for any `cte_serial` of 0.999 or more.
