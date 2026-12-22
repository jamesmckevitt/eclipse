# Full-CCD frames

<div class="glance" markdown>
<div markdown>
**You need**

An [atmosphere file](../files/atmosphere.md), an [emission measure file](../files/emission-measure.md) or a [synthesis file](../files/synthesis.md)
</div>
<div markdown>
**You run**

`eclipse frame`
</div>
<div markdown>
**You get**

A [frame file](../files/frame.md) in `run/result/`
</div>
<div markdown>
**Next**

[Analysing a full-CCD frame](../analyse/frame.md)
</div>
</div>

On this page you will make a full-CCD frame. This is what the SW camera reads out at one slit position, from both CCDs, with prescan and overscan. The frame holds the spectra of a synthesis file.

![On the left, Fe XII 195.12 over the active region, with the slit and its fiducials marked; on the right, what both CCDs read out at that slit position](../images/example-slit-and-frame.png)

## From an MHD simulation { data-routes="mhd" }

To make a frame from your simulation, write a [run file](../run-files.md#a-full-ccd-frame) with an `atmosphere` and a `frame:` section. Here we call it `slit_core.yaml`:

```yaml
instrument: SWC
atmosphere: muram_ar_1160000.h5

simulation:
  slit_width: 0.4 arcsec
  expos: 60 s
  psf: True
  slit_mask: True

frame:
  slit_position: 0 arcsec
  continuum: True
```

Then make the frame:

```bash
eclipse frame slit_core.yaml
```

This synthesises the band under the slit and writes the frame to `run/result/slit_core_frame.h5`. The first time, working out the band's lines takes a few hours. They are then kept in a [band lines file](../files/band-lines.md). An `emission_measure` works [the same way](../emission/dem.md#a-full-ccd-frame).

## From your own spectra { data-routes="spectra" }

If you have your own spectra, name them with `synthesis_file` instead. The frame then holds that file's spectra as they are:

```yaml
instrument: SWC
synthesis_file: my_spectra.h5

simulation:
  expos: 60 s

frame:
  slit_position: 0 arcsec
```

## The band's spectrum { data-routes="mhd dem" }

You can also synthesise the band yourself. `synthesise-spectra --band` synthesises every line between two wavelengths as one spectrum. The whole image can take tens of gigabytes, so `--image-x` keeps only a strip of it:

```bash
synthesise-spectra --atmosphere muram_ar_1160000.h5 --continuum \
  --band "169 Angstrom" "213.5 Angstrom" --image-x "-1 Mm" "1 Mm"
```

Make sure `--vel-lim` is wide enough for the fastest flows.

## From Python

In Python, `full_ccd_frame` makes a frame and `write_full_frame` writes it:

```python
import astropy.units as u
from eclipse import full_ccd_frame, write_full_frame

frame = full_ccd_frame("run/input/muram_ar_band.h5", slit_position=0 * u.arcsec,
                       exposure=60 * u.s, slit_width=0.4 * u.arcsec, slit_mask=True)
write_full_frame(frame, "frame.h5")
```

To take the slit width, PSF, noise and stray light from a `Simulation` instead, pass `sim=Simulation(...)`.

`vis_sl` adds visible stray light, in photons per second per cm2 before the filter, just as `simulation.vis_sl` does in a run. During the exposure it falls evenly on every pixel of the rows the baffle leaves lit, from 170.0 to 212.3 Angstrom. Without a shutter, it also falls on each pixel while the CCD is cleared and read out, and is carried down the columns with the EUV light. Each detected visible photon frees one electron. The stray light is in the DN. It is not in `photons` or the photon wavelengths, which hold only the EUV light.

To read out only some rows, give them as `windows=[(400, 520)]`. This shortens the read-out and its smear. `windows_from_wavelengths` in `eclipse.readout` gives the rows that cover ranges of wavelength. To compare two frames that differ only in their light, such as with and without the shutter, give both `common_random_numbers=True`. Then seed NumPy with the same value before each one.

## How a frame differs from a simulated observation

A full-CCD frame and a simulated observation model the instrument in slightly different ways:

| Effect | `eclipse` run | Full-CCD frame |
| --- | --- | --- |
| Pinholes in the filter | with `simulation.enable_pinholes` | not modelled |
| Visible stray light | with `simulation.vis_sl` | with `simulation.vis_sl`, on the lit rows, and during the clear and read-out without a shutter |
| Dark current read out | its own rows | every row |
| Wavelength of each pixel | `detector.wvl_res`, or the focal plane's with `simulation.focal_plane_dispersion` | the focal plane's dispersion |
| The gap between the CCDs | not modelled | no rows from 198.26 to 199.51 Angstrom |
| Rows outside the 170.0 to 212.3 Angstrom band | lit | dark |
| Smear without a shutter | refused | modelled |
| Charge left behind by each transfer | not modelled | modelled, with approximate noise |
| Prescan and overscan | none | both |
