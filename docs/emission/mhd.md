# From an MHD simulation

<div class="glance" markdown>
<div markdown>
**You need**

An [atmosphere file](../files/atmosphere.md), written from your simulation
</div>
<div markdown>
**You run**

`eclipse run`, or `eclipse synthesise` for this step alone
</div>
<div markdown>
**You get**

A [synthesis file](../files/synthesis.md) in `run/input/`
</div>
<div markdown>
**Next**

[Simulating an observation](../observe/simulate.md) or [Full-CCD frames](../observe/full-ccd-frames.md)
</div>
</div>

This page shows how to synthesise the spectra your MHD simulation emits. ECLIPSE adds up the emission measure along each line of sight, by temperature and velocity. It then multiplies it by each line's contribution function from CHIANTI, which it gets through [fiasco](https://fiasco.readthedocs.io/). The plasma is taken to be optically thin.

## A minimal run

To synthesise lines from your simulation, name the atmosphere file and the lines in a [run file](../run-files.md):

```yaml
instrument: SWC
atmosphere: ./data/muram_ar.h5        # the simulation to synthesise

synthesis:
  lines: [Fe12_195.1190]              # the first is the reference line, unless one is given
  crop_z: [0 Mm, 20 Mm]
```

Then run the synthesis on its own:

```bash
eclipse synthesise job.yaml
```

The synthesis is written to `run/input/job.h5`. In the `synthesis:` section you can give any of the [options below](#command-line-options), with underscores in place of dashes.

## The atmosphere file

You first write your simulation as an [atmosphere file](../files/atmosphere.md). It holds the simulation's temperature, its mass or electron density, its velocities and its cell edges. The cubes are indexed `[z, y, x]`, with z pointing up.

### Electron density

If the file has an `electron_density`, it is used as it is. A `proton_density` is divided by CHIANTI's ratio of protons to electrons at each cell's temperature, which is the ratio the contribution functions use. Otherwise ECLIPSE divides the mass density by the mass per electron. It works this out from `--abundance` for a fully ionised plasma (about 1.16 u for coronal abundances), or you can give it with `--mass-per-electron`.

## Cropping and downsampling

To synthesise only part of the box, use `--crop-x`, `--crop-y` and `--crop-z`. Each keeps a range of the box, in the file's coordinates. `--downsample N` keeps every N-th cell, and makes each one as big as the N cells it replaces.

## Seen from a position on the disk

By default you see the box from straight above. `--position` instead puts the box's centre at a helioprojective x and y, and `--rotation` turns it about the vertical. For example:

```bash
synthesise-spectra --atmosphere atmosphere.h5 --lines Fe12_195.1190 \
  --position "600 arcsec" "-200 arcsec"
```

The line of sight is then slanted. The atmosphere file needs the velocity along each axis the line of sight leans along. The box is taken to repeat sideways, unless you give `--no-wrap`.

### The curved surface

With `--curvature`, the box is laid on the curved surface, and each column points along its own vertical. This needs `velocity_x`, `velocity_y` and `velocity_z`:

```bash
synthesise-spectra --atmosphere atmosphere.h5 --lines Fe12_195.1190 \
  --position "600 arcsec" "-200 arcsec" --curvature
```

## From the command line

You can also synthesise without a run file, with `synthesise-spectra`:

```bash
synthesise-spectra --atmosphere ./data/atmosphere.h5 --lines Fe12_195.1190 \
  --crop-z "0 Mm" "20 Mm" --output-dir ./run/input
```

### Command line options

**Input and output:**

- `--config`: A [run file](../run-files.md) to take the settings from; options given here override it
- `--atmosphere`: The [atmosphere file](../files/atmosphere.md)
- `--emission-measure`: In place of `--atmosphere`, an [emission measure file](dem.md)
- `--output-dir`: Where to write the synthesis file (default: `./run/input`)
- `--output-name`: The synthesis file's name (default: `synthesised_spectra.h5`)
- `--keep-vdem`: Also keep each pixel's emission measure by temperature and velocity, which is often larger than the spectra (default: off)

**Lines and abundances:**

- `--lines`: The lines, named as in [Naming spectral lines](../reference/line-names.md), for example `--lines Fe12_195.1190 Fe12_195.1790`
- `--band`: In place of `--lines`, every line between two wavelengths, for a [full-CCD frame](../observe/full-ccd-frames.md#the-bands-spectrum)
- `--band-step`: The band's wavelength spacing (default: `"0.002 Angstrom"`)
- `--band-lines`: Where to keep the band's lines (default: `band_lines.h5` in the output directory)
- `--abundance`: The CHIANTI abundance set (default: `sun_coronal_2021_chianti`)
- `--electron-density`, `--pressure`: With `--emission-measure`, the density or electron pressure to take the contribution functions at
- `--continuum`: Also synthesise the continuum (default: off)
- `--n-workers`: Workers for the contribution functions, as processes for the ions and threads within each (default: `0`, every CPU)
- `--hdf5-dbase-root`: Another CHIANTI database for fiasco to read
- `--goft-temperature-chunk`: Temperatures to compute at a time, to use less memory

**Velocity grid:**

- `--vel-res`: The velocity bins' spacing (default: `"5.0 km/s"`)
- `--vel-lim`: How far the bins reach either side of zero (default: `"300.0 km/s"`); faster plasma is left out, with a warning

**Viewing direction:**

- `--integration-axis`: The axis to look along (default: `z`, from above): `x` from +x, `y` from -y, or a sign for the other side, such as `-x`
- `--position`: The helioprojective x and y of the box's centre; see [Seen from a position on the disk](#seen-from-a-position-on-the-disk)
- `--rotation`: With `--position`, turn the box about the vertical, from x pointing west towards north
- `--projection`: With `--position`, `two-step` (default) or `exact`, which is slower
- `--curvature`: With `--position`, lay the box on the [curved surface](#the-curved-surface)
- `--no-wrap`: With `--position`, do not take the box to repeat sideways

**Cropping and the image:**

- `--crop-x`, `--crop-y`, `--crop-z`: The range to keep along each axis, for example `--crop-z "0 Mm" "20 Mm"`
- `--image-x`: Keep only the image between two positions across the slit

**Processing:**

- `--downsample`: Keep every N-th cell (default: `1`)
- `--precision`: `float32` or `float64` (default: `float64`)
- `--mass-per-electron`: The mass per free electron in u; see [Electron density](#electron-density)

## Running it faster

For a first test, we recommend that you downsample or crop the box. `--precision float32` uses less memory.

## Worked examples

### A MURaM active region

The [worked example](../worked-example.ipynb) takes you through writing an atmosphere file from a MURaM active region and synthesising it.

### A DEM and VDEM

On the way to the spectra, ECLIPSE works out the differential emission measure (DEM) of each pixel, which says how much plasma there is at each temperature. It is kept in the [synthesis file](../files/synthesis.md). With `--keep-vdem`, the file also keeps the velocity DEM (VDEM), which splits the plasma by line-of-sight velocity too.

The VDEM of a whole box can be very large, so here we take only the core of the active region above:

```bash
synthesise-spectra --atmosphere muram_ar_1160000.h5 --lines Fe12_195.1190 \
  --crop-x "-10 Mm" "10 Mm" --crop-y "-10 Mm" "10 Mm" \
  --mass-per-electron 1.19 --precision float32 --keep-vdem \
  --output-name muram_ar_vdem.h5
```

The DEM and VDEM do not depend on the line you choose. To read them, use `read_synthesis_products`:

```python
import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from eclipse import read_synthesis_products

data = read_synthesis_products("run/input/muram_ar_vdem.h5",
                               keys=["dem_map", "em_tv", "logT_grid", "vel_grid"])
logT = data["logT_grid"]
velocity = data["vel_grid"].to_value(u.km / u.s)
dem = data["dem_map"]    # [y, x, log T], in cm^-5 per unit log10(T)
vdem = data["em_tv"]     # [y, x, log T, velocity], in cm^-5 in each bin
```

The DEM is per unit log10(T), so we divide it by T ln(10) to have it per kelvin. Then we plot the mean of each over the pixels:

```python
dem_per_K = dem.mean(axis=(0, 1)) / (10**logT * np.log(10))
mean_vdem = vdem.mean(axis=(0, 1))

fig, axes = plt.subplots(1, 2, figsize=(8, 3.5), layout="constrained")
axes[0].step(logT, dem_per_K, where="mid")
axes[0].set_yscale("log")
axes[0].set_xlabel("log10(T / K)")
axes[0].set_ylabel("DEM [cm^-5 K^-1]")
image = axes[1].pcolormesh(logT, velocity, mean_vdem.T,
                           norm=LogNorm(mean_vdem.max() / 1e6, mean_vdem.max()))
axes[1].set_xlabel("log10(T / K)")
axes[1].set_ylabel("Velocity [km/s]")
fig.colorbar(image, ax=axes[1], label="Emission measure [cm^-5]")
plt.show()
```

![The mean DEM of the active region's core, and its mean emission measure by temperature and velocity](../images/example-dem.png)

A positive velocity is away from the observer, so it is a redshift. For one pixel, use `dem[row, column]` and `vdem[row, column]` in place of the means. The temperatures run from log10(T) = 4 to 9, and plasma outside them is left out. The VDEM also leaves out plasma faster than `--vel-lim`.

### A Bifrost quiet Sun

Here we synthesise the enhanced-network run `en024048_hion` of [Carlsson et al. (2016)](https://doi.org/10.1051/0004-6361/201527226). It is on [Hinode SDC Europe](https://sdc.uio.no/search/simulations) as one FITS file per variable, in SI units. Names starting with `lg` hold log10 values, and the cell heights are in the first extension. First, download snapshot 385:

```bash
for variable in lgtg lgr lgne uz; do
  curl -O https://sdc.uio.no/vol/simulations/en024048_hion/atmos/BIFROST_en024048_hion_${variable}_385.fits
done
```

Then write it as an atmosphere file:

```python
import astropy.units as u
import numpy as np
from astropy.io import fits
from eclipse import Atmosphere, write_atmosphere, edges_from_centres

def variable(name, snapshot=385):
    with fits.open(f"BIFROST_en024048_hion_{name}_{snapshot}.fits") as hdul:
        return hdul[0].data, hdul[0].header, hdul[1].data  # cube (nz, ny, nx), header, z centres in Mm

lgtg, header, z = variable("lgtg")
lgr, _, _ = variable("lgr")
lgne, _, _ = variable("lgne")
uz, _, _ = variable("uz")

nz, ny, nx = lgtg.shape
x = (header["CRVAL1"] + (np.arange(nx) + 1 - header["CRPIX1"]) * header["CDELT1"]) * u.Mm
y = (header["CRVAL2"] + (np.arange(ny) + 1 - header["CRPIX2"]) * header["CDELT2"]) * u.Mm

atmosphere = Atmosphere(
    temperature=10.0 ** lgtg.astype(np.float64) * u.K,
    mass_density=10.0 ** lgr.astype(np.float64) * u.kg / u.m**3,
    electron_density=10.0 ** lgne.astype(np.float64) * u.m**-3,
    velocity_z=uz * u.m / u.s,
    x_edges=edges_from_centres(x), y_edges=edges_from_centres(y),
    z_edges=edges_from_centres(z * u.Mm),
    time=header["ELAPSED"] * u.s,
    source="Bifrost en024048_hion snapshot 385, Hinode SDC Europe",
)
write_atmosphere(atmosphere, "bifrost_385.h5")
```

The box starts 2.4 Mm below the surface, so we crop it to the part that emits as we synthesise it:

```bash
synthesise-spectra --atmosphere bifrost_385.h5 --lines Fe09_171.0730 \
  --crop-z "0 Mm" "20 Mm" --output-dir ./run/input
```
