# From another code

<div class="glance" markdown>
<div markdown>
**You need**

Your code's spectra, the intensity at each wavelength in each pixel
</div>
<div markdown>
**You run**

A short Python script, with `write_synthesis`
</div>
<div markdown>
**You get**

A [synthesis file](../files/synthesis.md)
</div>
<div markdown>
**Next**

[Simulating an observation](../observe/simulate.md) or [Full-CCD frames](../observe/full-ccd-frames.md)
</div>
</div>

On this page you will write your code's spectra as a [synthesis file](../files/synthesis.md). ECLIPSE can then observe it as a [single snapshot](../observe/simulate.md), as a [time series](../observe/rasters.md#from-synthesis-files) with one file per snapshot, or in a [full-CCD frame](../observe/full-ccd-frames.md#from-your-own-spectra).

## Writing one

To write a synthesis file, put your spectra in a `Synthesis` and pass it to `write_synthesis`:

```python
import astropy.units as u
from eclipse import SpectralLine, Synthesis, edges_from_centres, write_synthesis

# intensity[y, x, wavelength] from your code, with its wavelengths and pixel centres
synthesis = Synthesis(
    lines={"Fe12_195.1190": SpectralLine(
        intensity=intensity * u.erg / (u.s * u.cm**2 * u.sr * u.AA),
        wavelength=wavelength * u.AA,
        rest_wavelength=195.119 * u.AA,
    )},
    x_edges=edges_from_centres(x * u.Mm),
    y_edges=edges_from_centres(y * u.Mm),
    source="My code, snapshot 1200",
    time=1200 * u.s,  # needed only for a time series
)
write_synthesis(synthesis, "my_code.h5")
```

The intensity can be in any unit of spectral radiance, and the wavelengths need not be evenly spaced. x runs across the slit and y along it. Both can be lengths on the Sun or angles seen from 1 AU. An entry can hold a whole window with its blends, which are then [fitted](../observe/fitting.md) together.

## Worked example with FoMo

[FoMo](https://github.com/TomVeeDee/FoMo) ([Van Doorsselaere et al. 2016](https://doi.org/10.3389/fspas.2016.00004)) synthesises optically thin lines from an MHD simulation, seen from any angle. Here we turn its output into a synthesis file.

First, make the FoMo synthesis:

```cpp
Object.setchiantifile("chiantitables/goft_table_fe_12_0195_abco.dat");
Object.setobservationtype(FoMo::Spectroscopic);
// pixels in x and y, points along the line of sight, wavelengths, and the window in m/s
Object.setresolution(128, 128, 2000, 121, 600000);
Object.render(0, M_PI);  // the viewing angles l and b: down from above, for a box with z up
```

The window of 600000 m/s reaches 300 km/s on both sides of the line. With 121 wavelengths, the points are 5 km/s apart.

Then write it as a synthesis file:

```python
import gzip

import astropy.units as u
import numpy as np
from eclipse import SpectralLine, Synthesis, edges_from_centres, write_synthesis


def read_fomo(path):
    """The points of a FoMo-C rendering: x, y, wavelength and intensity, one row each."""
    if ".txt" in str(path):
        # Seven header lines, then one line per point.
        return np.loadtxt(path, skiprows=7).T
    with (gzip.open if str(path).endswith(".gz") else open)(path, "rb") as f:
        raw = f.read()
    # The version string ends at the first "#". Then come three ints, then
    # the units, the CHIANTI table and the abundance file, each after its
    # length, and then each column in single precision.
    position = raw.index(b"#") + 1
    dim, n_points, n_vars = np.frombuffer(raw, np.int32, 3, position)
    position += 12
    for _ in range(dim + n_vars + 2):
        position += 8 + int(np.frombuffer(raw, np.int64, 1, position)[0])
    return np.frombuffer(raw, np.float32, (dim + n_vars) * n_points,
                         position).reshape(dim + n_vars, n_points).astype(float)


def fomo_synthesis(path, x_pixel, y_pixel, lambda_pixel, line, rest_wavelength):
    """A FoMo-C rendering of *line* as a Synthesis, given the resolution it was rendered with."""
    x, y, wavelength, intensity = read_fomo(path)
    shape = (y_pixel, x_pixel, lambda_pixel)  # FoMo's own order: y, then x, then wavelength
    # FoMo's image is the mirror image of the view along its line of sight,
    # so x is reversed, and negated to keep it increasing.
    x = -x.reshape(shape)[0, ::-1, 0]
    y = y.reshape(shape)[:, 0, 0]
    wavelength = wavelength.reshape(shape)[0, 0, :]
    spectra = SpectralLine(
        # FoMo labels its spectra erg cm^-2 s^-1 A^-1, but they are per
        # steradian: its CHIANTI tables include the 1/(4 pi).
        intensity=intensity.reshape(shape)[:, ::-1, :] * u.erg / (u.s * u.cm**2 * u.sr * u.AA),
        # FoMo writes single precision, so its even grids come back slightly
        # uneven; they are rebuilt from their ends.
        wavelength=np.linspace(wavelength[0], wavelength[-1], lambda_pixel) * u.AA,
        rest_wavelength=rest_wavelength,
    )
    return Synthesis(
        lines={line: spectra},
        x_edges=edges_from_centres(np.linspace(x[0], x[-1], x_pixel) * u.Mm),
        y_edges=edges_from_centres(np.linspace(y[0], y[-1], y_pixel) * u.Mm),
        source=f"FoMo, {line}",
    )


# The rest wavelength is the one on the second line of the FoMo table.
synthesis = fomo_synthesis("fomo-output.txt", x_pixel=128, y_pixel=128, lambda_pixel=121,
                           line="Fe12_195.1190", rest_wavelength=195.119 * u.AA)
write_synthesis(synthesis, "fomo.h5")
```

`read_fomo` reads FoMo's text or binary output, gzipped or not. To observe the result, give `synthesis_file: ./fomo.h5` in your run file.

## Worked example with PINTofALE

[PINTofALE](https://hea-www.harvard.edu/PINTofALE/) ([Kashyap & Drake 2000](https://ui.adsabs.harvard.edu/abs/2000BASI...28..475K)) gives one intensity per line for a DEM. If you want to observe a DEM with ECLIPSE's own atomic data, use the [DEM route](dem.md) instead. To keep PINTofALE's, turn its lines into a synthesis file, as we do here.

First, work out the intensity of every line in the window in IDL, with PINTofALE set up as usual:

```idl
; Every line in the window, with its ion balance, at n_e = 1e9 cm^-3
ff = rd_line(wrange=[194.8, 195.45], n_e=1e9, wvl=wvl, logT=logT, Z=Z, ion=ion, jon=jon)
ff = fold_ioneq(ff, Z, jon, logT=logT)

; Your DEM per kelvin [cm^-5 K^-1] at each temperature of logT
dem = 1d21 * exp(-0.5d * ((logT - 6.2d) / 0.15d)^2)

flx = lineflx(ff, 10d^logT, abs(wvl), Z, DEM=dem, /temp, abund=getabund('schmelz'), /noph)
save, file='pintofale_lines.sav', wvl, flx, Z, logT, ff, dem
```

`/temp` gives the DEM per kelvin. Without it, LINEFLX takes the DEM per unit natural log of T.

Then, in Python, spread each line over a fine wavelength grid and write the result as a synthesis file:

```python
import astropy.constants as const
import astropy.units as u
import numpy as np
from plasmapy.particles import standard_atomic_weight
from scipy.io import readsav
from scipy.special import erf
from eclipse import SpectralLine, Synthesis, write_synthesis

poa = readsav("pintofale_lines.sav")
rest = np.abs(poa["wvl"]) * u.AA  # PINTofALE marks theoretical wavelengths negative
# LINEFLX gives what each line emits into all directions: a radiance is
# that over the 4 pi steradians.
radiance = poa["flx"] / (4 * np.pi) * u.erg / (u.s * u.cm**2 * u.sr)

# Where each line forms: its emissivity times the emission measure at each
# temperature, on the grid in log T.
weight = poa["ff"] * poa["dem"] * 10.0 ** poa["logt"]  # (line, temperature)
temperature = 10.0 ** poa["logt"] * u.K
mass = u.Quantity([standard_atomic_weight(int(z)) for z in poa["z"]]).to(u.u)

# Each line is thermally broadened at every temperature it forms at, as in
# ECLIPSE's own synthesis, and integrated over each bin of a grid much finer
# than EUVST's pixels.
edges = np.arange(194.8, 195.45, 0.002) * u.AA
spectrum = np.zeros(edges.size - 1) * u.erg / (u.s * u.cm**2 * u.sr * u.AA)
for line in np.flatnonzero(poa["flx"] > 0):
    sigma = rest[line] * np.sqrt(const.k_B * temperature / mass[line]) / const.c
    z = ((edges[:, None] - rest[line]) / (np.sqrt(2) * sigma)).decompose().value
    share = weight[line] / weight[line].sum()
    profile = (0.5 * np.diff(erf(z), axis=0) * share).sum(axis=1) / np.diff(edges)
    spectrum += radiance[line] * profile

# The rest wavelength of the line to measure, exactly as PINTofALE has it. The
# line is placed at that wavelength, so a rounded value would show up as a
# Doppler shift.
measured = np.argmin(np.abs(rest - 195.119 * u.AA))

# A DEM has no structure on the sky, so the spectrum is laid over a patch
# a few slit widths across.
n = 20
synthesis = Synthesis(
    lines={"Fe12_195.1190": SpectralLine(
        intensity=np.tile(spectrum, (n, n, 1)),
        wavelength=0.5 * (edges[1:] + edges[:-1]),
        rest_wavelength=rest[measured],
    )},
    x_edges=np.arange(n + 1) * 0.1 * u.arcsec,
    y_edges=np.arange(n + 1) * 0.1 * u.arcsec,
    source="PINTofALE, Gaussian DEM",
)
write_synthesis(synthesis, "pintofale.h5")
```

To observe it, give `synthesis_file: ./pintofale.h5` in your run file.
