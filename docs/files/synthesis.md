# Synthesis files

A synthesis file holds the spectra leaving the Sun in each pixel. You can make one with [ECLIPSE](../emission/mhd.md) or with [another code](../emission/other-codes.md#writing-one). This page describes the file and how to read it.

## What one holds

The root has a `format` of `eclipse-synthesis`, a `version` of `1` and an optional `source`. Each dataset has a `unit` attribute. These are the datasets:

| Dataset | Shape | What it holds |
| --- | --- | --- |
| `x_edges` | `(nx + 1,)` | The pixel boundaries across the slit, evenly spaced |
| `y_edges` | `(ny + 1,)` | The pixel boundaries along the slit, evenly spaced |
| `time` | scalar | The snapshot's time, for a time series |
| `lines/<name>/intensity` | `(ny, nx, n_wavelength)` | The spectral radiance at each pixel and wavelength |
| `lines/<name>/wavelength` | `(n_wavelength,)` | The wavelengths, increasing |
| `lines/<name>/rest_wavelength` | scalar | The wavelength the line's Doppler shifts are measured from |

Each group under `lines` is named as `reference_line` names it, and can hold a whole window with its blends. With `--continuum`, ECLIPSE's own files also hold `continuum_<from>-<to>` groups, and with `--band` one `band_<from>-<to>` group. They also hold a `synthesis` group of intermediate results. This has each pixel's emission measure by temperature and velocity only if you synthesised with `--keep-vdem`.

The intensity can be in any unit of spectral radiance, such as `erg / (s cm2 sr Angstrom)` or `ph / (s cm2 sr nm)`. The wavelengths may be unevenly spaced, as long as the spacing changes gradually. x runs across the slit and y along it. Both can be lengths on the Sun or angles seen from 1 AU.

## Reading one

To read a synthesis file, use `load_synthesis`. It reads the spectra, and also what the synthesis worked out on the way, such as the DEM and the settings:

```python
import eclipse

data = eclipse.load_synthesis("./run/input/muram_ar_fe12.h5")
fe12_195 = data["line_cubes"]["Fe12_195.1190"]   # indexed [y, x, wavelength]
dem = data["dem_map"]                            # indexed [y, x, log T]
```

If the wavelengths are uneven, use `read_synthesis`, which reads just the spectra. `read_synthesis_products` reads everything else.
