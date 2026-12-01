# Emission measure files

An emission measure file holds a DEM or a VDEM over an image. It gives how much plasma there is at each temperature in each pixel, and for a VDEM at each velocity too. [From a DEM or VDEM](../emission/dem.md) shows how to synthesise the spectra it emits.

The easiest way to write one is in Python, with `write_emission_measure`, as [From a DEM or VDEM](../emission/dem.md#writing-an-emission-measure-file) shows. This page gives the layout, if you want to write one with any HDF5 library.

The root has a `format` attribute of `eclipse-emission-measure` and a `version` of `1`. It can also have a `source` saying where the emission measure came from. Each dataset needs a `unit` attribute that astropy can read. These are the datasets:

| Dataset | Shape | Description |
| --- | --- | --- |
| `emission_measure` | `(ny, nx, n_temperatures)`, or `(ny, nx, n_temperatures, n_velocities)` for a VDEM | The emission measure n_e^2 dh in each bin, such as in `cm-5`. It is not per kelvin or per km/s. |
| `temperature` | `(n_temperatures,)` | The centres of the temperature bins, evenly spaced in log10(T). |
| `x_edges`, `y_edges` | `(nx + 1,)`, `(ny + 1,)` | The pixel boundaries across and along the slit, evenly spaced, as lengths on the Sun or angles seen from 1 AU. |
| `velocity` | `(n_velocities,)` | The centres of a VDEM's velocity bins, increasing. A positive velocity is a redshift. A DEM has none. |
| `electron_density` | scalar, `(ny, nx)` or `(ny, nx, n_temperatures)` | The electron density the contribution functions are taken at (optional). |
| `time` | scalar | Time of the snapshot (optional). |

To read a file back, use `read_emission_measure`.
