# Band lines files

A band lines file holds the contribution function of every CHIANTI line in a band. It is used for a [full-CCD frame](../observe/full-ccd-frames.md) of the whole band. `synthesise-spectra --band` keeps one, and reads it back for later syntheses. You can also write one with `write_band_lines` and read it with `read_band_lines`.

The root has a `format` attribute of `eclipse-band-lines` and a `version` of `1`. It also has the attributes `band` (in Angstrom), `abundance` and `hdf5_dbase_root`. The datasets `logT_grid` and `logN_grid` hold the grids. Under `ions` there is a group for each ion. It holds the ion's `name`, `atom`, `stage` and `mass` as attributes. It also holds the datasets `wavelength` (Angstrom), `observed`, `temperatures` (indices into the grid) and `g`. `g` is shaped `(n_lines, n_densities, n_temperatures)`, in `erg cm3 / s`.
