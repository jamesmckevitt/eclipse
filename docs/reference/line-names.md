# Naming spectral lines

Lines are named `<Element><Stage>_<Wavelength>`, for example `Fe12_195.1190`:

- `Fe` - element symbol, capitalised as usual (`Fe`, `Si`, `S`, `O`).
- `12` - ionisation stage as an **arabic** numeral, in spectroscopic notation, so `Fe12` is Fe XII, not Fe XI or Fe XIII.
- `195.1190` - rest wavelength in Angstrom.

The same names are used by `--lines` in `synthesise-spectra`, by `lines` in the `synthesis:` section of a [time series](../observe/rasters.md), by `reference_line` in the instrument configuration, and for the lines in a [synthesis file](../files/synthesis.md).

## How a name is matched to a line

ECLIPSE picks the line of that ion whose CHIANTI wavelength, rounded to as many decimals as the name has, equals the name's wavelength. So `Fe12_195.119` and `Fe12_195.12` both name Fe XII 195.119. Lines that CHIANTI has only a theoretical wavelength for are named the same way, by that wavelength. If observed and theoretical lines both match, only the observed ones are used. If several transitions match, as for the close pair of Fe X lines at 257.259 and 257.261 Angstrom that `Fe10_257.26` names, they are summed into the one line, each at its own wavelength and with its own contribution function. Which of such a pair is brighter can depend on density, and an instrument cannot tell them apart. The line's rest wavelength, from which its velocity is measured, is that of the brightest, the one whose contribution function peaks highest on the temperature and density grid. The wavelengths that matched are printed, and more digits in the name choose one of them alone. The line is synthesised at CHIANTI's wavelength, whatever the digits of the name.

If no line of the ion matches, as can happen with a name from another line list, ECLIPSE takes the nearest line with an observed wavelength, and warns. It skips theoretical wavelengths here, because many of them are weak transitions within a few mA of strong lines. Only for an ion that CHIANTI has no observed lines for does it take the nearest theoretical one. It prints the requested and matched wavelength of every line:

```text
  Fe12_195.1190: requested 195.1190 Angstrom, matched 195.1190 Angstrom, observed (delta=0.0000 Angstrom)
```

Check these. A large difference means the line you meant is not in CHIANTI for that ion, and a neighbouring one was taken instead. Two names that match the same transition are refused, since it would be synthesised twice. A name that does not follow the pattern is refused straight away.
