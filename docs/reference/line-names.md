# Naming spectral lines

This page explains how to name a spectral line, and how ECLIPSE finds the line you mean. Lines are named `<Element><Stage>_<Wavelength>`, for example `Fe12_195.1190`:

- `Fe` - element symbol, capitalised as usual (`Fe`, `Si`, `S`, `O`).
- `12` - ionisation stage as an arabic numeral, in spectroscopic notation, so `Fe12` is Fe XII, not Fe XI or Fe XIII.
- `195.1190` - rest wavelength in Angstrom.

You use the same names for `--lines` in `synthesise-spectra`, for `lines` in the `synthesis:` section of a [time series](../observe/rasters.md), for `reference_line` in the instrument configuration, and for the lines in a [synthesis file](../files/synthesis.md).

## How a name is matched to a line

ECLIPSE rounds the CHIANTI wavelength of each line of the ion to as many decimals as the name has. It picks the line whose rounded wavelength equals the name's wavelength. So `Fe12_195.119` and `Fe12_195.12` both name Fe XII 195.119. If CHIANTI has only a theoretical wavelength for a line, you name it the same way, by that wavelength. If observed and theoretical lines both match, only the observed ones are used.

Sometimes several transitions match. For example, `Fe10_257.26` names a close pair of Fe X lines at 257.259 and 257.261 Angstrom. The transitions are then summed into the one line, each at its own wavelength and with its own contribution function. Which line of such a pair is brighter can depend on density, and an instrument cannot tell them apart. The velocity is measured from the line's rest wavelength. This is the wavelength of the brightest transition, which is the one whose contribution function peaks highest on the temperature and density grid. The wavelengths that matched are printed. To choose just one of them, give more digits in the name. The line is synthesised at CHIANTI's wavelength, whatever the digits of the name.

If no line of the ion matches, ECLIPSE takes the nearest line with an observed wavelength, and warns you. This can happen with a name from another line list. Theoretical wavelengths are skipped here, because many of them are weak transitions within a few mA of strong lines. ECLIPSE takes the nearest theoretical line only for an ion that has no observed lines in CHIANTI. It prints the requested and matched wavelength of every line:

```text
  Fe12_195.1190: requested 195.1190 Angstrom, matched 195.1190 Angstrom, observed (delta=0.0000 Angstrom)
```

You should check these. A large difference means that the line you meant is not in CHIANTI for that ion, and a neighbouring line was taken instead. Two names that match the same transition are refused, because the transition would be synthesised twice. A name that does not follow the pattern is refused straight away.
