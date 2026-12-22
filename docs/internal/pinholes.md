---
search:
  exclude: true
---

# Pinhole stray light

A pinhole is a defect in the aluminium filter. It lets through visible light, which the filter would otherwise block, and EUV without the filter's attenuation. ECLIPSE models both, for filter engineering rather than for science runs. The EUV a pinhole lets through is the light that the filter blocked from each photon, at the photon's own wavelength. This matters on the filter's edge near 170 A. Pinholes are modelled for SWC only, and any pinhole setting stops an EIS run with an error.

## Configuration

To add two pinholes to a run:

```yaml
instrument: SWC

pinhole_sizes: [1 um, 5 um]                               # diameters
pinhole_positions: [0.25, 0.5]                            # fraction along the slit, 0 to 1
pinhole_wavelengths: [195.119 Angstrom, 184.537 Angstrom] # where each pinhole sits along the dispersion

simulation:
  enable_pinholes: True
  vis_sl: 3.0e16 photon / (s * cm^2)    # before the filter; about 81 photons per pixel per second after it
```

The pinhole lists have one entry per pinhole, so they must be the same length. `pinhole_wavelengths` places each pinhole along the dispersion, at the place on the SW focal plane where light of that wavelength lands at the slit centre. This decides which lines its light falls on. A pinhole at a line's wavelength sits on that line, and one far from it adds little or nothing to its window. If you leave out `pinhole_wavelengths`, every pinhole is at the middle of the spectral window.

`pinhole_positions_spectral` still works, but is deprecated. It is a fraction of the observed line's own spectral window, from 0 to 1, not of the detector. So it puts a pinhole at the same place next to every line. It cannot be given with `pinhole_wavelengths`.
