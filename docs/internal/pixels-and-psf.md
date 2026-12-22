---
search:
  exclude: true
---

# Pixels and the PSF

This page explains how `eclipse` lays a synthesis onto the detector's pixels, and where the PSF comes in.

Each detector pixel holds the mean of the scene over the area it covers. This area is the plate scale along the slit, the slit width across it, and the pixel's range of wavelengths. Each cell of the synthesis is taken to be uniform. With `psf: True`, the scene is blurred by the PSF on the synthesis's own grids, before the pixels average it. So a line narrower than a pixel keeps its place within the pixel. Each photon is counted at its own wavelength, with the telescope's throughput there, before the blur moves it. This is the same with the PSF on or off. The photon then frees the electrons that a photon of that wavelength frees. A pixel's photons therefore have a spread of energies, and its electrons vary with that spread as well as with the number of photons. The ground truth is the scene without the PSF.

The PSF along the slit and in wavelength is measured at the detector, after the slit. The telescope also blurs the image it forms on the slit, and this brings in light from either side of the slit. That blur across the slit is not in `psf_params`. For SWC, it is set by the terms of the resolution budget before the slit, which add up to 0.278 arcsec for the current estimate. To add the optics' own blur, give it as a FWHM in `telescope.psf_across_slit`:

```yaml
telescope:
  psf_across_slit: 3 arcsec
simulation:
  psf: True
```

`simulation.psf_boundary` decides what the blur brings in from beyond the edges of the atmosphere, along and across the slit:

- `replicate` (default): the Sun beyond each edge is taken to be like the cells at the edge.
- `zero`: nothing is beyond the edges, so the pixels within a PSF width of an edge come out darker.
