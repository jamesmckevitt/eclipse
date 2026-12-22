# Results files

This page describes the results file that `eclipse` writes to `run/result/<config name>.h5`. It holds:

- The first iteration's signals, in DN and in photons
- Each fitted component's first fit in each pixel, by name, with the mean and standard deviation of its intensity, velocity and width over the iterations, and the number of fits that failed
- The truth to compare against, which is the fit to the spectra on the detector's pixels with no noise and no PSF, weighted as the DN fits are
- The noise-free spectra on the detector's pixels that the truth is fitted to, in `cube_reb_dict`. They are keyed by slit width in arcsec and binning (with the exposure time and repeat for a time series), followed by the value in SI units of any swept setting that changes them, such as `detector.wvl_res`. `cube_reb_combinations` lists the combinations each one belongs to.
- Whether the fits were weighted, as `fit_weighted`
- The settings (`Detector`, `Telescope`, `Simulation`) of each combination
- The version of ECLIPSE and the git commit that made them

To read the results, use `load_instrument_response_results`, as [Analysing an observation](../analyse/observation.md) shows.
