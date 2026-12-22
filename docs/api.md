# API reference

This page lists the functions and classes of the `eclipse` package. You can import everything here from `eclipse`, such as `from eclipse import monte_carlo`. The exceptions are the synthesis functions, which are in `eclipse.synthesis` and `eclipse.continuum`. [Other quick examples](gallery/index.md) shows some of them in use.

## The instrument

::: eclipse.Telescope_EUVST

::: eclipse.AluminiumFilter

::: eclipse.Detector_SWC

::: eclipse.Telescope_EUVST_LW

::: eclipse.Detector_LW

::: eclipse.Telescope_EIS

::: eclipse.Detector_EIS

::: eclipse.Simulation

::: eclipse.eis_effective_area

::: eclipse.spatial_psf_fwhm

::: eclipse.across_slit_fwhm

::: eclipse.spectral_psf_fwhm

::: eclipse.spectral_line_spread

## Running the simulation

::: eclipse.monte_carlo

::: eclipse.simulate_once

::: eclipse.create_uniform_intensity_cube

::: eclipse.load_atmosphere

::: eclipse.main

## The steps of the simulation

These are the steps `simulate_once` takes, in order.

::: eclipse.apply_exposure

::: eclipse.intensity_to_photons

::: eclipse.add_telescope_throughput

::: eclipse.photons_to_pixel_counts

::: eclipse.apply_focusing_optics_psf

::: eclipse.apply_euv_pinhole_diffraction

::: eclipse.sample_photon_arrivals

::: eclipse.to_electrons

::: eclipse.add_visible_stray_light

::: eclipse.add_pinhole_visible_light

::: eclipse.to_dn

::: eclipse.add_poisson

::: eclipse.airy_disk_pattern

## Fitting

::: eclipse.FitConfig

::: eclipse.FitComponent

::: eclipse.fit_cube_gauss

::: eclipse.velocity_from_fit

::: eclipse.width_from_fit

::: eclipse.analyse

## Analysing the results

::: eclipse.load_instrument_response_results

::: eclipse.summary_table

::: eclipse.get_parameter_combinations

::: eclipse.get_results_for_combination

::: eclipse.list_fit_components

::: eclipse.analyse_fit_statistics

::: eclipse.create_sunpy_maps_from_combo

## Atmosphere files

::: eclipse.Atmosphere

::: eclipse.write_atmosphere

::: eclipse.read_atmosphere

::: eclipse.describe_atmosphere_file

::: eclipse.edges_from_centres

## Emission measure files

An emission measure file holds a DEM or VDEM over an image, which `synthesise-spectra --emission-measure` synthesises. [From a DEM or VDEM](emission/dem.md) shows how to write and use one.

::: eclipse.EmissionMeasure

::: eclipse.write_emission_measure

::: eclipse.read_emission_measure

## Synthesis files

::: eclipse.Synthesis

::: eclipse.SpectralLine

::: eclipse.write_synthesis

::: eclipse.read_synthesis

::: eclipse.load_synthesis

::: eclipse.read_synthesis_products

::: eclipse.write_line_cubes

::: eclipse.convert_synthesis_pickle

## Synthesising spectra

::: eclipse.synthesis.compute_goft_fiasco

::: eclipse.synthesis.compute_dem

::: eclipse.synthesis.build_em_tv

::: eclipse.synthesis.line_of_sight_velocity

::: eclipse.synthesis.interpolate_g_on_dem

::: eclipse.synthesis.synthesise_spectra

::: eclipse.synthesis.create_atmosphere_ndcube

::: eclipse.synthesis.create_line_cube

::: eclipse.continuum.compute_continuum_fiasco

::: eclipse.continuum.continuum_spectra

::: eclipse.continuum.continuum_windows

## Every line in a band

These handle every line in a band, for a full-CCD frame of the whole band. The lines' contribution functions are kept in a file. From an emission measure, they give the spectrum of the band.

::: eclipse.band_contribution_functions

::: eclipse.band_spectra

::: eclipse.BandLines

::: eclipse.IonLines

::: eclipse.write_band_lines

::: eclipse.read_band_lines

## Full-CCD frames

A full-CCD frame covers both SW CCDs at one slit position, and holds the spectra of a synthesis file. `FocalPlane_SWC` gives the wavelength each row records, and `ReadoutSequence` describes how a frame is read out. By default `full_ccd_frame` takes the focal plane from the detector. It always takes the read-out from the detector. [Full-CCD frames](observe/full-ccd-frames.md) shows how to make a frame.

::: eclipse.full_ccd_frame

::: eclipse.FullFrame

::: eclipse.write_full_frame

::: eclipse.FocalPlane_SWC

::: eclipse.ReadoutSequence

## Results files

::: eclipse.convert_results_pickle

## Units and coordinates

::: eclipse.wl_to_vel

::: eclipse.vel_to_wl

::: eclipse.angle_to_distance

::: eclipse.distance_to_angle

## Deprecated

These warn you when called, and will be removed in a future release. Each can still be imported from the same place as before.

::: eclipse.frame.apply_spectral_psf

::: eclipse.get_dem_data_from_results
