# Instrument sources

This page gives the default of each instrument setting, and the document it comes from. The settings themselves are described in [Run file settings](run-file-settings.md).

RSC numbers are SOLAR-C documents, and SOLC-EUVST-MSSL numbers are documents of the SW camera. TASI-SCE-SSS-0001 and EUVST-CNR-REQ-001 are the requirements of the slit assembly. RSC-2022021C is the optical design summary of March 2025, for design version 20230909. MSSL/SLB-EIS numbers are documents of the EIS camera. The EIS Software Notes come with SolarSoft, in `hinode/eis/doc/eis_notes`. The Marconi test sheets, DAS547806AS-2 issue 2, are those of the long wavelength CCD, 00443-12-1, and the short, 00443-12-07.

## EUVST telescope and optics

<!-- SWC settings: sources and plain defaults are written by tools/update_instrument_sources.py; see CONTRIBUTING.md -->

| Setting | Default | Source |
| --- | --- | --- |
| `telescope.D_ap` | 0.28 m | RSC-2022021C, Optical Design Summary: entrance pupil 280 mm |
| Half the aperture feeding the SW channel, set in the code | 0.5 | RSC-2022035C, Sec. 5.1, where half of the grating is for the short wavelengths and half for the long |
| `telescope.microroughness_sigma` | 0.6 nm | RSC-2022035C, Sec. 5.2.1, the current best estimate, from a coated engineering model. SOLC-EUVST-MSSL-RP-0005 v1.0, Table 6-1, gives the specification, 0.3 nm |
| `telescope.pm_table` | packaged table | RSC-2022035C, Table 1, the current best estimate, unchanged from RSC-2022035A |
| `telescope.grating_table` | packaged table | RSC-2022035C, Table 1, the current best estimate, unchanged from RSC-2022035A |
| `telescope.psf_params`, through `telescope.field_of_view` | 0.423 arcsec along the slit for the default 280 x 280 arcsec field (0.195 and 0.161 for the smaller fields); 43.00 mA in wavelength with the 0.2 arcsec slit | RSC-2022021C |
| `telescope.psf_slit_width` | 0.2 arcsec, the slit the spectral PSF above is given for | RSC-2022021C, Appendix A.2 |
| `telescope.psf_across_slit` | none, so only the budget terms below across the slit | The expected blur in the scan direction is 0.278 arcsec, from the terms before the slit in RSC-2022033B rev. B, Table 3-1, rows 2 to 6 and 20. `telescope.resolution_budget` applies them. No document gives what the optical design adds in this direction, so by default nothing is added for it |
| `telescope.resolution_budget` | `current_estimate` | RSC-2022033B rev. B (28 Oct 2025), Tables 3-1 and 4-1 |
| `telescope.pointing_jitter` | none, so the budget's 0.110 arcsec, or no jitter with `resolution_budget: none` | RSC-2022033B rev. B, Table 3-1 row 20 |
| `simulation.slit_width` | 0.2 arcsec; the slits are 0.2, 0.4, 0.8 and 1.6 arcsec wide | RSC-2022021C |
| `telescope.slit_length` | 280 arcsec | EUVST-CNR-REQ-001 v4.72, R-SA-GEO-30, 3.80 mm; TASI-SCE-SSS-0001 issue 1, R-SA-SYS-REQ-1160, gives an earlier 4.07 mm |
| `telescope.fiducial_centres`, `telescope.fiducial_lengths` | -70 and +25 arcsec; 0.8 arcsec, 1.6 arcsec for the widest slit | TASI-SCE-SSS-0001 issue 1, R-SA-SYS-REQ-1170; EUVST-CNR-REQ-001 v4.72, R-SA-GEO-40; direction from RSC-2022020A, RSC-2022021C, RSC-2023006A and NAOJ-TI-21015d |

## EUVST filter

<!-- SWC settings: sources and plain defaults are written by tools/update_instrument_sources.py; see CONTRIBUTING.md -->

| Setting | Default | Source |
| --- | --- | --- |
| `filter.al_thickness`, `filter.oxide_thickness` | 1485 and 95 Angstrom | SOLC-EUVST-MSSL-SP-0008 v1.0, a 1500 Angstrom film. McKevitt et al. (2026), PASJ, 78, 1524, Sec. 2.3.5.1, takes 1 per cent of it as oxide and adds 40 Angstrom of oxide on each side. Powell (1993), Proc. SPIE, 1848, 503, gives a few tens of Angstrom to about 150 Angstrom of oxide in total on aluminium filters |
| `filter.c_thickness` | 40 Angstrom | RSC-2022035C, Sec. 5.2.1, the current best estimate of the contamination, 20 Angstrom on each side |
| `filter.mesh_throughput` | 0.8 | SOLC-EUVST-MSSL-RP-0005 v1.0, Table 6-1, about 80 per cent open, from bars of 41 micron every 391 micron. SOLC-EUVST-MSSL-RP-0007 v1.2, Table 6-2, gives 80 per cent, and its effective area in Sec. 7.1.3 uses 0.81 |
| `filter.al_table`, `filter.oxide_table`, `filter.c_table`, `filter.table_thickness` | packaged tables for 1000 Angstrom layers | Henke filter transmission calculator (henke.lbl.gov) |

## EUVST-SW detector

<!-- SWC settings: sources and plain defaults are written by tools/update_instrument_sources.py; see CONTRIBUTING.md -->

| Setting | Default | Source |
| --- | --- | --- |
| `detector.pix_size`, `detector.n_rows`, `detector.n_columns` | 13.5 micron, 2048 by 2048 | SOLC-EUVST-MSSL-SP-0001 v1.4 |
| `detector.plate_scale_angle` | 0.159 arcsec per pixel | RSC-2022021C: 0.0118 arcsec per micron |
| `detector.wvl_res` | 16.9 mA per pixel | RSC-2022021C: 1.253 mA per micron at the chief ray |
| `detector.ccd_gap` | 1 mm | SOLC-EUVST-MSSL-RP-0007 v1.2, Sec. 7.1; RSC-2022021C |
| `detector.ccd_temperature` | -60 Celsius | SOLC-EUVST-MSSL-RP-0005 v1.0, Table 6-1, which gives below -45 Celsius as the operating range. SOLC-EUVST-MSSL-RP-0007 v1.2, Sec. 5.5.2.1, gives a goal of -50 to -60 Celsius |
| `detector.qe_euv` | 0.76 | RSC-2022035C, Table 1, the current best estimate from 194 to 208 Angstrom. By default the value at each wavelength is taken from `detector.qe_euv_table`. SOLC-EUVST-MSSL-SP-0001 v1.4 CCD-4.5.3 requires more than 0.71 |
| `detector.qe_euv_table` | packaged table | RSC-2022035C, Table 1, the current best estimate, 0.78 at 170 Angstrom to 0.75 at 216 Angstrom |
| `detector.qe_vis` | 0.61 | Teledyne e2v CCD42-40 BSI datasheet, 1B300000-A1A version 1 (January 2024), page 3, the typical curve for an enhanced, uncoated CCD in non-inverted mode, read at 600 nm. SOLC-EUVST-MSSL-SP-0001 v1.4 CCD-4.1.1 and CCD-4.5.2 specify this type of CCD, and SOLC-EUVST-MSSL-RP-0013 v1.1, Sec. 10.3.1, gives about 0.6 |
| `detector.read_noise_rms` | 11 electrons | SOLC-EUVST-MSSL-RP-0007 v1.2, Table 6-1, the CCD's maximum at 500 kHz, also used in SOLC-EUVST-MSSL-RP-0005 v1.0, Table 9-1. SOLC-EUVST-MSSL-SP-0001 v1.4 CCD-4.7.1 requires 6 electrons rms of the CCD, and SOLC-EUVST-MSSL-TR-0008 v1.0, Table 6-4, measured about 9 electrons from the engineering model electronics |
| `detector.gain_e_per_dn` | 2.78 electrons per DN | SOLC-EUVST-MSSL-RP-0012 v2.0, Table 5-5, the design value |
| `detector.dark_current_293k` | 20000 electrons per pixel per second | SOLC-EUVST-MSSL-SP-0001 v1.4 CCD-4.7.3 (requirement). MSSL is testing the CCDs, and this will be updated when the test report is issued |
| Dark current against temperature, set in the code | the 293 K value times 122 T^3 exp(-6400/T), held at its 198 K value below 198 K | Teledyne e2v CCD42-40 BSI datasheet, 1B300000-A1A version 1 (January 2024), for the law. MSSL's tests of the CCDs, whose report is not yet issued, confirm it down to 198 K |
| `detector.full_well` | 150000 electrons | Teledyne e2v CCD42-40 BSI datasheet, 1B300000-A1A version 1 (January 2024); SOLC-EUVST-MSSL-SP-0001 v1.4 CCD-4.6.1 requires more than 100000, typically 150000. SOLC-EUVST-MSSL-RP-0007 v1.2, Table 6-1, gives 75000 typical for the image area |
| `detector.max_dn` | 65535 DN | SOLC-EUVST-MSSL-RP-0012 v2.0, Table 5-5: a 16-bit converter |
| `detector.shutter` | true | SOLC-EUVST-MSSL-RP-0007 v1.2, Sec. 6.1.2: the SW CCD uses a mechanical shutter |
| `detector.filter_distance` | 250 mm | SOLC-EUVST-MSSL-RP-0005 v1.0, Sec. 6.5, about 250 mm. The two documents differ, as SOLC-EUVST-MSSL-RP-0007 v1.2, Sec. 7.4.1, gives 244.22 mm nominal |
| `detector.row_transfer_time` | 15 us | SOLC-EUVST-MSSL-RP-0007 v1.2, Table 5-11, whose read-out times follow from it |
| `detector.pixel_period` | 500 ns | SOLC-EUVST-MSSL-RS-0002 v2.0 |
| `detector.serial_prescan`, `detector.serial_overscan` | 50 and 16; each settable from 0 to 200 | SOLC-EUVST-MSSL-RP-0007 v1.2, Table 5-11, whose read-out times follow from them. SOLC-EUVST-MSSL-RS-0002 v2.0 gives the range |
| `detector.parallel_overscan_rows` | 16 | SOLC-EUVST-MSSL-RP-0003 v1.4, Sec. 5.4.1, which gives 2064 rows, 16 more than the image |
| `detector.cte_parallel`, `detector.cte_serial` | 0.999993 | SOLC-EUVST-MSSL-SP-0001 v1.4 CCD-4.5.1, the least allowed at -60 Celsius at the start of the mission. SOLC-EUVST-MSSL-RP-0007 v1.2, Table 6-1, gives 0.99999 as typical |

## EUVST-SW focal plane

These settings are used by [full-CCD frames](../observe/full-ccd-frames.md). A run uses them only at their defaults.

<!-- SWC settings: sources and plain defaults are written by tools/update_instrument_sources.py; see CONTRIBUTING.md -->

| Setting | Default | Source |
| --- | --- | --- |
| `detector.dispersion` | quadratic in position along the dispersion | Fitted to RSC-2022021C: the detector edges, the focal plane centre, the chief ray and the ray-traced line positions |
| `detector.lit_band` | 170.0 to 212.3 Angstrom | The required range, RSC-2022021C REQ-103 and SOLC-EUVST-MSSL-RP-0007 v1.2, Table 7-2. No document gives the baffle's edges, so where the band stops to within a row or two is a modelling choice |
| `detector.wavelength_offset` | 0 Angstrom; the alignment of the camera to the beam is known to +/-0.79 Angstrom | SOLC-EUVST-MSSL-RP-0007 v1.2, page 45 |
| `detector.slit_image_tilt` | none; measured as a drift along the dispersion of 0.991 f + 0.605 f^2 rows, where f is the angle along the slit over 140 arcsec | Off by default, as no document gives it. The measured tilt is from the ray-traced spots in the SW footprint figure of RSC-2022021C, where a row is about a quarter of a pixel of the figure |
| Clear and read-out sequence, set in the code | dump, exposure, row-by-row read with windows | SOLC-EUVST-MSSL-SP-0001 v1.4, SOLC-EUVST-MSSL-RS-0002 v2.0, SOLC-EUVST-MSSL-ICD-0003 v3.1 |

## Detector material and visible light

<!-- SWC settings: sources and plain defaults are written by tools/update_instrument_sources.py; see CONTRIBUTING.md -->

| Setting | Default | Source |
| --- | --- | --- |
| `detector.fano_factor` | 0.115, for silicon | Ramanathan and Kurinsky (2020), Phys. Rev. D, 102, 063026. Alig et al. (1980), Phys. Rev. B, 22, 5565, give 0.113 +/- 0.005 |
| `detector.pair_energy_300k`, `detector.pair_energy_slope` | 3.66 eV and -0.00048 eV per K, for silicon | Scholze et al. (1998), J. Appl. Phys. 84, 2926, for photons of 50 to 1500 eV; slope of -0.0131 per cent per K from Lowe and Sareen (2007), Nucl. Instrum. Methods A 576, 367 |
| `filter.visible_decade_thickness` | 172.6 Angstrom, so visible light falls by a factor 10 per 172.6 Angstrom of aluminium, times the mesh | From the optical constants of McPeak et al. (2015), ACS Photonics, 2, 326, at 600 nm. They give 172 to 174 Angstrom from 400 to 650 nm |
| `simulation.pinhole_visible_wavelength` | 600 nm | A modelling choice, a wavelength within the visible range |

## Hinode/EIS

<!-- EIS settings: sources and plain defaults are written by tools/update_instrument_sources.py; see CONTRIBUTING.md -->

| Setting | Default | Source |
| --- | --- | --- |
| `telescope.calibration` | `ground` | Pre-flight MSSL calibration, April 2007 (EIS Software Note 2 v0.8; Lang et al. 2006, Applied Optics, 45, 8689). `dz2013` is from Del Zanna (2013), A&A, 555, A47, `warren2014` from Warren, Ugarte-Urra and Landi (2014), ApJS, 213, 11, and `dz2025` from Del Zanna et al. (2025), arXiv:2308.06609 |
| `telescope.psf_params` | 3 pixels FWHM | EIS Software Note 8 v1.0 (Ugarte-Urra 2016), Sec. 6 |
| `detector.qe_euv` | 0.64 | EIS Software Note 2 v0.8, Sec. 2.5 |
| `detector.qe_vis` | 0.65 | Marconi test sheets DAS547806AS-2 of the EIS flight CCDs (2002), 0.61 to 0.65 at 500 and 650 nm |
| Dark current against temperature, set in the code | the 293 K value times 1.14e6 T^3 exp(-9080/T), held at its 198 K value below 198 K | Teledyne e2v CCD42-40 BSI datasheet, 1B300000-A1A version 1 (January 2024), for a CCD of the same type as EIS's (advanced inverted mode). The 198 K limit is the one from MSSL's tests of the EUVST-SW CCDs, whose report is not yet issued |
| `detector.read_noise_rms` | 14.427 electrons | 2.29 DN times 6.3 electrons per DN, as in eispac (Weberg et al. 2023, JOSS, 8, 4914), measured with the shutter closed. EIS Software Note 1 v3.8, Sec. 4, gives a dark current error of 2.24 to 2.37 DN for the four CCD quadrants. On the ground, MSSL measured 9.9 to 13.9 electrons with the camera (MSSL/SLB-EIS/TN032.01), and the CCDs alone gave 6.3 to 8.2 electrons at 500 kHz (Marconi test sheets DAS547806AS-2, 2002) |
| `detector.gain_e_per_dn` | 6.3 electrons per DN | eis_cal in SolarSoft, since April 2007, and eispac (Weberg et al. 2023, JOSS, 8, 4914). EIS Software Note 2 v0.8, Sec. 2.5, gives an earlier value of 6.93 |
| `detector.dark_current_293k` | 178.5 electrons per pixel per second | Marconi test sheets DAS547806AS-2 of the EIS flight CCDs (2002), the mean of the 178 and 179 measured on the two CCDs at 20 Celsius. The Teledyne e2v CCD42-40 BSI datasheet, 1B300000-A1A version 1 (January 2024), gives 250 as typical of the type |
| `detector.wvl_res` | 22.317 mA per pixel | eis_cal in SolarSoft, for the short wavelength CCD. It gives 22.332 mA for the long |
| `detector.plate_scale_angle` | 0.9978 arcsec per pixel | Watanabe and the EIS Team (2007), Plasma Fusion Res., 2, S1011, Table 1, 13.53 micron per arcsec at the CCD, for pixels of 13.5 micron |
| `detector.max_dn` | 16383 DN | EIS Software Note 1 v3.8, Sec. 3.1, the top of EIS's 14-bit range |
| `detector.ccd_temperature` | -40 Celsius | EIS Software Note 6 v3, Sec. 4, which gives its thresholds for warm and hot pixels at 233 K. In flight the CCDs were typically at -46 to -36 Celsius from 2007 to 2011 (Bradley, Variations in dark current for the Hinode EIS instrument, MSSL, July 2011) |
| `detector.pix_size` | 13.5 micron | MSSL/SLB-EIS/SP010.05, EIS Read-Out Electronics Analogue Design Specification |
