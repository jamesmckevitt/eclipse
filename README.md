# ECLIPSE: Emission Calculation and Line Prediction for SOLAR-C EUVST

ECLIPSE (Emission Calculation and Line Prediction for SOLAR-C EUVST) predicts what the EUV spectrograph EUVST on SOLAR-C will measure, and how precisely, starting from a model of the solar atmosphere. It also models Hinode/EIS.

Contact: James McKevitt (jm2@mssl.ucl.ac.uk). ECLIPSE is open source under the [BSD 3-Clause licence](LICENSE). Forward modelling results for SOLAR-C/EUVST need the SOLAR-C SWG's approval before publication.

ECLIPSE is a SunPy affiliated package ([review](https://github.com/sunpy/sunpy.org/issues/507)).

The instrument model will be updated as EUVST is built, tested and commissioned.

[![Tests](https://github.com/jamesmckevitt/eclipse/actions/workflows/tests.yml/badge.svg)](https://github.com/jamesmckevitt/eclipse/actions/workflows/tests.yml)
[![Documentation Status](https://img.shields.io/readthedocs/solarc-eclipse/stable)](https://solarc-eclipse.readthedocs.io/)
[![PyPI](https://img.shields.io/pypi/v/eclipse.svg)](https://pypi.org/project/eclipse/)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.17543844-blue.svg)](https://doi.org/10.5281/zenodo.17543844)
[![ascl:2611.008](https://img.shields.io/badge/ascl-2611.008-blue.svg?colorB=262255)](https://ascl.net/2611.008)
[![Powered by SunPy](https://img.shields.io/badge/powered%20by-SunPy-orange.svg?style=flat)](https://sunpy.org)

The documentation, with installation and a first run, guides to synthesising spectra, simulating the instrument and analysing the results, and a worked example, is at **[solarc-eclipse.readthedocs.io](https://solarc-eclipse.readthedocs.io)**.

## Acknowledgements

The SOLAR-C/EUVST-SW instrument is an ESA-funded contribution to the JAXA-led SOLAR-C mission. The EUVST-LW (long wavelength) instrument is contributed by NASA. The ECLIPSE code is developed and maintained at Mullard Space Science Laboratory (UCL), and was made using Austrian Super Computing (ASC) infrastructure in collaboration with the University of Vienna.
