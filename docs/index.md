---
hide:
  - toc
---

<div class="home-aside" markdown>
![The ECLIPSE logo](images/logo/eclipse-logo-transparent.svg)

Maintained at UCL Mullard Space Science Laboratory for <span class="nowrap">SOLAR-C</span>. Contact: James McKevitt (jm2@mssl.ucl.ac.uk). Open source under the [BSD 3-Clause licence](https://github.com/jamesmckevitt/eclipse/blob/master/LICENSE). Forward modelling results for <span class="nowrap">SOLAR-C/EUVST</span> need the <span class="nowrap">SOLAR-C</span> SWG's approval before publication.

ECLIPSE is a [SunPy affiliated package](https://sunpy.org/affiliated/#current-packages:~:text=ECLIPSE).
</div>

# ECLIPSE

**E**mission **C**alculation and **Li**ne **P**rediction for **S**OLAR-C **E**UVST

ECLIPSE predicts what the EUV spectrograph EUVST on SOLAR-C will measure, and how precisely. You can start from a model of the solar atmosphere, or from spectra you have made yourself. ECLIPSE also models Hinode/EIS.

The instrument model will be updated as EUVST is built, tested and commissioned.

<div class="install" markdown>
Install with

```bash
pip install eclipse
```

</div>

ECLIPSE runs on Python 3.11 to 3.14. It will run on Python 3.15 once it is supported by h5py.

If ECLIPSE contributed to a publication, please cite both:

- [McKevitt et al. (2026), PASJ 78, 1524](https://academic.oup.com/pasj/article/78/4/1524/8731000)
- [The DOI for the version of the code you used](https://zenodo.org/search?q=parent.id%3A17543844&f=allversions%3Atrue&l=list&p=1&s=10&sort=version).

## Where to start

<div class="guide slim-steps four" data-v="3" data-fade-links data-global-route markdown>

<div class="have-bar" markdown>
<p class="have-question">What do you have?</p>
<div class="have-buttons" markdown>
[:material-circle-medium: A single intensity](#){ .have-button data-have="one" }
[:material-chart-bell-curve: A synthetic spectrum](#){ .have-button data-have="spectra" }
[:material-cube-outline: An MHD simulation](#){ .have-button data-have="mhd" }
[:material-chart-histogram: A DEM or VDEM](#){ .have-button data-have="dem" }
</div>
</div>

<div class="rows" markdown>
<div></div>
<div class="files three" markdown>

<div class="file" data-id="output" data-from="" data-to="spectra" data-have="spectra" markdown>
:material-file-code-outline:{ .ficon } **Your code's output**
<span>Spectra from your own code.</span>
</div>

<div class="file" data-id="atmosphere" data-from="" data-to="mhd" data-have="mhd" markdown>
:material-database-outline:{ .ficon } [**Atmosphere file**](files/atmosphere.md)
<span>Your simulation's temperature, density and velocity, saved in ECLIPSE's format.</span>
</div>

<div class="file" data-id="measure" data-from="" data-to="dem" data-have="dem" markdown>
:material-chart-histogram:{ .ficon } [**Emission measure file**](files/emission-measure.md)
<span>How much plasma there is at each temperature, and at each velocity for a VDEM.</span>
</div>

</div>
<div></div>
<div class="links short"><svg viewBox="0 0 100 40" preserveAspectRatio="none">
<path data-from="output" data-to="spectra" d="M16.67 0 L16.67 40"/>
<path data-from="atmosphere" data-to="mhd" d="M50 0 L50 40"/>
<path data-from="measure" data-to="dem" d="M83.33 0 L83.33 40"/>
</svg></div>
<div class="label" data-tier="1"><span class="step">1</span>Making emission</div>
<div class="tier three" markdown>

<div class="box card" data-tier="1" data-id="spectra" data-route="spectra" data-to="obs frame" markdown>

### Another code's spectra

Use spectra you have made with another code, optically thin or thick.

[From another code](emission/other-codes.md){ data-routes="spectra" }
{: .card-links }

</div>

<div class="box card" data-tier="1" data-id="mhd" data-route="mhd" data-to="obs frame" markdown>

### An MHD simulation

ECLIPSE works out the optically-thin spectra your 3D simulation emits.

[From an MHD simulation](emission/mhd.md){ data-routes="mhd" }
{: .card-links }

</div>

<div class="box card" data-tier="1" data-id="dem" data-route="dem" data-to="obs frame" markdown>

### A DEM or VDEM

ECLIPSE works out the optically-thin spectra from your emission measure.

[From a DEM or VDEM](emission/dem.md){ data-routes="dem" }
{: .card-links }

</div>

</div>
<div class="divider"></div>
<div></div>
<div class="links short"><svg viewBox="0 0 100 40" preserveAspectRatio="none">
<path data-from="spectra" data-to="synth" d="M16.67 0 C16.67 20 50 20 50 40"/>
<path data-from="mhd" data-to="synth" d="M50 0 L50 40"/>
<path data-from="dem" data-to="synth" d="M83.33 0 C83.33 20 50 20 50 40"/>
</svg></div>
<div></div>
<div class="files four" markdown>

<div class="file" data-id="one" data-route="one" data-from="" data-to="obs" data-have="one" markdown>
:material-circle-medium:{ .ficon } [**A single intensity**](observe/simulate.md#a-single-intensity)
<span>A line's intensity, wavelength and width.</span>
</div>

<div class="file c23" data-id="synth" data-from="spectra mhd dem" data-to="obs frame" data-have="spectra mhd dem" markdown>
:material-file-document-outline:{ .ficon } [**Synthesis file**](files/synthesis.md)
<span>The spectra in each pixel.</span>
</div>

</div>
<div></div>
<div class="links short"><svg viewBox="0 0 100 40" preserveAspectRatio="none">
<path data-from="one" data-to="obs" d="M12.5 0 C12.5 20 25 20 25 40"/>
<path data-from="synth" data-to="obs" d="M50 0 C50 20 25 20 25 40"/>
<path data-from="synth" data-to="frame" d="M50 0 C50 20 75 20 75 40"/>
</svg></div>
<div class="label" data-tier="2"><span class="step">2</span>Observing emission</div>
<div class="tier four" markdown>

<div class="box card c12" data-tier="2" data-id="obs" data-to="analysis" markdown>

### Simulate an observation

Observe the spectra through the telescope and detector, add noise and fit the lines.

[Simulating an observation](observe/simulate.md) [Rasters and sit-and-stares](observe/rasters.md){ data-routes="mhd spectra" } [Fitting the lines](observe/fitting.md)
{: .card-links }

</div>

<div class="box card c34" data-tier="2" data-id="frame" data-to="frameview" markdown>

### Make a full-CCD frame

Everything both CCDs read out at one slit position.

[Full-CCD frames](observe/full-ccd-frames.md){ data-routes="spectra mhd dem" }
{: .card-links }

</div>

</div>
<div class="divider"></div>
<div></div>
<div class="links short"><svg viewBox="0 0 100 40" preserveAspectRatio="none">
<path data-from="obs" data-to="results" d="M25 0 L25 40"/>
<path data-from="frame" data-to="framefile" d="M75 0 L75 40"/>
</svg></div>
<div></div>
<div class="files four" markdown>

<div class="file c12" data-id="results" data-from="obs" data-to="analysis" markdown>
:material-file-chart-outline:{ .ficon } [**Results file**](files/results.md)
<span>The fitted observations and ground truth.</span>
</div>

<div class="file c34" data-id="framefile" data-from="frame" data-to="frameview" markdown>
:material-file-image-outline:{ .ficon } [**Frame file**](files/frame.md)
<span>Readout from both CCDs in DN.</span>
</div>

</div>
<div></div>
<div class="links short"><svg viewBox="0 0 100 40" preserveAspectRatio="none">
<path data-from="results" data-to="analysis" d="M25 0 L25 40"/>
<path data-from="framefile" data-to="frameview" d="M75 0 L75 40"/>
</svg></div>
<div class="label" data-tier="3"><span class="step">3</span>Analysing results</div>
<div class="tier four" markdown>

<div class="box card c12" data-tier="3" data-id="analysis" markdown>

### Analyse an observation

See the maps of intensity, velocity, and line width, and the instrument's measurement precision and required exposure times.

[![The Fe XII intensity as synthesised, the measured intensity, the measured velocity and its precision](images/example-stages.png) :material-fullscreen:{ .zoom-mark }](images/example-stages.png){ .zoom title="Show full size" }

[Analysing an observation](analyse/observation.md)
{: .card-links }

</div>

<div class="box card c34" data-tier="3" data-id="frameview" markdown>

### Analyse a full-CCD frame

See the full CCD readout.

[![The slit over the active region, and what both CCDs read out through it](images/example-slit-and-frame.png) :material-fullscreen:{ .zoom-mark }](images/example-slit-and-frame.png){ .zoom title="Show full size" }

[Analysing a full-CCD frame](analyse/frame.md){ data-routes="spectra mhd dem" }
{: .card-links }

</div>

</div>

</div>

</div>

