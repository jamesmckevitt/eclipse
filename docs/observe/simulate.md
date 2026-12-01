# Simulating an observation

<div class="glance" markdown>
<div markdown>
**You need**

A [synthesis file](../files/synthesis.md), or a [single intensity](#a-single-intensity)
</div>
<div markdown>
**You run**

`eclipse run`, or `eclipse observe` for this step alone
</div>
<div markdown>
**You get**

A [results file](../files/results.md) in `run/result/`
</div>
<div markdown>
**Next**

[Analysing an observation](../analyse/observation.md)
</div>
</div>

On this page you will simulate an observation of your spectra. ECLIPSE passes them through the telescope and the detector, adds noise, and fits the result as you would fit real data. It does this many times over in a Monte Carlo simulation, which gives you the spread of the fitted intensities, velocities and widths.

## Running it

To observe a synthesis, give its run file to `eclipse run`:

```bash
eclipse run ./run/input/muram_ar_sweep.yaml
```

The results go to `run/result/muram_ar_sweep.h5`.

## The run file

The top level names the instrument, the input and the number of iterations. The instrument goes in the `simulation`, `detector`, `telescope` and `filter` sections, and the fit in `fitting`. [Run file settings](../reference/run-file-settings.md) lists every setting. This run file observes the [worked example](../worked-example.ipynb)'s active region:

```yaml
instrument: SWC
synthesis_file: ./run/input/muram_ar_fe12.h5
reference_line: Fe12_195.1190
n_iter: 10
ncpu: -1
fit_signals: dn
offchip_bin_slit: [1, 2]               # swept

simulation:
  slit_width: [0.2 arcsec, 0.4 arcsec]  # swept
  expos: [15 s, 60 s]                   # swept
  psf: True
  slit_mask: True

detector:
  ccd_temperature: -60 Celsius

telescope:
  microroughness_sigma: 0.3 nm

filter:
  al_thickness: 1485 angstrom
  oxide_thickness: 95 angstrom
  mesh_throughput: 0.8

fitting:
  start: rest
  constrain_positive_intensity: true
  components:
    - wavelength: 195.119 angstrom
      name: Fe XII 195.119
      velocity_limits: [-61.5 km/s, 61.5 km/s]
      width_limits: [0.0191 angstrom, 0.0510 angstrom]
    - wavelength: 195.179 angstrom
      name: Fe XII 195.179
      tie_center: 0
      tie_width: 0
```

If you give a setting a list of values, ECLIPSE sweeps it and runs every combination, here eight. At the top level only `offchip_bin_slit` can be swept, and `psf_params`, `psf_slit_width`, `fiducial_centres` and `fiducial_lengths` take a single value. Here are four of the combinations, as the standard deviation of the velocity over the iterations:

![The velocity precision over the active region for the 0.2 and 0.4 arcsec slits, in 15 and 60 s exposures](../images/example-sweep.png)

If a setting is outside its section, or a key is misspelt, the run stops with an error.

## A single intensity { data-routes="one" }

ECLIPSE can also observe one Gaussian line of known total intensity, which you give in the run file in place of a synthesis file. All the scatter in the results then comes from the instrument, so this suits uncertainty budgets. It is also fast, because there is no synthesis. The line goes at the top level:

```yaml
instrument: SWC
uniform_intensity: 5000 erg / (s cm2 sr)   # units are required
rest_wavelength: 195.119 AA
thermal_width: 20 km/s                     # 1-sigma width, as a velocity

n_iter: 500
ncpu: -1

simulation:
  slit_width: [0.2 arcsec, 0.4 arcsec]
  expos: [5 s, 20 s, 80 s, 320 s]
  psf: True
```

You run it in the same way:

```bash
eclipse run configs/uniform.yaml
```

This gives the standard deviation of the velocity over the iterations:

![Velocity precision against exposure time for the 0.2 and 0.4 arcsec slits](../images/example-uniform.png)

With `psf: True` the line is blurred in wavelength only, because it is the same all along the slit. [Off-chip binning](#off-chip-slit-binning) works here too.

## Off-chip slit binning

`offchip_bin_slit` adds `n` pixels along the slit after they are read out. This raises the signal to noise by about `sqrt(n)`, at the cost of resolution. To compare binnings, sweep it:

```yaml
offchip_bin_slit: [1, 2, 4]
```

With the 0.4 arcsec slit and 60 s exposures, binning two pixels takes the median precision from 4.0 to 2.8 km/s:

![The velocity precision over the active region without binning and with two pixels binned](../images/example-binning.png)

## Turning the noise off

`noise: False` replaces every random draw by its mean, so one iteration is enough:

```yaml
simulation:
  noise: False

n_iter: 1
```

Here is the fitted velocity in a quiet part of the active region, with `noise: [False, True]`:

![The fitted Doppler velocity in a quiet part of the active region, without and with noise](../images/example-noise.png)
