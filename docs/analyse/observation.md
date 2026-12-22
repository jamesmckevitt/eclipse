# Analysing an observation

<div class="glance" markdown>
<div markdown>
**You need**

A [results file](../files/results.md)
</div>
<div markdown>
**You run**

Python, with ECLIPSE's analysis functions
</div>
<div markdown>
**You get**

Each line's precision, maps, and the exposure each pixel needs
</div>
</div>

On this page you will see how precisely each line was measured, make maps, and find the exposure each pixel needs. The examples read the sweep from [Simulating an observation](../observe/simulate.md), which observes the [worked example](../worked-example.ipynb)'s active region with eight combinations of settings.

## Loading the results

First, load the results file:

```python
from eclipse import load_instrument_response_results, summary_table

results = load_instrument_response_results("run/result/muram_ar_sweep.h5")
summary_table(results)
```

`summary_table` prints the settings of every combination, and the fitted components.

## Picking a combination

To look at one combination, pick it out by its settings with `get_results_for_combination`. Name the settings as `summary_table` prints them:

```python
import astropy.units as u
from eclipse import get_results_for_combination

combination = get_results_for_combination(results, **{
    "simulation.expos": 60 * u.s,
    "simulation.slit_width": 0.4 * u.arcsec,
    "offchip_bin_slit": 2,
})
```

`get_parameter_combinations(results)` lists the settings of every combination.

## How precisely each line was measured

`analyse_fit_statistics` gives the statistics of the fits. Here we print the median standard deviation of the velocity:

```python
import numpy as np
from eclipse import analyse_fit_statistics

stats = analyse_fit_statistics(combination)
print(f"{np.nanmedian(stats['v_std']):.2f}")
```

```text
2.80 km / s
```

`analyse_fit_statistics` gives a value in each pixel of:

| Key | What it is |
| --- | --- |
| `v_first`, `w_first`, `i_first` | The velocity, width and intensity from the first Monte Carlo iteration |
| `v_mean`, `w_mean`, `i_mean` | Their means over the iterations |
| `v_std`, `w_std`, `i_std` | Their standard deviations over the iterations, which show how precisely they were measured |
| `v_true`, `w_true` | The true velocity and width |
| `v_err` | The true velocity minus the mean measured velocity |
| `failed_fits`, `n_iterations` | The number of fits that failed, and the number of iterations |

The width is the Gaussian's sigma. To get the [photon fits](../observe/fitting.md#which-signals-are-fitted) in place of the DN fits, pass `data_type="photon"`.

### Comparing combinations

To compare the combinations, loop over the sweep:

```python
from eclipse import get_parameter_combinations

for settings in get_parameter_combinations(results):
    chosen = {key: settings[key] for key in
              ("simulation.slit_width", "simulation.expos", "offchip_bin_slit")}
    stats = analyse_fit_statistics(get_results_for_combination(results, **chosen))
    print(*chosen.values(), f"{np.nanmedian(stats['v_std']):.2f}")
```

```text
0.2 arcsec 15.0 s 1 10.68 km / s
0.2 arcsec 15.0 s 2 7.05 km / s
0.2 arcsec 60.0 s 1 4.54 km / s
0.2 arcsec 60.0 s 2 3.14 km / s
0.4 arcsec 15.0 s 1 9.13 km / s
0.4 arcsec 15.0 s 2 6.13 km / s
0.4 arcsec 60.0 s 1 4.02 km / s
0.4 arcsec 60.0 s 2 2.80 km / s
```

### Every component of a blend

`list_fit_components` names the components of a [blend](../observe/fitting.md), and you pick one with `component=`:

```python
from eclipse import list_fit_components

for name in list_fit_components(combination):
    stats = analyse_fit_statistics(combination, component=name)
    print(name, f"{np.nanmedian(stats['i_mean']):.0f}")
```

```text
Fe XII 195.119 2436 DN
Fe XII 195.179 71 DN
```

## The truth

`v_true` and `w_true` are fitted to the spectra on the detector's pixels, with no noise and no PSF. `v_err` tells you how far the measured velocity is off on average, and `v_std` tells you how much it scatters.

## Maps { data-routes="mhd spectra dem" }

To make SunPy maps of a combination's results, use `create_sunpy_maps_from_combo`:

```python
from eclipse import create_sunpy_maps_from_combo

maps = create_sunpy_maps_from_combo(combination, date_obs="2026-01-01T00:00:00")
maps["velocity_std"].peek()
```

You need to give a `date_obs`, except for an EIS run with a dated calibration. These are the maps:

| Map | What it is | Unit |
| --- | --- | --- |
| `total_dn` | The first iteration's signal, summed over wavelength | DN |
| `total_photons` | The first iteration's photons arriving at the detector, summed over wavelength | photons |
| `velocity_from_fit`, `velocity_mean`, `velocity_std` | The first iteration's fitted velocity, the mean over the iterations, and the standard deviation | km/s |
| `velocity_true`, `velocity_err` | The true velocity, and the true velocity minus the mean | km/s |
| `line_width_from_fit`, `line_width_mean`, `line_width_std` | The same for the line width, the Gaussian's sigma | Angstrom |
| `intensity_from_fit`, `intensity_mean`, `intensity_std` | The same for the intensity, the fitted line's counts | DN, or photons with `data_type="photon"` |
| `failed_fits` | The number of fits that failed in each pixel | none |

`create_sunpy_maps_from_combo` also takes `data_type` and `component`. Here are the `total_dn` and `velocity_std` maps:

![The intensity of Fe XII 195.12 and how precisely its velocity is measured, over the simulated active region](../images/example-precision.png)

It can also find the exposure each pixel needs. Give it the combinations at each exposure as `exposure_time_results`. It then makes an `exposure_time` map of the shortest exposure that measures each pixel's velocity to within `precision_requirement`. Here we use [an exposure sweep](https://github.com/jamesmckevitt/eclipse/blob/master/tools/docs_examples/muram_ar_exposures.yaml):

```python
results = load_instrument_response_results("run/result/muram_ar_exposures.h5")
exposures = [get_results_for_combination(results, **{"simulation.expos": settings["simulation.expos"]})
             for settings in get_parameter_combinations(results)]
maps = create_sunpy_maps_from_combo(exposures[0], exposure_time_results=exposures,
                                    precision_requirement=5 * u.km / u.s,
                                    date_obs="2026-01-01T00:00:00")
maps["exposure_time"].peek()
```

![The shortest exposure that measures each pixel's velocity to within 5 km/s](../images/example-exposure-time.png)

## Every iteration

If you set `save_iterations: true` in the [fitting section](../observe/fitting.md#the-fit), you can look at every iteration's fit. They are in `combination["dn_fit_stats"]["iterations"]`, as `fit_data` and `failed`.

## The synthesis behind the results { data-routes="mhd dem" }

The DEM is in the [synthesis file](../files/synthesis.md). So is the emission measure by temperature and velocity, if you used `--keep-vdem`. You can read them with `read_synthesis_products`, as [this example](../emission/mhd.md#a-dem-and-vdem) shows. For a [raster](../observe/rasters.md), `results["raster"]` holds the observing plan and the cube that was observed.
