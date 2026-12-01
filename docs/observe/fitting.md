# Fitting the lines

This page shows how the lines are fitted, and how you can change the fit. Each spectrum is fitted with a Gaussian on a flat background, or with several for a blend. The settings go in the `fitting` section of the run file.

## Several components

To fit a blend, list its lines under `components`:

```yaml
fitting:
  primary_component: 0
  constrain_positive_intensity: true
  components:
    - wavelength: 195.119 angstrom
      name: Fe XII 195.119
    - wavelength: 195.179 angstrom
      name: Fe XII 195.179
      tie_center: 0
      tie_width: 0
```

You must give at least two components. To fit a single Gaussian, leave `components` out. Each component needs its rest `wavelength`, and can have:

- `tie_center: <i>`: the same velocity as component `i`
- `tie_width: <i>`: the same width as component `i`
- `amplitude_greater_than: <i>`: a larger amplitude than component `i`
- `name`: its name in the results (default: its rest wavelength)

Here are the fits in one pixel of the active region's core:

![The measured spectrum of Fe XII in a pixel of the core, with the two fitted lines](../images/example-blend-fit.png)

The results hold every component, and you get the `primary_component` by default. [Every component of a blend](../analyse/observation.md#every-component-of-a-blend) shows how to get the others.

## A faint blend

For a faint blend, you can start at the rest wavelengths and limit the velocity and width. These settings follow [EISPAC](https://github.com/USNavalResearchLaboratory/eispac/blob/v0.99.4/eispac/data/templates/fe_12_195_119.2c.template.h5)'s constraints for Fe XII 195.119 and the faint 195.179:

```yaml
fitting:
  start: rest
  constrain_positive_intensity: true
  components:
    - wavelength: 195.119 angstrom
      velocity_limits: [-61.5 km/s, 61.5 km/s]
      width_limits: [0.0191 angstrom, 0.0510 angstrom]
    - wavelength: 195.179 angstrom
      tie_center: 0
      tie_width: 0
```

Here is the true velocity, and the velocity measured with the default start and with these settings:

![The true Doppler velocity of Fe XII 195.12 over the active region, and the velocity measured with the default start and with these settings](../images/example-doppler.png)

## Where a fit starts

A blend's fit begins from a guess for each line, and that guess can help determine which fit it ends with. `start` sets how the guess is made. It only sets where the fit begins. In the fit itself every line can move and change its width and height, unless it is tied to another line or held within limits.

The four starts differ only in where each line starts and how bright it starts:

- `search`, the default, starts all the lines shifted by the same velocity, so they keep their rest spacing, at the shift where the most light falls under them. It starts the primary at the spectrum's peak height, and every other line at 15% of it.
- `rest` starts each line at its rest wavelength, with no shift, and at the same heights as `search`. It suits a faint blend, as in the example above.
- `model` starts the lines at the heights of `search` in proportion, the primary bright and the others at 15% of it, scaled together to the overall brightness that fits best. Use it when the primary is the strongest line, for example a line with a weak or absent neighbour 1 to 2 sigma away, or a noisy blend of three lines.
- `data` starts each line at its own height, found from the spectrum, instead of at 15% of the primary. Use it for crowded windows of lines of similar brightness.

To find their starting points, `model` and `data` do a quick fit before the main one. Like `search`, they keep all the lines shifted by the same velocity. At every shift and every width, they fit the lines' heights and the background to the spectrum. This takes little time, as the shapes of the lines are fixed. The main fit then starts from the shift, width and heights that fitted best. If the quick fit gives a line no light, that line starts at 15% of the peak.

## The fit

A fit is left out of the statistics if it fails, runs past `max_iter` (default 1000), or puts the centre of any component outside the wavelength window. The run tells you how many fits failed. `backend` is `scipy` (default) or `mpfit`. `save_iterations: true` keeps every iteration, which makes the results about `n_iter` times larger.

## Which signals are fitted

By default both the DN and the photons reaching the detector are fitted. To save time, fit just one with `fit_signals: dn` or `photon` at the top level.
