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

## Other starts

Where a blend's fit starts decides which minimum it ends in. No one start suits every blend, so `start` has two more values. Both place the components by least squares.

`start: model` keeps the default's starting lines, with the primary brightest and the others fainter. It starts them at the place, width and scale where they fit the spectrum best. Use it for a strong primary with weaker neighbours, such as a line with a weak or absent neighbour 1 to 2 sigma away, or a noisy blend of three lines. Where the lines are of similar brightness, use `data` instead.

`start: data` fits each line's amplitude and the background at every place and width, and starts from the best fit. Use it for crowded windows of lines of similar brightness.

## The fit

A fit is left out of the statistics if it fails, runs past `max_iter` (default 1000), or puts the centre of any component outside the wavelength window. The run tells you how many fits failed. `backend` is `scipy` (default) or `mpfit`. `save_iterations: true` keeps every iteration, which makes the results about `n_iter` times larger.

## Which signals are fitted

By default both the DN and the photons reaching the detector are fitted. To save time, fit just one with `fit_signals: dn` or `photon` at the top level.
