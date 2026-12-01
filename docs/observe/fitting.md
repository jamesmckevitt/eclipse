# Fitting the lines

Each spectrum is fitted with a Gaussian on a flat background, or several for a blend. The settings go in `fitting`.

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

Give at least two components, or leave `components` out for one Gaussian. Each needs its rest `wavelength`, and can have:

- `tie_center: <i>`: the same velocity as component *i*
- `tie_width: <i>`: the same width as component *i*
- `amplitude_greater_than: <i>`: a larger amplitude than component *i*
- `name`: its name in the results (default: its rest wavelength)

The fits in one pixel of the active region's core:

![The measured spectrum of Fe XII in a pixel of the core, with the two fitted lines](../images/example-blend-fit.png)

The results hold every component; `primary_component` is the one given by default. See [Every component of a blend](../analyse/observation.md#every-component-of-a-blend).

## A faint blend

These follow [EISPAC](https://github.com/USNavalResearchLaboratory/eispac/blob/v0.99.4/eispac/data/templates/fe_12_195_119.2c.template.h5)'s constraints for Fe XII 195.119 and the faint 195.179:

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

The true velocity, and that measured with the default start and with these settings:

![The true Doppler velocity of Fe XII 195.12 over the active region, and the velocity measured with the default start and with these settings](../images/example-doppler.png)

## Other starts

Where a blend's fit starts decides which minimum it ends in, and no one start suits every blend. Two more values of `start` place the components by least squares.

`start: model` keeps the default's starting lines, with the primary brightest and the others fainter, and starts them at the place, width and scale where they fit the spectrum best. It is for a strong primary with weaker neighbours, such as a line with a weak or absent neighbour 1 to 2 sigma away, or a noisy blend of three lines. Where the lines are of similar brightness, use `data`.

`start: data` fits each line's amplitude and the background at every place and width, and starts from the best fit. It suits crowded windows of lines of similar brightness.

## The fit

A fit that fails, runs past `max_iter` (default 1000), or puts the centre of any component outside the wavelength window, is left out of the statistics, and the run says how many failed. `backend` is `scipy` (default) or `mpfit`. `save_iterations: true` keeps every iteration, making the results about `n_iter` times larger.

## Which signals are fitted

Both the DN and the photons reaching the detector are fitted. `fit_signals: dn` or `photon`, at the top level, fits one and saves time.
