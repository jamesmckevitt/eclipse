# DEM and VDEM

This example works out the differential emission measure (DEM) of a simulation, which says how much plasma there is at each temperature. It also works out the velocity DEM (VDEM), which splits the plasma by line-of-sight velocity too. We use the core of the MURaM active region in the [worked example](../worked-example.ipynb), whose first two steps download the simulation and write its [atmosphere file](../files/atmosphere.md). The file holds the plasma more than 1 Mm above the photosphere, and reading it takes about 10 GB of memory. To use your own simulation, give its atmosphere file instead.

```python
--8<-- "docs/gallery/dem_and_vdem.py"
```

![The mean DEM of the core of an active region, and its mean emission measure by temperature and velocity](images/dem_and_vdem.png)

A positive velocity is away from the observer, a redshift. Plasma outside the temperature bins is left out of both, and plasma outside the velocity bins is left out of the VDEM.

If you have already synthesised spectra, the DEM is in the [synthesis file](../files/synthesis.md), and so is the VDEM if you used `--keep-vdem`.

[Download the script](dem_and_vdem.py) | [All examples](index.md)
