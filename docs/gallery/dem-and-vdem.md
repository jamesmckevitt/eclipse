# DEM and VDEM

This example works out the differential emission measure (DEM) of a simulation, which says how much plasma there is at each temperature. It also works out the velocity DEM (VDEM), which splits the plasma by line-of-sight velocity too. We use a small made-up atmosphere seen from above, and you can put your own simulation in its place.

```python
--8<-- "docs/gallery/dem_and_vdem.py"
```

![The mean DEM of a small atmosphere, and its mean emission measure by temperature and velocity](images/dem_and_vdem.png)

A positive velocity is away from the observer, so the rising plasma here has a negative velocity. Plasma outside the temperature bins is left out of both, and plasma outside the velocity bins is left out of the VDEM.

If you have already synthesised spectra, the DEM is in the [synthesis file](../files/synthesis.md), and so is the VDEM if you used `--keep-vdem`.

[Download the script](dem_and_vdem.py) | [All examples](index.md)
