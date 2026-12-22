# Common random numbers

This example compares runs that differ in one setting, here the CCD temperature. If you give the runs the same random numbers, most of their noise cancels, so the differences come from the setting. These are [common random numbers](https://en.wikipedia.org/wiki/Variance_reduction#Common_Random_Numbers_%28CRN%29). To use them, seed NumPy with the same value before each run. Then draw what differs between the runs by [inverse-transform sampling](https://en.wikipedia.org/wiki/Inverse_transform_sampling). Use `dark_current_inverse_transform` for the dark current, as here, or `photon_shot_inverse_transform` for the photons. Both are off by default, because they are slower. Under MPI, the runs need the same number of ranks. They also need the same kind of processor, because the fits can differ by a very small amount from one processor to another.

```python
--8<-- "docs/gallery/common_random_numbers.py"
```

![The velocity precision against CCD temperature, from independent and from common random numbers](images/common_random_numbers.png)

[Download the script](common_random_numbers.py) | [All examples](index.md)
