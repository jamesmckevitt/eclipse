# Older versions

If you used an older version of ECLIPSE, this page shows you how to move over. What older versions used still works, with a warning, until a future release.

## The name on PyPI

ECLIPSE 0.12 and earlier were called `solarc-eclipse` on PyPI, and `pip install solarc-eclipse==0.12.1` still works. To move over, run:

```bash
pip uninstall solarc-eclipse
pip install eclipse
```

Uninstall the old package first, or the commands are removed too. If that happens, `pip install --force-reinstall --no-deps eclipse` puts them back. To install a later commit from git, use `eclipse @ git+...`.

## The package's name

Replace `import euvst_response` with `import eclipse`. The code is in the clone's `src` folder. So after updating, rerun `pip install -e .`, or put `<clone>/src` on `PYTHONPATH`. If you have an `eclipse.py` of your own, rename it, or it is imported instead.

## Synthesis files

ECLIPSE 0.11.0 and earlier wrote synthesis files as pickles. To convert one, use `eclipse.convert_synthesis_pickle("old.pkl", "new.h5")`.

## Results files

ECLIPSE 0.11.0 and earlier wrote results files as pickles. To convert one, use `eclipse.convert_results_pickle("run.pkl")`. If you rerun, the old pickle is renamed to `run.pkl.old`.

## Frame files

Frame files from ECLIPSE 0.13.0 to 0.14.0 have no `field_angle`. In them, both CCDs' columns count from the slit's south end. In later files, they count from each CCD's left output. Frame files from 0.15.0 and earlier have no `spectra` dataset.

## Frames from a band's lines

Instead of the `lines` and `continuum` arguments of `full_ccd_frame`, use `synthesise-spectra --band` or a [run file](../observe/full-ccd-frames.md#from-an-mhd-simulation).

## Reading MURaM's own files

Command lines from ECLIPSE 0.11.0 and earlier that read MURaM's binary files still run, such as this one:

```bash
synthesise-spectra \
  --data-dir ./data/atmosphere \
  --temp-file temp/eosT.0270000 \
  --rho-file rho/result_prim_0.0270000 \
  --vz-file vz/result_prim_2.0270000 \
  --cube-shape 512 768 256 \
  --voxel-dx "0.192 Mm" --voxel-dy "0.192 Mm" --voxel-dz "0.064 Mm" \
  --lines Fe12_195.1190 \
  --output-dir ./run/input
```

For `--crop-x`, `--crop-y` and `--crop-z`, x and y are centred on zero here, and z = 0 is the centre of the bottom cell. To move over, write each snapshot as an [atmosphere file](../files/atmosphere.md), as in the [Bifrost example](../emission/mhd.md#a-bifrost-quiet-sun).

## Dynamic mode

Dynamic mode still runs. It makes a raster of MURaM snapshots with `synthesise-spectra` and `--slit-rest-time`:

```bash
synthesise-spectra \
  --data-dir ./data/atmosphere \
  --lines Fe12_195.1190 \
  --slit-rest-time "40 s" \
  --slit-width "0.2 arcsec" \
  --cube-shape 512 768 256 \
  --voxel-dx "0.192 Mm" --voxel-dy "0.192 Mm" --voxel-dz "0.064 Mm" \
  --output-dir ./run/input
```

The run on its output must use that slit width, and an exposure equal to `--slit-rest-time`. To move over, write each snapshot as an atmosphere file with its time, and give them as `atmosphere_series`. See [Rasters and sit-and-stares](../observe/rasters.md).

## Renamed options

Use `eclipse run FILE` in place of `eclipse --config FILE`, and `--mass-per-electron` in place of `--mean-mol-wt`. Its default was 1.29 up to 0.11.0, and comes from the [abundances](../emission/mhd.md#electron-density) in later versions.
