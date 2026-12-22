# Run files

A run file tells ECLIPSE what to do. It is a YAML file that describes a whole job. It gives the simulation to synthesise, how to observe it, and the full-CCD frame to make. You then do every step with one command:

```bash
eclipse run job.yaml
```

## Installing

To install ECLIPSE, run:

```bash
pip install eclipse
```

ECLIPSE needs Python 3.11 or later. The first time you synthesise, ECLIPSE offers to download and build the CHIANTI atomic database for [fiasco](https://fiasco.readthedocs.io/).

CHIANTI has moved its database to [Zenodo](https://doi.org/10.5281/zenodo.25105774), but fiasco 0.9.0 looks for it at the old address. If the download fails with "HTTP Error 404: Not Found", build the database in Python instead:

```python
import fiasco
from astropy.utils.data import conf
from fiasco.util import check_database

conf.remote_timeout = 300   # Zenodo can be slow to start sending the file
check_database(
    fiasco.defaults["hdf5_dbase_root"],
    ask_before=False,
    ascii_dbase_url="https://zenodo.org/records/25105774/files/CHIANTI_11.0.2_database.tar.gz",
)
```

The download is about 600 MB, and building the database takes about ten minutes. You only need to do this once.

## What a run file holds

A run file is the [configuration file](observe/simulate.md#the-run-file) of a run, but with an atmosphere to synthesise in place of a synthesis file. Here is a short one:

```yaml
instrument: SWC
atmosphere: ./data/muram_ar.h5        # the simulation to synthesise
n_iter: 100

synthesis:
  lines: [Fe12_195.1190]              # the first is the reference line, unless one is given
  crop_z: [0 Mm, 20 Mm]

simulation:
  slit_width: 0.4 arcsec
  expos: [5 s, 20 s]
  psf: True
```

The `synthesis:` section takes the options of [`synthesise-spectra`](emission/mhd.md), with underscores in place of dashes, such as `lines`, `crop_z` or `position`. You can find the other settings in [run file settings](reference/run-file-settings.md).

To synthesise a [DEM or VDEM](emission/dem.md) instead, name an `emission_measure` in place of the `atmosphere`. Then give `electron_density` or `pressure` in the `synthesis:` section.

## The commands

These commands do the steps a run file describes:

| Command | What it does |
| --- | --- |
| `eclipse run job.yaml` | Every step the file describes |
| `eclipse synthesise job.yaml` | Synthesises the atmosphere only |
| `eclipse observe job.yaml` | Observes the synthesis only |
| `eclipse frame job.yaml` | Makes the [full-CCD frame](#a-full-ccd-frame) |
| `eclipse atmosphere ...` | Writes or inspects [atmosphere files](files/atmosphere.md) |
| `eclipse science-cases ...` | Writes run files for the science cases |

The synthesis is written to `run/input/<run file name>.h5`, unless `synthesis_file` names another file. The results are written to `run/result/<run file name>.h5`. `eclipse --help` lists the options.

## Sweeping a setting

If you give a setting as a list of values, ECLIPSE sweeps it and runs every combination. There is an example in [The run file](observe/simulate.md#the-run-file).

## Changing a setting from the command line

To change a setting for one run without editing the file, use `--set`:

```bash
eclipse run job.yaml --set n_iter=10 --set simulation.expos="[5 s, 60 s]"
```

## Several runs in one file

A `runs:` list makes several runs from one file. Each run takes the rest of the file, with its own settings laid over it:

```yaml
instrument: SWC
atmosphere: ./data/muram_ar.h5
n_iter: 100
simulation:
  expos: [5 s, 20 s]

runs:
  - name: fe12
    synthesis:
      lines: [Fe12_195.1190]
  - name: fe09
    synthesis:
      lines: [Fe09_171.0730]
```

Each run's files take its name, such as `run/result/job_fe12.h5`. To do just one of the runs, give `--only fe09`.

## Reusing the synthesis { data-routes="mhd dem" }

A run reuses its synthesis as long as the atmosphere file and the `synthesis:` section are unchanged. So if you change an exposure time, ECLIPSE only observes again.

## A full-CCD frame { data-routes="spectra mhd dem" }

A `frame:` section describes the [full-CCD frame](observe/full-ccd-frames.md) to make. With an `atmosphere`, the run synthesises the band under the slit for the frame. With a `synthesis_file`, the frame holds that file's spectra. For example:

```yaml
frame:
  slit_position: 0 arcsec
  continuum: True
```

The `frame:` section takes these keys:

| Key | What it sets | Default |
| --- | --- | --- |
| `slit_position` | The slit's centre, in the synthesis's x coordinates | required |
| `exposure` | The exposure time | `simulation.expos` |
| `slit_width` | The slit width | `simulation.slit_width`, or 0.2 arcsec |
| `output` | The frame file | `run/result/<run file name>_frame.h5` |
| `n_workers` | Workers to use, for the frame and the band's synthesis | one per CPU |
| `windows` | Rows read out, such as `[[400, 520]]`; the others are dumped | every row |
| `dump_rows` | Row transfers that clear the CCD before the exposure | a whole CCD |
| `continuum` | Whether to add the continuum | `False` |
| `band` | The wavelengths of the lines to add | `[169 Angstrom, 213.5 Angstrom]` |
| `band_step` | The spacing of the band's wavelengths | `0.002 Angstrom` |
| `band_lines` | Where to keep the band's lines for later frames | `run/input/band_lines.h5` |
| `band_file` | Where the band's synthesis goes, which runs can share | `run/input/<run file name>_band.h5` |

The last five need an `atmosphere`. The instrument settings come from the run's other sections, with the same defaults as the observation. So the PSF is off unless you turn it on with `simulation.psf`.

## Running it elsewhere

[On a cluster](cluster.md) shows how to run the steps on different nodes, or on many nodes at once.

From Python, `eclipse.run` runs a run file. You can change any of its settings as you call it:

```python
import eclipse

[output] = eclipse.run("job.yaml", n_iter=10, simulation={"expos": "5 s"})
print(output.synthesis, output.results)
```

`eclipse.synthesise`, `eclipse.observe` and `eclipse.make_frame` each do one step. [Other quick examples](gallery/index.md) use more of the package.
