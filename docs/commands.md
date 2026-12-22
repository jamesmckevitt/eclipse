# Commands

This page lists the commands that come with ECLIPSE. `eclipse` runs a [run file](run-files.md), either every step it describes or one step at a time. `eclipse --help` lists the commands, and `eclipse <command> --help` lists their options.

## eclipse run

Does every step the run file describes. It synthesises the atmosphere, unless the synthesis has been made already. Then it observes the synthesis, and makes the frame if the file has a `frame:` section.

## eclipse synthesise { data-routes="mhd dem" }

Synthesises the atmosphere or emission measure only. See [From an MHD simulation](emission/mhd.md).

## eclipse observe

Observes the synthesis only, which must have been made already. See [Simulating an observation](observe/simulate.md).

## eclipse frame { data-routes="spectra mhd dem" }

Makes the full-CCD frame. If the file has an atmosphere or an emission measure, it first synthesises the band under the slit. See [Full-CCD frames](observe/full-ccd-frames.md).

These four commands take three more options. `--set` changes a setting for one run of the command, as in [Changing a setting from the command line](run-files.md#changing-a-setting-from-the-command-line). `--only` does one of [several runs in one file](run-files.md#several-runs-in-one-file). `--debug` opens an IPython debugger where an error happens.

## eclipse atmosphere { data-routes="mhd" }

Writes or inspects [atmosphere files](files/atmosphere.md), in the same way as `eclipse-atmosphere`. `eclipse atmosphere info atmosphere.h5` shows what a file holds, without loading the cubes.

## eclipse science-cases

Writes run files for the science cases of the Concept Study Report, in the same way as `eclipse-science-cases`. `--one-file` writes them all into one run file, with a run for each line.

## synthesise-spectra { data-routes="mhd dem" }

Synthesises without observing. To read the synthesis settings from a run file, give `--config job.yaml`. [From an MHD simulation](emission/mhd.md#command-line-options) lists its options.
