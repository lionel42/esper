# esper

Collects the peaks found by the alpinac extraction pipeline (`<measurement>.alpinac/pipeline.nc`)
into a SQLite database, together with the mass calibration and the unit mass chromatograms.

## Install

```
pip install -e ".[gui]"
```

Once esper is installed, the `esper` command is available in the PATH. Without the `gui`
extra (PySide6, pyqtgraph), everything but `esper gui` works, e.g. on a server.

You can install the gui app on linux by running

```
esper install
```

## Usage


`esper --help` lists the commands, and `esper <command> --help` gives the options of each.

Esper needs for each instrument to have its own data directory.
for example, a typical workflow is:

```bash
# import the runs of you instrument data and processes them
esper upload /path/to/runs /path/to/esper/data

# export the results 
esper export /path/to/esper/data /path/to/exported/results.csv

# Then you are able to visualize this in the esper GUI.
esper gui /path/to/esper/data
```

A data directory is declared in its `esper.yaml` which should 
contain all the metadata and settings. 
The other files are described in the [Data directory](#data-directory) section.

Esper is also available as a python package, and can be used in scripts:

```python
from esper import EsperData

data = EsperData("/path/to/esper/data")
# get the peaks of a measurement
peaks = data.peaks(measurement="2023-01-01_12-00-00")
# get the chromatograms of a measurement
chromatograms = data.chromatograms(measurement="2023-01-01_12-00-00")
``` 

### Data sources

Each instrument is a module of `src/esper/sources/` that finds the runs of a source path and
reads them (`find_runs`, `read`, `refresh`; see `esper/sources/__init__.py`); `esper.upload`
stores what they read. The measurement table keeps the `instrument` of each run and where its
peaks come from (`peak_source`: `alpinac`, or `esper` when esper found them).

| instrument | runs | peaks |
|---|---|---|
| `tofwerk` | `<run>.alpinac` folders: the alpinac extraction, the chromatograms of `esper chromatograms`, the mass calibration and the h5 file next to the folder | `alpinac`, fitted |
| `gcwerks` | `<yy>/chromatograms/channel0/<run>` of a GCwerks directory | none: found by esper (see [Peaks](#peaks)) |
| `synspec` | `D_<yymm>/D_<yymmdd>/M_<ddhhmm>.BIN` of a Synspec GC 955 (e.g. the BTEX of Dübendorf): the detector signal, stored as the `tic` | none |

The format of the Synspec BIN files (header, signals and instrument status at each point,
5 Hz) is described in `src/esper/sources/synspec.py`; `read_bin` reads all of it, e.g. for
the status (pump, temperatures) of a run.

[gcwerks](https://github.com/lionel42/gcwerks) (`src/esper/sources/gcwerks.py`):


You can specify the instrument at upload time:
```
esper upload /path/to/gcwerks/jungfraujoch-medusa /path/to/esper/data --instrument gcwerks
```


### Peaks

The runs imported without peaks (gcwerks) get them from `esper upload` once the data
directory has a method, or from `esper process` (`src/esper/processing/`):

1. the peaks of each mass are found in each window where it was measured, after removing the
   baseline there, and grouped into compounds of co-eluting peaks
   ([peaxart](https://github.com/lionel42/peaxart));
2. the compounds are identified by the method of the data directory: `target` (target search:
   the expected rt and ions of the targets, e.g. from GCwerks peakid) or `suspect` (suspect
   screening: the spectrum of each compound in the libraries, as alpinac). The compounds that
   match nothing are kept, without a name;
3. the peaks are fitted (below).

```
esper process /path/to/esper/data --method target
```

`esper upload` reads the runs of the source and processes those it imports. `esper process`
works on the runs already in the database (the source is not read): those not processed or
not fitted yet, or all of them with `-f`. Its options:

- `--steps peaks fit`: only some steps (`--steps fit -f`: refit everything). Two steps run
  alone on all the runs whose peaks esper found, in seconds, keeping the peaks, the fit and the
  identifications made by hand: `identify` (suspect screening: the compounds matched again to
  the libraries, e.g. after changing them, with their retention indices) and `ri` (the
  retention indices only);
- `--compounds NAME [NAME ...]`: the peaks of these targets only (target search), the other
  compounds of each run kept (as `esper upload --compounds`);
- `--after DATE`, `--before DATE`: only the runs started between;

Each run records what its processing was made from (`esper.provenance`, table
`measurement_provenance`): per part (detection, identification, retention index, fit) its
config, the targets, the library spectra matched, the RI references, the fit overrides that
apply to the run (made in the GUI: right click on a compound, *Refit peaks*) and the code
version of the part. When these change, the run is outdated and `esper process` redoes the steps of the
changed parts only (e.g. a new library spectrum: `identify`; another detection threshold:
`peaks` and `fit`; a fit override saved, changed or deleted: `fit` of the runs it applies
to, which the GUI fits at once, the rest if stopped by the next `esper process`). Runs processed before this existed are not known to be outdated
(`-f` processes them again).

The method and the parameters of each step belong to the data directory: see `processing:`
in [Data directory](#data-directory).

### Peak fit

After the import (or `esper process`), the peaks of each mass are fitted in the chromatograms
with [peaxart](https://github.com/lionel42/peaxart) (`src/esper/fitting.py`), with the fit
parameters of the data directory.


### Mass calibration

`esper calibrate` fits the mass calibration of h5 files (`src/esper/calibrate.py`): the spectra
are read with [twutils](https://github.com/lionel42/twutils) (only the scans of each rt window and
the tof indices around the calibrants) and the calibration is fitted with [masscal](../masscal)
(peaks with peaxart), following its drift with the retention time. 


### Chromatograms

`esper chromatograms` makes the unit mass chromatograms (`src/esper/chromatograms.py`):
form GC-TOF-MS data, the spectra are read with twutils, summed around each unit mass and their baseline removed with
peaxart (`peaxart.unit_mass_sums`, `peaxart.remove_baseline`), with the mass calibration of the run
(`esper calibrate`, else the legacy `*_mc.txt`).

### GCwerks chromatograms

`esper gcwerks-chromatograms` writes the chromatograms GCwerks quantifies the TOF runs on
(`src/esper/gcwerks_chromatograms.py`): one text file per run, `<output_dir>/<run>`, with the
total ion current (`mass 0`) and one chromatogram per ion of the GCwerks peak identification
(the peakid version that applies at the start of the run), in its rt windows
(`rt ± max(window, 80 s)`, merged), summed in `mass ± 0.05` with the mass calibration at each
scan, no baseline removed. Settings in the esper.yaml of the data directory (`--data-dir`),
or the options `--peakid`, `--output-dir`:

```yaml
gcwerks_chromatograms:
  peakid: /path/to/gcwerks/integrator/channel0/peakid   # or one peakid file
  output_dir: /path/to/gcwerks_chromatograms
  # min_half_window: 80, merge_gap: 30, mz_half_width: 0.05, fixed_mz_windows: {18.0100: [17.5, 18.5], ...}
```

The runs whose file exists are skipped (`-f`: written again).

### Keeping a data directory up to date

`esper update <data_dir>` (`src/esper/update.py`) does the whole chain on the h5 files of the
runs, as often as they come (each hour, each night, by hand): each run goes through `check`
(`twutils check`: bad runs stop there, runs whose filament failed go on until then), `calibrate`,
then `chromatograms` and `upload`, and `gcwerks` (with a `gcwerks_chromatograms:` section; it
needs only the calibration); then `esper process` runs on the data directory. The data directory
needs a processing method (`processing: method:`): esper finds the peaks.

A step is done again only when its inputs changed (its options, the version of its code, the rt
of a filament failure), a step it depends on was done again, or its output is missing. A step
that failed, or a bad run, is not tried again (`--retry`) unless its h5 file or its inputs
changed. Each step is written in the `update_run` table before it starts: if the update is
killed during it (e.g. out of memory), it counts as failed and the next update goes on with
the other runs. If an output directory is missing (a share not mounted), the update stops
rather than doing every run again.

```yaml
update:
  h5_dirs: [/media/Shuttle/TOF-Data/2026]   # the *.h5 files in them
  since: 2026-11-25                         # the runs started before are left out
  output_dir: /path/to/runs                 # the <run>.alpinac folders (default: next to the h5 files)
  min_age: 600                              # s: younger h5 files wait for the next update
  calibrate: {calibrants: config_calib.yml} # options of esper calibrate
  mattermost_webhook: https://...           # what failed, is bad or stopped early: each new error once
```

`--force STEP` does a step again on all the runs (and the steps that depend on it), `--runs NAME`
only on some.



## Data directory

```
<data_dir>/
    esper.yaml      instrument (written by the first upload), processing, optional database path
    esper.sqlite
    chromatograms/<measurement>.parquet
    chromatograms/<measurement>.raw.parquet        (esper chromatograms only)
    chromatograms/<measurement>.baseline.parquet   (esper chromatograms only)
```

The SQLite database can live elsewhere, e.g. on a faster disk than the chromatograms: put an
`esper.yaml` in the data directory with the path of the database (absolute, `~/...`, or
relative to the data directory), and the instrument of its runs (written by the first
upload):

```yaml
instrument: tofwerk
database: /home/me/Data/esper/esper.sqlite
```

How the peaks are found, identified and fitted is set by `processing:` (all optional but the
method; the others are [peaxart](https://github.com/lionel42/peaxart)'s parameters, see
`src/esper/processing/config.py`):

```yaml
processing:
  method: target            # target | suspect (written by --method)
  retention_index: false    # retention indices used (default: not with target search)
  baseline:                 # peaxart.BaselineConfig, before the detection (false: none)
    lam: 1.0e+7
  detection:                # peak detection (defaults shown)
    min_snr: 10             # prominence >= min_snr x the noise around the peak, and
    noise_window_s: 20      # (within this, s; null: of its whole window)
    prominence: 20          # >= this floor (counts); 0 min_snr: the floor only
    height: 20              # counts, after the baseline removal
    width: 5                # minimum width (half prominence), scans
  fit:                      # peaxart.ChromatogramFitConfig
    peak_shape: emg
  target:
    window_s: 20            # window of the targets without one in their source
  suspect:
    min_score: 0.9          # valid from this spectral score on
    max_ri_diff: 10         # and with retention indices: within this of the candidate's
    libraries: [nist_ei, mygu]     # peaksdb folders matched (esper.libraries.default_libraries)
    peaksdb: /shared/data/peaksdb
    targets_only: true      # only the spectra of the targets with an rt (and their aliases)
  ri:
    min_score: 0.95         # spectral score of a retention index reference in a run
  rules:                    # after the identification (esper.processing.rules)
    noise_merge: true       # unidentified compounds merged into an identified one they improve
    saturation_pieces: 10   # an identified compound with this many in its range takes them all
    drop_unfitted_single_peaks: true   # compounds of one peak the fit rejected: deleted
    compounds:              # per target, for this instrument (none by default): its pieces
      H2O: {tailing_max: 10}  # (same shape of the main ion) merged and named; tail bound of its fit
```

### Retention indices

With suspect screening (or `retention_index: true`), each run gets the retention index of
its compounds from the references found in it: compounds of known RI (Kr, Xe, n-alkanes,
...), listed in the data directory (`esper ri-refs list|import|export`, a CSV file;
`esper targets` stores esper's seed in a data directory without references). They also
give the RI of the targets, from their rt in the reference run of the target list. The
candidates of a compound are then ranked by their spectral score combined with their RI
difference, and the compound is identified within `max_ri_diff`.

When the references or the targets change (`esper ri-refs import`, `esper targets`), the
runs whose peaks esper found get their references, RIs and identification again, which
takes seconds (`--no-update`: later, with `esper process DATA_DIR --steps ri`). Peaks, fit
and identifications by hand are kept.

The GUI shows only what the data directory uses: with target search, no library match
(score, spectrum) and, unless `retention_index: true`, no retention index.

## Development

Each command of `esper` is a module of `src/esper/cli/` (`NAME`, `HELP`, `add_arguments`,
`run`); to add one, write its module and add it to `COMMANDS` in `src/esper/cli/main.py`.

Code is formatted and linted with [ruff](https://docs.astral.sh/ruff/); CI fails if either check does not pass.

```bash
pip install ruff
ruff check --fix .
ruff format .
```
