# zlvm

[![CI](https://github.com/private-galaxy/zlvm/actions/workflows/ci.yml/badge.svg)](https://github.com/private-galaxy/zlvm/actions/workflows/ci.yml)

Tools for the SDSS-V Local Volume Mapper (LVM) spectroscopic data.

`zlvm` reads the reduced LVM data products, i.e., the row-stacked spectra
(`lvmSFrame`, `lvmCFrame`) and the `drpall` summary file, and gives you the
spectrum of a single fiber or the arrays of many fibers, plus a single
Gaussian fit for an emission line.

## Installation

Python 3.11 or newer is required.  Clone the repository and install it in
place:

```bash
git clone https://github.com/private-galaxy/zlvm.git
cd zlvm
pip install -e .
```

Install the extra dependencies to run the checks:

```bash
pip install -e '.[dev]'
pytest
```

## Data layout

`zlvm` uses two directories that share one layout.  Below the root, the
paths follow the SDSS data model:

```
{root}/{DRPVER}/{TILEGRP}/{TILEID}/{MJD}/lvmSFrame-{EXPNUM}.fits
{root}/{DRPVER}/drpall-{DRPVER}.fits
```

| Directory | Role | Contents |
|---|---|---|
| `~/data/sdss/lvm/spectro/redux/` | read root | the reduced data, read only in practice |
| `~/data/sdss/lvm-api/spectro/redux/` | write root | the files that `zlvm` downloads |

`zlvm` reads the read root first.  A file that the read root does not hold
is downloaded into the write root, and both roots are searched from then
on.  `zlvm` never writes into the read root.

On a shared server the group keeps the delivered versions in one place and
each user links the versions they need into their own read root:

```bash
mkdir -p ~/data/sdss/lvm/spectro/redux
ln -s /data/sdss/lvm/spectro/redux/1.2.0 ~/data/sdss/lvm/spectro/redux/1.2.0
```

Set the environment variable `LVM_SPECTRO_REDUX` to use a different read
root.  The directory must exist; `zlvm` reports an error instead of
falling back to the default, so that the data source is never in doubt:

```bash
export LVM_SPECTRO_REDUX=/data/sdss/lvm/spectro/redux
```

Because the two trees share the layout, the files that users downloaded
can be merged into the shared tree later.  A version that the server does
not hold at all can be filled in this way:

```bash
rsync -av ~/data/sdss/lvm-api/spectro/redux/1.2.1/ \
          /data/sdss/lvm/spectro/redux/1.2.1/
```

## SAS account

`zlvm` is written for users who hold an LVM SAS account: it downloads
the data from the SDSS-V SAS working area.  The account is read from two
environment variables:

```bash
export LVM_SAS_USERNAME=<your-sas-user-name>
export LVM_SAS_PASSWORD=<your-sas-password>
```

Any way of putting the two variables into the environment works.  One
simple way is to append the two lines above to `~/.bashrc` and start a new
shell.

Without the account `zlvm` still works on the data that is already in the
two trees, but a download never succeeds: it raises a `RuntimeError` that
names the missing variable, before anything is written.

## Usage

```python
from zlvm.accessdata import auto
from zlvm.classes.rss import RowStackedSpectra
from zlvm.classes.line import Line

# the drpall file lists the reduced exposures of a data release
drpall = auto.loadDrpall('1.2.0')

# one exposure of the Helix nebula
DRPVER, TILEGRP, TILEID, MJD, EXPNUM = '1.2.0', '0011XX', 11111, 60191, 4297

with RowStackedSpectra(DRPVER, TILEGRP, TILEID, MJD, EXPNUM) as rss:
    # the spectrum of a single fiber, read row by row
    spectrum = rss.getFiberSpectrum(975)

    # the arrays of every science fiber with a good status
    data = rss.getUnmaskedData(targettype=['science'], with_unit=True)

# a single Gaussian fit of an emission line
cond = (spectrum['wavelength'] > 5560.) & (spectrum['wavelength'] < 5595.)
line = Line(spectrum['wavelength'][cond], spectrum['flux'][cond])
result = line.singleGaussianFit()
print(result['success'], result['centroid'], result['fwhm'])
```

## Data volume and memory

* One `lvmSFrame` holds 1944 fibers of 12401 wavelength pixels and is about
  511 MB; one `lvmCFrame` is about 705 MB.
* `getFiberSpectrum` reads only the row of the requested fiber, so it costs
  about 100 kB of memory per call.
* `getUnmaskedData` reads every row of the requested fibers, i.e., about
  1.4 GB for one exposure.  Call it once and reuse the result.

## Documentation

The notebooks in [`docs/`](docs/) walk through the use of the package:

| Notebook | Content |
|---|---|
| `00_quickstart` | the `drpall` table, one frame, one fiber, and the figures |
| `01_line_fitting` | a single Gaussian fit of the H alpha line of the nebula |

## Tests

The checks need neither network access nor the real data:

```bash
python tests/test_accessdata.py
python tests/test_classes.py
```

## Citation

If you use `zlvm` in your work, please cite it with the metadata in
[`CITATION.cff`](CITATION.cff).

## License

MIT, see [`LICENSE`](LICENSE).
