# zlvm notebooks

Run them in this order.

| Notebook | Shows | Needs |
|---|---|---|
| `00_quickstart` | the `drpall` table, one frame, one fiber, and the figures | `drpall` (10 MB) + one `lvmSFrame` (511 MB) |
| `01_line_fitting` | a single Gaussian fit of the H alpha line of the nebula | one `lvmSFrame` |

The example exposure throughout is `DRPVER=1.2.0`, `TILEGRP=0011XX`,
`TILEID=11111`, `MJD=60191`, `EXPNUM=4297` (the Helix nebula).

## Data

The notebooks never download: a missing file raises an error that names
the paths that were searched.  See the README of the repository for the
two data trees and for the way to link a version of a shared server.

Downloading needs an LVM SAS account, i.e., `LVM_SAS_USERNAME` and
`LVM_SAS_PASSWORD` in the environment.  Without the account the notebooks
still run on the data that is already in the two trees.

## Running

```bash
jupyter nbconvert --to notebook --execute --inplace docs/00_quickstart.ipynb
```

`00` spends about 1.4 GB in its `getUnmaskedData` cell; `01` stays below a
few hundred MB.  The stored outputs come from DRP 1.2.0, so a newer
version gives slightly different numbers and figures.
