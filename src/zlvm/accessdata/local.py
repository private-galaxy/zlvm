'''
Some helper functions for accessing the SDSS-V LVM data by loading
the local data files of the read root.

See the docstring of ``utils`` for the layout of the read root and for
the way to link the data of a shared server into it.
'''
from astropy.io import fits
from astropy.table import Table
from .utils import getDrpallRelativePath
from .utils import getFrameRelativePath
from .utils import getReadPath


def getFramePath(
        DRPVER, TILEGRP, TILEID, MJD, EXPNUM, frameType='lvmSFrame'):
    """Get the path of a frame in the read root."""
    relativePath = getFrameRelativePath(
        DRPVER, TILEGRP, TILEID, MJD, EXPNUM, frameType)
    return getReadPath(relativePath)


def loadFrame(
        DRPVER, TILEGRP, TILEID, MJD, EXPNUM, frameType='lvmSFrame'):
    """Open a frame of the read root.

    Returns
    -------
    astropy.io.fits.HDUList
        The open file.  Call ``close()`` when you are done with it.

    Raises
    ------
    FileNotFoundError
        The frame is not in the read root.
    """
    dataPath = getFramePath(DRPVER, TILEGRP, TILEID, MJD, EXPNUM, frameType)
    frame = fits.open(dataPath)
    return frame


def getDrpallPath(DRPVER):
    """Get the path of the drpall file in the read root."""
    relativePath = getDrpallRelativePath(DRPVER)
    return getReadPath(relativePath)


def loadDrpall(DRPVER):
    """Load the drpall table of the read root.

    The drpall file summarises the DRP products of a data release.  See
    https://data.sdss.org/datamodel/files/LVM_SPECTRO_REDUX/DRPVER/drpall-DRPVER.html

    Returns
    -------
    astropy.table.Table
        One row per reduced exposure.
    """
    drpallPath = getDrpallPath(DRPVER)
    with fits.open(drpallPath) as drpall:
        table = Table(drpall[1].data)
    return table
