'''
Some helper functions for loading the SDSS-V LVM data, e.g., frame,
RSS, spectrum, etc.

Every function first looks for the file in the read root and falls back
to a download into the write root when it is missing.  See the docstring
of ``utils`` for the two trees and for the way to link the data of a
shared server into the read root.
'''
from astropy.io import fits
from astropy.table import Table
from . import online
from .utils import getDrpallRelativePath
from .utils import getExistingPath
from .utils import getFrameRelativePath


def getFramePath(
        DRPVER, TILEGRP, TILEID, MJD, EXPNUM, frameType='lvmSFrame',
        verbose=True):
    """Get the path of a frame, downloading it when it is missing.

    Parameters
    ----------
    DRPVER, TILEGRP, TILEID, MJD, EXPNUM, frameType
        The identifiers of the frame, as in ``utils.getFrameRelativePath``.
    verbose : bool, optional
        Report the progress of a download on stdout.

    Returns
    -------
    str
        The absolute path in the read root, or the downloaded path in the
        write root.
    """
    relativePath = getFrameRelativePath(
        DRPVER, TILEGRP, TILEID, MJD, EXPNUM, frameType)
    dataPath = getExistingPath(relativePath)
    if dataPath is None:
        dataPath = online.downloadFile(relativePath, verbose=verbose)
    return dataPath


def loadFrame(
        DRPVER, TILEGRP, TILEID, MJD, EXPNUM, frameType='lvmSFrame',
        verbose=True):
    """Open a frame, downloading it when it is missing.

    Returns
    -------
    astropy.io.fits.HDUList
        The open file.  Call ``close()`` when you are done with it.
    """
    dataPath = getFramePath(
        DRPVER, TILEGRP, TILEID, MJD, EXPNUM, frameType, verbose=verbose)
    frame = fits.open(dataPath)
    return frame


def loadDrpall(DRPVER, verbose=True):
    """Load the drpall table, downloading it when it is missing.

    The drpall file summarises the DRP products of a data release and is
    the recommended entry point for selecting exposures.  See
    https://data.sdss.org/datamodel/files/LVM_SPECTRO_REDUX/DRPVER/drpall-DRPVER.html

    Returns
    -------
    astropy.table.Table
        One row per reduced exposure.
    """
    relativePath = getDrpallRelativePath(DRPVER)
    dataPath = getExistingPath(relativePath)
    if dataPath is None:
        dataPath = online.downloadFile(relativePath, verbose=verbose)
    with fits.open(dataPath) as drpall:
        table = Table(drpall[1].data)
    return table
