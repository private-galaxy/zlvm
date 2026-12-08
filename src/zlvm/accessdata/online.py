'''
Some helper functions for accessing the SDSS-V LVM data by
downloading the data files from the SDSS SAS.

Every file is downloaded into the write root of ``utils``; the read root
is never written.  A file that is downloaded in full is renamed into
place, so an interrupted download leaves a ``.part`` file that the next
call continues instead of restarting.

The SAS needs an LVM account; see ``utils.getSasCredentials``.
'''
import os
import requests
from astropy.io import fits
from astropy.table import Table
from .utils import getDrpallRelativePath
from .utils import getFrameRelativePath
from .utils import getFrameUrl
from .utils import getSasCredentials
from .utils import getSearchedPaths
from .utils import getWritePath

# block size used while streaming a download
CHUNK_SIZE = 1 << 20


def _get(url, headers):
    """Open a streaming HTTP response.

    This is the only function that touches the network, so that the tests
    can replace it.
    """
    user, password = getSasCredentials()
    return requests.get(
        url, auth=(user, password), headers=headers, stream=True,
        timeout=(30, 300))


def downloadFile(relativePath, verbose=True):
    """Download one file into the write root.

    An existing file is returned without a request.  A partial ``.part``
    file is continued with a range request.

    Parameters
    ----------
    relativePath : str
        The path relative to a data root.
    verbose : bool, optional
        Report the progress on stdout.

    Returns
    -------
    str
        The path of the downloaded file in the write root.

    Raises
    ------
    RuntimeError
        The environment variables that hold the SAS account are not set.
    FileNotFoundError
        The file does not exist on the SAS.
    requests.HTTPError
        The SAS rejected the request.
    """
    # check the account before creating anything on disk
    getSasCredentials()

    url = getFrameUrl(relativePath)
    savePath = getWritePath(relativePath)
    if os.path.exists(savePath):
        if verbose:
            print(f'{savePath} already exists.')
        return savePath

    partialPath = f'{savePath}.part'
    os.makedirs(os.path.dirname(savePath), exist_ok=True)
    offset = os.path.getsize(partialPath) if os.path.exists(partialPath) else 0
    headers = {'Range': f'bytes={offset}-'} if offset else {}
    if verbose:
        print(f'Downloading {url} to {savePath}.')

    with _get(url, headers) as response:
        if response.status_code == 416 and offset:
            # the .part file already holds the whole file
            os.replace(partialPath, savePath)
            if verbose:
                print(f'Download finished. Saved to {savePath}.')
            return savePath
        if response.status_code == 404:
            raise FileNotFoundError(
                f'{url} does not exist.  Searched: '
                f'{getSearchedPaths(relativePath)}')
        response.raise_for_status()
        if offset and response.status_code != 206:
            # the server ignored the range request, so start over
            offset = 0
        with open(partialPath, 'ab' if offset else 'wb') as stream:
            for block in response.iter_content(CHUNK_SIZE):
                stream.write(block)

    os.replace(partialPath, savePath)
    if verbose:
        print(f'Download finished. Saved to {savePath}.')
    return savePath


def downloadFrame(
        DRPVER, TILEGRP, TILEID, MJD, EXPNUM, frameType='lvmSFrame',
        verbose=True):
    """Download a frame into the write root and return its path."""
    relativePath = getFrameRelativePath(
        DRPVER, TILEGRP, TILEID, MJD, EXPNUM, frameType)
    return downloadFile(relativePath, verbose=verbose)


def getFramePath(
        DRPVER, TILEGRP, TILEID, MJD, EXPNUM, frameType='lvmSFrame'):
    """Get the path of a frame in the write root."""
    relativePath = getFrameRelativePath(
        DRPVER, TILEGRP, TILEID, MJD, EXPNUM, frameType)
    return getWritePath(relativePath)


def loadFrame(
        DRPVER, TILEGRP, TILEID, MJD, EXPNUM, frameType='lvmSFrame',
        verbose=True):
    """Download a frame when needed and open it.

    Returns
    -------
    astropy.io.fits.HDUList
        The open file of the write root.  Call ``close()`` when you are
        done with it.
    """
    dataPath = downloadFrame(
        DRPVER, TILEGRP, TILEID, MJD, EXPNUM, frameType, verbose=verbose)
    frame = fits.open(dataPath)
    return frame


def downloadDrpall(DRPVER, verbose=True):
    """Download the drpall file into the write root and return its path."""
    return downloadFile(getDrpallRelativePath(DRPVER), verbose=verbose)


def loadDrpall(DRPVER, verbose=True):
    """Download the drpall file when needed and load it.

    Returns
    -------
    astropy.table.Table
        One row per reduced exposure.
    """
    dataPath = downloadDrpall(DRPVER, verbose=verbose)
    with fits.open(dataPath) as drpall:
        table = Table(drpall[1].data)
    return table
