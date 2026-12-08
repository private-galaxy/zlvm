'''
Some helper functions for accessing the SDSS-V LVM data.

The data is kept in two trees of the same layout.  zlvm reads from the
read root and writes every file it downloads into the write root.  The
layout below the root follows the SDSS data model:

    {root}/{DRPVER}/{TILEGRP}/{TILEID}/{MJD}/lvmSFrame-{EXPNUM}.fits
    {root}/{DRPVER}/drpall-{DRPVER}.fits

The read root is the directory named by the environment variable
LVM_SPECTRO_REDUX.  When the variable is not set, zlvm uses
~/data/sdss/lvm/spectro/redux/.

On a shared server the group keeps the reduced data in a read only
location, and each user links the delivered versions into the read root,
for example

    ln -s /data/sdss/lvm/spectro/redux/1.2.0 \\
          ~/data/sdss/lvm/spectro/redux/1.2.0

The write root is ~/data/sdss/lvm-api/spectro/redux/.  zlvm never writes
into the read root.  A file missing from the read root is downloaded into
the write root.  Because both trees share the layout, the downloaded
files can be merged into the shared tree later:

    rsync -av ~/data/sdss/lvm-api/spectro/redux/1.2.0/ \\
              /data/sdss/lvm/spectro/redux/1.2.0/

The SDSS SAS account is read from the environment variables
LVM_SAS_USERNAME and LVM_SAS_PASSWORD.
'''
import os
import numpy as np
from typing import Optional, Union

# environment variable that names the read root
ENV_READ_ROOT = 'LVM_SPECTRO_REDUX'

# environment variables that hold the SDSS SAS account
ENV_SAS_USERNAME = 'LVM_SAS_USERNAME'
ENV_SAS_PASSWORD = 'LVM_SAS_PASSWORD'

# roots used when the environment variable is not set
DEFAULT_READ_ROOT = '~/data/sdss/lvm/spectro/redux/'
WRITE_ROOT = '~/data/sdss/lvm-api/spectro/redux/'

# the SAS working area that holds the LVM reduced data
BASE_URL = 'https://data.sdss5.org/sas/sdsswork/lvm/spectro/redux/'


def _getRoot(path, name):
    """Expand a home based path and check that it exists."""
    path = os.path.abspath(os.path.expanduser(path))
    if not os.path.isdir(path):
        raise RuntimeError(
            f'the directory {path} for {name} does not exist')
    return path


def getReadRoot():
    """Get the root of the data tree that zlvm reads.

    Returns
    -------
    str
        The directory named by the environment variable
        LVM_SPECTRO_REDUX, or ~/data/sdss/lvm/spectro/redux/.

    Raises
    ------
    RuntimeError
        The environment variable is set but the directory it names does
        not exist.
    """
    readRoot = os.environ.get(ENV_READ_ROOT, '')
    if readRoot:
        return _getRoot(readRoot, ENV_READ_ROOT)
    return os.path.abspath(os.path.expanduser(DEFAULT_READ_ROOT))


def getWriteRoot():
    """Get the root of the data tree where zlvm downloads.

    Returns
    -------
    str
        ~/data/sdss/lvm-api/spectro/redux/, created when it is missing.
    """
    return os.path.abspath(os.path.expanduser(WRITE_ROOT))


def _formatId(name, value, width=0):
    """Format one identifier of the file naming convention."""
    if isinstance(value, (int, np.integer)):
        return f'{value:0{width}d}' if width else f'{int(value)}'
    if isinstance(value, str) and value:
        return value
    raise ValueError(
        f'input type for {name} should be int or a non-empty str, '
        f'got {type(value).__name__}: {value!r}')


def _formatVersion(name, value):
    """Format a version string such as 1.2.0."""
    if not isinstance(value, str) or not value:
        raise ValueError(
            f'input {name} should be a non-empty str, '
            f'got {type(value).__name__}: {value!r}')
    if os.sep in value or value in ('.', '..'):
        raise ValueError(
            f'input {name} is not a single path element: {value!r}')
    return value


def getFrameRelativePath(
        DRPVER: str,
        TILEGRP: str,
        TILEID: Optional[Union[str, int, np.integer]],
        MJD: Optional[Union[str, int, np.integer]],
        EXPNUM: Optional[Union[str, int, np.integer]],
        frameType='lvmSFrame'):
    """Get the path of a frame relative to a data root.

    The naming convention is
    {DRPVER}/{TILEGRP}/{TILEID}/{MJD}/{frameType}-{EXPNUM}.fits, e.g.,
    1.2.0/1056XX/1056253/60586/lvmSFrame-00026864.fits

    See the data model for the frame of interest:
    https://data.sdss.org/datamodel/files/LVM_SPECTRO_REDUX/DRPVER/TILEGRP/TILEID/MJD/lvm_sframe.html

    Parameters
    ----------
    DRPVER, TILEGRP : str
        The data reduction pipeline version and the tile group.
    TILEID, MJD, EXPNUM : int or str
        An integer is formatted; a string is used as it is given.
    frameType : str, optional
        The frame type, e.g., 'lvmSFrame' (default) or 'lvmCFrame'.

    Returns
    -------
    str
        The path relative to a data root.
    """
    DRPVER = _formatVersion('DRPVER', DRPVER)
    TILEGRP = _formatVersion('TILEGRP', TILEGRP)
    frameType = _formatVersion('frameType', frameType)
    TILEID = _formatId('TILEID', TILEID)
    MJD = _formatId('MJD', MJD)
    EXPNUM = _formatId('EXPNUM', EXPNUM, width=8)
    return os.path.join(
        DRPVER, TILEGRP, TILEID, MJD, f'{frameType}-{EXPNUM}.fits')


def getDrpallRelativePath(DRPVER: str):
    """Get the path of the drpall file relative to a data root.

    Parameters
    ----------
    DRPVER : str
        The data reduction pipeline version, e.g., '1.2.0'.

    Returns
    -------
    str
        The path relative to a data root,
        i.e., {DRPVER}/drpall-{DRPVER}.fits.
    """
    DRPVER = _formatVersion('DRPVER', DRPVER)
    return os.path.join(DRPVER, f'drpall-{DRPVER}.fits')


def getReadPath(relativePath):
    """Get the absolute path below the read root."""
    return os.path.join(getReadRoot(), relativePath)


def getWritePath(relativePath):
    """Get the absolute path below the write root."""
    return os.path.join(getWriteRoot(), relativePath)


def getExistingPath(relativePath):
    """Get the path of an existing file, reading root first.

    Parameters
    ----------
    relativePath : str
        The path relative to a data root.

    Returns
    -------
    str or None
        The path of the first copy found below the read root, then below
        the write root, or None when neither copy exists.
    """
    for root in (getReadRoot(), getWriteRoot()):
        path = os.path.join(root, relativePath)
        if os.path.exists(path):
            return path
    return None


def getSearchedPaths(relativePath):
    """Get the two paths that are searched for a file, for error messages."""
    return [os.path.join(getReadRoot(), relativePath),
            os.path.join(getWriteRoot(), relativePath)]


def getBaseUrl():
    """Get the base URL of the LVM reduced data on the SDSS SAS."""
    return BASE_URL


def getFrameUrl(relativePath):
    """Get the download URL of a file.

    Parameters
    ----------
    relativePath : str
        The path relative to a data root.

    Returns
    -------
    str
        The URL on the SDSS SAS.
    """
    return BASE_URL + relativePath.replace(os.sep, '/')


def getSasCredentials():
    """Get the SDSS SAS account from the environment.

    Returns
    -------
    tuple of str
        The user name and the password.

    Raises
    ------
    RuntimeError
        One of the two environment variables is not set.
    """
    missing = [name for name in (ENV_SAS_USERNAME, ENV_SAS_PASSWORD)
               if not os.environ.get(name)]
    if missing:
        raise RuntimeError(
            f'the environment variable(s) {", ".join(missing)} not set; '
            f'zlvm downloads the LVM data from the SDSS-V SAS working area, '
            f'which needs an LVM SAS account.  Without the account zlvm can '
            f'only read the data that is already in the two trees.  Export '
            f'the account, e.g.\n'
            f'  export {ENV_SAS_USERNAME}=<your-sas-user-name>\n'
            f'  export {ENV_SAS_PASSWORD}=<your-sas-password>')
    return os.environ[ENV_SAS_USERNAME], os.environ[ENV_SAS_PASSWORD]
