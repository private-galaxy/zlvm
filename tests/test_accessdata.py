"""
Runnable checks of zlvm.accessdata.

Usage:
    python tests/test_accessdata.py
    pytest tests/test_accessdata.py

The checks need neither network access nor the real data.  The read root,
the write root and the account are redirected to temporary directories,
and the HTTP layer is replaced by a stub that fails the check when it is
called without being expected.
"""

import os
import sys
import tempfile

import numpy as np
from astropy.io import fits
from astropy.table import Table

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from zlvm.accessdata import auto, local, online, utils  # noqa: E402


class environment:
    """Set the zlvm environment variables for the duration of a check."""

    names = (utils.ENV_READ_ROOT, utils.ENV_SAS_USERNAME,
             utils.ENV_SAS_PASSWORD)

    def __init__(self, readRoot=None, username=None, password=None):
        self.values = dict(zip(self.names, (readRoot, username, password)))

    def __enter__(self):
        self.saved = {name: os.environ.get(name) for name in self.names}
        for name, value in self.values.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        return self

    def __exit__(self, *exc):
        for name, value in self.saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        return False


class roots:
    """Redirect the read root and the write root to temporary directories."""

    def __enter__(self):
        self.saved = utils.WRITE_ROOT
        self.readRoot = tempfile.mkdtemp()
        self.writeRoot = tempfile.mkdtemp()
        utils.WRITE_ROOT = self.writeRoot
        self.env = environment(
            readRoot=self.readRoot, username='user', password='password')
        self.env.__enter__()
        return self

    def __exit__(self, *exc):
        self.env.__exit__(*exc)
        utils.WRITE_ROOT = self.saved
        return False


def _blocked(*args, **kwargs):
    """Fail the check when the code under test tries to use the network."""
    raise AssertionError(f'unexpected HTTP request: {args} {kwargs}')


class _Response:
    """Stand-in for a streaming requests response."""

    def __init__(self, status, blocks=()):
        self.status_code = status
        self.blocks = list(blocks)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f'HTTP {self.status_code}')

    def iter_content(self, size):
        yield from self.blocks


def _fits(path, column='tileid', values=(1, 2, 3)):
    """Write a minimal drpall-like FITS file."""
    table = Table({column: np.array(values)})
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fits.BinTableHDU(table).writeto(path, overwrite=True)
    return path


def test_frame_relative_path():
    """The naming convention of a frame is stable."""
    cases = [
        ('1.2.0', '0011XX', 11111, 60191, 4297, 'lvmSFrame',
         '1.2.0/0011XX/11111/60191/lvmSFrame-00004297.fits'),
        ('1.2.0', '0011XX', '11111', '60191', '00004297', 'lvmSFrame',
         '1.2.0/0011XX/11111/60191/lvmSFrame-00004297.fits'),
        ('1.2.0', '0011XX', np.int64(11111), np.int64(60191), np.int64(4297),
         'lvmCFrame', '1.2.0/0011XX/11111/60191/lvmCFrame-00004297.fits'),
    ]
    for *args, expected in cases:
        got = utils.getFrameRelativePath(*args)
        assert got == os.path.join(*expected.split('/')), (args, got)

    invalid = [
        dict(DRPVER=None, TILEGRP='0011XX', TILEID=1, MJD=1, EXPNUM=1),
        dict(DRPVER='', TILEGRP='0011XX', TILEID=1, MJD=1, EXPNUM=1),
        dict(DRPVER='1.2.0', TILEGRP='0011XX', TILEID=1.5, MJD=1, EXPNUM=1),
        dict(DRPVER='1.2.0', TILEGRP='0011XX', TILEID=1, MJD=1, EXPNUM=''),
        dict(DRPVER='1.2.0', TILEGRP='a/b', TILEID=1, MJD=1, EXPNUM=1),
    ]
    for kwargs in invalid:
        try:
            utils.getFrameRelativePath(**kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError(f'{kwargs} should raise ValueError')


def test_drpall_relative_path():
    """The drpall file sits next to the version directories."""
    got = utils.getDrpallRelativePath('1.2.0')
    assert got == os.path.join('1.2.0', 'drpall-1.2.0.fits'), got


def test_read_root():
    """The read root follows the environment variable, else the default."""
    with environment():
        got = utils.getReadRoot()
        expected = os.path.abspath(os.path.expanduser(
            '~/data/sdss/lvm/spectro/redux/'))
        assert got == expected, got

    tempdir = tempfile.mkdtemp()
    with environment(readRoot=tempdir):
        assert utils.getReadRoot() == tempdir, utils.getReadRoot()

    # a configured but missing directory is an error, not a fallback
    missing = os.path.join(tempfile.mkdtemp(), 'nonexistent')
    with environment(readRoot=missing):
        try:
            utils.getReadRoot()
        except RuntimeError as err:
            assert utils.ENV_READ_ROOT in str(err), str(err)
            assert missing in str(err), str(err)
        else:
            raise AssertionError(
                'a missing read root should raise RuntimeError')


def test_write_root_is_fixed():
    """The write root is a single path that does not depend on anything."""
    expected = os.path.abspath(os.path.expanduser(
        '~/data/sdss/lvm-api/spectro/redux/'))
    assert utils.getWriteRoot() == expected, utils.getWriteRoot()


def test_search_order():
    """A file is looked up in the read root before the write root."""
    with roots():
        relative = os.path.join('1.2.0', 'x.fits')
        assert utils.getExistingPath(relative) is None

        writePath = utils.getWritePath(relative)
        os.makedirs(os.path.dirname(writePath), exist_ok=True)
        open(writePath, 'w').close()
        assert utils.getExistingPath(relative) == writePath

        readPath = utils.getReadPath(relative)
        os.makedirs(os.path.dirname(readPath), exist_ok=True)
        open(readPath, 'w').close()
        assert utils.getExistingPath(relative) == readPath, 'read root first'

        assert utils.getSearchedPaths(relative) == [readPath, writePath]


def test_sas_credentials():
    """The SAS account is read from the environment only."""
    with environment():
        try:
            utils.getSasCredentials()
        except RuntimeError as err:
            assert utils.ENV_SAS_USERNAME in str(err), str(err)
            assert utils.ENV_SAS_PASSWORD in str(err), str(err)
            assert 'export' in str(err), str(err)
        else:
            raise AssertionError('a missing account should raise RuntimeError')

    with environment(username='user'):
        try:
            utils.getSasCredentials()
        except RuntimeError as err:
            assert utils.ENV_SAS_PASSWORD in str(err), str(err)
        else:
            raise AssertionError(
                'a missing password should raise RuntimeError')

    with environment(username='user', password='password'):
        assert utils.getSasCredentials() == ('user', 'password')


def test_frame_url():
    """The download URL uses the SAS layout with forward slashes."""
    relative = utils.getFrameRelativePath(
        '1.2.0', '0011XX', 11111, 60191, 4297)
    url = utils.getFrameUrl(relative)
    assert url.startswith(utils.getBaseUrl()), url
    assert '\\' not in url, url
    assert url.endswith(
        '1.2.0/0011XX/11111/60191/lvmSFrame-00004297.fits'), url


def test_download_writes_atomically():
    """A download lands in the write root and leaves no .part file."""
    with roots() as tmp:
        original = online._get
        online._get = lambda url, headers: _Response(200, [b'abc', b'def'])
        try:
            relative = os.path.join('1.2.0', 'x.fits')
            path = online.downloadFile(relative, verbose=False)
            assert path == utils.getWritePath(relative), path
            assert os.path.dirname(path).startswith(tmp.writeRoot), path
            with open(path, 'rb') as stream:
                assert stream.read() == b'abcdef'
            assert not os.path.exists(f'{path}.part')
        finally:
            online._get = original


def test_download_resumes():
    """A .part file is continued with a range request."""
    with roots() as tmp:
        seen = {}

        def fakeGet(url, headers):
            seen.update(headers)
            return _Response(206, [b'def'])

        original = online._get
        online._get = fakeGet
        try:
            relative = os.path.join('1.2.0', 'x.fits')
            path = utils.getWritePath(relative)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(f'{path}.part', 'wb') as stream:
                stream.write(b'abc')

            got = online.downloadFile(relative, verbose=False)
            assert seen.get('Range') == 'bytes=3-', seen
            with open(got, 'rb') as stream:
                assert stream.read() == b'abcdef'
            assert not os.path.exists(f'{path}.part')
            assert os.path.dirname(got).startswith(tmp.writeRoot), got
        finally:
            online._get = original


def test_download_restarts_when_range_is_ignored():
    """A server that ignores the range request gets a fresh file."""
    with roots():
        original = online._get
        online._get = lambda url, headers: _Response(200, [b'xyz'])
        try:
            relative = os.path.join('1.2.0', 'x.fits')
            path = utils.getWritePath(relative)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(f'{path}.part', 'wb') as stream:
                stream.write(b'abc')

            got = online.downloadFile(relative, verbose=False)
            with open(got, 'rb') as stream:
                assert stream.read() == b'xyz', (
                    'the stale prefix must be dropped')
        finally:
            online._get = original


def test_download_accepts_a_complete_partial_file():
    """A 416 response means the .part file already holds the whole file."""
    with roots():
        original = online._get
        online._get = lambda url, headers: _Response(416)
        try:
            relative = os.path.join('1.2.0', 'x.fits')
            path = utils.getWritePath(relative)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(f'{path}.part', 'wb') as stream:
                stream.write(b'whole file')

            got = online.downloadFile(relative, verbose=False)
            with open(got, 'rb') as stream:
                assert stream.read() == b'whole file'
            assert not os.path.exists(f'{path}.part')
        finally:
            online._get = original


def test_download_of_a_missing_file():
    """A 404 becomes a FileNotFoundError that lists the searched paths."""
    with roots():
        original = online._get
        online._get = lambda url, headers: _Response(404)
        try:
            relative = os.path.join('1.2.0', 'x.fits')
            try:
                online.downloadFile(relative, verbose=False)
            except FileNotFoundError as err:
                assert 'does not exist' in str(err), str(err)
                for path in utils.getSearchedPaths(relative):
                    assert path in str(err), (path, str(err))
            else:
                raise AssertionError('a 404 should raise FileNotFoundError')
        finally:
            online._get = original


def test_download_skips_an_existing_file():
    """An existing copy needs no request at all."""
    with roots():
        relative = os.path.join('1.2.0', 'x.fits')
        path = utils.getWritePath(relative)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'wb') as stream:
            stream.write(b'local')

        original = online._get
        online._get = _blocked
        try:
            assert online.downloadFile(relative, verbose=False) == path
        finally:
            online._get = original


def test_download_needs_an_account():
    """A missing account fails before anything is written."""
    with roots():
        env = environment(readRoot=tempfile.mkdtemp(),
                          username=None, password=None)
        env.__enter__()
        try:
            relative = os.path.join('1.2.0', 'x.fits')
            try:
                online.downloadFile(relative, verbose=False)
            except RuntimeError as err:
                assert utils.ENV_SAS_USERNAME in str(err), str(err)
            else:
                raise AssertionError('a missing account should raise')
            assert not os.path.exists(utils.getWritePath(relative))
            assert not os.path.exists(
                os.path.dirname(utils.getWritePath(relative)))
        finally:
            env.__exit__()


def test_local_frame_is_missing():
    """The read root only reader reports a missing frame."""
    with roots():
        relative = utils.getFrameRelativePath('1.2.0', '0011XX', 1, 2, 3)
        path = utils.getReadPath(relative)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fits.PrimaryHDU().writeto(path)

        frame = local.loadFrame('1.2.0', '0011XX', 1, 2, 3)
        frame.close()

        try:
            local.loadFrame('1.2.0', '0011XX', 9, 9, 9)
        except FileNotFoundError:
            pass
        else:
            raise AssertionError('a missing local frame should raise')


def test_auto_prefers_the_read_root():
    """A frame of the read root is opened without a download."""
    with roots():
        relative = utils.getFrameRelativePath('1.2.0', '0011XX', 1, 2, 3)
        path = utils.getReadPath(relative)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fits.PrimaryHDU(np.zeros(3)).writeto(path)

        original = online.downloadFile
        online.downloadFile = _blocked
        try:
            frame = auto.loadFrame('1.2.0', '0011XX', 1, 2, 3)
            assert frame.filename() == path, frame.filename()
            frame.close()
        finally:
            online.downloadFile = original


def test_auto_downloads_a_missing_frame():
    """A frame that neither root holds is downloaded and then opened."""
    with roots():
        relative = utils.getFrameRelativePath('1.2.0', '0011XX', 1, 2, 3)
        calls = []

        def fakeDownload(relativePath, verbose=True):
            calls.append(relativePath)
            path = utils.getWritePath(relativePath)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            fits.PrimaryHDU(np.zeros(3)).writeto(path)
            return path

        original = online.downloadFile
        online.downloadFile = fakeDownload
        try:
            frame = auto.loadFrame('1.2.0', '0011XX', 1, 2, 3)
            assert calls == [relative], calls
            assert frame[0].data.shape == (3,)
            frame.close()
            assert os.path.exists(utils.getWritePath(relative))
            assert not os.path.exists(utils.getReadPath(relative))
        finally:
            online.downloadFile = original


def test_drpall_is_a_table():
    """The drpall file is returned as an astropy table."""
    with roots():
        path = utils.getReadPath(utils.getDrpallRelativePath('1.2.0'))
        _fits(path, column='expnum', values=(1, 2, 3))

        table = local.loadDrpall('1.2.0')
        assert isinstance(table, Table), type(table)
        assert list(table['expnum']) == [1, 2, 3]

        table = auto.loadDrpall('1.2.0')
        assert list(table['expnum']) == [1, 2, 3]


def test_auto_downloads_a_missing_drpall():
    """A missing drpall file is downloaded instead of raising."""
    with roots():
        calls = []

        def fakeDownload(relativePath, verbose=True):
            calls.append(relativePath)
            path = utils.getWritePath(relativePath)
            return _fits(path, column='expnum', values=(7,))

        original = online.downloadFile
        online.downloadFile = fakeDownload
        try:
            table = auto.loadDrpall('1.2.0')
            assert calls == [utils.getDrpallRelativePath('1.2.0')], calls
            assert list(table['expnum']) == [7]
        finally:
            online.downloadFile = original


if __name__ == '__main__':
    checks = [obj for name, obj in sorted(globals().items())
              if name.startswith('test_') and callable(obj)]
    for check in checks:
        check()
        print(f'PASS {check.__name__}')
    print(f'{len(checks)} checks passed')
