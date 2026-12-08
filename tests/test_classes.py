"""
Runnable checks of zlvm.classes.

Usage:
    python tests/test_classes.py
    pytest tests/test_classes.py

The checks build a small row-stacked spectrum file in a temporary
directory, so they need neither network access nor the real data.
"""

import os
import sys
import tempfile

import numpy as np
from astropy import units as u
from astropy.io import fits
from astropy.table import Table

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from zlvm.accessdata import utils  # noqa: E402
from zlvm.classes.line import Line  # noqa: E402
from zlvm.classes.rss import RowStackedSpectra  # noqa: E402
from zlvm.classes.spectrum import Spectrum  # noqa: E402

# the synthetic exposure: 5 fibers, 200 wavelength pixels
DRPVER, TILEGRP, TILEID, MJD, EXPNUM = '1.2.0', '0011XX', 11111, 60191, 4297
NFIBER, NWAVE = 5, 200
WAVE = np.linspace(5540., 5615., NWAVE)
AMPLITUDE = 5577.
SIGMA = 3.
OFFSET = 1.
MASKED_PIXELS = (30, 31)

SLITMAP = Table({
    'fiberid': np.arange(1, NFIBER + 1),
    'targettype': ['science', 'science', 'SKY', 'standard', 'science'],
    'fibstatus': np.array([0, 0, 0, 1, 0]),
})


def _gaussian(x, amplitude, mean, sigma, offset):
    """The line shape of the synthetic spectra."""
    return amplitude * np.exp(-(x - mean) ** 2 / (2. * sigma ** 2)) + offset


def _image(name, data, bunit=None):
    """Build an image extension with an optional BUNIT."""
    hdu = fits.ImageHDU(np.asarray(data, dtype=float), name=name)
    if bunit is not None:
        hdu.header['BUNIT'] = bunit
    return hdu


def makeFrame(path, sky=True, extra=True):
    """Write a minimal lvmSFrame-like FITS file."""
    flux = np.array([_gaussian(WAVE, 10. * (i + 1), AMPLITUDE, SIGMA, OFFSET)
                     for i in range(NFIBER)])
    ivar = np.full((NFIBER, NWAVE), 100.)
    mask = np.zeros((NFIBER, NWAVE), dtype=np.int32)
    # fiber 1 (row 0) carries two bad pixels
    ivar[0, list(MASKED_PIXELS)] = 0.
    mask[0, list(MASKED_PIXELS)] = 1

    hdus = fits.HDUList([fits.PrimaryHDU()])
    hdus.append(_image('WAVE', WAVE, 'Angstrom'))
    hdus.append(_image('FLUX', flux, 'erg / (Angstrom s cm2)'))
    hdus.append(_image('IVAR', ivar, 'erg-2 s-2 cm4 Angstrom2'))
    maskHdu = fits.ImageHDU(mask, name='MASK')
    hdus.append(maskHdu)
    if sky:
        hdus.append(_image('LSF', np.full((NFIBER, NWAVE), 2.5), 'Angstrom'))
        hdus.append(_image(
            'SKY', np.full((NFIBER, NWAVE), 0.5), 'erg / (Angstrom s cm2)'))
        hdus.append(_image(
            'SKY_IVAR', np.full((NFIBER, NWAVE), 100.),
            'erg-2 s-2 cm4 Angstrom2'))
    if extra:
        hdus.append(fits.BinTableHDU(SLITMAP, name='SLITMAP'))

    os.makedirs(os.path.dirname(path), exist_ok=True)
    hdus.writeto(path, overwrite=True)
    return path


class readRoot:
    """Point the read root at a temporary directory."""

    def __enter__(self):
        self.saved = (utils.WRITE_ROOT,
                      os.environ.get(utils.ENV_READ_ROOT))
        self.tempdir = tempfile.mkdtemp()
        utils.WRITE_ROOT = os.path.join(self.tempdir, 'write')
        os.environ[utils.ENV_READ_ROOT] = self.tempdir
        self.relative = utils.getFrameRelativePath(
            DRPVER, TILEGRP, TILEID, MJD, EXPNUM)
        self.path = utils.getReadPath(self.relative)
        return self

    def __exit__(self, *exc):
        utils.WRITE_ROOT = self.saved[0]
        if self.saved[1] is None:
            os.environ.pop(utils.ENV_READ_ROOT, None)
        else:
            os.environ[utils.ENV_READ_ROOT] = self.saved[1]
        return False


def _rss(**kwargs):
    """Build a RowStackedSpectra of the temporary read root."""
    return RowStackedSpectra(DRPVER, TILEGRP, TILEID, MJD, EXPNUM, **kwargs)


def test_unmasked_data_default():
    """The default keeps the science fibers with a good status."""
    with readRoot() as tmp:
        makeFrame(tmp.path)
        with _rss() as rss:
            data = rss.getUnmaskedData()
            assert isinstance(data, dict), type(data)
            assert data is rss.data, 'the result is cached'
            assert data['flux'].shape == (3, NWAVE), data['flux'].shape
            assert data['wavelength'].shape == (NWAVE,)
            assert isinstance(data['slitmap'], Table), type(data['slitmap'])
            assert list(data['slitmap']['fiberid']) == [1, 2, 5]


def test_unmasked_data_keys():
    """A sky subtracted frame also reports the sky and the line spread."""
    with readRoot() as tmp:
        makeFrame(tmp.path)
        with _rss() as rss:
            data = rss.getUnmaskedData()
            for key in ('wavelength', 'flux', 'error', 'ivar', 'mask',
                        'slitmap', 'lsf', 'sky', 'sky_ivar', 'sky_error'):
                assert key in data, (key, sorted(data))
            assert np.allclose(data['error'][data['ivar'] > 0.], 0.1)
            assert np.isinf(data['error'][data['ivar'] == 0.]).all()
            assert np.allclose(data['sky_error'], 0.1)

        # a frame without the sky extensions reports only the common keys
        makeFrame(tmp.path, sky=False)
        with _rss() as rss:
            data = rss.getUnmaskedData()
            assert 'sky' not in data, sorted(data)
            assert 'lsf' not in data, sorted(data)


def test_unmasked_data_targettype():
    """The target types are accepted as a string and as a list."""
    with readRoot() as tmp:
        makeFrame(tmp.path)
        with _rss() as rss:
            data = rss.getUnmaskedData(targettype='science')
            assert data['flux'].shape[0] == 3, data['flux'].shape

            data = rss.getUnmaskedData(targettype=['SKY'])
            assert list(data['slitmap']['fiberid']) == [3]

            data = rss.getUnmaskedData(
                targettype=['science', 'SKY', 'standard'])
            # fiber 4 is a standard fiber with a bad status
            assert list(data['slitmap']['fiberid']) == [1, 2, 3, 5]

    with readRoot() as tmp:
        makeFrame(tmp.path)
        with _rss() as rss:
            for targettype in ('foo', ['science', 'foo'], [None]):
                try:
                    rss.getUnmaskedData(targettype=targettype)
                except ValueError as err:
                    assert 'targettype' in str(err), str(err)
                else:
                    raise AssertionError(
                        f'{targettype!r} should raise ValueError')


def test_unmasked_data_units():
    """with_unit attaches the units of the extensions."""
    with readRoot() as tmp:
        makeFrame(tmp.path)
        with _rss() as rss:
            data = rss.getUnmaskedData(with_unit=True)
            assert data['wavelength'].unit == u.Angstrom
            assert data['flux'].unit == u.Unit('erg / (Angstrom s cm2)')
            assert data['error'].unit == u.Unit('erg / (Angstrom s cm2)')
            assert data['sky'].unit == u.Unit('erg / (Angstrom s cm2)')


def test_fiber_spectrum():
    """One fiber is read from the file, without the other fibers."""
    with readRoot() as tmp:
        makeFrame(tmp.path)
        with _rss() as rss:
            spectrum = rss.getFiberSpectrum(1)
            assert len(spectrum['wavelength']) == NWAVE - len(MASKED_PIXELS)
            for key in ('wavelength', 'flux', 'ivar', 'error', 'mask',
                        'lsf', 'sky', 'sky_ivar', 'sky_error'):
                assert key in spectrum, (key, sorted(spectrum))
                assert spectrum[key].shape == spectrum['wavelength'].shape, key

            # the masked pixels are gone
            assert spectrum['mask'].sum() == 0
            keep = np.ones(NWAVE, dtype=bool)
            keep[list(MASKED_PIXELS)] = False
            expected = _gaussian(WAVE, 10., AMPLITUDE, SIGMA, OFFSET)
            assert np.allclose(spectrum['flux'], expected[keep])

            # the spectrum of another fiber is a factor two brighter; the
            # constant continuum is the same in every fiber
            other = rss.getFiberSpectrum(2)
            assert len(other['flux']) == NWAVE
            assert np.allclose(
                other['flux'][keep] - OFFSET,
                2. * (spectrum['flux'] - OFFSET))

            # the mask can be kept
            full = rss.getFiberSpectrum(1, apply_mask=False)
            assert len(full['wavelength']) == NWAVE
            assert full['mask'].sum() == len(MASKED_PIXELS)
            assert np.isinf(full['error'][list(MASKED_PIXELS)]).all()


def test_fiber_spectrum_of_an_unknown_fiber():
    """An unknown fiber ID names itself."""
    with readRoot() as tmp:
        makeFrame(tmp.path)
        with _rss() as rss:
            for fiberid in (99, 0, -1):
                try:
                    rss.getFiberSpectrum(fiberid)
                except ValueError as err:
                    assert str(fiberid) in str(err), str(err)
                else:
                    raise AssertionError(f'{fiberid} should raise ValueError')


def test_fiber_spectrum_is_independent():
    """The spectrum of a fiber does not need getUnmaskedData first."""
    with readRoot() as tmp:
        makeFrame(tmp.path)
        with _rss() as rss:
            spectrum = rss.getFiberSpectrum(3)
            assert not hasattr(rss, 'data'), 'no full table is materialised'
            # fiber 3 has no masked pixel, so the whole grid is kept
            assert len(spectrum['wavelength']) == NWAVE


def test_missing_extension():
    """A frame without a required extension is rejected."""
    with readRoot() as tmp:
        makeFrame(tmp.path, extra=False)
        with _rss() as rss:
            try:
                rss.getFiberSpectrum(1)
            except ValueError as err:
                assert 'SLITMAP' in str(err), str(err)
            else:
                raise AssertionError('a missing extension should raise')


def test_close_and_context_manager():
    """The file is closed and can be opened again."""
    with readRoot() as tmp:
        makeFrame(tmp.path)
        rss = _rss()
        assert rss.frame is not None
        rss.close()
        assert rss._frame is None
        assert rss.frame is not None, 'the frame is opened again on demand'
        rss.close()

        with _rss() as rss:
            assert rss.frame is not None
        assert rss._frame is None, 'the context manager closes the file'


def test_slitmap_is_a_table():
    """The slitmap holds one row per fiber."""
    with readRoot() as tmp:
        makeFrame(tmp.path)
        with _rss() as rss:
            assert isinstance(rss.slitmap, Table), type(rss.slitmap)
            assert len(rss.slitmap) == NFIBER
            assert list(rss.slitmap['fiberid']) == list(range(1, NFIBER + 1))


def test_spectrum_shape_is_checked():
    """A spectrum of mismatched arrays is rejected."""
    Spectrum(WAVE, np.zeros(NWAVE))
    Spectrum(WAVE, np.zeros(NWAVE), error=np.zeros(NWAVE))
    for kwargs in (dict(flux=np.zeros(NWAVE - 1)),
                   dict(flux=np.zeros(NWAVE), error=np.zeros(NWAVE - 1)),
                   dict(flux=np.zeros(NWAVE), ivar=np.zeros((2, NWAVE)))):
        try:
            Spectrum(WAVE, **kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError(f'{sorted(kwargs)} should raise ValueError')


def _line(size=NWAVE):
    """Build a Line on the synthetic flux of one fiber."""
    flux = _gaussian(WAVE, 10., AMPLITUDE, SIGMA, OFFSET)
    return Line(wavelength=WAVE[:size], flux=flux[:size])


def test_single_gaussian_fit():
    """A clean Gaussian is recovered."""
    line = _line()
    result = line.singleGaussianFit()
    assert result['success'] is True
    assert np.isclose(result['amplitude'], 10., atol=1e-3), result
    assert np.isclose(result['centroid'], AMPLITUDE, atol=1e-3), result
    assert np.isclose(result['sigma'], SIGMA, atol=1e-3), result
    assert np.isclose(result['fwhm'], 2.35482 * SIGMA, atol=1e-2), result
    assert np.allclose(result['model_flux'], line.flux, atol=1e-3)
    assert line.single_gaussian_fit_centroid == result['centroid']


def test_single_gaussian_fit_with_nan():
    """A non-finite point is left out instead of failing the fit."""
    flux = _gaussian(WAVE, 10., AMPLITUDE, SIGMA, OFFSET)
    flux[NWAVE // 2] = np.nan
    result = Line(wavelength=WAVE, flux=flux).singleGaussianFit()
    assert result['success'] is True, result
    assert np.isclose(result['centroid'], AMPLITUDE, atol=0.5), result


def test_single_gaussian_fit_of_nan():
    """An all-NaN line reports a failed fit instead of raising."""
    flux = np.full(NWAVE, np.nan)
    line = Line(wavelength=WAVE, flux=flux)
    result = line.singleGaussianFit()
    assert result['success'] is False, result
    assert np.isnan(result['centroid']), result
    assert np.isnan(result['fwhm']), result
    assert np.all(np.isnan(result['model_flux']))
    assert np.isnan(line.single_gaussian_fit_centroid)


def test_single_gaussian_fit_of_a_short_line():
    """Fewer points than a Gaussian needs returns a failed fit."""
    for size in (0, 1, 4):
        result = _line(size=size).singleGaussianFit()
        assert result['success'] is False, (size, result)
        assert np.isnan(result['centroid']), (size, result)


def test_single_gaussian_fit_of_a_flat_line():
    """A flat line leaves the amplitude at the boundary, not negative."""
    flux = np.ones(NWAVE)
    result = Line(wavelength=WAVE, flux=flux).singleGaussianFit()
    if result['success']:
        assert result['amplitude'] >= 0., result
        assert result['sigma'] >= 0., result
        assert result['fwhm'] >= 0., result
    else:
        assert np.isnan(result['centroid']), result


def test_single_gaussian_fit_of_a_faint_line():
    """A line of the order of a real sky line is recovered.

    The flux of a real frame is about 1e-13 erg / (Angstrom s cm2), which
    is small enough to break the steps of a bounded fit unless the flux is
    scaled first.
    """
    amplitude = 5e-13
    flux = _gaussian(WAVE, amplitude, AMPLITUDE, 0.7, 4e-14)
    result = Line(wavelength=WAVE, flux=flux).singleGaussianFit()
    assert result['success'] is True, result
    assert np.isclose(result['amplitude'], amplitude, rtol=1e-3), result
    assert np.isclose(result['centroid'], AMPLITUDE, atol=1e-2), result
    assert np.isclose(result['sigma'], 0.7, atol=1e-3), result
    assert np.isclose(result['offset'], 4e-14, rtol=1e-3), result
    assert np.allclose(result['model_flux'], flux, rtol=1e-3, atol=1e-16)


if __name__ == '__main__':
    checks = [obj for name, obj in sorted(globals().items())
              if name.startswith('test_') and callable(obj)]
    for check in checks:
        check()
        print(f'PASS {check.__name__}')
    print(f'{len(checks)} checks passed')
