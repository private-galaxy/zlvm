'''
Class for handling the LVM row-stacked spectra (RSS) data.

An RSS file holds one row per fiber: the FLUX, IVAR and MASK extensions
are indexed as [fiber, wavelength].  Use ``getFiberSpectrum`` for the
spectrum of one fiber; it reads only that row, so a 511 MB frame does not
have to be loaded in full.  Use ``getUnmaskedData`` for the arrays of the
fibers without known issues; it reads every row of the requested fibers.
'''
import numpy as np
from astropy import units as u
from astropy.table import Table
from functools import cached_property
from ..accessdata.auto import loadFrame

# extensions that every RSS frame holds
_REQUIRED_EXTENSIONS = ('FLUX', 'IVAR', 'MASK', 'WAVE', 'SLITMAP')

# extensions that only some frame types hold, e.g., a sky subtracted frame
# (lvmSFrame) holds them, the frame before the sky subtraction does not
_OPTIONAL_EXTENSIONS = ('LSF', 'SKY', 'SKY_IVAR')

# target types of the slitmap; these are all the values that DR20 holds
_ALLOWED_TARGETTYPES = ('science', 'SKY', 'standard')

# fiber status of the slitmap that marks a good fiber
_FIBSTATUS_GOOD = 0


class RowStackedSpectra:
    """The row-stacked spectra (RSS) of one LVM exposure.

    Parameters
    ----------
    DRPVER, TILEGRP, TILEID, MJD, EXPNUM : str or int
        The identifiers of the frame, see ``utils.getFrameRelativePath``.
    frameType : str, optional
        The frame type, e.g., 'lvmSFrame' (default) or 'lvmCFrame'.

    Notes
    -----
    ``frame`` opens a FITS file and keeps it open, so use the object as a
    context manager, or call ``close()`` when you are done with it::

        with RowStackedSpectra(...) as rss:
            spectrum = rss.getFiberSpectrum(975)
    """

    def __init__(
            self, DRPVER, TILEGRP, TILEID, MJD, EXPNUM,
            frameType='lvmSFrame'):
        self.DRPVER = DRPVER
        self.TILEGRP = TILEGRP
        self.TILEID = TILEID
        self.MJD = MJD
        self.EXPNUM = EXPNUM
        self.frameType = frameType
        self._frame = None

    @property
    def frame(self):
        """The open FITS file of this exposure."""
        if self._frame is None:
            self._frame = loadFrame(
                self.DRPVER, self.TILEGRP, self.TILEID,
                self.MJD, self.EXPNUM, self.frameType)
            self._checkExtensions()
        return self._frame

    @property
    def info(self):
        """Print the extensions of the open FITS file."""
        self.frame.info()

    def close(self):
        """Close the FITS file; the object may be used again afterwards."""
        if self._frame is not None:
            self._frame.close()
            self._frame = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def _checkExtensions(self):
        """Raise ValueError when a required extension is missing."""
        names = [hdu.name for hdu in self._frame]
        missing = [name for name in _REQUIRED_EXTENSIONS
                   if name not in names]
        if missing:
            raise ValueError(
                f'{self.frameType} does not hold the extension(s) {missing}; '
                f'it holds {names}')

    @cached_property
    def slitmap(self):
        """The fiber positions of this exposure, as a table."""
        return Table(self.frame['SLITMAP'].data)

    def _getOptionalExtensions(self):
        """Get the optional extensions that this frame holds."""
        names = [hdu.name for hdu in self.frame]
        return [name for name in _OPTIONAL_EXTENSIONS if name in names]

    @staticmethod
    def _getTargetTypes(targettype):
        """Turn the target types into a list and check them."""
        if isinstance(targettype, str):
            targettype = [targettype]
        targettype = list(targettype)
        invalid = [name for name in targettype
                   if name not in _ALLOWED_TARGETTYPES]
        if invalid:
            raise ValueError(
                f'targettype {invalid} is not valid; '
                f'valid targettype: {list(_ALLOWED_TARGETTYPES)}')
        return targettype

    @staticmethod
    def _getUnit(frame, name):
        """Get the unit of an extension; unitless when it has no BUNIT."""
        bunit = frame[name].header.get('BUNIT')
        return u.Unit(bunit) if bunit else u.dimensionless_unscaled

    @staticmethod
    def _getError(ivar):
        """Get the flux uncertainty from the inverse variance."""
        # IVAR=0 means "bad value with an effectively infinite error"
        error = np.full_like(ivar, np.inf, dtype=float)
        error[ivar > 0.] = 1. / np.sqrt(ivar[ivar > 0.])
        return error

    def getUnmaskedData(
            self, targettype=('science',), with_unit=False):
        """Get the RSS data of the fibers without known issues.

        Parameters
        ----------
        targettype : str or sequence of str, optional
            The target types to keep; 'science' (default), 'SKY' or
            'standard'.
        with_unit : bool, optional
            Attach the unit of each extension with ``astropy.units``.

        Returns
        -------
        dict
            The keys 'wavelength' (the wavelength grid), 'flux', 'error',
            'ivar', 'mask' and 'slitmap' (one row per kept fiber), and,
            when the frame holds them, 'lsf', 'sky', 'sky_ivar' and
            'sky_error'.  The per-fiber arrays are indexed as
            [fiber, wavelength].  The dict is also stored as ``data``, so
            that a later call returns the same arrays; a call with a
            different ``targettype`` replaces it.

        Notes
        -----
        The arrays of every requested fiber are read, which is about
        1.4 GB for one DR20 exposure.  Use ``getFiberSpectrum`` when you
        need one fiber only.

        The returned dict and ``self.data`` are the same object; do not
        modify the arrays in place unless you mean to change the cache.
        """
        targettype = self._getTargetTypes(targettype)
        frame = self.frame

        # fibers with good status and with the given target type
        slitmap = self.slitmap
        cond = slitmap['fibstatus'] == _FIBSTATUS_GOOD
        cond &= np.isin(slitmap['targettype'], targettype)

        # wavelengths grid: linear, in [Angstrom], air
        wave = frame['WAVE'].data
        if with_unit:
            wave = wave * self._getUnit(frame, 'WAVE')

        # flux arrays for the good fibers, in [erg / (Angstrom s cm2)]
        flux = frame['FLUX'].data[cond]
        if with_unit:
            flux = flux * self._getUnit(frame, 'FLUX')

        # flux errors (i.e., standard deviations) for the good fibers
        ivar = frame['IVAR'].data[cond]
        error = self._getError(ivar)
        if with_unit:
            ivar = ivar * self._getUnit(frame, 'IVAR')
            error = error * self._getUnit(frame, 'FLUX')

        # wavelength pixel mask; mask=0: ok, mask!=0: should not use
        mask = frame['MASK'].data[cond]

        data = {
            'slitmap': slitmap[cond],
            'flux': flux,
            'error': error,
            'ivar': ivar,
            'mask': mask,
            'wavelength': wave,
        }

        # the extensions of the sky subtracted frame
        for name in self._getOptionalExtensions():
            values = frame[name].data[cond]
            if name == 'SKY_IVAR':
                skyError = self._getError(values)
                if with_unit:
                    skyError = skyError * self._getUnit(frame, 'SKY')
                data['sky_error'] = skyError
            if with_unit:
                values = values * self._getUnit(frame, name)
            data[name.lower()] = values

        self.data = data
        return self.data

    def _getFiberIndex(self, fiberid):
        """Get the row of a fiber in the per-fiber arrays."""
        fiberids = np.asarray(self.slitmap['fiberid'])
        index = np.where(fiberids == fiberid)[0]
        if len(index) == 0:
            raise ValueError(
                f'fiber ID {fiberid} not found; the fiber IDs run from '
                f'{fiberids.min()} to {fiberids.max()}')
        if len(index) > 1:
            raise ValueError(
                f'fiber ID {fiberid} is not unique in the slitmap')
        return int(index[0])

    def _readRow(self, name, index):
        """Read one row of a [fiber, wavelength] extension."""
        hdu = self.frame[name]
        section = getattr(hdu, 'section', None)
        if section is not None:
            # read this row only, not the whole extension
            return np.array(section[index, :])
        return np.array(hdu.data[index])

    def getFiberSpectrum(self, fiberid, apply_mask=True):
        """Get the spectrum of one fiber.

        Only the row of this fiber is read, so this is cheap even for a
        511 MB frame.  The arrays are not cached; every call reads the
        file again.

        Parameters
        ----------
        fiberid : int
            The fiber ID, as in the 'fiberid' column of the slitmap.
        apply_mask : bool, optional
            Drop the wavelength pixels whose mask is not zero.

        Returns
        -------
        dict
            The keys 'wavelength', 'flux', 'ivar', 'error' and 'mask',
            plus 'lsf', 'sky', 'sky_ivar' and 'sky_error' when the frame
            holds those extensions.  Every value is a 1D array on the
            wavelength grid.
        """
        frame = self.frame
        index = self._getFiberIndex(fiberid)

        spectrum = {'wavelength': np.array(frame['WAVE'].data)}
        for name in ('FLUX', 'IVAR', 'MASK') + tuple(
                self._getOptionalExtensions()):
            spectrum[name.lower()] = self._readRow(name, index)
        spectrum['error'] = self._getError(spectrum['ivar'])
        if 'sky_ivar' in spectrum:
            spectrum['sky_error'] = self._getError(spectrum['sky_ivar'])

        if apply_mask:
            # wavelength pixel mask; mask=0: ok, mask!=0: should not use
            keep = spectrum['mask'] == 0
            for key in spectrum:
                spectrum[key] = spectrum[key][keep]

        return spectrum
