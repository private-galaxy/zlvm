'''
Class for handling the LVM spectrum data.
'''
import numpy as np


class Spectrum:
    """A flux spectrum on a wavelength grid.

    Parameters
    ----------
    wavelength : array_like
        The wavelength grid.
    flux : array_like
        The flux on the grid, in the same shape as ``wavelength``.
    error : array_like or None, optional
        The flux uncertainty, in the same shape as ``flux``.
    ivar : array_like or None, optional
        The inverse variance of the flux, in the same shape as ``flux``.

    Raises
    ------
    ValueError
        ``flux`` (or ``error``/``ivar``) does not have the shape of
        ``wavelength``.

    Notes
    -----
    The arrays are stored as given, so that a caller may pass
    ``astropy.units.Quantity`` objects and keep their units.
    """

    def __init__(self, wavelength, flux, error=None, ivar=None):
        shape = np.shape(wavelength)
        for name, values in (('flux', flux), ('error', error),
                             ('ivar', ivar)):
            if values is None:
                continue
            if np.shape(values) != shape:
                raise ValueError(
                    f'{name} has shape {np.shape(values)}, but wavelength '
                    f'has shape {shape}')
        self.wavelength = wavelength
        self.flux = flux
        self.error = error
        self.ivar = ivar
