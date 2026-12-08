'''
class for handling the LVM emission line data.
'''
import numpy as np
from scipy.optimize import curve_fit
from .spectrum import Spectrum

# full width at half maximum of a Gaussian, in units of sigma
FWHM_PER_SIGMA = 2. * np.sqrt(2. * np.log(2.))

# a Gaussian needs at least this many points to be constrained
MIN_POINTS = 5

# number of function calls allowed in one fit
MAX_FEV = 10000


def _gaussian(data_x, amplitude, mean, sigma, offset):
    """A single Gaussian line on a constant continuum."""
    return amplitude * np.exp(
        -(data_x - mean) ** 2. / (2. * sigma ** 2.)) + offset


def _getEmptyResult(wavelength, flux):
    """Get the result of a fit that did not run or did not converge."""
    modelFlux = np.full(np.shape(flux), np.nan, dtype=float)
    return {
        'success': False,
        'amplitude': np.nan,
        'mean': np.nan,
        'sigma': np.nan,
        'offset': np.nan,
        'function': _gaussian,
        'wavelength': wavelength,
        'flux': flux,
        'model_flux': modelFlux,
        'centroid': np.nan,
        'fwhm': np.nan,
    }


class Line(Spectrum):
    """The flux of one emission line on a short wavelength range.

    Parameters
    ----------
    wavelength, flux, error, ivar
        As in ``Spectrum``.  The fit does not use ``error`` or ``ivar``
        yet; every point has the same weight.

    Notes
    -----
    Cut the wavelength range around the line before you build the object,
    e.g., ``wavelength[cond]`` and ``flux[cond]`` for a range of a few
    tens of Angstrom.  A wider range lets the constant continuum absorb
    neighbouring lines.
    """

    def __init__(self, wavelength, flux, error=None, ivar=None):
        super().__init__(wavelength, flux, error, ivar)

    def singleGaussianFit(self):
        """Fit a single Gaussian line plus a constant continuum.

        Non-finite points are left out of the fit.  The amplitude is kept
        non-negative, the centroid inside the wavelength range, and sigma
        non-negative, so that the fit stays on the emission line it
        started from.  The flux is scaled to order one before the fit and
        scaled back afterwards, because the steps of a bounded fit are too
        small to resolve a flux of about 1e-13.

        Returns
        -------
        dict
            The keys ``success``, ``amplitude``, ``mean``, ``sigma``,
            ``offset``, ``centroid``, ``fwhm``, ``model_flux``,
            ``function``, ``wavelength`` and ``flux``.  ``success`` is
            False and the fitted numbers are NaN when the fit did not run
            or did not converge; ``model_flux`` is then all NaN.

        Notes
        -----
        The result is also stored on the object as
        ``single_gaussian_fit_result``, ``single_gaussian_fit_centroid``
        and ``single_gaussian_fit_fwhm``.
        """
        result = self._fit()
        self.single_gaussian_fit_result = result
        self.single_gaussian_fit_centroid = result['centroid']
        self.single_gaussian_fit_fwhm = result['fwhm']
        return result

    def _fit(self):
        """Run the fit and return the result dictionary."""
        data_x = np.asarray(self.wavelength, dtype=float)
        data_y = np.asarray(self.flux, dtype=float)
        result = _getEmptyResult(self.wavelength, self.flux)

        # a line needs a few finite points to be constrained
        finite = np.isfinite(data_x) & np.isfinite(data_y)
        if finite.sum() < MIN_POINTS:
            return result
        fit_x = data_x[finite]
        fit_y = data_y[finite]
        if not np.ptp(fit_x) > 0.:
            return result

        # initial guess for the fitting parameters; the flux is scaled to
        # order one, because the steps of the bounded fit are too small to
        # resolve a flux of about 1e-13
        scale = np.max(np.abs(fit_y))
        if not scale > 0.:
            return result
        line_y = fit_y / scale
        init_offset = np.median(line_y)
        init_amplitude = np.max(line_y) - init_offset
        init_mean = fit_x[np.argmax(line_y)]
        init_sigma = np.ptp(fit_x) / 10.
        p0 = [init_amplitude, init_mean, init_sigma, init_offset]

        # amplitude, centroid inside the range, sigma >= 0, offset free
        bounds = (
            [0., fit_x.min(), 0., -np.inf],
            [np.inf, fit_x.max(), np.inf, np.inf],
        )

        # single Gaussian fitting
        try:
            popt, _ = curve_fit(
                _gaussian, fit_x, line_y, p0=p0, bounds=bounds,
                maxfev=MAX_FEV)
        except (RuntimeError, ValueError):
            return result

        # back to the flux of the input
        popt = np.array(popt, dtype=float)
        popt[0] *= scale
        popt[3] *= scale

        (
            result['amplitude'], result['mean'], result['sigma'],
            result['offset']) = (float(value) for value in popt)
        result['model_flux'] = _gaussian(data_x, *popt)
        result['centroid'] = result['mean']
        result['fwhm'] = FWHM_PER_SIGMA * result['sigma']
        result['success'] = True
        return result
