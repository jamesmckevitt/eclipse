"""
Gaussian fits to spectral lines, single or blended, and their statistics.
"""

from __future__ import annotations
import warnings
from dataclasses import dataclass, field
from typing import List, Literal, Optional, overload
import numpy as np
import astropy.units as u
import astropy.constants as const
from ndcube import NDCube
from scipy.optimize import brentq, curve_fit, least_squares, lsq_linear, OptimizeWarning
from joblib import Parallel, delayed, effective_n_jobs
from tqdm import tqdm
from .utils import (_fwhm_to_sigma, multi_gaussian, pixel_mean_gaussians, tqdm_joblib,
                    wl_to_vel)
from .extern.mpfit import mpfit


def _line_profile(x, *params, n_components=1, pixel=None):
    """
    Fitted model: the Gaussians at wavelengths `x`.

    With `pixel`, their mean over pixels that wide centred on `x`, as a
    detector records them.
    """
    if pixel is None:
        return multi_gaussian(x, *params, n_components=n_components)
    return pixel_mean_gaussians(x, *params, n_components=n_components, pixel=pixel)


def _line_profile_jacobian(x, peak, centre, sigma, back, pixel=None):
    """
    Derivatives of one Gaussian of :func:`_line_profile` by its peak, centre, width and background.

    Returns an array shaped (pixels, 4). The optimisers otherwise step each
    parameter by a fraction of its value to estimate these. A background
    near zero, as in a noise-free spectrum, then gets a step lost in the
    rounding of the profile, and the fit can stop short of its minimum at a
    place set by the last bits of the data.
    """
    x = np.asarray(x, dtype=float)
    columns = np.zeros((x.size, 4))
    columns[:, 3] = 1.0
    if sigma == 0:
        # The model leaves out a Gaussian of zero width.
        return columns
    if pixel is None:
        z = (x - centre) / sigma
        shape = np.exp(-0.5 * z * z)
        columns[:, 0] = shape
        columns[:, 1] = peak * shape * z / sigma
        columns[:, 2] = peak * shape * z * z / sigma
        return columns
    from scipy.special import erf

    width = np.sqrt(2.0) * sigma
    upper = (x + pixel / 2 - centre) / width
    lower = (x - pixel / 2 - centre) / width
    exp_upper, exp_lower = np.exp(-upper * upper), np.exp(-lower * lower)
    shape = sigma * np.sqrt(np.pi / 2) / pixel * (erf(upper) - erf(lower))
    columns[:, 0] = shape
    columns[:, 1] = peak / pixel * (exp_lower - exp_upper)
    columns[:, 2] = peak * (shape / sigma - np.sqrt(2.0) / pixel
                            * (upper * exp_upper - lower * exp_lower))
    return columns


def _poisson_residuals(counts: np.ndarray, model: np.ndarray) -> np.ndarray:
    """
    Residuals whose squares sum to the Poisson deviance of counts about a model.

    For counts d and model m, each residual is
    sign(d - m) sqrt(2 (m - d + d ln(d / m))). Their sum of squares is minus
    twice the Poisson log-likelihood plus a constant, so a least-squares fit
    to them is the maximum-likelihood fit. Near d = m the residual is close
    to (d - m) / sqrt(d), the residual weighted by the noise.

    A zero model is raised to the smallest positive float to keep the
    arithmetic finite, as it has zero likelihood for counts above zero.
    """
    d = np.asarray(counts, dtype=float)
    m = np.maximum(np.asarray(model, dtype=float), np.finfo(float).tiny)
    positive = d > 0
    log_ratio = np.log(np.where(positive, d, 1.0) / m)
    deviance = 2.0 * (m - d + np.where(positive, d * log_ratio, 0.0))
    return np.sign(d - m) * np.sqrt(np.maximum(deviance, 0.0))


# ---------------------------------------------------------------------------
#  Fit configuration
# ---------------------------------------------------------------------------

@dataclass
class FitComponent:
    """
    One line of a blend, fitted as one Gaussian.

    Parameters
    ----------
    wavelength : u.Quantity
        Rest wavelength of the line.
    tie_center : int, optional
        Index of a component whose velocity this line shares.
    tie_width : int, optional
        Index of a component whose width this line shares.
    amplitude_greater_than : int, optional
        Index of a component this line's amplitude is kept above.
    name : str, optional
        Name in the results. Default the rest wavelength, e.g.
        `"195.1190 Angstrom"`.
    velocity_limits : tuple of u.Quantity, optional
        Lowest and highest velocity the fit may give this line, measured
        from its rest wavelength, such as `(-60 * u.km / u.s, 60 * u.km / u.s)`.
        Not for a line whose centre is tied to another's. Default None, for
        no limits.
    width_limits : tuple of u.Quantity, optional
        Smallest and largest Gaussian sigma the fit may give this line, such
        as `(0.019 * u.AA, 0.051 * u.AA)`. Not for a line whose width is tied
        to another's. Default None, for no limits.
    """
    wavelength: u.Quantity
    tie_center: Optional[int] = None
    tie_width: Optional[int] = None
    amplitude_greater_than: Optional[int] = None
    name: Optional[str] = None
    velocity_limits: Optional[tuple] = None
    width_limits: Optional[tuple] = None

    def __post_init__(self):
        # Catch a wavelength with no unit here rather than in the fit.
        if not (isinstance(self.wavelength, u.Quantity)
                and self.wavelength.unit.physical_type == "length"
                and np.isfinite(self.wavelength.value) and self.wavelength.value > 0):
            raise ValueError(f"A fitting component's wavelength must be the wavelength of a "
                             f"line, such as '195.119 AA'; got {self.wavelength!r}.")
        for key, kind, example in (("velocity_limits", u.km / u.s, "[-60 km/s, 60 km/s]"),
                                   ("width_limits", u.AA, "[0.019 AA, 0.051 AA]")):
            value = getattr(self, key)
            if value is None:
                continue
            try:
                low, high = (u.Quantity(v) for v in value)
            except (TypeError, ValueError):
                low = high = None
            if (low is None or not low.unit.is_equivalent(kind)
                    or not high.unit.is_equivalent(kind)
                    or not (np.isfinite(low.value) and np.isfinite(high.value))
                    or not low < high or (key == "width_limits" and low <= 0)):
                raise ValueError(
                    f"A fitting component's {key} must be two {kind.physical_type}s, the "
                    f"lower first{', both above zero' if key == 'width_limits' else ''}, "
                    f"such as {example}; got {value!r}.")
            setattr(self, key, (low.to(kind), high.to(kind)))

    def centre_limits(self) -> Optional[tuple]:
        """Lowest and highest centre in cm that `velocity_limits` allow, or None."""
        if self.velocity_limits is None:
            return None
        rest = self.wavelength.to_value(u.cm)
        c = const.c.to_value(u.km / u.s)
        return tuple(rest * (1 + v.to_value(u.km / u.s) / c) for v in self.velocity_limits)

    def sigma_limits(self) -> Optional[tuple]:
        """Smallest and largest sigma in cm that `width_limits` allow, or None."""
        if self.width_limits is None:
            return None
        return tuple(w.to_value(u.cm) for w in self.width_limits)


def default_component_name(wavelength: u.Quantity) -> str:
    """Name of a component in the results when it is not given one."""
    return f"{wavelength.to_value(u.AA):.4f} Angstrom"


@dataclass
class FitConfig:
    """
    Fit settings: one Gaussian, or several for a blend.

    Parameters
    ----------
    components : list of FitComponent
        Lines of a blend, two or more. Default empty, for one Gaussian.
    primary_component : int
        Index of the blend component whose velocity and width are reported.
        Default 0.
    constrain_positive_intensity : bool
        Keep every blend component's amplitude at zero or above. Default
        False.
    backend : str, optional
        Optimiser, `"scipy"` or `"mpfit"`. Default None, for scipy.
    max_iter : int
        Maximum optimiser iterations per spectrum. Default 1000.
    bessel_correction : bool
        Use n - 1 rather than n in the standard deviations over Monte Carlo
        iterations (Bessel's correction). Default False.
    save_iterations : bool
        Keep every iteration's fit in the results as well as the statistics.
        Default False.
    weighted : bool
        Weight each pixel of the DN spectra by one over its uncertainty
        squared, estimated from its own signal as eispac does, and fit the
        photon spectra by their Poisson likelihood. Default True.
    start : str
        Where each fit of a blend starts: `"search"` (default) slides the
        components together along the spectrum to where they best match it;
        `"rest"` starts every component at its rest wavelength, as eispac's
        templates do; `"model"` keeps the search's amplitude ratios, with
        the primary brightest, and starts the components at the place, width
        and scale where they fit the spectrum best in least squares, so it is
        for a blend whose primary is the strongest line; `"data"` fits each
        amplitude and starts from the best fit.
    """
    components: List[FitComponent] = field(default_factory=list)
    primary_component: int = 0
    constrain_positive_intensity: bool = False
    backend: str | None = None
    # Counted in iterations, not function evaluations, so it means the same
    # for both backends and any number of components. eispac uses 2000; fits
    # here converge in tens.
    max_iter: int = 1000
    # Off by default, for results comparable with earlier runs.
    bessel_correction: bool = False
    # The results grow by about n_iter times the fit arrays.
    save_iterations: bool = False
    # Unweighted, the velocity scatter of a Gaussian line is 1.24 times the
    # photon-noise limit, as the wings that fix its position count no more
    # than its noisier peak. Results files from before this setting are
    # unweighted.
    weighted: bool = True
    # A search can start a faint blend a whole component spacing from the
    # truth. Starting at rest, as eispac does, keeps it on the line there.
    start: str = "search"

    def __post_init__(self):
        if len(self.components) == 1:
            raise ValueError(
                "fitting.components has one entry. Multi-component fitting "
                "needs at least two; for a single Gaussian leave components "
                "out, and the other fitting settings still apply."
            )
        if self.start not in ("search", "rest", "model", "data"):
            raise ValueError(f"fitting.start must be 'search', 'rest', 'model' or 'data', "
                             f"got {self.start!r}.")
        if self.backend not in (None, "scipy", "mpfit"):
            raise ValueError(
                f"Unknown fitting backend '{self.backend}'. "
                f"Supported values: 'scipy', 'mpfit', or omit for auto."
            )
        if (isinstance(self.max_iter, bool)
                or not isinstance(self.max_iter, (int, np.integer))
                or self.max_iter < 1):
            raise ValueError(
                f"fitting.max_iter must be a positive integer, got "
                f"{self.max_iter!r}."
            )
        for key in ("bessel_correction", "save_iterations", "constrain_positive_intensity",
                    "weighted"):
            if not isinstance(getattr(self, key), bool):
                raise ValueError(
                    f"fitting.{key} must be true or false, got "
                    f"{getattr(self, key)!r}."
                )
        if self.components:
            n = len(self.components)
            if (isinstance(self.primary_component, bool)
                    or not isinstance(self.primary_component, (int, np.integer))
                    or not 0 <= self.primary_component < n):
                raise ValueError(
                    f"fitting.primary_component is {self.primary_component}, "
                    f"but there are {n} components, numbered from 0."
                )
            for idx, comp in enumerate(self.components):
                for key in ("tie_center", "tie_width", "amplitude_greater_than"):
                    other = getattr(comp, key)
                    if other is not None and (
                            isinstance(other, bool)
                            or not isinstance(other, (int, np.integer))
                            or not 0 <= other < n or other == idx):
                        raise ValueError(
                            f"fitting.components[{idx}].{key} is {other!r}. It "
                            f"has to be the index of another component, from "
                            f"0 to {n - 1}."
                        )
                for key, tie in (("velocity_limits", "tie_center"), ("width_limits", "tie_width")):
                    if getattr(comp, key) is not None and getattr(comp, tie) is not None:
                        raise ValueError(
                            f"fitting.components[{idx}] has {key} and {tie}. A tied "
                            f"component follows the one it is tied to, so give the limits "
                            f"to that one.")
                if comp.name is not None and (
                        not isinstance(comp.name, str) or not comp.name.strip()):
                    raise ValueError(
                        f"fitting.components[{idx}].name must be a non-empty "
                        f"string, got {comp.name!r}."
                    )
            for key in ("tie_center", "tie_width", "amplitude_greater_than"):
                for start in range(n):
                    index, chain = start, [start]
                    while getattr(self.components[index], key) is not None:
                        index = getattr(self.components[index], key)
                        if index in chain:
                            raise ValueError(
                                f"fitting.components {chain + [index]} make a loop of "
                                f"{key}, which no fit can meet. One component in a chain "
                                f"has to be left free.")
                        chain.append(index)
            fainter = [comp.amplitude_greater_than for comp in self.components
                       if comp.amplitude_greater_than is not None]
            shared = sorted({index for index in fainter if fainter.count(index) > 1})
            if shared:
                raise ValueError(
                    f"fitting.components {shared} are each held fainter than more than one "
                    f"component by amplitude_greater_than. A component can be held fainter "
                    f"than one other; chain them to hold it below several.")
            names = [default_component_name(c.wavelength) if c.name is None
                     else c.name for c in self.components]
            repeated = sorted({name for name in names if names.count(name) > 1})
            if repeated:
                raise ValueError(
                    f"Fitted components need distinct names, because the "
                    f"results are stored by name. Repeated: {repeated}. Give "
                    f"the components a 'name'."
                )
        else:
            # These settings need components, and would otherwise do nothing.
            if self.primary_component != 0:
                raise ValueError(
                    "fitting.primary_component picks one of the components, "
                    "and there are none."
                )
            if self.constrain_positive_intensity:
                raise ValueError(
                    "fitting.constrain_positive_intensity is only applied to "
                    "multi-component fits, and there are no components."
                )
            if self.start != "search":
                raise ValueError(
                    "fitting.start is only applied to multi-component fits, and there are "
                    "no components."
                )

    @property
    def n_components(self) -> int:
        return max(len(self.components), 1)

    @property
    def is_single(self) -> bool:
        return len(self.components) <= 1

    @property
    def n_full_params(self) -> int:
        """Total stored parameters: 3 per component + 1 background."""
        return 3 * self.n_components + 1

    # Indices of the primary component's parameters in the full vector.
    @property
    def idx_peak(self) -> int:
        return 3 * self.primary_component

    @property
    def idx_center(self) -> int:
        return 3 * self.primary_component + 1

    @property
    def idx_sigma(self) -> int:
        return 3 * self.primary_component + 2


def _tie_root(fit_config: FitConfig, key: str, index: int) -> int:
    """
    Free component at the end of the chain of `key` ties from component `index`.

    Tying to a tied component is the same as tying to the one it is tied to:
    for centres the rest-wavelength ratios multiply out to the ratio with the
    last, and tied widths are all equal. FitConfig refuses loops, so the
    chain ends.
    """
    while getattr(fit_config.components[index], key) is not None:
        index = getattr(fit_config.components[index], key)
    return index


# Fraction of the primary's amplitude that every other component starts at.
_GUESS_FRACTION = 0.15


def _start_ratio(wv: np.ndarray, prof: np.ndarray, guess: np.ndarray,
                 child: int, parent: int) -> float:
    """
    Starting amplitude ratio of a component held fainter than its parent.

    The ratio of the spectrum's heights above the guessed background at the
    two guessed centres, interpolated between the finite pixels. The plain
    guess starts every component but the primary at the same fraction of
    the primary, which would start two components held one below the other
    equal, at the bound, and a primary held below another above it. If the
    spectrum makes the child the brighter, `_GUESS_FRACTION` is used,
    strictly inside the bounds.

    `child` and `parent` index the amplitudes in the full `guess`. A centre
    in NaN or infinite pixels at an end of the window has zero height, as
    background.
    """
    wv, prof = np.asarray(wv), np.asarray(prof)
    finite = np.isfinite(prof)
    if not finite.any():
        return _GUESS_FRACTION
    if len(wv) > 1 and wv[0] > wv[-1]:
        wv, prof, finite = wv[::-1], prof[::-1], finite[::-1]
    left = None if finite[0] else 0.0
    right = None if finite[-1] else 0.0
    wv, prof = _finite_pixels(wv, prof, finite)
    height = prof - guess[-1]

    def level(index):
        return float(np.interp(guess[index + 1], wv, height, left=left, right=right))

    child_level, parent_level = level(child), level(parent)
    if parent_level > 0 and 0 < child_level / parent_level < 1:
        return child_level / parent_level
    return _GUESS_FRACTION


def _finite_pixels(wv: np.ndarray, prof: np.ndarray, finite: np.ndarray) -> tuple:
    """Wavelengths and values where `finite` is True, the arrays themselves if it is everywhere."""
    if finite.all():
        return wv, prof
    return wv[finite], prof[finite]


def _fit_finite(fit, wv: np.ndarray, prof: np.ndarray, sigma: np.ndarray | None,
                kept: np.ndarray, min_pixels: int, start) -> tuple[np.ndarray, bool]:
    """
    Fit only the pixels of a spectrum marked in `kept`.

    `fit(wv, prof, sigma)` returns the parameters and whether the fit
    succeeded. `sigma` is None, or one uncertainty per pixel. With fewer
    than `min_pixels` kept, the fit is not tried, and `start` of the whole
    window, with the pixels left out set to NaN, is returned as a failed
    fit.
    """
    if kept.all():
        return fit(wv, prof, sigma)
    if np.count_nonzero(kept) < min_pixels:
        return np.asarray(start(wv, np.where(kept, prof, np.nan)), dtype=float), False
    return fit(wv[kept], prof[kept], None if sigma is None else sigma[kept])


def _in_dependency_order(fainter_than: dict) -> list:
    """
    `(child, parent)` items of `fainter_than`, each parent before its children.

    A child's amplitude is fitted as a fraction of its parent's, so the
    parent's must be known first. This matters when a parent is itself the
    child of a component listed after it.
    """
    def depth(child):
        steps = 0
        while child in fainter_than:
            child = fainter_than[child]
            steps += 1
        return steps

    return sorted(fainter_than.items(), key=lambda item: depth(item[0]))


# ---------------------------------------------------------------------------
#  Single-component helpers
# ---------------------------------------------------------------------------

def _guess_params(wv: np.ndarray, prof: np.ndarray) -> list:
    """
    Starting peak, centre, width and background for a Gaussian fit.

    The guesses are robust to noise. The background is the median, as most
    of a window is off the line. The line is found in the spectrum smoothed
    over three pixels, so one noisy pixel cannot take it. Its width is that
    of the run of pixels around it above half its height, so noise far from
    the line does not widen it. At a peak of two or three times the noise
    per pixel, cruder guesses (the minimum, and the outermost pixels above
    half maximum) doubled both the velocity scatter and the fits ending
    hundreds of km/s away.

    Only the finite pixels are used. A spectrum with no finite pixel starts
    at zero peak and background, at the first wavelength.
    """
    wv = np.asarray(wv)
    prof = np.asarray(prof, dtype=float)
    finite = np.isfinite(prof)
    if not finite.any():
        return [0.0, wv[0], (wv.max() - wv.min()) / 10, 0.0]
    wv, prof = _finite_pixels(wv, prof, finite)
    back = float(np.median(prof))
    height = prof - back
    smooth = np.convolve(height, np.ones(3) / 3, mode="same") if prof.size >= 3 else height
    peak_idx = int(np.nanargmax(smooth))
    peak = max(float(height[peak_idx]), float(smooth[peak_idx]), 0.0)
    centre = wv[peak_idx]
    if smooth[peak_idx] <= 0:
        sigma = (wv.max() - wv.min()) / 10
    else:
        above = smooth >= 0.5 * smooth[peak_idx]
        lo = hi = peak_idx
        while lo > 0 and above[lo - 1]:
            lo -= 1
        while hi < len(above) - 1 and above[hi + 1]:
            hi += 1
        # Every pixel of the run is a pixel wide, ends included, so add one step.
        step = abs(float(np.median(np.diff(wv)))) if len(wv) > 1 else 0.0
        fwhm = abs(float(wv[hi] - wv[lo])) + step
        sigma = (_fwhm_to_sigma(fwhm) if fwhm > 0
                 else (wv.max() - wv.min()) / 10)
    return [peak, centre, sigma, back]


def _single_fit_scales(wv: np.ndarray, prof: np.ndarray) -> tuple[float, float, float]:
    """
    Wavelength offset, wavelength step and signal scale for a single-Gaussian or mpfit blend fit.

    In cgs, a line's peak can be 1e13 and its centre 2e-6 cm, thousands of
    widths from zero. The optimiser's convergence tests are then set by the
    largest numbers, and a change in the last bits of the data could move a
    fitted velocity by half a km/s. The fit therefore uses wavelengths in
    pixels and the signal over its largest value, and converts the result
    back.

    The wavelengths are counted from one pixel below the window, so its
    pixels are at 1 or more. The optimisers step each parameter by a
    fraction of its value to find how the fit changes, so a centre starting
    near zero but not at it, such as 1e-12 pixels from rounding, would not
    move.
    """
    step = float(np.median(np.abs(np.diff(wv)))) if len(wv) > 1 else 0.0
    if not (np.isfinite(step) and step > 0):
        step = 1.0
    offset = float(np.min(wv)) - step
    peak = float(np.max(np.abs(prof)))
    scale = peak if np.isfinite(peak) and peak > 0 else 1.0
    return offset, step, scale


def _single_fit_back(params, offset: float, step: float, scale: float) -> np.ndarray:
    """
    Parameters in the units of :func:`_single_fit_scales`, converted to the spectrum's.

    `params` is `[peak0, centre0, sigma0, peak1, ..., background]` for any
    number of Gaussians, so every third value from the first is a peak or
    the background.
    """
    params = np.array(params, dtype=float)
    params[0::3] *= scale
    params[1::3] = params[1::3] * step + offset
    params[2::3] *= step
    return params


def _fit_one_mpfit(wv: np.ndarray, prof: np.ndarray,
                   max_iter: int = FitConfig.max_iter,
                   pixel: float | None = None,
                   sigma: np.ndarray | None = None,
                   poisson: bool = False) -> tuple[np.ndarray, bool]:
    """Fit one spectrum with a Gaussian using mpfit.

    As :func:`_fit_one`, with the width held positive as on the
    multi-component mpfit path. `max_iter` is passed to mpfit, which counts
    iterations. The residuals are divided by `sigma`, each pixel's
    uncertainty. With `poisson`, the spectrum is counts, fitted by their
    Poisson likelihood (:func:`_poisson_residuals`), with the peak and
    background held at zero or above so the model is too.

    Returns the parameters and whether the fit succeeded; see
    :func:`_mpfit_succeeded`.
    """
    offset, step, scale = _single_fit_scales(wv, prof)
    if poisson:
        # Leave counts unscaled, as their likelihood depends on their values.
        scale = 1.0
    x = (np.asarray(wv, dtype=float) - offset) / step
    y = np.asarray(prof, dtype=float) / scale
    p0 = np.asarray(_guess_params(x, y), dtype=float)
    # mpfit steps each parameter by a fraction of its value to find the
    # derivatives. For a background near zero, as in a noise-free spectrum,
    # that step is lost in the rounding of the profile. The model is linear
    # in the peak and the background, so a step of the signal's scale gives
    # their derivatives. Poisson residuals are not linear in them, so a
    # Poisson fit keeps mpfit's steps.
    parinfo = [
        {"value": p0[0], "step": 1.0},
        {"value": p0[1]},
        {"value": p0[2], "limited": [1, 0], "limits": [1e-30, 0.0]},
        {"value": p0[3], "step": 1.0},
    ]
    if poisson:
        for index in (0, 3):
            p0[index] = max(p0[index], 0.0)
            parinfo[index] = {"value": p0[index], "limited": [1, 0], "limits": [0.0, 0.0]}
    functkw = {"x": x, "y": y, "n_components": 1,
               "pixel": None if pixel is None else pixel / step,
               "err": None if sigma is None else np.asarray(sigma, dtype=float) / scale,
               "poisson": poisson}
    try:
        result = mpfit(_mpfit_residuals, p0, parinfo=parinfo,
                       functkw=functkw, quiet=True, maxiter=max_iter)
        if result.status > 0:
            params = _single_fit_back(result.params, offset, step, scale)
            return params, _mpfit_succeeded(result.status, params)
    except Exception:
        pass
    return _single_fit_back(p0, offset, step, scale), False


def _mpfit_succeeded(status: int, params: np.ndarray) -> bool:
    """Whether an mpfit result counts as a successful fit.

    Status 5, out of iterations, counts as failed, as it does with scipy,
    though mpfit returns its last parameters.
    """
    return status > 0 and status != 5 and bool(np.all(np.isfinite(params)))


def _fit_one_poisson(x: np.ndarray, counts: np.ndarray, p0, max_iter: int,
                     width: float | None, offset: float, step: float) -> tuple[np.ndarray, bool]:
    """
    Maximum Poisson likelihood fit of a single Gaussian; see :func:`_fit_one`.

    `x` is in the pixel units of :func:`_single_fit_scales`, with pixels
    `width` wide, and the counts are unscaled.
    """
    start = np.array(p0, dtype=float)
    start[[0, 3]] = np.maximum(start[[0, 3]], 0.0)
    lower = np.array([0.0, -np.inf, -np.inf, 0.0])

    def residuals(params):
        return _poisson_residuals(counts, _line_profile(x, *params, pixel=width))

    try:
        result = least_squares(residuals, start, bounds=(lower, np.inf), method="trf",
                               x_scale="jac", max_nfev=max_iter)
    except Exception:
        return _single_fit_back(start, offset, step, 1.0), False
    succeeded = result.status > 0 and bool(np.all(np.isfinite(result.x)))
    return _single_fit_back(result.x if succeeded else start, offset, step, 1.0), succeeded


def _fit_one(wv: np.ndarray, prof: np.ndarray,
             max_iter: int = FitConfig.max_iter,
             pixel: float | None = None,
             sigma: np.ndarray | None = None,
             poisson: bool = False) -> tuple[np.ndarray, bool]:
    """Fit one spectrum with a Gaussian.

    With `pixel`, the Gaussian is averaged over pixels that wide
    (:func:`_line_profile`). Each pixel is weighted by one over the square
    of `sigma`, its uncertainty. curve_fit uses lm, as there are no bounds,
    with the model's derivatives (:func:`_line_profile_jacobian`). lm then
    counts one evaluation per iteration, so `max_iter` is its cap.

    With `poisson`, the spectrum is counts, fitted by their Poisson
    likelihood (:func:`_poisson_residuals`). The peak and background are
    held at zero or above so the model is too, which needs least_squares'
    trf method. That counts only its own residual calls, so `max_iter` is
    its cap. The counts are not scaled, as the likelihood depends on their
    values.

    Returns the parameters and whether the fit succeeded. A failed fit,
    including one that runs out of iterations, returns the initial guess.
    """
    offset, step, scale = _single_fit_scales(wv, prof)
    if poisson:
        # Leave counts unscaled, as their likelihood depends on their values.
        scale = 1.0
    x = (np.asarray(wv, dtype=float) - offset) / step
    y = np.asarray(prof, dtype=float) / scale
    p0 = _guess_params(x, y)
    if poisson:
        return _fit_one_poisson(x, y, p0, max_iter, None if pixel is None else pixel / step,
                                offset, step)
    width = None if pixel is None else pixel / step

    def model(x, *params):
        return _line_profile(x, *params, pixel=width)

    def jacobian(x, *params):
        return _line_profile_jacobian(x, *params, pixel=width)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", OptimizeWarning)
        try:
            popt, _ = curve_fit(model, x, y, p0=p0, jac=jacobian,
                                sigma=None if sigma is None else np.asarray(sigma) / scale,
                                maxfev=max_iter)
            params = _single_fit_back(popt, offset, step, scale)
            return params, bool(np.all(np.isfinite(params)))
        except Exception:
            return _single_fit_back(p0, offset, step, scale), False


# ---------------------------------------------------------------------------
#  Multi-component helpers, scipy back end (the default)
# ---------------------------------------------------------------------------

def _build_scipy_multi(fit_config: FitConfig, pixel_angstrom: float | None = None):
    """Build a tied multi-Gaussian model for `curve_fit`.

    With `pixel_angstrom`, the Gaussians are averaged over pixels that wide
    (:func:`_line_profile`). Centres and sigmas are in Angstrom, which keeps
    the free parameters within a few orders of magnitude of each other; in
    cgs the fit is badly conditioned.

    A component that another names in its `amplitude_greater_than` is held
    fainter, with its amplitude fitted as a ratio in [0, 1] of the other's. That,
    `constrain_positive_intensity` or a velocity or width limit sets bounds,
    and `curve_fit` then uses the Trust Region Reflective (`trf`) method
    rather than Levenberg-Marquardt (`lm`).

    Returns
    -------
    model_func : callable
        `model_func(x_angstrom, *free_params_angstrom) -> y`
    free_to_full_A : callable
        `free_to_full_A(free_params_A) -> full_params_A` (length 3*N+1)
    n_free : int
    free_indices : list[int]
    ratio_spec : dict
        `{free_position: parent_full_amplitude_index}` for ratio params.
    bounds : tuple
        Bounds for `curve_fit(..., bounds=...)`.
    has_bounds : bool
        Whether any bound is set.
    jac_func : callable
        `jac_func(x_angstrom, *free_params_angstrom)`, the derivatives of
        `model_func` by the free parameters, shaped (pixels, n_free).
    """
    nc = fit_config.n_components
    n_full = fit_config.n_full_params  # 3*nc + 1

    # amp_ratio_child[j] = i: component j is held below i, with
    # amp_j = amp_i * ratio and ratio in [0, 1].
    amp_ratio_child: dict[int, int] = {}
    for i, comp in enumerate(fit_config.components):
        if comp.amplitude_greater_than is not None:
            j = comp.amplitude_greater_than
            amp_ratio_child[j] = i

    free_indices: list[int] = []
    # tie_spec[full_idx] = (source_full_idx, factor), applied multiplicatively
    tie_spec: dict[int, tuple[int, float]] = {}
    # ratio_spec[free_position] = parent_full_amplitude_index
    ratio_spec: dict[int, int] = {}

    for i, comp in enumerate(fit_config.components):
        base = 3 * i
        # Peak, always free, as a ratio if held below another.
        if i in amp_ratio_child:
            ratio_spec[len(free_indices)] = 3 * amp_ratio_child[i]
        free_indices.append(base)

        # Centre
        if comp.tie_center is not None:
            src = _tie_root(fit_config, "tie_center", i)
            # Tied centres share one velocity, so the tie is the ratio of the
            # rest wavelengths, not their separation. A fixed separation would
            # give the ends of an 8 Angstrom window near 195 Angstrom
            # velocities differing by (8 / 195) v, some 12 km/s at 300 km/s.
            factor = float(comp.wavelength.to(u.cm).value
                           / fit_config.components[src].wavelength.to(u.cm).value)
            tie_spec[base + 1] = (3 * src + 1, factor)
        else:
            free_indices.append(base + 1)

        # Sigma
        if comp.tie_width is not None:
            src = _tie_root(fit_config, "tie_width", i)
            # Tied widths are equal. Thermal broadening scales with wavelength,
            # but the instrumental width that dominates these windows does not.
            tie_spec[base + 2] = (3 * src + 2, 1.0)
        else:
            free_indices.append(base + 2)

    # Background, always free
    free_indices.append(n_full - 1)

    n_free = len(free_indices)

    # Bounds on each free parameter. Any bound makes curve_fit use trf
    # rather than lm.
    lower = np.full(n_free, -np.inf)
    upper = np.full(n_free, np.inf)
    for fp in ratio_spec:
        lower[fp] = 0.0
        upper[fp] = 1.0
    # Amplitudes held at zero or above during the fit.
    if fit_config.constrain_positive_intensity:
        for pos, fi in enumerate(free_indices):
            if fi % 3 == 0 and fi < 3 * nc and pos not in ratio_spec:
                lower[pos] = 0.0
    # Limits on each component's centre and width, in Angstrom.
    limited = False
    for pos, fi in enumerate(free_indices):
        if fi < 3 * nc and fi % 3 in (1, 2):
            comp = fit_config.components[fi // 3]
            limits = comp.centre_limits() if fi % 3 == 1 else comp.sigma_limits()
            if limits is not None:
                lower[pos], upper[pos] = (value * 1e8 for value in limits)
                limited = True
    has_bounds = ratio_spec or fit_config.constrain_positive_intensity or limited
    bounds = (lower, upper) if has_bounds else (-np.inf, np.inf)

    # Order the ratios so parents come before their children.
    by_child = {free_indices[fp]: fp for fp in ratio_spec}
    ratio_order = [(by_child[child], parent) for child, parent in
                   _in_dependency_order({free_indices[fp]: parent
                                         for fp, parent in ratio_spec.items()})]

    def free_to_full_A(free_params):
        full = np.empty(n_full)
        for pos, fi in enumerate(free_indices):
            full[fi] = free_params[pos]
        # Ratios to absolute amplitudes
        for fp, parent_idx in ratio_order:
            child_idx = free_indices[fp]
            full[child_idx] = full[parent_idx] * free_params[fp]
        for fi, (src_fi, factor) in tie_spec.items():
            full[fi] = full[src_fi] * factor
        return full

    def model_func(x, *free_params):
        full = free_to_full_A(free_params)
        return _line_profile(x, *full, n_components=nc, pixel=pixel_angstrom)

    def jac_func(x, *free_params):
        full = free_to_full_A(free_params)
        by_full = np.empty((np.size(x), n_full))
        for i in range(nc):
            by_full[:, 3 * i:3 * i + 3] = _line_profile_jacobian(
                x, *full[3 * i:3 * i + 3], 0.0, pixel=pixel_angstrom)[:, :3]
        by_full[:, -1] = 1.0
        # Derivatives of the full parameters by the free ones, following
        # free_to_full_A.
        full_by_free = np.zeros((n_full, n_free))
        for pos, fi in enumerate(free_indices):
            full_by_free[fi, pos] = 1.0
        for fp, parent_idx in ratio_order:
            child_idx = free_indices[fp]
            full_by_free[child_idx] = full_by_free[parent_idx] * free_params[fp]
            full_by_free[child_idx, fp] = full[parent_idx]
        for fi, (src_fi, factor) in tie_spec.items():
            full_by_free[fi] = full_by_free[src_fi] * factor
        return by_full @ full_by_free

    return (model_func, free_to_full_A, n_free, free_indices, ratio_spec, bounds, has_bounds,
            jac_func)


def _n_free_params(fit_config: FitConfig | None) -> int:
    """Number of parameters a fit adjusts: those not tied to another, and the background."""
    if fit_config is None or fit_config.is_single:
        return 4
    return _build_scipy_multi(fit_config)[2]


def _fit_one_scipy_multi(wv_cm: np.ndarray, prof: np.ndarray,
                         fit_config: FitConfig,
                         model_func, free_to_full_A,
                         free_indices: list[int],
                         ratio_spec: dict, bounds,
                         has_bounds: bool, jac_func,
                         sigma: np.ndarray | None = None,
                         poisson: bool = False,
                         pixel: float | None = None) -> tuple[np.ndarray, bool]:
    """Fit one spectrum with several Gaussians using scipy's curve_fit.

    `wv_cm` is the wavelength axis in cm. The fit works in Angstrom and the
    result is converted back to cm. Each pixel is weighted by one over the
    square of `sigma`, its uncertainty, and the fit uses the model's
    derivatives, `jac_func`. With `poisson`, the spectrum is counts, fitted
    by their Poisson likelihood (:func:`_poisson_residuals`) with
    least_squares' trf method and derivatives from finite differences. With
    `pixel`, the width in cm of the pixels the model is averaged over, the
    start's profiles are too.

    Returns the parameters and whether the fit succeeded. A failed fit
    returns the initial guess.
    """
    CM_TO_A = 1e8

    # Initial guess in cm
    p0_full_cm = _guess_multi_params(wv_cm, prof, fit_config, poisson, pixel, sigma)

    # Centres and sigmas to Angstrom
    p0_full_A = p0_full_cm.copy()
    for i in range(fit_config.n_components):
        p0_full_A[3 * i + 1] *= CM_TO_A  # centre
        p0_full_A[3 * i + 2] *= CM_TO_A  # sigma

    p0_free_A = p0_full_A[free_indices]

    # Start constrained amplitudes as ratios read from the spectrum.
    for free_pos, parent_idx in ratio_spec.items():
        p0_free_A[free_pos] = _start_ratio(wv_cm, prof, p0_full_cm,
                                           free_indices[free_pos], parent_idx)

    wv_A = wv_cm * CM_TO_A

    # Keep scipy's default tolerances. At 1e-4, lm stopped with a blend's
    # centres over a km/s from convergence, as a relative step of 1e-4 at 195
    # Angstrom is 30 km/s.
    #
    # fit_config.max_iter counts iterations. With the model's derivatives
    # given, lm and trf each make one residual call per iteration, so the
    # cap is max_iter for both.
    n_free = len(free_indices)
    max_iter = fit_config.max_iter
    if has_bounds:
        fit_kwargs: dict = {
            "method": "trf", "max_nfev": max_iter,
            # Amplitudes reach ~1e11 while sigmas are ~0.03 Angstrom, so step
            # in variables scaled by the Jacobian, as lm does internally. This
            # guards against badly conditioned windows; on the blends tested
            # it changed nothing.
            "x_scale": "jac",
        }
    else:
        fit_kwargs: dict = {
            "method": "lm", "maxfev": max_iter,
        }

    if poisson:
        # Hold the background and every amplitude not fitted as a ratio at
        # zero or above, so the model is too.
        lower = np.array(bounds[0], dtype=float) * np.ones(n_free)
        upper = np.array(bounds[1], dtype=float) * np.ones(n_free)
        n_full = fit_config.n_full_params
        for pos, index in enumerate(free_indices):
            if (index % 3 == 0 and pos not in ratio_spec) or index == n_full - 1:
                lower[pos] = max(lower[pos], 0.0)
        start = np.clip(p0_free_A, lower, upper)
        try:
            result = least_squares(lambda p: _poisson_residuals(prof, model_func(wv_A, *p)),
                                   start, bounds=(lower, upper), method="trf",
                                   x_scale="jac", max_nfev=max_iter)
            succeeded = result.status > 0 and bool(np.all(np.isfinite(result.x)))
            popt_free_A = result.x if succeeded else start
        except Exception:
            popt_free_A = start
            succeeded = False
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", OptimizeWarning)
            try:
                popt_free_A, _ = curve_fit(model_func, wv_A, prof, p0=p0_free_A, jac=jac_func,
                                           sigma=sigma, bounds=bounds, **fit_kwargs)
                succeeded = bool(np.all(np.isfinite(popt_free_A)))
            except Exception:
                popt_free_A = p0_free_A
                succeeded = False

    # Full parameters, with centres and sigmas back in cm
    full_A = free_to_full_A(popt_free_A)
    full_cm = full_A.copy()
    for i in range(fit_config.n_components):
        full_cm[3 * i + 1] /= CM_TO_A  # centre
        full_cm[3 * i + 2] /= CM_TO_A  # sigma

    return full_cm, succeeded


# ---------------------------------------------------------------------------
#  Multi-component helpers, mpfit back end
# ---------------------------------------------------------------------------

def _build_parinfo(fit_config: FitConfig, offset: float, step: float,
                   ratio_params: dict | None = None) -> list[dict]:
    """Build the mpfit `parinfo` list of limits and ties from a FitConfig.

    The full parameter vector is
    `[peak0, centre0, sigma0, peak1, centre1, sigma1, ..., background]`,
    with wavelengths in pixels as from :func:`_single_fit_scales`, so a
    wavelength w is `(w - offset) / step`. The starting values are set for
    each spectrum by :func:`_fit_one_multi`.

    Parameters
    ----------
    fit_config : FitConfig
        Multi-component configuration, with ties and constraints.
    offset : float
        Wavelength in cm at zero pixels.
    step : float
        Wavelength step in cm of one pixel.
    ratio_params : dict, optional
        `{child_full_amp_idx: parent_full_amp_idx}` for amplitudes fitted as
        a ratio in [0, 1] of their parent's.

    Returns
    -------
    parinfo : list[dict]
        One dict per parameter, for `mpfit(..., parinfo=...)`.
    """
    if ratio_params is None:
        ratio_params = {}
    parinfo: list[dict] = []

    for i, comp in enumerate(fit_config.components):
        base = 3 * i

        # Peak
        peak_info: dict = {}
        if base in ratio_params:
            peak_info["limited"] = [1, 1]
            peak_info["limits"] = [0.0, 1.0]
        elif fit_config.constrain_positive_intensity:
            peak_info["limited"] = [1, 0]
            peak_info["limits"] = [0.0, 0.0]
        parinfo.append(peak_info)

        # Centre
        centre_info: dict = {}
        if comp.tie_center is not None:
            src = _tie_root(fit_config, "tie_center", i)
            # Ratio of rest wavelengths, so every tied component has the same
            # velocity; see _build_scipy_multi. In pixels counted from
            # `offset`, a centre p of the other component gives
            # p * factor + (factor - 1) * offset / step.
            rest = float(comp.wavelength.to_value(u.cm))
            src_rest = float(fit_config.components[src].wavelength.to_value(u.cm))
            factor = rest / src_rest
            shift = (rest - src_rest) / src_rest * offset / step
            # mpfit's tie expression refers to the parameter array p.
            centre_info["tied"] = f"p[{3 * src + 1}] * {factor!r} + {shift!r}"
        elif (centre_limits := comp.centre_limits()) is not None:
            centre_info["limited"] = [1, 1]
            centre_info["limits"] = [(limit - offset) / step for limit in centre_limits]
        parinfo.append(centre_info)

        # Sigma
        # Width above zero, to avoid dividing by zero in the Gaussian.
        sigma_info: dict = {"limited": [1, 0], "limits": [1e-30, 0.0]}
        if (sigma_limits := comp.sigma_limits()) is not None:
            sigma_info["limited"] = [1, 1]
            sigma_info["limits"] = [limit / step for limit in sigma_limits]
        if comp.tie_width is not None:
            src = _tie_root(fit_config, "tie_width", i)
            sigma_info["tied"] = f"p[{3 * src + 2}]"
        parinfo.append(sigma_info)

    # Background
    parinfo.append({})

    return parinfo


def _poisson_background_start(counts: np.ndarray, lines: np.ndarray) -> float:
    """
    Background that makes `counts` most likely on top of `lines`.

    For counts d and lines c in each pixel, the Poisson likelihood of a flat
    background b peaks where the sum of d / (c + b) equals the number of
    pixels. The sum falls as b grows, and at the mean count it is at most
    the number of pixels, so the root lies between zero and the mean. A
    root below the mean times the float resolution is zero to the precision
    of the arithmetic, and so is the background with no counts.
    """
    counts = np.asarray(counts, dtype=float)
    mean = float(np.mean(counts))
    if not mean > 0:
        return 0.0

    def excess(back):
        return float(np.sum(counts / (lines + back))) - counts.size

    low = mean * np.finfo(float).eps
    if excess(low) <= 0:
        return 0.0
    return float(brentq(excess, low, mean))


def _best_linear_fit(columns: np.ndarray, prof: np.ndarray, poisson: bool,
                     weights: np.ndarray | None = None) -> tuple[int, np.ndarray, float]:
    """
    Trial whose linear least-squares fit to a spectrum has the smallest residual, and that fit.

    `columns` holds the profiles of each trial, shaped (trials, pixels,
    profiles). Their amplitudes are held at zero or above, and a flat
    background fitted with them is free, or held at zero or above with
    `poisson`. Each pixel's residual is multiplied by its entry in
    `weights`, if given. `lsq_linear` solves a bounded fit with its
    `"bvls"` method. The fit without bounds has a residual no larger, and
    is the bounded fit wherever it keeps within the bounds, so it is found
    for every trial at once, from the pseudo-inverse of each trial's
    design matrix. A trial whose fit breaks a bound is then solved with the
    bounds only while its residual without them is below the best found.

    An amplitude within the rounding error of the fit, the float
    resolution times the condition number of its design matrix times its
    largest value, is returned as zero.

    Returns the index of the trial, the amplitudes and the background.
    """
    n_trials, n_pixels, n_profiles = columns.shape
    design = np.concatenate([columns, np.ones((n_trials, n_pixels, 1))], axis=2)
    target = np.asarray(prof, dtype=float)
    if weights is not None:
        design = design * weights[:, None]
        target = target * weights
    free = np.einsum("tjp,p->tj", np.linalg.pinv(design), target)
    free_residual = np.sum((np.einsum("tpj,tj->tp", design, free) - target) ** 2, axis=1)
    lower = np.zeros(n_profiles + 1)
    if not poisson:
        lower[-1] = -np.inf
    inside = np.all(free >= lower, axis=1)
    best, best_residual, best_fit = 0, np.inf, None
    for trial in np.argsort(free_residual, kind="stable"):
        if free_residual[trial] >= best_residual:
            break
        if inside[trial]:
            residual, fit = free_residual[trial], free[trial]
        else:
            result = lsq_linear(design[trial], target, bounds=(lower, np.inf), method="bvls")
            residual, fit = 2 * result.cost, result.x
        if residual < best_residual:
            best, best_residual, best_fit = int(trial), residual, fit
    rounding = (np.finfo(float).eps * np.linalg.cond(design[best])
                * np.max(np.abs(best_fit)))
    amplitudes = np.where(best_fit[:-1] > rounding, best_fit[:-1], 0.0)
    return best, amplitudes, float(best_fit[-1])


def _least_squares_comb(wv: np.ndarray, prof: np.ndarray, combs: np.ndarray,
                        widths: np.ndarray, ratios: np.ndarray | None, poisson: bool,
                        pixel: float | None = None,
                        weights: np.ndarray | None = None) -> tuple[int, int, np.ndarray, float]:
    """
    Place and width at which the comb fits a spectrum best in least squares, with its amplitudes.

    Each trial place, whose centres are a row of `combs`, is tried with
    each trial width in `widths`. The profiles are those of the fit
    (:func:`_line_profile`), averaged over pixels `pixel` wide if given.
    With `ratios`, for the start `"model"`, the amplitudes keep those
    ratios and only their scale is fitted. Without them, for `"data"`,
    each amplitude is fitted. The background is fitted too, and each pixel
    weighted by `weights`; see :func:`_best_linear_fit`.

    Returns the indices of the place and width, the amplitudes and the
    background.
    """
    offsets = wv[None, :, None] - combs[:, None, :]
    profiles = np.stack([_line_profile(offsets, 1.0, 0.0, width, 0.0, pixel=pixel)
                         for width in widths], axis=1)
    if ratios is not None:
        profiles = (profiles @ ratios)[..., None]
    n_places, n_widths, n_pixels, n_profiles = profiles.shape
    trial, amplitudes, back = _best_linear_fit(
        profiles.reshape(n_places * n_widths, n_pixels, n_profiles), prof, poisson, weights)
    if ratios is not None:
        amplitudes = amplitudes[0] * ratios
    return trial // n_widths, trial % n_widths, amplitudes, back


def _guess_multi_params(wv: np.ndarray, prof: np.ndarray,
                        fit_config: FitConfig, poisson: bool = False,
                        pixel: float | None = None,
                        uncertainty: np.ndarray | None = None) -> np.ndarray:
    """
    Initial guess for the full parameter vector.

    The lines are found above the spectrum's minimum, so that every line
    shows above it in a crowded window, and the background starts there.
    The primary starts at the peak and the other components at
    `_GUESS_FRACTION` of it. The starts `"model"` and `"data"` instead
    choose the comb, width, amplitudes and background by least squares
    (:func:`_least_squares_comb`), with the profiles averaged over pixels
    `pixel` wide if given, as in the fit. `"model"` keeps the ratios of the
    amplitudes, so it places the primary on the strongest line. Only
    `"data"` weights each pixel by one over its `uncertainty`, if given,
    because in the comparison of starts in issue #185 weighting improved
    its fits and made those of `"model"` worse. A photon fit has no
    uncertainty, and weights from the counts would be infinite where a
    pixel has none, so its start is unweighted.

    With `poisson`, the spectrum is counts. Their minimum is usually zero,
    the lower bound of the background in a Poisson fit, and a model near
    zero where photons arrived has almost no likelihood. From there, most
    fits of Fe XII 195.119 and 195.179 end in a worse minimum, often with
    a component outside the window. The background then starts at its most
    likely value under the starting lines (:func:`_poisson_background_start`).

    Only the finite pixels are used. A spectrum with no finite pixel starts
    at zero peak and background.
    """
    wv, prof = np.asarray(wv), np.asarray(prof)
    weights = None if uncertainty is None or poisson else 1.0 / np.asarray(uncertainty, float)
    if len(wv) > 1 and wv[0] > wv[-1]:
        # The width and comb search below need increasing wavelengths.
        wv, prof = wv[::-1], prof[::-1]
        weights = None if weights is None else weights[::-1]
    finite = np.isfinite(prof)
    if finite.any():
        wv, prof = _finite_pixels(wv, prof, finite)
        weights = None if weights is None else weights[finite]
        back = float(prof.min())
        prof_c = prof - back
    else:
        back = 0.0
        prof_c = np.zeros(len(wv))
    prof_c[prof_c < 0] = 0

    peak = float(prof_c.max())
    if peak == 0:
        sigma = (wv.max() - wv.min()) / 10
    else:
        # Width of the feature containing the peak, not of everything above
        # half maximum, which in a blend spans every line. Starting that wide,
        # a seven-component EIS window settled at widths of 89 and 16 mA,
        # either side of a 28 mA instrumental floor, with the requested line
        # fitted at zero.
        half_max = 0.5 * peak
        above = prof_c >= half_max
        peak_idx = int(np.nanargmax(prof_c))
        lo = hi = peak_idx
        while lo > 0 and above[lo - 1]:
            lo -= 1
        while hi < len(above) - 1 and above[hi + 1]:
            hi += 1
        run = hi - lo + 1
        if hi > lo:
            sigma = _fwhm_to_sigma(wv[hi] - wv[lo])
        else:
            # Unresolved: take one pixel as an upper bound on the width, not
            # a tenth of the window.
            sigma = float(np.median(np.diff(wv))) if len(wv) > 1 else \
                (wv.max() - wv.min()) / 10

    # Estimate one shift of the primary centre, and start every other centre
    # at its rest wavelength scaled by the same factor, as the tie does.
    #
    # The peak pixel belongs to the brightest component, which need not be
    # the primary, so starting the primary there displaces the whole comb. A
    # noiseless 7-component EIS window with lines at rest gave 239 km/s this
    # way. Taking the rest wavelength nearest the peak fails beyond half the
    # component spacing: about 46 km/s for Fe XII 195.119 and 195.179, 0.060
    # Angstrom apart, against the synthesis default of +/- 300 km/s.
    #
    # So each trial shift is scored by the total profile height under the
    # shifted comb. The trials are on the wavelength grid, over the range
    # that keeps the comb inside the window, less those that put a component
    # outside its velocity limits. With one component, the best shift puts
    # the centre on the brightest pixel.
    rest_wl = np.array([c.wavelength.to(u.cm).value
                        for c in fit_config.components])
    ref_wl = float(rest_wl[fit_config.primary_component])
    # Shifts of the whole comb that keep each component within its velocity
    # limits.
    allowed = [-np.inf, np.inf]
    for comp, rest in zip(fit_config.components, rest_wl):
        limits = comp.centre_limits()
        if limits is not None:
            low_centre, high_centre = limits
            allowed[0] = max(allowed[0], ref_wl * low_centre / rest - ref_wl)
            allowed[1] = min(allowed[1], ref_wl * high_centre / rest - ref_wl)
    ratios = np.full(fit_config.n_components, _GUESS_FRACTION)
    ratios[fit_config.primary_component] = 1.0
    amplitudes = peak * ratios
    # With start "rest", every component starts at its rest wavelength, as
    # eispac's templates do.
    if fit_config.start != "rest" and peak > 0:
        # A trial shift moves the primary centre to ref_wl + shift and every
        # other component by the same factor, keeping the comb in the window.
        lo = float(wv.min()) * ref_wl / float(rest_wl.min()) - ref_wl
        hi = float(wv.max()) * ref_wl / float(rest_wl.max()) - ref_wl
        step = float(np.median(np.diff(wv))) if len(wv) > 1 else 0.0
        trial = np.empty(0)
        if hi > lo and step > 0:
            trial = np.minimum(np.arange(lo, hi + 0.5 * step, step), hi)
            # The limits only remove trials, so the grid, and with it the
            # start, is the same as without limits when they do not bind.
            trial = trial[(trial >= allowed[0]) & (trial <= allowed[1])]
        if trial.size and fit_config.start == "search":
            score = np.zeros(trial.size)
            for r in rest_wl:
                score += np.interp(r * (ref_wl + trial) / ref_wl, wv, prof_c,
                                   left=0.0, right=0.0)
            # If the primary carries no flux, every alias that puts some
            # component on the one visible line scores the same, and no
            # scoring rule can tell them apart. The comb can then start a
            # spacing away, but the velocity asked for is of a line that is
            # not there.
            shift = float(trial[int(np.argmax(score))])
        elif trial.size:
            # Whole-pixel FWHMs up to the run above half maximum, whose pixels
            # are each a pixel wide.
            widths = np.array([_fwhm_to_sigma(k * step) for k in range(1, run + 1)])
            # Width limits remove trials as velocity limits do. If they remove
            # all, the search's width is clipped into them.
            narrowest, widest = -np.inf, np.inf
            for comp in fit_config.components:
                if (limits := comp.sigma_limits()) is not None:
                    narrowest, widest = max(narrowest, limits[0]), min(widest, limits[1])
            widths = widths[(widths >= narrowest) & (widths <= widest)]
            if not widths.size:
                widths = np.array([np.clip(sigma, narrowest, widest) if narrowest <= widest
                                   else sigma])
            model = fit_config.start == "model"
            best, index, fitted, back = _least_squares_comb(
                wv, prof, rest_wl * (ref_wl + trial[:, None]) / ref_wl, widths,
                ratios if model else None, poisson, pixel, None if model else weights)
            sigma = float(widths[index])
            # A component the fit gives no light starts at the share of the
            # peak the search gives a component not known to be bright, as at
            # zero amplitude the fit could not move its centre or width.
            amplitudes = np.where(fitted > 0, fitted, peak * _GUESS_FRACTION)
            shift = float(trial[best])
        else:
            # No trial shift keeps the comb inside the window and the limits,
            # so use the brightest pixel and its nearest component as a
            # Doppler factor.
            peak_wl = float(wv[np.nanargmax(prof_c)])
            nearest = float(rest_wl[np.argmin(np.abs(rest_wl - peak_wl))])
            shift = ref_wl * (peak_wl / nearest - 1.0)
    else:
        shift = 0.0

    if allowed[0] <= allowed[1]:
        shift = float(np.clip(shift, *allowed))
    doppler = (ref_wl + shift) / ref_wl
    full_guess = np.zeros(fit_config.n_full_params)
    for i, comp in enumerate(fit_config.components):
        base = 3 * i
        full_guess[base] = amplitudes[i]
        full_guess[base + 1] = rest_wl[i] * doppler
        full_guess[base + 2] = sigma
    # A start outside a component's limits is moved to the nearest limit, as
    # the optimisers need one inside them.
    for i, comp in enumerate(fit_config.components):
        for offset, limits in ((1, comp.centre_limits()), (2, comp.sigma_limits())):
            if limits is not None:
                full_guess[3 * i + offset] = np.clip(full_guess[3 * i + offset], *limits)
    if poisson and finite.any():
        lines = multi_gaussian(wv, *full_guess[:-1], 0.0,
                               n_components=fit_config.n_components)
        back = _poisson_background_start(prof, lines)
    full_guess[-1] = back
    return full_guess


def _mpfit_residuals(p, fjac=None, x=None, y=None, n_components=1,
                     ratio_params=None, pixel=None, err=None, poisson=False):
    """Residual function in the form mpfit expects.

    Returns `[status, residuals]`, with `status` 0 for success. The
    residuals are divided by `err`, each pixel's uncertainty. With
    `poisson`, `y` is counts and the residuals are those of
    :func:`_poisson_residuals`.
    """
    p_eval = np.array(p, dtype=float)
    if ratio_params:
        for child_idx, parent_idx in _in_dependency_order(ratio_params):
            p_eval[child_idx] = p_eval[parent_idx] * p[child_idx]
    model = _line_profile(x, *p_eval, n_components=n_components, pixel=pixel)
    if poisson:
        return [0, _poisson_residuals(y, model)]
    residuals = y - model
    return [0, residuals if err is None else residuals / err]


def _fit_one_multi(wv: np.ndarray, prof: np.ndarray,
                   fit_config: FitConfig,
                   ratio_params: dict | None = None,
                   pixel: float | None = None,
                   sigma: np.ndarray | None = None,
                   poisson: bool = False) -> tuple[np.ndarray, bool]:
    """Fit one spectrum with several Gaussians using mpfit.

    With `pixel`, the Gaussians are averaged over pixels that wide
    (:func:`_line_profile`). The residuals are divided by `sigma`, each
    pixel's uncertainty. With `poisson`, the spectrum is counts, fitted by
    their Poisson likelihood (:func:`_poisson_residuals`), with every
    amplitude and the background held at zero or above so the model is too.

    The fit uses wavelengths in pixels and the signal over its largest
    value, as the single-Gaussian fits do (:func:`_single_fit_scales`). In
    cgs, the columns of the Jacobian of a spectrum of 1e6 or more span over
    1e15. mpfit's rank test then takes the amplitudes' columns as zero, and
    the fit stops several km/s from the best fit while reporting success.

    Returns the full parameter vector (length `3*N + 1`), with ratios
    converted back to absolute amplitudes, and whether the fit succeeded;
    see :func:`_mpfit_succeeded`.
    """
    p0_orig = _guess_multi_params(wv, prof, fit_config, poisson, pixel, sigma)
    offset, step, scale = _single_fit_scales(wv, prof)
    if poisson:
        # Leave counts unscaled, as their likelihood depends on their values.
        scale = 1.0
    p0 = p0_orig.copy()
    p0[0::3] /= scale
    p0[1::3] = (p0[1::3] - offset) / step
    p0[2::3] /= step

    # This spectrum's initial guesses
    parinfo = _build_parinfo(fit_config, offset, step, ratio_params)
    for i, info in enumerate(parinfo):
        info["value"] = p0[i]

    # Amplitudes held below another's start as ratios. Use the original
    # guesses, as a parent may already have been converted.
    if ratio_params:
        for child_idx, parent_idx in ratio_params.items():
            ratio = _start_ratio(wv, prof, p0_orig, child_idx, parent_idx)
            parinfo[child_idx]["value"] = ratio
            p0[child_idx] = ratio

    if poisson:
        nc = fit_config.n_components
        held = [3 * i for i in range(nc) if 3 * i not in (ratio_params or {})] + [3 * nc]
        for index in held:
            p0[index] = max(p0[index], 0.0)
            parinfo[index].update({"value": p0[index], "limited": [1, 0], "limits": [0.0, 0.0]})
    else:
        # The model is linear in the amplitudes, their ratios and the
        # background, so they are stepped by the signal's scale to find the
        # derivatives, as in _fit_one_mpfit.
        nc = fit_config.n_components
        for index in [3 * i for i in range(nc)] + [3 * nc]:
            parinfo[index]["step"] = 1.0

    functkw = {"x": (np.asarray(wv, dtype=float) - offset) / step,
               "y": np.asarray(prof, dtype=float) / scale,
               "n_components": fit_config.n_components,
               "ratio_params": ratio_params,
               "pixel": None if pixel is None else pixel / step,
               "err": None if sigma is None else np.asarray(sigma, dtype=float) / scale,
               "poisson": poisson}

    try:
        result = mpfit(_mpfit_residuals, p0, parinfo=parinfo,
                       functkw=functkw, quiet=True,
                       maxiter=fit_config.max_iter)
        if result.status > 0:
            out = np.asarray(result.params, dtype=float)
            # Ratios back to absolute amplitudes
            if ratio_params:
                for child_idx, parent_idx in _in_dependency_order(ratio_params):
                    out[child_idx] = out[parent_idx] * result.params[child_idx]
            out = _single_fit_back(out, offset, step, scale)
            return out, _mpfit_succeeded(result.status, out)
    except Exception:
        pass

    return p0_orig, False  # initial guess, as absolute amplitudes


# ---------------------------------------------------------------------------
#  Public fitting entry point
# ---------------------------------------------------------------------------
def _unmeasurable(params: np.ndarray, spectra: np.ndarray, wavelength: np.ndarray,
                  n_components: int, kept: np.ndarray | None = None) -> np.ndarray:
    """
    Fits that cannot have measured a line, to be counted as failed.

    Only the pixels in `kept` are considered, by default the finite ones. A
    flat spectrum, such as one with no photons or no kept pixel, holds no
    line. A component wider than the span of kept pixels is background, not
    a line. A fitted centre of any component, tied or not, more than half a
    pixel beyond the outermost kept pixel lies past that pixel's outer edge.
    There is no data there, so no line was measured. This holds at the ends
    of the window as well as where end pixels were left out. The edge is
    used rather than the pixel centre because a pixel records the light over
    its whole width, so a line centred anywhere within it is still in the
    data.

    Also makes the widths positive in place, as a Gaussian does not depend
    on the sign of its width. This flips the sign of the intensity computed
    from a negative width.
    """
    widths = np.abs(params[..., 2:3 * n_components:3])
    params[..., 2:3 * n_components:3] = widths
    centres = params[..., 1:3 * n_components:3]
    spectra = np.asarray(spectra)
    wavelength = np.asarray(wavelength)
    half_pixel = 0.5 * np.median(np.abs(np.diff(wavelength))) if wavelength.size > 1 else 0.0

    def beyond(shortest, longest):
        return np.any((centres < np.expand_dims(shortest - half_pixel, -1))
                      | (centres > np.expand_dims(longest + half_pixel, -1)), axis=-1)

    finite = np.isfinite(spectra) if kept is None else kept
    if not np.issubdtype(spectra.dtype, np.floating):
        if finite.all():
            return (np.all(spectra == spectra[..., :1], axis=-1)
                    | np.any(widths > np.ptp(wavelength), axis=-1)
                    | beyond(np.min(wavelength), np.max(wavelength)))
        spectra = spectra.astype(float)
    wavelength = np.broadcast_to(wavelength, spectra.shape)

    def extent(values):
        return (np.max(values, axis=-1, where=finite, initial=-np.inf),
                np.min(values, axis=-1, where=finite, initial=np.inf))

    highest, lowest = extent(spectra)
    flat = highest <= lowest
    longest, shortest = extent(wavelength)
    too_wide = np.any(widths > (longest - shortest)[..., np.newaxis], axis=-1)
    return flat | too_wide | beyond(shortest, longest)


# Pieces of spectra per fitting worker in `fit_cube_gauss`, so the workers
# that finish first wait only a little for the others.
FIT_PIECES_PER_WORKER = 8


@overload
def fit_cube_gauss(signal_cube: NDCube, n_jobs: int = -1,
                   fit_config: FitConfig | None = None, *,
                   return_failed: Literal[False] = False, pixel_mean: bool = False,
                   uncertainty: np.ndarray | None = None, poisson: bool = False
                   ) -> tuple[np.ndarray, list[u.Unit]]: ...


@overload
def fit_cube_gauss(signal_cube: NDCube, n_jobs: int = -1,
                   fit_config: FitConfig | None = None, *,
                   return_failed: Literal[True], pixel_mean: bool = False,
                   uncertainty: np.ndarray | None = None, poisson: bool = False
                   ) -> tuple[np.ndarray, list[u.Unit], np.ndarray]: ...


def fit_cube_gauss(signal_cube: NDCube, n_jobs: int = -1,
                   fit_config: FitConfig | None = None, *,
                   return_failed: bool = False, pixel_mean: bool = False,
                   uncertainty: np.ndarray | None = None, poisson: bool = False):
    """
    Fit a Gaussian, or several for a blend, on a flat background to every spectrum.

    By default each Gaussian is evaluated at the centre of each wavelength
    pixel, as observers fit spectra. With `pixel_mean`, it is averaged over
    each pixel instead, which is what the pixel records. The two differ for
    a line not much wider than a pixel.

    By default every pixel of a spectrum has the same weight. With
    `uncertainty`, each is weighted by one over its uncertainty squared, as
    eispac weights its fits. Only the ratios of the uncertainties within a
    spectrum matter, not their scale. With `poisson`, the spectra are counts,
    such as photons, and each is fitted by maximum Poisson likelihood
    instead. This needs no uncertainty, even for a pixel with no counts.

    Parameters
    ----------
    signal_cube : NDCube
        Spectra, shaped (along the slit, slit positions, wavelength).
    n_jobs : int, optional
        Number of processes; -1 for one per CPU. Default -1.
    fit_config : FitConfig, optional
        Fit configuration. Default None, for one Gaussian.
    return_failed : bool, optional
        Also return which fits failed. Keyword only. Default False.
    pixel_mean : bool, optional
        Fit the Gaussians' mean over each pixel. Keyword only. Default False.
    uncertainty : np.ndarray, optional
        Uncertainty of every value in the cube, same shape as its data or
        broadcastable to it. A pixel whose uncertainty is NaN or positive
        infinity is left out. A ValueError is raised for an uncertainty at
        or below zero where the value is finite, or if there are finite
        values but none has a finite uncertainty. Keyword only. Default None,
        for an unweighted fit.
    poisson : bool, optional
        Fit the spectra as counts by their Poisson likelihood, with every
        amplitude and the background held at zero or above. Each finite
        count must be zero or more. Not with `uncertainty`. Keyword only.
        Default False.

    Returns
    -------
    data_array : np.ndarray
        Fitted values, shaped (along the slit, slit positions, parameters).
        The parameters are `[peak, centre, sigma, background]` for one
        Gaussian and `[peak0, centre0, sigma0, peak1, ..., background]` for
        several.
    units_list : list of Unit
        Unit of each parameter.
    failed : np.ndarray of bool
        True where the fit failed, shaped (along the slit, slit positions).
        This includes where the optimiser used up `max_iter`, and the fits
        given in the Notes. Only with `return_failed`.

    Notes
    -----
    A pixel whose value is NaN or infinite is left out, as is one whose
    uncertainty is NaN or positive infinity, and each spectrum is fitted to
    the pixels kept. Such a spectrum is a failed fit if fewer pixels are
    kept than free parameters. Any spectrum is also a failed fit if its kept
    pixels are flat, if a fitted width is more than their span, or if the
    fitted centre of any component, tied or not, lies more than half a pixel
    beyond the outermost kept pixel. That is past the pixel's outer edge,
    where there is no data, so no line was measured there.
    """
    n_slit, n_scan, _ = signal_cube.shape
    wv = signal_cube.axis_world_coords_values(2)[0].cgs  # wavelength axis

    # A component outside the window has no line to fit, and would come back
    # at its guess with no spread, like a perfect measurement.
    if fit_config is not None and not fit_config.is_single:
        for idx, component in enumerate(fit_config.components):
            if not wv.min() <= component.wavelength.to(wv.unit) <= wv.max():
                raise ValueError(
                    f"fitting.components[{idx}] is at {component.wavelength}, outside the "
                    f"observed window, {wv.min().to(u.AA):.3f} to {wv.max().to(u.AA):.3f}, "
                    f"so there is no line of it to fit. Check its wavelength.")

    # Without a fitting block, use FitConfig's default iteration limit.
    max_iter = FitConfig.max_iter if fit_config is None else fit_config.max_iter
    # Pixel width in cm, the unit the fits use for wavelength.
    pixel = spectral_pixel_width(signal_cube).to_value(wv.unit) if pixel_mean else None

    if poisson and uncertainty is not None:
        raise ValueError("A Poisson fit needs no uncertainty: give poisson or uncertainty, "
                         "not both.")
    # Pixels the fits keep: those with a finite value and, if given, a finite uncertainty.
    kept = np.isfinite(signal_cube.data)
    if poisson and np.any(kept & (signal_cube.data < 0)):
        raise ValueError("A Poisson fit is of counts, which are zero or more.")
    if uncertainty is not None:
        try:
            uncertainty = np.broadcast_to(np.asarray(uncertainty, dtype=float),
                                          signal_cube.data.shape)
        except ValueError:
            raise ValueError(
                f"The uncertainty, shaped {np.shape(uncertainty)}, does not match the "
                f"spectra, shaped {signal_cube.data.shape}.") from None
        if np.any(kept & (uncertainty <= 0)):
            raise ValueError("The uncertainty of a finite value must be above zero, or NaN "
                             "to leave that pixel out, as each pixel is weighted by one over "
                             "its square.")
        finite_uncertainty = np.isfinite(uncertainty)
        if kept.any() and not np.any(kept & finite_uncertainty):
            raise ValueError("No finite value has a finite uncertainty, so there is nothing "
                             "to weight the fits by.")
        kept &= finite_uncertainty

    min_pixels = _n_free_params(fit_config)

    # Fit in pieces: one per row on one CPU, else FIT_PIECES_PER_WORKER per
    # worker.
    n_spectra = n_slit * n_scan
    workers = effective_n_jobs(n_jobs)
    n_pieces = max(1, n_slit if workers == 1
                   else min(n_spectra, FIT_PIECES_PER_WORKER * workers))
    piece_edges = np.linspace(0, n_spectra, n_pieces + 1).astype(int)
    spectra = signal_cube.data.reshape(n_spectra, -1)
    flat_uncertainty = None if uncertainty is None else uncertainty.reshape(n_spectra, -1)
    flat_kept = kept.reshape(n_spectra, -1)

    def _pieces():
        """Each piece of the spectra, with its uncertainties and the pixels kept."""
        for first, last in zip(piece_edges[:-1], piece_edges[1:]):
            yield (spectra[first:last],
                   None if flat_uncertainty is None else flat_uncertainty[first:last],
                   flat_kept[first:last])

    if fit_config is None or fit_config.is_single:
        # One Gaussian on a background, with its own fast fit.
        use_mpfit = fit_config is not None and fit_config.backend == "mpfit"
        fit_one = _fit_one_mpfit if use_mpfit else _fit_one

        def _fit(wave, prof, sigma):
            return fit_one(wave, prof, max_iter, pixel, sigma, poisson)

        _start = _guess_params
        n_components, n_params = 1, 4
        description = "Fit chunks"
    else:
        n_components, n_params = fit_config.n_components, fit_config.n_full_params
        description = "Fit chunks (multi)"
        if fit_config.backend != "mpfit":
            # scipy, the default: lm without bounds, trf with them.
            (model_func, free_to_full, n_free, free_indices, ratio_spec, bounds, has_bounds,
             jac_func) = _build_scipy_multi(fit_config, None if pixel is None else pixel * 1e8)

            def _fit(wave, prof, sigma):
                return _fit_one_scipy_multi(wave, prof, fit_config, model_func, free_to_full,
                                            free_indices, ratio_spec, bounds, has_bounds,
                                            jac_func, sigma, poisson, pixel)

        else:
            # mpfit, slower. Amplitudes held below another's are fitted as
            # ratios of it.
            ratio_params: dict[int, int] = {}
            for i, comp in enumerate(fit_config.components):
                if comp.amplitude_greater_than is not None:
                    j = comp.amplitude_greater_than
                    ratio_params[3 * j] = 3 * i
            ratio_params = ratio_params or None

            def _fit(wave, prof, sigma):
                return _fit_one_multi(wave, prof, fit_config, ratio_params, pixel, sigma,
                                      poisson)

        def _start(wave, prof):
            return _guess_multi_params(wave, prof, fit_config, poisson, pixel)

    def _fit_block(spec_block, unc_block, kept_block):
        results = np.empty((spec_block.shape[0], n_params))
        succeeded = np.empty(spec_block.shape[0], dtype=bool)
        for i in range(spec_block.shape[0]):
            results[i], succeeded[i] = _fit_finite(
                _fit, wv.value, spec_block[i],
                None if unc_block is None else unc_block[i], kept_block[i], min_pixels,
                _start)
        return results, succeeded

    # No more workers than pieces: a few spectra would otherwise start a worker
    # on every CPU, each importing the package before its first fit.
    with tqdm_joblib(tqdm(total=n_pieces, desc=description, leave=False)):
        results = Parallel(n_jobs=min(workers, n_pieces))(
            delayed(_fit_block)(*piece) for piece in _pieces()
        )

    data_array = np.concatenate([r[0] for r in results]).reshape(n_slit, n_scan, n_params)
    failed = ~np.concatenate([r[1] for r in results]).reshape(n_slit, n_scan)
    failed |= _unmeasurable(data_array, signal_cube.data, wv.value, n_components, kept)

    # Amplitude, centre and width of each component, then the background.
    units_list = [signal_cube.unit, wv.unit, wv.unit] * n_components + [signal_cube.unit]

    if return_failed:
        return data_array, units_list, failed
    return data_array, units_list


# ---------------------------------------------------------------------------
#  Results by component
# ---------------------------------------------------------------------------

def component_names(fit_config: FitConfig | None,
                    rest_wavelength: u.Quantity) -> list[str]:
    """
    Names of the fitted components, in fit order.

    Parameters
    ----------
    fit_config : FitConfig or None
        Fit configuration. A single-Gaussian fit has one component.
    rest_wavelength : u.Quantity
        Rest wavelength of the line, used to name a single-Gaussian fit.

    Returns
    -------
    list of str
    """
    if fit_config is None or fit_config.is_single:
        return [default_component_name(rest_wavelength)]
    return [default_component_name(c.wavelength) if c.name is None else c.name
            for c in fit_config.components]


def spectral_pixel_width(cube: NDCube) -> u.Quantity:
    """Width of one spectral pixel, above zero, of a cube with wavelength on its last axis."""
    wavelength = u.Quantity(cube.axis_world_coords_values(2)[0]).to(u.cm)
    return abs(wavelength[1] - wavelength[0])


def fit_quantities(fit_data: np.ndarray, units: list,
                   wavelength_step: u.Quantity, rest_wavelength: u.Quantity,
                   fit_config: FitConfig | None = None) -> dict:
    """
    Intensity, velocity and width of every fitted component, by name.

    Parameters
    ----------
    fit_data : np.ndarray
        Fitted parameters with the parameter axis last, as from
        :func:`fit_cube_gauss`.
    units : list of Unit
        One unit per parameter, as from :func:`fit_cube_gauss`.
    wavelength_step : u.Quantity
        Width of one spectral pixel; its sign is ignored.
    rest_wavelength : u.Quantity
        Rest wavelength of a single-Gaussian fit. With components, each uses
        its own.
    fit_config : FitConfig, optional
        Fit configuration; None for a single Gaussian.

    Returns
    -------
    dict
        `components` maps each component name to `intensity`, `velocity` and
        `width`, and `background` holds the fitted background. Each is a
        Quantity shaped like `fit_data` without its last axis. `intensity` is
        the fitted Gaussian summed over spectral pixels, so it is in counts,
        like the total signal maps. `velocity` is relative to the component's
        rest wavelength, and `width` is the Gaussian sigma.
    """
    names = component_names(fit_config, rest_wavelength)
    if fit_config is None or fit_config.is_single:
        rest = [rest_wavelength]
    else:
        rest = [c.wavelength for c in fit_config.components]

    components = {}
    for i, (name, lam0) in enumerate(zip(names, rest)):
        peak = fit_data[..., 3 * i] * units[3 * i]
        centre = fit_data[..., 3 * i + 1] * units[3 * i + 1]
        sigma = fit_data[..., 3 * i + 2] * units[3 * i + 2]
        pixels = (sigma / abs(wavelength_step)).to(u.dimensionless_unscaled)
        components[name] = {
            "intensity": np.sqrt(2 * np.pi) * peak * pixels * u.pix,
            "velocity": wl_to_vel(centre, lam0).to(u.km / u.s),
            "width": sigma.to(u.AA),
        }
    return {"components": components,
            "background": fit_data[..., -1] * units[-1]}


def _bessel(fit_config: FitConfig | None) -> bool:
    """Whether standard deviations divide by n - 1, as `fit_config.bessel_correction` says."""
    return fit_config is not None and fit_config.bessel_correction


def _iteration_statistics(values: np.ndarray, leave_out: np.ndarray | None,
                          bessel: bool) -> tuple:
    """
    First value, mean and standard deviation over the iterations, the first axis.

    The values where `leave_out` is True, such as failed fits, are left out
    of the mean and standard deviation. With `bessel`, the standard
    deviation divides by n - 1 rather than n. Where no value is left, or
    only one with `bessel`, the statistics are NaN.
    """
    kept = values if leave_out is None else np.where(leave_out, np.nan, values)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return (kept[0], np.nanmean(kept, axis=0),
                np.nanstd(kept, axis=0, ddof=1 if bessel else 0))


def summarise_fits(fit_data: np.ndarray, failed: np.ndarray, units: list,
                   wavelength_step: u.Quantity, rest_wavelength: u.Quantity,
                   fit_config: FitConfig | None = None) -> dict:
    """
    Statistics of the Monte Carlo fits, per parameter and per component.

    Failed fits are left out of every mean and standard deviation. A pixel
    whose fits all failed has NaN statistics. The intensity statistics are
    taken over each iteration's intensity, so they account for the peak and
    width moving together, which the per-parameter statistics cannot.

    Parameters
    ----------
    fit_data : np.ndarray
        Shape `(n_iter, n_slit, n_scan, n_params)`.
    failed : np.ndarray of bool
        Shape `(n_iter, n_slit, n_scan)`, True where a fit failed.
    units, wavelength_step, rest_wavelength, fit_config
        As for :func:`fit_quantities`. `fit_config.bessel_correction` makes
        the standard deviations divide by n - 1 rather than n, and
        `fit_config.save_iterations` keeps `fit_data` and `failed`.

    Returns
    -------
    dict
        `first_fit_data` (the first iteration, failed or not), `mean_data`,
        `std_data` and `units`, per parameter, and:

        - `components`: for each component name, its `rest_wavelength`,
          `tied` (names of the components its `velocity` and `width` are
          tied to, or None), and `intensity`, `velocity` and `width`, each
          with `first`, `mean` and `std` maps. `first` is NaN where the
          first fit failed.
        - `background`: `first`, `mean` and `std` maps.
        - `primary_component`: name of the primary component.
        - `failed_fits`: number of failed fits in each pixel.
        - `n_iterations`: number of fits in each pixel.
        - `bessel_correction`: whether the standard deviations divide by
          n - 1.
        - `iterations`: `fit_data` and `failed`, only when
          `fit_config.save_iterations` is set.
    """
    bessel = _bessel(fit_config)

    def _stats(values, leave_out):
        return _iteration_statistics(values, leave_out, bessel)

    _, mean_data, std_data = _stats(fit_data, failed[..., np.newaxis])

    quantities = fit_quantities(fit_data, units, wavelength_step,
                                rest_wavelength, fit_config)
    names = list(quantities["components"])
    configured = ([None] if fit_config is None or fit_config.is_single
                  else fit_config.components)

    def _summary(q):
        first, mean, std = _stats(q.value, failed)
        return {"first": first * q.unit, "mean": mean * q.unit,
                "std": std * q.unit}

    components = {}
    for name, comp, values in zip(names, configured,
                                  quantities["components"].values()):
        components[name] = {
            "rest_wavelength": rest_wavelength if comp is None else comp.wavelength,
            "tied": {
                "velocity": (None if comp is None or comp.tie_center is None
                             else names[comp.tie_center]),
                "width": (None if comp is None or comp.tie_width is None
                          else names[comp.tie_width]),
            },
            **{key: _summary(values[key])
               for key in ("intensity", "velocity", "width")},
        }

    summary = {
        "first_fit_data": fit_data[0],
        "mean_data": mean_data,
        "std_data": std_data,
        "units": units,
        "components": components,
        "background": _summary(quantities["background"]),
        "primary_component": names[0 if fit_config is None or fit_config.is_single
                                   else fit_config.primary_component],
        "failed_fits": np.count_nonzero(failed, axis=0),
        "n_iterations": fit_data.shape[0],
        "bessel_correction": bessel,
    }
    if fit_config is not None and fit_config.save_iterations:
        summary["iterations"] = {"fit_data": fit_data, "failed": failed}
    return summary


def ground_truth_summary(cube: NDCube, fit_config: FitConfig | None = None,
                         n_jobs: int = -1, *,
                         uncertainty: np.ndarray | None = None) -> dict:
    """
    Fit the noiseless cube and return each component's velocity and width.

    Parameters
    ----------
    cube : NDCube
        Cube before the instrument, with `rest_wav` in its metadata.
    fit_config : FitConfig, optional
        Fit configuration; None for a single Gaussian.
    n_jobs : int
        Number of processes; -1 for one per CPU.
    uncertainty : np.ndarray, optional
        Each pixel's uncertainty, to weight the fit like the measured
        spectra, as for :func:`fit_cube_gauss`. Keyword only. Default None,
        for an unweighted fit.

    Returns
    -------
    dict
        `fit_truth_data` and `fit_truth_units` as from
        :func:`fit_cube_gauss`, `failed` (True where the fit failed), and
        `components`: for each component name, `velocity` and `width` maps,
        NaN where the fit failed. There is no intensity, because the cube is
        in the units of the synthesis rather than in counts.
    """
    # The cube holds the spectrum averaged over each pixel, so fit
    # pixel-averaged Gaussians. Fitted at pixel centres, a line not much
    # wider than a pixel comes out pulled toward its pixel's middle and too
    # wide, and the truth would hide the same error in the noisy fits.
    data, units, failed = fit_cube_gauss(cube, n_jobs=n_jobs,
                                         fit_config=fit_config,
                                         return_failed=True, pixel_mean=True,
                                         uncertainty=uncertainty)
    quantities = fit_quantities(data, units, spectral_pixel_width(cube),
                                cube.meta["rest_wav"], fit_config)
    components = {
        name: {key: np.where(failed, np.nan, values[key].value) * values[key].unit
               for key in ("velocity", "width")}
        for name, values in quantities["components"].items()
    }
    return {"fit_truth_data": data, "fit_truth_units": units,
            "failed": failed, "components": components}


def velocity_from_fit(fit_arr: u.Quantity | np.ndarray, wl0: u.Quantity,
                      n_jobs: int = -1, fit_config: FitConfig | None = None) -> u.Quantity:
    """
    Line-of-sight velocity of each fitted line from its centre.

    A positive velocity is a redshift, away from the observer.

    Parameters
    ----------
    fit_arr : np.ndarray or u.Quantity
        Fitted values from `fit_cube_gauss`, with the parameters on the last
        axis.
    wl0 : u.Quantity
        Rest wavelength the velocity is measured from.
    n_jobs : int, optional
        Ignored.
    fit_config : FitConfig, optional
        Fit configuration of a blend, which gives the parameter holding the
        primary component's centre.

    Returns
    -------
    u.Quantity
        Velocity in each pixel, in cm/s.
    """
    idx = 1 if (fit_config is None or fit_config.is_single) else fit_config.idx_center
    centres_raw = fit_arr[..., idx]  # (n_slit, n_scan)
    # As a Quantity array
    if isinstance(centres_raw, u.Quantity):
        centres = centres_raw.to(wl0.unit)
    elif np.asarray(centres_raw).dtype != object:
        # fit_cube_gauss fits in the cube's wavelengths in cgs.
        centres = u.Quantity(centres_raw, u.cm).to(wl0.unit)
    else:  # object array of Quantity scalars
        get_val = np.vectorize(lambda q: q.to_value(wl0.unit))
        centres = u.Quantity(get_val(centres_raw), wl0.unit)

    return wl_to_vel(centres, wl0).to(u.cm / u.s)


def width_from_fit(fit_arr: u.Quantity | np.ndarray, n_jobs: int = -1,
                   fit_config: FitConfig | None = None) -> u.Quantity:
    """
    Width of each fitted line: its Gaussian sigma, in wavelength.

    Parameters
    ----------
    fit_arr : np.ndarray or u.Quantity
        Fitted values from `fit_cube_gauss`, with the parameters on the last
        axis.
    n_jobs : int, optional
        Ignored.
    fit_config : FitConfig, optional
        Fit configuration of a blend, which gives the parameter holding the
        primary component's width.

    Returns
    -------
    u.Quantity
        Width in each pixel: in cm for a plain array, as `fit_cube_gauss`
        returns, or in the unit of `fit_arr` for quantities.
    """
    idx = 2 if (fit_config is None or fit_config.is_single) else fit_config.idx_sigma
    widths_raw = fit_arr[..., idx]  # (n_slit, n_scan)
    # As a Quantity array
    if isinstance(widths_raw, u.Quantity):
        widths = widths_raw
    elif np.asarray(widths_raw).dtype != object:
        widths = u.Quantity(widths_raw, u.cm)
    else:  # object array of Quantity scalars
        get_val = np.vectorize(lambda q: q.value)
        get_unit = widths_raw.flat[0].unit  # unit of the first element
        widths = u.Quantity(get_val(widths_raw), get_unit)

    return widths


def analyse(fits_all: u.Quantity | np.ndarray, v_true: u.Quantity, wl0: u.Quantity,
            fit_config: FitConfig | None = None, *, failed: np.ndarray | None = None) -> dict:
    """
    Mean and scatter of the velocity and width over Monte Carlo iterations.

    The statistics are those of :func:`summarise_fits`. Fits marked in
    `failed` are left out, and `fit_config.bessel_correction` makes the
    standard deviations divide by n - 1 rather than n.

    Parameters
    ----------
    fits_all : np.ndarray or u.Quantity
        Fits of every iteration, with the iterations on the first axis and
        the parameters on the last.
    v_true : u.Quantity
        True velocity, for comparison.
    wl0 : u.Quantity
        Rest wavelength the velocity is measured from.
    fit_config : FitConfig, optional
        Fit configuration of a blend.
    failed : np.ndarray of bool, optional
        True where a fit failed, shaped as `fits_all` without its last axis,
        as :func:`fit_cube_gauss` gives with `return_failed`. Keyword only.
        Default None, which keeps every fit.

    Returns
    -------
    dict
        `v_mean`, `v_std`, `w_mean` and `w_std`: mean and standard deviation
        of the velocity and width over the iterations. `v_err`: true
        velocity minus the mean. `v_samples` and `w_samples`: every
        iteration's values, failed or not. `v_true`: the true velocity.
    """
    v_all = velocity_from_fit(fits_all, wl0, fit_config=fit_config)
    w_all = width_from_fit(fits_all, fit_config=fit_config)
    if failed is not None:
        failed = np.asarray(failed, dtype=bool)
        if failed.shape != v_all.shape:
            raise ValueError(f"failed is shaped {failed.shape}, but the fits give "
                             f"{v_all.shape} velocities; it needs one flag per fit.")
    bessel = _bessel(fit_config)
    _, v_mean, v_std = _iteration_statistics(v_all.value, failed, bessel)
    _, w_mean, w_std = _iteration_statistics(w_all.value, failed, bessel)
    v_mean, v_std = v_mean * v_all.unit, v_std * v_all.unit
    return {
        "v_mean": v_mean,
        "v_std":  v_std,
        "v_err":  v_true - v_mean,
        "v_samples": v_all,
        "v_true":    v_true,
        "w_mean": w_mean * w_all.unit,
        "w_std":  w_std * w_all.unit,
        "w_samples": w_all,
    }
