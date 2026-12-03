"""
Synthetic PALS spectrum generator.

Produces noisy lifetime spectra by:
  1. Building a target lifetime distribution from a Gaussian mixture in tau-space.
  2. Sampling `sim_smoothness` exponential decays per component (Monte-Carlo
     integration of the Gaussian).
  3. Convolving the summed decay with a multi-Gaussian instrument response
     function (IRF) via zero-padded FFT (linear, not circular).
  4. Scaling to a target total counts, adding a constant background, and
     applying Gaussian-approximated Poisson noise.

All random draws go through a single `np.random.default_rng(seed)`, so passing
a fixed `seed` on `PALSSimulationConfig` produces bit-identical spectra.
"""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy.optimize import fsolve, minimize_scalar

from data_classes import ResolutionFunction, PALSDataConfig


__all__ = ["PALSSimulationConfig", "pySimulate"]


@dataclass(kw_only=True)
class PALSSimulationConfig:
    tau_grid : np.array

    sim_smoothness : int = 1000
    counts_in_spectrum : int = 12000000
    const_background : float = 15.0

    tau_mean_sim : np.array = field(default_factory=lambda: np.array([170., 380., 1500.]))
    # Width of each Gaussian component in tau-space, expressed as FWHM (ps).
    # Confusingly named `_stddev_` in earlier versions; converted to sigma internally.
    tau_fwhm_sim : np.array = field(default_factory=lambda: np.array([5., 5., 200.]))
    Int_mean_sim : np.array = field(default_factory=lambda: np.array([0.15, 0.15, 0.70]))

    seed : Optional[int] = None

    def __post_init__(self):
        if not isinstance(self.tau_mean_sim, np.ndarray):
            self.tau_mean_sim = np.array(self.tau_mean_sim)
        if not isinstance(self.tau_fwhm_sim, np.ndarray):
            self.tau_fwhm_sim = np.array(self.tau_fwhm_sim)
        if not isinstance(self.Int_mean_sim, np.ndarray):
            self.Int_mean_sim = np.array(self.Int_mean_sim)


class pySimulate:
    """
    Simulation of lifetime spectra based on Gaussian distributed exponential decays.
    Convolves the simulated lifetimes with an IRF and adds statistical noise.
    """

    def __init__(self, sim_params : PALSSimulationConfig,
                    data_config : PALSDataConfig,
                    resolutionFunction : ResolutionFunction):

        self.data_config = data_config
        self.sim_params = sim_params
        self.resolutionFunction = resolutionFunction
        self._rng = np.random.default_rng(sim_params.seed)

        self.normalized_target_distribution = self.calculate_target_LT()
        self.spectrum  = self.simulate_LT_counts()


    def calculate_target_LT(self):
        target_distribution = np.zeros_like(self.sim_params.tau_grid)
        tau_grid = self.sim_params.tau_grid
        for mu, FWHM, intensity in zip(self.sim_params.tau_mean_sim,
                                        self.sim_params.tau_fwhm_sim,
                                        self.sim_params.Int_mean_sim):
            if FWHM > 0:
                sigma = (1.0 / 2.3548) * FWHM
                gaussian = (1.0 / (sigma * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((tau_grid - mu) / sigma)**2)
            else:
                # Dirac delta when the component has zero width
                gaussian = np.zeros_like(tau_grid)
                closest_idx = np.argmin(np.abs(tau_grid - mu))
                gaussian[closest_idx] = 1.0

            target_distribution += intensity * gaussian

        return target_distribution / np.sum(target_distribution)

    def simulate_LT_counts(self):

        stopdat = self.data_config.data_end
        psperchannel = self.data_config.psperchannel

        tau_mean_sim = self.sim_params.tau_mean_sim
        tau_fwhm_sim = self.sim_params.tau_fwhm_sim
        Int_mean_sim = self.sim_params.Int_mean_sim

        sim_smoothness = self.sim_params.sim_smoothness
        counts_in_spectrum = self.sim_params.counts_in_spectrum
        const_background = self.sim_params.const_background

        # Use the widest IRF Gaussian to size the leading dead-time region so that
        # the IRF's full negative tail fits inside the array before t=0 of the decay.
        max_fwhm = np.max(self.resolutionFunction.FWHM)
        sigma_irf = (1.0 / 2.3548) * max_fwhm

        max_shift = np.max(self.resolutionFunction.shift)
        time_offset = max_shift + (25.0 * sigma_irf)

        numberOfLifetimes = len(tau_mean_sim)

        Y = np.zeros(stopdat)
        x = np.arange(stopdat) * psperchannel - time_offset
        x_valid = x >= 0
        x_val = x[x_valid][:, np.newaxis]

        # FWHM_sim → sigma for Gaussian sampling of taus
        tau_sigma_sim = tau_fwhm_sim / 2.3548

        for n in range(numberOfLifetimes):
            y = np.zeros(stopdat)

            taus = self._rng.normal(loc=tau_mean_sim[n], scale=tau_sigma_sim[n], size=sim_smoothness)
            taus = np.maximum(taus, 1e-6)

            taus_row = taus[np.newaxis, :]
            pdf_matrix = (1.0 / taus_row) * np.exp(-x_val / taus_row)
            y[x_valid] = np.sum(pdf_matrix, axis=1)

            y_sum = np.sum(y)
            if y_sum > 0:
                Y += (y / y_sum) * Int_mean_sim[n]

        Y_sum = np.sum(Y)
        if Y_sum > 0:
            Y = Y / Y_sum

        # IRF on the same time grid as the decay
        y_irf = np.zeros(len(x))
        for intensity, mu, FWHM in zip(self.resolutionFunction.intensity,
                                       self.resolutionFunction.shift,
                                       self.resolutionFunction.FWHM):
            if FWHM <= 0:
                continue
            sigma = (1.0 / 2.3548) * FWHM
            y_irf += intensity * (1.0 / (sigma * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x - mu) / sigma)**2)

        y_irf = y_irf / np.sum(y_irf)

        # Zero-pad to avoid circular-convolution wrap-around: a length-2N FFT
        # gives a linear convolution of two length-N signals over [0, 2N-1],
        # which we then truncate back to N.
        n_fft = 2 * stopdat
        fft_Y = np.fft.fft(Y, n=n_fft)
        fft_irf = np.fft.fft(y_irf, n=n_fft)
        spectrum = np.real(np.fft.ifft(fft_Y * fft_irf))[:stopdat]

        total_sum = np.sum(spectrum)

        if total_sum > 0:
            scale_factor = counts_in_spectrum - (stopdat * const_background)
            spectrum = scale_factor * (spectrum / total_sum)
        else:
            spectrum = np.full(stopdat, const_background)

        spectrum += const_background

        sigma_noise = np.sqrt(np.maximum(spectrum, 0))
        noise = self._rng.normal(loc=0.0, scale=sigma_noise)
        spectrum += noise

        return spectrum

    # The two helpers below are kept for GUI/strategy code that estimates a
    # combined IRF FWHM from a multi-Gaussian definition; not used by the
    # simulator itself but moved over with the rest of the module.

    @staticmethod
    def sum_of_gaussians(x, amplitudes, means, sigmas):
        return np.sum([a * np.exp(-((x - m)**2) / (2 * s**2))
                    for a, m, s in zip(amplitudes, means, sigmas)], axis=0)

    @staticmethod
    def calculate_combined_fwhm(amplitudes, means, FWHM):
        sigmas = FWHM / (2 * np.sqrt(np.log(2)))
        res = minimize_scalar(lambda x: - pySimulate.sum_of_gaussians(x, amplitudes, means, sigmas),
                            bounds=(min(means)-3*max(sigmas), max(means)+3*max(sigmas)),
                            method='bounded')
        x_peak = res.x
        y_max = pySimulate.sum_of_gaussians(x_peak, amplitudes, means, sigmas)
        half_max = y_max / 2

        find_half = lambda x: pySimulate.sum_of_gaussians(x, amplitudes, means, sigmas) - half_max

        x_left = fsolve(find_half, x_peak - 2 * max(sigmas))[0]
        x_right = fsolve(find_half, x_peak + 2 * max(sigmas))[0]

        return abs(x_right - x_left)
