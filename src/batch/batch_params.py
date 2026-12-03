import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'core'))

from data_classes import ResolutionFunction

# ---------------------------------------------------------------------------
# Data loading defaults
# ---------------------------------------------------------------------------

DATA_PARAMS = {
    'name_file': 'WB100.dat',
    'left_of_max': 3,
    'left_of_max_t0': 20,
    'stop_data': 25800,
    'start_bg': 25000,
    'stop_bg': 25800,
    'binning': 10,
    'psperchannel': 3.0,
}

# ---------------------------------------------------------------------------
# Simulation defaults (used when running without real data)
# ---------------------------------------------------------------------------

DEFAULT_SIMULATION_PARAMS = {
    'sim_smoothness': 1000,
    'countsInSpectrum': 30e6,
    'const_background': 5.0,
    'tau_mean_sim': [125., 380., 1500., 2500],
    'tau_stddev_sim': [5., 5., 200., 200],
    'Int_mean_sim': [0.15, 0.15, 0.5, 0.2],
}

# ---------------------------------------------------------------------------
# MELT algorithm defaults
# ---------------------------------------------------------------------------

MELT_PARAMS = {
    'cutoff': 1e-6,
    'entweight_start': 1e-4,
    'entweight_end': 1e-9,
    'cutoff_chi2': 1.4,
}

DEFAULT_PARAMS = {
    'enditer': 1000,
    'Ntau': 250,
    'const': 4,
    'increment': 30,
    'll_tau': 50.,
    'tau_start': 25.,
    'tau_end': 6000.,
    'b': 0,
    'chanshift': 0,
}

# ---------------------------------------------------------------------------
# Resolution functions (one per beam energy)
# Edit FWHM/intensity/shift here when recalibrating the instrument.
# ---------------------------------------------------------------------------

RESOLUTION_4keV  = ResolutionFunction(n_gauss=2, FWHM=[200.3, 224.7], intensity=[0.31, 0.69], shift=[0.0, -42.6])
RESOLUTION_10keV = ResolutionFunction(n_gauss=2, FWHM=[185.9, 244.5], intensity=[0.40, 0.60], shift=[0.0,  -7.3])
RESOLUTION_12keV = ResolutionFunction(n_gauss=2, FWHM=[175.6, 242.2], intensity=[0.32, 0.68], shift=[0.0,  -7.7])
RESOLUTION_16keV = ResolutionFunction(n_gauss=2, FWHM=[167.8, 238.9], intensity=[0.28, 0.72], shift=[0.0,  -0.3])

RESOLUTION_REGISTRY = {
    "RESOLUTION_4keV":  RESOLUTION_4keV,
    "RESOLUTION_10keV": RESOLUTION_10keV,
    "RESOLUTION_12keV": RESOLUTION_12keV,
    "RESOLUTION_16keV": RESOLUTION_16keV,
}

# ---------------------------------------------------------------------------
# Parameter sweep ranges  [min, max, n_points]
# Each entry drives create_combinations() in batch_runner.py.
# 'name_file' is absent — it is always supplied at runtime from discovered files.
# ---------------------------------------------------------------------------

Ntau             = [150,  250,   3]
cutoff           = [1e-7, 1e-5,  3]
entweight_start  = [1e-4, 1e-5,  2]
entweight_end    = [1e-7, 1e-9, 2]
binning          = [7,    11,    5]
cutoff_chi2      = [1.4,  1.5,   2]
stop_data        = [24002, 28002, 5]
left_of_max      = [1,    10,    5]
left_of_max_t0   = [10,   100,   5]
start_bg         = [24000, 25500, 5]
stop_bg          = [25500, 27000, 5]

# Maps each sweep parameter to its (bounds, scale, dtype).
# Pass this (plus an extra_definitions for 'name_file') to create_combinations().
PARAM_DEFINITIONS = {
    'Ntau':            (Ntau,            'linear', int),
    'cutoff':          (cutoff,          'log',    float),
    'entweight_start': (entweight_start, 'log',    float),
    'entweight_end':   (entweight_end,   'log',    float),
    'cutoff_chi2':     (cutoff_chi2,     'linear', float),
    'binning':         (binning,         'linear', int),
    'stop_data':       (stop_data,       'linear', int),
    'left_of_max':     (left_of_max,     'linear', int),
    'left_of_max_t0':  (left_of_max_t0,  'linear', int),
    'start_bg':        (start_bg,        'linear', int),
    'stop_bg':         (stop_bg,         'linear', int),
}
