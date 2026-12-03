from dataclasses import dataclass, field
from typing import List, Optional, Dict, Callable
import numpy as np

@dataclass(frozen = True, kw_only=True)
class ResolutionFunction:
    n_gauss: int
    FWHM : np.array(float)
    intensity : np.array(float)
    shift : np.array(float)


@dataclass(frozen=True, kw_only=True)
class SourceCorrection:
    n_source : int
    tau : np.array(float)
    intensity : np.array(float)


@dataclass(kw_only=True)
class PALSDataConfig:
    """Minimal time-axis description needed by pySimulate (mirrors the GUI dataclass)."""
    psperchannel: float = 1.0
    data_end: int = 10000


@dataclass(kw_only=True)
class PALSSimulation:
    sim_smoothness : int = 1000
    counts_in_spectrum :int = 12000000
    const_background : float = 15.0
    
    tau_mean_sim : np.array = field(default_factory=lambda: np.array([170., 380., 1500.]))
    tau_stddev_sim : np.array = field(default_factory=lambda: np.array([5., 5., 200.]))
    Int_mean_sim : np.array = field(default_factory=lambda: np.array([0.15, 0.15, 0.70]))
    
    def __post_init__(self):
        # This runs automatically after __init__
        # Check if it's already an array to avoid unnecessary copying
        if not isinstance(self.tau_mean_sim, np.ndarray):
            self.tau_mean_sim = np.array(self.tau_mean_sim)
        if not isinstance(self.tau_stddev_sim, np.ndarray):
            self.tau_stddev_sim = np.array(self.tau_stddev_sim)
        if not isinstance(self.Int_mean_sim, np.ndarray):
            self.Int_mean_sim = np.array(self.Int_mean_sim)


@dataclass(kw_only=True)
class MELTConfig:
    name_file: str
    
    left_of_max: int = field(default_factory=lambda: 2)
    left_of_max_t0: int = field(default_factory=lambda: 100)
    stop_data: int
    start_bg:  int
    stop_bg: int
    
    psperchannel: float
    binning: int
    
    resolutionFunction: ResolutionFunction
    sourceCorrection: Optional[SourceCorrection] = None
    
    cutoff: float = field(default_factory=lambda: 1e-6)
    entweight_start: float = field(default_factory=lambda: 1e-4)
    entweight_end: float = field(default_factory=lambda: 1e-8)
    cutoff_chi2: float = field(default_factory=lambda: 1.5)
    
    saveTcmat: Optional[bool] = False
    nameTcMat: Optional[str] = None
    log_results: Optional[bool] = False
    
    enditer: int = field(default_factory=lambda: 1000)
    Ntau: int = field(default_factory=lambda: 130)
    const: float = field(default_factory=lambda: 4)
    increment: float = field(default_factory=lambda: 30)
    
    ll_tau: float = field(default_factory=lambda: 50.)
    
    #for different tau_grid definition
    tau_start : Optional[float]
    tau_end : Optional[float]
    
    b: int = 0
    chanshift: int = 0
    

