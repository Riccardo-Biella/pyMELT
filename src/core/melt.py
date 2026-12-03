""""
License
"""

import numpy as np
from scipy.special import erf, erfc
import scipy.io
import os
from data_classes import *


class MELTCancelled(Exception):
    """Raised when cancel_check returns True between MELT iterations."""
    pass


class pyMELT:


    use_simulation = False
    use_legacy_tgrid = False

    #Random numbers in the code that have no explanation
    noise_floor = 5.0
    TC_calculation_extra_bins = 150 # INCREASED from 10
    TC_calculation_firstchannel = 50 # INCREASED from 20

    debug: bool = False

    def __init__(self, config: MELTConfig, *, progress_callback=None, cancel_check=None):
        self.config = config
        # progress_callback(msg: str) is called instead of print() so the GUI
        # can re-emit messages over SocketIO without parsing stdout. Notebook
        # users pass nothing and see identical behavior via the fallback to print.
        self.progress = progress_callback
        # cancel_check() -> bool is polled at the top of the iteration loops;
        # a True result raises MELTCancelled so the caller can stop cleanly.
        self._cancel_check = cancel_check
        #TODO self.check_config()
        if self.use_legacy_tgrid:
            self.tau = self.generate_tgrid(self.config.Ntau, self.config.const, self.config.increment, self.config.ll_tau)
        else:
            self.tau = self.generate_tgrid(self.config.Ntau, self.config.tau_start, self.config.tau_end)

    def _emit(self, msg):
        (self.progress or print)(msg)

    def _check_cancel(self):
        if self._cancel_check is not None and self._cancel_check():
            raise MELTCancelled('cancelled by user')
    
    def load_data(self, simulation_parameters : PALSSimulation = None, matlab_noise : np.ndarray = None):
        
        # --- 1. Load Data ---
        if simulation_parameters is None:
            # Load ASCII data. Assumes simple single-column or multi-column numeric data.
            filename = self.config.name_file            
            # Load and round to nearest integer (matching MATLAB's round())
            self.DATA_FULL = np.round(np.loadtxt(filename, skiprows = 1)).flatten()
        else:
            self._emit('- simulating lifetime spectrum ... ')
            self.DATA_FULL = self.pySimulate(simulation_parameters) 
        
        # --- 2. Binning ---
        if self.config.binning > 1:
            #TODO: Move in its own function --> also act on ResolutionFunction
            # Truncate to ensure reshape works (drop last partial bin)
            n_elements = len(self.DATA_FULL)
            cutoff = (n_elements // self.config.binning) * self.config.binning
            
            # Reshape and sum
            self.DATA_FULL = self.DATA_FULL[:cutoff].reshape(-1, self.config.binning).sum(axis=1)
            
            # Adjust parameters
            self.config.psperchannel *= self.config.binning
            self.config.left_of_max = max(int(self.config.left_of_max / self.config.binning), 1)
            self.config.left_of_max_t0 = max(int(self.config.left_of_max_t0 / self.config.binning), 1)
            self.config.stop_data = round(self.config.stop_data / self.config.binning)
            self.config.start_bg = round(self.config.start_bg / self.config.binning)
            self.config.stop_bg = round(self.config.stop_bg / self.config.binning) - self.config.binning # Why do we subtract binning? Unclear 

        self.DATA_FULL = self.DATA_FULL.flatten()
        
        # --- 3. Background Calculation ---
        bg_slice = self.DATA_FULL[self.config.start_bg -1 : self.config.stop_bg]
        
        self.bg = np.mean(bg_slice)
        bgstd = np.std(bg_slice, ddof=1) 
        
        # Find max in processed data
        self.index_peak = np.argmax(self.DATA_FULL)
        
        # --- 4. Define D (Analysis Vector) ---
        startD = self.index_peak - self.config.left_of_max
        stopD = self.config.stop_data
        self.D = np.round(self.DATA_FULL[startD : stopD + 1])
        
        # Fix negative values
        # Logic: if (D-bg) < 0 -> returns 0. Else returns D-bg.
        self.D_bg = np.round(np.maximum(self.D - self.bg, 0))
        self.volD = np.sum(self.D - self.bg)
        self.ND = len(self.D)

        # --- 5. Define D_significant (Iterative MOD Range) ---
        # Logic: find where signal decays to background noise level
        # TODO: Check if this breaks with background == 0
        
        end_index = len(self.D) - 1 # Default to end
        
        # Scan from index 25 to end to find where the data goes to background
        for i in range(25, len(self.D)):
            window_mean = np.mean(self.D[i-25 : i+1])
            if abs(window_mean - self.bg) < bgstd:
                end_index = i
                break
                
        # Check safeguard
        if end_index < (self.ND - 16):
            end_index = end_index + 15
        
        # Extract Ds
        self.Ds = self.D[:end_index+1]
        self.volDs = np.sum(self.Ds - self.bg)
        self.NDs = len(self.Ds)

        # --- 6. Define Dt0 (t0 Range) ---
        # Define Dt0, the range within D used by m_t0 for calculating t0 and also
        # by m_mat for calculating startana and stopana. shorter than Ds to save
        # calculating time and also because t0 is more sensitive to variations in
        # the shorter lifetimes
        startDt0 = self.index_peak - self.config.left_of_max_t0
        stopDt0 = self.index_peak + self.config.left_of_max_t0
        
        self.Dt0 = np.round(self.DATA_FULL[startDt0 : stopDt0 + 1])
        self.volDt0 = np.sum(self.Dt0 - self.bg)
        self.NDt0 = len(self.Dt0)
        
        # --- 8. Status Flags ---
        self.no_errors = 1
        self.no_stop = 1
        self.warnflag = 0
    
    def runMELT(self):
        self.initialize_analysis_matrix()
        self.apply_source_correction()
        self._emit('- pre-filtering and iterating... \n')
        self.first_iter()
        self.run_iteration()

        # Get the latest chi2 from the end of the first run_iteration loop
        chi2_current = self.chi2save[-1]

        if getattr(self, 'no_stop', 0) == 1 and chi2_current >= self.config.cutoff_chi2:
            self._emit('convergence problems!')
            self._emit('try and change parameters: ')
            self._emit('1. entwght_start may need to be decreased')
            self._emit('2. FWHM or shift (T0shift) may not be optimal')
            
            # Output zero arrays to prevent plotting scripts from crashing
            self.f2 = np.zeros(self.config.Ntau)
            self.f_max_ent = np.zeros(self.config.Ntau)
            return

        # Run the residual calculations (Mapping to m_res.m)
        self.calculate_residuals()

        self.chi2_initial = chi2_current  # store for diagnostics / comparison
        self.nit_initial = self.nit

        self._emit(f'- initial convergence reached after {self.nit} iterations with chi2={chi2_current:5.3f}')

        self.iter_entropy()

        try:
            self.compute_lifetime_components()
        except Exception:
            self.lt_intensities = np.array([np.nan])
            self.lt_taumeans    = np.array([np.nan])
            self.lt_errors      = np.array([np.nan])
            self.lt_widths      = np.array([np.nan])


    def compute_lifetime_components(self):
        """
        Post-processes the averaged lifetime distribution (self.f2) to extract
        per-peak physical quantities: mean lifetime, fractional intensity,
        intensity error, and FWHM.

        Translated from the MATLAB function m_ltint.m (MELTail).

        Attributes set
        --------------
        self.lt_intensities : ndarray  fractional intensity per peak (0–1)
        self.lt_taumeans    : ndarray  mean lifetime per peak (ps)
        self.lt_errors      : ndarray  intensity error per peak (%) or NaN
        self.lt_widths      : ndarray  FWHM per peak (ps) or NaN
        """
        _empty = np.array([np.nan])

        f2_raw = self.f2.flatten()
        total  = np.sum(f2_raw)
        if total == 0:
            self.lt_intensities = _empty
            self.lt_taumeans    = _empty
            self.lt_errors      = _empty
            self.lt_widths      = _empty
            return

        FC  = f2_raw / total        # normalised distribution
        TAU = self.tau.flatten()
        Ntau = len(FC)

        # --- Peak detection (m_ltint.m lines 19-39) ---
        df     = np.concatenate([[np.diff(FC)[0]], np.diff(FC)])
        rising = (df > 0).astype(int)
        dlogic = np.concatenate([np.diff(rising), [0]])

        lim        = [4]   # fixed left boundary (MATLAB lim(1)=5 → 0-based 4)
        compnumber = 0

        for y in range(Ntau):
            if dlogic[y] == -1:
                compnumber += 1
            elif dlogic[y] == 1 and compnumber > 0:
                while len(lim) <= 2 * compnumber:
                    lim.append(0)
                lim[2 * compnumber - 1] = y      # right boundary of peak (inclusive, 0-based)
                lim[2 * compnumber]     = y + 1  # left boundary of next peak

        if compnumber == 0:
            self.lt_intensities = _empty
            self.lt_taumeans    = _empty
            self.lt_errors      = _empty
            self.lt_widths      = _empty
            return

        if len(lim) > 2 * compnumber:
            lim = lim[:2 * compnumber]
        elif len(lim) < 2 * compnumber:
            while len(lim) < 2 * compnumber:
                lim.append(0)
            lim[2 * compnumber - 1] = Ntau - 6   # MATLAB: Ntau-5 (1-based) → 0-based

        endj = len(lim) - 1

        # --- Errors from covariance matrix (m_ltint.m lines 44-55) ---
        no_errors  = getattr(self, 'no_errors',  1)
        COVARIANCE = getattr(self, 'COVARIANCE', None)
        standevf   = []
        if no_errors == 0 and COVARIANCE is not None:
            for j in range(0, endj, 2):
                lim_l, lim_r = lim[j], lim[j + 1]
                mask = np.zeros(Ntau)
                mask[lim_l:lim_r + 1] = 1.0
                standevf.append(float(np.sqrt(mask @ COVARIANCE @ mask)))
        else:
            standevf = [np.nan] * compnumber

        # --- Per-peak quantities (m_ltint.m lines 60-84) ---
        intensities, taumeans, errors, widths = [], [], [], []

        for idx, j in enumerate(range(0, endj, 2)):
            lim_l = max(0, min(lim[j],     Ntau - 1))
            lim_r = max(lim_l, min(lim[j + 1], Ntau - 1))

            # Linear-scale density over [lim_l, lim_r) — MATLAB FC(lim(j):lim(j+1)-1)./TAU(...)
            thispeak = FC[lim_l:lim_r] / TAU[lim_l:lim_r]
            n = len(thispeak)

            if n == 0:
                widths.append(np.nan)
            else:
                peak_max_val = np.max(thispeak)
                peak_max_idx = np.argmax(thispeak)   # 0-based within thispeak
                half_max     = peak_max_val / 2.0

                thispeak_left  = thispeak[:peak_max_idx + 1]
                thispeak_right = thispeak[peak_max_idx:]

                left_hits  = np.where(thispeak_left  >= half_max)[0]
                right_hits = np.where(thispeak_right >= half_max)[0]

                if len(left_hits) == 0 or len(right_hits) == 0:
                    widths.append(np.nan)
                    self._emit('badly resolved component! may be an artifact')
                else:
                    mid_l2 = left_hits[0]                    # 0-based in thispeak_left
                    mid_l1 = mid_l2 - 1
                    mid_r1 = right_hits[-1] + peak_max_idx   # 0-based in thispeak
                    mid_r2 = mid_r1 + 1

                    if mid_r2 >= n or mid_l1 < 0:
                        widths.append(np.nan)
                        self._emit('badly resolved component! may be an artifact')
                    else:
                        # Right crossing: thispeak descending through half_max → reverse for np.interp
                        val_r1, tau_r1 = thispeak[mid_r1], TAU[mid_r1 + lim_l]
                        val_r2, tau_r2 = thispeak[mid_r2], TAU[mid_r2 + lim_l]
                        tau_right = np.interp(half_max, [val_r2, val_r1], [tau_r2, tau_r1])

                        # Left crossing: thispeak ascending through half_max
                        val_l1, tau_l1 = thispeak[mid_l1], TAU[mid_l1 + lim_l]
                        val_l2, tau_l2 = thispeak[mid_l2], TAU[mid_l2 + lim_l]
                        tau_left = np.interp(half_max, [val_l1, val_l2], [tau_l1, tau_l2])

                        widths.append(abs(tau_right - tau_left))

            # Inclusive range [lim_l, lim_r] for intensity and taumean
            seg_fc  = FC[lim_l:lim_r + 1]
            seg_tau = TAU[lim_l:lim_r + 1]
            intensity = float(np.sum(seg_fc))
            taumean   = float(np.sum(seg_fc * seg_tau) / intensity) if intensity > 0 else np.nan
            error     = float(standevf[idx] / total * 100) if not np.isnan(standevf[idx]) else np.nan

            intensities.append(intensity)
            taumeans.append(taumean)
            errors.append(error)

        self.lt_intensities = np.array(intensities)
        self.lt_taumeans    = np.array(taumeans)
        self.lt_errors      = np.array(errors)
        self.lt_widths      = np.array(widths)

        self._emit('lifetime(ps)\t intensity(%)\t error(%)\t FWHM(ps)')
        for tm, it, er, wd in zip(taumeans, intensities, errors, widths):
            self._emit(f'{tm:6.1f}\t\t {it*100:6.1f}\t\t {er:6.1f}\t\t {wd:6.0f}')


    def initialize_analysis_matrix(self):
        """
        Loads analysis matrix (TC) or calculates it.
        Performs preliminary analysis to determine startana and stopana.
        Refactored from m_mat.m.
        """

        # --- 1. Load or Generate TC Matrix ---
        
        # Check if nameana is defined and file exists
        if self.config.nameTcMat is not None:
            # TODO: Fix
            self.TC = np.load(self.config.nameTcMat)
        else:
            # Generate TC matrix if not loaded
            self.generate_TC_matrix() 

        # --- 2. Find Maxima in TC ---
        # axis=0 finds max down the columns (for each lifetime)
        # argmax returns 0-based indices
        self.indMaxTc = np.argmax(self.TC, axis=0) 

        
        self.Ntauhalf = round(self.config.Ntau / 2) # Neglect longer lifetimes

        # Arrays to store results
        difsqtau = np.zeros(self.Ntauhalf)
        tshiftvec = np.zeros(self.Ntauhalf, dtype=int)

        # Pre-calculate experimental vector to save time inside loops
        # (Dt0 - bg) / volDt0
        exp_vec = (self.Dt0 - self.bg) / self.volDt0

        # --- 3. Iterate to find best Time Shift (tshift) ---
        # Calculate best shift for each tau -> select the best at the end 
        for itau in range(self.Ntauhalf):
            difsqshift = []
            
            # Test 5 shift positions (-2 to +2)
            for ishift in range(5):
                # MATLAB: ishift 1..5.  Formula: ... + ishift - 3  -> Range [-2, 2]
                # Python: ishift 0..4.  Formula: ... + ishift - 2  -> Range [-2, 2]
                shift_val = ishift - 2
                
                #Start index
                startTc = self.indMaxTc[itau] - self.config.left_of_max_t0 + shift_val
                
                #End index
                # MATLAB: stoptc = starttc + NDt0 - 1
                # Python: Slice is exclusive at end, so just + NDt0
                stopTc = startTc + self.NDt0
                
                # Extract column slice
                tc_slice = self.TC[startTc:stopTc, itau]
                
                # Normalize
                tc_norm = tc_slice / np.sum(tc_slice)
                
                # Calculate Sum of Squared Differences (SSD)
                ssd = np.sum((tc_norm - exp_vec)**2)
                difsqshift.append(ssd)

            # Find best shift for this specific lifetime
            indshift = np.argmin(difsqshift) # 0..4
            difsqtau[itau] = difsqshift[indshift]
            
            # Store the actual shift value (-2..2)
            tshiftvec[itau] = indshift - 2

        # --- 4. Select Global Best Fit ---
        # Find which lifetime index (indt0) gave the minimum difference
        indt0 = np.argmin(difsqtau)
        tshift = tshiftvec[indt0]

        # --- 5. Define Analysis Range ---
        # start analysis: index of peak Tc, shift left by config.leftofMax, apply the optimum tshift, optional config.chanshift
        self.startana = self.indMaxTc[indt0] - self.config.left_of_max + tshift + self.config.chanshift

        # MATLAB: stopana = startana + ND - 1
        # Python: stopana is the index.
        self.stopana = self.startana + self.ND
        # --- 6. Prepare Final Analysis Matrix (TCC) ---
        
        # Slice TC for analysis
        # MATLAB: TC(startana:stopana, 1:Ntau)
        # Python: startana : stopana + 1 (to include stopana)
        # Python: :self.Ntau (columns)
        self.TCC = self.TC[self.startana : self.stopana, :self.config.Ntau]

        # Normalize matrix vectors by tau
        # MATLAB: TCC(:,ijk) = TCC(:,ijk) / tau(ijk)
        # Python: Vectorized broadcast division
        self.TCC = self.TCC / self.tau
            
    def generate_TC_matrix(self):
        """
        Makes the exponential matrix TC using the analytical expression 
        for the convolution between the exponential and the resolution curve.
        Refactored from m_tcmat.m.
        """

        # --- 1. Initialize Grid Parameters ---
        ndat = self.ND + self.TC_calculation_extra_bins  # bigger than data -> allow to slide the window in initialize_analysis_matrix to find best fit
        firstchannel = self.TC_calculation_firstchannel # Define firstchannel offset -> negative bins before t0
        self.TC = np.zeros((ndat + firstchannel, self.config.Ntau)) # Initialize TC matrix

        # --- 2. Create Time and Lambda Grids ---
        gridtime = self.config.psperchannel * np.arange(-firstchannel, ndat + 1)
        # Python: arange(1, Ntau + 1) to keep with original MATLAB code (l0 = ll_tau + exp(const+1/incr))
        gridtau = self.tau
        gridlambda = 1.0 / gridtau

        # Create 2D Matrices -> change shape to vectors appropriately
        # MATLAB: lambdat = gridtime' * gridlambda;  (Size: Time x Ntau)
        # Python: gridtime[:, None] (Col) * gridlambda[None, :] (Row)
        lambdat = gridtime[:, None] * gridlambda[None, :]

        # MATLAB: lambda = ones(ndat+firstchannel+1,1) * gridlambda;
        # Python: Just broadcast gridlambda to the shape of time
        # We can effectively use the row vector gridlambda[None, :] for calculations
        lambda_mat = gridlambda[None, :]

        # MATLAB: t = gridtime' * ones(1,Ntau);
        # Python: Just broadcast gridtime to columns
        t_mat = gridtime[:, None]

        # --- 3. Convolution Calculation ---        
        # Loop over Resolution Function Components (Gaussians)
        # MATLAB: for m=1:max(size(FWHM))
        # Ensure FWHM is iterable (list or array)
        num_components = self.config.resolutionFunction.n_gauss
        self.FWHM = self.config.resolutionFunction.FWHM
        self.intensity = self.config.resolutionFunction.intensity
        self.shift = self.config.resolutionFunction.shift
        
        for m in range(num_components):
            # Handle scalar vs list attributes
            fwhm_val = self.FWHM[m]
            fwhm_int_val = self.intensity[m]
            t0shift_val = self.shift[m]

            # Shift -> use absolute units instead of psperchannels to avoid confusion
            shift_ps = t0shift_val 
            
            # Sigma calculation !sigma here includes a sqrt(2) factor! -> present in next calculations 
            sigma = fwhm_val / (2 * np.sqrt(np.log(2)))

            # Term 1: tdivlambda -> integral of the resolution function between 0 and t 
            # MATLAB: (erf((t-t0shift)/sigma))./(2*lambda);
            # Note: lambda_mat is 1/lifetime (decay rate). 
            tdivlambda = erf((t_mat - shift_ps) / sigma) / (2 * lambda_mat)

            # Term 2: Ydivlambda -> integral of the resolution function between 0 and t 
            # MATLAB: (exp(-lambdat + (t0shift*lambda) + (sigma^2/4*lambda.^2)) ...
            #          .* erfc(sigma/2*lambda - t/sigma + t0shift/sigma)) ./ (2*lambda);
            
            exponent = -lambdat + (shift_ps * lambda_mat) + ((sigma**2 / 4) * (lambda_mat**2))
            erfc_arg = (sigma / 2 * lambda_mat) - (t_mat / sigma) + (shift_ps / sigma)
            
            Ydivlambda = (np.exp(exponent) * erfc(erfc_arg)) / (2 * lambda_mat)

            # Update TC Matrix
            # MATLAB Indices: 1:ndat+firstchannel  vs  2:ndat+firstchannel+1
            # Python Indices: 0:ndat+firstchannel  vs  1:ndat+firstchannel+1
            
            cutoff = ndat + firstchannel
            
            term_Y = Ydivlambda[0:cutoff, :] - Ydivlambda[1:cutoff+1, :]
            term_t = tdivlambda[0:cutoff, :] - tdivlambda[1:cutoff+1, :]
            self.TC += fwhm_int_val * (term_Y - term_t) 

            # --- 5. Save Matrix (Native Python .npz) ---
            if self.config.saveTcmat:
                # Create a dictionary of variables to save
                save_dict = {
                    'ndat': ndat,
                    'Ntau': self.config.Ntau,
                    'fwhm': self.FWHM,
                    'psperchannel': self.config.psperchannel,
                    't0shift': self.shift,
                    'const': self.config.const,
                    'increment': self.config.increment,
                    'TC': self.TC
                }
                
                # Save to compressed .npz file
                # This replaces the .mat file with a native NumPy format
                np.savez_compressed(f"{self.config.nameTcMat}.npz", **save_dict)
                self._emit(f"Matrix saved to {self.config.nameTcMat}.npz")

        # Clean up large temp arrays if necessary (Python GC handles this usually)
        del tdivlambda, Ydivlambda, t_mat, lambdat, lambda_mat, gridlambda, gridtime
    
    def apply_source_correction(self):
        if self.config.sourceCorrection is not None:
            #TODO
            pass
    
    def first_iter(self):
        """
        Initializes the Maximum Entropy iteration procedure.
        Applies inverse linear filtering and performs Singular Value Decomposition (SVD).
        Refactored from m_iter.m.
        """
        
        # --- 1. Initialization Parameters ---
        self.tolsing = self.config.cutoff
        self.a = self.config.entweight_start
        
        # --- 2. Inverse Linear Filter ---
        # Increases stability by creating a good a-priori solution (F) 
        # instead of starting from a flat prior.
        
        P = np.eye(self.config.Ntau) / self.config.Ntau
        Cn = np.diag(self.D)
        Ci = (np.sum(self.D - self.bg)**2) * np.eye(self.config.Ntau)
        
        # Calculate filtered data f
        # Cs = TCC * Ci * P * TCC'
        Cs = self.TCC @ Ci @ P @ self.TCC.T
        
        # f = Ci * P * TCC' * inv(Cs + Cn) * (D - bg)
        inv_matrix = np.linalg.inv(Cs + Cn)
        f = Ci @ P @ self.TCC.T @ inv_matrix @ (self.D - self.bg)
        
        # Recalculate filtered D array
        Df = self.TCC @ f
        Df = np.round(Df + self.bg)
        self.Ds = Df[:self.NDs] # Note: overwrites the original Ds with filtered Ds
        
        # --- 3. A-priori Solution (F) Preparation ---
        # Fix negative values to 0
        f = np.maximum(f, 0)
        
        maxf = np.max(f)
        
        # Set a noise floor (replaces the MATLAB for-loop) 
        f[f < (maxf / self.noise_floor)] = maxf / self.noise_floor
        
        # Normalized kick-off solution
        self.F = f / np.sum(f)

        # --- 4. Singular Value Decomposition (SVD) ---
        # TCC = U_full * S_full * Vh_full
        U_full, S_full, Vh_full = np.linalg.svd(self.TCC, full_matrices=False)
        
        # Rank calculation based on tolerance
        self.s = np.linalg.matrix_rank(self.TCC, tol=self.tolsing)
        
        # Slice the singular space based on rank 's'
        self.S = np.diag(S_full[:self.s])
        
        # Standard Math: U is the Left Singular Matrix
        # (In legacy MATLAB, this was confusingly called 'Vb' and 'V')
        self.U = U_full[:, :self.s] 
        self.U_NDs = U_full[:self.NDs, :self.s] # Row-truncated version
        
        # Standard Math: Vh is the Right Singular Matrix (Transposed)
        # (In legacy MATLAB, this was confusingly called 'U' transposed)
        self.Vh = Vh_full[:self.s, :] 
        self.V = self.Vh.T # The non-transposed version if needed

        # --- 5. Iteration Constants ---
        self.nit = 0
        
        # Reference for calculation of entropy
        self.INIMAP = np.ones(self.config.Ntau) / self.config.Ntau
        
        # 2nd derivative of likelihood function
        safe_Ds = np.maximum(self.Ds, 1.0)
        DDL = np.diag(1.0 / safe_Ds)
        
        # M is constant as MOD=TC*F is linear
        self.M = self.S @ self.U_NDs.T @ DDL @ self.U_NDs @ self.S
        self.M = (self.M + self.M.T) / 2.0  # Force strict symmetry
        
        # Initialization of exponent vector
        self.NEWUU = np.ones(self.config.Ntau)
    
    def run_iteration(self):
        """
        Main iteration procedure for the maximization of Q.
        Calculates the lifetime intensity vector F and reconstructs MOD.
        Refactored from m_iter.m with standardized SVD naming convention.
        """
        
        # --- 1. Continuation Phase Setup ---
        # Update entropy weight if provided in subsequent calls
        if hasattr(self, 'entwght'):
            self.a = self.entwght

        # Initialize tracking arrays if they don't exist
        if not hasattr(self, 'chi2save'):
            self.chi2save = []
            self.convsave = []
            self.fsave = []

        # Ensure 'b' (step length restriction mu) exists.
        if not hasattr(self, 'b'):
            self.b = self.config.b  # Matches m_input.m default (b=0 → stays 0 through all iterations)

        # --- 2. The Iteration Loop ---
        while self.nit < self.config.enditer:
            self._check_cancel()
            self.nit += 1

            # Construct model with current F
            # Math: MOD = U * S * Vh * F
            # (Matches legacy MOD = Vb * S * U' * F)
            MOD = self.U @ self.S @ self.Vh @ self.F

            # Preliminary adjustments on the 1st iteration
            if self.nit == 1:
                # Adjust volumes: data / normalized model
                vol = np.sum(self.D - self.bg) / np.sum(MOD)
                self.F = vol * self.F
                self.INIMAP = vol * self.INIMAP
                
                # Math: UU = Vh \ (log(INIMAP .\ F))
                # Solve overdetermined system using Least Squares.
                # In legacy code this was U \ (...), but legacy U was the transposed right vector.
                # We must use self.V (which is self.Vh.T) to match the dimension (s x Ntau).
                target_log = np.log(self.F / self.INIMAP)
                self.UU, _, _, _ = np.linalg.lstsq(self.V, target_log, rcond=None)
                
                MOD = vol * MOD
                
                """
                # ==========================================
                # --- PASTE THE DEBUGGING BLOCK HERE ---
                # ==========================================
                import matplotlib.pyplot as plt
                
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
                
                ax1.semilogy(self.D, label='Simulated Data (D)', color='blue', alpha=0.7)
                ax1.semilogy(MOD + self.bg, label='Initial Model (MOD)', color='red', linestyle='--')
                ax1.set_title("Peak Alignment Check")
                ax1.legend()
                
                residuals = (self.D - (MOD + self.bg))
                ax2.plot(residuals, color='green')
                ax2.set_title("Initial Residuals")
                ax2.axhline(0, color='black', linestyle=':')
                
                plt.tight_layout()
                plt.show()
                # ==========================================
                # --- END DEBUGGING BLOCK ---
                # ==========================================
                """

            # Convert to whole numbers
            MOD = np.round(MOD + self.bg)
            MODs = MOD[:self.NDs]

            # --- 3. Eigendecompositions ---
            # Diagonalize K
            K = self.Vh @ np.diag(self.F) @ self.V

            # Safety check for mathematical explosions
            if np.isnan(K).any() or np.isinf(K).any():
                self._emit("Convergence problems! NaN or Inf encountered in K matrix.")
                self.warnflag = 1
                break

            # Correct slight asymmetries mathematically
            K = (K + K.T) / 2.0

            # Eigendecomposition of K (symmetric)
            DK_vals, P = np.linalg.eigh(K)
            
            # Correct slightly negative eigenvalues to zero and square root the rest
            DK_vals[DK_vals < 0] = 0
            DK = np.diag(np.sqrt(DK_vals))

            # Calculate J and diagonalize
            J = DK @ P.T @ self.M @ P @ DK
            J = (J + J.T) / 2.0  # Symmetrize J
            
            DJ_vals, R = np.linalg.eigh(J)
            
            # FIX 1: Clamp negative eigenvalue noise
            DJ_vals[DJ_vals < 0] = 0
            DJ = np.diag(DJ_vals)

            # Transformation matrix
            Yi = R.T @ DK @ P.T

            # --- 4. Maximizing Q (Gradient and Step Calculation) ---
            # Singular space gradient
            # Math: G = S * U_NDs' * (Ds .\ (MODs - Ds))
            # (Matches legacy G = S * V' * ...)
            safe_Ds_grad = np.maximum(self.Ds, 1.0)
            G = self.S @ self.U_NDs.T @ ((MODs - self.Ds) / safe_Ds_grad)

            # Calculate iterative correction matrix X
            lhs = (self.a + self.b) * np.eye(self.s) + DJ
            rhs = -self.a * (Yi @ self.UU) - (Yi @ G)
            X, _, _, _ = np.linalg.lstsq(lhs, rhs, rcond=None)

            xx = X.T @ X

            # Iterative correction on UU
            DELUU = (-self.a * self.UU - G - self.M @ Yi.T @ X) / (self.a + self.b)
            
            self.UUBUF = self.UU.copy()
            self.UU = self.UU + DELUU

            # Store and update exponent vector
            self.NEWUUBUF = getattr(self, 'NEWUU', np.ones(self.config.Ntau)).copy()
            # Math: NEWUU = V * UU
            # (Matches legacy NEWUU = U * UU)
            self.NEWUU = self.V @ self.UU

            # Reconstruct lifetime intensity vector F
            self.F = np.exp(self.NEWUU) * self.INIMAP
            self.fsave.append(np.sum(self.F))

            # --- 5. Step Length and Convergence Tracking ---
            # Adjust iteration step length b
            stepb = xx / np.sum(self.INIMAP)
            if self.b < self.a:
                self.b = self.b / stepb
            else:
                self.b = self.b * stepb

            # Calculate convergence metric
            UUG = -self.a * self.UU - G
            term1 = (K @ UUG).T @ UUG
            term2 = self.a * ((K @ self.UU).T @ self.UU)
            term3 = (K @ G).T @ G
            conv = 2 * (term1**2) / ((term2 + term3)**2)

            # Calculate Chi-Square
            if hasattr(self, 'sourcetime') and hasattr(self, 'sourcecorr'):
                chi2 = np.sum(((MOD - self.D)**2) / (MOD + self.sourcecorr)) / self.ND
            else:
                chi2 = np.sum(((MOD - self.D)**2) / MOD) / self.ND

            self.chi2save.append(chi2)
            self.convsave.append(conv)


            # --- 6. Early Stopping Criteria ---    
            if self.nit > 5 and chi2 < self.config.cutoff_chi2:
                # MATLAB checks the last two iterations: mean < cutoff AND std < 0.02
                if len(self.chi2save) >= 2:
                    recent_chi2 = self.chi2save[-2:] # Last two elements
                    # Use ddof=1 to match MATLAB's sample standard deviation
                    if np.mean(recent_chi2) < self.config.cutoff_chi2 and np.std(recent_chi2, ddof=1) < 0.02:
                        self.no_stop = 0 
                        break
        
        # Store final model for diagnostics / plotting
        self.MOD = MOD
    
    def calculate_residuals(self):
        """
        Prepares results to be visualized or saved, calculates entropy, 
        probabilities, and covariance errors.
        Refactored from legacy m_res.m.
        """
        # --- 1. Matrix K Setup and Diagnostics ---
        # Diagonalize K (Dimension s x s)
        K = self.Vh @ np.diag(self.F) @ self.V

        # Safety check for mathematical explosions. A non-finite K must NEVER
        # reach np.linalg.eigh below: LAPACK then prints
        # "On entry to DLASCLS parameter number 4 had an illegal value" and on
        # some builds spins in the eigensolver instead of returning — that is
        # the "run hangs, UI stuck" symptom. Bail out cleanly with zeroed
        # outputs so the job still finishes (warnflag drives the entropy-loop
        # rollback in iter_entropy).
        if not np.all(np.isfinite(K)):
            if self.warnflag == 0:
                self._emit('convergence problems! to deal with this you can :')
                self._emit('1) increase entweight_start or entweight_end so that you stop')
                self._emit('   iterations before reaching the problem point')
                self._emit('   (convergence is more difficult for smaller entweight)')
                self._emit('2) or else, increase cutoff, as long as this does')
                self._emit('   not affect the fit\n')
            self.warnflag = 1
            # Output zero arrays to prevent plotting scripts from crashing
            self.f2 = np.zeros(self.config.Ntau)
            self.f_max_ent = np.zeros(self.config.Ntau)
            return

        # Correct slight asymmetries mathematically
        K = (K + K.T) / 2.0

        # --- 2. Eigendecomposition of K ---
        # eigh is optimized for symmetric matrices and guarantees real outputs
        DK_vals, P = np.linalg.eigh(K)
        
        # Correct slightly negative eigenvalues to zero and calculate square roots
        DK_vals[DK_vals < 0] = 0
        DK = np.diag(np.sqrt(DK_vals))

        # --- 3. Matrix J Setup and Eigendecomposition ---
        J = DK @ P.T @ self.M @ P @ DK
        
        # Correct slight asymmetries mathematically
        J = (J + J.T) / 2.0
        
        DJ_vals, R = np.linalg.eigh(J)
        
        # FIX 1: Clamp negative eigenvalue noise
        DJ_vals[DJ_vals < 0] = 0
        DJ = np.diag(DJ_vals)

        # Transformation matrix Yi
        Yi = R.T @ DK @ P.T
        self.Yi = Yi # Stored in case external scripts need it

        # --- 4. Entropy and Probability Calculations ---
        # Store eigenvalues (Diagonal of Yi * M * Yi')
        L_mat = Yi @ self.M @ Yi.T
        L = np.diag(L_mat)
        self.L = L

        # Calculate Entropy (adding 1e-50 to avoid log(0) errors)
        ent = np.sum(self.F - self.INIMAP - self.F * np.log((self.F / self.INIMAP) + 1e-50))
        self.ent = ent

        # Shannon numbers
        self.ng1 = -2.0 * self.a * ent
        self.ng2 = np.sum(L / (self.a + L))

        # Posterior probabilities
        chi2 = self.chi2save[-1] if len(self.chi2save) > 0 else 0.0
        q = (self.a * ent) - (chi2 / 2.0)
        
        # FIX: Track log probabilities to avoid underflow
        self.log_pa = q + np.sum(0.5 * np.log(np.abs(self.a / (self.a + L))))
        self.log_pf = np.sum(0.5 * np.log(np.abs(self.a + L)))
        self.log_pfa = self.log_pa + self.log_pf
        
        # Keep original assignments if other functions rely on them, 
        # but they will no longer drive the f2 calculation.
        self.pa = np.exp(q) * np.prod(np.sqrt(self.a / (self.a + L)))
        self.proda = np.prod(np.sqrt(self.a / (self.a + L)))
        self.pf = np.prod(np.sqrt(self.a + L))
        self.expq = np.exp(q)
        self.pfa = self.pa * self.pf

        # --- 5. Covariance and Error Estimation ---
        # Calculate errors on the intensities if matrix is full rank
        if np.linalg.matrix_rank(Yi) > (self.s - 1):
            self.no_errors = 0
            Y_inv = np.linalg.pinv(Yi)
            
            COVa = (1.0 / self.a) * np.diag(self.F)
            
            # diag(L ./ (a*(a+L)))
            diag_L = np.diag(L / (self.a * (self.a + L)))
            
            # COVb = diag(F) * U * Y * diag_L * Y' * U' * diag(F)
            # (Again using self.V for MATLAB's U)
            COVb = np.diag(self.F) @ self.V @ Y_inv @ diag_L @ Y_inv.T @ self.Vh @ np.diag(self.F)
            
            self.COVARIANCE = COVa - COVb
            self.volF = np.sum(self.F)
        else:
            self.no_errors = 1
    
    def iter_entropy(self):
        """
        Varies the entropy weight (entwght) downwards and loops the iteration procedure.
        Calculates the probability metrics and an averaged lifetime distribution (f2).
        Refactored from legacy script.
        """
        
        # --- 2. Entropy Loop Initialization ---
        self.entwght = self.a
        
        self._emit('- varying entropy weight...')
        
        # Use lists to dynamically store loop results 
        asave = []
        log_pa_save = []
        log_pf_save = []
        log_pfa_save = []
        f2save = []

        # --- 3. Varying Entropy Weight Loop ---
        self.entropy_step_chi2 = []  # per-step chi2 for diagnostics
        while self.entwght > self.config.entweight_end:
            self._check_cancel()
            # Decrease entropy weight logarithmically
            self.entwght = (10.0 ** (-0.1)) * self.entwght

            # Surface entropy-loop progress so the GUI can update a bar.
            # entweight_start → entweight_end is a logarithmic ramp; the
            # current entwght position is a natural ~0..1 progress estimate.
            self._emit(f'  entwght={self.entwght:.3e}')

            # Run the core optimizations
            self.run_iteration()
            self.calculate_residuals()

            # Record chi2 at end of this entropy step
            self.entropy_step_chi2.append(self.chi2save[-1])

            # Abort loop if a warning was triggered
            if self.warnflag == 1:
                break

            # Store histories using the log values
            asave.append(self.entwght)
            log_pa_save.append(self.log_pa)
            log_pf_save.append(self.log_pf)
            log_pfa_save.append(self.log_pfa)
            f2save.append(self.F.copy())

        # --- 4. Rollback on Warning ---
        if self.warnflag == 1:
            sizedown = max(len(asave) - 3, 0)
            if sizedown > 0:
                asave = asave[:sizedown]
                log_pa_save = log_pa_save[:sizedown]
                log_pf_save = log_pf_save[:sizedown]
                log_pfa_save = log_pfa_save[:sizedown]
                f2save = f2save[:sizedown]
                self.F = f2save[-1]
            
            # Rollback chi2 and convergence tracking 
            # (nit represents total cumulative iterations, so we slice the tracking arrays)
            self.chi2save = self.chi2save[:-3]
            self.convsave = self.convsave[:-3]
            
            if len(self.chi2save) > 0:
                self.chi2 = self.chi2save[-1]
                self.conv = self.convsave[-1]
                
            # Reconstruct the model (MOD) using standard math variables defined in first_iter
            MOD = self.U @ self.S @ self.Vh @ self.F
            MOD = np.round(MOD + self.bg)
            MODs = MOD[:self.NDs]

        # --- 5. Final Normalization & Averaging ---
        if len(asave) > 0:
            # Convert to arrays
            log_pa_array = np.array(log_pa_save)
            log_pf_array = np.array(log_pf_save)
            log_pfa_array = np.array(log_pfa_save)
            
            # FIX: Stable Softmax using the Log-Sum-Exp trick
            pa2save = np.exp(log_pa_array - np.max(log_pa_array))
            pf2save = np.exp(log_pf_array - np.max(log_pf_array))
            pfa2save = np.exp(log_pfa_array - np.max(log_pfa_array))
            
            f2save_matrix = np.column_stack(f2save)
            
            # Normalize probabilities
            pa2saven = pa2save / np.sum(pa2save)
            pf2saven = pf2save / np.sum(pf2save)
            pfa2saven = pfa2save / np.sum(pfa2save)
            
            # Scale each F column by its normalized probability
            f2saven = f2save_matrix * pfa2saven
            self.f2 = np.sum(f2saven, axis=1)
            #assign to class attributes
            self.pa2saven = pa2saven
            self.pf2saven = pf2saven
            self.pfa2saven = pfa2saven

            # --- Extract Maximum Entropy Solution ---
            # Find the index of the highest joint posterior probability
            max_prob_idx = np.argmax(pfa2saven)
            # Save the raw F vector from that specific iteration
            self.f_max_ent = f2save[max_prob_idx]
        else:
            self._emit("Warning: Entropy loop finished with 0 valid iterations.")
            # Output zero arrays to prevent plotting scripts from crashing
            self.f2 = np.zeros(self.config.Ntau)
            self.f_max_ent = np.zeros(self.config.Ntau)
     
    def pySimulate(self, sim_params: PALSSimulation) -> np.ndarray:
        """
        Simulation of lifetime spectra based on Gaussian distributed exponential decays.
        Convolves the simulated lifetimes with an IRF and adds statistical noise.
        Refactored from m_simulate.m to use the PALSSimulation dataclass.
        """
        
        # --- 1. Load Parameters ---
        # Grid & Instrument parameters (from main configuration)
        stopdat = self.config.stop_data
        psperchannel = self.config.psperchannel
        
        # Use the first FWHM component for the IRF definition
        fwhm_1 = self.config.resolutionFunction.FWHM[0]
        
        # Simulation parameters (from the PALSSimulation dataclass)
        tau_mean_sim = sim_params.tau_mean_sim
        tau_stddev_sim = sim_params.tau_stddev_sim
        Int_mean_sim = sim_params.Int_mean_sim
        
        sim_smoothness = sim_params.sim_smoothness
        counts_in_spectrum = sim_params.counts_in_spectrum
        const_background = sim_params.const_background
        
        # --- 2. Initialize Time Grid ---
        # FWHM to Sigma conversion: FWHM = 2.3548 * sigma
        sigma_irf = (1.0 / 2.3548) * fwhm_1
        
        numberOfLifetimes = len(tau_mean_sim)
        
        Y = np.zeros(stopdat)
        
        # Rough estimate where to place t-zero ...
        # Creates a time axis shifted slightly to the left to capture the IRF leading edge
        x = np.arange(stopdat) * psperchannel - (25.0 * sigma_irf)
        
        # Pre-calculate boolean mask for valid exponential domain (x >= 0)
        x_valid = x >= 0
        
        # --- 3. Generate Lifetime Decays ---
        for n in range(numberOfLifetimes):
            y = np.zeros(stopdat)
            
            # Vectorized sampling of tau from a normal distribution
            taus = np.random.normal(loc=tau_mean_sim[n], scale=tau_stddev_sim[n], size=sim_smoothness)
            
            # Safety safeguard: prevent non-physical negative/zero lifetimes
            taus = np.maximum(taus, 1e-6)
            
            for tau in taus:
                # Mathematical Exponential PDF: (1/tau) * exp(-x/tau) for x >= 0
                pdf_exp = np.zeros(stopdat)
                pdf_exp[x_valid] = (1.0 / tau) * np.exp(-x[x_valid] / tau)
                
                y += pdf_exp
                
            # Normalize component and scale by its intensity
            y_sum = np.sum(y)
            if y_sum > 0:
                Y += (y / y_sum) * Int_mean_sim[n]
                
        # Normalize total theoretical spectrum
        Y_sum = np.sum(Y)
        if Y_sum > 0:
            Y = Y / Y_sum

        # --- 4. Instrument Response Function (IRF) ---
        # Gaussian distribution PDF for the IRF
        y_irf = (1.0 / (sigma_irf * np.sqrt(2 * np.pi))) * np.exp(-0.5 * (x / sigma_irf)**2)
        y_irf = y_irf / np.sum(y_irf)

        # --- 5. Convolution ---
        # Convolution theorem: ifft(fft(A) * fft(B))
        fft_Y = np.fft.fft(Y)
        fft_irf = np.fft.fft(y_irf)
        
        # Take the real part to discard tiny imaginary floating-point artifacts
        spectrum = np.real(np.fft.ifft(fft_Y * fft_irf))


        self.specMATLAB = spectrum.copy() # For debugging comparison with MATLAB output 

        # --- 6. Scaling and Background ---
        # Scale the spectrum area to total counts minus the background volume
        scale_factor = counts_in_spectrum - (stopdat * const_background)
        spectrum = scale_factor * (spectrum / np.sum(spectrum))
        
        # Add the constant background
        spectrum += const_background

        
        # --- 7. Statistical Noise ---
        # Approximate Poisson noise using a Normal distribution with mu=0, sigma=sqrt(counts)
        sigma_noise = np.sqrt(np.maximum(spectrum, 0)) # maximum(..., 0) prevents sqrt(negative)
        noise = np.random.normal(loc=0.0, scale=sigma_noise)
        spectrum += noise
        
        return spectrum
    
    def generate_tgrid(self, *args) -> np.ndarray:
        if self.use_legacy_tgrid:
            return self.generate_tgrid_legacy(*args)
        else:
            return self.generate_tgrid_start_stop(*args)
    
    @staticmethod
    def generate_tgrid_legacy(nend : int, const : float, increment : float, ll_tau : float) -> np.ndarray:
        tau = ll_tau + np.exp(const + np.arange(1, nend + 1) / increment)
        return tau
    
    @staticmethod
    def generate_tgrid_start_stop(n_tau : int, tau_start : float, tau_stop : float) -> np.ndarray:
        return np.geomspace(tau_start, tau_stop, n_tau)