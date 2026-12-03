# pyMELT

**pyMELT** is a Python reimplementation of **MELTail** — a Maximum Entropy Lifetime Analysis framework designed for **Positron Annihilation Lifetime Spectroscopy (PALS)** data. It extracts continuous lifetime distributions from PALS spectra via Maximum Entropy deconvolution.

## Features

* **Continuous Lifetime Distribution Extraction:** Computes entropy-averaged lifetime distributions without enforcing constrained discrete components.
* **Automated Batch Processing:** Supports Cartesian sweeps over parameter spaces with native result caching for later reuse and plotting.
* **Interactive Visualization:** Includes dedicated Jupyter Notebooks for post-processing, data visualization, and spectral simulation.
* **Graphical User Interface:** Features an experimental browser-based GUI for accessible data analysis.

---

## Installation

### Prerequisites
pyMELT requires **Python 3.10 or newer** (it is developed and tested with Python 3.13). It is best practice to manage dependencies via a virtual environment or `conda`.

```bash
conda create -n pyMELT python=3.13
conda activate pyMELT
```

### Install Dependencies
Clone the repository and install the required dependencies using the provided `requirements.txt` file:

```bash
git clone https://github.com/Riccardo-Biella/pyMELT.git
cd pyMELT
pip install -r requirements.txt
```

---

## Layout

```text
src/
  core/        # Algorithm: melt.py, data_classes.py, data_import.py, pyPALSSimulate.py, MELT_preparer.py
  batch/       # Batch runner, melt_batch.py and the example notebooks
  pymelt_gui/  # Browser-based GUI (Flask + Plotly)
Data/SimulatedSamples/  # Simulated example spectra
Plots_demo/             # Figures produced by the example analysis notebook
docs/                   # Architecture, algorithm and GUI documentation
tests/                  # Unit tests (no MATLAB required)
```

`AnalysisResults/` (cached `.npz` results + `manifest.json`) and `Plots/` are created on the first run.

---

## Usage

### 1. Running Batch Analysis
Execute a parametric sweep across multiple datasets. Configurations can be adjusted directly in the configuration block at the top of `melt_batch.py`. Run it from the repository root:

```bash
python src/batch/melt_batch.py
```

Out of the box it analyses the four simulated spectra in `Data/SimulatedSamples/` over a small `cutoff` × `binning` sweep (60 runs, cached in `AnalysisResults/`). It prints the number of combinations and waits 30 s for Enter (or Ctrl+C to abort) before starting.

Set `MAIN_DIR` to the folder containing the `.dat` files you want to analyze,
`TARGET_SAMPLES` to the samples to include (an empty list includes every file),
and `PARAMS_TO_STUDY` to the parameters to sweep.
The batch runner, analysis notebooks, and GUI read existing files directly,
including files in subfolders, without summing, renaming, or adding background.
Energy labels such as `_10.00keV` or `_10keV` select the resolution preset for either raw
or prepared filenames. In the GUI, a preset can also be assigned manually.

Preparation is an optional, separate step. To sum repeated raw runs into one
file per sample and energy, run:

```bash
python src/core/MELT_preparer.py "Data/Samples"
# Optionally add background after summing: const (+1/channel) or uniform (mean 1).
python src/core/MELT_preparer.py "Data/Samples" --add-bg const
```

The preparer searches recursively for `{run}_{sample}_{energy}[_suffix].dat`
files and writes `Data/Samples/batch_data/{sample}_{energy}.dat`. Existing
outputs are overwritten when explicitly rerun. To analyze those outputs, set
`MAIN_DIR` or select the GUI folder as `Data/Samples/batch_data`. Discovery of
the parent folder skips nested `batch_data` folders to avoid including both raw
runs and their prepared sums.

### 2. Launching the Graphical User Interface (GUI)
To launch the interactive GUI, ensure your environment is active, append the source directory to your Python path, and execute the module:

**Windows (PowerShell):**
```powershell
conda activate pyMELT
$env:PYTHONPATH = "src"
python -m pymelt_gui
```

**Linux / macOS:**
```bash
conda activate pyMELT
export PYTHONPATH="src"
python -m pymelt_gui
```

The GUI opens in your browser. Its **Browse** folder picker uses `tkinter`; on Linux, install it with your system package manager (e.g. `sudo apt install python3-tk`) if it is missing. See [docs/gui.md](docs/gui.md) for details.

### 3. Post-Processing & Simulation
Interactive workflows are provided via Jupyter Notebooks in `src/batch/`:
* **`simulate_spectra.ipynb`**: Simulates the four example spectra in `Data/SimulatedSamples/`. The seeds are fixed, so it reproduces the shipped files exactly; writing to disk is off until you set `SAVE_TO_DISK = True`.
* **`pyMELT_batch_analysis.ipynb`**: Runs a small 32-combination sweep on the simulated spectra and demonstrates every plotting helper. The first run takes a few minutes; results are cached in `AnalysisResults_demo/` and figures are saved to `Plots_demo/`.

### 4. Running the Tests
The unit tests use the standard library `unittest` and do not need MATLAB:

```bash
python -m unittest discover -s tests -v
```

---

## How it works

The core routine `pyMELT` (`src/core/melt.py`) extracts a continuous lifetime distribution from a PALS spectrum via Maximum Entropy deconvolution. Key outputs include:
* `.tau` — lifetime grid (ps)
* `.f2` — entropy-averaged lifetime distribution
* `.f_max_ent` — max-entropy solution

`BatchRunner` (`src/batch/batch_runner.py`) wraps `pyMELT` with caching capabilities:
* `runner.run(params)` — execute one combination
* `runner.save(params, result)` — persist as `{hash}.npz` + update `manifest.json`
* `runner.load(filter)` — query manifest, load matching results
* `runner.already_computed(params)` — $O(1)$ skip check

Results are returned as dictionaries containing the following keys: `params`, `tau`, `lt`, `lt_maxEnt`, `counts`, `bg`, `lt_taumeans`, `lt_intensities`, `lt_errors`, `lt_widths`.

More detail is in [docs/](docs/): [architecture](docs/architecture.md), [algorithm](docs/algorithm.md) and [GUI](docs/gui.md).

---

## Sweep Configuration

Sweep ranges, parameter scales, and resolution functions reside in `src/batch/batch_params.py`. Each range is `[min, max, n_points]`:

```python
Ntau    = [150, 250, 3]    # linear: 150, 200, 250
cutoff  = [1e-7, 1e-5, 3]  # log:    1e-7, 1e-6, 1e-5
binning = [7, 11, 5]       # linear: 7, 8, 9, 10, 11
```

Calling `create_combinations(['Ntau', 'binning'])` returns the Cartesian product of the specified parameter ranges.

---

## References & Citations

If you use this software in your research, please cite the foundational MELT papers alongside the previous version which led to this project:

### Foundational Methodology
1. **Initial Publication (MELT 1993):** A. Shukla, M. Peter, L. Hoffmann, *Analysis of positron lifetime spectra using quantified maximum entropy and a general linear filter*, Nucl. Instruments Methods Phys. Res. Sect. A Accel. Spectrometers, Detect. Assoc. Equip. 335 (1993) 310–317. doi:[10.1016/0168-9002(93)90286-Q](https://doi.org/10.1016/0168-9002(93)90286-Q).

2. **Latest Version Reference (MELT 4.0 1997):** A. Shukla, L. Hoffmann, A.A. Manuel, M. Peter, *Melt 4.0 a program for positron lifetime analysis*, Materials Science Forum 255–257 (1997) 233–237. doi:[10.4028/www.scientific.net/MSF.255-257.233](https://doi.org/10.4028/www.scientific.net/MSF.255-257.233).

### Software Citation
**pyMELT:** a DOI will be added with the first tagged release.

Old Matlab MELT:
**DOI:** [10.5281/zenodo.4657513](https://doi.org/10.5281/zenodo.4657513)

---

## Author(s)
This software has been developed by **Riccardo Biella** ![ORCID logo](https://info.orcid.org/wp-content/uploads/2019/11/orcid_16x16.png) [0009-0007-6575-1285](https://orcid.org/0009-0007-6575-1285)

---

## License

pyMELT is licensed under the [Apache License, Version 2.0](LICENSE).

The GUI vendors the following third-party components in `src/pymelt_gui/static/vendor/`, each under its own license:

### Alpine.js
License: MIT
Copyright (c) 2019-2025 Caleb Porzio and contributors
[Alpine license](LICENCES/alpine_license.txt)

### Tailwind CSS
License: MIT
Copyright (c) Tailwind Labs, Inc.
[Tailwind CSS license](LICENCES/tailwindCSS_license.txt)

### Plotly.js
License: MIT
Copyright (c) 2016-2024 Plotly Technologies Inc.
[Plotly.js license](LICENCES/plotly_license.txt)

### Socket.IO client
License: MIT
Copyright (c) 2014-2024 Guillermo Rauch
[Socket.IO license](LICENCES/socketio_license.txt)

Copyright notice:

Technische Universiteit Delft hereby disclaims all copyright interest in the program “pyMELT” (meaning the source code files licensed under **Apache License v2.0** as explained above). It is a python code to obtain continous lifetime distributions from Positron Annihilation Lifetime Spectroscopy data written by the Author(s).  
Henri Werij, Dean of Faculty of Aerospace Engineering, Technische Universiteit Delft.

&copy; 2026, R. Biella


---

## Would you like to contribute?

You are welcome to contribute! If you have any comments, feedback, or recommendations, feel free to reach out the author.

If you want to contribute directly, you are welcome to open an issue and fork this repository.
