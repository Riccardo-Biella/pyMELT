"""Runtime paths for pyMELT GUI.

Per GUI_plan.md §1: caches and uploads live next to the repo in
AnalysisResults/ and Data/. No ~/.pymelt directory.
"""

from pathlib import Path

# Repo root: src/pymelt_gui/config.py -> ../../.. = repo root
REPO_ROOT = Path(__file__).resolve().parent.parent.parent

DATA_ROOT = REPO_ROOT / "Data"
CACHE_ROOT = REPO_ROOT / "AnalysisResults"
PLOT_ROOT = REPO_ROOT / "Plots"

# GUI-private sidecars live under <cache_root>/.pymelt_gui/ per §10.
GUI_PRIVATE_DIR_NAME = ".pymelt_gui"
