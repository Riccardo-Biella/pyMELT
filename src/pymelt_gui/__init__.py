"""pyMELT GUI - Flask + web frontend for the pyMELT MaxEnt PALS analyser."""

import sys
from pathlib import Path

__version__ = "0.0.1"

# The algorithm code lives in src/core/ and src/batch/, neither of which has
# an __init__.py (they're imported as flat modules by the existing notebooks).
# Inject their directories into sys.path so the GUI can import the algorithm
# and read-only data discovery without forcing a restructure that would
# break the notebook workflow.
_SRC = Path(__file__).resolve().parent.parent
for _sub in ("core", "batch"):
    _p = str(_SRC / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)
