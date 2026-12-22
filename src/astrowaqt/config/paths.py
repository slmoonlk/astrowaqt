"""File locations: the data files the calculations read.

`DATA_DIR` holds the JPL ephemeris (`de442s.bsp`, and `de441_part-1.bsp` for dates before 1850), the IERS
Earth-orientation file (`finals2000A.all`) and the World Magnetic Model coefficients (`WMM.COF`). By default it is the
project's own `data/` folder; set the environment variable `ASTROWAQT_DATA` to use another folder.
"""
from __future__ import annotations

import os
from pathlib import Path

# src/astrowaqt/config/paths.py -> the project root is three levels above the package
PROJECT_ROOT = Path(__file__).resolve().parents[3]
ASSETS_DIR = PROJECT_ROOT / "assets"
DATA_DIR = Path(os.environ.get("ASTROWAQT_DATA") or PROJECT_ROOT / "data")
UMM_AL_QURA_FILE = ASSETS_DIR / "umm_al_qura" / "months.json"   # the official table, 1343-1500 AH (hijridate, MIT)
