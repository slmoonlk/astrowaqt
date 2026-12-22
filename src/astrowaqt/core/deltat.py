"""Where the current ΔT (TT − UT1) value comes from, and how it was obtained.

The timescale (see :mod:`timescale`) is built from ``data/finals2000A.all`` when that file is present and current,
otherwise from the table bundled with Skyfield. ΔT then comes from three pieces:

* the daily IERS table (UT1 − UTC). The local finals2000A.all marks every row as measured (``I``) or
  predicted (``P``), so the boundary is exact; the bundled table has no flags, so there the last year is
  treated as prediction;
* before that table: the spline fit to historical eclipse and occultation timings, 720 BC – AD 2015,
  of Morrison, Stephenson, Hohenkerk & Zawilski (2021), joined smoothly to the table;
* after that table: a curve that continues the table's last-year trend and blends, over several centuries,
  into the long-term parabola of Stephenson, Morrison & Hohenkerk (2016).

All ranges are read from the data actually loaded, never hard-coded.
"""
from __future__ import annotations

from dataclasses import dataclass

import skyfield

from . import timescale as T
from .timescale import ts

PREDICTION_DAYS = 365.0      # bundled table only: IERS predictions extend roughly one year past the last measurement


def _measured_end_from_flags(path) -> float | None:
    """TT of the last row whose UT1 − UTC is flagged 'I' (IERS measured) in finals2000A.all."""
    last_mjd = None
    with open(path, encoding="ascii", errors="replace") as f:
        for line in f:
            if len(line) > 68 and line[57] == "I" and line[58:68].strip():
                try:
                    last_mjd = float(line[7:15])
                except ValueError:
                    continue
    if last_mjd is None:
        return None
    return float(ts.utc(1858, 11, 17.0 + last_mjd).tt)


def refresh() -> None:
    """(Re)compute the bands from the Earth-rotation data currently loaded in `ts`."""
    global TABLE_START_TT, TABLE_END_TT, MEASURED_END_TT, MEASURED_EXACT
    table_tt = ts.delta_t_function.table_tt
    TABLE_START_TT, TABLE_END_TT = float(table_tt[0]), float(table_tt[-1])
    MEASURED_END_TT, MEASURED_EXACT = TABLE_END_TT - PREDICTION_DAYS, False
    if T.TIMESCALE_SOURCE == "file":
        m = _measured_end_from_flags(T.FINALS_FILE)
        if m is not None:
            MEASURED_END_TT, MEASURED_EXACT = min(m, TABLE_END_TT), True


def ymd(tt: float) -> str:
    """TT Julian Date -> "YYYY-MM-DD" (for the messages below)."""
    y, m, d = ts.tt_jd(tt).utc[:3]
    return f"{int(y):04d}-{int(m):02d}-{int(d):02d}"


def data_origin() -> str:
    """Where the loaded Earth-rotation table came from, in words."""
    if T.TIMESCALE_SOURCE == "file":
        return "finals2000A.all in the data folder"
    return f"the IERS table bundled with Skyfield {skyfield.__version__}"


@dataclass(frozen=True)
class DeltaTSource:
    """How ΔT at a given instant was obtained: a short word and a longer explanation."""
    kind: str        # "observed" | "predicted" | "model" | "extrapolated"
    label: str       # short word, e.g. "observed"
    detail: str      # one or two sentences of explanation


def delta_t_source(t) -> DeltaTSource:
    """Classify the ΔT used at `t`: measured, IERS prediction, historical model, or long-term extrapolation."""
    tt = float(t.tt)
    if TABLE_START_TT <= tt <= MEASURED_END_TT:
        return DeltaTSource(
            "observed", "observed",
            f"Measured Earth-rotation data: IERS UT1 − UTC from {data_origin()} "
            f"(measured {ymd(TABLE_START_TT)} to {ymd(MEASURED_END_TT)}).")
    if MEASURED_END_TT < tt <= TABLE_END_TT:
        if MEASURED_EXACT:
            note = f"rows flagged P in finals2000A.all, {ymd(MEASURED_END_TT)} to {ymd(TABLE_END_TT)}."
        else:
            note = (f"about the last year of the bundled table (to {ymd(TABLE_END_TT)}); the bundled file does not "
                    "mark measured and predicted rows, so this band is approximate.")
        return DeltaTSource("predicted", "predicted", f"IERS short-term prediction: {note}")
    if tt < TABLE_START_TT:
        return DeltaTSource(
            "model", "model",
            "Historical model: spline fit to ancient and medieval eclipse and lunar-occultation timings, "
            "720 BC – AD 2015 (Morrison, Stephenson, Hohenkerk & Zawilski 2021). "
            "The uncertainty grows the further back the date.")
    return DeltaTSource(
        "extrapolated", "extrapolated",
        f"After {ymd(TABLE_END_TT)}: extrapolation that continues the last year's trend and blends into the "
        "long-term parabola of Stephenson, Morrison & Hohenkerk (2016). Earth's rotation cannot be predicted "
        "precisely, so expect a growing uncertainty.")


def status_text() -> str:
    """One line of text: which Earth-rotation data is in use and how far it reaches."""
    if T.TIMESCALE_SOURCE == "file":
        return f"In use: measured to {ymd(MEASURED_END_TT)}, predicted to {ymd(TABLE_END_TT)}."
    why = f" ({T.TIMESCALE_REASON})" if T.TIMESCALE_REASON else ""
    return f"Using Skyfield's bundled data{why}: to {ymd(TABLE_END_TT)}."


refresh()
