"""Display formatting: dates, times, angles, distances."""
from __future__ import annotations

from .timescale import MONTHS, WEEKDAYS, CivilDate, weekday

DATE_FORMATS = (                     # mmm = month name (Nov), mm = month number, ddd = weekday (TUE)
    "yyyy-mmm-dd (ddd)",
    "yyyy-mm-dd (ddd)",
    "dd-mm-yyyy (ddd)",
    "dd-mmm-yyyy (ddd)",
)
# Formats offered before; a saved one is read as the closest current format.
LEGACY_DATE_FORMATS = {"yyyy-mm-dd": "yyyy-mm-dd (ddd)", "dd/mm/yyyy": "dd-mm-yyyy (ddd)",
                       "mm/dd/yyyy": "yyyy-mm-dd (ddd)", "dd MMM yyyy (ddd)": "dd-mmm-yyyy (ddd)"}


def date_format(fmt: str) -> str:
    """A saved format, as one of DATE_FORMATS (unknown or old ones map to the closest, else the default)."""
    return fmt if fmt in DATE_FORMATS else LEGACY_DATE_FORMATS.get(fmt, DATE_FORMATS[0])


def fmt_date(y: int, m: int, d: int, fmt: str = DATE_FORMATS[0], wd_index: int | None = None) -> str:
    """`wd_index` (0 = Monday) overrides the weekday: needed for a proleptic Gregorian date before 1582-10-15,
    which `weekday()` would read as a Julian-calendar date."""
    wd = WEEKDAYS[weekday(y, m, d) if wd_index is None else wd_index]
    # Expand names first: weekday/month text contains no lowercase "dd"/"mm" runs.
    out = fmt.replace("ddd", wd).replace("mmm", MONTHS[m - 1].title()).replace("MMM", MONTHS[m - 1].title())
    return out.replace("yyyy", f"{y:04d}").replace("mm", f"{m:02d}").replace("dd", f"{d:02d}")


def fmt_time(h: int, mi: int, s: float, h24: bool = True, seconds: bool = True) -> str:
    """Clock text, "13:05:09" or "01:05:09 PM"; the seconds are truncated, not rounded (as clocks do)."""
    sec = int(s)
    if h24:
        return f"{h:02d}:{mi:02d}:{sec:02d}" if seconds else f"{h:02d}:{mi:02d}"
    suffix = "AM" if h < 12 else "PM"
    h12 = h % 12 or 12
    core = f"{h12:02d}:{mi:02d}:{sec:02d}" if seconds else f"{h12:02d}:{mi:02d}"
    return f"{core} {suffix}"


def fmt_civil_time(c: CivilDate, h24: bool = True, seconds: bool = True) -> str:
    """`fmt_time` for a CivilDate."""
    return fmt_time(c.hour, c.minute, c.second, h24, seconds)


def fmt_angle(deg: float | None, dms: bool = False, decimals: int = 2, signed: bool = False,
              pad: int = 0, sec_decimals: int = 1) -> str:
    """Angle text: decimal degrees ("12.35°") or DMS ("12°21′00.0″", or "12°21′00″" with `sec_decimals` 0);
    "—" for None.

    `signed` always shows the sign; `pad` zero-pads the integer degrees to that many digits (decimal only), so
    columns of azimuths line up. DMS carries 60″ into the next minute and 60′ into the next degree.
    """
    if deg is None:
        return "—"
    if not dms:
        s = f"{deg:+.{decimals}f}" if signed else f"{deg:.{decimals}f}"
        if pad:
            neg = s.startswith(("-", "+"))
            sign, body = (s[0], s[1:]) if neg else ("", s)
            whole, dot, frac = body.partition(".")
            s = sign + whole.rjust(pad, "0") + dot + frac   # pad = integer-digit width
        return s + "°"
    sign = "-" if deg < 0 else ("+" if signed else "")
    a = abs(deg)
    d = int(a)
    mm = int((a - d) * 60)
    ss = (a - d - mm / 60) * 3600
    if round(ss, sec_decimals) >= 60:
        ss, mm = 0.0, mm + 1
    if mm >= 60:
        mm, d = 0, d + 1
    width = 2 + (sec_decimals + 1 if sec_decimals else 0)       # "05.3" or "05": two digits before the point
    return f"{sign}{d}°{mm:02d}′{ss:0{width}.{sec_decimals}f}″"


def fmt_utc_offset(hours: float) -> str:
    """"UTC+05:30" (rounded to the minute; LMT offsets with seconds are formatted elsewhere)."""
    sign = "+" if hours >= 0 else "-"
    total = round(abs(hours) * 60)
    return f"UTC{sign}{total // 60:02d}:{total % 60:02d}"


def fmt_km(v: float, decimals: int = 2) -> str:
    """"1,234.56 km"."""
    return f"{v:,.{decimals}f} km"


# Decimals of a place's latitude and longitude in decimal degrees: 1e-6 degree is about 0.1 m. The Locations editor
# saves what its fields show, so this is also the precision a place is saved with.
PLACE_DECIMALS = 6

COMPASS_POINTS = ("N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW")


def compass_point(az: float) -> str:
    """The nearest of the 16 compass points for an azimuth in degrees (0 = north, 90 = east): 153.96 -> "SSE"."""
    return COMPASS_POINTS[int((az % 360) / 22.5 + 0.5) % 16]


def fmt_hours_minutes(days: float | None) -> str:
    """A duration in days as "11 h 48 m" (rounded to the minute); "—" for None."""
    if days is None:
        return "—"
    h, m = divmod(int(round(days * 1440)), 60)
    return f"{h} h {m:02d} m"


def fmt_days_hours(days: float) -> str:
    """A duration in days as "15 d 18 h" (rounded to the hour), or under a day as "18 h 05 m" (to the minute), so
    the hours just after a new moon (or just before the next) are shown in finer steps."""
    if round(days * 1440) < 1440:
        return fmt_hours_minutes(days)
    d, h = divmod(int(round(days * 24)), 24)
    return f"{d} d {h} h"


def fmt_duration_dhm(days: float) -> str:
    """A duration in days as "12d 05h 07m" (rounded to the minute), e.g. the Moon's age."""
    total = int(round(days * 1440))
    d, rem = divmod(total, 1440)
    h, m = divmod(rem, 60)
    return f"{d}d {h:02d}h {m:02d}m"


def parse_date(text: str, fmt: str = DATE_FORMATS[0]):
    """Parse a typed date using the user's format order. Returns (y, m, d) or None.

    ISO order (year first, 3+ digits) is always accepted. Month may be a number or a 3-letter name.
    """
    import re
    body = text.split("(")[0].strip()
    toks = re.findall(r"[A-Za-z]+|\d+", body)
    if len(toks) != 3:
        return None
    fmt = fmt.replace("mmm", "MMM")                         # month name, in either spelling
    order = sorted(((fmt.find(k), k) for k in ("yyyy", "MMM", "mm", "dd") if fmt.find(k) >= 0))
    order = [k for _, k in order if k != "mm" or "MMM" not in fmt]
    if toks[0].isdigit() and len(toks[0]) >= 3:
        order = ["yyyy", "mm", "dd"]
    if len(order) != 3:
        return None
    vals = dict(zip(order, toks))
    try:
        y, d = int(vals["yyyy"]), int(vals["dd"])
        mtok = vals.get("mm") or vals.get("MMM")
        m = int(mtok) if mtok.isdigit() else [x.lower() for x in MONTHS].index(mtok[:3].lower()) + 1
    except (ValueError, KeyError):
        return None
    from .timescale import to_civil, utc_time
    try:
        n = to_civil(utc_time(CivilDate(y, m, d, 12), 0), 0)
    except Exception:
        return None
    return (y, m, d) if (n.year, n.month, n.day) == (y, m, d) else None


# ------------------------------------------------------------------------------- coordinate input
import re as _re

_HEMI = {"lat": {"N": 1, "S": -1}, "lon": {"E": 1, "W": -1}}
_LIMIT = {"lat": 90.0, "lon": 180.0}
_UNIT_MARKS = str.maketrans({"°": " ", "º": " ", "˚": " ", "'": " ", "′": " ", "’": " ", "‘": " ", "`": " ",
                             '"': " ", "″": " ", "”": " ", "“": " ", ":": " "})


def parse_angle(text: str, kind: str = "lat") -> float:
    """Latitude (`kind="lat"`) or longitude (`"lon"`) from decimal degrees or degrees-minutes-seconds.

    Accepted, with an optional hemisphere letter before or after (N/S for latitude, E/W for longitude; S and W
    are negative) or a leading sign:
      6.9333   -6.9333   6.9333° N   S 6.9333
      6°55'59.9"N   6° 55′ 59.9″ N   6 55 59.9 N   6:55:59.9   6d55m59.9s
      6°55.998' N   (degrees and decimal minutes)
    Raises ValueError for anything else, minutes / seconds of 60 or more, or a value out of range.
    """
    s = (text or "").strip().upper().replace(",", ".")
    if not s:
        raise ValueError("empty")
    # unit letters 6d55m59.9s -> 6°55′59.9″ first, so the seconds "s" is not read as South
    s = _re.sub(r"(\d)\s*D(?=\s*\d)", r"\1°", s)
    s = _re.sub(r"(\d)\s*M(?=\s*(\d|[NSEW]?\s*$))", r"\1′", s)
    s = _re.sub(r"(′\s*\d+(?:\.\d+)?)\s*S", r"\1″", s)
    sign = 1
    letters = _HEMI[kind]
    other = _HEMI["lon" if kind == "lat" else "lat"]
    if s[0] in letters:
        sign, s = letters[s[0]], s[1:]
    elif s[-1] in letters:
        sign, s = letters[s[-1]], s[:-1]
    elif s[0] in other or s[-1] in other:
        raise ValueError(f"{'N/S' if kind == 'lat' else 'E/W'} expected")
    s = s.strip()
    if s[:1] in "+-":
        if s[0] == "-":
            sign = -sign
        s = s[1:]
    parts = s.lower().translate(_UNIT_MARKS).split()
    if not 1 <= len(parts) <= 3 or not all(_re.fullmatch(r"\d+(\.\d+)?|\.\d+", p) for p in parts):
        raise ValueError(f"not an angle: {text!r}")
    nums = [float(p) for p in parts]
    if any("." in p for p in parts[:-1]):
        raise ValueError("only the last part may have decimals")
    if any(v >= 60 for v in nums[1:]):
        raise ValueError("minutes and seconds must be below 60")
    deg = nums[0] + (nums[1] / 60 if len(nums) > 1 else 0) + (nums[2] / 3600 if len(nums) > 2 else 0)
    if deg > _LIMIT[kind]:
        raise ValueError(f"out of range: ±{_LIMIT[kind]:g}")
    return sign * deg


def parse_coords(text: str) -> tuple[float, float]:
    """"lat, lon" in decimal degrees or DMS, e.g. `6.9333, 79.8667`, `6.9333 79.8667`,
    `6°55'59.9"N 79°52'00"E`, `6 55 59.9 N, 79 52 0 E`. Raises ValueError."""
    s = (text or "").strip()
    if ";" in s:
        halves = s.split(";")
    elif s.count(",") == 1:
        halves = s.split(",")
    else:
        m = _re.match(r"^\s*(.*?[NS])\s*,?\s*(.+)$", s, _re.I)      # latitude ends at its N / S letter
        if m:
            halves = [m[1], m[2]]
        else:
            halves = s.split()                                       # plain "lat lon" decimals
            if len(halves) != 2:
                raise ValueError("expected latitude and longitude")
    if len(halves) != 2:
        raise ValueError("expected latitude and longitude")
    return parse_angle(halves[0], "lat"), parse_angle(halves[1], "lon")


def fmt_lat(v: float, dms: bool) -> str:
    """A latitude for the editor and the table: DMS with N / S, or decimal degrees to PLACE_DECIMALS (signed)."""
    return f"{fmt_angle(abs(v), True)}{'N' if v >= 0 else 'S'}" if dms else f"{v:.{PLACE_DECIMALS}f}"


def fmt_lon(v: float, dms: bool) -> str:
    """A longitude for the editor and the table: DMS with E / W, or decimal degrees to PLACE_DECIMALS (signed)."""
    return f"{fmt_angle(abs(v), True)}{'E' if v >= 0 else 'W'}" if dms else f"{v:.{PLACE_DECIMALS}f}"
