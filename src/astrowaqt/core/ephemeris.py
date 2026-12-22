"""Ephemeris routing by date: the app reads two JPL files and no others.

- DE442s (de442s.bsp, 1849-12-25 … 2150-01-21): every date from its start on;
- DE441 part 1 (de441_part-1.bsp, 13201 BCE … 1969): the dates before, and the first `EDGE_DAYS` of DE442s.

A file is recognised by what it holds, not by its name: the JPL integration its segments name ("DE-0442LE-0442") and
its span, read from the segment table (jplephem). A renamed copy is used; DE442 in full, DE441 part 2, DE440 and the
like are left alone (`EphemerisManager.ignored`), so every install computes the same numbers. Nothing after
2150-01-21 is served (`END_CAP_JD`, the end of DE442s). A missing file raises :class:`EphemerisMissing`, which says
what to download.

The two files need not share a folder: either may be named by path (`modern`, `historical`); a file named so is
used in place of the folder's, and the folder serves whichever has no path of its own.

Kernels are opened lazily and kept open (one :class:`SpiceKernel` per file), so asking for the bodies of a date costs a
dictionary lookup after the first call.
"""
from __future__ import annotations

import math
import re
import threading
from dataclasses import dataclass
from pathlib import Path

from jplephem.spk import SPK
from skyfield.jpllib import SpiceKernel

DE441_PART1 = "de441_part-1.bsp"
DE441_URL = "https://ssd.jpl.nasa.gov/ftp/eph/planets/bsp/de441_part-1.bsp"
DE441_SIZE_TEXT = "about 1.65 GB"
SHORT_FILE = "de442s.bsp"
SHORT_URL = "https://ssd.jpl.nasa.gov/ftp/eph/planets/bsp/de442s.bsp"
SHORT_SIZE_TEXT = "about 31 MB"
NAMES = {"modern": "DE442s", "historical": "DE441 part 1"}
FILES = {"modern": SHORT_FILE, "historical": DE441_PART1}
# What each accepted file holds: the integration its segments name and its span (TDB Julian Dates), as JPL ships them.
# Only these two: every bug of the ephemeris choice came from accepting more (DE441 part 1 winning by name order up to
# its end in 1969, DE422 serving early dates, DE442 opening years nobody else had).
SPECS = {"modern": ("DE-0442LE-0442", 2396752.5, 2506352.5),
         "historical": ("DE-0441LE-0441", -3100015.5, 2440432.5)}
SPAN_TOLERANCE = 2.0        # days: a file whose span differs more is another cut of the integration
# The last instant served, the end of DE442s (2150-01-21): later dates would rest on a guessed Earth rotation (ΔT,
# uncertain by an hour or more within a few centuries) that local times and crescent verdicts depend on.
END_CAP_JD = SPECS["modern"][2]
J2000_TDB = 2451545.0
EDGE_DAYS = 35.0            # near the start of the short file, prefer the historical file (look-back window)


@dataclass(frozen=True)
class MissingInfo:
    """What the user has to download (carried by `EphemerisMissing`)."""
    filename: str
    url: str
    size_text: str
    folder: Path
    path: Path | None = None        # the file named for it, when there is one (it could not be used)


class EphemerisError(Exception):
    """Base class: the date cannot be served by the installed ephemeris files."""


class EphemerisMissing(EphemerisError):
    """The file that covers the date is not installed; `info` says which one and where to get it."""

    def __init__(self, info: MissingInfo):
        super().__init__(f"{info.path} cannot be used" if info.path else f"{info.filename} not found in {info.folder}")
        self.info = info


class OutOfRange(EphemerisError):
    """The date is outside every supported file; `limit_jd` is the nearest edge (TDB Julian Date)."""

    def __init__(self, msg: str, limit_jd: float):
        super().__init__(msg)
        self.limit_jd = limit_jd


@dataclass(frozen=True)
class Coverage:
    """Time span of one ``.bsp`` file, as TDB Julian Dates (inclusive), and the integration its segments name."""
    path: Path
    start_jd: float   # TDB
    end_jd: float
    source: str = ""  # e.g. "DE-0442LE-0442"; several, comma-separated, for a file mixing integrations

    def contains(self, tdb: float) -> bool:
        return self.start_jd <= tdb <= self.end_jd


def read_coverage(path: Path) -> Coverage:
    """Read a kernel's span and source from its segment table: the union of all segments (cheap, no data is
    loaded). Raises whatever jplephem raises for a file that is not an SPK kernel."""
    kernel = SPK.open(str(path))
    try:
        starts = [s.start_jd for s in kernel.segments]
        ends = [s.end_jd for s in kernel.segments]
        sources = {s.source.decode("ascii", "replace") if isinstance(s.source, bytes) else str(s.source)
                   for s in kernel.segments}
    finally:
        kernel.close()
    return Coverage(Path(path), min(starts), max(ends), ",".join(sorted(sources)))


def kind_of(cov: Coverage) -> str | None:
    """"modern" for DE442s, "historical" for DE441 part 1 (by integration and span, whatever the file's name), None
    for any other file."""
    for kind, (source, start, end) in SPECS.items():
        if cov.source == source and abs(cov.start_jd - start) <= SPAN_TOLERANCE \
                and abs(cov.end_jd - end) <= SPAN_TOLERANCE:
            return kind
    return None


def _year(tdb_jd: float) -> int:
    """The (astronomical) year of a TDB Julian Date, near enough for a message (a day either side of New Year)."""
    return math.floor(2000 + (tdb_jd - 2451544.5) / 365.2425)


def describe(cov: Coverage) -> str:
    """What a file holds, in words: "DE442, 1549 to 2650" (the integration from its segments, the years it spans)."""
    m = re.fullmatch(r"DE-0*(\d+)LE-0*\d+", cov.source)
    name = f"DE{m.group(1)}" if m else (cov.source or "unknown")
    return f"{name}, {_year(cov.start_jd)} to {_year(cov.end_jd)}"


def kernel_name(path: Path) -> str:
    """A kernel file's ephemeris name: "de442s.bsp" -> "DE442s", "de441_part-1.bsp" -> "DE441 part 1"; another
    file keeps its own name (without ".bsp")."""
    m = re.fullmatch(r"de(\d+)([a-z]?)(.*)", Path(path).stem, re.IGNORECASE)
    if m is None:
        return Path(path).stem
    rest = m.group(3).replace("_", " ").replace("-", " ").strip()
    return f"DE{m.group(1)}{m.group(2).lower()}" + (f" {rest}" if rest else "")


class EphemerisManager:
    """Chooses, opens and caches the JPL kernel that covers a given instant: DE442s or DE441 part 1."""

    def __init__(self, folder: Path, modern: Path | None = None, historical: Path | None = None):
        """See `set_folder`."""
        self._kernels: dict[Path, SpiceKernel] = {}
        self._open_lock = threading.Lock()
        self.set_folder(folder, modern, historical)

    def set_folder(self, folder: Path, modern: Path | None = None, historical: Path | None = None) -> None:
        """Scan `folder` for DE442s and DE441 part 1 among its ``*.bsp`` files and forget the open kernels. The other
        files are listed in `ignored` (as is a second copy of either; the one under JPL's file name wins).

        `modern` and `historical` name the two files where they are kept apart from the folder, under any name. A
        named file that cannot be used (missing: a drive not plugged in; not a kernel; another ephemeris) gives way to
        the folder's, and `problems` says why ({"modern" or "historical": reason}).
        """
        self.folder = Path(folder)
        self.modern = Path(modern) if modern else None
        self.historical = Path(historical) if historical else None
        self._kernels.clear()
        self.problems: dict[str, str] = {}
        self.ignored: list[Path] = []
        self._rejected: set[Path] = set()                # files read and found to be something else: not read again
        found: dict[str, Coverage | None] = {"modern": None, "historical": None}
        if self.folder.is_dir():
            for p in sorted(self.folder.glob("*.bsp")):
                try:
                    cov = read_coverage(p)
                except Exception:  # noqa: BLE001 - not a valid SPK file
                    self.ignored.append(p)
                    continue
                kind = kind_of(cov)
                if kind is None:
                    self.ignored.append(p)
                elif found[kind] is None or p.name.lower() == FILES[kind]:
                    if found[kind] is not None:
                        self.ignored.append(found[kind].path)
                    found[kind] = cov
                else:
                    self.ignored.append(p)
        for role, path in (("modern", self.modern), ("historical", self.historical)):
            if path is not None:
                cov = self._read_named(role, path)
                if cov is not None:
                    found[role] = cov
        # The short file is looked up on every call of `coverage_for` (on every call): resolved once here.
        self._short_cov = found["modern"]
        self._hist_cov = found["historical"]
        self.ignored.sort(key=lambda p: p.name.lower())
        self._rejected.update(self.ignored)

    def _read_named(self, role: str, path: Path) -> Coverage | None:
        """The coverage of the file named for `role`, or None with the reason in `problems[role]`."""
        if not path.is_file():
            self.problems[role] = "not found"
            return None
        try:
            cov = read_coverage(path)
        except Exception:  # noqa: BLE001 - any failure to read the segment table: not a JPL ephemeris
            self.problems[role] = "not a JPL ephemeris file"
            return None
        if kind_of(cov) != role:
            self.problems[role] = f"not {NAMES[role]} but {describe(cov)}"
            self._rejected.add(path)
            return None
        return cov

    @property
    def coverages(self) -> list[Coverage]:
        """The files in use: DE442s and DE441 part 1, those installed."""
        return [c for c in (self._short_cov, self._hist_cov) if c is not None]

    @property
    def source(self) -> str:
        """Where the files come from, for cache keys: the folder and the files named by path."""
        return "|".join(str(p) if p else "" for p in (self.folder, self.modern, self.historical))

    # ------------------------------------------------------------------
    def _short(self) -> Coverage | None:
        """DE442s, or None when it is not installed."""
        return self._short_cov

    @property
    def supported_end_jd(self) -> float:
        """Last TDB JD that can be served: the end of DE442s (J2000 when it is missing)."""
        short = self._short()
        return min(short.end_jd, END_CAP_JD) if short else J2000_TDB

    @property
    def short_start_jd(self) -> float:
        """First TDB JD of DE442s (J2000 as a placeholder when it is missing)."""
        short = self._short()
        return short.start_jd if short else J2000_TDB

    def modern_coverage(self) -> Coverage | None:
        """DE442s as used (named by path, or the folder's), or None when there is none."""
        return self._short_cov

    def historical_coverage(self) -> Coverage | None:
        """DE441 part 1 as used (named by path, or the folder's), or None when there is none."""
        return self._hist_coverage()

    def _hist_coverage(self) -> Coverage | None:
        """DE441 part 1, or None when it is not installed.

        The file may be added while the program runs, so it is looked for on disk again when it was
        not seen by `set_folder` (the named file first, then the folder's under JPL's name); once found, it is kept.
        """
        if self._hist_cov is not None:
            return self._hist_cov
        for path in (self.historical, self.folder / DE441_PART1):
            if path is None or path in self._rejected or not path.is_file():
                continue
            try:
                cov = read_coverage(path)
            except Exception:  # noqa: BLE001 - still being written, or not an ephemeris: as if missing
                continue
            if kind_of(cov) == "historical":
                if path == self.historical:
                    self.problems.pop("historical", None)
                self._hist_cov = cov
                return cov
            self._rejected.add(path)
        return None

    def coverage_for(self, t) -> Coverage:
        """The file to use for Skyfield Time `t`: DE442s from its start on (DE441 part 1 in its first `EDGE_DAYS`,
        when installed), DE441 part 1 before. Raises :class:`EphemerisMissing` when the file the date needs is not
        installed and :class:`OutOfRange` after 2150-01-21 or before DE441 part 1."""
        tdb = float(t.tdb)
        if tdb > END_CAP_JD:
            raise OutOfRange("Date is beyond 2150-01-21, the end of the supported range.", END_CAP_JD)
        short = self._short()
        if short is not None and short.contains(tdb):
            if tdb - short.start_jd < EDGE_DAYS:
                # Moon age etc. look back about a month: near the start of the short file, use the historical
                # file when it is installed so that look-back never runs off the start of the data.
                hist_cov = self._hist_coverage()
                if hist_cov is not None and hist_cov.contains(tdb):
                    return hist_cov
            return short
        if tdb >= SPECS["modern"][1]:                     # DE442s's years: only DE442s serves them
            raise EphemerisMissing(MissingInfo(SHORT_FILE, SHORT_URL, SHORT_SIZE_TEXT, self.folder, self.modern))
        cov = self._hist_coverage()
        if cov is None:
            raise EphemerisMissing(MissingInfo(DE441_PART1, DE441_URL, DE441_SIZE_TEXT, self.folder, self.historical))
        if not cov.contains(tdb):
            raise OutOfRange("Date is outside the historical ephemeris range.", cov.start_jd)
        return cov

    def name_for(self, t) -> str:
        """The name of the JPL ephemeris used for Skyfield Time `t`, as JPL writes it: "DE442s", "DE441 part 1"
        (whatever the file is called). Raises as `coverage_for` does."""
        return NAMES["modern"] if self.coverage_for(t) is self._short_cov else NAMES["historical"]

    def kernel_for(self, t) -> SpiceKernel:
        """The opened kernel for `t` (opened on first use, then reused). Worker threads
        may ask too: the lock lets only one of them open a file."""
        cov = self.coverage_for(t)
        k = self._kernels.get(cov.path)
        if k is None:
            with self._open_lock:
                k = self._kernels.get(cov.path)
                if k is None:
                    k = SpiceKernel(str(cov.path))
                    self._kernels[cov.path] = k
        return k

    def bodies(self, t):
        """(earth, sun, moon) vector functions from the kernel that covers `t`: the `bodies` tuple used by the
        core modules."""
        k = self.kernel_for(t)
        return k["earth"], k["sun"], k["moon"]
