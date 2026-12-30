<div align="center">

<img src="docs/images/astrowaqt-logo-animated.svg" alt="AstroWaqt app icon: a Kufic letter on a gold tile" width="128" height="128">

# AstroWaqt

**Prayer times, Qibla, crescent visibility, Hijri calendar and eclipses,<br>
computed from NASA JPL ephemerides.**

Free Windows app · Open Python core · By [SL-Moon](https://slmoon.lk)

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Ephemeris: JPL DE442](https://img.shields.io/badge/ephemeris-JPL%20DE442-0B3D91)](https://ssd.jpl.nasa.gov/planets/eph_export.html)

[Download](#download) · [Accuracy](#accuracy) · [Methods](#crescent-criteria-compared) · [Python](#python-quick-start) · [All features](#all-features) · [Support](#support-the-project)

</div>

---

## At a glance

| | You get | Computed with |
|---|---|---|
| 🕌 **Prayer times** | Any place on Earth, including the polar regions | The Sun's position, day by day |
| 🧭 **Qibla** | True, magnetic and Sun-based directions | Karney's geodesic (2013) on WGS-84 |
| 🌙 **New crescent** | World visibility maps and the view from your place | Odeh, Yallop and MABIMS criteria |
| 📅 **Hijri calendar** | Months, year planners and printable pages | Umm al-Qura, UHC, Tabular and others |
| 🌘 **Eclipses** | Every solar and lunar eclipse, as seen from your place | JPL ephemeris |

The app turns the results into timetables, maps, posters and videos ready to publish.

## Download

| | Windows app | Python core |
|---|:---:|:---:|
| Prayer times, with high-latitude rules | ✅ | ✅ |
| Qibla: true, magnetic and Sun-based | ✅ | ✅ |
| Crescent visibility for one place | ✅ | ✅ |
| Eclipses, with local circumstances | ✅ | ✅ |
| Official Umm al-Qura table, 1343–1500 AH | ✅ | ✅ |
| Universal Hijri (UHC) and Tabular calendars | ✅ | – |
| World maps, posters and videos | ✅ | – |
| 223,000 towns, offline | ✅ | – |
| **Best for** | Mosques, teachers, observers | Developers, researchers |
| **Get it** | [Releases](https://github.com/slmoonlk/astrowaqt/releases) (coming soon) | [Quick start](#python-quick-start) |

The Windows installer will include the JPL DE442s ephemeris, the town directory and everything else needed to work
offline. For videos, the app downloads FFmpeg on first use.

## Accuracy

### Where the positions come from

Many programs compute the Sun and Moon from analytic series or short formulas. AstroWaqt reads them from **JPL's
numerically integrated ephemeris**, the source behind NASA's Horizons system.

| Source | Type | Sun | Moon |
|---|---|:---:|:---:|
| **JPL DE442 (AstroWaqt)** | Numerical integration | **Reference** | **Reference** |
| VSOP87, full | Analytic series | about 1″ | – |
| ELP-2000, truncated (Meeus) | Analytic series | – | about 10″ |
| USNO short formula | Approximation | about 1′ | – |

For everyday prayer times these agree within a few seconds. The difference matters for eclipse contacts, borderline
crescents and dates far from the present.

<details>
<summary>Where these figures come from</summary>

<br>

- **JPL DE442:** fitted to radar, spacecraft and lunar laser ranging data; analytic theories are measured against
  ephemerides of this kind
- **VSOP87:** about 1″ over several thousand years around 2000 (Bretagnon & Francou 1988)
- **ELP-2000, truncated:** about 10″ in longitude and 4″ in latitude (Meeus, *Astronomical Algorithms*, 1998, ch. 47)
- **USNO "approximate solar coordinates":** about 1′ between 1950 and 2050 (USNO)

</details>

### Checked against NASA and JPL

| Result | Compared with | Must agree within |
|---|---|:---:|
| Eclipse magnitude and gamma | NASA eclipse canon | 0.002 |
| Length of totality or annularity | NASA eclipse canon | 3 s |
| Time of greatest eclipse | NASA eclipse canon | 1.5 min |
| Saros series, and solar eclipse types 2021–2030 | NASA eclipse canon | exact |
| Totality at Dallas, 8 April 2024: start and length | NASA | 2 s |
| Lunar eclipse contacts, 3 March 2026 | NASA | 1.5 min |
| Lunar libration * | JPL Horizons | 0.03° |

These are the limits the tests enforce, not the measured errors. The NASA eclipse canon is the *Five Millennium
Canon* (Espenak & Meeus).

\* Tested in the app; the other rows are in this repository's [tests](tests).

In the app, the Universal Hijri Calendar's month starts also match Odeh's published tables exactly for 1447–1450 AH,
in both zones.

## Crescent criteria compared

| | Odeh 2004 | Yallop 1997 | MABIMS 2021 |
|---|---|---|---|
| **Judged at** | Best time * | Best time * | Sunset |
| **Looks at** | Height above the Sun, crescent width | Height above the Sun, crescent width | Moon's altitude, elongation |
| **Result** | 4 zones, A to D | 6 zones, A to F | Met at 3° and 6.4° |
| **Separate optical-aid zones** | Yes | Yes | No |

\* Sunset plus 4/9 of the time until moonset.

## Screenshots

Screenshots of the app will be added here with the first release.

## Python quick start

This repository holds AstroWaqt's **calculation core**, the Python code behind the app's results.

**1. Install**

```bash
git clone https://github.com/slmoonlk/astrowaqt
cd astrowaqt
pip install -e .[dev]
```

**2. Download two data files into `data/`**

| File | What it is |
|---|---|
| [`de442s.bsp`](https://ssd.jpl.nasa.gov/ftp/eph/planets/bsp/de442s.bsp) | JPL ephemeris (32 MB) |
| [`finals2000A.all`](https://datacenter.iers.org/products/eop/rapid/standard/finals2000A.all) | IERS Earth-orientation data |

**3. Compute a day in Colombo**

```python
from astrowaqt.config import paths
from astrowaqt.core.ephemeris import EphemerisManager
from astrowaqt.core.observer import Observer
from astrowaqt.core.prayer import compute_prayers
from astrowaqt.core.qibla import qibla
from astrowaqt.core.timescale import CivilDate, ts

eph = EphemerisManager(paths.DATA_DIR)
colombo = Observer(lat=6.9271, lon=79.8612, ground_elev_m=5)
day = CivilDate(2026, 12, 21)
bodies = eph.bodies(ts.utc(2026, 12, 21))

for ev in compute_prayers(bodies, colombo, day, utc_offset_hours=5.5, fajr_angle=18, isha_angle=18):
    print(f"{ev.name:8s}", (ev.time + 5.5 / 24).utc_strftime("%H:%M:%S") if ev.time is not None else "-")

q = qibla(colombo.lat, colombo.lon)
print(f"Qibla {q.azimuth:.2f}° from true north, {q.distance_km:,.0f} km to the Kaaba")
```

```text
Fajr     05:01:45
Sunrise  06:16:46
Dhuhr    12:08:31
Asr I    15:30:01
Asr II   16:22:08
Maghrib  18:00:16
Isha     19:15:16
Qibla 294.68° from true north, 4,592 km to the Kaaba
```

Run the tests with `pytest`.

<details>
<summary>What is in each folder</summary>

<br>

| Folder | Contents |
|---|---|
| `src/astrowaqt/core/` | Astronomy and calendar calculations |
| `src/astrowaqt/export/` | Tables for prayer times, Sun, Moon and Qibla over a date range |
| `tests/` | pytest suite, including the NASA eclipse comparisons |
| `data/` | `WMM.COF`; put `de442s.bsp` and `finals2000A.all` here |

</details>

## Good to know

- **Observed sunrise and sunset can differ from any calculation**, because refraction near the horizon changes with
  the weather.
- **A visibility map is a prediction, not a sighting.** When a Hijri month begins is decided by your local authority.
- **The included ephemeris covers 1849 to 2150.** Earlier dates, back to 13,201 BC, need the optional DE441 ephemeris.
- **The app is for Windows.** The interface, the maps and the town directory are part of the app only.

## All features

<details>
<summary><b>Prayer times</b></summary>

- Fajr, Sunrise, Dhuhr (Jummah on Fridays), Asr I and Asr II, Maghrib and Isha
- Any Fajr and Isha angle or a fixed Isha interval, precaution minutes, refraction from temperature and pressure,
  horizon dip and terrestrial refraction from the observer's height
- **High latitudes and polar regions**, decided day by day from what the Sun actually does: proportion of the night,
  nearest day, one-seventh or middle of the night; for polar day and night, the times at 45° or of the nearest
  normal day
- Timetables for any date range in Excel, with a **verification sheet** (an audit trail of each time) and the
  calculation details
- **Daily prayer-time pictures** for WhatsApp, Facebook and Instagram (PNG or SVG), with the message text ready to post

</details>

<details>
<summary><b>Qibla</b></summary>

- Direction and distance by **Karney's geodesic algorithm** (2013) on the WGS-84 ellipsoid, plus the great-circle bearing
- **Magnetic Qibla** for a compass, from the World Magnetic Model (WMM)
- **Sun-based Qibla:** each day's moment when the Sun stands in the Qibla, and the days the Sun passes over the Kaaba
  (about 28 May and 15 July) or its antipode
- The way to the Kaaba on a globe and a flat map, and exports of Qibla times and bearing sheets for many places

</details>

<details>
<summary><b>New crescent visibility (moon sighting)</b></summary>

- **Odeh, Yallop and MABIMS** criteria, judged at the best time to look (at sunset for MABIMS)
- **World visibility maps** for the three evenings after each conjunction, with the countries in each zone
- How the crescent looks from your place: its height, width and tilt, the Moon's age and lag, and when to look
- The **crescent Atlas** (one Hijri month for a set of countries), evening summaries and posters as PNG, SVG or PDF
- **Videos (MP4):** the evening sweeping round the globe, the western sky from one place, or a short notice for
  tonight, with optional subtitles (`.srt`) and a narration script
- Data for research: tables in Excel, CSV or text, the world field as a CSV grid, and the zones as **GeoJSON and KML**

</details>

<details>
<summary><b>Hijri calendar</b></summary>

- Month starts by **Umm al-Qura** (the official table for 1343–1500 AH, and its astronomical rule), the **Universal
  Hijri Calendar (UHC)** (Odeh 2001, adopted by the Arab Union for Astronomy and Space Sciences), Odeh, Yallop,
  MABIMS or the **Tabular** calendar, with an adjustment of up to 2 days either way
- Month pages, year planners, a comparison of the methods, and the month starts announced by Saudi Arabia
- The span between two dates in lunar and in solar years, months and days
- **What comes next:** the coming eclipses, Moon phases, seasons and important Hijri days in one list, to save as a
  calendar file (`.ics`) for your own calendar program
- Printable calendars: a year on A4 pages (PDF, PNG or SVG), in light or dark colours

</details>

<details>
<summary><b>Eclipses</b></summary>

- Every solar and lunar eclipse of a year: type, magnitude, gamma, Saros series and contacts
- Local circumstances for your place, animated from first to last contact, with a world map of where it is seen
- A **Present mode** for screen recordings and video, plus posters, pictures and catalogue tables

</details>

<details>
<summary><b>Sun and Moon</b></summary>

- Sunrise, solar noon, sunset and twilight, the altitude chart, a 3D view of the Sun's path, the noon shadow over a
  year, the equation of time and declination, equinoxes and solstices
- Moon phases, rise and set, distance, perigee and apogee, illumination, libration and magnitude
- **Ephemeris exports:** daily almanacs and positions at a fixed step, in Excel (with charts), CSV or text
- **Compare views** of two places, two methods or two dates side by side, with printable worksheets for students

</details>

<details>
<summary><b>Places and time</b></summary>

- An **offline directory of 223,303 towns in 248 countries and territories**, with elevation and time zone, and your own towns
  imported from GeoNames, CSV or Excel
- Place search with OpenStreetMap (Nominatim), elevation lookup, and pins on a map
- Any date and time: live, played forward or back, or typed as a Julian Date or UT1; the Julian calendar before
  1582, and dates back to 13,201 BC with the optional DE441 ephemeris
- UTC, UT1, TT and ΔT from IERS data, which the app keeps up to date
- An **offline mode** that stops all network access

</details>

<details>
<summary><b>Easy to use</b></summary>

- Light and dark mode, works on small laptop screens, and a short guided tour on first start
- **Find** (Ctrl+K): one box for a place, a date, an event, a section or a setting, answered offline
- Keyboard shortcuts, and support for screen readers
- English prayer names throughout

</details>

## How it is calculated

<details>
<summary><b>Sunrise, Maghrib and refraction</b></summary>

<br>

Sunrise and Maghrib are when the Sun's upper edge touches the visible horizon. Instead of a fixed 0.833°, AstroWaqt
calculates:

- **Refraction** by Bennett's formula (1982), for the temperature and pressure you set
- **Horizon dip and terrestrial refraction** from the observer's height (coefficient 0.17), for a clear view to a
  sea-level horizon
- **The Sun's apparent radius** from its distance that day

Asr uses the Sun's refracted altitude, as real shadows do. Fajr and Isha angles are the Sun's true depth below the
horizon, without refraction.

</details>

<details>
<summary><b>Qibla direction (Karney 2013)</b></summary>

<br>

The Qibla is found with **Charles Karney's geodesic algorithm** (C. F. F. Karney, *Algorithms for geodesics*,
Journal of Geodesy 87, 43–55, 2013, [doi:10.1007/s00190-012-0578-z](https://doi.org/10.1007/s00190-012-0578-z)),
through [GeographicLib](https://geographiclib.sourceforge.io/), on the WGS-84 ellipsoid.

- **Accurate to nanometres:** the inverse geodesic problem is solved to round-off accuracy anywhere on Earth,
  including near the Kaaba's antipode, where Vincenty's older method can fail to converge.
- **On the Earth's real shape:** the bearing follows the shortest path on the ellipsoid, not on a sphere.

</details>

## Support the project

AstroWaqt is free. You will soon be able to support its development through **GitHub Sponsors**: the application is
waiting for GitHub's approval, and a **Sponsor** button will appear on this page once it is approved.

Until then, the best support is to use it, report problems in [Issues](https://github.com/slmoonlk/astrowaqt/issues),
and share it with your mosque, school or astronomy group.

## Credits

- [Skyfield](https://rhodesmill.org/skyfield/) by Brandon Rhodes: positions, time scales and searches
- [JPL DE442 / DE441](https://ssd.jpl.nasa.gov/planets/eph_export.html) planetary ephemerides (NASA JPL)
- [GeographicLib](https://geographiclib.sourceforge.io/) by Charles Karney: geodesics for the Qibla
- [IERS](https://www.iers.org/) Earth-orientation data, and the [World Magnetic Model](https://www.ncei.noaa.gov/products/world-magnetic-model) (NOAA / BGS)
- The app's town directory: [GeoNames](https://www.geonames.org/) (CC BY 4.0, changed); for Sri Lanka, the Survey
  Department of Sri Lanka through the [Humanitarian Data Exchange](https://data.humdata.org/) (CC BY-IGO)
- The Umm al-Qura table from [hijridate](https://github.com/dralshehri/hijridate) (see `assets/umm_al_qura/`)
- Refraction: G. G. Bennett (1982), *The Calculation of Astronomical Refraction in Marine Navigation*, Journal of
  Navigation 35
- Crescent criteria: M. Odeh (2004), B. D. Yallop (1997, NAO Technical Note 69), MABIMS (2021)

## License

MIT, see [LICENSE](LICENSE).

<div align="center">

<a href="https://slmoon.lk"><img src="docs/images/slmoon-logo.svg" alt="SL-Moon logo" width="56" height="56"></a>

A project by **[SL-Moon](https://slmoon.lk)**

</div>
