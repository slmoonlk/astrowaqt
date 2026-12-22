"""World Magnetic Model (WMM) .COF reader + declination evaluator.

Pure Python (no numpy): the model has degree 12, so one evaluation is about 90 terms and takes well under a
millisecond. Used for the magnetic Qibla bearing (true bearing − declination).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

A_KM = 6378.137              # WGS-84 equatorial radius
F = 1 / 298.257223563        # WGS-84 flattening
E2 = F * (2 - F)             # first eccentricity squared
RE_KM = 6371.2               # geomagnetic reference radius of the model


@dataclass
class WMM:
    """Gauss coefficients of one WMM release, indexed [n][m] (degree, order), in nT and nT/year."""
    epoch: float
    name: str
    nmax: int
    g: list
    h: list
    gd: list
    hd: list

    @property
    def valid_from(self) -> float:
        """Decimal year the model starts (its epoch)."""
        return self.epoch

    @property
    def valid_to(self) -> float:
        """Decimal year the model ends: every WMM release is valid for five years."""
        return self.epoch + 5.0

    @classmethod
    def load(cls, path) -> "WMM":
        """Parse a WMM.COF file: a header line (epoch, name), rows "n m g h g_dot h_dot", ended by a 9999 line."""
        lines = Path(path).read_text(encoding="utf-8", errors="ignore").splitlines()
        head = lines[0].split()
        epoch = float(head[0])
        name = head[1] if len(head) > 1 else "WMM"
        rows = []
        for ln in lines[1:]:
            parts = ln.split()
            if len(parts) < 6:
                if parts and parts[0].startswith("9999"):
                    break
                continue
            rows.append((int(parts[0]), int(parts[1]), *map(float, parts[2:6])))
        nmax = max(r[0] for r in rows)

        def grid():
            return [[0.0] * (nmax + 1) for _ in range(nmax + 1)]

        g, h, gd, hd = grid(), grid(), grid(), grid()
        for n, m, gv, hv, gdv, hdv in rows:
            g[n][m], h[n][m], gd[n][m], hd[n][m] = gv, hv, gdv, hdv
        return cls(epoch, name, nmax, g, h, gd, hd)

    def field(self, lat: float, lon: float, height_km: float, year: float) -> dict:
        """North/east/down components (nT), declination and inclination (deg).

        Follows the WMM technical report: geodetic -> geocentric spherical coordinates, Schmidt semi-normalised
        associated Legendre functions P[n][m] and their θ-derivatives dT[n][m] by recursion, the field sum, and the
        rotation of the result back to the geodetic frame.
        """
        phi = math.radians(lat)
        lam = math.radians(lon)
        sp, cp = math.sin(phi), math.cos(phi)
        rc = A_KM / math.sqrt(1 - E2 * sp * sp)
        p = (rc + height_km) * cp
        z = (rc * (1 - E2) + height_km) * sp
        r = math.hypot(p, z)
        phi_g = math.asin(z / r)
        s, c = math.cos(phi_g), math.sin(phi_g)      # sin(theta), cos(theta)
        n = self.nmax
        P = [[0.0] * (n + 1) for _ in range(n + 1)]
        dT = [[0.0] * (n + 1) for _ in range(n + 1)]
        P[0][0] = 1.0
        for nn in range(1, n + 1):
            k = 1.0 if nn == 1 else math.sqrt((2 * nn - 1) / (2 * nn))
            P[nn][nn] = k * s * P[nn - 1][nn - 1]
            dT[nn][nn] = k * (c * P[nn - 1][nn - 1] + s * dT[nn - 1][nn - 1])
            for m in range(nn):
                den = math.sqrt(nn * nn - m * m)
                k2 = math.sqrt((nn + m - 1) * (nn - m - 1))
                p2 = P[nn - 2][m] if nn >= 2 else 0.0
                d2 = dT[nn - 2][m] if nn >= 2 else 0.0
                P[nn][m] = ((2 * nn - 1) * c * P[nn - 1][m] - k2 * p2) / den
                dT[nn][m] = ((2 * nn - 1) * (-s * P[nn - 1][m] + c * dT[nn - 1][m]) - k2 * d2) / den
        # Field components: sum over degree n and order m of the secular-varied Gauss coefficients times the
        # Legendre functions (and their θ-derivatives), scaled by (a/r)^(n+2). x = north, y = east, z = down
        # in the geocentric (spherical) frame; rotated to geodetic below.
        dt = year - self.epoch
        xp = yp = zp = 0.0
        ar = RE_KM / r
        cos_m = [math.cos(m * lam) for m in range(n + 1)]      # cos(mλ), sin(mλ): computed once, not per (n, m)
        sin_m = [math.sin(m * lam) for m in range(n + 1)]
        for nn in range(1, n + 1):
            f = ar ** (nn + 2)
            for m in range(nn + 1):
                gv = self.g[nn][m] + dt * self.gd[nn][m]
                hv = self.h[nn][m] + dt * self.hd[nn][m]
                cm, sm = cos_m[m], sin_m[m]
                t1 = gv * cm + hv * sm
                xp += f * t1 * dT[nn][m]
                yp += f * m * (gv * sm - hv * cm) * P[nn][m]
                zp -= f * (nn + 1) * t1 * P[nn][m]
        yp = yp / s if abs(s) > 1e-12 else 0.0
        d = phi_g - phi
        x = xp * math.cos(d) - zp * math.sin(d)
        zz = xp * math.sin(d) + zp * math.cos(d)
        decl = math.degrees(math.atan2(yp, x))
        inc = math.degrees(math.atan2(zz, math.hypot(x, yp)))
        return {"north": x, "east": yp, "down": zz, "declination": decl, "inclination": inc}


def declination(model: "WMM | None", lat: float, lon: float, height_m: float, year: float):
    """Declination in degrees (east positive), or None outside model validity."""
    if model is None or not (model.valid_from - 0.01 <= year <= model.valid_to + 0.01):
        return None
    return model.field(lat, lon, height_m / 1000.0, year)["declination"]
