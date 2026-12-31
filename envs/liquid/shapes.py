"""Inner geometry of vessels: volume <-> level tables for any tilt, built from the same profiles the lab draws."""
import functools
import numpy as np
from ..lab.instrument_compiler import LABWARE
from ..lab import props

NT, NH, NZ = 121, 128, 120           # tilt rows, level columns, integration slices


class Shape:
    """Axisymmetric cavity. inner: [(r, z), ...] bottom to rim, metres, z along the vessel axis from its base."""

    def __init__(self, inner, outer_r=None):
        p = np.array(inner, float)
        self.inner, self.z0, self.zr, self.rr = p, p[0, 1], p[-1, 1], p[-1, 0]
        self.outer_r = outer_r or self.rr + .0015
        zz = np.linspace(self.z0, self.zr, NZ + 1); z = (zz[1:] + zz[:-1]) / 2
        r, dz = np.interp(z, p[:, 1], p[:, 0]), zz[1] - zz[0]
        self.tilts = np.linspace(0, np.pi, NT)
        self.V, self.h = np.zeros((NT, NH)), np.zeros((NT, NH))
        self.lip = self.zr * np.cos(self.tilts) - self.rr * np.sin(self.tilts)       # height of the lowest rim point
        for i, t in enumerate(self.tilts):
            c, s = np.cos(t), max(np.sin(t), 1e-6)
            e = np.array([q[1] * c + k * q[0] * s for q in p for k in (-1, 1)])
            h = np.linspace(e.min(), e.max(), NH)
            x = np.clip((h[:, None] - z * c) / s / r, -1, 1)                           # chord position in each disc
            self.h[i], self.V[i] = h, (r * r * (np.arccos(-x) + x * np.sqrt(1 - x * x))).sum(1) * dz * 1e6
        cum = np.r_[0, np.cumsum(np.pi * r * r * dz)] * 1e6                              # upright row, exact
        self.h[0] = np.linspace(self.z0, self.zr, NH); self.V[0] = np.interp(self.h[0], zz, cum)
        k = self.V[:, -1:].copy(); full = float(cum[-1])
        self.V *= full / np.maximum(k, 1e-12)
        self.capacity = full                                                             # mL to the brim, upright
        self.hold = np.array([np.interp(l, h, v) for l, h, v in zip(self.lip, self.h, self.V)])   # most it can hold at each tilt
        self.hold[0] = full

    def _row(self, tilt):
        f = min(max(tilt / np.pi, 0.), 1.) * (NT - 1); i = min(int(f), NT - 2)
        return i, f - i

    def level(self, v, tilt):
        """Height of the free surface above the vessel base point, measured along world up."""
        i, f = self._row(tilt)
        return (1 - f) * np.interp(v, self.V[i], self.h[i]) + f * np.interp(v, self.V[i + 1], self.h[i + 1])

    def brim(self, tilt):
        i, f = self._row(tilt)
        return (1 - f) * self.hold[i] + f * self.hold[i + 1]

    def radius(self, z):
        return np.interp(z, self.inner[:, 1], self.inner[:, 0])

    @functools.cached_property
    def mesh(self):
        """Closed triangle mesh of the cavity, (T, 3, 3)."""
        n = 18; a = np.linspace(0, 2 * np.pi, n, endpoint=False); ring = np.c_[np.cos(a), np.sin(a)]
        P = [np.c_[ring * r * .985, np.full(n, z)] for r, z in self.inner]; T = []
        lo, hi = np.array([0, 0, self.z0]), np.array([0, 0, self.zr])
        for i in range(n):
            j = (i + 1) % n; T += [[lo, P[0][j], P[0][i]], [hi, P[-1][i], P[-1][j]]]
            for A, B in zip(P, P[1:]):
                T += [[A[i], A[j], B[j]], [A[i], B[j], B[i]]]
        return np.array(T)


def from_labware(kind, wall=.0012):
    seg = [q for q in LABWARE[kind]["profile"]]
    if kind in ("tube_50ml", "reagent_bottle", "sample_vial", "petri_dish"):
        seg = seg[:-1]                                                                  # last segment is the cap or lid
    p = [(max(seg[0][0] - wall, .002), .002)]
    for a, b in zip(seg, seg[1:]):
        p += [(a[0] - wall, max(a[2] - .004, p[-1][1] + 1e-4)), (b[0] - wall, b[1] + .004)]
    return Shape(p + [(seg[-1][0] - wall, seg[-1][2])], seg[-1][0])


def from_outer(prof, wall=.0015, scale=1.):
    """Cavity of a lathe profile from envs.lab.props."""
    q = [(r * scale, z * scale) for r, z in prof]
    z = [max(q[0][1] + .002, z) for _, z in q]
    p, last = [], -1.
    for (r, _), h in zip(q, z):
        if h <= last:
            p[-1] = (max(p[-1][0], r - wall), h); continue
        p.append((r - wall, h)); last = h
    return Shape(p, q[-1][0])


@functools.lru_cache(None)
def shape(kind):
    """Known kinds: every LABWARE name, and lab_bottle, lab_flask, lab_beaker, lab_carboy (optionally 'lab_bottle@1.2')."""
    if kind in LABWARE:
        return from_labware(kind)
    n, _, k = kind.partition("@")
    prof = dict(lab_bottle=props.BOTTLE, lab_flask=props.FLASK, lab_beaker=props.BEAKER, lab_carboy=props.CARBOY)
    if n == "t50":
        return Shape([(.003, .009), (.0128, .024), (.0128, .108)])
    if n == "t15":
        return Shape([(.0016, .010), (.0072, .028), (.0072, .118)])
    if n not in prof:
        raise KeyError(f"unknown vessel kind '{kind}'; use {sorted(LABWARE)}, {sorted(prof)}, t50, t15 or a Shape")
    return from_outer(prof[n], scale=float(k or 1))
