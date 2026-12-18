#!/usr/bin/env python3
"""Flame lily: two sparks weave a bouquet, and it burns back into two sparks.

A 14.8 s seamless loop (9:16, 1080x1920, 60 fps) in the look of a 16-bit arcade
game. Python, numpy and GLSL through moderngl, no 3D engine and no image files.

  1. Sparks  - two sparks collide and climb a cone, shedding grains that land on
               the surfaces of the bouquet.
  2. Bouquet - lilies, roses, buds, leaves and a ribbon, all parametric surfaces.
               They are placed so that petals and stems don't run through each other.
  3. Light   - the sparks dive into one lily; light spreads from it, then two heartbeats.
  4. Fire    - a burning front eats the bouquet from that lily outward, the ash rises
               and two sparks come out of it. The last frame leads into the first.

  python flame_lily.py                                # live preview
  python flame_lily.py --snap 0,3.3,6.5,10 --out snaps
  python flame_lily.py --video flame_lily.mp4         # needs ffmpeg
"""
import argparse
import math
import os
import subprocess
import time

import moderngl
import numpy as np

W, H, FPS = 1080, 1920, 60
SS = 2                                  # supersampling per axis
TAU = 2 * math.pi

# ---- timeline (s)
T_HIT = 0.32                            # collision
BPM = 81.0                              # the heartbeat and the burn land on beats


def beat_at(n):
    """the collision is beat 0; time of beat n (s)"""
    return T_HIT + n * 60.0 / BPM


T_RISE = 3.45                           # top of the spiral
T_DIVE = 3.95                           # the sparks dive into the heart of the hero lily
T_BURN = beat_at(12)                    # burning starts (9.21)
T_OUT = 12.55                           # the sparks come back out of the ash
T_END = round(20 * 60 / BPM * 60) / 60  # 20 beats rounded to a whole frame (14.82)

# ---- spiral
Y_LOW, Y_TOP = -2.0, 1.95
OMEGA = TAU * 1.12                      # angular speed of the sparks (rad/s)
PHI0 = 0.4
SPIN = 0.44                             # spin of the bouquet (rad/s)
HERO_EL = math.radians(33)              # elevation of the hero lily
T_FACE = 8.9                            # the hero lily faces the camera at this moment

DOME_C = np.array([0.0, 0.10, 0.0])
N_FLY, N_ASH, N_TRAIL, N_BURST = 900_000, 700_000, 289_000, 45_000
BEATS = (beat_at(10), beat_at(11))      # heartbeats of the hero lily (7.73 and 8.47), then the fire
T_LIGHT = T_DIVE - 0.10                 # light starts spreading from the heart of the hero lily


def sm(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def unit(v):
    v = np.asarray(v, float)
    return v / (np.linalg.norm(v) + 1e-12)


def lin(r, g, b):
    """sRGB 0-255 -> linear"""
    return tuple((np.array([r, g, b]) / 255.0) ** 2.2)


# --------------------------------------------------------------- spin
class Spin:
    """Angle of the bouquet. Slows down in the close-up but never stops."""

    def __init__(self):
        self.t = np.linspace(0, T_END, 2801)
        w = SPIN * (1 - 0.60 * sm((self.t - 5.4) / 2.4) * (1 - sm((self.t - 9.9) / 1.6)))
        th = np.concatenate([[0], np.cumsum((w[1:] + w[:-1]) / 2 * np.diff(self.t))])
        self.th = th - np.interp(T_FACE, self.t, th)          # 0 at T_FACE

    def __call__(self, t):
        return float(np.interp(t, self.t, self.th))


# local angle φ = atan2(z, x); the camera sits at +z, so facing it means φ = π/2
HERO_DIR = np.array([0.0, math.sin(HERO_EL), math.cos(HERO_EL)])


def rot_y(p, th):
    c, s = math.cos(th), math.sin(th)
    p = np.asarray(p, float)
    return np.stack([c * p[..., 0] - s * p[..., 2], p[..., 1], s * p[..., 0] + c * p[..., 2]], -1)


# --------------------------------------------------------------- bouquet
TEPAL, TUBE, ANTHER, ROSE, LEAF, _, RIBBON, KNOT, STEM = range(9)
M_LILY, M_ROSE, M_LEAF, _, M_SATIN, M_STAMEN, M_POLLEN, M_STEM, M_BERRY = range(9)


class Bouquet:
    """List of surface patches. 9 vec4 per patch: frame, size, shape, color, time, sway.

    Of the colors the shader only reads the red of the lilies, to tint their palette;
    everything else is painted from the palettes in MESH_FS.
    """

    def __init__(self, rng):
        self.rng = rng
        self.rows, self.area = [], []
        self.hero = None
        self.heads, self.todo, self.faces = [], [], []
        self.gid, self.anchor = 0, [np.array([0.0, 9.0, 0.0])]      # group 0 is fixed: the tie and the stem ends
        self.petals, self.owner = np.zeros((0, 3)), np.zeros(0, int)      # samples on the petal surfaces and their owner
        self.balls = []                                                   # roses: (center, radius)
        self.compose()
        self.data = np.array(self.rows, np.float32)
        lil = np.nonzero((self.data[:, 3] == TEPAL) & (self.data[:, 18] > 0))[0]
        self.data[lil, 35] = np.arange(len(lil)) % 2                      # 1: inner petal (in front)
        self.data[:, 32] = np.arange(len(self.rows))                      # row in the sway table
        self.data[:, 34] = np.linalg.norm(np.array(self.anchor) - self.TIE, axis=1)[self.data[:, 33].astype(int)]
        self.kind = self.data[:, 3].astype(int)

    def add(self, kind, o, ax, ay, az, L, Wd, phase, prm, c0, mat, c1, tm, area):
        self.rows.append([*o, kind, *ax, L, *ay, Wd, *az, phase, *prm, *c0, mat, *c1,
                          self.rng.random(), *tm, len(self.rows), self.gid, 0, 0])
        self.area.append(area)

    @staticmethod
    def t_at(y):
        """when the spiral reaches height y"""
        return T_HIT + (np.clip(y, Y_LOW, Y_TOP) - Y_LOW) / (Y_TOP - Y_LOW) * (T_RISE - T_HIT)

    TIE = np.array([0.0, -1.42, 0.0])          # where the stems are tied

    @staticmethod
    def spread(n, lo, hi, fixed, seed, k_fixed=1.0):
        """n directions spread over a sphere by repulsion (elevation lo..hi, degrees)"""
        rng = np.random.default_rng(seed)
        el, az = np.radians(rng.uniform(lo, hi, n)), rng.uniform(0, TAU, n)
        P = np.stack([np.cos(el) * np.cos(az), np.sin(el), np.cos(el) * np.sin(az)], 1)
        for _ in range(400):
            F = np.zeros_like(P)
            for Q, k in ((P, 1.0), (fixed, k_fixed)):
                d = P[:, None] - Q[None]
                r2 = (d ** 2).sum(-1) + 1e-4
                f = d / (r2 ** 2)[..., None]
                f[r2 < 2e-4] = 0
                F += k * f.sum(1)
            P += 0.012 * F / (1 + np.linalg.norm(F, axis=1, keepdims=True))
            P /= np.linalg.norm(P, axis=1, keepdims=True)
            y = np.clip(P[:, 1], math.sin(math.radians(lo)), math.sin(math.radians(hi)))
            P[:, [0, 2]] *= (np.sqrt(1 - y * y) / (np.hypot(P[:, 0], P[:, 2]) + 1e-9))[:, None]
            P[:, 1] = y
        return P

    def compose(self):
        """An asymmetric hand-tied bouquet: it rises toward `tall`, the other side hangs forward."""
        rng = self.rng
        tall = unit([0.75, 0, -0.66])
        hero = HERO_DIR[None]

        def spot(d, rh, rv):
            lean = float(np.array([d[0], 0, d[2]]) @ tall)
            return DOME_C + d * np.array([rh, rv * (1 + 0.34 * lean + 0.20 * d[1]), rh])
        self.lily(DOME_C + HERO_DIR * 1.30, HERO_DIR, 0.84, 1.0, hero=True)
        dirs = self.spread(9, 12, 84, hero, 21, 2.0)
        for d in dirs:
            p = spot(d, rng.uniform(0.92, 1.16), rng.uniform(1.22, 1.50))
            self.lily(p, unit(d * [1, 0.7, 1] + [0, 0.22, 0] + rng.normal(0, 0.20, 3)),
                      rng.uniform(0.58, 0.76), rng.uniform(0.62, 1.0))
        # the hanging side
        for p, ax, sz, op in (((-0.98, -0.16, 0.62), (-0.75, -0.05, 0.60), 0.66, 0.95),
                              ((-0.92, -0.46, 0.02), (-0.85, -0.35, 0.10), 0.56, 0.78)):
            self.lily(np.array(p), unit(ax), sz, op)
        # buds: on curved stems, sticking out
        for az, el, rh, rv in ((-50, 66, 1.0, 2.05), (-20, 48, 1.25, 1.85), (-95, 52, 1.1, 1.90), (30, 60, 1.0, 1.75),
                               (150, 30, 1.50, 1.5), (205, -10, 1.16, 1.5), (134, -6, 1.40, 1.4), (235, 46, 1.2, 1.7)):
            a, e = math.radians(az), math.radians(el)
            d = np.array([math.cos(e) * math.cos(a), math.sin(e), math.cos(e) * math.sin(a)])
            self.bud(DOME_C + d * [rh, rv, rh], unit(d * [1, 0.2, 1] + [0, -0.35 if el < 40 else 0.5, 0]))
        lil = np.array([unit(p - DOME_C) for p in self.heads])
        for d in self.spread(9, -8, 72, lil, 4, 1.5):
            self.rose(DOME_C + d * np.array([0.72, 0.86, 0.72]) * rng.uniform(0.94, 1.08), d)
        drop = []
        for top, axis, kw in self.todo:                      # stems last, once every flower has its place
            span, n0 = kw.pop("span", None), len(self.rows)
            self.stem(top, axis, **kw)
            if span and self.pierces(self.rows[n0]):         # a bud whose stem can't reach it without piercing a petal is dropped
                del self.rows[n0:], self.area[n0:]
                drop.append(span)
        self.stat("dropped buds", False) if drop else None
        for a, b in sorted(drop, reverse=True):
            del self.rows[a:b], self.area[a:b]
        for d in self.spread(9, 5, 80, lil, 8, 0.6):
            self.berries(spot(d, 1.02, 1.36), d)
        self.foliage()
        self.tie()

    def sprout(self, o):
        """new flexible group: a flower and its stem; o is the tip of the stem"""
        self.anchor.append(np.asarray(o, float))
        self.gid = len(self.anchor) - 1
        return self.gid

    def gap(self, pts, own=-1, balls=True):
        """distance from the points to the nearest other flower (negative inside a rose)"""
        g = np.full(len(pts), 9.0)
        P = self.petals[self.owner != own]
        if len(P):
            # |a-b|² = a² + b² - 2ab: as a matrix product, without building the difference array
            d2 = (pts ** 2).sum(1)[:, None] + (P ** 2).sum(1)[None] - 2 * (pts @ P.T)
            g = np.sqrt(np.maximum(d2.min(1), 0))
        if balls:
            for c, rad in self.balls:
                g = np.minimum(g, np.linalg.norm(pts - c, axis=1) - rad)
        return g

    def stem(self, top, axis, rad=0.017, c0=(58, 82, 40), foot=True, own=-1, gid=None):
        """curved stem from the tie to the flower; looks for a curve that misses the other flowers; splays out below the tie"""
        rng = self.rng
        h = np.array([top[0], 0, top[2]])
        a, q = rng.uniform(0, TAU), 0.10 * math.sqrt(rng.random())
        p0 = self.TIE + [q * math.cos(a), 0, q * math.sin(a)]
        d = top - p0
        x = np.linspace(0.30, 0.92, 14)[:, None]
        best = None
        for k in range(60):
            w = min(1.0, 0.25 + k / 30)
            c1 = np.array([0, 0.42 * d[1] + 0.12, 0]) + 0.10 * h + rng.normal(0, 0.03 + 0.10 * w * (k > 0), 3)
            c2 = d - np.asarray(axis) * 0.34 * np.linalg.norm(d) + rng.normal(0, 0.16 * w, 3) * (k > 0)
            g = self.gap(p0 + 3 * (1 - x) ** 2 * x * c1 + 3 * (1 - x) * x ** 2 * c2 + x ** 3 * d, own).min()
            if best is None or g > best[0]:
                best = (g, c1, c2)
            if g > 0.05:
                break
        self.stat("stem", best[0] > 0.02)
        clear, c1, c2 = best
        self.gid = self.gid if gid is None else gid
        col = lin(*(np.array(c0) + rng.normal(0, 7, 3)).clip(0, 255))
        self.add(STEM, p0, c1, c2, d, 0, 0, rng.uniform(0, TAU), (rad, rad * 0.72, 0, 0), col, M_STEM,
                 lin(112, 60, 36), (0, 0.30, 0, 1), 0.16)
        if foot:
            self.gid = 0                                     # nothing moves below the tie
            e = np.array([0, -rng.uniform(0.50, 0.72), 0]) - 0.30 * h + rng.normal(0, 0.05, 3) * [1, 0, 1]
            self.add(STEM, p0, -unit(c1) * np.linalg.norm(e) * 0.34, e * 0.68 - unit(c1) * 0.05, e, 0, 0,
                     rng.uniform(0, TAU), (rad * 1.05, rad * 1.10, 1, 0), col, M_STEM, lin(112, 84, 46),
                     (0, 0.30, 0, 1), 0.16)
        return clear

    def pierces(self, row):
        """does this stem go through a lily petal (densely sampled)"""
        R, x = np.array(row, float), np.linspace(0.3, 1, 60)[:, None]
        q = R[:3] + 3 * (1 - x) ** 2 * x * R[4:7] + 3 * (1 - x) * x ** 2 * R[8:11] + x ** 3 * R[12:15]
        return self.gap(q, balls=False).min() < 0.04

    def stat(self, name, ok):
        """placement score: (collision free, total)"""
        self.report = getattr(self, "report", {})
        a, b = self.report.get(name, (0, 0))
        self.report[name] = (a + bool(ok), b + 1)

    @staticmethod
    def petal_local(P):
        """sample points (x, axis, z) of the petals in the flower's frame; same midline and width as in `surf`"""
        x = (np.arange(48) + 0.5) / 48
        out = []
        for a, p0, p1, L, Wd, lift in P:
            an = p0 + (p1 - p0) * x ** 1.35
            cx, cy = np.cumsum(np.sin(an)) * L / 48, np.cumsum(np.cos(an)) * L / 48 + lift
            w = Wd * 2.77 * x ** 0.66 * (1 - x) ** 0.80
            for u in (-0.92, -0.46, 0.0, 0.46, 0.92):
                i = slice(3, None, 4)
                out.append(np.stack([cx * math.cos(a) - w * u * math.sin(a), cy,
                                     cx * math.sin(a) + w * u * math.cos(a)], 1)[i])
        return np.concatenate(out)

    def settle(self, loc, o, axis, spin, own):
        """nudges the pose of a lily until it doesn't touch its neighbours"""
        rnd = np.random.default_rng(1000 + own)
        best = None
        for k in range(160):
            w = k / 160
            o2 = o + rnd.normal(0, 0.03 + 0.17 * w, 3) * (k > 0)
            ax = unit(axis + rnd.normal(0, 0.05 + 0.22 * w, 3) * (k > 0))
            sp = spin if k == 0 else rnd.uniform(0, TAU)
            g = self.gap(o2 + loc @ np.stack(self.frame(ax, sp)), own)
            cost = (g < 0.055).sum() + 9 * np.linalg.norm(o2 - o) + 3 * np.linalg.norm(ax - axis)
            if best is None or cost < best[0]:
                best = (cost, o2, ax, sp, int((g < 0.03).sum()))
        self.stat("lily", best[4] == 0)
        return best[1:4]

    def frame(self, d, spin=0.0):
        """right-handed frame with d as its axis (y); x points up as much as possible"""
        ay = unit(d)
        up = np.array([0, 1, 0]) if abs(ay[1]) < 0.97 else np.array([1, 0, 0])
        ax = unit(up - ay * (up @ ay))
        az = np.cross(ax, ay)
        c, s = math.cos(spin), math.sin(spin)
        return c * ax + s * az, ay, -s * ax + c * az

    def turn(self, fx, fz, a):
        return math.cos(a) * fx + math.sin(a) * fz, -math.sin(a) * fx + math.cos(a) * fz

    def lily(self, o, axis, size, opened, hero=False):
        rng = self.rng
        own = len(self.heads)
        P, extra = [], []
        for k in range(6):
            inner = k % 2
            # three inner petals in front and steeper, three outer ones behind and flatter; jitter stays within the gap
            j0, j1 = np.clip(rng.normal(0, 1, 2), -1.3, 1.3)
            p0 = math.radians(((40 if inner else 62) + 2.5 * j0) * (0.45 + 0.55 * opened))
            p1 = math.radians(((124 if inner else 150) + 7 * j1) * opened ** 1.3)
            L = size * rng.uniform(0.92, 1.12)
            P.append((k * TAU / 6 + rng.normal(0, 0.05), p0, p1, L,
                      L * (0.232 if inner else 0.172) * rng.uniform(0.9, 1.1), 0.034 * inner))
            extra.append((rng.uniform(0, TAU), rng.uniform(1.9, 2.9) * (0.5 if hero else 0.85), rng.normal(0, 0.22)))
        loc = self.petal_local(P)
        spin = 0.5 if hero else rng.uniform(0, TAU)
        if not hero:
            o, axis, spin = self.settle(loc, np.asarray(o, float), axis, spin, own)
        fx, fy, fz = self.frame(axis, spin)
        gid = self.sprout(o)
        self.heads.append(o)
        self.faces.append((o, axis))
        self.petals = np.concatenate([self.petals, o + loc @ np.stack([fx, fy, fz])])
        self.owner = np.concatenate([self.owner, np.full(len(loc), own)])
        t0 = float(self.t_at(o[1] - 0.1))
        bl0 = 3.35 if hero else t0 + 0.35 + rng.uniform(0, 0.25)
        if hero:
            self.hero = o + axis * 0.10
            self.hero_axis = axis
        tm = (t0, 0.42, bl0, 0.95 if hero else 1.0)
        # every lily has its own tone: wine -> crimson -> coral; the hero is a saturated crimson
        tone = 0.45 if hero else (own * 0.618) % 1.0
        rgb = np.array([118, 2, 24]) * (1 - tone) + np.array([184, 20, 24]) * tone
        deep = lin(*(rgb + rng.normal(0, 3, 3)).clip(0, 255))
        amber = lin(*(rng.normal((250, 168, 66), (3, 10, 10)).clip(0, 255)))
        for (a, p0, p1, L, Wd, lift), (ph, wv, sw) in zip(P, extra):
            px, pz = self.turn(fx, fz, a)
            self.add(TEPAL, o + axis * lift, px, fy, pz, L, Wd, ph, (p0, p1, wv, sw), deep, M_LILY, amber, tm,
                     L * L * 0.42)
        # stamens: rise from the center, bend outward at the tip; full anthers
        for k in range(6):
            px, pz = self.turn(fx, fz, (k + 0.5) * TAU / 6 + rng.normal(0, 0.14))
            L = size * rng.uniform(0.56, 0.68)
            prm = (math.radians(rng.normal(9, 4)), math.radians(rng.normal(60, 8) * (0.45 + 0.55 * opened)),
                   0.0098, 0.0)
            self.add(TUBE, o, px, fy, pz, L, 0, 0, prm, lin(172, 176, 92), M_STAMEN, lin(188, 92, 48), tm, 0.02)
            self.add(ANTHER, o, px, fy, pz, L, 0.071 * rng.uniform(0.88, 1.12), rng.normal(0, 0.5), prm,
                     lin(112, 46, 12), M_POLLEN, lin(206, 118, 36), tm, 0.02)
        # pistil: a neck longer than the stamens, with a three-lobed green tip
        px, pz = self.turn(fx, fz, rng.uniform(0, TAU))
        prm = (0.04, math.radians(38), 0.0115, 0.0)
        self.add(TUBE, o, px, fy, pz, size * 0.80, 0, 0, prm, lin(140, 160, 78), M_STAMEN, lin(150, 150, 74), tm, 0.02)
        self.add(ANTHER, o, px, fy, pz, size * 0.80, 0.030, 0, (*prm[:3], 1.0), lin(96, 120, 48), M_STAMEN,
                 lin(140, 158, 74), tm, 0.01)
        self.add(TUBE, o, px, fy, pz, size * 0.115, 0, 0, (0.0, 0.10, 0.027, 0.0),
                 lin(84, 104, 36), M_STAMEN, lin(132, 140, 58), tm, 0.01)
        self.todo.append((o, axis, {"own": own, "gid": gid}))

    def bud(self, o, axis):
        rng = self.rng
        L = rng.uniform(0.30, 0.44)
        rnd, best = np.random.default_rng(int(abs(o[0]) * 1e4)), None
        for k in range(240):                                 # keep the bud away from petals
            o2 = o + rnd.normal(0, 0.02 + 0.30 * k / 240, 3) * (k > 0)
            g = self.gap(o2 + np.linspace(-0.1, 1.05, 7)[:, None] * L * axis).min()
            tip = o2 + axis * L * 0.5
            veil = 0.0                                       # penalty for covering a lily's face
            for c, f in self.faces:
                h = float((tip - c) @ f)
                if h > 0:
                    veil += max(0.0, 0.42 - np.linalg.norm(tip - c - h * f))
            cost = 40 * max(0, 0.13 - g) + 2.5 * np.linalg.norm(o2 - o) + 14 * veil
            if best is None or cost < best[0]:
                best = (cost, o2, g)
        o = best[1]
        self.stat("bud", best[2] > 0.07)
        gid = self.sprout(o)
        fx, fy, fz = self.frame(axis, rng.uniform(0, TAU))
        t0 = float(self.t_at(o[1] - 0.1))
        ripe = rng.random()
        c0 = np.array(lin(150, 112, 40)) * (1 - ripe) + np.array(lin(170, 26, 24)) * ripe
        for k in range(6):
            px, pz = self.turn(fx, fz, k * TAU / 6)
            self.add(TEPAL, o, px, fy, pz, L, L * 0.155, 0, (0.40, -0.40, 0.0, 0.10), c0, M_LILY,
                     lin(196, 172, 84), (t0, 0.40, t0, 0.5), L * L * 0.22)
        self.todo.append((o, axis, {"rad": 0.012, "gid": gid, "span": (len(self.rows) - 6, len(self.rows))}))

    def rose(self, o, d):
        rng = self.rng
        axis = unit(d + [0, 0.25, 0] + rng.normal(0, 0.12, 3))
        R = rng.uniform(0.34, 0.44)
        rnd, best = np.random.default_rng(int(abs(o[0]) * 1e4) + 7), None
        for k in range(400):                                 # a spot and size that don't cut into lily petals
            w = k / 400
            o2 = o + (rnd.normal(0, 0.02 + 0.16 * w, 3) - d * rnd.uniform(0, 0.30) * w) * (k > 0)
            R2 = R * (1 - rnd.uniform(0, 0.24) * w)
            c, rad = o2 + axis * 0.34 * R2, 0.94 * R2
            cut_ = (((self.petals - c) ** 2).sum(1) < rad * rad).sum()
            hit = sum(max(0.0, rad + 0.86 * b - np.linalg.norm(c - a)) for a, b in self.balls)
            cost = cut_ + 60 * hit + 12 * np.linalg.norm(o2 - o) + 20 * (R - R2)
            if best is None or cost < best[0]:
                best = (cost, o2, R2, cut_, c, rad)
        _, o, R, cut_, c, rad = best
        self.stat("rose", cut_ == 0)
        self.balls.append((c, rad * 0.92))
        gid = self.sprout(o)
        fx, fy, fz = self.frame(axis, rng.uniform(0, TAU))
        t0 = float(self.t_at(o[1]))
        n = 19
        base = rng.normal((42, 2, 13), (7, 1, 3)).clip(0, 255)
        for k in range(n):
            q = k / (n - 1)
            self.add(ROSE, o, fx, fy, fz, R, 0, k * 2.39996 + rng.normal(0, 0.16),
                     (q, rng.uniform(0, TAU), rng.uniform(0.75, 1.25), 1.85 - 0.85 * q),
                     np.array(lin(*base)) * rng.uniform(0.85, 1.15), M_ROSE, lin(116, 8, 30),
                     (t0 + 0.12 * q, 0.35, t0 + 0.25, 0.9), R * R * (0.16 + 0.42 * q))
        self.todo.append((o - axis * 0.05, axis, {"rad": 0.022, "gid": gid}))

    def berries(self, o, d):
        """berry twig: dark wine berries on thin stalks; a berry that touches a petal moves to a free direction"""
        rng = self.rng
        own = np.random.default_rng(int(abs(o[0] * 1e4)))
        t0 = float(self.t_at(o[1]))
        self.sprout(o)
        self.stem(o, unit(d + [0, 0.5, 0]), 0.010, (70, 44, 30), foot=False)
        for _ in range(8):
            v = unit(d + [0, 0.5, 0] + rng.normal(0, 0.75, 3))
            q = o + rng.normal(0, 0.02, 3)
            L = rng.uniform(0.08, 0.19)
            z = rng.uniform(0.060, 0.080)
            for k in range(60):
                fx, fy, fz = self.frame(v)
                tip = q + (fx * 0.28 + fy * 0.94) * L
                free = self.gap((tip + v * 0.015)[None]).min() > 0.065
                if free:
                    break
                v, L = unit(d + [0, 0.5, 0] + own.normal(0, 0.95, 3)), own.uniform(0.08, 0.24)
            self.n_berry = getattr(self, "n_berry", np.zeros(2, int)) + [free, 1]
            if not free:
                rng.random(2)                                # keep the random stream aligned so the rest of the bouquet stays the same
                continue
            self.add(TUBE, q, fx, fy, fz, L, 0, 0, (0.0, 0.5, 0.0045, 0), lin(70, 44, 30), M_STAMEN,
                     lin(80, 50, 34), (t0, 0.3, 0, 1), 0.004)
            self.add(TUBE, tip - v * 0.02, fx, fy, fz, z, 0, 0, (0.0, 0.0, z * 0.44, 1), lin(66, 4, 16), M_BERRY,
                     lin(140, 20, 34), (t0 + 0.1, 0.3, 0, 1), 0.010)

    def foliage(self):
        """narrow curved leaves; the tip turns into a spiral tendril, like on a real flame lily"""
        rng = self.rng
        for i in range(58):
            low = i < 22
            az = rng.uniform(0, TAU)
            el = math.radians(rng.uniform(-30, 10) if low else rng.uniform(0, 78))
            d = np.array([math.cos(el) * math.cos(az), math.sin(el), math.cos(el) * math.sin(az)])
            if low:
                y = rng.uniform(-1.05, -0.25)
                r0 = 0.10 + 0.26 * (y + 1.42)
                o = np.array([r0 * math.cos(az), y, r0 * math.sin(az)])
            else:
                o = DOME_C + d * np.array([0.60, 0.80, 0.60])
            L = rng.uniform(0.62, 1.05) * (0.85 if low else 1.0)
            best = None
            for k in range(50):                              # a direction and bend that miss the flowers
                F = self.frame(unit(d + [0, 0.55, 0] + rng.normal(0, 0.2 + 0.012 * k, 3)), rng.uniform(0, TAU))
                b0, b1 = math.radians(rng.uniform(0, 20)), math.radians(rng.uniform(45, 105))
                x = (np.arange(20) + 0.5) / 20
                an = b0 + (b1 - b0) * x ** 1.2
                pts = o + (np.cumsum(np.sin(an)) * L / 20)[:, None] * F[0] + (np.cumsum(np.cos(an)) * L / 20)[:, None] * F[1]
                g = self.gap(pts[5:] if not low else pts).min()
                if best is None or g > best[0]:
                    best = (g, F, b0, b1)
                if g > 0.07:
                    break
            g, (fx, fy, fz), b0, b1 = best
            self.stat("leaf", g > 0.035)
            if g < 0.0:
                continue
            self.sprout(o)
            t0 = float(self.t_at(o[1])) + 0.08
            self.add(LEAF, o, fx, fy, fz, L, L * rng.uniform(0.060, 0.095), rng.uniform(0, TAU),
                     (b0, b1,
                      rng.uniform(4.0, 8.0) * rng.choice((-1, 1)), rng.normal(0, 0.5)),
                     lin(*rng.normal((30, 50, 30), 6).clip(0, 255)), M_LEAF, lin(84, 100, 52),
                     (t0, 0.4, t0, 0.8), L * L * 0.22)

    def tie(self):
        """the tie: silk ribbon wrapped a few times, with long wavy ends"""
        rng = self.rng
        self.gid = 0
        c0, c1 = lin(74, 4, 16), lin(150, 60, 40)
        t0 = float(self.t_at(-1.45))
        for i, y in enumerate((-1.512, -1.474, -1.434, -1.396, -1.356)):
            self.add(KNOT, (0, y, 0), *np.eye(3), 0.150 + 0.003 * (i % 2), 0.0255, i * 1.3, (0.007, 0, 0, 0), c0,
                     M_SATIN, c1, (t0, 0.35, 0, 1), 0.12)
        self.add(KNOT, (0, -1.434, 0), *np.eye(3), 0.158, 0.027, 0.9, (0.060, 0, 0, 0), c0,
                 M_SATIN, c1, (t0 + 0.05, 0.35, 0, 1), 0.12)      # last wrap, crossing over the top
        a = math.pi / 2 - Spin()(5.0) + 0.35
        for da, out, drop, w, amp in ((-0.10, 0.30, -0.86, 0.052, 0.10), (0.35, 0.40, -0.70, 0.046, -0.12),
                                      (0.15, 0.16, -0.52, 0.038, 0.07)):
            f = np.array([math.cos(a + da), 0, math.sin(a + da)])
            r = np.array([-f[2], 0, f[0]])
            k = self.TIE + f * 0.155
            self.add(RIBBON, k, f * 0.16 + [0, 0.02, 0], f * 0.10 + r * amp * 2.2 + [0, drop * 0.55, 0],
                     f * 0.12 + r * out * math.copysign(1, amp) + [0, drop, 0], 1.2, w, rng.uniform(0, TAU),
                     (0, amp, 0, 0), c0, M_SATIN, c1, (t0 + 0.15, 0.4, 0, 1), 0.30)


# --------------------------------------------------------------- sway
class Sway:
    """Flexibility of the bouquet: simulated once, gives a time table per patch (xyz: tip of the stem, w: petal angle).

    Stem: a damped spring clamped at the tie; longer stems are slower. Petal: a second spring that
    feels the flower's acceleration and the air along its own normal, so it lags behind the stem.
    All forces come from the scene; there is no random jitter.
    """
    HZ, STEP, PRE = 120, 240, 4.0
    AIR = 0.62                                            # strength of the air flow (units/s²)

    def air(self, x, t):
        """air acceleration at x (world): slow gusts that pass over the bouquet like a wave"""
        a = np.zeros_like(x)
        for f, g, k, ph in ((0.21, 1.0, (1.1, 0.5, 0.4), 0.4), (0.37, 0.7, (-0.6, 0.9, 1.0), 2.1),
                            (0.63, 0.45, (1.5, -0.7, 0.6), 4.0), (1.05, 0.25, (-1.2, 1.4, 1.1), 1.2)):
            w = TAU * f * t - x @ np.array(k) + ph
            a += g * np.stack([np.sin(w), 0.22 * np.sin(1.3 * w + 1), 0.7 * np.cos(w * 0.9 + ph)], 1)
        return a * self.AIR

    def __init__(self, bq, spin):
        R = bq.data.astype(float)
        n, kd, gid = len(R), R[:, 3].astype(int), R[:, 33].astype(int)
        A = np.array(bq.anchor)
        arm = A - bq.TIE
        ln = np.linalg.norm(arm, axis=1)
        up = arm / ln[:, None]
        rnd = np.random.default_rng(77)
        om = TAU * np.clip(1.25 * 1.9 / ln, 0.95, 2.1) * rnd.uniform(0.93, 1.07, len(A))      # stem frequency
        rib = np.nonzero((kd == RIBBON))[0]
        # face normal of the petals (local): points into the flower at mid angle
        mid = 0.5 * (R[:, 16] + R[:, 17])
        nrm = np.cos(mid)[:, None] * R[:, 4:7] - np.sin(mid)[:, None] * R[:, 8:11]
        rose = kd == ROSE
        nrm[rose] = R[rose, 8:11]
        bud = (kd == TEPAL) & (R[:, 18] == 0)
        f0, gain = np.ones(n) * 3.0, np.zeros(n)
        for m, lo, hi, g in ((kd == TEPAL, 1.7, 2.5, 13.0), (kd == LEAF, 1.1, 1.8, 11.0), (kd == TUBE, 2.8, 3.6, 8.0)):
            f0[m], gain[m] = rnd.uniform(lo, hi, m.sum()), g
        f0[rose], gain[rose] = 2.2 + 0.05 * (gid[rose] % 7), 4.0
        gain[bud] = 1.5
        gain[(kd == TUBE) & (R[:, 19] > 0.5)] = 0                                    # berries
        wp = TAU * f0
        hero = np.nonzero((kd == TEPAL) & (np.linalg.norm(R[:, :3] - bq.hero, axis=1) < 0.16))[0]
        self.hero_gid = int(gid[hero[0]])
        tang = np.stack([-A[:, 2], 0 * ln, A[:, 0]], 1)
        tang /= np.linalg.norm(tang, axis=1, keepdims=True) + 1e-9                   # direction the sparks turn in
        t_pass = T_HIT + (np.clip(A[:, 1], Y_LOW, Y_TOP) - Y_LOW) / (Y_TOP - Y_LOW) * (T_RISE - T_HIT)
        near = np.exp(-((A - bq.hero) ** 2).sum(1) / 0.55 ** 2)
        D, V = np.zeros_like(A), np.zeros_like(A)
        E, W = np.zeros((len(rib), 3)), np.zeros((len(rib), 3))
        q, v = np.zeros(n), np.zeros(n)
        dt = 1 / self.STEP
        every = self.STEP // self.HZ
        frames = int(T_END * self.HZ) + 2
        self.tab = np.zeros((frames, n, 4), np.float32)
        tipx = bq.TIE + np.array([0, -0.6, 0.2])
        for k in range(-int(self.PRE * self.STEP), (frames - 1) * every + 1):
            t = k * dt
            th = spin(min(max(t, 0), T_END))
            a = rot_y(self.air(rot_y(A + D, th), t), -th)
            a += tang * (1.5 * np.exp(-((t - t_pass - 0.15) / 0.34) ** 2))[:, None]          # wind of the passing spark
            ag = a[gid]                                                              # the air a petal feels
            a = a - bq.hero_axis * (near * 2.6 * math.exp(-((t - T_DIVE) / 0.13) ** 2))[:, None]  # the dive pushes the stem
            F = a - (om ** 2)[:, None] * D - (2 * 0.17 * om)[:, None] * V
            F -= up * (F * up).sum(1, keepdims=True)                                # stems don't stretch, they only move sideways
            F[0] = 0
            V += F * dt
            D += V * dt
            push = (ag * nrm).sum(1) * gain - 1.3 * (F[gid] * nrm).sum(1)
            acc = push - wp ** 2 * q - 2 * 0.15 * wp * v
            for b in BEATS:
                acc[hero] += 3.0 * math.exp(-((t - b - 0.14) / 0.09) ** 2)           # the heartbeat reaches the petals
            v += acc * dt
            q += v * dt
            ar = rot_y(self.air(np.repeat(tipx[None], len(rib), 0), t), -th) * [2.0, 0, 2.0]
            W += (ar - (TAU * 0.9) ** 2 * E - 2 * 0.13 * TAU * 0.9 * W) * dt
            E += W * dt
            if k >= 0 and k % every == 0:
                f = k // every
                self.tab[f, :, :3] = D[gid]
                self.tab[f, :, 3] = q
                self.tab[f, rib, :3] = E
        an = np.nonzero(kd == ANTHER)[0]
        self.tab[:, an, 3] = self.tab[:, an - 1, 3]                                  # the anther stays on the end of its filament
        self.tab[:, :, 3] = 0.20 * np.tanh(self.tab[:, :, 3] / 0.20)                  # soft limit: no hard stop
        self.n, self.gid, self.kd = n, gid, kd

    def head(self, t):
        """current offset of the hero lily (local)"""
        i = int(np.nonzero(self.gid == self.hero_gid)[0][0])
        x = min(max(t, 0) * self.HZ, len(self.tab) - 1.001)
        f = int(x)
        return self.tab[f, i, :3] * (1 - x + f) + self.tab[f + 1, i, :3] * (x - f)


# --------------------------------------------------------------- path of the sparks
class Sparks:
    """World-space path of the two sparks, a 240 Hz table. Periodic in time (T_END)."""
    HZ = 240

    def __init__(self, hero, spin):
        n = int(T_END * self.HZ)
        t = np.arange(n) / self.HZ
        self.tab = np.zeros((2, n, 4), np.float32)
        hit = np.array([0.0, -1.42, 0.42])
        for k in range(2):
            sgn = 1 if k == 0 else -1
            S = np.array([0.36 * sgn, -1.42 + 0.24 * sgn, 0.42])         # first frame
            V = np.array([-0.45 * sgn, -1.5 * sgn, 0.0])                # velocity in the first frame
            p = np.zeros((n, 3))
            # into the collision
            m = t < T_HIT
            p[m] = self.hermite(t[m] / T_HIT, S, V * T_HIT, hit, np.array([-2.6 * sgn, 0.5 * sgn, 0]) * T_HIT)
            # spiral: the radius follows the cone
            m = (t >= T_HIT) & (t < T_DIVE)
            x = (t[m] - T_HIT) / (T_RISE - T_HIT)
            y = Y_LOW + (Y_TOP - Y_LOW) * x
            y = np.where(x < 0.12, hit[1] + (y - hit[1]) * sm(x / 0.12), y)
            y = np.where(x > 1, Y_TOP, y)
            ph = PHI0 + OMEGA * (t[m] - T_HIT) + k * math.pi
            r = np.interp(y, [-2.0, -1.4, 0.4, 1.0, 1.95], [0.62, 0.50, 1.72, 1.80, 0.85]) * sm(x / 0.10)
            q = np.stack([r * np.cos(ph), y, r * np.sin(ph)], 1)
            q += (hit - np.array([0, hit[1], 0])) * (1 - sm(x / 0.10))[:, None]
            # dive into the heart
            hw = np.stack([rot_y(hero, spin(tt)) for tt in t[m]])
            e = sm((t[m] - (T_RISE - 0.15)) / (T_DIVE - T_RISE + 0.15))[:, None] ** 1.3
            p[m] = q * (1 - e) + hw * e
            # inside
            m = (t >= T_DIVE) & (t < T_OUT)
            p[m] = np.stack([rot_y(hero, spin(tt)) for tt in t[m]])
            # out of the ash: leave the center, turn, head for each other again
            m = t >= T_OUT
            A = np.array([0.0, -1.30, 0.1])
            B = np.array([-0.62 * sgn, -1.52 - 0.34 * sgn, 0.10])
            C = np.array([0.45 * sgn, -1.42 + 0.70 * sgn, 0.36])
            p[m] = self.catmull(t[m], [T_OUT, *(T_OUT + np.array([0.394, 0.770]) * (T_END - T_OUT)), T_END], [A, B, C, S],
                                [np.array([-0.8 * sgn, 0.2, 0]), None, None, V])
            inten = np.where(t < T_DIVE, 1.0, 0.0)
            inten *= 1 - sm((t - (T_DIVE - 0.06)) / 0.06)
            inten = np.maximum(inten, sm((t - T_OUT) / 0.45) * (t >= T_OUT))
            self.tab[k, :, :3] = p
            self.tab[k, :, 3] = inten
        self.n = n

    @staticmethod
    def hermite(x, p0, m0, p1, m1):
        x = np.asarray(x)[:, None]
        return ((2 * x ** 3 - 3 * x ** 2 + 1) * p0 + (x ** 3 - 2 * x ** 2 + x) * m0 +
                (-2 * x ** 3 + 3 * x ** 2) * p1 + (x ** 3 - x ** 2) * m1)

    @classmethod
    def catmull(cls, t, ts, ps, vs):
        vs = list(vs)
        for i in range(1, len(ts) - 1):
            if vs[i] is None:
                vs[i] = (ps[i + 1] - ps[i - 1]) / (ts[i + 1] - ts[i - 1])
        out = np.zeros((len(t), 3))
        for i in range(len(ts) - 1):
            m = (t >= ts[i]) & (t <= ts[i + 1])
            d = ts[i + 1] - ts[i]
            out[m] = cls.hermite((t[m] - ts[i]) / d, ps[i], vs[i] * d, ps[i + 1], vs[i + 1] * d)
        return out

    def at(self, k, t):
        x = (t % T_END) * self.HZ
        i = int(x) % self.n
        f = x - int(x)
        return self.tab[k, i] * (1 - f) + self.tab[k, (i + 1) % self.n] * f


# --------------------------------------------------------------- camera
class Camera:
    """A camera that never stops between keys (Hermite). The target slides from the scene center to the hero lily."""
    #    t     target y  distance  elevation°  azimuth°  hero lily weight
    KEYS = ((0.00, -1.42, 4.3, 4, 0, 0.0),
            (0.50, -1.30, 4.7, 5, 1, 0.0),
            (1.40, -0.80, 9.8, 19, 8, 0.0),
            (3.40, -0.30, 12.6, 15, 30, 0.0),
            (4.10, -0.28, 12.0, 15, 38, 0.0),
            (7.60, 0.05, 4.4, 20, 32, 0.97),
            (9.00, 0.05, 3.6, 22, 28, 1.0),
            (9.80, 0.05, 4.1, 21, 21, 0.95),
            (11.2, 0.22, 12.4, 13, 2, 0.0),
            (12.4, -0.35, 11.0, 9, -2, 0.0),
            (T_END, -1.42, 4.3, 4, 0, 0.0))

    def __init__(self, hero, spin):
        self.hero, self.spin = hero, spin
        K = np.array(self.KEYS, float)
        K[:, 2] = np.log(K[:, 2])
        self.ts, self.v = K[:, 0], K[:, 1:]
        n = len(K)
        m = np.zeros_like(self.v)
        d = np.diff(self.v, axis=0) / np.diff(self.ts)[:, None]
        for i in range(1, n - 1):                    # monotone Hermite: no overshoot
            a, b = d[i - 1], d[i]
            m[i] = np.where(a * b > 0, 2 * a * b / np.where(a + b == 0, 1, a + b), 0)
        m[0] = m[-1] = 0.5 * d[0]                    # same speed on both sides of the loop seam
        self.m = m

    def __call__(self, t):
        i = int(np.clip(np.searchsorted(self.ts, t, "right") - 1, 0, len(self.ts) - 2))
        dt = self.ts[i + 1] - self.ts[i]
        x = (t - self.ts[i]) / dt
        y, ld, el, az, w = Sparks.hermite([x], self.v[i], self.m[i] * dt, self.v[i + 1], self.m[i + 1] * dt)[0]
        tgt = np.array([0, y, 0]) * (1 - w) + rot_y(self.hero, self.spin(t)) * w
        el, az = math.radians(el), math.radians(az)
        d = math.exp(ld)
        eye = tgt + d * np.array([math.sin(az) * math.cos(el), math.sin(el), math.cos(az) * math.cos(el)])
        return eye, tgt


def look_at(eye, tgt, up=(0, 1, 0)):
    f = unit(np.asarray(tgt) - eye)
    s = unit(np.cross(f, up))
    u = np.cross(s, f)
    M = np.eye(4)
    M[0, :3], M[1, :3], M[2, :3] = s, u, -f
    M[:3, 3] = -M[:3, :3] @ eye
    return M


SHIFT = 0.07                            # vertical lens shift: moves the picture up by 67 px


def perspective(fov, asp, n, f):
    k = 1 / math.tan(math.radians(fov) / 2)
    M = np.zeros((4, 4))
    M[0, 0], M[1, 1] = k / asp, k
    M[2, 2], M[2, 3], M[3, 2] = (f + n) / (n - f), 2 * f * n / (n - f), -1
    M[1, 2] = -SHIFT
    return M


def ortho(r, n, f):
    M = np.eye(4)
    M[0, 0] = M[1, 1] = 1 / r
    M[2, 2], M[2, 3] = -2 / (f - n), -(f + n) / (f - n)
    return M


# --------------------------------------------------------------- GLSL
COMMON = """
#version 430
#define PI 3.14159265
#define TAU 6.2831853
struct Patch { vec4 o, ax, ay, az, prm, c0, c1, tm, ex; };
layout(std430, binding=0) readonly buffer Patches { Patch P[]; };
layout(std430, binding=1) readonly buffer Path { vec4 path[]; };
layout(std430, binding=2) readonly buffer SwayB { vec4 sway[]; };     // per patch: tip of the stem (xyz), petal angle (w)
uniform int NP; uniform float SHZ, LIVE;
uniform vec2 BEAT;
uniform float TLIGHT, T, TH, HITT, RISE, OMG, PH0, TH0, SPN, YLO, YHI, TBURN, TEND;
uniform vec3 HERO, DOME;

float h11(float p){ p=fract(p*.1031); p*=p+33.33; p*=p+p; return fract(p); }
float h21(vec2 p){ vec3 q=fract(vec3(p.xyx)*.1031); q+=dot(q,q.yzx+33.33); return fract((q.x+q.y)*q.z); }
vec3 h31(float p){ vec3 q=fract(vec3(p)*vec3(.1031,.1030,.0973)); q+=dot(q,q.yzx+33.33);
  return fract((q.xxy+q.yzz)*q.zyx); }
float h3(vec3 p){ p=fract(p*.1031); p+=dot(p,p.zyx+31.32); return fract((p.x+p.y)*p.z); }
float vn(vec3 p){ vec3 i=floor(p), f=fract(p); f=f*f*(3.-2.*f);
  return mix(mix(mix(h3(i),h3(i+vec3(1,0,0)),f.x),mix(h3(i+vec3(0,1,0)),h3(i+vec3(1,1,0)),f.x),f.y),
             mix(mix(h3(i+vec3(0,0,1)),h3(i+vec3(1,0,1)),f.x),mix(h3(i+vec3(0,1,1)),h3(i+vec3(1,1,1)),f.x),f.y),f.z); }
float sst(float a,float b,float x){ return smoothstep(a,b,x); }
vec3 rotY(vec3 p,float a){ float c=cos(a),s=sin(a); return vec3(c*p.x-s*p.z,p.y,s*p.x+c*p.z); }

// midline: a curve whose angle to the axis goes phi0 -> phi1. returns (outward, along the axis, angle)
vec3 spine(float L,float p0,float p1,float s,float pw){
  vec2 q=vec2(0); const int N=10; float ds=s/float(N);
  for(int i=0;i<N;i++){ float a=mix(p0,p1,pow((float(i)+.5)*ds,pw)); q+=vec2(sin(a),cos(a))*ds; }
  return vec3(q*L, mix(p0,p1,pow(max(s,1e-4),pw)));
}

float bloomOf(Patch p){ float x=clamp((T-p.tm.z)/p.tm.w,0.,1.);
  float e=1.-pow(1.-x,3.); return e + .10*sin(x*PI)*x; }

float tepW(Patch p,float s){                        // petal width: narrow for buds; wide with a short sharp tip for open lilies
  if(p.prm.z==0.) return 3.15*pow(s+.012,.74)*pow(max(1.-s,0.),.98);
  return 2.77*pow(s+.010,.66)*pow(max(1.-s,0.),.80); }

// surface: patch + (s, u) -> bouquet space. s: 0..1 along, u: -1..1 across
// FLEX: current bend of the petal (rad)
vec3 surf0(Patch p, float s, float u, float b, float FLEX){
  int k=int(p.o.w+.5);
  vec3 o=p.o.xyz, ax=p.ax.xyz, ay=p.ay.xyz, az=p.az.xyz;
  float L=p.ax.w, Wd=p.ay.w, ph=p.az.w;
  if(k==0){                                         // lily petal
    float p0=mix(.42,p.prm.x,b)+.30*FLEX, p1=mix(-.42,p.prm.y,b)+1.35*FLEX;
    vec3 c=spine(L*mix(.82,1.,b),p0,p1,s,1.35);
    float w=Wd*tepW(p,s)*mix(.50,1.,b);
    vec2 n=vec2(cos(c.z),-sin(c.z));                // normal in the plane (outward, axis)
    float sd=u>0.?1.:-1., au=abs(u);
    float am=.6+.7*sin(3.1*s+ph*2.+sd);             // strength of the ruffle changes along the petal
    float env=sst(.22,.62,s)*(1.-.75*sst(.72,1.,s))*b*p.prm.z/3.;
    float f=TAU*p.prm.z*s+ph+sd*1.1+.9*sin(4.*s+ph);
    float off=env*am*L*(.060*sin(f)*pow(au,1.8)+.011*sin(f*2.7+ph*3.)*pow(au,3.));
    off+=w*mix(.55,p.ex.w>.5?.16:-.34,b)*-u*u - .13*w*exp(-pow(u/.10,2.))*(1.-.6*s);                     // groove and midrib
    float lat=w*u+env*am*.016*L*cos(f)*au;
    float tw=p.prm.w*s*s*b+1.1*FLEX*sin(ph)*s;       // slight twist
    vec2 q=c.xy+n*(off*cos(tw)+lat*sin(tw))+vec2(.015,0.);
    return o+ax*q.x+ay*q.y+az*(lat*cos(tw)-off*sin(tw)+.16*p.prm.w*L*s*s*b);
  }
  if(k==4){                                         // narrow leaf; the tip is a spiral tendril
    float x=min(s/.74,1.), y=max(s-.74,0.)/.26;
    vec3 c=spine(L,p.prm.x+.3*FLEX,p.prm.y+1.3*FLEX,min(s,.74),1.2);
    vec2 q=c.xy; float a0=c.z; const int N=14; float ds=y/float(N)*L*.34;
    for(int i=0;i<N;i++){ float g=(float(i)+.5)/float(N)*y; a0=c.z+p.prm.z*g*g; q+=vec2(sin(a0),cos(a0))*ds*(1.-.55*g); }
    float w=Wd*2.2*pow(x+.01,.6)*pow(max(1.-x,0.),.8)+.0035;
    vec2 n=vec2(cos(a0),-sin(a0));
    float tw=p.prm.w*s*1.4, off=.45*w*u*u+.10*w*sin(9.*s+ph)*u, lat=w*u;
    q+=n*(off*cos(tw)+lat*sin(tw));
    return o+ax*q.x+ay*q.y+az*(lat*cos(tw)-off*sin(tw)+.10*L*p.prm.w*s*s);
  }
  if(k==8){                                         // stem: cubic Bezier tube
    float i=1.-s; vec3 q=3.*i*i*s*ax+3.*i*s*s*ay+s*s*s*az;
    vec3 d=normalize(3.*i*i*ax+6.*i*s*(ay-ax)+3.*s*s*(az-ay)+vec3(1e-4));
    vec3 e1=normalize(cross(d,vec3(.31,.1,.94))), e2=cross(d,e1);
    float a=u*PI, r=mix(p.prm.x,p.prm.y,s)*(1.+.10*sin(s*23.+ph)+.07*cos(3.*a));
    if(p.prm.z>.5) q+=d*cos(a)*r*1.5*sst(.9,.984,s)*(1.-sst(.984,1.,s));                 // end cut at an angle
    if(p.prm.z>.5) r*=1.-clamp((s-.985)/.015,0.,1.);
    return o+q+(e1*cos(a)+e2*sin(a))*r;
  }
  if(k==1||k==2){                                   // filament / anther
    float p0=mix(.03,p.prm.x,b)+.3*FLEX, p1=mix(.02,p.prm.y,b)+1.2*FLEX, LL=L*mix(.55,1.,b);
    if(k==1){
      vec3 c=spine(LL,p0,p1,s,.8);
      float a=u*PI, r=p.prm.z*(1.-.35*s)*sqrt(max(0.,1.-pow(abs(2.*s-1.),14.)));
      if(p.prm.w>.5) r=p.prm.z*sqrt(max(0.,1.-pow(2.*s-1.,2.)));
      else if(p.prm.z>.02) r=p.prm.z*sqrt(max(0.,1.-pow(2.*s-1.,2.)))*(1.+.12*cos(3.*a));
      vec2 n=vec2(cos(c.z),-sin(c.z));
      return o+ax*(c.x+n.x*cos(a)*r)+ay*(c.y+n.y*cos(a)*r)+az*sin(a)*r;
    }
    vec3 c=spine(LL,p0,p1,1.,.8);
    vec2 tg=vec2(sin(c.z),cos(c.z)), n=vec2(cos(c.z),-sin(c.z));
    float a=u*PI, x=(2.*s-1.);
    float r=Wd*.20*sqrt(max(0.,1.-x*x))*mix(.7,1.,b);
    vec3 T3=ax*tg.x+ay*tg.y, N3=ax*n.x+ay*n.y;
    if(p.prm.w>.5){ float rs=Wd*.62*sqrt(max(0.,1.-x*x))*(1.+.22*cos(3.*a));       // three-lobed stigma
      return o+ax*c.x+ay*c.y+T3*x*Wd*.55+(N3*cos(a)+az*sin(a))*rs; }
    vec3 dir=normalize(az*cos(ph)+N3*sin(ph)*.6+T3*.25);
    vec3 e1=normalize(cross(dir,N3)), e2=cross(dir,e1);
    return o+ax*c.x+ay*c.y+dir*x*Wd*mix(.6,1.,b)+N3*(-.10*Wd*x*x)+e1*cos(a)*r+e2*sin(a)*r*1.15;
  }
  if(k==3){                                         // rose: cupped petals with the lip curled outward
    float q=p.prm.x, sp=p.prm.w, rr=p.prm.y, open=mix(.35,1.,b), au=abs(u);
    float ss=s*(1.-.13*pow(au,3.)-.04*au+.025*sin(4.*u+rr)*q);
    float A=mix(.30,1.45,q), B=mix(-.24,.16,q)*open+.5*q*FLEX;
    float C=mix(.10,2.3,pow(q,1.3))*p.prm.z*open*(1.+.45*u*u*sin(rr)+.25*sin(2.6*u+rr*2.));
    vec2 c=vec2(.010+.045*q,0); const int N=14; float ds=ss/float(N);
    float reach=L*mix(.98,1.30,q);
    for(int i=0;i<N;i++){ float x=(float(i)+.5)*ds;
      float a=A*(1.-x)*(1.-x)+B+C*smoothstep(.66,1.,x)*smoothstep(.66,1.,x); c+=vec2(sin(a),cos(a))*ds*reach; }
    float a=ph+u*sp*(.75+.25*s);
    c.x+=.055*L*u*(1.+q)+.030*L*q*sin(2.3*u+rr)*s*s+.010*L*q*sin(7.*u+rr*3.)*pow(s,5.);
    c.y+=.035*L*q*sin(3.1*u+rr*1.7)*s*s;
    return o+(ax*cos(a)+az*sin(a))*c.x+ay*(c.y-.13*L*q);
  }
  if(k==6){                                         // ribbon: cubic Bezier, width mostly along +y
    if(p.prm.x<.5) s*=1.-.07*(1.-abs(u));
    float sw=p.prm.y*sin(TAU*1.15*s+ph)*s;
    float i=1.-s; vec3 a=ax,b2=ay,c=az;
    vec3 q=3.*i*i*s*a+3.*i*s*s*b2+s*s*s*c;
    vec3 d=normalize(3.*i*i*a+6.*i*s*(b2-a)+3.*s*s*(c-b2)+vec3(1e-4));
    vec3 f=normalize(vec3(o.x,0.,o.z)), nn=normalize(cross(d,f)+1e-4);
    vec3 wd=normalize(p.prm.x>.5?f*.62-nn*.78*sign(dot(nn,-q)+1e-4)*sst(0.,.2,s)*sst(1.,.8,s):nn+f*1.1*sin(5.5*s+ph));
    float w=Wd*mix(.45,1.,sst(0.,.25,s))*(p.prm.x>.5?mix(.45,1.,sst(1.,.75,s)):1.);
    return o+q+wd*w*u+f*(.02*sin(9.*s)*u+.35*sw)+cross(f,vec3(0,1,0))*sw*.8;
  }
  float a=u*PI;                                     // knot band
  float y=(s-.5)*2.*Wd, r=L*(1.-.030*pow(abs(2.*s-1.),2.))+.0018*sin(a*11.+ph*5.);
  return o+vec3(r*cos(a),y+p.prm.x*sin(a+ph),r*sin(a));
}

vec4 swayAt(int id,float t){ float x=clamp(t,0.,TEND)*SHZ; int f=int(x); return mix(sway[f*NP+id],sway[(f+1)*NP+id],fract(x))*LIVE; }
// surface + sway: the stem leans more toward the tip, the head turns with it, petal tips lag behind
vec3 surf(Patch p, float s, float u, float b){
  int k=int(p.o.w+.5), id=int(p.ex.x+.5);
  if(k==6){ vec3 q=surf0(p,s,u,b,0.); return q+swayAt(id,T-.30*s).xyz*s*s; }         // ribbon: the wave travels to the end
  vec4 w=swayAt(id,(k==0||k==4)?T-.075*s:T);
  vec3 q=surf0(p,s,u,b,w.w);
  if(p.ex.y<.5) return q;
  vec3 r=q-vec3(0.,-1.42,0.); float x=length(r)/p.ex.z, g=x<1.?x*x:2.*x-1.;
  vec3 d=w.xyz*g; return q+d-normalize(r+1e-5)*dot(d,d)/(2.*length(r)+1e-3);       // keeps the length
}

// first time a spark passes this angle and height
float passTime(vec3 q){
  float ts=HITT+clamp((q.y-YLO)/(YHI-YLO),0.,1.)*(RISE-HITT);
  float a=atan(q.z,q.x);
  float lead=PH0+OMG*(ts-HITT)-(TH0+SPN*ts);
  return ts+mod(a-lead,PI)/(OMG-SPN);
}
float birthOf(Patch p, float s, float u, float h){
  int k=int(p.o.w+.5);
  if(k==8) return passTime(surf0(p,s,u,1.,0.))+p.tm.y*h*h+.03*p.prm.x+(p.prm.z>.5?.45:0.);   // the stem ends show up once the flash fades
  float lag=passTime(p.o.xyz)-(HITT+clamp((p.o.y-YLO)/(YHI-YLO),0.,1.)*(RISE-HITT));
  return p.tm.x+lag*.6+p.tm.y*(.55*s+.6*h);
}
// when the light wave reaches this point, and the brightness at that moment (the front is brighter, then steady)
float lightAt(vec3 q){ return TLIGHT+.60*length(q-HERO); }
// heartbeat: a warm wave that travels distance d from the heart (two beats, each with a small aftershock)
float beat(float d){ float o=0.; for(int i=0;i<2;i++){ float w=T-BEAT[i]-.42*max(d,0.);
    o+=exp(-pow(w/.085,2.))+.5*exp(-pow((w-.24)/.10,2.)); } return o*exp(-1.1*max(d,0.)); }
float lightOf(vec3 q,float h){ float g=T-lightAt(q)-.40*h; if(g<0.) return 0.;
  return sst(0.,.95,g)*(1.+.75*beat(length(q-HERO)-.25))*mix(1.,.42,sst(.55,1.9,length(q-HERO))); }  // flowers further away are dimmer
// when the burning front gets here: outward from the heart of the hero lily, petal edges first
float burnOf(vec3 q, float s, float u, int k){
  float d=length(q-HERO);
  float t=TBURN+1.42*sqrt(max(d,0.))*(1.-.04*d);
  t+=.42*(vn(q*5.5)-.5)+.20*(vn(q*17.)-.5)+.07*(vn(q*46.)-.5);
  if(k==0||k==4) t-=.22*pow(abs(u),2.)*sst(.1,.4,s)+.10*s-.12;
  return t;
}
vec3 fireCol(float h){ // 0 dark ember .. 1 white gold (linear)
  return mix(vec3(.55,.035,.004),mix(vec3(1.,.24,.025),vec3(1.,.66,.24),sst(.5,1.,h)),sst(0.,.55,h)); }
vec4 pathAt(int k,float t){ int n=path.length()/2; float x=mod(t,TEND)*float(n)/TEND; int i=int(x)%n;
  return mix(path[k*n+i],path[k*n+(i+1)%n],fract(x)); }
"""

MESH_VS = COMMON + """
uniform mat4 VP, LVP;
in vec2 g; in int pid;
out vec3 vL, vWpos, vN; out vec2 vSU; flat out int vP; out vec4 vSh;
void main(){
  Patch p=P[pid]; float s=g.x,u=g.y, b=bloomOf(p);
  vec3 q=surf(p,s,u,b);
  float e=.004, s1=s>.5?s-e:s+e, u1=u>0.?u-e:u+e;
  vec3 ds=(surf(p,s1,u,b)-q)*(s>.5?-1.:1.), du=(surf(p,s,u1,b)-q)*(u>0.?-1.:1.);
  vec3 n=cross(ds,du); n/=length(n)+1e-12;
  // pattern, light order and burning use the rest pose (vL), so they don't shimmer while it sways
  vL=surf0(p,s,u,b,0.); vWpos=rotY(q,TH); vN=rotY(n,TH); vSU=g; vP=pid;
  vSh=LVP*vec4(vWpos,1.); gl_Position=VP*vec4(vWpos,1.);
}"""

# grains on the surface: a hex grid over (s,u), sized in world units
GRAIN = """
uniform float CELLS;
vec4 grain(Patch p, vec2 su, out float px){            // cell id (xy), distance to its center, random
  int k=int(p.o.w+.5);
  vec2 m = k==3 ? vec2(p.ax.w*1.2,p.ax.w*(.35+.45*p.prm.x)) :
           k==7 ? vec2(.15,.7) : k==6 ? vec2(1.2,.075) : k==1 ? vec2(p.ax.w,.035) :
           k==2 ? vec2(.12,.05) : k==8 ? vec2(1.2,.05) : vec2(p.ax.w,p.ay.w*1.25);
  vec2 q=vec2(su.x,su.y)*m*CELLS; q.x*=1.1547;
  px=1./max(length(fwidth(q))*.7071,1e-4);
  float row=floor(q.x); q.y+=.5*mod(row,2.);
  vec2 id=vec2(row,floor(q.y)); vec2 f=vec2(q.x,q.y)-id-.5;
  return vec4(id,length(f),h21(id+vec2(p.c1.w*917.,p.c1.w*331.)));
}"""

SHADOW_FS = COMMON + GRAIN + """
in vec3 vL,vWpos,vN; in vec2 vSU; flat in int vP; in vec4 vSh;
void main(){ Patch p=P[vP]; float px; vec4 c=grain(p,vSU,px);
  if(T<birthOf(p,vSU.x,vSU.y,c.w)) discard;
  if(T>TBURN-.5 && T>burnOf(vL,vSU.x,vSU.y,int(p.o.w+.5))) discard; }"""

INK = """
// linear value that comes out of the FINAL_FS curve as this sRGB color
vec3 inv(vec3 y){ y=pow(clamp(y,0.,.985),vec3(2.2)); vec3 a=2.43*y-2.51,b=.59*y-.03,c=.14*y;
  return (-b-sqrt(max(b*b-4.*a*c,0.)))/(2.*a)/.92; }
vec3 hx(int h){ return vec3(float(h>>16&255),float(h>>8&255),float(h&255))/255.; }
"""

MESH_FS = COMMON + GRAIN + INK + """
in vec3 vL,vWpos,vN; in vec2 vSU; flat in int vP; in vec4 vSh;
uniform vec3 EYE, KEY, SPK0, SPK1; uniform vec2 SPKI;
uniform sampler2DShadow SHM;
layout(location=0) out vec4 frag; layout(location=1) out vec4 glow;
float shadow(vec3 n){
  vec3 c=vSh.xyz*.5+.5; float bias=.0012+.0022*(1.-abs(dot(n,KEY)));
  float s=0.; float r=.7;                                // fixed sampling so the tone steps don't flicker
  for(int i=0;i<24;i++){ float a=r+float(i)*2.39996, d=sqrt((float(i)+.5)/24.)*.0030;
    s+=texture(SHM,vec3(c.xy+vec2(cos(a),sin(a))*d,c.z-bias)); }
  return s/24.;
}
vec3 bump(vec3 N, vec3 q, float h){                  // normal from a height field (Mikkelsen)
  vec3 dx=dFdx(q), dy=dFdy(q), r1=cross(dy,N), r2=cross(N,dx); float det=dot(dx,r1);
  vec3 g=sign(det)*(dFdx(h)*r1+dFdy(h)*r2); return normalize(abs(det)*N-g); }
float streak(float u,float s,float id){              // fine veins along the petal
  float w=fwidth(u);                                 // veins thinner than a pixel melt into their average (no shimmer)
  return .55*mix(vn(vec3(u*17.,s*1.5,id*53.)),.5,sst(.25,.6,w*17.))+.30*mix(vn(vec3(u*41.,s*2.5,id*91.)),.5,sst(.25,.6,w*41.))
        +.15*mix(vn(vec3(u*95.,s*5.,id*17.)),.5,sst(.25,.6,w*95.)); }
// freckles: small matte dots lined up along the veins (m: petal size; su: for the row layout)
float freckles(vec2 m,float u,float rows,float step_,float dens,float id){
  float v=u*rows, r0=floor(v), o=0., aa=length(fwidth(m))*.6, lane=abs(dFdx(m.y))+abs(dFdy(m.y));
  float wr=m.y/(abs(u)<1e-3?1e-3*sign(u+1e-6):u)/rows;                 // actual width of a row at this point
  for(int y=-1;y<=1;y++){ float rw=r0+float(y); float ph=h11(rw*7.7+id*91.); float c0=floor(m.x/step_+ph);
    for(int x=-1;x<=1;x++){ float c=c0+float(x); vec3 q=h31(rw*31.7+c*173.3+id*613.); if(q.z>dens) continue;
      vec2 e=vec2(m.x-(c-ph+.5+(q.x-.5)*.7)*step_,(v-rw-.5-(q.y-.5)*.5)*wr);
      float rd=step_*mix(.11,.19,fract(q.z*57.3)); float d=length(e*vec2(.62,1.));
      o=max(o,(1.-smoothstep(rd*.55-aa,rd+aa,d))*min(1.,rd/(aa+1e-6))*mix(.65,1.,q.y)); } }
  return o; }
void main(){
  Patch p=P[vP]; int k=int(p.o.w+.5), m=int(p.c0.w+.5);
  float s=vSU.x,u=vSU.y,px; vec4 c=grain(p,vSU,px);
  float tb=birthOf(p,s,u,c.w), age=T-tb;
  if(age<0.) discard;
  float bt=1e3; if(T>TBURN-1.2) bt=burnOf(vL,s,u,k)-T;
  if(bt<0.) discard;

  vec3 V=normalize(EYE-vWpos), N=normalize(vN); if(dot(N,V)<0.) N=-N;
  vec3 col, emi=vec3(0); float au=abs(u), id=p.c1.w, hgt=0.; vec2 mt=vec2(0);

  // fine relief per material; it only bends the normal
  if(m==0){ mt=vec2(s*p.ax.w,u*p.ay.w*tepW(p,s));      // lily
    hgt=.0055*(streak(u,s,id)-.5)*(1.-.5*s)+.002*(vn(vec3(s*38.,u*9.,id*13.))-.5); }
  else if(m==1){ mt=vec2(s*p.ax.w*1.2,u*p.ax.w*(.12+.75*p.prm.x)*s); hgt=.004*(streak(u*1.4,s,id)-.5); }  // rose
  else if(m==2) hgt=.003*(streak(u*.8,s,id)-.5);       // leaf
  else if(m==4) hgt=.002*(streak(u*2.5,s*.6,id)-.5);   // ribbon
  else if(m==7) hgt=.002*vn(vec3(u*9.,s*14.,id*40.));  // stem
  else if(m==6) hgt=.0018*vn(vec3(s*40.,u*22.,id*60.));  // pollen

  // dew: a few drops on the roses; born with the surface, dries when the fire gets close
  if(m==1){
    vec2 w=mt*13.+id*57., ci=floor(w); vec3 q=h31(ci.x*7.13+ci.y*113.7+id*971.);
    float rd=mix(.06,.17,q.z*q.z)*step(.58,h21(ci+id*31.)); vec2 e=fract(w)-.5-(q.xy-.5)*.5;
    float d2=dot(e,e)/(rd*rd+1e-6);
    float wet=(rd>0.&&d2<1.)?sst(.5,1.4,age)*sst(.45,.9,bt)*sst(2.,6.,px*rd*4.):0.;
    if(wet>0.) hgt=mix(hgt,sqrt(max(0.,1.-d2))*rd/13.*.75,wet);
  }
  N=bump(N,vWpos,hgt);

  float dr=length((vL-DOME)*vec3(1.,.80,1.))/1.15;
  float ao=mix(.16,1.,sst(.35,1.0,dr));
  if(k>=6) ao=mix(.55,1.,sst(-.1,-.9,vL.y));
  if(m==1) ao*=mix(.16,1.,sst(.30,1.,s))*mix(.45,1.,p.prm.x);
  if(m==0) ao*=mix(.42,1.,sst(.0,.32,s))*(p.ex.w>.5||p.prm.z==0.?1.:mix(.62,1.,sst(.18,.62,s)));   // the petals behind are shaded at the base

  float sh=shadow(N);

  // glowing edge: the rim of the petal is lit from inside
  if(m==0||m==1){ float lt=lightOf(vL,.25)*sst(0.,.25,bt);
    float e1=m==0?au:s, rim=pow(sst(m==0?.66:.80,1.,e1+.16*(vn(vec3(s*19.,u*7.,id*61.))-.5)),2.2);
    float pw=m==0?(p.prm.z==0.?.45:mix(.25,1.,sst(.15,.55,s))):.12*p.prm.x;
    emi+=vec3(1.,.46,.17)*rim*lt*pw*(.92+.16*c.w)*.05; }
  // the heartbeat runs through the veins of the hero lily
  if(m==0&&length(p.o.xyz-HERO)<.16&&T>BEAT.x-.2&&bt>0.){ float bd_=length(vL-HERO), w=beat(bd_);
    float ve=sst(.50,.80,streak(u,s,id))+.9*exp(-pow(u/.06,2.));
    emi+=vec3(1.,.30,.055)*w*ve*.42*sst(.0,.3,bt); }
  // a grain that just landed glows like an ember, then cools down
  float fm=1.;                                         // on roses the glow follows the folds: dark at the base, bright on the lip
  if(m==1) fm=mix(.16,1.,pow(clamp(dot(N,V),0.,1.),1.6))*mix(.22,1.15,sst(.35,1.,s))*mix(.55,1.,p.prm.x);
  float ht=exp(-age/.16); emi+=fm*fireCol(.16+.50*ht)*ht*.85*(.5+c.w);
  // burning: scorched first, then the edge turns to embers
  if(bt<1.){
    float ed=exp(-bt/.050); float mid=exp(-bt/.17);
    emi+=fireCol(clamp(ed*1.15,0.,1.))*ed*4.2*(.45+c.w)+vec3(.9,.10,.01)*mid*.45*(.3+1.2*c.w); }

  // ---- pixel paint: tone, then a flat palette color
  vec3 Ns=normalize(vN); if(dot(Ns,V)<0.) Ns=-Ns;
  float hand=streak(u*1.2,s,id)-.5;                    // an unsteady hand: the shadow edge follows the veins
  float tone=.08+.92*pow(clamp(dot(Ns,KEY)*.8+.2,0.,1.),1.15)*mix(.22,1.,sh)+.12*max(dot(Ns,V),0.);
  tone*=mix(.55,1.,clamp(ao,0.,1.));
  for(int i=0;i<2;i++){ vec3 d=(i==0?SPK0:SPK1)-vWpos; float q=dot(d,d);
    tone+=SPKI[i]*.55*(max(dot(Ns,d/sqrt(q)),0.)*.8+.2)/(.16+q); }
  vec3 q0_,q1_,q2_,q3_,q4_; float acc=0., ink=0.; bool gold=false;
  float lt2=m==0?lightOf(vL,.25)*sst(0.,.25,bt):0.;
  if(m==0){ bool bd=p.prm.z==0.;
    gold=bd||((au<.24-.40*s+.16*hand)&&(s+.3*hand<.48));                     // throat stripe
    if(!bd) ink=max(step(.5,freckles(mt,u,15.,.034,.40*sst(.02,.12,s)*(1.-sst(.30,.62,s)),id)),0.);
    ink=max(ink,step(au/(1.15-s),.014)); acc=step(.895,au+.05*hand);
    tone-=.17*sst(6.2,8.,T)*(1.-sst(9.2,9.8,T));
    tone+=.16*(au-.42)-.10*s+.05*hand;                                       // bulge of the petal: dark in the middle, bright at the edge
    float t=clamp((p.c0.r-.18)/.31,0.,1.);                                   // every lily is a slightly different red
    q0_=hx(0x330A3E); q1_=mix(hx(0x6E1048),hx(0x861444),t); q2_=mix(hx(0xB81A3E),hx(0xD02438),t);
    q3_=mix(hx(0xE63C30),hx(0xF8562C),t); q4_=mix(hx(0xFF7E38),hx(0xFFA03C),t);
  } else if(m==1){ q0_=hx(0x22083C); q1_=hx(0x52104E); q2_=hx(0x921456); q3_=hx(0xD02A62); q4_=hx(0xFF6E7C); acc=step(.93,s)*step(.35,p.prm.x); tone*=mix(.55,1.08,s); }
  else if(m==2||m==7){ q0_=hx(0x0C2340); q1_=hx(0x12474A); q2_=hx(0x1F7A48); q3_=hx(0x5CB03C); q4_=hx(0xC6E04A); ink=m==2?step(au,.04)*.5:0.; if(m==7) tone*=.82; }
  else if(m==4){ q0_=hx(0x2A0A40); q1_=hx(0x5C1060); q2_=hx(0x9C1A6A); q3_=hx(0xE0407A); q4_=hx(0xFFA0A0); }
  else if(m==8){ q0_=hx(0x3B0A3C); q1_=hx(0x7E1245); q2_=hx(0xC81E3C); q3_=hx(0xF24A2E); q4_=hx(0xFFF0C0); tone=tone*.8+.5*step(.975,dot(reflect(-KEY,Ns),V)); }
  else gold=true;
  if(gold){ q0_=hx(0x5A1E30); q1_=hx(0x9C3C1E); q2_=hx(0xDC7A1E); q3_=hx(0xFFBE32); q4_=hx(0xFFF08C); }
  float lv=floor(clamp(tone*.88+.08*hand,0.,.999)*5.)-step(.4,ink)*2.;
  vec3 c1=lv<.5?q0_:lv<1.5?q1_:lv<2.5?q2_:lv<3.5?q3_:q4_;
  if(m==1) c1=mix(c1,lv<1.5?q2_:q4_,acc);
  if(m==0&&p.prm.z>0.) c1=mix(c1,hx(0xFFE48C),acc*step(.45,lt2));             // glowing edge
  if(bt<1.) c1*=mix(vec3(1.),vec3(.34,.20,.24),floor((1.-sst(.05,.50,bt))*3.+.5)/3.);      // the scorching is stepped too
  col=inv(c1);
  frag=vec4(col+emi,m==0&&p.prm.z>0.?lt2:0.); glow=vec4(emi,float(vP)+1.);   // alpha: strength of the aura; glow.a: patch id
}"""

PT_FS = """
#version 430
in vec4 vC; in float vSoft; layout(location=0) out vec4 frag; layout(location=1) out vec4 glow;
void main(){ vec2 d=gl_PointCoord*2.-1.; float r=dot(d,d); if(r>1.) discard;
  float a=mix(1.-r*r,exp(-r*4.5)*(1.-r),vSoft); frag=vec4(vC.rgb*a,0.); glow=frag; }"""

PT_HEAD = COMMON + """
uniform mat4 VP; uniform float PXU;                    // PXU: size in px of a unit object at distance 1
out vec4 vC; out float vSoft;
void put(vec3 w,float size,float minpx){ gl_Position=VP*vec4(w,1.); float z=max(gl_Position.w,.05);
  float s=size*PXU/z; float k=min(1.,s/minpx); vC*=k*k*sst(.25,.9,z); gl_PointSize=clamp(max(s,minpx),1.,900.); }
void hide(){ gl_Position=vec4(2,2,2,1); gl_PointSize=1.; vC=vec4(0); vSoft=0.; }
vec3 curl(vec3 p){ return vec3(sin(p.y*2.1+p.z*1.3)+.5*sin(p.z*4.3+1.),sin(p.z*1.9+p.x*1.7)+.5*sin(p.x*3.9+2.),
  sin(p.x*2.3+p.y*1.1)+.5*sin(p.y*4.7+3.)); }
"""

# spark to surface: a grain swirls along the cone and lands in its place
FLY_VS = PT_HEAD + """
in vec4 a; in int pid;                                 // s, u, random, random
void main(){
  Patch p=P[pid]; float tb=birthOf(p,a.x,a.y,a.z);
  float dur=mix(.30,1.05,a.w*a.w); dur=min(dur,tb-HITT);
  float te=tb-dur; vSoft=.35;
  if(T<te||T>tb||dur<.02){ hide(); return; }
  float x=(T-te)/dur, e=1.-pow(1.-x,1.9);
  vec3 r3=h31(a.z*7919.+float(pid)*13.7);
  int k=r3.x<.5?0:1;
  vec3 A=pathAt(k,te).xyz;
  vec3 B=rotY(surf(p,a.x,a.y,bloomOf(p)),TH);
  // cylindrical interpolation: always sweeps in the direction of the spin
  float ra=length(A.xz), rb=length(B.xz), fa=atan(A.z,A.x), fb=atan(B.z,B.x);
  float df=mod(fb-fa,TAU); if(df>PI*1.5) df-=TAU;
  float r=mix(ra,rb,e)+sin(PI*x)*(.10+.42*r3.y*r3.y), f=fa+df*e;
  vec3 w=vec3(cos(f)*r,mix(A.y,B.y,e)+sin(PI*x)*(.28*r3.z-.05),sin(f)*r);
  w+=curl(w*1.6+r3*2.)*.07*sin(PI*x);
  vec3 tint=k==0?vec3(1.,.17,.05):vec3(1.,.52,.14);
  float h=1.-x;
  vC=vec4(mix(tint,vec3(1.,.72,.36),.6*h*h)*(.05+.42*h*h*h)*(.2+1.8*r3.y*r3.y*r3.y)*sst(.0,.25,T-HITT),0.);
  put(w,.0075+.006*r3.x,2.2);
}"""

# ash: breaks off the burning front and rises in an upside-down cone
ASH_VS = PT_HEAD + """
in vec4 a; in int pid; uniform float WRAP;
void main(){
  float t=T+WRAP; Patch p=P[pid]; vec3 q=surf(p,a.x,a.y,1.);
  float tb=burnOf(q,a.x,a.y,int(p.o.w+.5)), g=t-tb; vec3 r3=h31(a.z*6151.+float(pid)*7.3);
  float life=mix(.5,2.5,a.w*a.w); life=min(life,max(.35,TEND+.35-tb)); vSoft=.2;
  if(g<0.||g>life){ hide(); return; }
  float x=g/life;
  vec3 w=rotY(q,TH+(WRAP>0.?0.:0.));
  float r=length(w.xz), f=atan(w.z,w.x);
  float lift=g*g*(.55+.9*r3.x)+.22*g;
  f+=(1.5*g+.55*g*g)*(.6+.6*r3.y);
  r=r*(1.-.30*sst(0.,.8,g))+.30*g*(.3+r3.z)+.16*lift;
  w=vec3(cos(f)*r,w.y+lift,sin(f)*r);
  w+=curl(w*1.3+vec3(0,-t*.5,0)+r3*1.5)*.13*min(g,1.);
  float hot=exp(-g/(.16+1.1*r3.x*r3.x));
  vec3 ash=vec3(.0065,.0052,.0050)*(.4+r3.y);
  vC=vec4((fireCol(hot*.9)*hot*.9*(.04+2.4*pow(r3.x,5.))+ash)*(1.-sst(.55,1.,x)),0.);
  put(w,.0075+.010*r3.y*r3.y,2.0);
}"""

# tails of the sparks: embers shed along the path
TRAIL_VS = PT_HEAD + """
in vec4 a; in int pid;                                 // a.x: time of birth, pid: which spark
void main(){
  float g=mod(T-a.x,TEND); vec3 r3=h31(a.y*9173.+a.x*31.), q3=h31(a.z*5077.+3.);
  bool core=a.w<.42; float life=core?.17:mix(.25,1.1,r3.x*r3.x);
  vec4 s=pathAt(pid,a.x); vSoft=core?.9:.3;
  if(g>life||s.w<.01){ hide(); return; }
  vec3 v=(pathAt(pid,a.x+.008).xyz-pathAt(pid,a.x-.008).xyz)/.016;
  float x=g/life; vec3 w=s.xyz; vec3 rnd=normalize(q3-.5)*pow(r3.y,.6);
  vec3 tint=pid==0?vec3(1.,.11,.035):vec3(1.,.50,.11), hot=pid==0?vec3(1.,.50,.26):vec3(1.,.80,.42);
  if(core){ w+=rnd*.022*(.3+x);
    vC=vec4(mix(hot,tint,sst(0.,.6,x))*pow(1.-x,1.8)*.13*s.w,0.); put(w,mix(.052,.012,x),2.); }
  else { float d=1.-exp(-g*3.2);
    w+=(v*.16+rnd*.85)*d/3.2+vec3(0,.10,0)*g*g; w+=curl(w*2.+r3)*.05*g;
    vC=vec4(mix(hot,tint,sst(0.,.5,x))*(1.-x)*(1.-x)*2.6*(.2+r3.z*r3.z*1.6)*s.w,0.); put(w,.010+.008*q3.x,2.2); }
}"""

# collision: a two-colored burst of embers and a flat ring
BURST_VS = PT_HEAD + """
in vec4 a; in int pid; uniform vec3 HITP;
void main(){
  float g=T-HITT; vec3 r3=h31(a.x*8087.+1.), q=h31(a.y*4099.+5.); float life=mix(.25,1.35,r3.x*r3.x);
  vSoft=.3; if(g<0.||g>life){ hide(); return; }
  float x=g/life, z=2.*q.x-1., f=TAU*q.y; vec3 d=vec3(sqrt(1.-z*z)*cos(f),z,sqrt(1.-z*z)*sin(f));
  float sp=mix(.6,4.6,pow(r3.y,1.8));
  if(pid==1){ d=normalize(vec3(cos(f),.16*z+.18*sin(f+.8),sin(f))); sp=4.3+.5*q.z; life*=.6; }
  float dr=3.4; vec3 w=HITP+d*sp*(1.-exp(-g*dr))/dr+vec3(0,-.35*g*g,0); w+=curl(w*2.2+r3)*.10*g;
  vec3 tint=a.z<.5?vec3(1.,.13,.04):vec3(1.,.52,.12);
  x=min(g/life,1.);
  vC=vec4(mix(vec3(1.,.82,.50),tint,sst(0.,.35,x))*(1.-x)*(1.-x)*2.4*(.08+r3.z*r3.z*r3.z*1.8)*sst(-.02,.14,g),0.); put(w,.011+.010*q.z,2.3);
}"""

# large soft light: the ember in the heart
FLARE_VS = """
#version 430
uniform mat4 VP; uniform float PXU; in vec4 pos; in vec4 col; out vec4 vC; out float vSoft;
void main(){ gl_Position=VP*vec4(pos.xyz,1.); gl_PointSize=min(pos.w*PXU/gl_Position.w,1800.); vC=vec4(col.rgb,0); vSoft=1.; }"""

QUAD_VS = """
#version 430
in vec2 g; out vec2 uv; void main(){ uv=g*.5+.5; gl_Position=vec4(g,0,1); }"""

COMPOSE_FS = """
#version 430
uniform sampler2D S, G, D; out vec4 frag; in vec2 uv;
uniform vec3 LH; uniform float SMOKE, FIRE;
// studio light: a soft wine-colored halo behind the bouquet; follows the hero lily and the fire
vec3 studio(){ vec2 as=vec2(.5625,1.), e=(uv-vec2(.5,.60))*as; float d=dot(e,e);
  vec3 c=vec3(.0330,.0062,.0072)*exp(-d*9.)+vec3(.0090,.0022,.0030)*exp(-d*2.6);
  e=(uv-LH.xy)*as; c+=(vec3(.022,.0052,.0034)*LH.z+vec3(.040,.0120,.0035)*FIRE)*exp(-dot(e,e)*8.); return c; }
void main(){ ivec2 q=ivec2(gl_FragCoord.xy); vec3 c=texelFetch(S,q,0).rgb, g=texelFetch(G,q,0).rgb;
  vec3 o=max(c-g,0.); o+=g; if(SMOKE>.001&&texelFetch(D,q,0).r>=1.) o+=studio()*SMOKE;   // only in empty space, behind the flowers
  frag=vec4(o,texelFetch(S,q,0).a); }"""

PIXEL_FS = """
#version 430
uniform sampler2D S, G, D, P; uniform int CELL; uniform ivec2 ANCH; uniform float PULSE, TT, RING, ASH, BIG; uniform vec2 LV; uniform vec4 H0, H1; uniform vec3 HC;
layout(location=0) out vec4 frag; layout(location=1) out vec4 glow;
// slope of the steps and the light of the first one
ivec2 at(ivec2 c){ return clamp(c*CELL+ANCH+CELL/2,ivec2(0),textureSize(G,0)-1); }
float id(ivec2 c){ return texelFetch(G,at(c),0).a; }
float dz(ivec2 c){ return texelFetch(D,at(c),0).r; }
float au(ivec2 c){ return texelFetch(S,at(c),0).a; }
vec3 hx(int h){ return pow(vec3(float(h>>16&255),float(h>>8&255),float(h&255))/255.,vec3(2.2)); }
// light ramps: 0 empty, 1 dimmest .. 6 white; separate for the crimson and the gold spark
vec3 ramp(float l,float gold){ int i=int(l);
  vec3 a=i<=1?hx(0x3A0B4A):i==2?hx(0x7C1250):i==3?hx(0xD01E46):i==4?hx(0xFF5238):i==5?hx(0xFFB070):hx(0xFFF4DC);
  vec3 b=i<=1?hx(0x4A1640):i==2?hx(0x96342A):i==3?hx(0xE2701C):i==4?hx(0xFFB22C):i==5?hx(0xFFE676):hx(0xFFFBE4);
  return mix(a,b,step(.5,gold)); }
float bayer(ivec2 p){ int x=p.x&3,y=p.y&3; int m[16]=int[16](0,8,2,10,12,4,14,6,3,11,1,9,15,7,13,5); return (float(m[y*4+x])+.5)/16.; }
// plus-shaped glint: its arms grow and shrink between two poses
float star(ivec2 c,vec4 h,float big){ ivec2 d=abs(c-ivec2(floor((h.xy-vec2(ANCH))/float(CELL)))); if(h.w<.05||dz(c)<h.z) return 0.;
  int f=int(TT*15.)&1, L=int(round((f==0?7.:5.)*big*h.w)), K=int(round((f==0?2.:3.)*big*h.w)); int mn=min(d.x,d.y), mx=max(d.x,d.y);
  if(mx<=1) return 6.; if(mn==0&&mx<=L) return mx<=L/2?6.:mx<L?5.:4.; if(mn==1&&mx<=2) return 5.; if(d.x==d.y&&mx<=K) return 4.; return 0.; }
void main(){
  ivec2 c=ivec2(floor(vec2(ivec2(gl_FragCoord.xy)-ANCH)/float(CELL))), o=c*CELL+ANCH, lim=textureSize(S,0)-1; vec3 v[16], g[16], m=vec3(0), p=vec3(0); int st=CELL/4;
  for(int i=0;i<16;i++){ ivec2 q=clamp(o+ivec2(i%4,i/4)*st+st/2,ivec2(0),lim); v[i]=texelFetch(S,q,0).rgb; g[i]=texelFetch(G,q,0).rgb; m+=sqrt(v[i]); p+=texelFetch(P,q/2,1).rgb; }
  m/=16.; p/=16.; int b=0; float bd=1e9; for(int i=0;i<16;i++){ vec3 e=sqrt(v[i])-m; float d=dot(e,e); if(d<bd){ bd=d; b=i; } }
  vec3 k=v[b], gl=g[b]; float i0=id(c), z0=dz(c); const ivec2 N[4]=ivec2[4](ivec2(1,0),ivec2(-1,0),ivec2(0,1),ivec2(0,-1));
  bool ln=false; for(int i=0;i<4;i++) if(abs(id(c+N[i])-i0)>.5&&dz(c+N[i])<z0-1e-5) ln=true;       // edge of the patch in front
  float eg=max(gl.r,max(gl.g,gl.b));
  if(eg>.16){ float l=clamp(floor(1.05*log2(eg/.16)+1.+.95*bayer(c)),1.,6.); vec3 f=ramp(l,1.); k=max(k-gl,0.)*.55; k=max(k,f); gl=f*.35*step(2.5,l); }   // embers on the surface and the burning front
  else gl=vec3(0);
  if(ln&&i0>.5) k=k*vec3(.22,.12,.30)+vec3(.0030,.0006,.0052);
  // aura: 1-3 pixels around the lily, ring by ring as the light grows
  if(au(c)<.02){ float a1=0.,a2=0.,a3=0.; for(int y=-3;y<=3;y++)for(int x=-3;x<=3;x++){ float r=length(vec2(x,y)); if(r>3.3||r<.5) continue;
      ivec2 q=c+ivec2(x,y); float a=au(q)*step(dz(q),z0+1e-4); if(r<1.5) a1=max(a1,a); else if(r<2.4) a2=max(a2,a); else a3=max(a3,a); }
    bool ck=((c.x+c.y)&1)==0; vec3 au_=vec3(0);
    if(a1>.30) au_=vec3(1.10,.66,.20); else if(a2>.75&&(ck||a2>1.05)) au_=vec3(.80,.24,.045); else if(a3>.75&&PULSE>.35&&ck) au_=vec3(.60,.09,.03);
    if(au_.r>0.){ k=au_; gl=au_*.55; } }
  // light layer: tails, flying grains, burst, ash
  float e=max(p.r,max(p.g,p.b)), l=e>.010?floor(LV.x*log2(e/LV.y)+1.+.95*bayer(c)):0., gd=ASH>.5||(p.g-.5*p.b)/max(p.r,1e-4)>.41?1.:0.;
  l=clamp(l,0.,6.);
  float s0=star(c,H0,BIG), s1=star(c,H1,BIG); if(s0>l){ l=s0; gd=0.; } if(s1>l){ l=s1; gd=1.; }
  if(RING>0.){ vec2 d=(vec2(c)+.5-(HC.xy-vec2(ANCH))/float(CELL)); float rr=length(d)-RING*95.; float w=3.5*(1.-RING)+.6;       // shock ring
    if(abs(rr)<w){ float q=floor(6.4-5.2*RING-abs(rr)/w*1.5+.5*bayer(c)); if(q>l){ l=q; gd=1.; } } }
  if(l>=1.){ vec3 f=ramp(l,gd); k=l>=3.?f:max(k,f); gl=max(gl,f*(l>=5.?.42:l>=4.?.26:l>=3.?.10:.02)); }
  frag=vec4(k,1.); glow=vec4(gl,0.); }"""

RESOLVE_FS = """
#version 430
uniform sampler2D S; uniform int SS; out vec4 frag; in vec2 uv;
void main(){ ivec2 b=ivec2(gl_FragCoord.xy)*SS; vec3 c=vec3(0); float w=0.;
  for(int y=0;y<SS;y++)for(int x=0;x<SS;x++){ vec3 t=texelFetch(S,b+ivec2(x,y),0).rgb;
    float k=1./(1.+max(t.r,max(t.g,t.b))); c+=t*k; w+=k; }
  frag=vec4(c/w,1.); }"""

DOWN_FS = """
#version 430
uniform sampler2D S; uniform float TH_; out vec4 frag; in vec2 uv;
void main(){ vec2 p=.5/vec2(textureSize(S,0)); vec3 c=vec3(0);
  c+=texture(S,uv).rgb*4.; c+=texture(S,uv+p*vec2(2,2)).rgb+texture(S,uv+p*vec2(-2,2)).rgb
    +texture(S,uv+p*vec2(2,-2)).rgb+texture(S,uv-p*vec2(2,2)).rgb; c/=8.;
  if(TH_>0.){ float m=max(c.r,max(c.g,c.b)); c*=smoothstep(TH_,TH_*2.2,m); c=min(c,vec3(12.)); }
  frag=vec4(c,1.); }"""

UP_FS = """
#version 430
uniform sampler2D S; out vec4 frag; in vec2 uv;
void main(){ vec2 p=1./vec2(textureSize(S,0)); vec3 c=texture(S,uv).rgb*4.;
  c+=2.*(texture(S,uv+p*vec2(1,0)).rgb+texture(S,uv-p*vec2(1,0)).rgb+texture(S,uv+p*vec2(0,1)).rgb+texture(S,uv-p*vec2(0,1)).rgb);
  c+=texture(S,uv+p).rgb+texture(S,uv-p).rgb+texture(S,uv+p*vec2(1,-1)).rgb+texture(S,uv+p*vec2(-1,1)).rgb;
  frag=vec4(c/16.,1.); }"""

FINAL_FS = """
#version 430
uniform sampler2D S, B; uniform float BLOOM, WARM; uniform vec2 CEN; out vec4 frag; in vec2 uv;
float h(vec2 p){ vec3 q=fract(vec3(p.xyx)*.1031); q+=dot(q,q.yzx+33.33); return fract((q.x+q.y)*q.z); }
vec3 aces(vec3 x){ return clamp((x*(2.51*x+.03))/(x*(2.43*x+.59)+.14),0.,1.); }
void main(){ vec4 s=texture(S,uv); vec2 d=(uv-CEN)*vec2(.5625,1.);
  vec3 c=s.rgb+texture(B,uv).rgb*BLOOM;
  c+=vec3(.030,.0085,.0065)*exp(-dot(d,d)*9.)*WARM+vec3(.0011,.0009,.0012);
  vec2 v=(uv-.5); c*=1.-.55*dot(v,v);
  c=aces(c*.92); c=pow(c,vec3(1./2.2));
  c+=(h(gl_FragCoord.xy)+h(gl_FragCoord.xy+71.)-1.)*1.8/255.;                // prevents banding after compression
  frag=vec4(c,1.); }"""


# --------------------------------------------------------------- scene
LIVE = 1.0                              # sway multiplier (0: rigid)
CELL = 4                                # size of a big pixel (px): a 270x480 scene
POSE = 15                               # poses per second of the flowers (camera and spin stay smooth)
STUDIO, STUDIO_LIT = 0.30, 0.16          # strength of the back light: while the bouquet is woven, after the edges light up


class Scene:
    FOV = 32

    def __init__(self):
        t1 = time.perf_counter()
        rng = np.random.default_rng(14)
        self.spin = Spin()
        self.bq = Bouquet(rng)
        self.sparks = Sparks(self.bq.hero, self.spin)
        self.cam = Camera(self.bq.hero, self.spin)
        self.ctx = ctx = moderngl.create_standalone_context(require=430)
        self.gpu = ctx.info["GL_RENDERER"]
        ctx.enable(moderngl.PROGRAM_POINT_SIZE)

        self.ssbo = ctx.buffer(self.bq.data.tobytes())
        self.path = ctx.buffer(self.sparks.tab.tobytes())
        self.ssbo.bind_to_storage_buffer(0)
        self.path.bind_to_storage_buffer(1)
        self.sway = Sway(self.bq, self.spin)
        self.swayb = ctx.buffer(self.sway.tab.tobytes())
        self.swayb.bind_to_storage_buffer(2)

        self.mesh = ctx.program(vertex_shader=MESH_VS, fragment_shader=MESH_FS)
        self.shadow = ctx.program(vertex_shader=MESH_VS, fragment_shader=SHADOW_FS)
        self.meshes = []                                 # (shadow VAO, color VAO, instance count)
        kd = self.bq.kind
        for ids, ns, nu in ((np.nonzero(np.isin(kd, (TEPAL, LEAF)))[0], 96, 24),
                            (np.nonzero(kd == ROSE)[0], 40, 44),
                            (np.nonzero(np.isin(kd, (TUBE, ANTHER)))[0], 24, 12),
                            (np.nonzero(np.isin(kd, (RIBBON, KNOT)))[0], 80, 96),
                            (np.nonzero(kd == STEM)[0], 64, 12)):
            self.meshes.append(self.grid(ids, ns, nu))

        # grains: patches picked in proportion to their area
        area = np.array(self.bq.area)
        self.n_pts = 0
        self.fly = self.points(FLY_VS, rng, N_FLY, area)
        self.ash = self.points(ASH_VS, rng, N_ASH, area)
        a = rng.random((N_TRAIL, 4), dtype=np.float32)
        vis = np.concatenate([np.arange(0, T_DIVE, 1 / 2000), np.arange(T_OUT, T_END, 1 / 2000)])
        a[:, 0] = rng.choice(vis, N_TRAIL) + rng.random(N_TRAIL) / 2000
        self.trail = self.cloud(TRAIL_VS, a, rng.integers(0, 2, N_TRAIL))
        self.burst = self.cloud(BURST_VS, rng.random((N_BURST, 4), dtype=np.float32),
                                (rng.random(N_BURST) < 0.22).astype(int))
        self.flare_p = ctx.program(vertex_shader=FLARE_VS, fragment_shader=PT_FS)
        self.flare_b = ctx.buffer(reserve=32 * 8, dynamic=True)
        self.flare = ctx.vertex_array(self.flare_p, [(self.flare_b, "4f 4f", "pos", "col")])

        # targets
        f2 = "f2"
        self.hdr = ctx.texture((W * SS, H * SS), 4, dtype=f2)
        self.hdr2 = ctx.texture((W * SS, H * SS), 4, dtype=f2)
        self.dep = ctx.depth_texture((W * SS, H * SS))
        self.dep.compare_func = ""
        self.dep.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.dep.repeat_x = self.dep.repeat_y = False
        self.fbo = ctx.framebuffer([self.hdr, self.hdr2], self.dep)
        self.comp = []                                   # (texture, post target, light layer target)
        for _ in range(2):
            tex = ctx.texture((W * SS, H * SS), 4, dtype=f2)
            tex.repeat_x = tex.repeat_y = False
            self.comp.append((tex, ctx.framebuffer([tex]), None))
        self.glowp = ctx.texture((W * SS, H * SS), 4, dtype=f2)
        self.litx = ctx.texture((W * SS, H * SS), 4, dtype=f2)                 # sparks and ash, before they are turned into pixels
        self.litfb = ctx.framebuffer([self.litx, ctx.texture((W * SS, H * SS), 4, dtype=f2)], self.dep)
        self.comp[1] = (tex, ctx.framebuffer([tex, self.glowp]), ctx.framebuffer([tex, self.glowp], self.dep))
        self.shm = ctx.depth_texture((4096, 4096))
        self.shm.compare_func = "<="
        self.shm.repeat_x = self.shm.repeat_y = False
        self.shfbo = ctx.framebuffer(depth_attachment=self.shm)
        quad = ctx.buffer(np.array([-1, -1, 3, -1, -1, 3], np.float32).tobytes())

        def post(fs):
            p = ctx.program(vertex_shader=QUAD_VS, fragment_shader=fs)
            return p, ctx.vertex_array(p, [(quad, "2f", "g")])
        self.resolve, self.down, self.up, self.final = (post(f) for f in (RESOLVE_FS, DOWN_FS, UP_FS, FINAL_FS))
        self.compose, self.pixel = (post(f) for f in (COMPOSE_FS, PIXEL_FS))
        self.res = self.target(W, H, f2)
        self.res2 = self.target(W, H, f2)
        self.mips = [self.target(max(1, W >> i), max(1, H >> i), f2) for i in range(1, 8)]
        self.out = self.target(W, H, "f1", 3)
        self.light = unit([-0.42, 0.80, 0.72])
        self.prep_time = time.perf_counter() - t1

    def target(self, w, h, dt, c=4):
        tex = self.ctx.texture((w, h), c, dtype=dt)
        tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        tex.repeat_x = tex.repeat_y = False
        return tex, self.ctx.framebuffer([tex])

    def grid(self, ids, ns, nu):
        s, u = np.meshgrid(np.linspace(0, 1, ns + 1), np.linspace(-1, 1, nu + 1), indexing="ij")
        v = self.ctx.buffer(np.stack([s, u], -1).astype(np.float32).tobytes())
        i = np.arange((ns + 1) * (nu + 1)).reshape(ns + 1, nu + 1)
        a, b, c, d = i[:-1, :-1], i[1:, :-1], i[:-1, 1:], i[1:, 1:]
        idx = self.ctx.buffer(np.stack([a, b, c, c, b, d], -1).astype(np.int32).tobytes())
        inst = self.ctx.buffer(ids.astype(np.int32).tobytes())
        mk = lambda p: self.ctx.vertex_array(p, [(v, "2f", "g"), (inst, "1i/i", "pid")], idx)
        return mk(self.shadow), mk(self.mesh), len(ids)

    def cloud(self, vs, a, pid):
        prog = self.ctx.program(vertex_shader=vs, fragment_shader=PT_FS)
        used = [m for m in ("a", "pid") if m in prog]
        cols = {"a": (self.ctx.buffer(a.astype(np.float32).tobytes()), "4f", "a"),
                "pid": (self.ctx.buffer(np.asarray(pid, np.int32).tobytes()), "1i", "pid")}
        self.n_pts += len(a)
        return prog, self.ctx.vertex_array(prog, [cols[m] for m in used])

    def points(self, vs, rng, n, area):
        pid = np.sort(rng.choice(len(area), n, p=area / area.sum()))
        a = rng.random((n, 4), dtype=np.float32)
        a[:, 1] = a[:, 1] * 2 - 1
        return self.cloud(vs, a, pid)

    def put(self, prog, **kw):
        for k, v in kw.items():
            if k in prog:
                u = prog[k]
                if isinstance(v, np.ndarray) and v.shape == (4, 4):
                    u.write(v.T.astype(np.float32).tobytes())
                else:
                    u.value = tuple(float(x) for x in v) if np.ndim(v) else v

    def frame(self, t):
        """camera, lights and shared uniforms at time t"""
        th = self.spin(t)
        eye, tgt = self.cam(t)
        VP = perspective(self.FOV, W / H, 0.1, 60) @ look_at(eye, tgt)
        L = self.light
        LVP = ortho(2.7, 0.1, 14) @ look_at(np.array([0, -0.1, 0]) + L * 7, np.array([0, -0.1, 0]))
        herow = rot_y(self.bq.hero + self.sway.head(t) * LIVE, th)
        s0, s1 = self.sparks.at(0, t), self.sparks.at(1, t)
        heart = 0.17 * float(sm((t - 7.3) / 2.0) * (1 - sm((t - T_BURN - 1.0) / 1.2)))
        for b in BEATS:
            heart += 0.085 * (math.exp(-((t - b) / 0.085) ** 2) + 0.5 * math.exp(-((t - b - 0.24) / 0.10) ** 2))
        heart += 0.16 * float(sm((t - T_DIVE + 0.08) / 0.08) * math.exp(-max(0, t - T_DIVE) / 0.45))
        flash = math.exp(-(t - T_HIT) / 0.075) if t >= T_HIT else 0.0
        common = dict(T=t, TH=th, HITT=T_HIT, RISE=T_RISE, OMG=OMEGA, PH0=PHI0, TH0=self.spin(0), SPN=SPIN,
                      YLO=Y_LOW, YHI=Y_TOP, TBURN=T_BURN, TLIGHT=T_LIGHT, BEAT=BEATS, TEND=T_END, HERO=self.bq.hero, DOME=DOME_C,
                      VP=VP, LVP=LVP, PXU=H * SS / 2 / math.tan(math.radians(self.FOV) / 2), CELLS=150.0,
                      EYE=eye, KEY=L, SPK0=s0[:3], SPK1=s1[:3], SPKI=(0.30 * s0[3] + flash, 0.26 * s1[3] + flash),
                      HITP=(0.0, -1.42, 0.42), SHM=0,
                      NP=self.sway.n, SHZ=float(Sway.HZ), LIVE=LIVE)
        return common, eye, tgt, VP, herow, s0, s1, heart, flash

    def render(self, t):
        ctx = self.ctx
        tp = math.floor(t * POSE + 1e-6) / POSE if 0.9 < t < 13.0 else t      # the flowers move in steps
        real, eye, tgt, VP, herow, s0, s1, heart, flash = self.frame(t)
        common = dict(real, T=tp)                                             # camera, spin and light in real time

        ctx.enable(moderngl.DEPTH_TEST)
        ctx.disable(moderngl.BLEND)
        solid = T_HIT < t < 14.3
        self.shfbo.use()
        self.shfbo.clear(depth=1.0)
        if solid:
            self.put(self.shadow, **common)
            for sh, _, n in self.meshes:
                sh.render(instances=n)
        self.fbo.use()
        self.fbo.clear(0, 0, 0, 0, depth=1.0)
        if solid:
            self.shm.use(0)
            self.put(self.mesh, **common)
            for _, ms, n in self.meshes:
                ms.render(instances=n)

        ctx.disable(moderngl.DEPTH_TEST)
        tex, fb, lit = self.comp[0]
        fb.use()
        self.hdr.use(0), self.hdr2.use(1), self.dep.use(2)


        def scr(p, k):                                    # position of a world light on screen, and its strength
            c = VP @ np.append(p, 1.0)
            return (c[0] / c[3] / 2 + 0.5, c[1] / c[3] / 2 + 0.5, k)
        self.put(self.compose[0], S=0, G=1, D=2, LH=scr(herow, float(sm((t - T_LIGHT) / 2.0))),
                 FIRE=float(sm((t - T_BURN) / 1.2) * (1 - sm((t - 11.2) / 1.8))),
                 SMOKE=float(sm((t - 0.6) / 2.2) * (1 - sm((t - 12.4) / 1.6))) *
                 (STUDIO + (STUDIO_LIT - STUDIO) * float(sm((t - T_LIGHT) / 2.0))))
        self.compose[1].render()
        # light layer: tests depth but doesn't write it, added up in its own texture
        self.litfb.color_mask = [(True,) * 4, (False,) * 4]
        self.litfb.use()
        self.litfb.depth_mask = False                          # depth is kept
        ctx.clear(0, 0, 0, 0)
        common = real
        ctx.enable(moderngl.DEPTH_TEST)
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.ONE, moderngl.ONE
        pts = [(self.trail, {})]
        if T_HIT <= t < T_DIVE + 1.2:
            pts += [(self.fly, {}), (self.burst, {})]
        if t > T_BURN - 0.5:
            pts.append((self.ash, {"WRAP": 0.0}))
        if t < 0.6:
            pts.append((self.ash, {"WRAP": T_END}))
        for (prog, vao), extra in pts:
            self.put(prog, **common, **extra)
            vao.render(moderngl.POINTS)
        self.litfb.depth_mask = True
        self.litx.build_mipmaps(0, 1)

        # big pixels: paint, embers and light share one grid, anchored to the bouquet on screen
        ctx.disable(moderngl.BLEND)
        ctx.disable(moderngl.DEPTH_TEST)
        C = CELL * SS

        def px(p):
            c = VP @ np.append(p, 1.0)
            return (c[0] / c[3] / 2 + 0.5) * W * SS, (c[1] / c[3] / 2 + 0.5) * H * SS, c[2] / c[3] / 2 + 0.5
        # the grid stays on the hero lily the whole time; changing the anchor would drag it across the flower
        an = px(rot_y(self.bq.hero + self.sway.head(tp) * LIVE, self.spin(t)))
        near = max(0.0, 11.0 / float(np.linalg.norm(eye - tgt)) - 1.0) if t < 2.2 or t > 12.3 else 0.0   # the camera is close at the start: thinner light, bigger glints
        src, (tex, fb, lit) = tex, self.comp[1]
        fb.use()
        src.use(0), self.hdr2.use(1), self.dep.use(2), self.litx.use(3)
        self.put(self.pixel[0], S=0, G=1, D=2, P=3, CELL=C, PULSE=float(min(1.0, heart * 9)), TT=t, ASH=float(T_BURN - 0.2 < t < T_OUT - 0.1),
                 LV=(0.80, 0.030 * (1 + near) ** 1.7 + 0.030 * float(sm((t - T_BURN) / 0.8) * (1 - sm((t - 12.0) / 0.8)))), HC=px((0, -1.42, 0.42)),
                 BIG=1.0 + 0.75 * near, RING=float((t - T_HIT) / 0.42) if 0 < t - T_HIT < 0.42 else 0.0, H0=(*px(s0[:3]), float(s0[3])), H1=(*px(s1[:3]), float(s1[3])))
        self.pixel[0]["ANCH"].value = (int(round(an[0] / 2)) * 2 % C - C, int(round(an[1] / 2)) * 2 % C - C)
        self.pixel[1].render()
        lit.use()
        ctx.enable(moderngl.DEPTH_TEST)
        ctx.enable(moderngl.BLEND)
        lit.depth_mask = False
        fl = []
        if heart > 0.003:
            # the halo is moved toward the camera, or the petals would cut it with a hard line
            d = np.linalg.norm(eye - herow)
            fl.append([*(herow + (eye - herow) / d * 0.6), 0.85 * (d - 0.6) / d,
                       *(np.array([1.0, 0.30, 0.07]) * 4.2 * heart)])
        if fl:
            rows = np.array([r[:4] + r[4:] + [0] for r in fl], np.float32)
            self.flare_b.write(rows.tobytes())
            self.put(self.flare_p, **common)
            self.flare.render(moderngl.POINTS, vertices=len(fl))
        lit.depth_mask = True

        # post
        ctx.disable(moderngl.BLEND)
        ctx.disable(moderngl.DEPTH_TEST)

        def run(pp, src, dst, **kw):
            dst.use()
            src.use(0)
            self.put(pp[0], S=0, **kw)
            pp[1].render()
        run(self.resolve, tex, self.res[1], SS=SS)
        run(self.resolve, self.glowp, self.res2[1], SS=SS)
        src = self.res2[0]
        for i, (tex, fbo) in enumerate(self.mips):
            run(self.down, src, fbo, TH_=0.0)
            src = tex
        ctx.enable(moderngl.BLEND)
        for i in range(len(self.mips) - 1, 0, -1):
            run(self.up, self.mips[i][0], self.mips[i - 1][1])
        ctx.disable(moderngl.BLEND)
        self.mips[0][0].use(1)
        warm = float(sm((t - 0.3) / 2.5) * (1 - sm((t - 12.0) / 1.8)))
        run(self.final, self.res[0], self.out[1], B=1, BLOOM=0.11, WARM=0.35 + 0.65 * warm, CEN=(0.5, 0.52))
        raw = self.out[1].read(components=3, alignment=1)
        im = np.frombuffer(raw, np.uint8).reshape(H, W, 3)[::-1]
        return im


# --------------------------------------------------------------- run
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scale", type=float, default=None, help="live window scale")
    ap.add_argument("--snap", help="save PNGs at these seconds and exit, e.g. 0,3,6,9,12")
    ap.add_argument("--out", default="snaps", help="output folder for --snap")
    ap.add_argument("--video", help="save as 60 fps mp4 (needs ffmpeg)")
    args = ap.parse_args()

    sc = Scene()
    print(f"ready in {sc.prep_time:.1f}s · {len(sc.bq.rows)} surface patches · {sc.n_pts:,} grains · {sc.gpu}")

    if args.snap:
        import pygame as pg
        os.makedirs(args.out, exist_ok=True)
        for s in sorted(float(v) for v in args.snap.split(",")):
            t1 = time.perf_counter()
            im = sc.render(s)
            p = os.path.join(args.out, f"flame_lily_{s:05.2f}.png")
            pg.image.save(pg.image.frombuffer(im.tobytes(), (W, H), "RGB"), p)
            print(f"saved {p} ({time.perf_counter() - t1:.2f}s)")
        return

    if args.video:
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
               "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-colorspace", "bt709",
               "-color_primaries", "bt709", "-color_trc", "bt709",
               "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", args.video]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        t1 = time.perf_counter()
        for i in range(int(round(T_END * FPS))):
            proc.stdin.write(sc.render(i / FPS).tobytes())
            if i % 60 == 0:
                print(f"\r{i / FPS:5.1f}/{T_END} s", end="", flush=True)
        proc.stdin.close()
        proc.wait()
        print(f"\nwrote {args.video} ({time.perf_counter() - t1:.1f}s)")
        return

    import pygame as pg
    pg.init()
    scale = args.scale or min(1.0, (pg.display.Info().current_h - 120) / H)
    win = pg.display.set_mode((int(W * scale), int(H * scale)))
    pg.display.set_caption("flame lily")
    clock = pg.time.Clock()
    start = time.perf_counter()
    while True:
        for e in pg.event.get():
            if e.type == pg.QUIT or (e.type == pg.KEYDOWN and e.key == pg.K_ESCAPE):
                return
            if e.type == pg.KEYDOWN and e.key == pg.K_SPACE:
                start = time.perf_counter()
        im = sc.render((time.perf_counter() - start) % T_END)
        surf = pg.image.frombuffer(im.tobytes(), (W, H), "RGB")
        win.blit(pg.transform.smoothscale(surf, win.get_size()), (0, 0))
        pg.display.flip()
        clock.tick(FPS)


if __name__ == "__main__":
    main()
