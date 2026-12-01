#!/usr/bin/env python3
"""
ascii_creation.py - The two hands from Michelangelo's Creation of Adam, in ASCII.

God's hand (lavender sleeve, index finger pointing) slides in from the upper
right and Adam's languid hand from the lower left. They slowly close the gap,
Adam's finger rising to meet God's, and hold with their fingertips almost
touching before withdrawing - then the cycle repeats.

The hands are built from tapered 3D tubes (forearm, palm, three-segment
fingers) merged into a height map and shaded as real 3D forms.

Usage
-----
    python ascii_creation.py                     # live in the terminal (Ctrl+C quits)
    python ascii_creation.py --cycle 16          # slower approach
    python ascii_creation.py --spark gold        # add a thin spark (blue, gold, white, violet)
    python ascii_creation.py --out creation.mp4

Plus the shared options from ascii_engine.py (--cols, --ramp, --mono, ...).
"""
import argparse
import math
import sys

import numpy as np

from ascii_engine import add_engine_args, run, scene_grid, smoothstep, value_noise_2d

SPARKS = {
    'blue':   (0.55, 0.80, 1.00),
    'gold':   (1.00, 0.82, 0.45),
    'white':  (1.00, 1.00, 1.00),
    'violet': (0.80, 0.55, 1.00),
}

MATERIALS = [
    np.array([0.90, 0.66, 0.52], np.float32),   # 0 Adam's skin
    np.array([0.93, 0.74, 0.62], np.float32),   # 1 God's skin
    np.array([0.78, 0.55, 0.70], np.float32),   # 2 God's sleeve
]


def rot_about(points, cx, cy, ang):
    c, s = math.cos(ang), math.sin(ang)
    out = []
    for x, y in points:
        dx, dy = x - cx, y - cy
        out.append((cx + c * dx - s * dy, cy + s * dx + c * dy))
    return out


def chain(points, radii, z, mat, parts):
    for i in range(len(points) - 1):
        parts.append((points[i], points[i + 1], radii[i], radii[i + 1], z, mat))


def god_hand(t, dx, dy):
    """Right hand, palm down, index finger pointing left."""
    P = []
    o = lambda pts: [(x + dx, y + dy) for x, y in pts]
    curl = 0.05 * math.sin(t * 0.9)
    # sleeve and forearm
    chain(o([(2.4, 0.50), (1.32, 0.30)]), [0.22, 0.20], 0.06, 2, P)
    chain(o([(1.55, 0.34), (0.95, 0.20)]), [0.135, 0.115], 0.0, 1, P)
    # palm (side view, so a thick tube) and thumb
    chain(o([(0.97, 0.20), (0.80, 0.16), (0.62, 0.12)]), [0.115, 0.115, 0.10], 0.0, 1, P)
    knuck = (0.62 + dx, 0.12 + dy)
    chain(rot_about(o([(0.86, 0.12), (0.76, 0.05), (0.66, 0.025), (0.58, 0.02)]), *knuck, 0.0),
          [0.055, 0.047, 0.04, 0.034], -0.03, 1, P)
    # index finger: straight and pointing, with a slight tremor
    idx = rot_about(o([(0.62, 0.135), (0.46, 0.115), (0.33, 0.10), (0.22, 0.09)]),
                    *knuck, 0.015 * math.sin(t * 2.3))
    chain(idx, [0.047, 0.042, 0.037, 0.031], 0.03, 1, P)
    # the other fingers relaxed and gently curling
    chain(rot_about(o([(0.63, 0.085), (0.48, 0.05), (0.37, 0.02), (0.30, -0.01)]), *knuck, curl),
          [0.046, 0.041, 0.036, 0.03], 0.0, 1, P)
    chain(rot_about(o([(0.66, 0.045), (0.53, 0.0), (0.45, -0.04), (0.41, -0.08)]), *knuck, 1.4 * curl),
          [0.044, 0.039, 0.034, 0.028], -0.01, 1, P)
    chain(rot_about(o([(0.70, 0.01), (0.60, -0.035), (0.54, -0.075), (0.52, -0.11)]), *knuck, 1.8 * curl),
          [0.038, 0.034, 0.03, 0.025], -0.02, 1, P)
    return P, idx[-1]


def adam_hand(lift, dx, dy):
    """Left hand, wrist bent, fingers hanging, index finger lifted by `lift` radians."""
    P = []
    o = lambda pts: [(x + dx, y + dy) for x, y in pts]
    chain(o([(-2.4, -0.42), (-1.6, -0.20), (-0.97, 0.04)]), [0.15, 0.135, 0.11], 0.0, 0, P)
    chain(o([(-0.98, 0.045), (-0.82, 0.05), (-0.66, 0.03)]), [0.108, 0.108, 0.097], 0.0, 0, P)
    knuck = (-0.66 + dx, 0.03 + dy)
    # thumb lying along the top of the hand
    chain(o([(-0.88, 0.07), (-0.77, 0.12), (-0.67, 0.135), (-0.59, 0.13)]),
          [0.05, 0.044, 0.038, 0.032], 0.04, 0, P)
    idx = rot_about(o([(-0.66, 0.055), (-0.51, 0.055), (-0.39, 0.025), (-0.30, -0.015)]), *knuck, lift)
    chain(idx, [0.045, 0.04, 0.035, 0.03], 0.02, 0, P)
    chain(rot_about(o([(-0.66, 0.01), (-0.54, -0.03), (-0.47, -0.09), (-0.45, -0.145)]), *knuck, 0.3 * lift),
          [0.045, 0.04, 0.035, 0.029], 0.0, 0, P)
    chain(o([(-0.68, -0.02), (-0.58, -0.065), (-0.53, -0.115), (-0.52, -0.165)]),
          [0.042, 0.038, 0.033, 0.028], -0.01, 0, P)
    chain(o([(-0.71, -0.045), (-0.63, -0.09), (-0.60, -0.13), (-0.595, -0.17)]),
          [0.036, 0.032, 0.028, 0.024], -0.02, 0, P)
    return P, idx[-1]


class Creation:
    def __init__(self, a):
        self.W, self.H = a.width, a.height
        self.X, self.Y = scene_grid(self.W, self.H)
        self.aspect = self.W / self.H
        self.px = 2.0 / self.H
        self.scale = min(1.0, self.aspect / 1.78) * a.zoom  # fit narrower windows
        rng = np.random.default_rng(a.seed)
        self.clouds = value_noise_2d((256, 512), 5, rng, 4)
        self.spark = None if a.spark == 'none' else np.array(SPARKS[a.spark], np.float32)
        self.cycle = a.cycle
        # choreo(t) -> (offset, progress); replaceable (the film makes the hands touch)
        self.choreo = lambda t: choreography(t, self.cycle)
        self.tips = None                  # fingertip positions on screen, after render()

    def _box(self, ax, ay, bx, by, r):
        s = self.scale
        x0, x1 = (min(ax, bx) - r) * s, (max(ax, bx) + r) * s
        y0, y1 = (min(ay, by) - r) * s, (max(ay, by) + r) * s
        c0 = max(0, int((x0 + self.aspect) / (2 * self.aspect) * self.W))
        c1 = min(self.W, int((x1 + self.aspect) / (2 * self.aspect) * self.W) + 2)
        r0 = max(0, int((1 - y1) / 2 * self.H))
        r1 = min(self.H, int((1 - y0) / 2 * self.H) + 2)
        if c1 <= c0 or r1 <= r0:
            return None
        return slice(r0, r1), slice(c0, c1)

    def render(self, t):
        X, Y = self.X / self.scale, self.Y / self.scale
        H, W = self.H, self.W
        px = self.px / self.scale

        # Choreography: slide in, close the gap, hold almost touching, withdraw.
        off, prog = self.choreo(t)
        g_dx, g_dy = -0.1975 + off, -0.09 + 0.3 * off + 0.006 * math.sin(t * 0.7)
        a_dx, a_dy = 0.2775 - off, -0.01 - 0.3 * off + 0.005 * math.sin(t * 0.55 + 1)
        gp, gtip = god_hand(t, g_dx, g_dy)
        ap, atip = adam_hand(0.07 * prog + 0.01 * math.sin(t * 0.9), a_dx, a_dy)
        s = self.scale
        self.tips = ((gtip[0] * s, gtip[1] * s), (atip[0] * s, atip[1] * s))

        # ---- height map from all the tubes ----------------------------
        hz = np.full((H, W), -1e9, np.float32)   # height + layer offset
        mat = np.full((H, W), -1, np.int8)
        for (a_, b_, ra, rb, z, m) in ap + gp:
            sl = self._box(a_[0], a_[1], b_[0], b_[1], max(ra, rb))
            if sl is None:
                continue
            Xs, Ys = X[sl], Y[sl]
            sx, sy = b_[0] - a_[0], b_[1] - a_[1]
            l2 = sx * sx + sy * sy + 1e-12
            tt = np.clip(((Xs - a_[0]) * sx + (Ys - a_[1]) * sy) / l2, 0, 1)
            d2 = (Xs - a_[0] - tt * sx) ** 2 + (Ys - a_[1] - tt * sy) ** 2
            r = ra + tt * (rb - ra)
            h = np.sqrt(np.clip(r * r - d2, 0, None))
            val = np.where(h > 0, h + z, -1e9)
            upd = val > hz[sl]
            hz[sl] = np.where(upd, val, hz[sl])
            mat[sl] = np.where(upd, m, mat[sl])

        solid = mat >= 0
        hmap = np.where(solid, hz, 0.0).astype(np.float32)
        gy_, gx_ = np.gradient(hmap, px)
        gx_ = np.clip(gx_, -6, 6); gy_ = np.clip(-gy_, -6, 6)   # rows go down; y goes up
        nlen = np.sqrt(gx_ ** 2 + gy_ ** 2 + 1)
        nx, ny, nz = -gx_ / nlen, -gy_ / nlen, 1 / nlen

        # key light from the upper left
        L = np.array([-0.45, 0.65, 0.62]); L /= np.linalg.norm(L)
        diff = np.clip(nx * L[0] + ny * L[1] + nz * L[2], 0, 1)
        Hh = L + np.array([0, 0, 1.0]); Hh /= np.linalg.norm(Hh)
        spec = np.clip(nx * Hh[0] + ny * Hh[1] + nz * Hh[2], 0, 1) ** 24

        base = np.zeros((H, W, 3), np.float32)
        for m, col in enumerate(MATERIALS):
            base[mat == m] = col
        fold = 0.85 + 0.15 * np.sin((X * 0.5 + Y) * 38 + np.sin(X * 6) * 1.5)  # robe folds
        base[mat == 2] *= fold[mat == 2][:, None]
        skin = base * (0.16 + 0.95 * diff)[..., None] + 0.18 * spec[..., None]

        # ---- background: dark sky with slow clouds -------------------
        cx = ((X * 40 + t * 3.0).astype(np.int32)) % 512
        cy = ((Y * 40 + 128).astype(np.int32)) % 256
        cl = smoothstep(0.0, 0.8, self.clouds[cy, cx])
        sky = (np.array([0.05, 0.05, 0.08], np.float32) * (1 + 0.5 * Y)[..., None]
               + np.array([0.20, 0.17, 0.16], np.float32) * (cl * 0.2)[..., None])
        img = np.where(solid[..., None], skin, sky)

        # ---- optional spark: a thin arc, only when the fingers are close --
        gap = gtip[0] - atip[0]
        near = float(smoothstep(0.16, 0.06, gap))
        if self.spark is not None and near > 0:
            r = np.random.default_rng(int(t * 12))   # re-forms ~12 times a second
            n = 7
            ts = np.linspace(0, 1, n)
            ax_, ay_ = atip[0] + 0.03, atip[1]
            bx_, by_ = gtip[0] - 0.03, gtip[1]
            jx = ax_ + (bx_ - ax_) * ts
            jy = ay_ + (by_ - ay_) * ts + np.sin(ts * np.pi) * r.normal(0, 0.012, n)
            sl = self._box(min(jx), min(jy), max(jx), max(jy), 0.03)
            if sl is not None:
                Xs, Ys = X[sl], Y[sl]
                dmin = np.full(Xs.shape, 1e9, np.float32)
                for i in range(n - 1):
                    sx, sy = jx[i + 1] - jx[i], jy[i + 1] - jy[i]
                    l2 = sx * sx + sy * sy + 1e-12
                    tt = np.clip(((Xs - jx[i]) * sx + (Ys - jy[i]) * sy) / l2, 0, 1)
                    dmin = np.minimum(dmin, np.hypot(Xs - jx[i] - tt * sx, Ys - jy[i] - tt * sy))
                flick = near * (0.6 + 0.4 * math.sin(t * 23) * math.sin(t * 7))
                img[sl] += self.spark * (flick * np.exp(-dmin / 0.008))[..., None]
        return np.clip(img, 0, 1.5)


def ease_out(x):
    return 1 - (1 - x) ** 3


def choreography(t, cycle):
    """Hand offset (0 = almost touching, 1.5 = off screen) and approach progress."""
    u = (t % cycle) / cycle
    if u < 0.25:                                   # slide into frame, slowing down
        return 1.5 + (0.32 - 1.5) * ease_out(u / 0.25), 0.0
    if u < 0.62:                                   # slowly close the gap
        k = float(smoothstep(0.0, 1.0, (u - 0.25) / 0.37))
        return 0.32 * (1 - k), k
    if u < 0.82:                                   # hold, edging closer and back
        k = (u - 0.62) / 0.2
        return 0.012 * (1 - math.cos(k * 2 * math.pi)) * 0.5, 1.0
    k = (u - 0.82) / 0.18                          # withdraw out of frame
    return 1.5 * k ** 2.5, 1.0 - k


def main():
    p = argparse.ArgumentParser(description="ASCII Creation of Adam hands")
    p.add_argument('--spark', default='none', choices=['none'] + sorted(SPARKS),
                   help='thin spark between the fingertips when they nearly touch (default none)')
    p.add_argument('--cycle', type=float, default=12.0,
                   help='seconds for one in -> almost touch -> out cycle')
    p.add_argument('--zoom', type=float, default=2.2, help='how close in on the hands')
    add_engine_args(p)
    p.set_defaults(seed=9, floor=0.08, contrast=0.8, saturation=1.3)
    a = p.parse_args()
    if '--frames' not in sys.argv:
        a.frames = round(a.cycle * a.fps)          # export exactly one cycle
    run(a, Creation)


if __name__ == '__main__':
    main()
