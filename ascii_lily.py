#!/usr/bin/env python3
"""
ascii_lily.py - A lily flower blooming, in ASCII.

A green bud on its stem swells, then six petals - three outer, three inner -
peel open and curl back, revealing the speckled throat, six stamens with
orange pollen-laden anthers and the central style. Once open it sways gently
in the breeze, petals breathing.

The flower is built in 3D (each petal is a curved, cupped surface that
unfolds from the closed bud) and drawn with a depth buffer and lighting.

Usage
-----
    python ascii_lily.py                       # live in the terminal (Ctrl+C quits)
    python ascii_lily.py --colour stargazer    # stargazer, white, tiger, lavender
    python ascii_lily.py --out lily.mp4

Plus the shared options from ascii_engine.py (--cols, --step, --mono, ...).
"""
import argparse
import math

import numpy as np

from ascii_engine import add_engine_args, run, scene_grid, smoothstep, blur

COLOURS = {  # (petal tip, petal centre stripe / throat, speckles, bud green)
    'stargazer': ((1.00, 0.82, 0.90), (0.92, 0.18, 0.45), (0.55, 0.05, 0.20), (0.45, 0.70, 0.30)),
    'white':     ((1.00, 1.00, 0.97), (0.95, 0.95, 0.70), (0.55, 0.40, 0.20), (0.50, 0.75, 0.35)),
    'tiger':     ((1.00, 0.55, 0.15), (1.00, 0.38, 0.05), (0.20, 0.06, 0.04), (0.45, 0.65, 0.25)),
    'lavender':  ((0.88, 0.78, 1.00), (0.62, 0.38, 0.92), (0.30, 0.12, 0.45), (0.45, 0.70, 0.35)),
}
LIGHT = np.array([-0.4, 0.6, 0.7])
LIGHT = LIGHT / np.linalg.norm(LIGHT)


def ease(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


class Lily:
    def __init__(self, a):
        self.W, self.H = a.width, a.height
        self.aspect = self.W / self.H
        self.px = 2.0 / self.H
        self.bloom = a.bloom
        tip, mid, speck, green = (np.array(c, np.float32) for c in COLOURS[a.colour])
        self.cols = (tip, mid, speck, green)
        rng = np.random.default_rng(a.seed)
        self.scale = 1.45 * min(1.0, self.aspect / 1.3)
        self.lift = 0.40                              # flower centre above the middle
        # petal surface sampling grid: s along the petal (0 base -> 1 tip), w across
        self.ns, self.nw = 70, 36
        self.s = np.linspace(0, 1, self.ns)[:, None]
        self.w = np.linspace(-1, 1, self.nw)[None, :]
        self.speckle = rng.random((self.ns, self.nw)) < 0.06

    # ---- one petal as a cloud of surface points ---------------------------
    def petal(self, k, open_, t, inner):
        s, w = self.s, self.w
        length = 0.92 if not inner else 0.86
        width = 0.30 if not inner else 0.26
        az = k * 2 * math.pi / 3 + (math.pi / 3 if inner else 0.0) + 0.25
        breathe = 0.03 * math.sin(t * 1.3 + k * 2.1) * open_
        # opening: from straight up (closed bud) to splayed out and curled back
        lean = (0.05 + 1.55 * open_ + breathe) * s ** (0.55 + 0.3 * open_)
        curl = 3.2 * open_ ** 1.5 * np.clip(s - 0.4, 0, None) ** 2    # tips roll right back
        ang = lean + curl
        # walk along the petal: each step goes in direction (sin ang out, cos ang up)
        ds = length / (self.ns - 1)
        d_out = np.cumsum(np.sin(ang) * ds, axis=0) - np.sin(ang[:1]) * ds
        d_up = np.cumsum(np.cos(ang) * ds, axis=0) - np.cos(ang[:1]) * ds
        # width: narrow base, widest ~40% along, pointed tip
        half = width * np.sin(np.pi * np.clip(s, 0, 1) ** 0.75) * (1 - 0.15 * s)
        # closed bud: petals overlap tightly; open: they spread
        half = half * (0.75 + 0.25 * open_)
        cup = 0.35 * half * (w ** 2) * (1 - 0.6 * open_)      # cupped inwards when closed
        lx = w * half                                         # across
        lr = d_out - cup                                      # out from the centre
        ly = d_up + 0.08 * (1 - open_) * w ** 2               # up
        ca, sa = math.cos(az), math.sin(az)
        x = lr * ca - lx * sa
        z = lr * sa + lx * ca
        y = ly + 0.0 * x
        # normal from the surface (finite differences)
        p = np.stack([x, y, z], -1)
        du = np.gradient(p, axis=0)
        dv = np.gradient(p, axis=1)
        nrm = np.cross(du, dv)
        nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True) + 1e-9
        # colour: tip pale, centre stripe deep, speckles near the throat
        tip, mid, speck, green = self.cols
        stripe = np.exp(-(w / (0.35 + 0.3 * s)) ** 2) * (1 - 0.6 * s)
        colr = tip * (1 - stripe[..., None]) + mid * stripe[..., None]
        throat = (self.speckle & (s < 0.55) & (np.abs(w) < 0.75))
        colr = np.where(throat[..., None], speck, colr)
        # green at the base, and the whole bud green before it opens
        g = np.clip(1 - s / 0.18, 0, 1)[..., None] * np.ones_like(w)[..., None]
        bud_green = np.clip(1.3 - 1.6 * open_, 0, 1)
        g = np.maximum(g, bud_green * (0.4 + 0.6 * s[..., None] * 0 + 0.6))
        colr = colr * (1 - g) + green * g
        return p, nrm, colr

    def render(self, t):
        H, W = self.H, self.W
        img = np.zeros((H, W, 3), np.float32)
        zbuf = np.full((H, W), -1e9, np.float32)
        b = t / self.bloom
        swell = ease(b / 0.3)                         # bud swells first
        open_out = ease((b - 0.25) / 0.6)             # outer petals open
        open_in = ease((b - 0.4) / 0.6)               # inner ones a moment later
        sway = 0.05 * math.sin(t * 0.7) * ease((b - 0.8) / 0.3)
        tilt = 0.55                                   # we look slightly down into it
        sc = self.scale

        def draw(points, normals, colours, size):
            pts = points.reshape(-1, 3)
            nr = normals.reshape(-1, 3)
            cl = colours.reshape(-1, 3)
            # sway about the base, then tilt towards the viewer
            x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
            x2 = x * math.cos(sway) - y * math.sin(sway)
            y2 = x * math.sin(sway) + y * math.cos(sway)
            ct, st = math.cos(tilt), math.sin(tilt)
            y3 = y2 * ct - z * st
            z3 = y2 * st + z * ct
            nx, ny, nz = nr[:, 0], nr[:, 1], nr[:, 2]
            ny3 = ny * ct - nz * st
            nz3 = ny * st + nz * ct
            nvec = np.stack([nx, ny3, nz3], 1)
            lam = np.abs(nvec @ LIGHT)                 # two-sided petals
            shade = 0.35 + 0.75 * lam
            cpx = (x2 * sc + self.aspect) / (2 * self.aspect) * W
            cpy = (1 - (y3 * sc - self.lift)) / 2 * H
            ci, ri = cpx.astype(int), cpy.astype(int)
            rad = max(1, int(size * sc / self.px))
            colr = cl * shade[:, None]
            for dr in range(-rad, rad + 1):
                for dc in range(-rad, rad + 1):
                    r_, c_ = ri + dr, ci + dc
                    ok = (r_ >= 0) & (r_ < H) & (c_ >= 0) & (c_ < W)
                    r_, c_, zz, cc = r_[ok], c_[ok], z3[ok], colr[ok]
                    front = zz > zbuf[r_, c_]
                    order = np.argsort(zz[front])        # nearest written last
                    rr, cc2, zz2, col2 = r_[front][order], c_[front][order], zz[front][order], cc[front][order]
                    zbuf[rr, cc2] = np.maximum(zbuf[rr, cc2], zz2)
                    img[rr, cc2] = col2

        # stem and two leaves
        tip, mid, speck, green = self.cols
        ys = np.linspace(-1.6, 0.0, 120)
        stem = np.stack([0.03 * np.sin(ys * 2.0), ys, 0 * ys], 1)
        draw(stem[:, None, :], np.tile([0, 0, 1.0], (120, 1, 1)),
             np.tile(green * 0.8, (120, 1, 1)), 0.022)
        for side in (-1, 1):
            u = np.linspace(0, 1, 50)[:, None]
            v = np.linspace(-1, 1, 12)[None, :]
            lw = 0.08 * np.sin(np.pi * u)
            lx = side * (0.05 + 0.55 * u) + 0 * v
            ly = -1.1 + 0.25 * side * 0 + 0.45 * u - 0.35 * u ** 2 + v * lw * 0.3
            lz = v * lw
            leaf = np.stack([lx * np.ones_like(v), ly, lz * np.ones_like(u)], -1)
            draw(leaf, np.tile([0, 0, 1.0], leaf.shape[:2] + (1,)),
                 np.tile(green * (0.75 + 0.25 * side), leaf.shape[:2] + (1,)), 0.012)

        # petals: outer three, inner three; the bud is fatter as it swells
        for inner in (False, True):
            op = open_in if inner else open_out
            for k in range(3):
                p, n_, c_ = self.petal(k, op, t, inner)
                p = p * np.array([0.55 + 0.45 * swell, 0.75 + 0.25 * swell, 0.55 + 0.45 * swell])
                draw(p, n_, c_, 0.012)

        # stamens and style, revealed as the flower opens
        reveal = ease((b - 0.62) / 0.33)
        if reveal > 0:
            for k in range(7):
                style = k == 6
                az = k * 2 * math.pi / 6 + 0.5
                spread = 0.0 if style else 0.32 * reveal
                u = np.linspace(0, 1, 40)
                length = (0.62 if style else 0.55) * reveal
                fx = spread * u * math.cos(az)
                fz = spread * u * math.sin(az)
                fy = 0.18 + length * u - (0.0 if style else 0.08 * u ** 2)
                fil = np.stack([fx, fy, fz], 1)[:, None, :]
                colf = np.tile(np.array([0.75, 0.85, 0.45], np.float32) if style
                               else np.array([0.85, 0.90, 0.70], np.float32), (40, 1, 1))
                draw(fil, np.tile([0, 0, 1.0], (40, 1, 1)), colf, 0.006)
                # anther (or the style's knob)
                end = fil[-1, 0]
                blob = end + np.random.default_rng(k).normal(0, 0.025, (40, 3))
                cb = np.array([0.55, 0.75, 0.30] if style else [0.95, 0.42, 0.08], np.float32)
                draw(blob[:, None, :], np.tile([0, 0, 1.0], (40, 1, 1)), np.tile(cb, (40, 1, 1)), 0.012)

        img = img + 0.35 * blur(img, 1.5)
        return np.clip(img, 0, 1.3)


def main():
    p = argparse.ArgumentParser(description="ASCII lily blooming")
    p.add_argument('--colour', '--color', dest='colour', default='stargazer', choices=sorted(COLOURS))
    p.add_argument('--bloom', type=float, default=8.0, help='seconds for the lily to open')
    add_engine_args(p)
    p.set_defaults(seed=5, floor=0.05, contrast=0.75, saturation=1.3, edges=0.5)
    run(p.parse_args(), Lily)


if __name__ == '__main__':
    main()
