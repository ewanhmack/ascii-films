#!/usr/bin/env python3
"""
ascii_galaxy.py - A big spiral galaxy, seen steeply from the side, in ASCII.

Drawn like a photograph rather than as dots: a cream-white core inside an
orange glow, tightly wound blue spiral arms that read almost as rings, and
broad dark dust lanes whose edges are reddened to orange-brown (dust dims
blue light more than red). Crisp white stars hang in front. The galaxy is
there from the first frame and turns slowly.

Usage
-----
    python ascii_galaxy.py                     # live in the terminal (Ctrl+C quits)
    python ascii_galaxy.py --tilt 65 --angle 15
    python ascii_galaxy.py --out galaxy.mp4

Plus the shared options from ascii_engine.py (--cols, --step, --mono, ...).
"""
import argparse
import math

import numpy as np

from ascii_engine import add_engine_args, run, scene_grid, smoothstep, value_noise_2d, blur, starfield

CREAM = np.array([1.00, 0.95, 0.88], np.float32)     # the core
ORANGE = np.array([1.00, 0.58, 0.28], np.float32)    # glow round the core
BLUE = np.array([0.30, 0.48, 1.00], np.float32)      # young stars in the arms
CYAN = np.array([0.45, 0.80, 1.00], np.float32)      # ... bluer-white in places
VIOLET = np.array([0.62, 0.42, 1.00], np.float32)    # outer disk
GOLD = np.array([1.00, 0.78, 0.48], np.float32)      # older stars between the arms
PINK = np.array([1.00, 0.35, 0.65], np.float32)      # star-forming knots
REDDEN = np.array([0.45, 0.72, 1.00], np.float32)    # dust absorbs blue most
TEX = 1536                                           # texture size (disk coords)
EXTENT = 1.5                                         # texture covers +-EXTENT


class Galaxy:
    def __init__(self, a):
        self.W, self.H = a.width, a.height
        self.aspect = self.W / self.H
        rng = np.random.default_rng(a.seed)
        self.spin = a.spin
        self.exposure = a.exposure
        self.arms = a.arms
        self.pitch = math.radians(a.pitch)
        tilt = math.radians(a.tilt)
        pa = math.radians(a.angle)
        self.size = 1.25 * min(1.0, self.aspect / 1.6)

        # every pixel's place in the disk (the disk is thin, so one point per pixel)
        X, Y = scene_grid(self.W, self.H)
        cp, sp = math.cos(pa), math.sin(pa)
        u = (cp * X + sp * Y) / self.size                 # along the major axis
        v = (-sp * X + cp * Y) / self.size                # along the minor axis
        self.dx, self.dy = u, v / math.cos(tilt)
        self.r = np.hypot(self.dx, self.dy)
        self.lnr = np.log(np.maximum(self.r, 0.02))
        # the bulge is round in 3D, so it is only a little squashed on screen
        rb = np.hypot(u, v / 0.72)
        self.bulge = (1.8 * np.exp(-rb / 0.08) + 0.5 * np.exp(-(rb / 0.17) ** 2))[..., None] \
            * (CREAM + (ORANGE - CREAM) * smoothstep(0.07, 0.3, rb)[..., None])
        self.bulge = self.bulge.astype(np.float32)
        # disk light: bright inner disk, fading out to a soft edge
        r = self.r
        self.disk_amp = (np.exp(-r / 0.42) * smoothstep(1.15, 0.8, r)).astype(np.float32)
        self.warm = smoothstep(0.50, 0.24, r)[..., None].astype(np.float32)
        self.outer = smoothstep(0.6, 1.1, r)[..., None].astype(np.float32)
        self.knot_amp = smoothstep(0.3, 0.45, r).astype(np.float32)
        self.dust_amp = (smoothstep(0.12, 0.3, r) * smoothstep(1.1, 0.75, r)).astype(np.float32)

        # textures in disk coordinates: clumpy star light, and patchy dust
        self.tex_star = value_noise_2d((TEX, TEX), 60, rng, 4)
        self.tex_dust = value_noise_2d((TEX, TEX), 25, rng, 4)
        self.tex_warp = value_noise_2d((TEX, TEX), 8, rng, 3)

        # Stars are drawn one character cell each, so they look the same whether the
        # scene is drawn at 1, 2 or 4 pixels per character (live vs export).
        self.cols = getattr(a, 'cols', None) or self.W // 4
        self.rows = getattr(a, 'rows', None) or self.H // 8
        self.cw, self.chh = self.W // self.cols, self.H // self.rows
        # bright stars of the galaxy itself (fixed in the disk, turning with it)
        n = 300
        sr = np.clip(rng.exponential(0.4, n), 0.1, 1.1)
        self.st_r, self.st_a = sr, rng.uniform(0, 2 * np.pi, n)
        self.st_b = rng.uniform(0.3, 1.0, n) ** 2
        self.tilt, self.pa = tilt, pa
        # background stars: white, a few hundredths of the cells
        self.sky = starfield(self.cols, self.rows, rng, 0.003)

    def lookup(self, tex, x, y):
        i = ((x / EXTENT + 1) * 0.5 * (TEX - 1)).astype(np.int32) % TEX
        j = ((y / EXTENT + 1) * 0.5 * (TEX - 1)).astype(np.int32) % TEX
        return tex[j, i]

    def render(self, t):
        H, W = self.H, self.W
        # the disk turns rigidly (spiral pattern and texture together)
        ang = self.spin * t
        ca, sa = math.cos(ang), math.sin(ang)
        x = ca * self.dx + sa * self.dy
        y = -sa * self.dx + ca * self.dy
        theta = np.arctan2(y, x)
        warp = self.lookup(self.tex_warp, x, y)

        # logarithmic spiral arms, wound tightly, wobbling with the noise
        phase = self.arms * (theta - self.lnr / math.tan(self.pitch)) + 1.6 * warp
        arm = (0.5 + 0.5 * np.cos(phase)) ** 2
        stars = self.lookup(self.tex_star, x, y)
        clump = 0.65 + 0.55 * stars
        disk = self.disk_amp * (0.30 + 1.1 * arm) * clump

        # colour: blue arms (shifting between cyan, blue and violet across the disk),
        # gold between them, orange near the core, pink knots along the arms
        w = warp[..., None]
        young = BLUE + (CYAN - BLUE) * np.clip(0.6 * w, 0, 1) \
            + (VIOLET - BLUE) * np.clip(self.outer - 0.5 * w, 0, 1)
        col = GOLD + (young - GOLD) * np.sqrt(arm)[..., None]
        col = col + (ORANGE - col) * self.warm
        img = disk[..., None] * col + self.bulge
        knot = np.clip((stars - 0.45) * 4, 0, 1) * arm * self.knot_amp
        img += (knot * self.disk_amp * 1.6)[..., None] * PINK

        # dust lanes: just inside each arm, broken up into patches
        lane = (0.5 + 0.5 * np.cos(phase + 1.9)) ** 3
        patch = np.clip(0.55 + 0.9 * self.lookup(self.tex_dust, x, y), 0, 1.4)
        tau = 3.2 * lane * patch * self.dust_amp
        img = img * np.exp(-tau[..., None] * REDDEN)

        # the galaxy's own bright stars
        a = self.st_a + ang
        sx, sy = self.st_r * np.cos(a), self.st_r * np.sin(a) * math.cos(self.tilt)
        cp, sp = math.cos(self.pa), math.sin(self.pa)
        px = (cp * sx - sp * sy) * self.size
        py = (sp * sx + cp * sy) * self.size
        c = ((px + self.aspect) / (2 * self.aspect) * self.cols).astype(np.int32)
        rr = ((1 - py) / 2 * self.rows).astype(np.int32)
        ok = (rr >= 0) & (rr < self.rows) & (c >= 0) & (c < self.cols)
        sparkle = np.zeros((self.rows, self.cols), np.float32)
        np.add.at(sparkle, (rr[ok], c[ok]), self.st_b[ok] * 0.5)
        img += self.cells_to_px(sparkle)[..., None] * np.array([0.9, 0.95, 1.0], np.float32)

        img = img + 0.35 * blur(img, 0.0028 * H)          # glow, the same size at any resolution
        # tone-map by brightness, keeping the hue (the power squeezes the range
        # between the blazing core and the faint outer disk)
        img = np.maximum(img, 0)                           # the FFT blur can ring below zero
        lum = img.mean(-1, keepdims=True) + 1e-6
        img = img * (1 - np.exp(-(lum * self.exposure) ** 0.7)) / lum

        # sky stars on top: white, twinkling, one character each
        ys, xs, b, ph, spd = self.sky
        stars = np.zeros((self.rows, self.cols), np.float32)
        # kept dim-ish so they draw as small marks (+ : ;), not big letters
        stars[ys, xs] = 0.12 + 0.28 * b * (0.6 + 0.4 * np.sin(t * spd + ph))
        return np.maximum(img, self.cells_to_px(stars)[..., None])

    def cells_to_px(self, cells):
        """(rows, cols) -> (H, W): each cell's value fills that character's pixels."""
        out = np.repeat(np.repeat(cells, self.chh, 0), self.cw, 1)
        return np.pad(out, ((0, self.H - out.shape[0]), (0, self.W - out.shape[1])))


def main():
    p = argparse.ArgumentParser(description="ASCII spiral galaxy")
    p.add_argument('--arms', type=int, default=2, help='number of spiral arms')
    p.add_argument('--pitch', type=float, default=11.0, help='how open the arms are, degrees')
    p.add_argument('--tilt', type=float, default=63.0, help='viewing tilt in degrees (0 = face on)')
    p.add_argument('--angle', type=float, default=22.0, help='turn of the disk in the frame, degrees')
    p.add_argument('--spin', type=float, default=0.05, help='rotation speed (radians per second)')
    p.add_argument('--exposure', type=float, default=3.0, help='overall brightness')
    add_engine_args(p)
    p.set_defaults(seed=21, floor=0.07, contrast=0.55, saturation=1.5, edges=0, ramp='dense')
    run(p.parse_args(), Galaxy)


if __name__ == '__main__':
    main()
