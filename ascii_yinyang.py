#!/usr/bin/env python3
"""
ascii_yinyang.py - A spinning yin-yang, in ASCII.

The symbol turns slowly, the S-curve between the halves ripples like ink in
water, the two dots breathe, and faint currents swirl inside each half. A
glowing ring surrounds it with motes of light orbiting.

The dark half (yin) is drawn as a dim colour rather than pure black, so it
still shows up as characters against the black background.

Usage
-----
    python ascii_yinyang.py                     # live in the terminal (Ctrl+C quits)
    python ascii_yinyang.py --theme fire-ice    # classic, fire-ice, jade, sunset, mono-gold
    python ascii_yinyang.py --speed -1          # spin the other way
    python ascii_yinyang.py --out yinyang.mp4

Plus the shared options from ascii_engine.py (--cols, --ramp, --mono, ...).
"""
import argparse
import math

import numpy as np

from ascii_engine import add_engine_args, run, scene_grid, smoothstep, starfield, draw_stars

THEMES = {  # (yang colour, yin colour, ring/glow colour)
    'classic':   ((1.00, 0.97, 0.90), (0.30, 0.32, 0.42), (0.90, 0.85, 0.70)),
    'fire-ice':  ((1.00, 0.55, 0.12), (0.15, 0.45, 1.00), (1.00, 0.80, 0.50)),
    'jade':      ((0.85, 1.00, 0.85), (0.05, 0.45, 0.30), (0.60, 1.00, 0.75)),
    'sunset':    ((1.00, 0.85, 0.45), (0.65, 0.12, 0.35), (1.00, 0.55, 0.35)),
    'mono-gold': ((1.00, 0.86, 0.45), (0.35, 0.24, 0.08), (1.00, 0.80, 0.40)),
}


class YinYang:
    def __init__(self, a):
        self.W, self.H = a.width, a.height
        self.X, self.Y = scene_grid(self.W, self.H)
        self.px = 2.0 / self.H
        self.R = 0.78
        yang, yin, ring = THEMES[a.theme]
        self.yang = np.array(yang, np.float32)
        self.yin = np.array(yin, np.float32)
        self.ring = np.array(ring, np.float32)
        self.speed = a.speed
        self.flow = a.flow
        rng = np.random.default_rng(a.seed)
        self.stars = starfield(self.W, self.H, rng, 0.0012)
        self.motes = rng.uniform(0, 1, (48, 4))
        self.r = np.hypot(self.X, self.Y)

    def render(self, t):
        X, Y, R = self.X, self.Y, self.R
        e = self.px * 1.2                     # antialias width
        img = np.zeros((self.H, self.W, 3), np.float32)
        draw_stars(img, self.stars, t, (0.7, 0.75, 0.9))

        breathe = 1 + 0.02 * math.sin(t * 0.8)
        Rb = R * breathe
        th = t * 0.6 * self.speed             # rotation angle: anticlockwise on screen
        c, s = math.cos(th), math.sin(th)
        xr = c * X + s * Y                    # rotate the coordinates the other way
        yr = -s * X + c * Y
        r = self.r
        inside = r < Rb

        # flowing S-curve: ripple the boundary, strongest away from the rim
        fall = np.clip(1 - (r / Rb) ** 2, 0, 1)
        xw = xr + self.flow * 0.05 * np.sin(yr * 7 + t * 2.2) * fall
        yw = yr + self.flow * 0.03 * np.sin(xr * 6 - t * 1.7) * fall

        # 1 = yang (light), 0 = yin (dark)
        wv = smoothstep(-e, e, xw)
        d_top = np.hypot(xw, yw - Rb / 2)
        d_bot = np.hypot(xw, yw + Rb / 2)
        wv = wv + (1 - wv) * smoothstep(e, -e, d_top - Rb / 2)
        wv = wv * smoothstep(-e, e, d_bot - Rb / 2)
        dot = Rb / 8 * (1 + 0.18 * math.sin(t * 1.6))
        wv = wv * smoothstep(-e, e, d_top - dot)
        wv = wv + (1 - wv) * smoothstep(e, -e, d_bot - dot)

        # swirling currents inside each half
        phi = np.arctan2(yr, xr)
        swirl = 0.5 + 0.5 * np.sin(phi * 3 + r * 14 - t * 2.5 * self.speed)
        swirl2 = 0.5 + 0.5 * np.sin(phi * 5 - r * 22 + t * 1.8)
        yang = self.yang * (0.82 + 0.12 * swirl + 0.06 * swirl2)[..., None]
        yin = self.yin * (0.55 + 0.35 * swirl2 + 0.1 * swirl)[..., None]
        col = yin * (1 - wv[..., None]) + yang * wv[..., None]

        # gentle dome shading + highlight from the upper left
        dome = 0.7 + 0.3 * np.sqrt(np.clip(1 - (r / Rb) ** 2, 0, 1))
        hl = np.exp(-(((X + 0.3 * R) ** 2 + (Y - 0.35 * R) ** 2) / (0.25 * R) ** 2)) * 0.25
        col = col * dome[..., None] + hl[..., None] * self.ring

        a = smoothstep(Rb + e, Rb - e, r)[..., None]
        img = img * (1 - a) + col * a

        # glowing ring and outer halo
        pulse = 0.75 + 0.25 * math.sin(t * 1.3)
        ring = np.exp(-((r - Rb - 0.035) / 0.012) ** 2) * pulse
        halo = np.exp(-np.maximum(r - Rb, 0) / 0.09) * (r > Rb) * 0.35 * pulse
        img += self.ring * (ring + halo)[..., None]

        # motes of light orbiting the symbol
        m = self.motes
        ang = m[:, 0] * 2 * np.pi + t * (0.25 + 0.35 * m[:, 1]) * self.speed
        rad = Rb + 0.08 + 0.3 * m[:, 2]
        mx, my = rad * np.cos(ang), rad * np.sin(ang)
        aspect = self.W / self.H
        ci = ((mx + aspect) / (2 * aspect) * self.W).astype(int)
        ri = ((1 - my) / 2 * self.H).astype(int)
        ok = (ci >= 1) & (ci < self.W - 1) & (ri >= 1) & (ri < self.H - 1)
        b = (0.5 + 0.5 * np.sin(t * 3 + m[:, 3] * 30)) * 0.9
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                img[ri[ok] + dr, ci[ok] + dc] += self.ring * b[ok, None] * (1.0 if dr == dc == 0 else 0.35)
        return np.clip(img, 0, 1.5)


def main():
    p = argparse.ArgumentParser(description="ASCII yin-yang")
    p.add_argument('--theme', default='classic', choices=sorted(THEMES))
    p.add_argument('--speed', type=float, default=1.0, help='spin speed (negative = reverse)')
    p.add_argument('--flow', type=float, default=1.0, help='how much the S-curve ripples (0 = still)')
    add_engine_args(p)
    p.set_defaults(seed=4, floor=0.06, contrast=0.8, saturation=1.3)
    run(p.parse_args(), YinYang)


if __name__ == '__main__':
    main()
