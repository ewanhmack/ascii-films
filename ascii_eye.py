#!/usr/bin/env python3
"""
ascii_eye.py - A human eye looking around, in ASCII.

The eyeball is a shaded sphere, so the iris foreshortens into an ellipse as it
turns. The eye darts between points (saccades), blinks every few seconds, the
pupil slowly dilates and contracts, and the lids follow the gaze up and down.

Usage
-----
    python ascii_eye.py                       # live in the terminal (Ctrl+C quits)
    python ascii_eye.py --iris blue           # brown, hazel, green, blue, grey, red
    python ascii_eye.py --out eye.mp4
    python ascii_eye.py --out eye.png --start 2.5

Plus the shared options from ascii_engine.py (--cols, --ramp, --mono, ...).
"""
import argparse
import math

import numpy as np

from ascii_engine import add_engine_args, run, scene_grid, smoothstep, value_noise_2d

IRIS = {  # (inner colour near pupil, outer colour)
    'hazel': ((0.80, 0.50, 0.12), (0.30, 0.55, 0.30)),
    'brown': ((0.55, 0.30, 0.10), (0.40, 0.22, 0.08)),
    'green': ((0.75, 0.65, 0.20), (0.15, 0.60, 0.30)),
    'blue':  ((0.55, 0.70, 0.85), (0.15, 0.40, 0.90)),
    'grey':  ((0.70, 0.72, 0.70), (0.40, 0.48, 0.55)),
    'red':   ((1.00, 0.55, 0.10), (0.85, 0.08, 0.05)),
}

SKIN = np.array([0.62, 0.40, 0.30], np.float32)
SCLERA = np.array([0.95, 0.92, 0.88], np.float32)


def ease(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


class Eye:
    def __init__(self, a):
        self.W, self.H = a.width, a.height
        self.X0, self.Y0 = scene_grid(self.W, self.H)
        self.X, self.Y = self.X0, self.Y0
        self.aspect = self.W / self.H
        self.scale = min(1.0, (self.aspect - 0.15) / 1.25)  # fit narrow windows
        self.inner, self.outer = (np.array(c, np.float32) for c in IRIS[a.iris])
        rng = np.random.default_rng(a.seed)

        # Iris texture in (angle, radius): radial fibres + crypts.
        fib = value_noise_2d((64, 512), 40, rng, 3)          # rows = radius, cols = angle
        crypt = value_noise_2d((64, 512), 12, rng, 2)
        self.iris_tex = (0.75 + 0.18 * fib + 0.12 * np.clip(crypt, -1, 0)).astype(np.float32)
        self.vein_tex = value_noise_2d((256, 256), 30, rng, 3)

        # Gaze schedule: hold, then a quick saccade to a new point.
        self.g_t, self.g_x, self.g_y = [0.0], [0.0], [0.0]
        t = 0.0
        while t < 3600:
            t += rng.uniform(0.5, 1.8)
            self.g_t.append(t)
            if rng.random() < 0.15:  # look back to centre now and then
                self.g_x.append(rng.uniform(-0.15, 0.15)); self.g_y.append(rng.uniform(-0.1, 0.1))
            else:
                self.g_x.append(rng.uniform(-1, 1)); self.g_y.append(rng.uniform(-0.7, 0.6))
        self.g_t, self.g_x, self.g_y = map(np.array, (self.g_t, self.g_x, self.g_y))
        # Blink times
        # Blinks: first one early, then every 2-4.5 s, sometimes a double blink.
        blinks, bt = [], 1.2
        while bt < 3600:
            blinks.append(bt)
            if rng.random() < 0.35:
                blinks.append(bt + 0.38)
            bt += rng.uniform(2.0, 4.5)
        self.blinks = np.array(blinks)
        self.blink_speed = a.blink
        # Hooks (used by ascii_film.py):
        self.full_skin = getattr(a, 'full_skin', False)  # skin fills the screen, no fade to black
        self.lid_scale = 1.0       # >1 opens the eyelids wider than the eye (lids sweeping in)
        self.lid_scale_y = None    # separate vertical lid scale (None = same as lid_scale)
        self.vignette = 1.0        # how much the skin fades to black away from the eye
        self.inside_image = None   # image to show between the lids instead of the eyeball
        self.iris_image = None     # image to show inside the iris instead of iris + pupil

    def set_camera(self, cx, cy, zoom):
        """Look at screen point (cx, cy) magnified by zoom (1 = normal view)."""
        self.X = self.X0 / zoom + cx
        self.Y = self.Y0 / zoom + cy

    def gaze(self, t):
        i = np.searchsorted(self.g_t, t) - 1
        i = max(0, min(i, len(self.g_t) - 2))
        k = ease((t - self.g_t[i]) / 0.11)           # saccades take ~0.1 s
        gx = self.g_x[i - 1 if i else 0] + (self.g_x[i] - self.g_x[i - 1 if i else 0]) * k
        gy = self.g_y[i - 1 if i else 0] + (self.g_y[i] - self.g_y[i - 1 if i else 0]) * k
        # tiny drift / tremor between saccades
        gx += 0.015 * math.sin(t * 7.1) + 0.01 * math.sin(t * 13.3)
        gy += 0.012 * math.sin(t * 5.3 + 1)
        return gx, gy

    def openness(self, t):
        j = np.searchsorted(self.blinks, t)
        d = min(abs(t - self.blinks[j - 1]) if j else 9, abs(self.blinks[min(j, len(self.blinks) - 1)] - t))
        dur = 0.16 / self.blink_speed
        return 1.0 - (1 - smoothstep(0, dur, d)) ** 1.0

    def render(self, t):
        s = self.scale
        X, Y = self.X / s, self.Y / s
        gx, gy = self.gaze(t)
        o = float(self.openness(t))
        pupil = 0.36 + 0.07 * math.sin(t * 0.7) + 0.03 * math.sin(t * 2.3)

        # ---- eyelid shape ----------------------------------------------
        F = self.lid_scale
        Fy = F if self.lid_scale_y is None else self.lid_scale_y
        w = 1.0 * F
        xn = np.clip(X / w, -1, 1)
        span = np.clip(1 - xn ** 2, 0, 1)
        yu_open = Fy * (0.40 * span ** 0.72 * (1 + 0.18 * xn) - 0.03 + 0.07 * gy * span)
        yl = Fy * (-0.30 * span ** 0.9 * (1 - 0.12 * xn) - 0.05 + 0.03 * gy * span)
        yl = yl + (1 - o) * 0.06 * span
        yu = yl + (yu_open - yl) * o
        inside = (np.abs(X) < w) & (Y < yu) & (Y > yl)
        self.last_inside = inside               # between the lids (read by the film)
        # the whole eye shape when open, plus the lid edges and lashes around it
        self.last_almond = (np.abs(X) < w * 1.02) & (Y < yu_open + 0.06) & (Y > yl - 0.04)

        # ---- eyeball (sphere) ------------------------------------------
        Rb = 1.05
        cx, cy = 0.0, -0.02
        dx, dy = X - cx, Y - cy
        z = np.sqrt(np.clip(Rb ** 2 - dx ** 2 - dy ** 2, 0.0, None))
        nx, ny, nz = dx / Rb, dy / Rb, z / Rb
        g = np.array([gx * 0.62, gy * 0.42, 1.0])
        g /= np.linalg.norm(g)
        e1 = np.cross([0.0, 1.0, 0.0], g); e1 /= np.linalg.norm(e1)
        e2 = np.cross(g, e1)
        cosang = np.clip(nx * g[0] + ny * g[1] + nz * g[2], -1, 1)
        ang = np.arccos(cosang)
        th_i = 0.30
        rn = ang / th_i                                     # 0 at pupil centre, 1 at limbus
        phi = np.arctan2(nx * e2[0] + ny * e2[1] + nz * e2[2],
                         nx * e1[0] + ny * e1[1] + nz * e1[2])

        # sclera with soft shading, lid shadow and veins toward the corners
        lid_shadow = 0.55 + 0.45 * smoothstep(0.0, 0.16, yu - Y)
        edge = 0.55 + 0.45 * np.sqrt(np.clip(nz, 0, 1))
        ix = ((X * 60).astype(np.int32)) % 256
        iy = ((Y * 60).astype(np.int32)) % 256
        vein = smoothstep(0.55, 0.75, np.abs(self.vein_tex[iy, ix])) * smoothstep(0.35, 0.95, np.abs(xn))
        sclera = SCLERA * (lid_shadow * edge)[..., None]
        sclera = sclera * (1 - 0.45 * vein[..., None]) + \
            np.array([0.85, 0.25, 0.2], np.float32) * (0.45 * vein)[..., None] * lid_shadow[..., None]
        # pink caruncle in the inner corner
        car = 1 - smoothstep(0.05, 0.13, np.hypot((X + 0.93) * 1.2, (Y + 0.05) * 1.6))
        sclera = sclera * (1 - car[..., None]) + np.array([0.95, 0.55, 0.55], np.float32) * car[..., None]

        # iris: fibres + colour gradient + dark limbal ring + collarette
        ti = np.clip(rn, 0, 0.999)
        ri = (ti * 63).astype(np.int32)
        pi_ = (((phi + np.pi) / (2 * np.pi)) * 511).astype(np.int32) % 512
        fibres = self.iris_tex[ri, pi_]
        mix = smoothstep(0.3, 0.75, rn)[..., None]
        iris = (self.inner * (1 - mix) + self.outer * mix) * fibres[..., None]
        iris *= (1 - 0.75 * smoothstep(0.8, 1.0, rn))[..., None]          # limbal ring
        coll = np.exp(-((rn - pupil - 0.12) / 0.05) ** 2) * (0.8 + 0.2 * np.sin(phi * 18))
        iris += 0.25 * coll[..., None] * self.inner
        iris *= 1.6 * lid_shadow[..., None]
        is_iris = rn < 1.0
        is_pupil = rn < pupil
        eye = np.where(is_iris[..., None], iris, sclera)
        eye = np.where(is_pupil[..., None], np.float32(0.015), eye)
        # antialias the iris edge
        aa = smoothstep(1.0, 1.04, rn)[..., None]
        eye = np.where((rn > 1.0)[..., None] & (rn < 1.04)[..., None], iris * (1 - aa) + sclera * aa, eye)

        # specular highlights (window reflections on the cornea)
        hx, hy = -0.10 + 0.55 * gx, 0.10 + 0.33 * gy
        hl = 1 - smoothstep(0.035, 0.06, np.maximum(np.abs(X - hx) * 0.9, np.abs(Y - hy)))
        hl2 = 1 - smoothstep(0.012, 0.025, np.hypot(X - hx - 0.17, Y - hy + 0.14))
        if self.iris_image is None:
            eye = eye + (np.maximum(hl, 0.7 * hl2) * (rn < 1.15))[..., None] * 0.9
        else:  # something else fills the iris (the film puts the moon there)
            eye = np.where((rn < 1.0)[..., None], self.iris_image, eye)
        if self.inside_image is not None:
            eye = self.inside_image

        # ---- skin, lids, lashes, brow ---------------------------------
        r_face = np.hypot(X / 1.5, Y / 1.15)
        vign = np.exp(-(r_face / 0.85) ** 4)
        skin = SKIN * (0.75 + 0.25 * smoothstep(-1.0, 0.8, Y))[..., None]
        # upper-lid crease and fold
        crease_y = yu_open + 0.17 * span ** 0.5 + 0.02
        crease = np.exp(-((Y - crease_y) / 0.025) ** 2) * (np.abs(X) < 1.05)
        lid_zone = (Y > yu) & (Y < crease_y)
        skin = skin * (1 - 0.45 * crease)[..., None]
        skin = skin * np.where(lid_zone, 1.05, 1.0)[..., None]
        # socket shadow under the brow and below the eye
        skin = skin * (1 - 0.25 * np.exp(-((Y - crease_y - 0.08) / 0.12) ** 2) * span)[..., None]
        skin = skin * (1 - 0.18 * np.exp(-((Y - yl + 0.12) / 0.08) ** 2) * span)[..., None]
        # lid margins (thin dark lines along the opening)
        margin_u = np.exp(-((Y - yu) / 0.018) ** 2) * (np.abs(X) < w)
        margin_l = np.exp(-((Y - yl) / 0.012) ** 2) * (np.abs(X) < w) * 0.6
        skin = skin * (1 - np.clip(margin_u + margin_l, 0, 0.85))[..., None]
        # lashes: curved strokes rising from the upper lid
        dy_l = Y - yu
        ll = 0.16 * span ** 0.4 * (0.4 + 0.6 * o)
        stroke = np.sin(2 * np.pi * (X * 26 - dy_l * 9 * xn - dy_l ** 2 * 40 * np.sign(xn)))
        lashes = (stroke > 0.55) * (dy_l > 0) * (dy_l < ll) * (np.abs(X) < w * 0.98)
        lashes = lashes * (1 - dy_l / np.maximum(ll, 1e-3))
        dyl2 = yl - Y
        low = (np.sin(2 * np.pi * X * 20) > 0.8) * (dyl2 > 0) * (dyl2 < 0.05 * span) * 0.6
        skin = skin * (1 - np.clip(lashes + low, 0, 0.95))[..., None]
        # eyebrow: thick arch of fine hair strokes, lifts when looking up
        bx = X / 1.25
        brow_y = 0.66 + 0.12 * (1 - bx ** 2) - 0.06 * bx + 0.05 * gy + 0.04 * (1 - o)
        thick = 0.11 * (1 - 0.6 * smoothstep(0.2, 1.0, bx)) * (np.abs(bx) < 1)
        in_brow = np.clip(1 - np.abs(Y - brow_y) / np.maximum(thick, 1e-3), 0, 1) * smoothstep(1.0, 0.85, np.abs(bx))
        hair = 0.5 + 0.5 * np.sin(2 * np.pi * (X * 70 + (Y - brow_y) * (20 + 25 * bx)))
        brow = np.clip(in_brow * 1.6, 0, 1) * (0.55 + 0.45 * hair)
        skin = skin * (1 - 0.9 * brow)[..., None] + np.array([0.18, 0.10, 0.06], np.float32) * (0.9 * brow)[..., None]

        img = np.where(inside[..., None], eye, skin)
        # soft antialiased lid edge
        if not self.full_skin:
            img = img * (1 - self.vignette * (1 - vign))[..., None]
        return img.astype(np.float32)


def main():
    p = argparse.ArgumentParser(description="ASCII eye looking around")
    p.add_argument('--iris', default='hazel', choices=sorted(IRIS), help='iris colour')
    p.add_argument('--blink', type=float, default=1.0, help='blink speed multiplier')
    p.add_argument('--full-skin', dest='full_skin', action='store_true',
                   help='skin fills the whole screen instead of fading to black')
    add_engine_args(p)
    p.set_defaults(seed=11, floor=0.09, contrast=0.85, saturation=1.45)
    run(p.parse_args(), Eye)


if __name__ == '__main__':
    main()
