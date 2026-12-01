#!/usr/bin/env python3
"""
ascii_butterfly.py - A butterfly forming and flapping its wings, in ASCII.

It grows out of a point of light in the middle of the screen, wings folded,
opening as it grows. Then it comes alive: the wings flap in 3D, folding up
and opening out, the body bobs with each beat and the antennae sway, and a
trail of sparkles drifts off. It is seen at a slight angle, not face on.

Usage
-----
    python ascii_butterfly.py                    # live in the terminal (Ctrl+C quits)
    python ascii_butterfly.py --species morpho   # monarch, morpho, swallowtail
    python ascii_butterfly.py --out butterfly.mp4

Plus the shared options from ascii_engine.py (--cols, --step, --mono, ...).
"""
import argparse
import math

import numpy as np

from ascii_engine import add_engine_args, run, scene_grid, smoothstep, value_noise_2d, blur

SPECIES = {  # (base colour, inner/darker colour, vein/edge colour, spot colour)
    'monarch':     ((1.00, 0.50, 0.05), (0.85, 0.28, 0.02), (0.05, 0.04, 0.04), (1.00, 1.00, 0.95)),
    'morpho':      ((0.15, 0.55, 1.00), (0.10, 0.25, 0.85), (0.03, 0.04, 0.10), (0.85, 0.95, 1.00)),
    'swallowtail': ((1.00, 0.88, 0.25), (0.90, 0.70, 0.10), (0.06, 0.05, 0.03), (0.35, 0.55, 1.00)),
    # the stargazer lily's colours (pale pink tips, deep pink centre, crimson speckles)
    'stargazer':   ((1.00, 0.80, 0.90), (0.92, 0.18, 0.45), (0.30, 0.04, 0.12), (1.00, 1.00, 0.97)),
}


def wing_shapes(u, v):
    """Signed-ish masks for the right-hand wings in wing coordinates (u out from
    the body, v up). Returns (inside forewing, inside hindwing)."""
    # forewing: a rounded triangle reaching up and out
    fu, fv = u - 0.02, v - 0.02
    r = np.hypot(fu, fv)
    ang = np.arctan2(fv, fu)                         # 0 = straight out, + up
    reach = 0.98 * np.clip(np.cos((ang - 0.62) * 1.05), 0, None) ** 0.55
    fore = (r < reach) & (ang > -0.25) & (ang < 1.55) & (fu > 0)
    # hindwing: a rounder lobe below
    hu, hv = u - 0.02, v + 0.04
    r2 = np.hypot(hu * 1.05, hv)
    ang2 = np.arctan2(hv, hu)
    reach2 = 0.70 * np.clip(np.cos((ang2 + 0.75) * 1.0), 0, None) ** 0.45
    hind = (r2 < reach2) & (ang2 < 0.1) & (ang2 > -1.75) & (hu > 0)
    return fore, hind, r, ang, r2, ang2, reach, reach2


class Butterfly:
    def __init__(self, a):
        self.W, self.H = a.width, a.height
        self.X, self.Y = scene_grid(self.W, self.H)
        self.aspect = self.W / self.H
        self.px = 2.0 / self.H
        self.form = a.form
        self.flap = a.flap
        self.yaw = math.radians(a.yaw)        # turned to one side
        self.roll = math.radians(12)         # and tipped a little in the frame
        self.size = 0.86 * min(1.0, self.aspect / 1.2)
        base, inner, vein, spot = (np.array(c, np.float32) for c in SPECIES[a.species])
        self.base = base
        rng = np.random.default_rng(a.seed)

        # Pre-draw the wing texture in wing coordinates (u, v), 0..1 out, -1..1 up.
        n = 360
        g = np.linspace(-1.05, 1.05, n)
        U, V = np.meshgrid(np.linspace(0, 1.05, n), g[::-1])
        fore, hind, r, ang, r2, ang2, reach, reach2 = wing_shapes(U, V)
        wing = fore | hind
        tex = np.zeros((n, n, 3), np.float32)
        # colour: brighter base, deeper towards the body
        k = np.clip(np.where(fore, r / np.maximum(reach, 1e-3), r2 / np.maximum(reach2, 1e-3)), 0, 1)
        col = inner[None, None] * (1 - k[..., None]) + base[None, None] * k[..., None]
        noise = value_noise_2d((n, n), 30, rng, 3)
        col = col * (0.88 + 0.12 * noise[..., None])
        # veins: lines radiating from the wing roots
        veins_f = np.abs(np.sin(ang * 6.0)) < 0.07 + 0.03 * (1 - k)
        veins_h = np.abs(np.sin(ang2 * 5.0)) < 0.07 + 0.03 * (1 - k)
        veins = (fore & veins_f) | (hind & veins_h)
        # thick dark borders
        border = (fore & (r > reach - 0.13)) | (hind & (r2 > reach2 - 0.11))
        # dividing line between fore and hindwing
        seam = fore & hind
        col = np.where((veins | border | seam)[..., None], vein, col)
        # white spots along the borders
        spots_f = fore & (np.abs(r - (reach - 0.065)) < 0.03) & (np.cos(ang * 22) > 0.55)
        spots_h = hind & (np.abs(r2 - (reach2 - 0.055)) < 0.026) & (np.cos(ang2 * 20) > 0.55)
        col = np.where((spots_f | spots_h)[..., None], spot, col)
        # an eyespot on each wing
        for (eu, ev, er) in ((0.55, 0.55, 0.075), (0.42, -0.42, 0.065)):
            d = np.hypot(U - eu, V - ev)
            ring = (d < er)
            col = np.where(ring[..., None], vein, col)
            col = np.where((d < er * 0.62)[..., None], base * 1.2, col)
            col = np.where((d < er * 0.28)[..., None], spot, col)
        tex[wing] = col[wing]
        self.tex = tex
        self.wing = wing.astype(np.float32)
        self.tex_n = n
        self.sparkles = rng.uniform(0, 1, (120, 4))

    # ---- body pose -------------------------------------------------------
    def wing_angle(self, t):
        """Wing opening angle: 0 = flat open, ~1.35 = folded up. A quick downstroke
        and a slower upstroke, with the odd pause gliding."""
        if t < self.form:
            return 1.35 + (0.12 - 1.35) * float(smoothstep(0.3, 1.0, t / self.form))
        tt = (t - self.form) * self.flap
        ph = tt % 1.0
        beat = 0.5 - 0.5 * math.cos(2 * math.pi * ph ** 0.8)
        glide = 0.5 + 0.5 * math.cos(tt * 0.6)                  # every so often, glide
        start = smoothstep(0.0, 1.2, (t - self.form))           # eases into flapping
        return float(0.12 + 1.25 * beat * (0.35 + 0.65 * glide) * start)

    def render(self, t):
        H, W = self.H, self.W
        form_k = float(np.clip(t / self.form, 0, 1))
        s = self.size * max(float(smoothstep(0.0, 1.0, form_k)), 0.01)   # grows from the centre
        img = np.zeros((H, W, 3), np.float32)
        alive = t > self.form

        theta = self.wing_angle(t)
        still = 1.0 - getattr(self, 'curl_k', 0.0)    # a film can hold the body and antennae still
        bob = 0.04 * math.sin(2 * math.pi * (t - self.form) * self.flap - 0.6) * still if alive else 0.0
        cx, cy = 0.0, 0.02 + bob
        # screen -> butterfly space (body along v, wings along u), undoing the tip
        cr, sr = math.cos(self.roll), math.sin(self.roll)
        rx, ry = self.X - cx, self.Y - cy
        bx = (cr * rx + sr * ry) / s
        by = (-sr * rx + cr * ry) / s
        cy_, sy_ = math.cos(self.yaw), math.sin(self.yaw)

        def wing(side):
            # hinge at the body: the wing opens by theta, then the whole butterfly
            # turns by yaw, so its screen x is u * span (span < 0 = seen from behind)
            ct, st = math.cos(theta), math.sin(theta)
            span = side * ct * cy_ + st * sy_
            span = math.copysign(max(abs(span), 0.06), span)
            u = bx / span
            lift = st * 0.18
            v = by - lift * np.abs(u)
            ok = (u >= 0) & (u < 1.05) & (np.abs(v) < 1.05)
            if not ok.any():
                return
            n = self.tex_n
            ui = np.clip((u[ok] / 1.05 * (n - 1)).astype(int), 0, n - 1)
            vi = np.clip(((1.05 - v[ok]) / 2.1 * (n - 1)).astype(int), 0, n - 1)
            a_ = self.wing[vi, ui]
            # wings catch the light differently as they turn edge-on
            shade = 1.3 * (0.45 + 0.55 * min(abs(span), 1.0))
            pix = img[ok]
            img[ok] = pix * (1 - a_[:, None]) + self.tex[vi, ui] * shade * a_[:, None]

        def body():
            seg = np.clip(by, -0.55, 0.32)
            width = 0.055 * (1 - ((seg + 0.12) / 0.48) ** 2) ** 0.5
            d_body = np.abs(bx) - np.maximum(width, 0.0)
            in_body = (d_body < 0) & (by > -0.55) & (by < 0.32)
            rings = 0.6 + 0.4 * (np.sin(by * 70) > 0)
            img[in_body] = np.array([0.18, 0.13, 0.10], np.float32) * rings[in_body, None]
            head = np.hypot(bx, by - 0.38) < 0.075
            img[head] = np.array([0.15, 0.11, 0.09], np.float32)
            self.clubs = {}                              # screen position of each antenna's tip
            bend = getattr(self, 'bend', None)           # hook: lets a film reshape an antenna
            for side in (1, -1):
                # antennae: thin curved lines from the head, swaying, each with a club
                sway = 0.10 * math.sin(t * 2.3 + side) * (1 if alive else 0) * still
                tt = np.linspace(0, 1, 60)
                ax = side * (0.03 + 0.27 * tt + 0.05 * np.sin(np.pi * tt)) + side * sway * tt ** 2 * 0.3
                ax = ax * cy_                                   # turned with the body
                ay = 0.43 + 0.45 * tt - 0.06 * tt ** 2 + sway * tt ** 2 * 0.2
                X0 = (cr * ax - sr * ay) * s + cx
                Y0 = (sr * ax + cr * ay) * s + cy
                acol, shrink = np.array([0.62, 0.50, 0.38], np.float32), 0.0
                if bend:
                    X0, Y0, acol, shrink = bend(side, X0, Y0, acol)
                self.clubs[side] = (float(X0[-1]), float(Y0[-1]))
                ci =((X0 + self.aspect) / (2 * self.aspect) * W).astype(int)
                ri = ((1 - Y0) / 2 * H).astype(int)
                rad = max(1, int(0.006 * s / self.px))
                club = max(rad, int(0.022 * s / self.px * (1 - shrink)))
                for j in range(len(X0)):
                    rr = club if j >= len(X0) - 3 else rad
                    r0, r1 = max(ri[j] - rr, 0), min(ri[j] + rr + 1, H)
                    c0, c1 = max(ci[j] - rr, 0), min(ci[j] + rr + 1, W)
                    if r0 < r1 and c0 < c1:
                        img[r0:r1, c0:c1] = acol

        # back to front: the wing turned away from us, the body, the near wing
        # (depth of a wing tip towards the viewer: -side*cos(theta)*sin(yaw) + sin(theta)*cos(yaw))
        far, near = (1, -1) if self.yaw > 0 else (-1, 1)
        wing(far)
        body()
        wing(near)

        # ---- sparkles trailing off the wings while it flies
        if alive:
            sp = self.sparkles
            age = ((t - self.form) * 0.5 + sp[:, 0]) % 1.0
            side = np.where(sp[:, 1] < 0.5, -1, 1)
            x0 = side * (0.25 + 0.55 * sp[:, 2]) * s * math.cos(theta) * cy_
            y0 = (sp[:, 3] - 0.5) * 0.9 * s + cy
            sx = x0 + side * age * 0.25
            sy = y0 - age * 0.55
            ci = ((sx + self.aspect) / (2 * self.aspect) * W).astype(int)
            ri = ((1 - sy) / 2 * H).astype(int)
            oks = (ci >= 1) & (ci < W - 1) & (ri >= 1) & (ri < H - 1)
            b = ((1 - age) * (0.5 + 0.5 * np.sin(t * 9 + sp[:, 2] * 40)))[oks]
            colr = np.array([1.0, 0.9, 0.6], np.float32)
            img[ri[oks], ci[oks]] += colr * b[:, None]
        img = img + (0.5 + 1.5 * (1 - form_k)) * blur(img, 2.0)   # a glowing seed as it grows
        return np.clip(img, 0, 1.4)


def main():
    p = argparse.ArgumentParser(description="ASCII butterfly growing and flapping")
    p.add_argument('--species', default='monarch', choices=sorted(SPECIES))
    p.add_argument('--form', type=float, default=3.0, help='seconds for the butterfly to grow')
    p.add_argument('--yaw', type=float, default=30.0, help='viewing angle in degrees (0 = face on)')
    p.add_argument('--flap', type=float, default=1.1, help='wing beats per second')
    add_engine_args(p)
    p.set_defaults(seed=8, floor=0.05, contrast=0.7, saturation=1.35, edges=0.6)
    run(p.parse_args(), Butterfly)


if __name__ == '__main__':
    main()
