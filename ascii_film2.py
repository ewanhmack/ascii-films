#!/usr/bin/env python3
"""
ascii_film2.py - A second continuous ASCII short film, made from the newer scenes.

    1. A lily blooms.
    2. Once open, its petals stretch and reshape into the wings of a butterfly
       of the same colours, the stem drawing up into its body.
    3. The butterfly flaps; one antenna curls up into a golden spiral, the
       Fibonacci squares build up round the curl, and the camera pans into
       its eye and dives in.
    4. The dive carries on, into the spiral's eye, endlessly - until a galaxy
       grows out of the eye and fills the frame, and the dive comes to rest.
    5. The galaxy draws away, turns face-on into a ball and comes to rest at
       the bottom of a hill as Sisyphus's boulder; he walks down to it, sets
       his hands on it and starts to push it up again.

Usage
-----
    python ascii_film2.py                      # play live in the terminal (loops; Ctrl+C quits)
    python ascii_film2.py --out film2.mp4      # export the whole film once
    python ascii_film2.py --start 20           # jump to a moment (seconds)
    python ascii_film2.py --out still.png --start 30

Plus the shared options from ascii_engine.py (--cols, --fps, --mono, ...).
"""
import argparse
import importlib
import math
import sys

import numpy as np

from ascii_engine import add_engine_args, run, scene_grid, smoothstep, levels_to_idx
from ascii_film import Film, ease, sample, warp
from ascii_showcase import scene_args
from ascii_sisyphus import BOULDER_R

PHI = (1 + 5 ** 0.5) / 2

# ---- the timeline (seconds) ----------------------------------------------
BLOOM = 8.0                   # the lily opens over this long
MORPH = (10.0, 14.5)          # lily petals -> butterfly wings
GLIDE = (14.5, 17.5)          # the butterfly grows to its usual size
CURL = (17.5, 20.5)           # one antenna curls up into the golden spiral's own curve
BUILD = (19.0, 25.0)          # ...and the spiral's squares build up round it, smallest first
ZOOM0 = CURL[1]               # the camera pans and dives into the spiral's eye
RATE = 0.5                    # dive speed at full pace (zoom steps of phi per second)
L_END = 9.0                # total dive: the galaxy fills the frame at the end of it
ZOOM1 = ZOOM0 + L_END / RATE + 2.25   # the dive comes to rest
SETTLE = (ZOOM1 + 4.0, ZOOM1 + 9.0)   # galaxy -> boulder at the foot of the hill
HILL_IN = 2.3                 # ...the hillside appears over the last seconds of that
SIS_AT_SETTLE = 15.6          # Sisyphus's clock then: walking down to the boulder
END = SETTLE[1] + 10.8        # he has pushed it most of the way up again
FADE = (1.0, 1.5)             # fade in / out

# the dive (L = zoom steps of phi since it began) drives every scene in it
K0 = 0                        # the curled antenna is the spiral's arcs from square K0 inwards
ARC = np.array([1.0, 0.85, 0.40], np.float32) * 0.9   # the spiral's gold, for the curled antenna
FIB_IN = (1.5, 3.5)           # the butterfly fades out over this stretch of L
BF_MID = 0.02                 # the butterfly's centre height
CLUB = 1                      # which antenna to dive into: its right one (on the left once
                              # turned round), which stays in front of the wings
MORPH_C = (0.0, 0.05)         # centre of the petal -> wing morph
MORPH_BINS = 360


class Film2(Film):
    def __init__(self, a):
        # (Film's own __init__ prepares the first film's scenes; this one has its own)
        self.rows, self.cols = a.rows, a.cols
        self.W, self.H = a.width, a.height
        self.aspect = self.W / self.H
        self.X, self.Y = scene_grid(self.W, self.H)
        self.sc, self.sa = {}, {}
        for name, mod, over in [('lily', 'ascii_lily', {'bloom': BLOOM}),
                                ('butterfly', 'ascii_butterfly', {'species': 'stargazer'}),
                                ('fibonacci', 'ascii_fibonacci', {}),
                                ('galaxy', 'ascii_galaxy', {}),
                                ('sisyphus', 'ascii_sisyphus', {})]:
            print(f"  preparing {name}...", flush=True)
            sa, make = scene_args(importlib.import_module(mod), a)
            for k, v in over.items():
                setattr(sa, k, v)
            self.sa[name], self.sc[name] = sa, make(sa)

        # the dive: L(t), easing in and out of full speed, ending exactly at L_END
        ts = np.arange(ZOOM0, ZOOM1 + 0.01, 0.005)
        rate = RATE * smoothstep(ZOOM0, ZOOM0 + 1.5, ts) * (1 - smoothstep(ZOOM1 - 3.0, ZOOM1, ts))
        L = np.concatenate([[0], np.cumsum((rate[1:] + rate[:-1]) / 2 * np.diff(ts))])
        self.dive_t, self.dive_L = ts, L * (L_END / L[-1])

        # the golden spiral as one line (world coords), from square K0's arc in to the eye
        fib = self.sc['fibonacci']
        ang = np.linspace(math.pi, math.pi / 2, 40)
        loc = np.stack([1 + np.cos(ang), np.sin(ang)])              # each square's arc, own frame
        arcs = []
        for k in range(K0, K0 + 14):
            M, c = fib.maps[k]
            arcs.append((np.linalg.inv(M) @ (loc - c[:, None])).T)
        for p, q in zip(arcs, arcs[1:]):
            assert np.allclose(p[-1], q[0], atol=1e-6), "arcs should join up"
        self.spiral = np.concatenate(arcs)
        seg = np.hypot(*np.diff(self.spiral, axis=0).T)
        self.spiral_s = np.concatenate([[0], np.cumsum(seg)]) / seg.sum()
        # the build: from small squares (K0 + 6) to all of them
        b = fib.build
        xs = np.linspace(0, 0.82 * b, 4000)
        self.tf0 = float(np.interp(-(K0 + 6), [-fib.newest(x) for x in xs], xs))
        bf = self.sc['butterfly']
        bf.bend = self.bend
        # where the spiral sits once the antenna is curled (body held still by then)
        bf.curl_k = 1.0
        bf.render(self.sa['butterfly'].form + 5.0)
        self.fit_final = self.fit
        bf.curl_k = 0.0

        g = self.sc['galaxy']
        self.gal_body = smoothstep(1.12, 0.95, g.r)[..., None].astype(np.float32)
        self.gal_tilt, self.gal_pa = g.tilt, g.pa
        self.gal_r = 1.0 * g.size                     # galaxy radius on screen (disk r = 1)

        # polar grid about the morph centre (each pixel's distance and direction bin)
        dx, dy = self.X - MORPH_C[0], self.Y - MORPH_C[1]
        self.m_r = np.hypot(dx, dy)
        self.m_bin = ((np.arctan2(dy, dx) + math.pi) / (2 * math.pi) * MORPH_BINS).astype(np.int32) % MORPH_BINS
        self.m_dx, self.m_dy = dx, dy

        rows, cols = self.rows, self.cols
        self.cx = ((np.arange(cols) + 0.5) / cols * 2 - 1)[None, :] * self.aspect + np.zeros((rows, 1))
        self.cy = (1 - (np.arange(rows) + 0.5) / rows * 2)[:, None] + np.zeros((1, cols))
        self.grain = np.random.default_rng(a.seed).random((rows, cols))

    # ---- the dive --------------------------------------------------------
    def L(self, t):
        return float(np.interp(t, self.dive_t, self.dive_L))

    @staticmethod
    def turn(L):
        """How far the picture has turned (radians, anticlockwise) after L steps: still
        at first, then a quarter turn per step - the spiral's own self-similar turn."""
        if L <= 3.0:
            s = 0.0
        elif L < 5.0:
            s = (L - 3.0) ** 2 / 4
        else:
            s = L - 4.0
        return s * math.pi / 2

    # ---- lily -> butterfly -------------------------------------------------
    def outline(self, img):
        """How far the picture reaches from the morph centre in each direction."""
        m = img.max(axis=-1) > 0.06
        R = np.zeros(MORPH_BINS)
        np.maximum.at(R, self.m_bin[m], self.m_r[m])
        k = np.ones(9) / 9                                    # smooth round the circle
        R = np.convolve(np.concatenate([R[-4:], R, R[:4]]), k, mode='valid')
        return np.maximum(R, 0.05)

    def morph_image(self, t, p):
        """Lily and butterfly pulled into one in-between outline (p = 0 lily, 1 butterfly):
        each picture is stretched along every direction from the centre so its edge
        lands on the in-between edge, and the two are crossfaded."""
        lily = self.sc['lily'].render(t)
        bf = self.butterfly_image(t)
        Rl, Rb = self.outline(lily), self.outline(bf)
        Rm = Rl + (Rb - Rl) * p
        out = []
        for img, R in ((lily, Rl), (bf, Rb)):
            ratio = (R / Rm)[self.m_bin]
            out.append(sample(img, MORPH_C[0] + self.m_dx * ratio, MORPH_C[1] + self.m_dy * ratio,
                              self.aspect))
        q = ease((p - 0.2) / 0.6)                             # colours change a little later
        return out[0] * (1 - q) + out[1] * q, q

    # ---- the butterfly -----------------------------------------------------
    def club(self):
        """The antenna tip the dive goes into."""
        return self.sc['butterfly'].clubs[CLUB]

    def bend(self, side, X0, Y0, acol):
        """Butterfly hook: curl antenna CLUB into the golden spiral, the same shape the
        Fibonacci picture draws, fitted head-to-tip (its eye lands on the tip). Records
        the fit - (zoom, turn, eye on screen) - for the spiral picture to match."""
        k = self.sc['butterfly'].curl_k
        if side != CLUB or k <= 0:
            return X0, Y0, acol, 0.0
        B, T = np.array([X0[0], Y0[0]]), np.array([X0[-1], Y0[-1]])
        S0, P = self.spiral[0], self.sc['fibonacci'].P
        v1, v0 = T - B, P - S0
        z = math.hypot(*v1) / math.hypot(*v0)
        phi = math.atan2(v1[1], v1[0]) - math.atan2(v0[1], v0[0])
        c, s = math.cos(phi), math.sin(phi)
        d = self.spiral - P
        tx, ty = T[0] + z * (c * d[:, 0] - s * d[:, 1]), T[1] + z * (s * d[:, 0] + c * d[:, 1])
        self.fit = (z, phi, (float(T[0]), float(T[1])))
        n = 240
        sn = np.linspace(0, 1, n)
        ox = np.interp(sn, np.linspace(0, 1, len(X0)), X0)
        oy = np.interp(sn, np.linspace(0, 1, len(Y0)), Y0)
        tx, ty = np.interp(sn, self.spiral_s, tx), np.interp(sn, self.spiral_s, ty)
        w = smoothstep(0.0, 1.0, k * 1.6 - (1 - sn) * 0.6)            # curls from the tip down
        return ox + (tx - ox) * w, oy + (ty - oy) * w, acol + (ARC - acol) * k, k

    def tip_on_screen(self, t):
        """The spiral's eye on screen (the curled antenna's tip), until the dive centres it."""
        ex, ey = self.fit_now(t)[2]
        k = ease(self.L(t) / 1.5)
        return ex * (1 - k), ey * (1 - k)

    def fit_now(self, t):
        # while it curls the body still moves, so use this frame's fit (the butterfly
        # is always drawn first in a frame then); after that it is fixed
        return self.fit if t < CURL[1] else self.fit_final

    def butterfly_image(self, t):
        bf = self.sc['butterfly']
        bf.curl_k = ease((t - CURL[0]) / (CURL[1] - CURL[0]))
        # still, wings open, while it takes shape; flapping once it has
        img = bf.render(self.sa['butterfly'].form + max(0.0, t - MORPH[1]))
        if t < ZOOM0:
            # sits on the bloom a little smaller, then grows to its usual size
            k = ease((t - GLIDE[0]) / (GLIDE[1] - GLIDE[0]))
            return warp(img, self.X, self.Y, self.aspect, 0.85 + 0.15 * k, 0.0, BF_MID, 0.0, 0.0, BF_MID)
        # the dive: the camera pans to the spiral's eye and pushes in
        L = self.L(t)
        zx, zy = self.fit_final[2]
        px, py = self.tip_on_screen(t)
        return warp(img, self.X, self.Y, self.aspect, PHI ** L, px, py, self.turn(L), zx, zy)

    # ---- the spiral and the galaxy ----------------------------------------------
    def fib_image(self, t):
        fib = self.sc['fibonacci']
        L = self.L(t)
        z, phi, _ = self.fit_now(t)
        b = fib.build
        # the squares build up round the curled antenna, smallest first, then the rest fade in
        tf = self.tf0 + (b - self.tf0) * min(max((t - BUILD[0]) / (BUILD[1] - BUILD[0]), 0.0), 1.0)
        u = math.log(z) / math.log(PHI) + L
        # same picture every 4 steps - but only once every square is in
        u_draw = u if (u < -2 or tf < b) else -2 + ((u + 2) % 4)
        fib.camera = lambda _t: (PHI ** u_draw, -phi - self.turn(L))
        img = fib.render(tf)
        del fib.camera
        if L < 1.5:
            dx, dy = self.tip_on_screen(t)
            img = sample(img, self.X - dx, self.Y - dy, self.aspect)
        return img

    def galaxy_image(self, t, stars=1.0):
        img = self.sc['galaxy'].render(t)
        return img * (self.gal_body + (1 - self.gal_body) * stars)

    def galaxy_grow_layer(self, t):
        """The galaxy growing out of the spiral's eye, turning with the dive and
        settling square when it fills the frame."""
        L = self.L(t)
        gs = PHI ** (L - L_END)
        img = self.galaxy_image(t, stars=gs ** 3)
        a = self.turn(L) - self.turn(L_END)
        c, s = math.cos(a), math.sin(a)
        xs, ys = (c * self.X + s * self.Y) / gs, (-s * self.X + c * self.Y) / gs
        return self.layer('galaxy', img=sample(img, xs, ys, self.aspect)), gs

    # ---- galaxy -> boulder, Sisyphus ------------------------------------------
    def sis_clock(self, t):
        return SIS_AT_SETTLE + (t - SETTLE[1])

    def boulder(self, s):
        """Sisyphus's boulder at his clock s, on screen."""
        sc = self.sc['sisyphus']
        xb = sc.state(s)[0]
        c = np.array([xb, sc.ground(xb)]) + sc.normal(xb) * BOULDER_R
        zoom, cy = sc.cam
        return c[0] * zoom, (c[1] - cy) * zoom

    def ball(self, img, k, s):
        """The galaxy image drawn away into the boulder: shrunk, turned face-on (round)
        and moved down to where the boulder rests."""
        bx, by = self.boulder(s)
        zoom = self.sc['sisyphus'].cam[0]
        scale = math.exp(math.log(BOULDER_R * zoom / self.gal_r) * k)
        stretch = 1 + (1 / math.cos(self.gal_tilt) - 1) * k        # flattened ellipse -> circle
        dx, dy = self.X - bx * k, self.Y - by * k
        cp, sp = math.cos(self.gal_pa), math.sin(self.gal_pa)
        u, v = cp * dx + sp * dy, (-sp * dx + cp * dy) / stretch    # undo the rounding
        xs, ys = (cp * u - sp * v) / scale, (sp * u + cp * v) / scale
        return sample(img, xs, ys, self.aspect)

    def settle_layer(self, t):
        """Galaxy -> boulder at the foot of the hill, the hillside appearing around it."""
        k = ease((t - SETTLE[0]) / (SETTLE[1] - SETTLE[0]))
        s = self.sis_clock(t)
        gal = self.ball(self.galaxy_image(t, stars=1 - k), k, s)
        body = self.ball(self.gal_body, k, s)[..., 0]
        g = self.layer('galaxy', img=gal)
        sis = self.layer('sisyphus', s)
        out = self.mix_fade(g, sis, ease((t - SETTLE[1] + HILL_IN) / HILL_IN))   # around it
        inside = self.mix_fade(g, sis, ease((t - SETTLE[1] + 0.8) / 0.8))     # it becomes stone
        return self.pick(self._cells(body), out, inside)

    # ---- the film --------------------------------------------------------
    def chars(self, t, ramp):
        t = t % END
        if t < MORPH[0]:                                          # 1: the lily blooms
            out = self.layer('lily', t)
        elif t < MORPH[1]:                                        # 2: petals -> wings
            img, q = self.morph_image(t, ease((t - MORPH[0]) / (MORPH[1] - MORPH[0])))
            out = self.mix_fade(self.layer('lily', img=img), self.layer('butterfly', img=img), q)
        elif t < BUILD[0]:                                        # 3: flaps; an antenna curls
            out = self.layer('butterfly', img=self.butterfly_image(t))
        else:
            L = self.L(t)
            if L < FIB_IN[1]:                                     # 4: the spiral builds round the
                bf = self.layer('butterfly', img=self.butterfly_image(t))   # curl, and the dive
                bf[0] = bf[0] * (1 - ease((L - FIB_IN[0]) / (FIB_IN[1] - FIB_IN[0])))
                fib = self.layer('fibonacci', img=self.fib_image(t))
                out = self.pick(fib[0] > 0.35, self.mix_max(bf, fib), fib)   # its lines in front
            elif t < SETTLE[0]:                                   # 5: the dive, then the galaxy
                g, gs = self.galaxy_grow_layer(t) if L > L_END - 8 else (None, 0.0)
                if gs < 0.9:
                    out = self.layer('fibonacci', img=self.fib_image(t))
                    out[0] = out[0] * (1 - ease((gs - 0.25) / 0.6))
                    if g is not None:
                        out = self.mix_max(out, g)
                else:
                    out = g
            elif t < SETTLE[1]:                                   # 6: it becomes the boulder
                out = self.settle_layer(t)
            else:                                                 # 7: Sisyphus
                out = self.layer('sisyphus', self.sis_clock(t))

        level, col, use, kind = out
        fade = min(1.0, t / FADE[0], (END - t) / FADE[1])
        if fade < 1:
            level = level * max(fade, 0)
        return levels_to_idx(level, len(ramp), use, kind), np.clip(col, 0, 1)

    def render(self, t):  # drawing goes through chars(); kept for completeness
        return self.sc['lily'].render(t)


def main():
    p = argparse.ArgumentParser(description="ASCII short film: lily -> butterfly -> "
                                            "Fibonacci spiral -> galaxy -> Sisyphus")
    add_engine_args(p)
    a = p.parse_args()
    if '--frames' not in sys.argv:
        a.frames = round((END - a.start) * a.fps)   # export the film to the end
    run(a, Film2)


if __name__ == '__main__':
    main()
