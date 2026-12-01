#!/usr/bin/env python3
"""
ascii_film.py - One continuous ASCII short film made from all the scenes.

    1. Koi pond - the camera slowly pushes in on the lily pad with the lotus,
       which takes on the eye's colours as it comes closer: the pad becomes
       an iris and the lotus a pupil.
    2. Once the pad is the size of the eye's iris, eyelids come down and up
       from beyond the edges of the screen over the pond and blink - and open
       on the eye.
    3. The eye looks around, comes back to centre and blinks again - and
       when it opens, the iris is the moon.
    4. The camera pushes into the eye until the moon-iris fills the frame,
       then the eye and skin fade away, leaving the moon.
    5. The moon wanes to half-light, spins faster and faster and becomes the
       yin-yang, which settles.
    6. The yin-yang winds up with a quick anticlockwise turn - white on top,
       black below - and its halves are flung apart: white flies off to the
       left, black to the right, each flowing into a teardrop, round head first.
       Then the hands from the Creation of Adam slide in.
    7. The hands reach for each other... and when they touch there is a flash
       and the black hole forms from the point of contact.

Usage
-----
    python ascii_film.py                       # play live in the terminal (loops; Ctrl+C quits)
    python ascii_film.py --out film.mp4        # export the whole film once (~50 s)
    python ascii_film.py --start 26            # jump to a moment (seconds)
    python ascii_film.py --out still.png --start 38.2

Plus the shared options from ascii_engine.py (--cols, --fps, --mono, ...).
Startup takes a little while: every scene is prepared, including the black
hole's ray tracing.
"""
import argparse
import importlib
import math
import sys

import numpy as np

from ascii_engine import (add_engine_args, run, scene_grid, to_cells, cells_to_levels,
                          levels_to_idx, smoothstep)
from ascii_showcase import scene_args

# ---- the timeline (seconds) ----------------------------------------------
T = dict(
    zoom=(1.0, 6.0),          # camera pushes in on the lotus pad
    recolour=(2.0, 6.0),      # ...which turns into an iris (and the lotus a pupil)
    lids=(6.0, 6.6),          # eyelids come in from above and below the screen
    eye_start=6.0,            # the eye's own clock starts here
    blink1=6.6,               # ...and blink; they open on the eye
    skin_in=(6.75, 8.4),      # after the blink the skin settles into the eye's usual look
    blink2=12.0,              # second blink; the iris is the moon when it opens
    eye_zoom=(12.6, 15.0),    # camera pushes into the eye until the moon-iris fills the frame
    skin_fade=(15.0, 17.0),   # then the eye and skin fade away, leaving the moon
    spin=(20.8, 26.5),        # moon (on its own from 17 s) spins up, becomes the yin-yang
    spin_peak=23.0,
    moon_yy=(22.0, 24.0),     # moon -> yin-yang, mid-spin
    split=(27.0, 30.0),       # wind-up reference (take-off is TAKEOFF below); gone by 30 s
    hands_in=29.6,            # the hands' clock starts: both off screen, sliding in
    slide=(0.0, 3.0),         # (hands' clock) slide in from the edges
    reach=(3.5, 8.5),         # (hands' clock) close the gap until they touch
    end=50.0,                 # film length
    fade=(1.0, 1.5),          # fade in / fade out
)
HANDS_CLOCK = T['hands_in']                        # film time = hands' clock + this
TOUCH = T['reach'][1] + HANDS_CLOCK                # 38.1 s: fingertips meet
HAND_OFFSCREEN = 1.5                               # hand offset that puts them off screen
BH_FORM = (TOUCH, TOUCH + 3.5)                     # black hole grows out of the contact point

# eye: (eye clock, gaze x, gaze y) - centred while it forms (so its iris sits on
# the pad), looks around, then back to centre for the second blink
EYE_GAZE = [(0.0, 0.0, 0.0), (2.3, -0.8, 0.1), (3.2, 0.75, -0.15), (4.1, -0.4, -0.45),
            (5.0, 0.0, 0.0), (1e9, 0.0, 0.0)]
EYE_BLINKS = [T['blink1'] - T['eye_start'], T['blink2'] - T['eye_start']]

MOON_PHASE_PERIOD = 37.0      # slow phases: near-full in the iris, half-lit as it spins
SPIN_MAX = 2 * math.pi * 1.2  # peak spin, radians per second
SPIN_DIR = 1                  # the moon and yin-yang turn anticlockwise (-1 = clockwise)
WINDUP = 1.0                  # seconds of quick wind-up before the split
TAKEOFF = 26.5                # the halves take off here (frame 636 at 24 fps), the moment
                              # white reaches the top and black the bottom


def ease(x):
    return float(smoothstep(0.0, 1.0, x))


def ease_out(x):
    x = min(max(x, 0.0), 1.0)
    return 1 - (1 - x) ** 3


def warp(img, X, Y, aspect, scale=1.0, cx=0.0, cy=0.0, angle=0.0, sx0=0.0, sy0=0.0):
    """Show img scaled by `scale` and turned `angle` radians anticlockwise about its
    point (sx0, sy0), which lands at (cx, cy) on screen. Outside the image is black."""
    dx, dy = X - cx, Y - cy
    c, s = math.cos(angle), math.sin(angle)
    xs = sx0 + (c * dx + s * dy) / scale
    ys = sy0 + (-s * dx + c * dy) / scale
    return sample(img, xs, ys, aspect)


def sample(img, xs, ys, aspect):
    """Bilinear lookup of img at screen coordinates (xs, ys); black outside."""
    H, W = img.shape[:2]
    fc = (xs + aspect) / (2 * aspect) * W - 0.5
    fr = (1 - ys) / 2 * H - 0.5
    c0 = np.floor(fc).astype(np.int32)
    r0 = np.floor(fr).astype(np.int32)
    tx = (fc - c0)[..., None]
    ty = (fr - r0)[..., None]
    ok = (c0 >= 0) & (c0 < W - 1) & (r0 >= 0) & (r0 < H - 1)
    c0 = np.clip(c0, 0, W - 2)
    r0 = np.clip(r0, 0, H - 2)
    v = (img[r0, c0] * (1 - tx) * (1 - ty) + img[r0, c0 + 1] * tx * (1 - ty)
         + img[r0 + 1, c0] * (1 - tx) * ty + img[r0 + 1, c0 + 1] * tx * ty)
    return np.where(ok[..., None], v, 0.0).astype(np.float32)


def shift(img, dx, dy):
    """Move an image by whole pixels (dx right, dy down), filling with black."""
    out = np.zeros_like(img)
    H, W = img.shape[:2]
    if abs(dx) >= W or abs(dy) >= H:
        return out
    ys, yd = (slice(0, H - dy), slice(dy, H)) if dy >= 0 else (slice(-dy, H), slice(0, H + dy))
    xs, xd = (slice(0, W - dx), slice(dx, W)) if dx >= 0 else (slice(-dx, W), slice(0, W + dx))
    out[yd, xd] = img[ys, xs]
    return out


class Film:
    def __init__(self, a):
        self.rows, self.cols = a.rows, a.cols
        self.W, self.H = a.width, a.height
        self.aspect = self.W / self.H
        self.X, self.Y = scene_grid(self.W, self.H)
        self.sc, self.sa = {}, {}
        for name, mod, over in [('koi', 'ascii_koi', {}),
                                ('eye', 'ascii_eye', {}),
                                ('moon', 'ascii_moon', {'phase_period': MOON_PHASE_PERIOD}),
                                ('yinyang', 'ascii_yinyang', {'speed': float(SPIN_DIR)}),
                                ('creation', 'ascii_creation', {'spark': 'none'}),
                                ('blackhole', 'ascii_blackhole', {})]:
            print(f"  preparing {name}...", flush=True)
            sa, make = scene_args(importlib.import_module(mod), a)
            for k, v in over.items():
                setattr(sa, k, v)
            self.sa[name], self.sc[name] = sa, make(sa)

        # Eye: scripted gaze and a single blink.
        eye = self.sc['eye']
        eye.g_t = np.array([g[0] for g in EYE_GAZE])
        eye.g_x = np.array([g[1] for g in EYE_GAZE])
        eye.g_y = np.array([g[2] for g in EYE_GAZE])
        eye.blinks = np.array(EYE_BLINKS)

        # Koi: the pad with the lotus, zoomed so it matches the eye's iris.
        koi = self.sc['koi']
        flowers = [k for k, p in enumerate(koi.pads) if p[5]]
        self.pad = flowers[0] if flowers else 0
        self.iris_r = 1.05 * math.sin(0.30) * eye.scale        # iris radius on screen
        self.pad_zoom = self.iris_r / koi.pads[self.pad][2]

        # Hands: approach until the fingertips meet; remember where they meet.
        cr = self.sc['creation']
        cr.choreo = self._hands
        cr.render(T['reach'][1])
        (gx, gy), (ax, ay) = cr.tips
        self.contact = ((gx + ax) / 2, (gy + ay) / 2)

        # Spin angle over time (integrated from a smooth speed curve).
        s0, s1, pk = T['spin'][0], T['spin'][1], T['spin_peak']
        ts = np.linspace(s0, s1, 2000)
        speed = SPIN_DIR * SPIN_MAX * np.where(ts < pk, smoothstep(s0, pk, ts), 1 - smoothstep(pk, s1, ts))
        self.spin_t = ts
        self.spin_a = np.concatenate([[0], np.cumsum((speed[1:] + speed[:-1]) / 2 * np.diff(ts))])
        # Yin-yang clock chosen so that at the split the light (white) half is on top
        # and the dark half underneath (total rotation = 90 degrees).
        yy_rate = 0.6 * self.sa['yinyang'].speed
        need = math.pi / 2 - (self.spin_a[-1] + yy_rate * (T['split'][0] - s0) + SPIN_DIR * math.pi / 2)
        self.yy_clock0 = (need % (2 * math.pi)) / yy_rate
        self.split0 = TAKEOFF                     # take-off moment (frame 636)

        # Moon clock: near-full when it appears in the iris, waning to half by the spin.
        self.moon_clock0 = (2.5 - 0.3) * MOON_PHASE_PERIOD / (2 * math.pi)
        self.moon_xy = self.iris_xy(T['blink2'])        # where the iris is at blink 2
        self.moon_r = self.sc['moon'].R
        # the black hole's disk colours (deep red -> orange -> gold -> white-hot),
        # used for the ripple that spreads from the fingertips
        self.bh_stars = self.sc['blackhole'].r.bg.copy()   # its star background, faded in as it grows
        from blackhole import palette
        self.bh_colours = palette(np.linspace(0.3, 1.05, 24),
                                  self.sa['blackhole'].palette).astype(np.float32)

        # Character-cell centres in screen coordinates (for radial transitions).
        rows, cols = self.rows, self.cols
        self.cx = ((np.arange(cols) + 0.5) / cols * 2 - 1)[None, :] * self.aspect + 0 * np.zeros((rows, 1))
        self.cy = (1 - (np.arange(rows) + 0.5) / rows * 2)[:, None] + 0 * np.zeros((1, cols))
        self.grain = np.random.default_rng(a.seed).random((rows, cols))

    # ---- helpers ---------------------------------------------------------
    def _hands(self, c):
        """Slide in from off screen, then close the gap until the fingertips touch.
        Returns (offset, progress); offset -0.0225 = fingertips touching."""
        if c < T['reach'][0]:
            k = ease_out((c - T['slide'][0]) / (T['slide'][1] - T['slide'][0]))
            return HAND_OFFSCREEN + (0.32 - HAND_OFFSCREEN) * k, 0.0
        k = ease((c - T['reach'][0]) / (T['reach'][1] - T['reach'][0]))
        return 0.32 + (-0.0225 - 0.32) * k, k

    def spin(self, t):
        return float(np.interp(t, self.spin_t, self.spin_a))

    def radial(self, x, y):
        d = np.hypot(self.cx - x, self.cy - y)
        return d / d.max() + 0.04 * self.grain

    def layer(self, name, tl=None, img=None):
        sa = self.sa[name]
        if img is None:
            img = self.sc[name].render(tl)
        cells, edges = to_cells(img, self.rows, self.cols, edges=sa.edges > 0)
        level, col, use, kind = cells_to_levels(cells, sa.contrast, sa.floor, sa.saturation,
                                                edges, sa.edges)
        if use is None:
            use = np.zeros(level.shape, bool)
            kind = np.zeros(level.shape, np.int64)
        return [level, col, use, kind]

    @staticmethod
    def mix_field(A, B, field, p, band=0.025):
        # the sweep runs from just before the nearest cell to just past the farthest
        # one, so the sparkling front never lingers anywhere (e.g. in the corners)
        lo, hi = float(field.min()), float(field.max())
        q = lo - band + p * (hi - lo + 2 * band)
        pick = field < q
        out = [np.where(pick, B[0], A[0]), np.where(pick[..., None], B[1], A[1]),
               np.where(pick, B[2], A[2]), np.where(pick, B[3], A[3])]
        return out, np.abs(field - q) < band

    @staticmethod
    def mix_max(A, B):
        """Overlay two mostly-dark layers: each cell shows whichever is brighter."""
        b = B[0] > A[0]
        return [np.where(b, B[0], A[0]), np.where(b[..., None], B[1], A[1]),
                np.where(b, B[2], A[2]), np.where(b, B[3], A[3])]

    @staticmethod
    def mix_fade(A, B, p):
        b = p > 0.5
        return [A[0] * (1 - p) + B[0] * p, A[1] * (1 - p) + B[1] * p,
                B[2] if b else A[2], B[3] if b else A[3]]

    # ---- the scenes as they appear in the film ---------------------------
    def koi_image(self, t):
        koi = self.sc['koi']
        z = ease((t - T['zoom'][0]) / (T['zoom'][1] - T['zoom'][0]))
        zoom = 1 + (self.pad_zoom - 1) * z
        px, py, pr = koi.pad_position(self.pad, t)
        # glide from the pond's centre to the pad, ending with the pad where the iris will be
        koi.set_camera(px * z, (py + 0.02 / zoom) * z, zoom)
        # ...while the pad takes on the eye's colours
        m = ease((t - T['recolour'][0]) / (T['recolour'][1] - T['recolour'][0]))
        eye = self.sc['eye']
        koi.pad_morph = (self.pad, m, eye.inner, eye.outer)
        return koi.render(t)

    def koi_layer(self, t):
        return self.layer('koi', img=self.koi_image(t))

    def _cells(self, mask):
        """Pixel mask -> character-cell mask (cells mostly covered)."""
        sy, sx = self.H // self.rows, self.W // self.cols
        return mask.reshape(self.rows, sy, self.cols, sx).mean(axis=(1, 3)) > 0.5

    @staticmethod
    def pick(m, A, B):
        """Per cell: B where m, else A."""
        return [np.where(m, B[0], A[0]), np.where(m[..., None], B[1], A[1]),
                np.where(m, B[2], A[2]), np.where(m, B[3], A[3])]

    def lids_layer(self, t):
        """The eyelids come in from beyond the top and bottom of the screen over the
        pond, meet over the pad-iris and blink shut."""
        eye = self.sc['eye']
        pond = self.koi_image(t)
        k = ease((t - T['lids'][0]) / (T['lids'][1] - 0.15 - T['lids'][0]))
        eye.lid_scale = 4.0                        # lids wider than the screen
        eye.lid_scale_y = 4.5 + (1.0 - 4.5) * k    # starting off screen, closing in
        eye.vignette = 0.0                         # the lids are skin all the way out
        eye.inside_image = pond
        lids = eye.render(self.eye_clock(t))
        between = self._cells(eye.last_inside)
        eye.inside_image, eye.lid_scale, eye.lid_scale_y, eye.vignette = None, 1.0, None, 1.0
        return self.pick(between, self.layer('eye', img=lids), self.layer('koi', img=pond))

    def skin_in_layer(self, t):
        """After the blink: the eye, its skin easing back to the usual fade-to-black."""
        eye = self.sc['eye']
        eye.vignette = ease((t - T['skin_in'][0]) / (T['skin_in'][1] - T['skin_in'][0]))
        out = self.eye_layer(t)
        eye.vignette = 1.0
        return out

    def eye_clock(self, t):
        return t - T['eye_start']

    def iris_xy(self, t):
        eye = self.sc['eye']
        gx, gy = eye.gaze(self.eye_clock(t))
        g = np.array([gx * 0.62, gy * 0.42, 1.0])
        g /= np.linalg.norm(g)
        return eye.scale * 1.05 * g[0], eye.scale * (-0.02 + 1.05 * g[1])

    def eye_camera(self, t):
        """(zoom, centre x, centre y) of the camera pushing into the eye. It ends with
        the iris centred and exactly moon-sized, so the moon is in place for the fade."""
        ix, iy = self.moon_xy
        k = ease((t - T['eye_zoom'][0]) / (T['eye_zoom'][1] - T['eye_zoom'][0]))
        zoom = 1 + (self.moon_r / self.iris_r - 1) * k
        # the iris drifts from where it is to the centre of the screen as we zoom
        return zoom, ix - ix * (1 - k) / zoom, iy - iy * (1 - k) / zoom

    def moon_image(self, t):
        img = self.sc['moon'].render(self.moon_clock0 + t - T['blink2'])
        # placed exactly in the (zoomed) iris; full size once the zoom has finished
        zoom, cx, cy = self.eye_camera(t)
        ix, iy = self.moon_xy
        scale = self.iris_r * zoom / self.moon_r
        return warp(img, self.X, self.Y, self.aspect, scale, (ix - cx) * zoom, (iy - cy) * zoom,
                    self.spin(t))

    def moon_layer(self, t):
        return self.layer('moon', img=self.moon_image(t))

    def eye_layer(self, t):
        eye = self.sc['eye']
        if t >= T['blink2']:              # from the second blink on, the iris is the moon
            eye.iris_image = self.moon_image(t)
        eye.set_camera(*self._eye_cam_args(t))
        img = eye.render(self.eye_clock(t))
        eye.iris_image = None
        eye.set_camera(0.0, 0.0, 1.0)
        return self.layer('eye', img=img)

    def _eye_cam_args(self, t):
        zoom, cx, cy = self.eye_camera(t)
        return cx, cy, zoom

    def yy_angle(self, t):
        """The yin-yang's total rotation; it stops turning as it breaks apart."""
        yy = self.sc['yinyang']
        return self._yy_angle_free(min(t, self.split0))

    def _yy_angle_free(self, t):
        """The yin-yang's rotation as if it never split."""
        yy = self.sc['yinyang']
        return (0.6 * yy.speed * (self.yy_clock0 + t - T['spin'][0]) + self.spin(t)
                + self.windup(t))

    def windup(self, t):
        """An extra quarter turn (in the spin's direction), speeding up, just before
        the split."""
        x = min(max((t - (T['split'][0] - WINDUP)) / WINDUP, 0.0), 1.0)
        return SPIN_DIR * (math.pi / 2) * x * x

    def yinyang_image(self, t):
        yy = self.sc['yinyang']
        clock = self.yy_clock0 + t - T['spin'][0]
        img = yy.render(clock)
        own = 0.6 * yy.speed * clock          # the turning yy.render() already applies
        return warp(img, self.X, self.Y, self.aspect, 1.0, 0.0, 0.0, self.yy_angle(t) - own)

    def yinyang_halves(self, t):
        """Which pixels belong to the light half and the dark half (each half keeps
        its dot), from the symbol's geometry at its current rotation."""
        yy = self.sc['yinyang']
        th = self.yy_angle(t)
        c, s = math.cos(th), math.sin(th)
        xr = c * self.X + s * self.Y
        yr = -s * self.X + c * self.Y
        R = yy.R * 1.02
        light = (xr > 0) | (np.hypot(xr, yr - R / 2) < R / 2)
        light &= ~(np.hypot(xr, yr + R / 2) < R / 2)
        inside = np.hypot(self.X, self.Y) < R + 0.01
        return (inside & light)[..., None], (inside & ~light)[..., None], inside[..., None]

    def yinyang_layer(self, t):
        img = self.yinyang_image(t)
        if t > self.split0:
            # Flung apart by the spin (as in the sketch): the top (white) half flies
            # off to the right, the bottom (black) half to the left, each turning
            # into a teardrop - round head first, tail streaming out behind.
            tau = t - self.split0
            light, dark, inside = self.yinyang_halves(t)
            if not hasattr(self, 'piece_c0'):
                self._pieces_setup()
            top = self.piece(img * light, self.piece_col[0], self.X, self.Y, tau)
            bottom = self.piece(img * dark, self.piece_col[1], -self.X, -self.Y, tau, mirror=True)
            img = img * ~inside * (1 - ease(tau / 0.5)) + np.maximum(top, bottom)
        return self.layer('yinyang', img=img)

    # ---- the yin-yang's halves flung apart ---------------------------------
    def _pieces_setup(self):
        """Where the top half starts, how fast the spin throws it, and its path
        (the bottom half mirrors everything through the centre)."""
        s0 = self.split0
        yy = self.sc['yinyang']
        self.piece_R = yy.R
        light, dark, _ = self.yinyang_halves(s0)
        lm, dm = light[..., 0], dark[..., 0]
        img = self.yinyang_image(s0)
        self.piece_col = (img[lm].mean(axis=0), img[dm].mean(axis=0))
        cx, cy = float(self.X[lm].mean()), float(self.Y[lm].mean())
        self.piece_c0 = (cx, cy)
        th = self.yy_angle(s0)
        self.piece_rel = math.pi / 2 - th            # its outline vs the white-on-top shape
        self.piece_omega = abs(th - self._yy_angle_free(s0 - 0.01)) / 0.01   # rad/s at take-off
        # spin speed at the moment of release (slow turn + the end of the wind-up)
        # thrown off along the spin's direction of travel (clockwise: top goes right)
        r = math.hypot(cx, cy)
        th0 = self.yy_angle(s0)
        omega0 = abs(th0 - self._yy_angle_free(s0 - 0.01)) / 0.01   # spin speed at take-off
        v0, v1 = omega0 * r, 1.5               # leaves at the speed the spin carries it
        taus = np.arange(0, 6.0, 0.005)
        speed = v1 - (v1 - v0) * np.exp(-taus / 0.7)
        # starts along the spin's direction of travel at its position, then curves out
        # sideways (anticlockwise spin: white -> left, black -> right)
        tangent = math.atan2(cy, cx) + SPIN_DIR * math.pi / 2
        target = math.pi - 0.06 if SPIN_DIR > 0 else 0.06
        turn = (target - tangent + math.pi) % (2 * math.pi) - math.pi
        heading = target - turn * np.exp(-taus / 0.3)
        step = speed[:-1] * 0.005
        px = cx + np.concatenate([[0], np.cumsum(step * np.cos(heading[:-1]))])
        py = cy + np.concatenate([[0], np.cumsum(step * np.sin(heading[:-1]))])
        self.piece_path = (taus, px, py, heading)

    def _half_sdf(self, x, y):
        """Signed distance to the top (white) half at the moment of release."""
        R = self.piece_R
        d = np.maximum(np.hypot(x, y) - R, -y)                       # top half of the disc
        d = np.minimum(d, np.hypot(x + R / 2, y) - R / 2)           # + the bulge on the left
        return np.maximum(d, -(np.hypot(x - R / 2, y) - R / 2))     # - the bite on the right

    @staticmethod
    def _teardrop_sdf(lat, along, r1, r2, h):
        """Round head of radius r1 at along=0 tapering to r2 at along=h."""
        lat = np.abs(lat)
        b = (r1 - r2) / h
        a = math.sqrt(1 - b * b)
        k = -b * lat + a * along
        return np.where(k < 0, np.hypot(lat, along) - r1,
                        np.where(k > a * h, np.hypot(lat, along - h) - r2, a * lat + b * along - r1))

    def piece(self, src, colour, X, Y, tau, mirror=False):
        taus, pxs, pys, heads = self.piece_path
        px, py, heading = (float(np.interp(tau, taus, v)) for v in (pxs, pys, heads))
        cx0, cy0 = self.piece_c0
        dx, dy = X - px, Y - py
        # 1) the half as it was released, still turning (the turn dies away)
        # carries on turning at the spin's speed at the moment of release, easing off
        psi = SPIN_DIR * self.piece_omega * 0.18 * (1 - math.exp(-tau / 0.18))
        c, s = math.cos(-psi), math.sin(-psi)
        sx, sy = cx0 + c * dx - s * dy, cy0 + s * dx + c * dy
        rigid = sample(src, -sx if mirror else sx, -sy if mirror else sy, self.aspect)
        # 2) its outline flowing into a teardrop along the direction of travel
        ch, sh = math.cos(-heading), math.sin(-heading)
        ax, ay = ch * dx - sh * dy, sh * dx + ch * dy        # along travel, sideways
        R = self.piece_R
        h = 2.3 * R
        along = 0.22 - ax                                     # 0 at the head, + down the tail
        lat = ay - 0.07 * (np.clip(along, 0, None) / h) ** 2 * math.sin(7 * tau)  # tail ripples
        d_tear = self._teardrop_sdf(lat, along, 0.5 * R, 0.02, h)
        k = ease((tau - 0.1) / 1.0)
        cr, sr = math.cos(self.piece_rel), math.sin(self.piece_rel)
        d = (1 - k) * self._half_sdf(cr * sx - sr * sy, sr * sx + cr * sy) + k * d_tear
        px_w = 2.0 / self.H
        alpha = np.clip(0.5 - d / px_w, 0, 1)[..., None]
        flat = np.asarray(colour, np.float32) * (0.78 + 0.22 * np.clip(-d / 0.12, 0, 1))[..., None]
        w = ease(tau / 0.35)                  # textured half -> smooth flowing shape
        return ((1 - w) * rigid + w * flat * alpha).astype(np.float32)

    def hands_layer(self, t):
        return self.layer('creation', t - HANDS_CLOCK)

    def blackhole_layer(self, t):
        k = ease_out((t - TOUCH - 0.1) / (BH_FORM[1] - TOUCH))
        bh = self.sc['blackhole']
        bh.r.bg = self.bh_stars * k ** 2      # no squeezed-up star field while it is tiny
        img = bh.render(t - TOUCH)
        scale = 0.03 + 0.97 * k
        cx, cy = self.contact
        img = warp(img, self.X, self.Y, self.aspect, scale, cx * (1 - k), cy * (1 - k))
        return self.layer('blackhole', img=img)

    # ---- the film --------------------------------------------------------
    def chars(self, t, ramp):
        n = len(ramp)
        t = t % T['end']
        front = None
        front_pal = None              # colours for the sparkling transition front

        if t < T['lids'][0]:                                      # 1: pond, pad -> iris
            out = self.koi_layer(t)
        elif t < T['blink1']:                                     # 2: eyelids come in and blink
            out = self.lids_layer(t)
        elif t < T['skin_in'][1]:                                 # ...open on the eye
            out = self.skin_in_layer(t)
        elif t < T['skin_fade'][1]:                               # 3: the eye; blink 2 -> moon
            out = self.eye_layer(t)
            if t >= T['skin_fade'][0]:                            # 4: skin fades around the moon
                p = ease((t - T['skin_fade'][0]) / (T['skin_fade'][1] - T['skin_fade'][0]))
                out = self.mix_fade(out, self.moon_layer(t), p)
        elif t < T['moon_yy'][1]:                                 # 5: moon spins into yin-yang
            out = self.moon_layer(t)
            if t >= T['moon_yy'][0]:
                p = ease((t - T['moon_yy'][0]) / (T['moon_yy'][1] - T['moon_yy'][0]))
                out = self.mix_fade(out, self.yinyang_layer(t), p)
        elif t < T['split'][1]:                                   # 6: yin-yang breaks apart
            out = self.yinyang_layer(t)
            if t >= T['hands_in']:                                # hands start coming in
                out = self.mix_max(out, self.hands_layer(t))
        elif t < TOUCH:                                           # 7: hands slide in, reach...
            out = self.hands_layer(t)
        elif t < BH_FORM[1]:                                      # ...touch: the black hole forms
            p = min(1.0, (t - TOUCH) / 1.6)    # steady sweep: clears the corners quickly
            front_pal = self.bh_colours
            out, front = self.mix_field(self.hands_layer(t), self.blackhole_layer(t),
                                        self.radial(*self.contact), p)
        else:
            out = self.blackhole_layer(t)

        level, col, use, kind = out
        level = level.copy()
        col = col.copy()

        # the flash where the fingertips meet
        f = math.exp(-((t - TOUCH - 0.12) / 0.28) ** 2)          # quick, bright burst
        if f > 0.02:
            d = np.hypot(self.cx - self.contact[0], self.cy - self.contact[1])
            w = 0.04 + 0.45 * max(t - TOUCH + 0.15, 0)            # swells outwards
            glow = np.clip(1.3 * f * np.exp(-(d / w) ** 2), 0, 1)
            level = np.maximum(level, glow)
            tint = np.clip(glow * 3, 0, 1)[..., None]   # whatever the flash lights up takes its colour
            col = col * (1 - tint) + np.array([1.0, 0.9, 0.6]) * tint
            use = use & (glow < 0.25)

        # fade in at the start, out at the end
        fade = min(1.0, t / T['fade'][0], (T['end'] - t) / T['fade'][1])
        if fade < 1:
            level = level * max(fade, 0)

        idx = levels_to_idx(level, n, use, kind)
        if front is not None and front.any():
            g = np.random.default_rng(int(t * 30))
            k = int(front.sum())
            idx[front] = g.integers(n // 2, n, k)
            if front_pal is None:
                col[front] = np.clip(col[front] * 0.6 + 0.35 + g.uniform(-0.1, 0.1, (k, 1)), 0, 1)
            else:  # sparks in the palette of what is taking over
                col[front] = np.clip(front_pal[g.integers(0, len(front_pal), k)]
                                     * g.uniform(0.85, 1.15, (k, 1)), 0, 1)
        return idx, np.clip(col, 0, 1)

    def render(self, t):  # drawing goes through chars(); kept for completeness
        return self.sc['koi'].render(t)


def main():
    p = argparse.ArgumentParser(description="ASCII short film: koi -> eye -> moon -> "
                                            "yin-yang -> Creation of Adam -> black hole")
    add_engine_args(p)
    a = p.parse_args()
    if '--frames' not in sys.argv:
        a.frames = round((T['end'] - a.start) * a.fps)   # export the film to the end
    run(a, Film)


if __name__ == '__main__':
    main()
