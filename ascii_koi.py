#!/usr/bin/env python3
"""
ascii_koi.py - Koi fish swimming in a pond, in ASCII.

Top-down view: koi glide along looping paths with their bodies flexing into
the turns, tails beating and pectoral fins paddling. Caustic light ripples
across the water, raindrops make rings, and the fish slide under lily pads.

Usage
-----
    python ascii_koi.py                       # live in the terminal (Ctrl+C quits)
    python ascii_koi.py --fish 7 --speed 1.3
    python ascii_koi.py --out koi.mp4
    python ascii_koi.py --out koi.png --start 4

Plus the shared options from ascii_engine.py (--cols, --ramp, --mono, ...).
"""
import argparse
import math

import numpy as np

from ascii_engine import add_engine_args, run, scene_grid, smoothstep, value_noise_2d, blur

# Body half-width along the fish (0 = nose, 1 = base of tail), relative to max.
BODY_F = np.array([0.00, 0.05, 0.15, 0.30, 0.50, 0.70, 0.85, 1.00])
BODY_R = np.array([0.45, 0.80, 0.98, 1.00, 0.80, 0.50, 0.28, 0.15])

WHITE = np.array([0.96, 0.94, 0.90], np.float32)
RED = np.array([1.00, 0.28, 0.04], np.float32)
BLACK = np.array([0.06, 0.06, 0.08], np.float32)
GOLD = np.array([1.00, 0.76, 0.25], np.float32)
ORANGE = np.array([1.00, 0.50, 0.08], np.float32)

KINDS = ['kohaku', 'ogon', 'sanke', 'tancho', 'kigoi', 'showa', 'kohaku', 'sanke']


def rot(vx, vy, ang):
    c, s = math.cos(ang), math.sin(ang)
    return c * vx - s * vy, s * vx + c * vy


class Koi:
    N = 14  # spine segments

    def __init__(self, rng, kind, length, speed, aspect, depth):
        self.kind, self.len, self.speed, self.depth = kind, length, speed, depth
        self.R = 0.13 * length  # max body half-width

        # Closed, smooth swimming path that stays inside the frame.
        u = np.linspace(0, 2 * np.pi, 4096, endpoint=False)
        p = rng.uniform(0, 2 * np.pi, 4)
        x = np.sin(u + p[0]) + rng.uniform(0.2, 0.45) * np.sin(2 * u + p[1])
        y = np.sin(u + p[2]) + rng.uniform(0.2, 0.5) * np.sin(3 * u + p[3])
        x *= (aspect - 0.35) / np.abs(x).max() * rng.uniform(0.75, 1.0)
        y *= 0.72 / np.abs(y).max() * rng.uniform(0.75, 1.0)
        seg = np.hypot(np.diff(x, append=x[0]), np.diff(y, append=y[0]))
        self.S = np.concatenate([[0], np.cumsum(seg)])
        self.L = self.S[-1]
        self.px = np.append(x, x[0])
        self.py = np.append(y, y[0])
        self.offset = rng.uniform(0, self.L)
        self.dir = rng.choice([-1, 1])
        self.fin_phase = rng.uniform(0, 2 * np.pi)
        # Pattern: random sinusoid sums evaluated in body coordinates (s, v).
        self.pat = [(rng.uniform(4, 11, 4), rng.uniform(1, 4, 4), rng.uniform(0, 6.3, 4))
                    for _ in range(3)]

    # ---- geometry -------------------------------------------------------
    def spine(self, t):
        N = self.N
        f = np.linspace(0, 1, N + 1)
        s_head = self.offset + self.dir * self.speed * t
        s = np.mod(s_head - self.dir * f * self.len, self.L)
        x = np.interp(s, self.S, self.px)
        y = np.interp(s, self.S, self.py)
        # direction each spine point faces (toward the head)
        tx = np.gradient(-x)
        ty = np.gradient(-y)
        n = np.hypot(tx, ty) + 1e-9
        tx, ty = tx / n, ty / n
        nx, ny = -ty, tx
        # swimming wave travelling from head to tail
        beat = 2 * np.pi * self.speed * t / (self.len * 0.9)
        wag = 0.09 * self.len * f ** 1.6 * np.sin(beat - f * 2.6)
        return x + nx * wag, y + ny * wag, tx, ty, nx, ny, f, beat

    def _pattern(self, s, v):
        def field(i):
            fs, fv, ph = self.pat[i]
            return sum(np.sin(fs[j] * s + fv[j] * v + ph[j]) for j in range(4)) / 2.0

        base = np.empty(s.shape + (3,), np.float32)
        k = self.kind
        if k == 'ogon':
            base[:] = GOLD
            return base
        if k == 'kigoi':
            base[:] = ORANGE
            return base
        if k == 'showa':
            base[:] = BLACK
            red = smoothstep(-0.1, 0.15, field(0))
            wht = smoothstep(0.55, 0.8, field(1))
            base = base * (1 - red[..., None]) + RED * red[..., None]
            return base * (1 - wht[..., None]) + WHITE * wht[..., None]
        base[:] = WHITE
        if k == 'tancho':  # single red spot on the head
            red = 1 - smoothstep(0.55, 0.75, np.hypot((s - 0.1) / 0.07, v / 0.75))
        else:
            red = smoothstep(0.15, 0.35, field(0)) * smoothstep(0.03, 0.08, s)
        base = base * (1 - red[..., None]) + RED * red[..., None]
        if k == 'sanke':
            blk = smoothstep(0.85, 1.0, field(2))
            base = base * (1 - blk[..., None]) + BLACK * blk[..., None]
        return base

    def fin_color(self):
        return {'ogon': GOLD, 'kigoi': ORANGE, 'showa': np.array([0.3, 0.3, 0.35], np.float32)
                }.get(self.kind, np.array([0.92, 0.9, 0.88], np.float32))

    # ---- drawing --------------------------------------------------------
    def layers(self, X, Y, t, px_size):
        """Returns (row_slice, col_slice, rgb, alpha) for fins and body."""
        x, y, tx, ty, nx, ny, f, beat = self.spine(t)
        H, W = X.shape
        m = 0.45 * self.len
        # world -> pixel from the grid itself, so this works at any camera zoom
        x0, dxp = X[0, 0], X[0, 1] - X[0, 0]
        y0, dyp = Y[0, 0], Y[0, 0] - Y[1, 0]
        c0 = max(0, int((x.min() - m - x0) / dxp))
        c1 = min(W, int((x.max() + m - x0) / dxp) + 2)
        r0 = max(0, int((y0 - (y.max() + m)) / dyp))
        r1 = min(H, int((y0 - (y.min() - m)) / dyp) + 2)
        if c1 <= c0 or r1 <= r0:
            return None
        sl = (slice(r0, r1), slice(c0, c1))
        Xs, Ys = X[sl], Y[sl]

        rgb = np.zeros(Xs.shape + (3,), np.float32)
        alpha = np.zeros(Xs.shape, np.float32)
        fin_col = self.fin_color()

        def paint(col, a):
            nonlocal rgb, alpha
            a = np.clip(a, 0, 1)
            rgb = rgb * (1 - a[..., None]) + col * a[..., None]
            alpha = alpha + a * (1 - alpha)

        # Tail fin: a forked fan behind the last spine point, swinging with the beat.
        bx, by = x[-1], y[-1]
        dx, dy = rot(-tx[-1], -ty[-1], 0.35 * math.sin(beat - 3.0))
        qx, qy = Xs - bx, Ys - by
        along = qx * dx + qy * dy
        lat = qx * -dy + qy * dx
        ang = np.arctan2(lat, along)
        spread = 0.5 + 0.1 * math.sin(beat)
        rad = np.hypot(qx, qy)
        lt = 0.33 * self.len * (0.7 + 0.3 * np.abs(ang) / spread)
        tail = (1 - smoothstep(spread - 0.08, spread, np.abs(ang))) * \
            (1 - smoothstep(lt - 1.5 * px_size, lt, rad)) * (along > 0)
        rays = 0.78 + 0.22 * np.sin(ang * 28)
        paint(fin_col * rays[..., None], 0.75 * tail)

        # Pectoral fins: paddle-shaped, on both sides behind the head.
        k = int(0.2 * self.N)
        for side in (-1, 1):
            flap = 0.35 * math.sin(t * 3.2 + self.fin_phase + (side > 0) * 1.2)
            fx, fy = -tx[k] * 0.55 + side * nx[k], -ty[k] * 0.55 + side * ny[k]
            nn = math.hypot(fx, fy)
            fx, fy = rot(fx / nn, fy / nn, -side * flap)
            ax_, ay_ = x[k] + side * nx[k] * self.R * 0.6, y[k] + side * ny[k] * self.R * 0.6
            L, Wd = 0.17 * self.len, 0.065 * self.len
            qa = (Xs - ax_) * fx + (Ys - ay_) * fy
            qb = (Xs - ax_) * -fy + (Ys - ay_) * fx
            e = ((qa - L / 2) / (L / 2)) ** 2 + (qb / (Wd / 2)) ** 2
            paint(fin_col * (0.8 + 0.2 * np.sin(np.arctan2(qb, qa) * 20))[..., None],
                  0.8 * (1 - smoothstep(0.8, 1.0, e)))

        # Body: union of tapered capsules along the spine; keep body coords (s, v).
        r = np.interp(f, BODY_F, BODY_R) * self.R
        best = np.full(Xs.shape, 1e9, np.float32)
        bs = np.zeros(Xs.shape, np.float32)
        bv = np.zeros(Xs.shape, np.float32)
        for i in range(self.N):
            ax_, ay_, ex, ey = x[i], y[i], x[i + 1], y[i + 1]
            sx, sy = ex - ax_, ey - ay_
            l2 = sx * sx + sy * sy + 1e-12
            tt = np.clip(((Xs - ax_) * sx + (Ys - ay_) * sy) / l2, 0, 1)
            cx, cy = Xs - (ax_ + tt * sx), Ys - (ay_ + tt * sy)
            rr = r[i] + tt * (r[i + 1] - r[i])
            d = np.hypot(cx, cy) - rr
            better = d < best
            best = np.where(better, d, best)
            bs = np.where(better, (i + tt) / self.N, bs)
            bv = np.where(better, (cx * -sy + cy * sx) / math.sqrt(l2) / rr, bv)
        body_a = np.clip(0.5 - best / px_size, 0, 1)
        col = self._pattern(bs, bv)
        # round, glossy body lit from the upper left
        shade = 0.55 + 0.45 * np.sqrt(np.clip(1 - bv ** 2, 0, 1))
        sheen = 0.35 if self.kind == 'ogon' else 0.18
        col = col * shade[..., None] + sheen * np.exp(-((bv + 0.3) / 0.25) ** 2)[..., None]
        # eyes
        ke = 1
        for side in (-1, 1):
            ex = x[ke] + side * nx[ke] * r[ke] * 0.6
            ey = y[ke] + side * ny[ke] * r[ke] * 0.6
            eye = np.hypot(Xs - ex, Ys - ey) < max(0.011 * self.len / 0.5, px_size * 0.7)
            col[eye] = BLACK
        paint(col, body_a)

        # deeper fish look bluer and dimmer
        water = np.array([0.05, 0.22, 0.25], np.float32)
        rgb = rgb * (1 - self.depth) + water * self.depth
        return sl, rgb, alpha


class KoiPond:
    def __init__(self, a):
        self.W, self.H = a.width, a.height
        self.X0, self.Y0 = scene_grid(self.W, self.H)
        self.aspect = self.W / self.H
        self.set_camera(0.0, 0.0, 1.0)
        rng = np.random.default_rng(a.seed)
        self.fish = []
        for i in range(a.fish):
            self.fish.append(Koi(rng, KINDS[i % len(KINDS)],
                                 length=a.size * rng.uniform(0.8, 1.15),
                                 speed=a.speed * rng.uniform(0.16, 0.26),
                                 aspect=self.aspect, depth=rng.uniform(0.0, 0.35)))
        self.fish.sort(key=lambda k: -k.depth)  # draw deepest first

        # Caustic textures (tileable noise), sampled with drifting offsets.
        self.tex = [value_noise_2d((256, 256), 6, rng, 3) for _ in range(2)]
        # Lily pads: (x, y, radius, notch angle, drift phase, has_flower)
        self.pads = []
        for _ in range(a.pads):
            self.pads.append((rng.uniform(-self.aspect + 0.3, self.aspect - 0.3),
                              rng.uniform(-0.7, 0.7), rng.uniform(0.11, 0.17),
                              rng.uniform(0, 2 * np.pi), rng.uniform(0, 2 * np.pi),
                              rng.random() < 0.5))
        self.pad_morph = None   # set by the film: (pad, amount, iris inner, iris outer)
        self.drop_rng_seed = a.seed * 1000
        self.rain = a.rain

    def set_camera(self, cx, cy, zoom):
        """Look at world point (cx, cy), magnified by zoom (1 = whole pond)."""
        self.cam = (cx, cy, zoom)
        self.X = self.X0 / zoom + cx
        self.Y = self.Y0 / zoom + cy
        self.px = 2.0 / (self.H * zoom)       # world size of one pixel

    def pad_position(self, k, t):
        """Centre and radius of lily pad k at time t (pads drift slowly)."""
        px, py, pr, notch, ph, flower = self.pads[k]
        return px + 0.04 * math.sin(t * 0.15 + ph), py + 0.03 * math.cos(t * 0.12 + ph), pr

    def _box(self, cx, cy, r):
        """Pixel slices covering the square of half-size r around (cx, cy)."""
        x0, y0 = self.X[0, 0], self.Y[0, 0]
        c0 = max(0, int((cx - r - x0) / self.px))
        c1 = min(self.W, int((cx + r - x0) / self.px) + 2)
        r0 = max(0, int((y0 - (cy + r)) / self.px))
        r1 = min(self.H, int((y0 - (cy - r)) / self.px) + 2)
        if c1 <= c0 or r1 <= r0:
            return None
        return slice(r0, r1), slice(c0, c1)

    def water(self, t):
        X, Y = self.X, self.Y
        s = 105.0
        i1 = ((X * s + t * 9.0).astype(np.int32) % 256, (Y * s + t * 4.0).astype(np.int32) % 256)
        i2 = ((X * s * 0.8 - t * 6.0).astype(np.int32) % 256, (Y * s * 0.8 + t * 7.0).astype(np.int32) % 256)
        n = self.tex[0][i1[1], i1[0]] + self.tex[1][i2[1], i2[0]]
        caustic = np.clip(1 - np.abs(n) * 2.2, 0, 1) ** 5
        depth = 0.75 + 0.25 * Y + 0.1 * np.sin(X * 1.3)
        img = (np.array([0.02, 0.10, 0.13], np.float32) * depth[..., None]
               + np.array([0.10, 0.32, 0.32], np.float32) * caustic[..., None] * 0.36)

        # Raindrop ripples (deterministic, so exports are repeatable)
        if self.rain > 0:
            period = 1.2 / self.rain
            j_now = int(t // period)
            for j in range(j_now - 3, j_now + 1):
                age = t - j * period
                if age < 0:
                    continue
                r = np.random.default_rng(self.drop_rng_seed + j)
                cx, cy = r.uniform(-self.aspect, self.aspect), r.uniform(-0.9, 0.9)
                radius = 0.17 * age
                sl = self._box(cx, cy, radius + 0.06)
                if sl is None:
                    continue
                d = np.hypot(X[sl] - cx, Y[sl] - cy)
                ring = np.exp(-((d - radius) / 0.016) ** 2) + \
                    0.5 * np.exp(-((d - radius * 0.6) / 0.013) ** 2)
                img[sl] += (np.array([0.35, 0.6, 0.6], np.float32)
                            * (ring * math.exp(-age * 1.5))[..., None])
        return img

    def draw_pads(self, full, t):
        for k, (px, py, pr, notch, ph, flower) in enumerate(self.pads):
            # pad_morph = (pad index, amount 0..1, iris inner colour, iris outer colour):
            # the film turns this pad into an eye's iris, the lotus into the pupil
            m = self.pad_morph[1] if self.pad_morph and self.pad_morph[0] == k else 0.0
            cx = px + 0.04 * math.sin(t * 0.15 + ph)
            cy = py + 0.03 * math.cos(t * 0.12 + ph)
            sl = self._box(cx + 0.015, cy - 0.02, pr + 0.08)
            if sl is None:
                continue
            X, Y, img = self.X[sl], self.Y[sl], full[sl]
            dx, dy = X - cx, Y - cy
            d = np.hypot(dx, dy)
            th = np.arctan2(dy, dx) - (notch + 0.1 * math.sin(t * 0.1 + ph))
            wedge = np.abs((th + np.pi) % (2 * np.pi) - np.pi) < 0.22 * (1 - m)
            a = np.clip(0.5 - (d - pr) / self.px, 0, 1) * (~wedge | (d < pr * 0.08))
            veins = 0.85 + 0.15 * np.cos(th * 16)
            rim = 1 - 0.35 * smoothstep(pr * 0.75, pr, d)
            col = np.array([0.22, 0.62, 0.16], np.float32) * (veins * rim)[..., None]
            if m > 0:
                _, _, inner, outer = self.pad_morph
                rn = d / pr
                mix = smoothstep(0.3, 0.75, rn)[..., None]
                fib = 0.8 + 0.12 * np.cos(th * 61) + 0.08 * np.cos(th * 23 + rn * 9)
                iris = (np.asarray(inner) * (1 - mix) + np.asarray(outer) * mix) * fib[..., None]
                iris = iris * (1 - 0.75 * smoothstep(0.8, 1.0, rn))[..., None] * 1.5
                col = col * (1 - m) + iris.astype(np.float32) * m
            # shadow on the water
            sh = np.clip(0.5 - (np.hypot(dx - 0.03, dy + 0.04) - pr) / (self.px * 4), 0, 1)
            img *= (1 - 0.5 * sh)[..., None]
            img[:] = img * (1 - a[..., None]) + col * a[..., None]
            if flower:  # lotus: pink petals with a yellow centre (becomes the pupil)
                fx, fy = cx + pr * 0.25 * (1 - m), cy + pr * 0.15 * (1 - m)
                ex, ey = X - fx, Y - fy
                fd = np.hypot(ex, ey)
                fa = np.arctan2(ey, ex) + t * 0.05
                petal = pr * 0.55 * (0.55 + 0.45 * np.abs(np.cos(fa * 4)))
                petal = petal * (1 - m) + pr * 0.38 * m
                fl = np.clip(0.5 - (fd - petal) / self.px, 0, 1)
                fcol = np.array([1.0, 0.55, 0.75], np.float32) * (0.7 + 0.3 * (1 - fd / (pr * 0.55)))[..., None]
                fcol = fcol * (1 - m) + np.float32(0.015) * m
                img[:] = img * (1 - fl[..., None]) + fcol * fl[..., None]
                ctr = fd < pr * 0.12
                img[ctr] = np.array([1.0, 0.85, 0.2], np.float32) * (1 - m) + np.float32(0.015) * m
            full[sl] = img
        return full

    def render(self, t):
        img = self.water(t)
        layers = [f.layers(self.X, self.Y, t, self.px) for f in self.fish]
        # soft shadows of all fish on the pond floor, offset down-right
        mask = np.zeros((self.H, self.W), np.float32)
        for L in layers:
            if L:
                sl, _, a = L
                mask[sl] = np.maximum(mask[sl], a)
        shift = int(0.035 / self.px) + 1
        mask = blur(np.roll(np.roll(mask, shift, 0), shift, 1), 0.012 / self.px)
        img *= (1 - 0.6 * mask)[..., None]
        for L in layers:
            if L:
                sl, rgb, a = L
                img[sl] = img[sl] * (1 - a[..., None]) + rgb * a[..., None]
        return self.draw_pads(img, t)


def main():
    p = argparse.ArgumentParser(description="ASCII koi pond")
    p.add_argument('--fish', type=int, default=5, help='number of koi')
    p.add_argument('--size', type=float, default=0.72, help='fish length (screen height = 2)')
    p.add_argument('--speed', type=float, default=1.0, help='swimming speed multiplier')
    p.add_argument('--pads', type=int, default=3, help='number of lily pads')
    p.add_argument('--rain', type=float, default=1.0, help='raindrops per ~second (0 = none)')
    add_engine_args(p)
    p.set_defaults(seed=7, floor=0.07, contrast=0.75, saturation=1.25)
    run(p.parse_args(), KoiPond)


if __name__ == '__main__':
    main()
