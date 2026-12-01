#!/usr/bin/env python3
"""
ascii_sisyphus.py - Sisyphus pushing his boulder up the hill, for ever, in ASCII.

A side-on scene at dusk: a long slope rising to a summit, distant mountains,
a low sun and the first stars. Sisyphus leans into his boulder and plods up
the hill - legs stepping, the boulder rolling - until, just short of the top,
he stalls and strains... and the boulder rolls all the way back down. He
straightens, watches it go, turns and trudges down after it,
sets his hands on it and begins again.

Usage
-----
    python ascii_sisyphus.py                     # live in the terminal (Ctrl+C quits)
    python ascii_sisyphus.py --cycle 20          # slower (seconds per attempt)
    python ascii_sisyphus.py --out sisyphus.mp4

Plus the shared options from ascii_engine.py (--cols, --step, --mono, ...).
"""
import argparse
import math

import numpy as np

from ascii_engine import add_engine_args, run, scene_grid, smoothstep, value_noise_2d, starfield, draw_stars

# phases of one attempt, as fractions of the cycle
PUSH_END, STRAIN_END, ROLL_END, WATCH_END, WALK_END = 0.59, 0.635, 0.775, 0.81, 0.95
BOULDER_R = 0.15
SKIN = np.array([0.82, 0.62, 0.46], np.float32)
CLOTH = np.array([0.62, 0.55, 0.45], np.float32)
STONE = np.array([0.66, 0.63, 0.58], np.float32)
LIGHT = np.array([-0.75, 0.66])           # low sun on the left
LIGHT = LIGHT / np.linalg.norm(LIGHT)


def ease(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def two_bone(root, target, l1, l2, bend):
    """Joint position for a two-segment limb from root reaching for target.
    bend = +1 / -1 picks which side the joint goes."""
    d = target - root
    L = float(np.hypot(*d))
    L = min(max(L, 1e-6), l1 + l2 - 1e-6)
    a = (l1 * l1 - l2 * l2 + L * L) / (2 * L)
    h = math.sqrt(max(l1 * l1 - a * a, 0.0))
    u = d / max(float(np.hypot(*d)), 1e-6)
    perp = np.array([-u[1], u[0]]) * bend
    return root + u * a + perp * h


class Sisyphus:
    def __init__(self, a):
        self.W, self.H = a.width, a.height
        X0, Y0 = scene_grid(self.W, self.H)
        self.aspect = self.W / self.H
        zoom, cy = 1.3, -0.07                     # frame the slope, a little closer
        self.cam = (zoom, cy)                     # world -> screen: ((x, y - cy) * zoom)
        self.X, self.Y = X0 / zoom, Y0 / zoom + cy
        self.px = 2.0 / self.H / zoom
        self.cycle = a.cycle
        rng = np.random.default_rng(a.seed)
        sc = min(1.0, self.aspect / 1.78)
        self.sc = sc
        # the ground: flat plain, long slope, rounded summit, drop beyond
        xs = np.linspace(-3, 3, 1200)
        xa, ya, xb, yb = -1.25 * sc, -0.72, 1.02 * sc, 0.40
        g = np.where(xs < xa, ya, np.where(xs < xb, ya + (xs - xa) * (yb - ya) / (xb - xa), yb))
        g = np.where(xs > xb + 0.3 * sc, yb - (xs - xb - 0.3 * sc) * 1.1, g)
        k = np.exp(-np.linspace(-3, 3, 41) ** 2)
        g = np.convolve(np.pad(g, 20, mode='edge'), k / k.sum(), mode='valid')
        self.gx, self.gy = xs, g
        self.x_bottom, self.x_top = -0.95 * sc, 0.80 * sc
        # backdrop
        self.mount = value_noise_2d((1, 2048), 6, rng, 4)[0]
        self.mount2 = value_noise_2d((1, 2048), 10, rng, 3)[0]
        self.dirt = value_noise_2d((256, 256), 18, rng, 3)
        self.rock = value_noise_2d((128, 128), 9, rng, 4)
        self.stars = starfield(self.W, self.H, rng, 0.0008)

    # ---- ground helpers ---------------------------------------------------
    def ground(self, x):
        return float(np.interp(x, self.gx, self.gy))

    def normal(self, x):
        e = 0.01
        dy = self.ground(x + e) - self.ground(x - e)
        n = np.array([-dy, 2 * e])
        return n / np.linalg.norm(n)

    def arc(self, x0, x1):
        xs = np.linspace(x0, x1, 60)
        ys = np.interp(xs, self.gx, self.gy)
        return float(np.sum(np.hypot(np.diff(xs), np.diff(ys)))) * (1 if x1 >= x0 else -1)

    # ---- the story ----------------------------------------------------------
    def state(self, t):
        """Boulder x, Sisyphus hip x, facing (+1 uphill / -1 downhill), lean (rad),
        grip (0 = arms hanging, 1 = hands on the boulder), walk distance (drives
        the steps, and keeps counting across attempts so the stride never jumps),
        strain amount, cycle phase."""
        n, u = divmod(t / self.cycle, 1.0)
        xb0, xb1 = self.x_bottom, self.x_top
        gap = BOULDER_R + 0.20 * self.sc
        climb = xb1 - xb0                                  # walked going up
        lap = 2 * climb                                     # ... and back down again
        strain = 0.0
        if u < PUSH_END:
            k = u / PUSH_END
            # plodding: progress comes in gentle surges with each heave (never backwards)
            k2 = k + 0.006 * math.sin(2 * math.pi * k * 14)
            k2 = 1 - (1 - k2 * smoothstep(0, 0.08, k)) * smoothstep(0, 0.08, 1 - k)   # eases in and out
            xb = xb0 + climb * min(max(k2, 0), 1)
            xh, face, lean, grip = xb - gap, 1, 0.95, 1.0
            walk = xb - xb0
        elif u < STRAIN_END:
            k = (u - PUSH_END) / (STRAIN_END - PUSH_END)
            xb = xb1 + 0.006 * math.sin(k * 5 * math.pi) * (1 - k)
            xh, face, lean, grip = xb1 - gap, 1, 0.95 + 0.08 * math.sin(k * math.pi), 1.0
            walk = climb
            strain = math.sin(k * math.pi)
        elif u < ROLL_END:
            k = (u - STRAIN_END) / (ROLL_END - STRAIN_END)
            roll = k * k * (2 - k * k)                     # gathers speed, then settles at the bottom
            xb = xb1 + climb * -roll
            xh, face = xb1 - gap, 1
            lean = 0.95 + (0.10 - 0.95) * ease(k * 3)      # straightens up
            grip = 1 - ease(k * 3)
            walk = climb
        elif u < WATCH_END:
            xb = xb0
            xh, face, lean, grip = xb1 - gap, -1, 0.10, 0.0
            walk = climb
        elif u < WALK_END:
            # trudges all the way back down, to behind the boulder
            k = ease((u - WATCH_END) / (WALK_END - WATCH_END))
            xb = xb0
            xh = xb1 - gap + (xb0 - xb1) * k
            face, lean, grip = -1, 0.10, 0.0
            walk = climb + (xb1 - gap - xh)
        else:
            # turns, leans in and sets his hands on it again
            k = ease((u - WALK_END) / (1 - WALK_END))
            xb, xh, face = xb0, xb0 - gap, 1
            lean, grip = 0.10 + (0.95 - 0.10) * k, k
            walk = lap
        return xb, xh, face, lean, grip, walk + n * lap, strain, u

    # ---- drawing helpers -----------------------------------------------------
    def to_px(self, x, y):
        return (int((x - self.X[0, 0]) / self.px), int((self.Y[0, 0] - y) / self.px))

    def capsule(self, img, a, b, r, col, light=True):
        r = r * 1.3                                # a touch chunkier, so limbs read in ASCII
        x0, x1 = min(a[0], b[0]) - r, max(a[0], b[0]) + r
        y0, y1 = min(a[1], b[1]) - r, max(a[1], b[1]) + r
        c0, r0 = self.to_px(x0, y1)
        c1, r1 = self.to_px(x1, y0)
        c0, r0 = max(0, c0), max(0, r0)
        c1, r1 = min(self.W, c1 + 2), min(self.H, r1 + 2)
        if c1 <= c0 or r1 <= r0:
            return
        X, Y = self.X[r0:r1, c0:c1], self.Y[r0:r1, c0:c1]
        d = b - a
        l2 = float(d @ d) + 1e-12
        tt = np.clip(((X - a[0]) * d[0] + (Y - a[1]) * d[1]) / l2, 0, 1)
        qx, qy = X - (a[0] + tt * d[0]), Y - (a[1] + tt * d[1])
        dist = np.hypot(qx, qy)
        m = np.clip((r - dist) / self.px + 0.5, 0, 1)
        if light:
            lam = np.clip((qx * LIGHT[0] + qy * LIGHT[1]) / np.maximum(dist, 1e-6), -1, 1)
            shade = 0.45 + 0.55 * np.clip(lam, 0, 1) + 0.15
        else:
            shade = np.ones_like(dist)
        sub = img[r0:r1, c0:c1]
        sub[:] = sub * (1 - m[..., None]) + (col * shade[..., None]) * m[..., None]

    def render(self, t):
        H, W = self.H, self.W
        X, Y = self.X, self.Y
        xb, xh, face, lean, grip, walk, strain, u = self.state(t)

        # ---- sky, sun, stars, mountains
        sky_t = np.clip((Y + 0.8) / 1.8, 0, 1)[..., None]
        img = (np.array([0.36, 0.16, 0.10], np.float32) * (1 - sky_t) ** 2
               + np.array([0.10, 0.08, 0.20], np.float32) * sky_t)
        draw_stars(img, self.stars, t, (0.8, 0.8, 1.0))
        img *= 1.0
        sx, sy = -1.25 * self.sc, -0.46
        dsun = np.hypot(X - sx, Y - sy)
        img += (np.array([1.0, 0.55, 0.25], np.float32)
                * (np.exp(-(dsun / 0.45) ** 2) * 0.22)[..., None])
        img = np.where((dsun < 0.11)[..., None], np.array([1.0, 0.78, 0.45], np.float32), img)
        cols = ((X[0] + self.aspect) / (2 * self.aspect) * 2047).astype(int)
        ridge1 = -0.38 + 0.22 * self.mount[cols]
        ridge2 = -0.52 + 0.14 * self.mount2[cols]
        img = np.where((Y < ridge1[None, :])[..., None], np.array([0.20, 0.12, 0.20], np.float32), img)
        img = np.where((Y < ridge2[None, :])[..., None], np.array([0.13, 0.08, 0.12], np.float32), img)

        # ---- the hill
        gy = np.interp(X[0], self.gx, self.gy)[None, :]
        below = Y < gy
        di = self.dirt[((Y * 70).astype(int)) % 256, ((X * 70).astype(int)) % 256]
        earth = np.array([0.40, 0.29, 0.19], np.float32) * (0.7 + 0.3 * di[..., None])
        depth = np.clip((gy - Y) / 0.35, 0, 1)[..., None]
        earth = earth * (1 - 0.8 * depth)
        rim = np.exp(-((gy - Y) / 0.012) ** 2)[..., None]
        earth = earth + np.array([0.75, 0.50, 0.30], np.float32) * rim * 0.6
        img = np.where(below[..., None], earth, img)

        # ---- the boulder (rolls: its texture turns with the distance travelled)
        n_b = self.normal(xb)
        cb = np.array([xb, self.ground(xb)]) + n_b * BOULDER_R
        roll_ang = -self.arc(self.x_bottom, xb) / BOULDER_R
        dx, dy = X - cb[0], Y - cb[1]
        db = np.hypot(dx, dy)
        lump = BOULDER_R * (1 + 0.05 * np.cos(3 * np.arctan2(dy, dx) - roll_ang))
        inb = db < lump
        if inb.any():
            ca, sa = math.cos(-roll_ang), math.sin(-roll_ang)
            rx, ry = (ca * dx - sa * dy)[inb], (sa * dx + ca * dy)[inb]
            tx = ((rx / BOULDER_R + 1) * 63).astype(int) % 128
            ty = ((ry / BOULDER_R + 1) * 63).astype(int) % 128
            tex = self.rock[ty, tx]
            nz = np.sqrt(np.clip(1 - (db[inb] / lump[inb]) ** 2, 0, 1))
            lam = np.clip((dx[inb] * LIGHT[0] + dy[inb] * LIGHT[1]) / BOULDER_R * 0.8 + nz * 0.5, 0, 1)
            shade = 0.25 + 0.85 * lam
            col = STONE * shade[:, None] * (0.8 + 0.25 * tex[:, None])
            cracks = np.abs(tex) < 0.04
            col[cracks] *= 0.45
            img[inb] = col

        # ---- Sisyphus
        gh = self.ground(xh)
        f = face
        hip = np.array([xh, gh + 0.19 * self.sc])
        # torso leans towards where he is going
        torso = 0.19 * self.sc
        sh = hip + torso * np.array([f * math.sin(lean), math.cos(lean)])
        head = sh + 0.055 * self.sc * np.array([f * math.sin(lean * 0.8), math.cos(lean * 0.8)]) \
            + np.array([f * 0.012, 0.0]) * self.sc
        thigh = shin = 0.105 * self.sc
        # legs: steps driven by distance walked (stance pushes back, swing lifts forward)
        step = 0.16 * self.sc
        legs = []
        for i in (0, 1):
            ph = (walk / step + 0.5 * i) % 1.0
            amp = 0.07 * self.sc
            if ph < 0.62:
                off = amp - 2 * amp * ph / 0.62
                lift = 0.0
            else:
                w = (ph - 0.62) / 0.38
                off = -amp + 2 * amp * w
                lift = 0.035 * self.sc * math.sin(math.pi * w)
            back = -f * 0.05 * self.sc * (0.2 + 0.8 * grip)
            fx = xh + f * off + back
            foot = np.array([fx, self.ground(fx) + lift + 0.012])
            knee = two_bone(hip, foot, thigh, shin, f)
            legs.append((knee, foot))
        # arms: on the boulder when pushing, otherwise hanging (and swinging)
        arms = []
        for i in (0, 1):
            to_sh = sh - cb
            on_rock = cb + to_sh / np.linalg.norm(to_sh) * BOULDER_R + np.array([0, (0.03 - 0.06 * i) * self.sc])
            swing = 0.04 * math.sin(walk / (0.16 * self.sc) * 2 * math.pi + math.pi * i) * self.sc
            hanging = sh + np.array([f * swing, -0.17 * self.sc])
            hand = hanging + (on_rock - hanging) * grip
            elbow = two_bone(sh, hand, 0.09 * self.sc, 0.085 * self.sc, -f)
            arms.append((elbow, hand))
        back_col, front_col = SKIN * 0.7, SKIN
        k0, f0 = legs[1]
        self.capsule(img, hip, k0, 0.022 * self.sc, back_col)
        self.capsule(img, k0, f0, 0.019 * self.sc, back_col)
        e0, h0 = arms[1]
        self.capsule(img, sh, e0, 0.017 * self.sc, back_col)
        self.capsule(img, e0, h0, 0.015 * self.sc, back_col)
        self.capsule(img, hip, sh, 0.038 * self.sc, front_col)                 # torso
        self.capsule(img, hip + np.array([0, 0.0]), hip + (sh - hip) * 0.35,
                     0.040 * self.sc, CLOTH)                                    # loincloth
        self.capsule(img, head, head, 0.034 * self.sc, front_col)              # head
        k1, f1 = legs[0]
        self.capsule(img, hip, k1, 0.023 * self.sc, front_col)
        self.capsule(img, k1, f1, 0.020 * self.sc, front_col)
        e1, h1 = arms[0]
        self.capsule(img, sh, e1, 0.018 * self.sc, front_col)
        self.capsule(img, e1, h1, 0.016 * self.sc, front_col)

        # dust kicked up by the rolling boulder
        if PUSH_END < u < ROLL_END + 0.03 and xb < self.x_top - 0.05:
            rng = np.random.default_rng(int(t * 20))
            for _ in range(25):
                ox = rng.uniform(0.0, 0.35) * self.sc
                px_ = cb[0] + ox
                py_ = self.ground(px_) + rng.uniform(0, 0.09)
                ci, ri = self.to_px(px_, py_)
                if 0 <= ci < W - 1 and 0 <= ri < H - 1:
                    img[ri:ri + 2, ci:ci + 2] += np.array([0.35, 0.28, 0.2], np.float32) * rng.uniform(0.2, 0.8)

        return np.clip(img, 0, 1.3)


def main():
    p = argparse.ArgumentParser(description="ASCII Sisyphus pushing his boulder")
    p.add_argument('--cycle', type=float, default=17.0, help='seconds per attempt (push, roll back, return)')
    add_engine_args(p)
    p.set_defaults(seed=12, floor=0.12, contrast=0.75, saturation=1.3)
    run(p.parse_args(), Sisyphus)


if __name__ == '__main__':
    main()
