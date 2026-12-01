#!/usr/bin/env python3
"""
ascii_moon.py - The moon turning and passing through its phases, in ASCII.

The surface is generated: hundreds of craters (bowls with raised rims, a few
young ones with bright rays) and dark maria. The sun circles round so the moon
goes from crescent to full to new, with the craters standing out sharply along
the terminator, while the moon slowly rotates and stars twinkle behind it.

Usage
-----
    python ascii_moon.py                        # live in the terminal (Ctrl+C quits)
    python ascii_moon.py --tint blood           # silver, gold, blood (eclipse red), ice
    python ascii_moon.py --phase-period 12      # faster phases
    python ascii_moon.py --out moon.mp4

Plus the shared options from ascii_engine.py (--cols, --ramp, --mono, ...).
"""
import argparse
import math

import numpy as np

from ascii_engine import (add_engine_args, run, scene_grid, smoothstep, value_noise_2d,
                          starfield, draw_stars)

TINTS = {
    'silver': (1.00, 0.97, 0.90),
    'gold':   (1.00, 0.82, 0.50),
    'blood':  (1.00, 0.35, 0.18),
    'ice':    (0.75, 0.88, 1.00),
}


def make_surface(rng, w=1024, h=512, n_craters=900):
    """Equirectangular height and albedo maps."""
    lon = (np.arange(w) + 0.5) / w * 2 * np.pi - np.pi
    lat = np.pi / 2 - (np.arange(h) + 0.5) / h * np.pi
    sin_lat, cos_lat = np.sin(lat), np.cos(lat)

    # Maria: big smooth dark basins (more on one hemisphere, like the real moon).
    maria_n = value_noise_2d((h, w), 3, rng, 3)
    bias = 0.25 * np.cos(lon)[None, :] * np.cos(lat)[:, None]
    maria = smoothstep(0.22, 0.42, maria_n + bias)
    albedo = 1.0 - 0.5 * maria + 0.06 * value_noise_2d((h, w), 40, rng, 3)
    height = -0.004 * maria + 0.002 * value_noise_2d((h, w), 60, rng, 3)

    # Craters: power-law sizes, fewer inside maria.
    radii = 0.008 * (1 - rng.random(n_craters)) ** -0.55
    radii = np.clip(radii, 0.008, 0.22)
    for i in range(n_craters):
        r = radii[i]
        c_lon = rng.uniform(-np.pi, np.pi)
        c_lat = math.asin(rng.uniform(-1, 1))
        ri = int((np.pi / 2 - c_lat) / np.pi * h)
        ci = int((c_lon + np.pi) / (2 * np.pi) * w) % w
        if maria[min(ri, h - 1), ci] > 0.5 and rng.random() < 0.7 and r < 0.1:
            continue
        reach = r * (4.0 if r > 0.05 else 2.2)
        rows = np.nonzero(np.abs(lat - c_lat) < reach)[0]
        if rows.size == 0:
            continue
        cosd = (np.sin(c_lat) * sin_lat[rows, None]
                + math.cos(c_lat) * cos_lat[rows, None] * np.cos(lon[None, :] - c_lon))
        d = np.arccos(np.clip(cosd, -1, 1))
        x = d / r
        near = x < reach / r
        if not near.any():
            continue
        depth = 0.18 * r
        bowl = np.where(x < 1, depth * (x ** 2 - 1), 0.0)
        rim = 0.35 * depth * np.exp(-((x - 1) / 0.22) ** 2)
        ejecta = np.where(x > 1, 0.12 * depth * np.exp(-(x - 1) * 1.5), 0.0)
        h_add = bowl + rim + ejecta
        if r > 0.04:  # central peak in the bigger craters
            h_add += 0.4 * depth * np.exp(-(x / 0.18) ** 2)
        a_add = 0.10 * np.exp(-((x - 1) / 0.15) ** 2) - 0.05 * (x < 0.9)
        young = rng.random() < 0.06 and r > 0.02
        if young:  # bright ray system
            bearing = np.arctan2(np.sin(lon[None, :] - c_lon) * cos_lat[rows, None],
                                 sin_lat[rows, None] - math.sin(c_lat) * cosd)
            phase = rng.uniform(0, 2 * np.pi, 3)
            streak = (np.cos(bearing * 11 + 1.5 * np.sin(bearing * 3 + phase[0])) > 0.6)
            rays = streak * np.exp(-np.maximum(x - 1, 0) / 3.0) * (x > 0.8) * (d < 0.9)
            a_add += 0.35 * rays + 0.25 * (x < 1.2)
        height[rows] += h_add * near
        albedo[rows] += a_add * near

    dh_dlat, dh_dlon = np.gradient(height, np.pi / h, 2 * np.pi / w)
    dh_dlat = -dh_dlat  # row index increases southward
    return (np.clip(albedo, 0.2, 1.6).astype(np.float32),
            dh_dlon.astype(np.float32), dh_dlat.astype(np.float32))


class Moon:
    def __init__(self, a):
        self.W, self.H = a.width, a.height
        self.X, self.Y = scene_grid(self.W, self.H)
        self.px = 2.0 / self.H
        rng = np.random.default_rng(a.seed)
        print("Generating lunar surface...")
        self.albedo, self.dlon, self.dlat = make_surface(rng)
        self.stars = starfield(self.W, self.H, rng, 0.0015)
        self.R = 0.82 * min(1.0, self.W / self.H / 1.0)
        self.tint = np.array(TINTS[a.tint], np.float32)
        self.rot_period, self.phase_period = a.rot_period, a.phase_period
        self.bump = a.bump
        self.brightness = a.brightness

        # Static geometry of the disk (view-space normal for every pixel).
        X, Y, R = self.X, self.Y, self.R
        r2 = (X / R) ** 2 + (Y / R) ** 2
        self.inside = r2 < 1.0
        self.edge = np.clip((R - np.sqrt(X ** 2 + Y ** 2)) / self.px + 0.5, 0, 1)
        self.r = np.sqrt(X ** 2 + Y ** 2)
        idx = np.nonzero(self.edge > 0)
        self.idx = idx
        self.n = np.stack([X[idx] / R, Y[idx] / R,
                           np.sqrt(np.clip(1 - r2[idx], 0, 1))], 1).astype(np.float32)

    def render(self, t):
        H, W = self.H, self.W
        img = np.zeros((H, W, 3), np.float32)
        draw_stars(img, self.stars, t)

        # Moon orientation: slow spin around the (slightly tilted) axis.
        spin = 2 * np.pi * t / self.rot_period
        tilt = 0.12
        n = self.n
        # view -> body: undo tilt (about x), then spin (about y)
        ct, st = math.cos(tilt), math.sin(tilt)
        y1 = ct * n[:, 1] + st * n[:, 2]
        z1 = -st * n[:, 1] + ct * n[:, 2]
        cs, ss = math.cos(-spin), math.sin(-spin)
        bx = cs * n[:, 0] + ss * z1
        bz = -ss * n[:, 0] + cs * z1
        by = y1
        lon = np.arctan2(bx, bz)
        lat = np.arcsin(np.clip(by, -1, 1))
        hh, ww = self.albedo.shape
        ci = ((lon + np.pi) / (2 * np.pi) * ww).astype(np.int32) % ww
        ri = np.clip(((np.pi / 2 - lat) / np.pi * hh).astype(np.int32), 0, hh - 1)
        alb = self.albedo[ri, ci]
        gl = self.dlon[ri, ci] / np.maximum(np.cos(lat), 0.05)
        gt = self.dlat[ri, ci]

        # bumped normal in body space
        east = np.stack([np.cos(lon), np.zeros_like(lon), -np.sin(lon)], 1)
        north = np.stack([-np.sin(lat) * np.sin(lon), np.cos(lat), -np.sin(lat) * np.cos(lon)], 1)
        nb = np.stack([bx, by, bz], 1) - self.bump * (gl[:, None] * east + gt[:, None] * north)
        nb /= np.linalg.norm(nb, axis=1, keepdims=True)

        # Sun circles round: psi = pi new moon -> pi/2 first quarter -> 0 full
        # -> -pi/2 last quarter -> new again. Starts as a waxing crescent.
        psi = 2.5 - 2 * np.pi * t / self.phase_period
        L = np.array([math.sin(psi), 0.15, math.cos(psi)])
        L /= np.linalg.norm(L)
        Ly = ct * L[1] + st * L[2]; Lz = -st * L[1] + ct * L[2]
        Lb = np.array([cs * L[0] + ss * Lz, Ly, -ss * L[0] + cs * Lz])
        mu0 = np.clip(nb @ Lb, 0, None)
        mu = np.clip(n[:, 2], 0.05, 1)
        ls = 2 * mu0 / (mu0 + mu + 1e-6)                    # Lommel-Seeliger (flat full moon)
        shade = 0.55 * ls * 0.6 + 0.45 * mu0 * 1.1           # plus Lambert for crisp terminator
        light = alb * shade * self.brightness
        earthshine = 0.07 * alb * (0.5 + 0.5 * math.cos(psi + np.pi))
        col = (light[:, None] * self.tint
               + earthshine[:, None] * np.array([0.6, 0.75, 1.0], np.float32))
        a = self.edge[self.idx][:, None]
        img[self.idx] = img[self.idx] * (1 - a) + col * a

        # faint halo, brighter when more of the moon is lit
        lit = 0.5 + 0.5 * math.cos(psi)
        halo = np.exp(-np.maximum(self.r - self.R, 0) / 0.12) * (self.r > self.R) * 0.18 * lit
        img += halo[..., None] * self.tint
        return img


def main():
    p = argparse.ArgumentParser(description="ASCII moon")
    p.add_argument('--tint', default='silver', choices=sorted(TINTS))
    p.add_argument('--rot-period', dest='rot_period', type=float, default=40.0,
                   help='seconds per full rotation')
    p.add_argument('--phase-period', dest='phase_period', type=float, default=20.0,
                   help='seconds for a full cycle of phases (new -> full -> new)')
    p.add_argument('--bump', type=float, default=1.6, help='crater relief strength')
    p.add_argument('--brightness', type=float, default=1.45)
    add_engine_args(p)
    p.set_defaults(seed=5, floor=0.04, contrast=0.7, saturation=1.2)
    run(p.parse_args(), Moon)


if __name__ == '__main__':
    main()
