#!/usr/bin/env python3
"""
blackhole.py - An Interstellar-style black hole with a rotating accretion disk.

How it works
------------
1. Ray tracing (done once): a ray is fired from the camera for every pixel and
   bent by Schwarzschild gravity. For a photon the orbit shape obeys
       a = -1.5 * rs * h^2 * r_vec / r^5          (h = |r x v|, conserved)
   which gives exact light bending when integrated as an ordinary particle.
   We record where each ray pierces the disk plane (up to 3 times, which gives
   the image of the far side of the disk lensed over the top and bottom of the
   hole, plus the thin photon ring), the Doppler/gravitational shift there, and
   where the ray finally escapes to the star field (or whether it fell in).

2. Animation (per frame, cheap): the disk is a procedural texture of
   streaks and rings in (radius, angle). Each frame rotates it with Keplerian
   angular speed  Omega(r) = sqrt(M / r^3), so the inner rings orbit faster than
   the outer ones and the pattern shears over time, like a real disk.

Units: Schwarzschild radius rs = 1 (so M = 0.5). The photon sphere is at
r = 1.5 and the innermost stable orbit (disk inner edge) at r = 3.

Usage
-----
    python blackhole.py                        # 960x540, 150 frames -> blackhole.mp4
    python blackhole.py --preview              # single still -> blackhole_preview.png
    python blackhole.py --width 1920 --height 1080 --ss 2 --frames 300
    python blackhole.py --out blackhole.gif --width 640 --height 360

Needs numpy; imageio + imageio-ffmpeg for MP4 (falls back to a Pillow GIF).
"""
import argparse
import math
import os
import sys
import time

import numpy as np

M = 0.5  # mass in units where rs = 2M = 1


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------
def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def normalize(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _fast_len(n):
    """Smallest 2^a * 3^b * 5^c >= n (FFTs are much faster at these sizes)."""
    best = 1 << (n - 1).bit_length()
    p5 = 1
    while p5 < best:
        p35 = p5
        while p35 < best:
            p = p35
            while p < n:
                p *= 2
            best = min(best, p)
            p35 *= 3
        p5 *= 5
    return best


_BLUR_CACHE = {}


def multi_blur(img, sigmas, weights):
    """sum_i weights[i] * GaussianBlur(img, sigmas[i]) with a single FFT pair.
    Zero-padded so the glow doesn't wrap round the edges."""
    sigma_max = max(sigmas)
    if sigma_max <= 0:
        return img * sum(weights)
    pad = int(3 * sigma_max) + 1
    h, w = img.shape[:2]
    H, W = _fast_len(h + 2 * pad), _fast_len(w + 2 * pad)
    key = (H, W, tuple(sigmas), tuple(weights))
    transfer = _BLUR_CACHE.get(key)
    if transfer is None:
        k2 = np.fft.fftfreq(H)[:, None] ** 2 + np.fft.rfftfreq(W)[None, :] ** 2
        transfer = sum(wt * np.exp(-2.0 * (math.pi * s) ** 2 * k2)
                       for s, wt in zip(sigmas, weights))[..., None].astype(np.complex64)
        _BLUR_CACHE[key] = transfer
    padded = np.zeros((H, W, img.shape[2]), np.float32)
    padded[pad:pad + h, pad:pad + w] = img
    out = np.fft.irfft2(np.fft.rfft2(padded, axes=(0, 1)) * transfer, s=(H, W), axes=(0, 1))
    return out[pad:pad + h, pad:pad + w].astype(np.float32)


def gaussian_blur(img, sigma):
    return img if sigma <= 0 else multi_blur(img, [sigma], [1.0])


# Colour ramps, indexed by "temperature" (0 = cold/dark, ~1 = inner edge).
PAL_X = np.array([0.00, 0.12, 0.30, 0.55, 0.80, 1.05, 1.60])
PALETTES = {
    # soft gold, like the film
    'interstellar': [(0.00, 0.00, 0.00), (0.30, 0.03, 0.00), (0.85, 0.28, 0.03), (1.00, 0.58, 0.18),
                     (1.00, 0.82, 0.55), (1.00, 0.95, 0.86), (0.82, 0.88, 1.00)],
    # saturated: deep red outer rings -> orange -> yellow -> white-hot inner edge
    'fire':         [(0.00, 0.00, 0.00), (0.55, 0.00, 0.02), (1.00, 0.12, 0.00), (1.00, 0.45, 0.00),
                     (1.00, 0.78, 0.10), (1.00, 0.97, 0.65), (0.70, 0.85, 1.00)],
    # magenta -> pink -> peach -> pale yellow
    'plasma':       [(0.00, 0.00, 0.00), (0.25, 0.02, 0.45), (0.70, 0.05, 0.65), (1.00, 0.25, 0.45),
                     (1.00, 0.60, 0.25), (1.00, 0.92, 0.55), (0.85, 0.95, 1.00)],
    # purple -> electric blue -> cyan -> white
    'neon':         [(0.00, 0.00, 0.00), (0.20, 0.00, 0.40), (0.45, 0.05, 0.95), (0.10, 0.45, 1.00),
                     (0.10, 0.90, 1.00), (0.80, 1.00, 1.00), (1.00, 1.00, 1.00)],
    # dark green -> green -> mint (hacker terminal)
    'matrix':       [(0.00, 0.00, 0.00), (0.00, 0.18, 0.03), (0.00, 0.50, 0.10), (0.10, 0.85, 0.25),
                     (0.45, 1.00, 0.50), (0.85, 1.00, 0.85), (1.00, 1.00, 1.00)],
}


def palette(t, name='interstellar'):
    pal = np.array(PALETTES[name])
    return np.stack([np.interp(t, PAL_X, pal[:, c]) for c in range(3)], axis=-1)


# --------------------------------------------------------------------------
# Scene setup
# --------------------------------------------------------------------------
def camera_rays(width, height, fov_deg, distance, elevation_deg, roll_deg):
    el = math.radians(elevation_deg)
    origin = np.array([0.0, distance * math.sin(el), -distance * math.cos(el)])
    forward = -origin / np.linalg.norm(origin)
    right = np.cross([0.0, 1.0, 0.0], forward)
    right /= np.linalg.norm(right)
    up = np.cross(forward, right)
    # Roll the camera around its view axis (tilts the disk on screen).
    rl = math.radians(roll_deg)
    right, up = (math.cos(rl) * right + math.sin(rl) * up,
                 -math.sin(rl) * right + math.cos(rl) * up)

    tan_half = math.tan(math.radians(fov_deg) / 2)
    aspect = width / height
    xs = ((np.arange(width) + 0.5) / width * 2 - 1) * tan_half * aspect
    ys = (1 - (np.arange(height) + 0.5) / height * 2) * tan_half
    X, Y = np.meshgrid(xs, ys)
    dirs = forward + X[..., None] * right + Y[..., None] * up
    return origin, normalize(dirs).reshape(-1, 3)


def make_disk_texture(nr, nphi, seed, clumps=0.0, contrast=1.6):
    """Density texture in (radius, angle): long azimuthal streaks + fine rings,
    plus optional short bright clumps (they make the rotation easy to see)."""
    rng = np.random.default_rng(seed)
    kr = np.fft.fftfreq(nr)[:, None] * nr      # cycles across the disk width
    kp = np.fft.rfftfreq(nphi)[None, :] * nphi  # cycles around the disk
    tex = np.zeros((nr, nphi))
    # (radial bandwidth, azimuthal bandwidth, amplitude): kp << kr => streaks
    for sr, sp, amp in [(6, 2, 1.0), (20, 5, 0.7), (60, 12, 0.45), (180, 30, 0.25)]:
        f = np.fft.rfft2(rng.standard_normal((nr, nphi)))
        n = np.fft.irfft2(f * np.exp(-(kr / sr) ** 2 - (kp / sp) ** 2), s=(nr, nphi))
        tex += amp * n / n.std()
    # Concentric ring structure (purely radial).
    rings = np.fft.irfft(np.fft.rfft(rng.standard_normal(nr * 2))
                         * np.exp(-(np.fft.rfftfreq(nr * 2) * nr * 2 / 90.0) ** 2), n=nr * 2)[:nr]
    tex += 0.9 * (rings / rings.std())[:, None]
    # Clumps / hot spots: short in angle, so you can watch them go round.
    for sr, sp, amp in [(10, 10, 1.0), (35, 40, 0.8), (90, 110, 0.5)]:
        if clumps <= 0:
            break
        f = np.fft.rfft2(rng.standard_normal((nr, nphi)))
        n = np.fft.irfft2(f * np.exp(-(kr / sr) ** 2 - (kp / sp) ** 2), s=(nr, nphi))
        tex += clumps * amp * n / n.std()
    tex /= tex.std()
    return (0.12 + 0.88 / (1 + np.exp(-contrast * tex))).astype(np.float32)


def make_starfield(seed, w=4096, h=2048, n_stars=6000):
    """Equirectangular star map with a faint dusty band."""
    rng = np.random.default_rng(seed + 7)
    sky = np.zeros((h, w, 3), np.float32)
    xs = rng.integers(0, w, n_stars)
    # uniform on the sphere: sample latitude via arcsin
    lat = np.arcsin(rng.uniform(-1, 1, n_stars))
    ys = ((0.5 - lat / np.pi) * (h - 1)).astype(int)
    mag = rng.pareto(2.2, n_stars) * 0.25 + 0.05
    tint = palette(rng.uniform(0.75, 1.5, n_stars))
    np.add.at(sky, (ys, xs), tint * mag[:, None])
    sky = gaussian_blur(sky, 0.6) * 2.2
    # faint band across the sky
    v = np.linspace(-1, 1, h)[:, None]
    u = np.linspace(0, 2 * np.pi, w)[None, :]
    band = np.exp(-((v - 0.25 * np.sin(u + 1.0)) / 0.12) ** 2)
    noise = gaussian_blur(rng.random((h // 8, w // 8, 1)).astype(np.float32), 2.0)
    noise = np.kron(noise[..., 0], np.ones((8, 8)))[:h, :w]
    sky += (band * noise * 0.03)[..., None] * np.array([0.55, 0.6, 0.8], np.float32)
    return sky


def sample_sky(sky, dirs):
    h, w = sky.shape[:2]
    lon = np.arctan2(dirs[:, 2], dirs[:, 0])
    lat = np.arcsin(np.clip(dirs[:, 1], -1, 1))
    x = ((lon / (2 * np.pi) + 0.5) * (w - 1)).astype(int) % w
    y = ((0.5 - lat / np.pi) * (h - 1)).astype(int).clip(0, h - 1)
    return sky[y, x]


# --------------------------------------------------------------------------
# Geodesic ray tracing
# --------------------------------------------------------------------------
def trace(origin, dirs, r_in, r_out, max_cross=3, max_steps=2000, step_scale=0.04):
    n = dirs.shape[0]
    pos = np.tile(origin, (n, 1))
    vel = dirs.astype(np.float64).copy()
    h2 = np.sum(np.cross(pos, vel) ** 2, axis=1)
    idx = np.arange(n)

    hit_r = np.zeros((max_cross, n), np.float32)
    hit_phi = np.zeros((max_cross, n), np.float32)
    hit_g = np.zeros((max_cross, n), np.float32)
    count = np.zeros(n, np.int8)
    final_dir = np.zeros((n, 3), np.float32)
    captured = np.zeros(n, bool)
    far = np.linalg.norm(origin) * 1.3 + 5

    def accel(p, h2a):
        r2 = np.einsum('ij,ij->i', p, p)
        return (-1.5 * h2a / r2 ** 2.5)[:, None] * p

    t0 = time.time()
    for step in range(max_steps):
        if idx.size == 0:
            break
        r = np.sqrt(np.einsum('ij,ij->i', pos, pos))
        dt = np.clip(step_scale * r * r / (r + 1.0), 0.01, 1.0)[:, None]

        # RK4
        k1v = accel(pos, h2)
        k1p = vel
        k2p = vel + 0.5 * dt * k1v
        k2v = accel(pos + 0.5 * dt * k1p, h2)
        k3p = vel + 0.5 * dt * k2v
        k3v = accel(pos + 0.5 * dt * k2p, h2)
        k4p = vel + dt * k3v
        k4v = accel(pos + dt * k3p, h2)
        npos = pos + dt / 6 * (k1p + 2 * k2p + 2 * k3p + k4p)
        nvel = vel + dt / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)

        # Did the ray pierce the disk plane (y = 0)?
        y0, y1 = pos[:, 1], npos[:, 1]
        crossing = (y0 * y1 < 0)
        if crossing.any():
            c = np.nonzero(crossing)[0]
            t = (y0[c] / (y0[c] - y1[c]))[:, None]
            p = pos[c] + t * (npos[c] - pos[c])
            v = vel[c] + t * (nvel[c] - vel[c])
            rh = np.hypot(p[:, 0], p[:, 2])
            ok = (rh >= r_in * 0.97) & (rh <= r_out) & (count[idx[c]] < max_cross)
            if ok.any():
                c, p, v, rh = c[ok], p[ok], v[ok], rh[ok]
                gi = idx[c]
                k = count[gi]
                # Doppler + gravitational shift of the orbiting gas
                u = np.stack([p[:, 2], np.zeros_like(rh), -p[:, 0]], 1) / rh[:, None]
                nph = -v / np.linalg.norm(v, axis=1, keepdims=True)  # toward camera
                beta = np.sqrt(M / np.maximum(rh - 2 * M, 1e-3)).clip(0, 0.99)
                gamma = 1 / np.sqrt(1 - beta ** 2)
                delta = 1 / (gamma * (1 - beta * np.sum(nph * u, 1)))
                g = delta * np.sqrt(np.maximum(1 - 2 * M / rh, 0))
                hit_r[k, gi] = rh
                hit_phi[k, gi] = np.arctan2(p[:, 2], p[:, 0])
                hit_g[k, gi] = g
                count[gi] += 1

        pos, vel = npos, nvel
        r = np.sqrt(np.einsum('ij,ij->i', pos, pos))
        cap = r < 2 * M * 1.01
        esc = (r > far) & (np.einsum('ij,ij->i', pos, vel) > 0)
        full = count[idx] >= max_cross
        done = cap | esc | full
        if done.any():
            captured[idx[cap]] = True
            out = esc | full
            final_dir[idx[out]] = normalize(vel[out])
            keep = ~done
            pos, vel, h2, idx = pos[keep], vel[keep], h2[keep], idx[keep]

        if step % 50 == 0:
            print(f"\r  tracing: step {step:4d}, {idx.size:8d} rays in flight, "
                  f"{time.time() - t0:5.1f}s", end='', flush=True)

    if idx.size:  # anything left orbiting: just use its current heading
        final_dir[idx] = normalize(vel)
    print(f"\r  tracing done in {time.time() - t0:.1f}s" + " " * 40)
    return hit_r, hit_phi, hit_g, count, final_dir, captured


# --------------------------------------------------------------------------
# Renderer
# --------------------------------------------------------------------------
class BlackHoleRenderer:
    def __init__(self, a):
        self.a = a
        self.W, self.H = a.width * a.ss, a.height * a.ss
        self.r_in, self.r_out = a.r_in, a.r_out

        print(f"Ray tracing {self.W}x{self.H} ({self.W * self.H:,} rays)...")
        origin, dirs = camera_rays(self.W, self.H, a.fov, a.distance, a.elevation, a.roll)
        hr, hp, hg, count, fdir, cap = trace(origin, dirs, self.r_in, self.r_out)

        print("Building disk texture and star field...")
        self.tex = make_disk_texture(512, 2048, a.seed, a.clumps, a.texture_contrast)
        sky = make_starfield(a.seed)
        bg = sample_sky(sky, fdir) * a.stars
        bg[cap] = 0.0
        self.bg = bg.reshape(self.H, self.W, 3).astype(np.float32)

        # Pre-compute everything about each disk hit that doesn't change in time.
        self.layers = []
        D = a.doppler
        for k in range(hr.shape[0]):
            sel = np.nonzero(count > k)[0]
            if sel.size == 0:
                continue
            r = hr[k, sel].astype(np.float64)
            g = np.clip(hg[k, sel], 0.05, 5.0) ** D
            fade = smoothstep(self.r_in * 0.97, self.r_in + 0.6, r) * \
                (1 - smoothstep(self.r_out - 4.5, self.r_out, r))
            temp = (self.r_in / r) ** 0.75 * g * a.temperature
            inten = a.brightness * (self.r_in / r) ** 1.6 * g ** 3 * fade
            color = (palette(temp, a.palette) * inten[:, None]).astype(np.float32)
            # Keplerian is Omega ~ r^-1.5 (outer rings crawl); a smaller power
            # keeps the outer rings visibly moving too.
            omega = math.sqrt(M / self.r_in ** 3) * (self.r_in / r) ** a.orbit_power
            fr = ((r - self.r_in * 0.97) / (self.r_out - self.r_in * 0.97)
                  * (self.tex.shape[0] - 1)).clip(0, self.tex.shape[0] - 1.001)
            self.layers.append(dict(sel=sel, color=color, fade=fade.astype(np.float32),
                                    phi=hp[k, sel].astype(np.float64), omega=omega, fr=fr))

        # Simulated time so the inner edge completes `spin` orbits over the clip.
        omega_in = math.sqrt(M / self.r_in ** 3)
        self.t_total = a.spin * 2 * math.pi / omega_in

    def _sample(self, fr, fp):
        tex = self.tex
        nphi = tex.shape[1]
        r0 = fr.astype(np.int64)
        tr = (fr - r0).astype(np.float32)
        p0f = np.floor(fp)
        tp = (fp - p0f).astype(np.float32)
        p0 = p0f.astype(np.int64) % nphi
        p1 = (p0 + 1) % nphi
        a = tex[r0, p0] * (1 - tp) + tex[r0, p1] * tp
        b = tex[r0 + 1, p0] * (1 - tp) + tex[r0 + 1, p1] * tp
        return a * (1 - tr) + b * tr

    def render(self, t):
        """t in [0, 1): fraction of the way through the animation."""
        a = self.a
        n = self.W * self.H
        rgb = np.zeros((n, 3), np.float32)
        trans = np.ones(n, np.float32)
        time_sim = t * self.t_total
        nphi = self.tex.shape[1]
        for L in self.layers:
            sel = L['sel']
            # Material now at angle phi was at phi + Omega*t at time 0.
            fp = (L['phi'] + L['omega'] * time_sim) / (2 * math.pi) * nphi
            dens = self._sample(L['fr'], fp)
            rgb[sel] += trans[sel, None] * L['color'] * dens[:, None]
            alpha = np.clip(a.opacity * dens * L['fade'], 0, 1)
            trans[sel] *= 1 - alpha
        img = rgb.reshape(self.H, self.W, 3) + trans.reshape(self.H, self.W, 1) * self.bg

        # Bloom (the soft glow that makes it look filmic)
        s = self.W / 960
        if a.bloom > 0:
            bright = np.maximum(img - 0.15, 0)
            img = img + multi_blur(bright, [4 * s, 18 * s, 60 * s],
                                   [0.55 * a.bloom, 0.35 * a.bloom, 0.25 * a.bloom])

        # Filmic tone map + gamma
        img = 1 - np.exp(-img * a.exposure)
        img = np.clip(img, 0, 1) ** (1 / 2.2)
        if a.ss > 1:
            img = img.reshape(a.height, a.ss, a.width, a.ss, 3).mean(axis=(1, 3))
        return (img * 255 + 0.5).astype(np.uint8)


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------
def write_animation(renderer, a):
    ext = os.path.splitext(a.out)[1].lower()
    t0 = time.time()
    frames_iter = (renderer.render(i / a.frames) for i in range(a.frames))

    def progress(i):
        el = time.time() - t0
        eta = el / (i + 1) * (a.frames - i - 1)
        print(f"\r  frame {i + 1}/{a.frames}  ({el:5.1f}s elapsed, ~{eta:5.1f}s left)",
              end='', flush=True)

    if ext in ('.mp4', '.mov', '.mkv', '.webm'):
        try:
            import imageio.v2 as imageio
            writer = imageio.get_writer(a.out, fps=a.fps, quality=9, macro_block_size=1)
            for i, f in enumerate(frames_iter):
                writer.append_data(f)
                progress(i)
            writer.close()
            print(f"\nSaved {a.out}")
            return
        except Exception as e:  # no ffmpeg -> fall back to GIF
            print(f"\nVideo export failed ({e}); falling back to GIF.")
            a.out = os.path.splitext(a.out)[0] + '.gif'

    from PIL import Image
    imgs = []
    for i, f in enumerate(frames_iter):
        imgs.append(Image.fromarray(f))
        progress(i)
    imgs[0].save(a.out, save_all=True, append_images=imgs[1:],
                 duration=int(1000 / a.fps), loop=0, optimize=False)
    print(f"\nSaved {a.out}")


def build_parser(description="Interstellar-style animated black hole"):
    """All renderer settings. Reused by ascii_blackhole.py."""
    p = argparse.ArgumentParser(description=description)
    p.add_argument('--width', type=int, default=960)
    p.add_argument('--height', type=int, default=540)
    p.add_argument('--ss', type=int, default=1, help='supersampling factor (2 = smoother, 4x slower trace)')
    p.add_argument('--frames', type=int, default=150)
    p.add_argument('--fps', type=int, default=30)
    p.add_argument('--out', default='blackhole.mp4', help='.mp4 or .gif')
    p.add_argument('--preview', action='store_true', help='render one still PNG and exit')
    # camera
    p.add_argument('--fov', type=float, default=34.0, help='vertical field of view, degrees')
    p.add_argument('--distance', type=float, default=26.0, help='camera distance in rs')
    p.add_argument('--elevation', type=float, default=7.0, help='degrees above the disk plane')
    p.add_argument('--roll', type=float, default=-4.0, help='camera roll, degrees')
    # disk
    p.add_argument('--r-in', dest='r_in', type=float, default=3.0, help='inner disk radius (rs)')
    p.add_argument('--r-out', dest='r_out', type=float, default=13.0, help='outer disk radius (rs)')
    p.add_argument('--spin', type=float, default=1.0, help='orbits of the inner edge over the clip')
    p.add_argument('--doppler', type=float, default=0.45,
                   help='0 = symmetric disk like the film, 1 = physically correct beaming')
    p.add_argument('--brightness', type=float, default=1.6)
    p.add_argument('--temperature', type=float, default=0.95, help='shifts colour toward white/blue')
    p.add_argument('--opacity', type=float, default=0.9)
    # look
    p.add_argument('--exposure', type=float, default=1.4)
    p.add_argument('--bloom', type=float, default=0.8)
    p.add_argument('--palette', default='interstellar', choices=sorted(PALETTES),
                   help='disk colours')
    p.add_argument('--clumps', type=float, default=0.0,
                   help='amount of bright clumps in the disk (makes rotation more visible)')
    p.add_argument('--texture-contrast', dest='texture_contrast', type=float, default=1.6,
                   help='contrast between dense and empty parts of the disk')
    p.add_argument('--orbit-power', dest='orbit_power', type=float, default=1.5,
                   help='how fast rotation slows with radius: 1.5 = Keplerian, 0 = rigid spin')
    p.add_argument('--stars', type=float, default=1.0)
    p.add_argument('--seed', type=int, default=3)
    return p


def main():
    a = build_parser().parse_args()

    r = BlackHoleRenderer(a)
    if a.preview:
        from PIL import Image
        out = os.path.splitext(a.out)[0] + '_preview.png'
        Image.fromarray(r.render(0.0)).save(out)
        print(f"Saved {out}")
        return
    print(f"Rendering {a.frames} frames...")
    write_animation(r, a)


if __name__ == '__main__':
    sys.exit(main())
