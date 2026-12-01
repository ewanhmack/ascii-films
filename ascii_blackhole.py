#!/usr/bin/env python3
"""
ascii_blackhole.py - The Interstellar-style black hole from blackhole.py, drawn
in ASCII characters, with the accretion disk rotating.

Usage
-----
    python ascii_blackhole.py                          # live, fills the terminal (Ctrl+C quits)
    python ascii_blackhole.py --palette neon           # fire, plasma, neon, matrix, interstellar
    python ascii_blackhole.py --mono                   # white characters only
    python ascii_blackhole.py --cols 160 --rows 50     # fixed size
    python ascii_blackhole.py --out ascii_blackhole.mp4

All the look/camera options of blackhole.py also work here
(--doppler, --elevation, --roll, --brightness, --exposure, ...), plus the
shared ASCII options described in ascii_engine.py.

Tip: on Windows use Windows Terminal (24-bit colour) and shrink the font
(Ctrl + minus) for more detail.
"""
import math
import sys

import numpy as np

from ascii_engine import add_engine_args, run
from blackhole import BlackHoleRenderer, build_parser


class BlackHoleScene:
    def __init__(self, a):
        # Make sure the whole disk fits across: at least ~50 degrees horizontally.
        aspect = a.width / a.height
        if '--fov' not in sys.argv:
            a.fov = max(34.0, math.degrees(2 * math.atan(math.tan(math.radians(25)) / aspect)))
        a.ss = 1
        a.spin = 1.0  # renderer time 1.0 = one orbit of the inner edge
        self.orbit_time = a.orbit_time
        self.r = BlackHoleRenderer(a)

    def render(self, t):
        return self.r.render(t / self.orbit_time).astype(np.float32) / 255.0


def main():
    p = build_parser("Animated ASCII black hole")
    p.add_argument('--orbit-time', type=float, default=3.0,
                   help='seconds for the inner edge of the disk to go round once')
    add_engine_args(p)
    p.set_defaults(out=None, fps=24, frames=240, bloom=0.7, stars=1.3, palette='fire',
                   clumps=1.2, texture_contrast=2.8, orbit_power=0.9, doppler=0.35,
                   temperature=1.0, brightness=2.4, contrast=0.7, floor=0.17, saturation=1.6)
    run(p.parse_args(), BlackHoleScene)


if __name__ == '__main__':
    main()
