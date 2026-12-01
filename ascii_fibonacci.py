#!/usr/bin/env python3
"""
ascii_fibonacci.py - The Fibonacci (golden) spiral, in ASCII.

First the classic construction: squares of side 1, 1, 2, 3, 5, 8, 13, ...
appear one after another, spiralling outwards, each with a quarter-circle arc
tracing through it, while the camera pulls back to fit them. Then the camera
dives into the spiral forever. The golden spiral is self-similar - zooming in
by the golden ratio while turning a quarter turn gives exactly the same
picture - so the dive loops seamlessly.

Usage
-----
    python ascii_fibonacci.py                    # live in the terminal (Ctrl+C quits)
    python ascii_fibonacci.py --dive 3           # seconds per quarter turn of the dive
    python ascii_fibonacci.py --out fibonacci.mp4

Plus the shared options from ascii_engine.py (--cols, --step, --mono, ...).
"""
import argparse
import math

import numpy as np

from ascii_engine import add_engine_args, run, scene_grid, smoothstep

PHI = (1 + 5 ** 0.5) / 2
# square colours, cycling outwards
# (4 colours, so the endless dive - which repeats every 4 squares - loops seamlessly)
PALETTE = np.array([
    (0.62, 0.24, 0.12), (0.78, 0.55, 0.16), (0.24, 0.44, 0.38), (0.30, 0.30, 0.55),
], np.float32)
BUILD_FROM, BUILD_TO = 9.6, -2.4      # smallest -> largest square shown during the build
GOLD = np.array([1.0, 0.85, 0.40], np.float32)
EDGE = np.array([0.95, 0.90, 0.80], np.float32)


def ease(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


class Fibonacci:
    """Square k is square 0 ([0,1] x [0,1]) mapped k times by f: scale 1/phi,
    turn a quarter clockwise, place next to it. All squares together tile a
    golden rectangle and the arcs join into the spiral, which winds in on P."""
    KMIN, KMAX = -9, 16

    def __init__(self, a):
        self.W, self.H = a.width, a.height
        self.X, self.Y = scene_grid(self.W, self.H)
        self.px = 2.0 / self.H
        self.build = a.build
        self.dive = a.dive
        # f(p) = R(-90) p / phi + (1, 1); its fixed point is the spiral's eye
        A = np.array([[0.0, 1.0], [-1.0, 0.0]]) / PHI
        b = np.array([1.0, 1.0])
        self.P = np.linalg.solve(np.eye(2) - A, b)
        # affine maps from world into each square's own frame (where it is [0,1]^2)
        Ainv = np.linalg.inv(A)
        self.maps = {}
        M, c = np.eye(2), np.zeros(2)                   # world -> square 0 frame
        for k in range(0, self.KMAX + 1):
            self.maps[k] = (M.copy(), c.copy())
            # square k+1 frame: apply f^-1 once more
            M, c = Ainv @ M, Ainv @ (c - b)
        M, c = np.eye(2), np.zeros(2)
        for k in range(-1, self.KMIN - 1, -1):
            M, c = A @ M, A @ c + b                     # world -> square k (k < 0) frame
            self.maps[k] = (M.copy(), c.copy())

    def newest(self, t):
        """Index of the newest (largest) square during the build; k grows smaller
        as the squares grow bigger: 1, 1, 2, 3, 5, 8, ..."""
        return BUILD_FROM + (BUILD_TO - BUILD_FROM) * ease(t / (0.82 * self.build))             if t < self.build else -99

    def camera(self, t):
        """(zoom, turn) about the eye. During the build the camera pulls back so the
        newest square stays in view; afterwards it dives in for ever."""
        if t < self.build:
            u = self.newest(t) + 0.4
        else:
            tau = (t - self.build) / self.dive          # quarter turns since the dive began
            g = tau * tau / 2 if tau < 1 else tau - 0.5  # starts gently from a standstill
            u = -2.0 + (g % 4.0)                        # 4 quarter turns = same picture
        return PHI ** u, -u * math.pi / 2

    def render(self, t):
        H, W = self.H, self.W
        zoom, turn = self.camera(t)
        # screen -> world: about the eye, magnified and turned
        c, s = math.cos(turn), math.sin(turn)
        sx, sy = self.X / zoom, self.Y / zoom * 1.0
        wx = self.P[0] + c * sx - s * sy
        wy = self.P[1] + s * sx + c * sy

        img = np.zeros((H, W, 3), np.float32)
        building = t < self.build
        # during the build, squares appear from small (k large) to big (k small)
        newest = self.newest(t)
        for k in range(self.KMIN, self.KMAX + 1):
            M, cc = self.maps[k]
            lx = M[0, 0] * wx + M[0, 1] * wy + cc[0]
            ly = M[1, 0] * wx + M[1, 1] * wy + cc[1]
            inside = (lx >= 0) & (lx < 1) & (ly >= 0) & (ly < 1)
            if not inside.any():
                continue
            # how big one pixel is in this square's frame
            unit = self.px / zoom * PHI ** k
            appear = 1.0
            trace = 1.0
            if building:
                a_ = k - newest                # > 0 once this square has arrived
                appear = ease((a_ + 0.2) * 3.0)
                trace = ease(a_ * 1.4)          # its arc traces through after it appears
                # the rest of the (larger) squares fade in at the end of the build
                tail = ease((t / self.build - 0.82) / 0.16)
                appear, trace = max(appear, tail), max(trace, tail)
                if appear <= 0:
                    continue
            # fill: a soft gradient across the square in its colour
            col = PALETTE[k % 4]
            shade = 0.55 + 0.45 * (1 - np.hypot(lx - 0.5, ly - 0.5)[inside] / 0.71)
            fill = col * shade[:, None] * appear * 0.55    # dim, so the spiral stands out
            # edges of the square
            d_edge = np.minimum(np.minimum(lx, 1 - lx), np.minimum(ly, 1 - ly))[inside] / unit
            edge = np.clip(1.3 - d_edge, 0, 1)[:, None] * appear
            # the quarter-circle arc (centre (1, 0), radius 1), traced as it appears
            ax, ay = lx[inside] - 1.0, ly[inside]
            d_arc = np.abs(np.hypot(ax, ay) - 1.0) / unit
            along = (np.pi - np.arctan2(ay, ax)) / (np.pi / 2)     # 0 -> 1 through the square
            arc = (np.clip(2.2 - d_arc, 0, 1) + 0.35 * np.exp(-d_arc / 4.0)) * (along <= trace)
            pix = fill * (1 - edge) + EDGE * edge * 0.85
            pix = pix + GOLD * (arc[:, None] * (1.15 + 0.25 * math.sin(t * 3 - k)))
            img[inside] = pix
        return np.clip(img, 0, 1.4)


def main():
    p = argparse.ArgumentParser(description="ASCII Fibonacci spiral")
    p.add_argument('--build', type=float, default=9.0, help='seconds for the squares to build up')
    p.add_argument('--dive', type=float, default=2.5, help='seconds per quarter turn of the dive')
    add_engine_args(p)
    p.set_defaults(seed=1, floor=0.05, contrast=0.8, saturation=1.3)
    run(p.parse_args(), Fibonacci)


if __name__ == '__main__':
    main()
