#!/usr/bin/env python3
"""
ascii_showcase.py - All the ASCII animations in one loop, blending into each other.

Black hole -> koi pond -> eye -> moon -> Creation of Adam -> yin-yang -> back
to the black hole. Each scene plays for a few seconds, then the next one
blends through it. Blending happens per character, so every scene keeps its
own look (contrast, black level, colours) while it is on screen.

Transition styles:
    dissolve   the next scene eats through in organic clumps
    wipe       a diagonal sweep
    iris       an expanding circle from the centre
    fade       a straight crossfade
    mix        cycle through all of the above (default)
dissolve, wipe and iris have a glittering front of random characters.

Usage
-----
    python ascii_showcase.py                         # live in the terminal (Ctrl+C quits)
    python ascii_showcase.py --style dissolve
    python ascii_showcase.py --order eye,moon,yinyang --hold 6 --transition 3
    python ascii_showcase.py --out showcase.mp4      # exports exactly one full loop

Plus the shared options from ascii_engine.py (--cols, --fps, --mono, ...).
Startup takes a few seconds while every scene is prepared.
"""
import argparse
import importlib
import sys

import numpy as np

from ascii_engine import (add_engine_args, run, to_cells, cells_to_levels, levels_to_idx,
                          smoothstep, value_noise_2d)

# name: (module, start time within that scene, seconds fully on screen)
SCENES = {
    'blackhole': ('ascii_blackhole', 0.0, 8.0),
    'koi':       ('ascii_koi', 2.0, 8.0),
    'eye':       ('ascii_eye', 2.0, 8.0),
    'moon':      ('ascii_moon', 0.0, 9.0),
    'creation':  ('ascii_creation', 1.0, 9.0),   # hands enter, almost touch, withdraw
    'yinyang':   ('ascii_yinyang', 0.0, 8.0),
}
DEFAULT_ORDER = 'blackhole,koi,eye,moon,creation,yinyang'
TRANSITIONS = ['dissolve', 'wipe', 'iris', 'fade']


def scene_args(module, a_main):
    """The scene's own default settings (as if run on its own), resized to ours."""
    cap = {}
    orig_run, orig_argv = module.run, sys.argv
    module.run = lambda a, make: cap.update(a=a, make=make)
    sys.argv = [orig_argv[0]]
    try:
        module.main()
    finally:
        module.run, sys.argv = orig_run, orig_argv
    sa = cap['a']
    for k in ('width', 'height', 'rows', 'cols', 'fps', 'mono', 'char_aspect'):
        setattr(sa, k, getattr(a_main, k))
    return sa, cap['make']


def plan(a, quiet=False):
    """[(name, module, start offset, hold)] and the loop length in seconds.
    Scenes whose script can't be loaded are skipped with a message."""
    names = [n.strip() for n in a.order.split(',') if n.strip()]
    bad = [n for n in names if n not in SCENES]
    if bad or not names:
        sys.exit(f"--order: unknown scene(s) {bad}; choose from {', '.join(SCENES)}")
    items = []
    for n in names:
        try:
            importlib.import_module(SCENES[n][0])
        except ImportError as e:
            if not quiet:
                print(f"Skipping {n}: {e}")
            continue
        items.append((n, SCENES[n][0], SCENES[n][1], a.hold or SCENES[n][2]))
    if not items:
        sys.exit("None of the scenes could be loaded.")
    return items, sum(hold + a.transition for *_, hold in items)


def uniform(field):
    """Rank-normalise so a threshold q covers exactly a fraction q of the cells."""
    r = np.empty(field.size)
    r[np.argsort(field, axis=None)] = np.linspace(0, 1, field.size)
    return r.reshape(field.shape)


class Showcase:
    def __init__(self, a):
        self.rows, self.cols = a.rows, a.cols
        self.trans, self.style = a.transition, a.style
        items, self.cycle = plan(a, quiet=True)
        self.items = []
        start = 0.0
        for name, mod_name, off, hold in items:
            print(f"  preparing {name}...", flush=True)
            sa, make = scene_args(importlib.import_module(mod_name), a)
            self.items.append(dict(name=name, scene=make(sa), a=sa, off=off, hold=hold, S=start))
            start += hold + a.transition

        # Per-cell transition maps (0..1): the order cells switch to the next scene.
        rng = np.random.default_rng(a.seed)
        rows, cols = self.rows, self.cols
        yy, xx = np.mgrid[0:rows, 0:cols]
        u, v = xx / max(cols - 1, 1), yy / max(rows - 1, 1)
        vis_w = cols * a.char_aspect                     # width in "row heights"
        clumps = value_noise_2d((rows, cols), 3, rng, 3)
        self.fields = {
            'dissolve': uniform(0.88 * uniform(clumps) + 0.12 * rng.random((rows, cols))),
            'wipe': uniform(u * 0.8 + v * 0.2 + 0.03 * rng.random((rows, cols))),
            'iris': uniform(np.hypot((u - 0.5) * vis_w, (v - 0.5) * rows)
                            + 0.4 * rng.random((rows, cols))),
        }

    def layer(self, it, t):
        sa = it['a']
        cells, edges = to_cells(it['scene'].render(t), self.rows, self.cols, edges=sa.edges > 0)
        level, col, use, kind = cells_to_levels(cells, sa.contrast, sa.floor, sa.saturation,
                                                edges, sa.edges)
        if use is None:
            use = np.zeros(level.shape, bool)
            kind = np.zeros(level.shape, np.int64)
        return level, col, use, kind

    def chars(self, t, ramp):
        n = len(ramp)
        items = self.items
        tm = t % self.cycle
        i = max(k for k, it in enumerate(items) if it['S'] <= tm)
        cur = items[i]
        local = tm - cur['S']
        level, col, use, kind = self.layer(cur, cur['off'] + local)
        if local < cur['hold'] or len(items) == 1:
            return levels_to_idx(level, n, use, kind), col

        # Blending into the next scene (its clock starts at the beginning of the blend).
        p = float(smoothstep(0.0, 1.0, (local - cur['hold']) / self.trans))
        j = (i + 1) % len(items)
        nxt = items[j]
        tb = nxt['off'] + (tm - (nxt['S'] if j > 0 else self.cycle))
        level_b, col_b, use_b, kind_b = self.layer(nxt, tb)
        style = self.style if self.style != 'mix' else TRANSITIONS[i % len(TRANSITIONS)]

        if style == 'fade':
            level = level * (1 - p) + level_b * p
            col = col * (1 - p) + col_b * p
            pick_b = np.full(level.shape, p > 0.5)
            front = None
        else:
            band = 0.022
            q = p * (1 + 2 * band) - band
            field = self.fields[style]
            pick_b = field < q
            front = np.abs(field - q) < band
            level = np.where(pick_b, level_b, level)
            col = np.where(pick_b[..., None], col_b, col)
        use = np.where(pick_b, use_b, use)
        kind = np.where(pick_b, kind_b, kind)
        idx = levels_to_idx(level, n, use, kind)

        if front is not None and front.any():
            # glittering front: random bright characters in a blend of both scenes' colours
            g = np.random.default_rng(int(t * 30))
            k = int(front.sum())
            idx[front] = g.integers(n // 2, n, k)
            mixed = 0.5 * (col[front] + col_b[front])
            col[front] = np.clip(mixed * 0.7 + 0.3 + g.uniform(-0.1, 0.1, (k, 1)), 0, 1)
        return idx, col

    def render(self, t):  # not used for drawing (chars() is), kept for completeness
        it = self.items[0]
        return it['scene'].render(it['off'] + t)


def main():
    p = argparse.ArgumentParser(description="All the ASCII animations, blending into each other")
    p.add_argument('--order', default=DEFAULT_ORDER,
                   help=f"comma-separated scenes to play (from: {', '.join(SCENES)})")
    p.add_argument('--hold', type=float, default=0,
                   help='seconds each scene is shown on its own (default: 8-9 per scene)')
    p.add_argument('--transition', type=float, default=2.5, help='seconds each blend takes')
    p.add_argument('--style', default='mix', choices=['mix'] + TRANSITIONS,
                   help='transition style (mix = cycle through them all)')
    add_engine_args(p)
    a = p.parse_args()
    _, cycle = plan(a)
    if '--frames' not in sys.argv:
        a.frames = round(cycle * a.fps)                # export exactly one full loop
    run(a, Showcase)


if __name__ == '__main__':
    main()
