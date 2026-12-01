"""
ascii_engine.py - Shared ASCII-art animation engine.

Every animation in this folder is a "scene": an object with a method
    render(t) -> float32 RGB image of shape (height, width, 3), values 0..1
where t is time in seconds. This module turns those images into coloured
characters and either plays them live in the terminal or exports a video.

Each character cell covers a small block of pixels: the block's brightness
picks the character from a ramp (dark -> bright) and its colour tints it.

Common options (every animation script accepts these):
    --cols / --rows      size in characters (default: terminal size; 240 wide
                         = 1920x1080 when exporting)
    --ramp               classic, dense, blocks, binary, or your own string
    --mono               plain characters, no colour
    --contrast           < 1 fills in more characters, > 1 fewer
    --floor              black level (higher = emptier background)
    --saturation         colour intensity (1 = natural)
    --edges              outline detail drawn with line characters (0 = off)
    --fps                frames per second
    --out FILE           export instead of playing live: .mp4, .gif or .png
    --frames N           number of frames to export
    --start SECONDS      start time (for .png: the moment to capture)
    --font-size N        text size in exported videos
    --once               print one frame to the terminal and exit
    --fill               live: use the whole terminal, not the video's 16:9 frame
    --workers N          live: render processes (default: one per spare CPU core)
    --pixel-detail N     live: pixels per character across, 1 = fastest, 2 = finest
                         (default: 2, or 1 in very big terminals to keep 24 fps)
    --step               step through frames by hand: space/right = next frame,
                         left = back, ] / [ = 10 frames, q = quit
"""
import math
import os
import shutil
import sys
import time

import numpy as np

RAMPS = {
    'classic': " .,-~:;=!*#$@",
    'dense':   " .'`^\",:;Il!i><~+_-?][}{1)(|/tfjrxnuvczXYUJCLQ0OZmwqpdbkhao*#MW&8%B@$",
    'blocks':  " .:-=+*%#@░▒▓█",
    'binary':  " 01",
}


# --------------------------------------------------------------------------
# Arguments
# --------------------------------------------------------------------------
def add_engine_args(p):
    """Add the shared options to a parser (skipping any it already has)."""
    def add(name, **kw):
        if name not in p._option_string_actions:
            p.add_argument(name, **kw)

    add('--cols', type=int, default=None, help='characters across (default: terminal width)')
    add('--rows', type=int, default=None, help='character rows (default: terminal height)')
    add('--ramp', default='classic',
        help=f"character set: {', '.join(RAMPS)} or your own string, dark to bright")
    add('--mono', action='store_true', help='no colour, plain characters')
    add('--contrast', type=float, default=0.8, help='<1 fills more characters, >1 fewer')
    add('--floor', type=float, default=0.06,
        help='black level: higher = emptier background, lower = more haze')
    add('--saturation', type=float, default=1.3, help='colour intensity (1 = natural)')
    add('--edges', type=float, default=0.3,
        help='outline detail: draw edges with line characters (lower = more edges, 0 = off)')
    add('--char-aspect', type=float, default=0.5,
        help='terminal character width/height (live mode)')
    add('--fps', type=int, default=24)
    add('--out', default=None, help='export to .mp4, .gif or .png instead of playing live')
    add('--frames', type=int, default=240, help='frames to export')
    add('--start', type=float, default=0.0, help='start time in seconds')
    add('--font-size', type=int, default=14, help='font size for exported video')
    add('--once', action='store_true', help='print a single frame and exit')
    add('--workers', type=int, default=0,
        help='live mode: render processes (default: one per spare CPU core, 1 = no parallel)')
    add('--duration', type=float, default=0, help='live mode: stop after this many seconds (0 = run until Ctrl+C)')
    add('--stats', default=None, help='live mode: write frame timing to this JSON file')
    add('--pixel-detail', dest='pixel_detail', type=int, default=0,
        help='live mode: pixels across each character, 1 (fastest) or 2 '
             '(finest); default picks by terminal size')
    add('--step', action='store_true',
        help='step through frames one at a time (space/right next, left back, ] [ jump 10, q quit)')
    add('--fill', action='store_true',
        help='live mode: fill the whole terminal instead of the 16:9 video framing')
    add('--seed', type=int, default=3)
    return p


# --------------------------------------------------------------------------
# Helpers for scenes
# --------------------------------------------------------------------------
def scene_grid(width, height):
    """Pixel-centre coordinates: y up in [-1, 1], x in [-aspect, aspect]."""
    aspect = width / height
    xs = ((np.arange(width) + 0.5) / width * 2 - 1) * aspect
    ys = 1 - (np.arange(height) + 0.5) / height * 2
    X, Y = np.meshgrid(xs.astype(np.float32), ys.astype(np.float32))
    return X, Y


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def value_noise_2d(shape, scale, rng, octaves=4):
    """Tileable fractal noise in [-1, 1] via filtered random FFT."""
    h, w = shape
    ky = np.fft.fftfreq(h)[:, None] * h
    kx = np.fft.rfftfreq(w)[None, :] * w
    out = np.zeros(shape, np.float32)
    amp = 1.0
    for o in range(octaves):
        s = scale * 2 ** o
        f = np.fft.rfft2(rng.standard_normal(shape))
        n = np.fft.irfft2(f * np.exp(-(kx ** 2 + ky ** 2) / s ** 2), s=shape)
        out += amp * (n / (n.std() + 1e-9)).astype(np.float32)
        amp *= 0.5
    return out / (np.abs(out).max() + 1e-9)


def blur(img, sigma):
    """Gaussian blur (FFT, zero-padded). Works on (H, W) or (H, W, C)."""
    if sigma <= 0:
        return img
    two_d = img.ndim == 2
    if two_d:
        img = img[..., None]
    pad = int(3 * sigma) + 1
    h, w = img.shape[:2]
    H, W = h + 2 * pad, w + 2 * pad
    k2 = np.fft.fftfreq(H)[:, None] ** 2 + np.fft.rfftfreq(W)[None, :] ** 2
    tr = np.exp(-2.0 * (math.pi * sigma) ** 2 * k2)[..., None]
    padded = np.zeros((H, W, img.shape[2]), np.float32)
    padded[pad:pad + h, pad:pad + w] = img
    out = np.fft.irfft2(np.fft.rfft2(padded, axes=(0, 1)) * tr, s=(H, W), axes=(0, 1))
    out = out[pad:pad + h, pad:pad + w].astype(np.float32)
    return out[..., 0] if two_d else out


def starfield(width, height, rng, density=0.0025):
    """Sparse random stars: positions, base brightness, twinkle phase."""
    n = int(width * height * density)
    return (rng.integers(0, height, n), rng.integers(0, width, n),
            rng.uniform(0.3, 1.0, n) ** 2, rng.uniform(0, 2 * np.pi, n),
            rng.uniform(1.0, 4.0, n))


def draw_stars(img, stars, t, color=(0.85, 0.9, 1.0)):
    ys, xs, b, ph, sp = stars
    tw = b * (0.6 + 0.4 * np.sin(t * sp + ph))
    img[ys, xs] = np.maximum(img[ys, xs], tw[:, None] * np.asarray(color, np.float32))
    return img


# --------------------------------------------------------------------------
# Image -> characters
# --------------------------------------------------------------------------
# Line characters for edges, by the edge's direction on screen:
# 0 deg (horizontal), 45 deg (down-right), 90 deg (vertical), 135 deg (up-right).
EDGE_CHARS = "-\\|/"
LUM = np.array([0.299, 0.587, 0.114], np.float32)


def to_cells(img, rows, cols, edges=False):
    """Average the float image into one RGB value per character cell.

    With edges=True also returns, per cell, how strong and coherent the
    outline running through it is, and which line character (0-3) fits it.
    """
    h, w = img.shape[:2]
    sy, sx = h // rows, w // cols
    f = np.clip(np.asarray(img[:rows * sy, :cols * sx], np.float32), 0, 1)
    cells = f.reshape(rows, sy, cols, sx, 3).mean(axis=(1, 3))
    if not edges:
        return cells, None
    lum = f @ LUM
    gx = np.zeros_like(lum)
    gy = np.zeros_like(lum)
    gx[:, 1:-1] = (lum[:, 2:] - lum[:, :-2]) * 0.5 * sx   # change per cell width
    gy[1:-1, :] = (lum[2:, :] - lum[:-2, :]) * 0.5 * sx
    # structure tensor averaged over each cell: finds the dominant edge direction
    def cell_mean(a):
        return a.reshape(rows, sy, cols, sx).mean(axis=(1, 3))
    jxx, jyy, jxy = cell_mean(gx * gx), cell_mean(gy * gy), cell_mean(gx * gy)
    aniso = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2)
    strength = np.sqrt(aniso)
    coherence = aniso / (jxx + jyy + 1e-9)    # 1 = clean straight edge, 0 = dot/noise
    grad_angle = 0.5 * np.arctan2(2 * jxy, jxx - jyy)        # x right, rows down
    line_angle = (grad_angle + np.pi / 2) % np.pi
    kind = np.round(line_angle / (np.pi / 4)).astype(np.int64) % 4
    return cells, (strength * (coherence > 0.55), kind)


def cells_to_levels(cells, contrast, floor=0.0, saturation=1.3, edges=None, edge_thr=0.0):
    """Per cell: brightness level 0..1 (after black level and contrast), colour,
    and where an edge character should be used (mask, kind) or None."""
    lum = cells @ LUM
    lum = np.clip((lum - floor) / (1 - floor), 0, 1)
    level = lum ** contrast
    m = cells.max(axis=-1, keepdims=True)
    hue = (cells / np.maximum(m, 1e-4)) ** saturation
    col = hue * (0.55 + 0.45 * np.sqrt(m))
    use = kind = None
    if edges is not None and edge_thr > 0:
        strength, kind = edges
        use = (strength > edge_thr) & (lum > 0.07)
        col = np.where(use[..., None], np.clip(col * 1.25 + 0.08, 0, 1), col)
    return level, np.clip(col, 0, 1), use, kind


def levels_to_idx(level, n_ramp, use=None, kind=None):
    """Character index into ramp + EDGE_CHARS."""
    idx = np.clip(level * n_ramp, 0, n_ramp - 1).astype(np.int64)
    if use is not None:
        idx = np.where(use, n_ramp + kind, idx)
    return idx


def cells_to_chars(cells, ramp, contrast, floor=0.0, saturation=1.3, edges=None, edge_thr=0.0):
    """Pick a character index (into ramp + EDGE_CHARS) and a colour per cell."""
    level, col, use, kind = cells_to_levels(cells, contrast, floor, saturation, edges, edge_thr)
    return levels_to_idx(level, len(ramp), use, kind), col


def scene_chars(scene, a, ramp, t):
    """(idx, colour) for a scene at time t. A scene may provide its own
    chars(t, ramp) method (used by the showcase to blend scenes)."""
    if hasattr(scene, 'chars'):
        return scene.chars(t, ramp)
    cells, edges = to_cells(scene.render(t), a.rows, a.cols, edges=a.edges > 0)
    return cells_to_chars(cells, ramp, a.contrast, a.floor, a.saturation, edges, a.edges)


def frame_to_ansi(idx, col, ramp, mono, top=None, left=0):
    """One frame of text with 24-bit colour escapes (only on colour change).
    With top/left, each line is positioned at that offset in the terminal."""
    rows, cols = idx.shape
    q = (col * 255).astype(np.int32) // 12 * 12  # quantise: fewer escape codes
    lines = []
    for y in range(rows):
        parts = []
        last = None
        ry, rq = idx[y], q[y]
        for x in range(cols):
            ch = ramp[ry[x]]
            if not mono and ch != ' ':
                c = (rq[x, 0], rq[x, 1], rq[x, 2])
                if c != last:
                    parts.append(f"\x1b[38;2;{c[0]};{c[1]};{c[2]}m")
                    last = c
            parts.append(ch)
        lines.append(''.join(parts))
    if top is None:
        return '\x1b[H' + '\x1b[0m\n'.join(lines) + '\x1b[0m'
    # place every line explicitly (centres the picture, never wraps)
    return ''.join(f"\x1b[{top + y + 1};{left + 1}H{line}\x1b[0m" for y, line in enumerate(lines))


def enable_ansi_on_windows():
    if os.name == 'nt':
        os.system('')  # switches the Windows console into VT (ANSI) mode
        try:
            sys.stdout.reconfigure(encoding='utf-8')
        except Exception:
            pass


# --------------------------------------------------------------------------
# Video export
# --------------------------------------------------------------------------
def load_font(size):
    from PIL import ImageFont
    for name in ('consolab.ttf', 'consola.ttf', 'DejaVuSansMono-Bold.ttf', 'CascadiaMono.ttf',
                 'DejaVuSansMono.ttf', 'Menlo.ttc', 'cour.ttf', 'LiberationMono-Regular.ttf'):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def glyph_atlas(font, ramp):
    """Pre-render every character once as a (n, cell_h, cell_w) alpha mask."""
    from PIL import Image, ImageDraw
    ascent, descent = font.getmetrics()
    cw = max(1, round(font.getlength('M')))
    ch = ascent + descent
    atlas = np.zeros((len(ramp), ch, cw), np.float32)
    for i, c in enumerate(ramp):
        im = Image.new('L', (cw, ch), 0)
        ImageDraw.Draw(im).text((0, 0), c, fill=255, font=font)
        atlas[i] = np.asarray(im, np.float32) / 255.0
    return atlas


def compose_frame(idx, col, atlas, mono):
    rows, cols = idx.shape
    n, ch, cw = atlas.shape
    g = atlas[idx]                                   # rows, cols, ch, cw
    c = np.full((rows, cols, 3), 0.92, np.float32) if mono else col
    img = g[..., None] * c[:, :, None, None, :]      # rows, cols, ch, cw, 3
    img = img.transpose(0, 2, 1, 3, 4).reshape(rows * ch, cols * cw, 3)
    H, W = img.shape[:2]
    img = np.pad(img, ((0, H % 2), (0, W % 2), (0, 0)))  # even size for H.264
    return (img * 255 + 0.5).astype(np.uint8)


# --------------------------------------------------------------------------
# Main entry point
# --------------------------------------------------------------------------
def run(a, make_scene):
    """Size the canvas from the options, build the scene, then play or export.

    make_scene(a) is called after a.width / a.height (pixels) are set.
    """
    ramp = RAMPS.get(a.ramp, a.ramp)
    if len(ramp) < 2:
        sys.exit("--ramp needs at least 2 characters")

    chars = ramp + EDGE_CHARS
    atlas = None
    if a.out:
        atlas = glyph_atlas(load_font(a.font_size), chars)
        cell_h, cell_w = atlas.shape[1:]
        char_aspect = cell_w / cell_h
        a.cols = a.cols or 240
        a.rows = a.rows or max(10, round(a.cols * cell_w * 9 / 16 / cell_h))  # 16:9
    else:
        char_aspect = a.char_aspect
        term = shutil.get_terminal_size((120, 40))
        a.term_cols, a.term_rows = term.columns - 1, term.lines - 1  # never touch the last column
        if a.cols or a.rows or a.fill:
            a.cols = min(a.cols or a.term_cols, a.term_cols)
            a.rows = min(a.rows or a.term_rows, a.term_rows)
        else:
            # Same 16:9 framing as the exported video, as large as the terminal allows.
            a.cols = a.term_cols
            a.rows = round(a.cols * char_aspect * 9 / 16)
            if a.rows > a.term_rows:
                a.rows = a.term_rows
                a.cols = round(a.rows / (char_aspect * 9 / 16))
        a.cols, a.rows = max(a.cols, 20), max(a.rows, 8)
        a.top = max(0, (a.term_rows - a.rows) // 2)
        a.left = max(0, (a.term_cols - a.cols) // 2)

    # Each character covers sx x sy square pixels.
    if a.out:
        sx = 4                                   # exports: always full quality
    elif a.pixel_detail:
        sx = a.pixel_detail
    else:
        # Live: 2 pixels across each character normally, but in very big terminals
        # 1, so the scenes can still be drawn 24 times a second.
        sx = 2 if a.cols * a.rows * 2 * round(2 / char_aspect) <= 160_000 else 1
    sy = max(1, round(sx / char_aspect))
    a.width, a.height = a.cols * sx, a.rows * sy

    if not a.out and not a.once:
        if a.step:
            _step(a, make_scene, chars, ramp)
        else:
            _live(a, make_scene, chars, ramp)
        return

    scene = make_scene(a)

    def cells_at(t):
        return scene_chars(scene, a, ramp, t)

    if a.out:
        _export(a, cells_at, atlas)
    else:
        enable_ansi_on_windows()
        idx, col = cells_at(a.start)
        sys.stdout.write(frame_to_ansi(idx, col, chars, a.mono)[3:] + '\n')


# --------------------------------------------------------------------------
# Live playback
#
# Rendering a frame can take longer than one frame's worth of time in a big
# terminal, so frames are rendered ahead of time by several worker processes
# (one per spare CPU core) and shown on a steady schedule. Only the characters
# that changed are sent to the terminal, wrapped in "synchronized update"
# codes so terminals that support them show each frame all at once.
# --------------------------------------------------------------------------
_WORKER = {}


def _frame_cells(scene, a, ramp, t):
    idx, col = scene_chars(scene, a, ramp, t)
    q = ((col * 255).astype(np.int16) // 12 * 12).astype(np.uint8)  # fewer colour changes
    return idx.astype(np.uint8), q


class _ProgressWriter:
    """Stands in for stdout in a render process: whatever the scene prints while
    it is being prepared ("preparing koi...", ray-tracing progress) is sent to the
    main process for the loading screen."""
    def __init__(self, q, pid):
        self.q, self.pid, self.last = q, pid, 0.0

    def write(self, text):
        import re
        for part in re.split(r'[\r\n]', text):
            part = part.strip(' .')
            now = time.perf_counter()
            if part and (now - self.last > 0.15 or part.startswith('preparing')):
                self.q.put((self.pid, 'status', part))
                self.last = now
        return len(text)

    def flush(self):
        pass


def _worker_init(a, make_scene, ramp, q=None):
    import contextlib
    import io
    import signal
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl+C is handled by the main process
    pid = os.getpid()
    if q is not None:
        q.put((pid, 'status', 'starting up'))
    t0 = time.perf_counter()
    with contextlib.redirect_stdout(_ProgressWriter(q, pid) if q is not None else io.StringIO()):
        _WORKER['scene'] = make_scene(a)
    _WORKER['a'], _WORKER['ramp'] = a, ramp
    if q is not None:
        q.put((pid, 'ready', time.perf_counter() - t0))


def _loading_screen(q, warm, workers):
    """One line per render process: a spinner and what it is doing, then a tick
    when it is ready. Returns once every process has its tick."""
    out = sys.stdout
    spin = '|/-\\'
    slots = {}                                  # pid -> [status, seconds when ready]
    order = []
    t0 = time.perf_counter()
    height = workers + 3
    out.write('\x1b[?25l' + '\n' * height)
    frame = 0
    try:
        while True:
            while True:                         # take in every message waiting
                try:
                    pid, kind, value = q.get_nowait()
                except Exception:
                    break
                if pid not in slots:
                    slots[pid] = ['starting up', None]
                    order.append(pid)
                if kind == 'status':
                    slots[pid][0] = value
                else:
                    slots[pid][1] = value
            ready = sum(1 for p in order if slots[p][1] is not None)
            done = ready == workers and all(f.done() for f in warm)
            lines = [f" Preparing {workers} render processes"]
            for i in range(workers):
                if i < len(order) and slots[order[i]][1] is not None:
                    lines.append(f"   \x1b[32m\u2713\x1b[0m process {i + 1}   ready in {slots[order[i]][1]:.1f}s")
                elif i < len(order):
                    status = slots[order[i]][0][:60]
                    lines.append(f"   {spin[(frame + i) % 4]} process {i + 1}   {status}")
                else:
                    lines.append(f"   {spin[(frame + i) % 4]} process {i + 1}   waiting to start")
            el = time.perf_counter() - t0
            lines.append("")
            lines.append(f" {ready}/{workers} ready   {el:.0f}s" + ("   - all ready, starting!" if done else ""))
            out.write(f"\x1b[{height}F" + ''.join(f"\x1b[2K{line}\n" for line in lines))
            out.flush()
            if done:
                time.sleep(0.8)                 # a moment to see all the ticks
                return
            time.sleep(0.1)
            frame += 1
    finally:
        out.write('\x1b[?25h')
        out.flush()


def _worker_frame(t):
    s = time.perf_counter()
    idx, q = _frame_cells(_WORKER['scene'], _WORKER['a'], _WORKER['ramp'], t)
    return idx, q, time.perf_counter() - s


class _Ready:
    def __init__(self, value):
        self.value = value

    def result(self):
        return self.value


class _InlineExecutor:
    """Same interface as the process pool, rendering in this process."""
    def __init__(self, a, make_scene, ramp):
        self.scene, self.a, self.ramp = make_scene(a), a, ramp

    def submit(self, fn, t):
        s = time.perf_counter()
        idx, q = _frame_cells(self.scene, self.a, self.ramp, t)
        return _Ready((idx, q, time.perf_counter() - s))

    def shutdown(self, **kw):
        pass


class TermWriter:
    """Turns frames into terminal output, sending only what changed."""
    def __init__(self, chars, mono, top, left):
        self.chars, self.mono, self.top, self.left = chars, mono, top, left
        self.prev = None

    def frame(self, idx, q):
        if self.prev is None:
            changed = np.ones(idx.shape, bool)
        else:
            changed = (idx != self.prev[0]) | (q != self.prev[1]).any(axis=-1)
        self.prev = (idx, q)
        chars, mono, top, left = self.chars, self.mono, self.top, self.left
        parts = ['\x1b[?2026h']                     # begin synchronized update
        idx_l = idx.tolist()
        q_l = q.tolist()
        for y in np.flatnonzero(changed.any(axis=1)).tolist():
            row_i, row_q = idx_l[y], q_l[y]
            last_x, last_c = -2, None
            for x in np.flatnonzero(changed[y]).tolist():
                if x != last_x + 1:
                    parts.append(f"\x1b[{top + y + 1};{left + x + 1}H")
                ch = chars[row_i[x]]
                if not mono and ch != ' ':
                    c = row_q[x]
                    if c != last_c:
                        parts.append("\x1b[38;2;%d;%d;%dm" % (c[0], c[1], c[2]))
                        last_c = c
                parts.append(ch)
                last_x = x
        parts.append('\x1b[?2026l')                  # end synchronized update
        return ''.join(parts)


def _live(a, make_scene, chars, ramp):
    from collections import deque
    workers = a.workers if a.workers > 0 else max(1, min(6, (os.cpu_count() or 2) - 1))
    if workers > 1:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor
        enable_ansi_on_windows()
        manager = multiprocessing.Manager()
        progress = manager.Queue()
        ex = ProcessPoolExecutor(workers, initializer=_worker_init,
                                 initargs=(a, make_scene, ramp, progress))
        warm = [ex.submit(_worker_frame, a.start) for _ in range(workers)]
        try:
            _loading_screen(progress, warm, workers)
        except KeyboardInterrupt:
            ex.shutdown(wait=False, cancel_futures=True)
            print("\nCancelled.")
            return
        # every worker has built its scene; the slowest warm-up frame seeds the estimate
        warm_time = max(f.result()[2] for f in warm)
    else:
        ex = _InlineExecutor(a, make_scene, ramp)
        warm_time = ex.submit(None, a.start).result()[2]

    enable_ansi_on_windows()
    out = sys.stdout
    out.write('\x1b[?1049h\x1b[?25l\x1b[2J\x1b[0m')  # alternate screen, hide cursor
    writer = TermWriter(chars, a.mono, a.top, a.left)
    dt = 1.0 / a.fps
    render_time = warm_time                           # per-frame render time, refined below
    pending = deque()
    t0 = time.perf_counter()
    last_sched = t0
    n, late, stats = 0, 0, []
    try:
        while not (a.duration and time.perf_counter() - t0 > a.duration):
            # Keep every worker busy with an upcoming frame, each stamped with
            # the moment it should appear, so motion stays in real time.
            # Frames are spaced by the target frame time or by what the workers
            # can actually sustain (render time / workers), whichever is longer,
            # so a slow machine gets evenly spaced frames instead of bursts.
            def refill():
                nonlocal last_sched
                while len(pending) < workers:
                    now = time.perf_counter()
                    interval = max(dt, render_time * 1.1 / workers)
                    show = max(last_sched + interval, now + render_time * 1.3 + 0.005)
                    last_sched = show
                    pending.append((show, now, ex.submit(_worker_frame, a.start + show - t0)))
            refill()
            show, submitted, fut = pending.popleft()
            idx, q, took = fut.result()
            ready = time.perf_counter()
            render_time = 0.85 * render_time + 0.15 * took
            refill()                     # give the free worker its next frame straight away
            if ready < show:
                time.sleep(show - ready)
            elif ready - show > dt:
                late += 1
            out.write(writer.frame(idx, q))
            out.flush()
            n += 1
            if a.stats:
                stats.append((time.perf_counter() - t0, took))
    except KeyboardInterrupt:
        pass
    finally:
        out.write('\x1b[0m\x1b[?25h\x1b[?1049l')
        out.flush()
        ex.shutdown(wait=False, cancel_futures=True)
        el = time.perf_counter() - t0
        print(f"{n} frames in {el:.1f}s ({n / max(el, 1e-6):.1f} fps, {workers} render "
              f"process{'es' if workers > 1 else ''}), drawn at {a.cols}x{a.rows} characters "
              f"(exported videos are 240x72), {a.width // a.cols} pixel(s) per character.")
        if n and late > n * 0.1:
            print(f"Rendering couldn't keep up with --fps {a.fps} at this size; try a lower --fps "
                  "or a smaller terminal for perfectly even motion.")
        if a.cols < 200:
            print("For the same detail as the videos, make the terminal bigger "
                  "(maximise it) and zoom the font out with Ctrl + minus, then run again.")
        if a.stats:
            import json
            json.dump(dict(cols=a.cols, rows=a.rows, fps=a.fps, workers=workers, frames=stats),
                      open(a.stats, 'w'))


def _export(a, cells_at, atlas):
    ext = os.path.splitext(a.out)[1].lower()
    if ext == '.png':
        from PIL import Image
        idx, col = cells_at(a.start)
        Image.fromarray(compose_frame(idx, col, atlas, a.mono)).save(a.out)
        print(f"Saved {a.out}")
        return

    print(f"Exporting {a.frames} frames, {a.cols}x{a.rows} characters...")
    t0 = time.time()

    def frames():
        for i in range(a.frames):
            idx, col = cells_at(a.start + i / a.fps)
            yield compose_frame(idx, col, atlas, a.mono)
            el = time.time() - t0
            print(f"\r  frame {i + 1}/{a.frames}  ({el:5.1f}s)", end='', flush=True)

    if ext == '.gif':
        from PIL import Image
        imgs = [Image.fromarray(f) for f in frames()]
        imgs[0].save(a.out, save_all=True, append_images=imgs[1:],
                     duration=int(1000 / a.fps), loop=0)
    else:
        import imageio.v2 as imageio
        w = imageio.get_writer(a.out, fps=a.fps, quality=9, macro_block_size=1)
        for f in frames():
            w.append_data(f)
        w.close()
    print(f"\nSaved {a.out}")


# --------------------------------------------------------------------------
# Stepping through frames by hand
# --------------------------------------------------------------------------
def _read_key():
    """Wait for one key press: returns ' ', 'right', 'left', ']', '[', 'q', ..."""
    if os.name == 'nt':
        import msvcrt
        ch = msvcrt.getwch()
        if ch in ('\x00', '\xe0'):                     # arrow keys come as two codes
            return {'M': 'right', 'K': 'left', 'H': 'up', 'P': 'down'}.get(msvcrt.getwch(), '')
        return 'q' if ch in ('\x1b', '\x03') else ch
    import termios
    import tty
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        ch = sys.stdin.read(1)
        if ch == '\x1b':
            seq = sys.stdin.read(2)
            return {'[C': 'right', '[D': 'left', '[A': 'up', '[B': 'down'}.get(seq, 'q')
        return 'q' if ch == '\x03' else ch
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def _step(a, make_scene, chars, ramp):
    """Show one frame at a time; keys move through the animation. The status line
    shows the frame number and time (frame = time x fps, matching exported video)."""
    print("Preparing...", flush=True)
    scene = make_scene(a)
    enable_ansi_on_windows()
    out = sys.stdout
    out.write('\x1b[?1049h\x1b[?25l\x1b[2J')
    frame = int(round(a.start * a.fps))
    status_row = a.term_rows + 1
    try:
        while True:
            t = frame / a.fps
            idx, col = scene_chars(scene, a, ramp, t)
            out.write(frame_to_ansi(idx, col, chars, a.mono, a.top, a.left))
            out.write(f"\x1b[{status_row};1H\x1b[0m\x1b[2K"
                      f" frame {frame}   time {t:.3f}s   "
                      "[space/right] next  [left] back  []] +10  [[] -10  [q] quit")
            out.flush()
            key = _read_key()
            if key in ('q', 'Q'):
                break
            step = {' ': 1, 'right': 1, 'd': 1, 'left': -1, 'a': -1, '\x08': -1,
                    ']': 10, '[': -10, 'up': 10, 'down': -10}.get(key, 0)
            frame = max(0, frame + step)
    except KeyboardInterrupt:
        pass
    finally:
        out.write('\x1b[0m\x1b[?25h\x1b[?1049l')
        out.flush()
        print(f"Stopped at frame {frame} ({frame / a.fps:.3f}s).")
