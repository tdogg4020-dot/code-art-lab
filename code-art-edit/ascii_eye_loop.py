"""ASCII Eye Loop: a seamless 24 second animation made of characters.

A detailed eye made of numbers and symbols looks around and blinks. The camera
dives into the pupil, the eye shatters like glass, and the camera flies on
through it into a 3D city at night: separate, detailed towers, a skyline of
pixel spires, street lamps, people walking on the pavements, lightning in the
distance and numbers falling everywhere. Then the eye re-forms and it loops.

Play it:           python ascii_eye_loop.py
Save a video:      python ascii_eye_loop.py --export ascii_eye_loop.mp4
"""

from __future__ import annotations

import argparse
import os
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FONT_PATH = os.path.join(HERE, "fonts", "DejaVuSansMono-Bold.ttf")

LOOP = 24.0          # seconds; everything is periodic in this length

# Colours (BGR, 0..1): mostly white, with only a hint of violet
BG = np.array([0.020, 0.016, 0.024], np.float32)
DIM = np.array([0.58, 0.55, 0.62], np.float32)
BRIGHT = np.array([1.00, 1.00, 1.00], np.float32)
GLOW = np.array([0.80, 0.68, 0.86], np.float32)
HUD_PALE = (240, 240, 245)


# ==========================================================================
# Small helpers
# ==========================================================================

def clamp01(x):
    return np.clip(x, 0.0, 1.0)


def smooth(e0, e1, x):
    """Smoothstep from e0 to e1."""
    t = clamp01((x - e0) / (e1 - e0))
    return t * t * (3 - 2 * t)


def fbm(rng, h, w, scales=(48, 16, 5), weights=(0.6, 0.3, 0.1)):
    out = np.zeros((h, w), np.float32)
    for s, wt in zip(scales, weights):
        small = rng.random((max(2, h // s), max(2, w // s))).astype(np.float32)
        out += wt * cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    return out


# ==========================================================================
# Glyphs
# ==========================================================================

CHARSET = " .,:;'-~=+|/\\!?*%&10$8WM@#"


class Atlas:
    """Characters rendered once at a given cell size, sorted by ink."""

    def __init__(self, cw, ch, levels=12, per_level=4):
        self.cw, self.ch = cw, ch
        tiles = self._render(cw, ch)
        cov = tiles.mean(axis=(1, 2))
        cov_n = (cov - cov.min()) / max(1e-6, cov.max() - cov.min())
        self.tiles = tiles
        self.levels = levels
        self.table = np.zeros((levels, per_level), np.int32)
        for lv in range(levels):
            self.table[lv] = np.argsort(np.abs(cov_n - lv / (levels - 1)))[:per_level]
        self.table[0] = int(np.argmin(cov))
        self.rain = np.array([CHARSET.index(c) for c in "10$8WM@#%&?=+"], np.int32)

    @staticmethod
    def _render(cw, ch):
        tiles = []
        try:
            from PIL import Image, ImageDraw, ImageFont
            font = None
            for p in (FONT_PATH, "DejaVuSansMono-Bold.ttf", "consolab.ttf",
                      "/System/Library/Fonts/Menlo.ttc"):
                try:
                    font = ImageFont.truetype(p, size=max(6, int(ch * 1.0)))
                    break
                except OSError:
                    continue
            if font is None:
                raise ImportError
            for c in CHARSET:
                im = Image.new("L", (cw * 3, ch * 3), 0)
                d = ImageDraw.Draw(im)
                b = d.textbbox((0, 0), c, font=font)
                d.text((cw * 1.5 - (b[2] - b[0]) / 2 - b[0], ch * 1.5 - (b[3] - b[1]) / 2 - b[1]),
                       c, font=font, fill=255)
                tiles.append(np.asarray(im, np.float32)[ch:2 * ch, cw:2 * cw] / 255.0)
        except ImportError:
            for c in CHARSET:
                t = np.zeros((ch, cw), np.uint8)
                cv2.putText(t, c, (0, ch - 2), cv2.FONT_HERSHEY_PLAIN, ch / 13.0, 255, 1, cv2.LINE_AA)
                tiles.append(t / 255.0)
        return np.stack(tiles).astype(np.float32)


class Printer:
    """Turns a brightness image into characters."""

    SIZES = [(6, 10), (7, 12), (8, 14), (10, 17), (12, 20), (14, 24), (17, 29),
             (21, 35), (26, 43), (32, 53), (40, 66)]

    def __init__(self, w, h, seed=3):
        self.w, self.h = w, h
        self.rng = np.random.default_rng(seed)
        self.atlases = {}
        self.picks = {}

    def atlas(self, size):
        if size not in self.atlases:
            self.atlases[size] = Atlas(*size)
        return self.atlases[size]

    def size_for(self, scale):
        want = self.SIZES[0][0] * scale
        return min(self.SIZES, key=lambda s: abs(s[0] - want))

    def print(self, lum, scale=1.0, shimmer=0.05, gamma=1.0, under=0.0):
        """lum: brightness image (any size) 0..1. Returns BGR float image.
        under: how much of the real picture shows faintly beneath the letters."""
        cw, ch = self.size_for(scale)
        at = self.atlas((cw, ch))
        gw, gh = -(-self.w // cw), -(-self.h // ch)
        cells = clamp01(cv2.resize(lum, (gw, gh), interpolation=cv2.INTER_AREA)) ** gamma
        level = np.clip((cells * (at.levels - 1)).round().astype(np.int32), 0, at.levels - 1)

        key = (cw, ch)
        pick = self.picks.get(key)
        if pick is None or pick.shape != (gh, gw):
            pick = self.rng.integers(0, at.table.shape[1], (gh, gw))
            self.picks[key] = pick
        flip = self.rng.random((gh, gw)) < shimmer
        pick[flip] = self.rng.integers(0, at.table.shape[1], int(flip.sum()))
        glyph = at.table[level, pick]

        ink = at.tiles[glyph].transpose(0, 2, 1, 3).reshape(gh * ch, gw * cw)[:self.h, :self.w]
        c = cv2.resize(cells, (gw * cw, gh * ch), interpolation=cv2.INTER_NEAREST)[:self.h, :self.w]
        col = DIM[None, None] * (1 - c[..., None]) + BRIGHT[None, None] * c[..., None]
        out = col * (ink * (0.45 + 0.95 * c))[..., None]
        if under > 0:
            base = cv2.resize(lum, (self.w, self.h), interpolation=cv2.INTER_LINEAR)
            out += (base * under)[..., None] * BRIGHT
        return out


# ==========================================================================
# The eye: a realistic grey-scale eye, later printed in characters
# ==========================================================================

class Eye:
    def __init__(self, w, h, seed=7, rx_frac=0.47, cy_frac=0.46):
        self.w, self.h = w, h
        r = np.random.default_rng(seed)
        self.rng = r
        self.cx, self.cy = w * 0.5, h * cy_frac
        self.rx = w * rx_frac
        self.ry = self.rx * 0.50
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        self.xx, self.yy = xx, yy
        self.nx = (xx - self.cx) / self.rx
        self.open_upper, self.lower = self.lids(1.0)
        self.skin = self._make_skin(r)
        self.lid_skin = self._make_lid_skin(r)
        self.sclera = self._make_sclera(r)
        self.R = int(self.ry * 0.98)
        self.iris, self.iris_a = self._make_iris(r, self.R)
        k = self.w / 360
        self.upper_lashes = [(-0.97 + 1.94 * (i + r.random() * 0.6) / 110, r.uniform(0.7, 1.15),
                              r.normal(0, 0.12)) for i in range(110)]
        self.lower_lashes = [(-0.85 + 1.7 * (i + r.random() * 0.6) / 50, r.uniform(0.6, 1.1),
                              r.normal(0, 0.15)) for i in range(50)]
        self.k = k

    def lids(self, open_):
        nx = np.clip((np.arange(self.w, dtype=np.float32) - self.cx) / self.rx, -1, 1)
        sk = nx + 0.16 * (1 - nx * nx)                   # fuller toward the inner corner
        upper = self.cy - self.ry * 1.05 * clamp01(1 - sk * sk) ** 0.80
        lower = self.cy + self.ry * 0.78 * clamp01(1 - nx * nx) ** 0.92
        closed = lower - self.ry * 0.10
        return upper * open_ + closed * (1 - open_), lower

    # ---------------------------------------------------------- textures
    def _make_skin(self, r):
        h, w = self.h, self.w
        U, L = self.open_upper[None, :], self.lower[None, :]
        n = fbm(r, h, w, (40, 14, 5, 2), (0.45, 0.25, 0.18, 0.12))
        wr_up = 0.5 + 0.5 * np.sin((self.yy - U) * 0.75 + n * 10)
        wr_lo = 0.5 + 0.5 * np.sin((self.yy - L) * 0.9 + n * 12)
        above = self.yy < self.cy
        wr = np.where(above, wr_up, wr_lo)
        skin = 0.40 + 0.18 * n + 0.08 * wr
        d = np.sqrt(self.nx ** 2 + ((self.yy - self.cy) / (self.ry * 2.4)) ** 2)
        skin *= np.clip(0.45 + 0.85 * (d - 0.5), 0.35, 1.15)            # shadowed socket
        for ref, off, depth, width in ((U, -0.42, 0.65, 2.2), (U, -0.78, 0.35, 2.5),
                                       (L, 0.30, 0.45, 1.8), (L, 0.55, 0.30, 2.0),
                                       (L, 0.85, 0.20, 2.5)):
            band = np.exp(-((self.yy - (ref + off * self.ry)) / width) ** 2)
            skin *= 1 - depth * band * clamp01(1.05 - np.abs(self.nx))
        brow = smooth(self.cy - self.ry * 3.2, self.cy - self.ry * 2.0, self.yy)
        skin *= 0.35 + 0.65 * brow
        pores = (r.random((h, w)) < 0.02) * r.uniform(0.6, 0.9, (h, w))
        skin *= 1 - pores * 0.25
        return clamp01(skin).astype(np.float32)

    def _make_lid_skin(self, r):
        h, w = self.h, self.w
        n = fbm(r, h, w, (30, 10, 3), (0.5, 0.3, 0.2))
        wr = 0.5 + 0.5 * np.sin(self.yy * 0.8 + n * 9)
        return clamp01(0.45 + 0.28 * n + 0.08 * wr).astype(np.float32)

    def _make_sclera(self, r):
        h, w = self.h, self.w
        n = fbm(r, h, w, (60, 20, 6), (0.6, 0.3, 0.1))
        ny = (self.yy - self.cy) / self.ry
        sphere = clamp01(1 - self.nx ** 2 * 0.8 - ny ** 2 * 0.25) ** 0.7
        sc = (0.45 + 0.50 * sphere) * (0.9 + 0.18 * n)
        veins = np.zeros((h, w), np.float32)
        k = w / 360
        for side in (-1, 1):
            for _ in range(22):
                y0 = self.cy + r.normal(0, self.ry * 0.3)
                x0 = self.cx + side * self.rx * r.uniform(0.82, 1.0)
                hd = np.arctan2(self.cy - y0, -side * self.rx) + r.normal(0, 0.45)
                self._branch(r, veins, x0, y0, hd, r.uniform(25, 90) * k, r.uniform(0.9, 1.6) * k, 0)
        for _ in range(60):
            self._branch(r, veins, self.cx + r.uniform(-1, 1) * self.rx,
                         self.cy + r.uniform(-0.7, 0.7) * self.ry, r.uniform(0, 6.28),
                         r.uniform(6, 22) * k, 0.7 * k, 2)
        sc *= 1 - clamp01(veins) * 0.55
        car = np.exp(-(((self.xx - (self.cx - self.rx * 0.94)) / (self.rx * 0.08)) ** 2 +
                       ((self.yy - (self.cy + self.ry * 0.10)) / (self.ry * 0.25)) ** 2))
        sc = sc * (1 - car) + (0.55 + 0.2 * n) * car
        return clamp01(sc).astype(np.float32)

    @staticmethod
    def _branch(r, img, x, y, heading, length, width, depth):
        step = 1.5
        for _ in range(int(length / step)):
            heading += r.normal(0, 0.3)
            nx, ny = x + np.cos(heading) * step, y + np.sin(heading) * step
            cv2.line(img, (int(x * 4), int(y * 4)), (int(nx * 4), int(ny * 4)),
                     float(min(1.0, 0.4 + width * 0.4)), max(1, int(round(width))),
                     cv2.LINE_AA, shift=2)
            x, y = nx, ny
            width = max(0.5, width * 0.985)
            if depth < 3 and r.random() < 0.07:
                Eye._branch(r, img, x, y, heading + r.choice([-1, 1]) * r.uniform(0.5, 1.1),
                            length * r.uniform(0.25, 0.5), width * 0.65, depth + 1)

    @staticmethod
    def _make_iris(r, R):
        """Iris built in polar space (angle x radius), then wrapped into a disc."""
        T = 1080
        size = 2 * R + 1
        rad = np.linspace(0, 1, R, dtype=np.float32)[None, :]
        ang_i = np.arange(T)[:, None]

        def ring_noise(n):
            return cv2.resize(r.random((1, n)).astype(np.float32), (T, 1),
                              interpolation=cv2.INTER_CUBIC)[0][:, None]

        def fibres(freq, wiggle):
            base = ring_noise(freq)[:, 0]
            warp = (np.sin(rad * r.uniform(5, 11) + r.uniform(0, 6.3)) * wiggle +
                    rad * r.uniform(-25, 25))
            return base[(ang_i + warp.astype(np.int32)) % T]

        f = 0.4 * fibres(160, 8) + 0.35 * fibres(380, 5) + 0.25 * fibres(800, 3)
        f = (f - f.min()) / (f.max() - f.min())
        crypts = np.zeros((T, R), np.float32)
        for _ in range(110):
            ca, cr = r.integers(0, T), r.uniform(0.40, 0.85) * R
            cv2.ellipse(crypts, (int(cr), int(ca)), (max(1, int(r.uniform(1, 4) * R / 100)),
                                                     int(r.uniform(5, 18))), 0, 0, 360, 1.0, -1)
        crypts = cv2.GaussianBlur(crypts, (0, 0), 2.0)
        coll_r = 0.50 + 0.05 * ring_noise(36)
        coll = np.exp(-((rad - coll_r) / 0.03) ** 2)
        pup_r = 0.36 + 0.012 * ring_noise(50)
        pupil = clamp01((pup_r - rad) / 0.012)
        ruff = np.exp(-((rad - pup_r - 0.02) / 0.018) ** 2)
        limbal = clamp01((rad - 0.84) / 0.16) ** 1.2

        val = 0.30 + 0.55 * f + 0.25 * coll - 0.45 * crypts
        val *= 0.85 + 0.25 * (1 - rad)
        val *= 1 - 0.88 * limbal
        val *= 1 - 0.6 * ruff
        val = val * (1 - pupil) + 0.02 * pupil
        polar = clamp01(val).astype(np.float32)

        c = R
        yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
        dx, dy = xx - c, yy - c
        dist = np.sqrt(dx * dx + dy * dy)
        mr = np.clip(dist / R * (R - 1), 0, R - 1).astype(np.float32)
        mt = ((np.arctan2(dy, dx) % (2 * np.pi)) / (2 * np.pi) * T).astype(np.float32)
        disc = cv2.remap(polar, mr, mt, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        alpha = clamp01((R - dist) / 1.2).astype(np.float32)
        return disc, alpha

    # ---------------------------------------------------------- per frame
    def draw(self, gaze, open_):
        w, h = self.w, self.h
        upper, lower = self.lids(open_)
        U, L = upper[None, :], lower[None, :]
        m = clamp01(np.minimum(self.yy - U, L - self.yy) / 1.2) * (np.abs(self.nx) < 1)

        eye = self.sclera.copy()
        R = self.R
        gx = self.cx + gaze[0] * self.rx * 0.42
        gy = self.cy + gaze[1] * self.ry * 0.32
        squash = 1 - 0.25 * min(1.0, abs(gaze[0]))
        S = 2 * R + 1
        sw = max(4, int(S * squash))
        iris = cv2.resize(self.iris, (sw, S), interpolation=cv2.INTER_LINEAR)
        ia = cv2.resize(self.iris_a, (sw, S), interpolation=cv2.INTER_LINEAR)
        x0, y0 = int(gx - sw / 2), int(gy - S / 2)
        xa, ya, xb, yb = max(0, x0), max(0, y0), min(w, x0 + sw), min(h, y0 + S)
        if xb > xa and yb > ya:
            a = ia[ya - y0:yb - y0, xa - x0:xb - x0]
            eye[ya:yb, xa:xb] = eye[ya:yb, xa:xb] * (1 - a) + iris[ya - y0:yb - y0, xa - x0:xb - x0] * a
            # Corneal reflections: a soft window and a pinpoint
            spec = np.zeros((yb - ya, xb - xa), np.float32)
            hx, hy = int(gx - R * 0.30 * squash) - xa, int(gy - R * 0.34) - ya
            cv2.ellipse(spec, (hx, hy), (max(1, int(R * 0.15)), max(1, int(R * 0.10))), -20, 0, 360, 1.0, -1)
            cv2.circle(spec, (int(gx + R * 0.24 * squash) - xa, int(gy + R * 0.22) - ya),
                       max(1, int(R * 0.045)), 0.9, -1)
            spec = cv2.GaussianBlur(spec, (0, 0), 1.2)
            eye[ya:yb, xa:xb] = np.maximum(eye[ya:yb, xa:xb], spec * a)

        eye *= 0.30 + 0.70 * clamp01((self.yy - U) / (self.ry * 0.40)) ** 0.6    # lid shadow
        eye += np.exp(-((L - self.yy) / 1.6) ** 2) * (np.abs(self.nx) < 0.9) * 0.35   # wet line
        img = self.skin * (1 - m) + eye * m

        if open_ < 0.999:                       # the lid sliding down over the eye
            OU = self.open_upper[None, :]
            cover = clamp01(np.minimum(self.yy - OU, U - self.yy) / 1.2) * (np.abs(self.nx) < 1)
            shade = 0.7 + 0.3 * clamp01((self.yy - OU) / (self.ry * 0.9))
            img = img * (1 - cover) + self.lid_skin * shade * cover

        for line, th, keep in ((upper, 1.6, 0.05), (lower, 1.0, 0.25)):
            band = np.exp(-((self.yy - line[None, :]) / th) ** 2) * (np.abs(self.nx) < 1.0)
            img *= 1 - band * (1 - keep)
        img = img.astype(np.float32)

        # Lashes: many thin curved hairs
        k = self.k
        for u, ln, jit in self.upper_lashes:
            x = self.cx + u * self.rx
            y = float(upper[int(np.clip(x, 0, w - 1))])
            Lh = self.ry * 0.34 * ln * (1 - 0.55 * u * u)
            a0 = -np.pi / 2 + u * 0.9 + jit
            bend = 0.5 * np.sign(u + 1e-3) + jit
            pts = [(x, y)]
            for s in (0.35, 0.7, 1.0):
                a = a0 + bend * s * s
                px, py = pts[-1]
                pts.append((px + np.cos(a) * Lh * 0.34, py + np.sin(a) * Lh * 0.34))
            cv2.polylines(img, [np.round(np.array(pts) * 4).astype(np.int32)], False, 0.03,
                          max(1, int(k)), cv2.LINE_AA, shift=2)
        for u, ln, jit in self.lower_lashes:
            x = self.cx + u * self.rx
            y = float(lower[int(np.clip(x, 0, w - 1))])
            Lh = self.ry * 0.12 * ln * (1 - 0.5 * u * u)
            a = np.pi / 2 + u * 0.8 + jit
            cv2.line(img, (int(x * 4), int(y * 4)), (int((x + np.cos(a) * Lh) * 4), int((y + np.sin(a) * Lh) * 4)),
                     0.12, 1, cv2.LINE_AA, shift=2)
        return clamp01(img), (gx, gy)


# ==========================================================================
# Lightning (distant, behind the skyline)
# ==========================================================================

class Lightning:
    STRIKES = (11.2, 13.9, 16.6, 18.8)

    def __init__(self, w, h, sky_bottom):
        self.w, self.h = w, h
        self.bolts = []
        for i, ts in enumerate(self.STRIKES):
            r = np.random.default_rng(100 + i)
            x = r.uniform(0.15, 0.85) * w
            y = 0.0
            pts = [(x, y)]
            while y < sky_bottom:
                y += r.uniform(0.02, 0.05) * h
                x += r.normal(0, 0.035) * w
                pts.append((x, min(y, sky_bottom)))
            branches = []
            for _ in range(3):
                j = int(r.integers(1, max(2, len(pts) - 2)))
                bx, by = pts[j]
                br = [(bx, by)]
                for _ in range(int(r.integers(3, 7))):
                    bx += r.normal(0, 0.03) * w + r.choice([-1, 1]) * 0.02 * w
                    by += r.uniform(0.015, 0.04) * h
                    br.append((bx, min(by, sky_bottom)))
                branches.append(br)
            self.bolts.append((ts, np.array(pts), [np.array(b) for b in branches]))

    def flash(self, t):
        v = 0.0
        for ts, _, _ in self.bolts:
            dt = t - ts
            if 0 <= dt < 0.7:
                v = max(v, np.exp(-dt * 14), 0.75 * np.exp(-(dt - 0.18) * 9) * (dt > 0.18))
        return float(v)

    def draw(self, img, t):
        for ts, pts, branches in self.bolts:
            dt = t - ts
            if 0 <= dt < 0.4 and (dt < 0.08 or dt > 0.17):
                a = 1.0 if dt < 0.25 else 0.6
                cv2.polylines(img, [np.round(pts).astype(np.int32)], False, a, 2, cv2.LINE_AA)
                for b in branches:
                    cv2.polylines(img, [np.round(b).astype(np.int32)], False, a * 0.7, 1, cv2.LINE_AA)


# ==========================================================================
# The city: separate detailed towers, a skyline of spires, lamps and people
# ==========================================================================

class City:
    ROAD = 5.5           # half width of the road
    WALK = 5.0           # pavement width
    NEAR = 0.5
    FAR = 340.0
    CAM_Y = 2.6          # eye height, so the towers loom
    PX = 5               # texture pixels per metre

    def __init__(self, w, h, seed=21, length=1100.0):
        self.w, self.h = w, h
        r = np.random.default_rng(seed)
        self.f = w * 0.62
        self.cx, self.hy = w * 0.5, h * 0.52
        self.length = length

        # Towers, well spaced so each one reads on its own
        self.towers = []
        for side in (-1, 1):
            z = -30.0
            while z < length:
                z0 = z + r.uniform(6, 22)
                L = r.uniform(10, 22)
                setback = r.uniform(0, 9)
                D = r.uniform(10, 22)
                H = r.uniform(35, 140) if r.random() > 0.2 else r.uniform(15, 30)
                n = 1 + (H > 60) + (H > 100 and r.random() < 0.7)
                tiers, base = [], 0.0
                for i in range(n):
                    inset = i * r.uniform(1.5, 3.5)
                    top = H * (i + 1) / n if i < n - 1 else H
                    x_in = side * (self.ROAD + self.WALK + setback + inset)
                    x_out = side * (self.ROAD + self.WALK + setback + D - inset * 0.5)
                    tiers.append((x_in, x_out, z0 + inset, z0 + L - inset, base, top))
                    base = top
                spire = r.uniform(10, 35) if r.random() < 0.5 else 0.0
                self.towers.append(dict(side=side, z0=z0, z1=z0 + L, tiers=tiers, spire=spire,
                                        style=int(r.integers(0, 3)), seed=int(r.integers(1 << 30))))
                z = z0 + L
        self.towers.sort(key=lambda b: -b["z0"])
        self.tex = {}

        # Sky and ground
        yy = np.linspace(0, 1, h, dtype=np.float32)[:, None]
        hyn = self.hy / h
        sky = 0.03 + 0.15 * np.exp(-((hyn - yy) / 0.14) ** 2)
        ground = 0.05 + 0.14 * np.exp(-((yy - hyn) / 0.06) ** 2)
        self.base = np.repeat(np.where(yy < hyn, sky, ground), w, axis=1).astype(np.float32)
        self.sky_grad = np.repeat(np.where(yy < hyn, 1 - 0.5 * (hyn - yy) / hyn, 0), w, axis=1).astype(np.float32)
        gy, gx = np.mgrid[0:h, 0:w].astype(np.float32)
        self.vanish = np.exp(-(((gx - self.cx) / (w * 0.09)) ** 2 + ((gy - self.hy) / (h * 0.035)) ** 2))

        # Distant skyline of thin, pixelated spires (painted once, slides with the camera)
        sw = int(w * 1.6)
        sky_line = np.zeros((h, sw), np.float32)
        for _ in range(90):
            cxs = r.uniform(0, sw)
            tw = r.uniform(3, 14) * w / 360
            th = r.uniform(0.04, 0.30) * h * (1.4 if r.random() < 0.12 else 1.0)
            x0, x1 = int(cxs - tw / 2), int(cxs + tw / 2)
            y1, y0 = int(self.hy), int(self.hy - th)
            v = r.uniform(0.10, 0.20)
            sky_line[max(0, y0):y1, max(0, x0):min(sw, x1)] = np.maximum(
                sky_line[max(0, y0):y1, max(0, x0):min(sw, x1)], v)
            if r.random() < 0.4:              # antenna
                cv2.line(sky_line, (int(cxs), y0), (int(cxs), int(y0 - r.uniform(0.02, 0.08) * h)), v, 1)
            for _ in range(int(th * tw / 25)):  # lit pixels
                px, py = int(r.uniform(x0, x1)), int(r.uniform(y0, y1))
                if 0 <= px < sw and 0 <= py < h:
                    sky_line[py, px] = r.uniform(0.4, 0.8)
        self.skyline = sky_line
        self.sky_bottom = self.hy - 0.30 * h
        self.lightning = Lightning(w, h, self.sky_bottom)

        # People on both pavements, walking both ways
        n = 420
        self.p_side = r.choice([-1, 1], n)
        self.p_x = self.p_side * (self.ROAD + 0.8 + r.random(n) * (self.WALK - 1.4))
        self.p_z = r.uniform(-20, length, n)
        self.p_v = r.uniform(1.0, 1.7, n) * r.choice([-1, 1], n)
        self.p_h = r.uniform(1.55, 1.9, n)
        self.p_ph = r.uniform(0, 6.28, n)
        self.p_tone = r.uniform(0.55, 0.9, n)

        self.lamps = np.arange(0, length, 26.0)

    # ---------------------------------------------------------- textures
    def _texture(self, key, Lm, Hm, style, seed):
        if key in self.tex:
            return self.tex[key]
        r = np.random.default_rng(seed)
        P = self.PX
        tw, th = max(6, int(Lm * P)), max(6, min(800, int(Hm * P)))
        n = fbm(r, th, tw, (max(4, th // 3), 6), (0.7, 0.3))
        wall = 0.22 + 0.10 * n
        fs, cs = 3.4 * P, 2.4 * P
        floors, cols = int(th / fs), int(tw / cs)
        if style == 0:                         # classic window grid
            lit = r.random((floors, cols)) < 0.38
            for fi in range(floors):
                y1 = th - int(fi * fs) - 3
                y0 = y1 - int(fs * 0.55)
                for ci in range(cols):
                    x0 = int(ci * cs) + 2
                    x1 = x0 + int(cs * 0.6)
                    wall[max(0, y0):y1, x0:x1] = r.uniform(0.75, 1.0) if lit[fi, ci] else r.uniform(0.05, 0.14)
        elif style == 1:                       # ribbon glass bands
            for fi in range(floors):
                y1 = th - int(fi * fs) - 2
                y0 = y1 - int(fs * 0.5)
                wall[max(0, y0):y1, :] = 0.12 + 0.06 * r.random()
                for _ in range(int(r.integers(0, 4))):
                    a = int(r.uniform(0, tw))
                    wall[max(0, y0):y1, a:a + int(r.uniform(4, 18))] = r.uniform(0.7, 1.0)
        else:                                  # dense pixel tower
            wall *= 0.55
            dots = r.random((th // 3, tw // 3)) < 0.22
            ys, xs = np.nonzero(dots)
            wall[ys * 3, xs * 3] = r.uniform(0.6, 1.0, len(ys))
            wall[ys * 3, np.minimum(xs * 3 + 1, tw - 1)] = 0.5
        for x in range(0, tw, int(cs * 2)):     # vertical piers
            wall[:, x] *= 0.6
        wall[:, :1] = 0.75
        wall[:, -1:] = 0.75
        wall[:2, :] = 0.8                       # roof edge
        tex = clamp01(wall).astype(np.float32)
        self.tex[key] = tex
        return tex

    # ---------------------------------------------------------- drawing
    def _proj(self, X, Y, Z):
        Z = max(Z, self.NEAR)
        return (self.cx + self.f * (X - self.camx) / Z, self.hy - self.f * (Y - self.camy) / Z)

    def _face(self, img, A, B, y0, y1, tex):
        (Xa, Za), (Xb, Zb) = A, B
        if Za < self.NEAR and Zb < self.NEAR:
            return
        u0, u1 = 0.0, 1.0
        if Za < self.NEAR:
            s = (self.NEAR - Za) / (Zb - Za)
            Xa, Za, u0 = Xa + (Xb - Xa) * s, self.NEAR, s
        elif Zb < self.NEAR:
            s = (self.NEAR - Za) / (Zb - Za)
            Xb, Zb, u1 = Xa + (Xb - Xa) * s, self.NEAR, s
        dst = np.array([self._proj(Xa, y0, Za), self._proj(Xb, y0, Zb),
                        self._proj(Xb, y1, Zb), self._proj(Xa, y1, Za)], np.float32)
        dst = np.clip(dst, -20000, 20000)
        h, w = img.shape
        x0, y0p = np.floor(dst.min(0)).astype(int)
        x1, y1p = np.ceil(dst.max(0)).astype(int) + 1
        xa, ya, xb, yb = max(0, x0), max(0, y0p), min(w, x1), min(h, y1p)
        if xb - xa < 1 or yb - ya < 1:
            return
        th, tw = tex.shape
        src = np.array([[u0 * (tw - 1), th - 1], [u1 * (tw - 1), th - 1],
                        [u1 * (tw - 1), 0], [u0 * (tw - 1), 0]], np.float32)
        M = cv2.getPerspectiveTransform(src, dst - np.array([xa, ya], np.float32))
        patch = cv2.warpPerspective(tex, M, (xb - xa, yb - ya), flags=cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_REPLICATE)
        mask = np.zeros((yb - ya, xb - xa), np.uint8)
        cv2.fillConvexPoly(mask, np.round(dst - [xa, ya]).astype(np.int32), 1)
        fog = float(np.exp(-((Za + Zb) / 2) / 210.0))
        patch = patch * fog + 0.14 * (1 - fog)
        reg = img[ya:yb, xa:xb]
        np.copyto(reg, patch, where=mask.astype(bool))

    def _ground(self, img, cz):
        R, Wk = self.ROAD, self.WALK
        P = self._proj
        F = self.FAR

        def quad(pts, v):
            cv2.fillConvexPoly(img, np.round(np.clip(pts, -20000, 20000)).astype(np.int32), float(v), cv2.LINE_AA)

        for s in (-1, 1):   # pavements
            quad(np.array([P(s * R, 0, 0.6), P(s * (R + Wk), 0, 0.6), P(s * (R + Wk), 0, F), P(s * R, 0, F)]), 0.13)
        def ln(a, b, v, th=1):
            a = tuple(int(x) for x in np.clip(np.round(a), -20000, 20000))
            b = tuple(int(x) for x in np.clip(np.round(b), -20000, 20000))
            cv2.line(img, a, b, float(v), th, cv2.LINE_AA)

        for s in (-1, 1):   # kerbs
            ln(P(s * R, 0, 0.6), P(s * R, 0, F), 0.55, 2)
        dash = 7.0
        for k in range(int(np.floor(cz / dash)), int((cz + F) / dash)):
            z0, z1 = k * dash - cz, k * dash + dash * 0.45 - cz
            if z1 <= self.NEAR:
                continue
            fz = np.exp(-max(z0, 1) / 160)
            ln(P(0, 0, max(z0, self.NEAR)), P(0, 0, z1), 0.85 * fz, 2)
        # Crosswalks
        cw = 95.0
        for k in range(int(np.floor(cz / cw)), int((cz + F) / cw) + 1):
            zc = k * cw - cz + 30
            if zc + 4 <= self.NEAR or zc > F:
                continue
            fz = np.exp(-max(zc, 1) / 160)
            for i in range(9):
                xa = -R + 0.6 + i * (2 * R - 1.2) / 9
                quad(np.array([P(xa, 0, max(zc, self.NEAR)), P(xa + 0.9, 0, max(zc, self.NEAR)),
                               P(xa + 0.9, 0, zc + 4), P(xa, 0, zc + 4)]), 0.6 * fz)

    def _person(self, img, X, Z, hgt, phase, tone):
        fx, fy = self._proj(X, 0, Z)
        _, ty = self._proj(X, hgt, Z)
        ph = fy - ty
        if ph < 2:
            if 0 <= int(fy) < img.shape[0] and 0 <= int(fx) < img.shape[1]:
                img[int(fy) - 1:int(fy) + 1, int(fx)] = tone
            return
        fog = np.exp(-Z / 150)
        v = float(tone * fog + 0.14 * (1 - fog))
        sw = np.sin(phase)
        hip = (fx, fy - ph * 0.50)
        sho = (fx, fy - ph * 0.80)
        th = max(1, int(ph * 0.09))
        dx = ph * 0.13 * sw

        def L(a, b, t):
            cv2.line(img, (int(a[0] * 4), int(a[1] * 4)), (int(b[0] * 4), int(b[1] * 4)), v, t,
                     cv2.LINE_AA, shift=2)

        L(hip, (fx + dx, fy), th)
        L(hip, (fx - dx, fy), th)
        L(hip, sho, max(1, int(ph * 0.17)))
        L((sho[0], sho[1] + ph * 0.03), (fx - dx * 0.8, fy - ph * 0.45), max(1, int(ph * 0.06)))
        L((sho[0], sho[1] + ph * 0.03), (fx + dx * 0.8, fy - ph * 0.45), max(1, int(ph * 0.06)))
        cv2.circle(img, (int(fx * 4), int((fy - ph * 0.91) * 4)), max(4, int(ph * 0.075 * 4)), v, -1,
                   cv2.LINE_AA, shift=2)

    def _lamp(self, img, pool, X, Z, side):
        if Z < self.NEAR + 0.5 or Z > 200:
            return
        fog = np.exp(-Z / 170)
        b = self._proj(X, 0, Z)
        t = self._proj(X, 7.5, Z)
        head = self._proj(X - side * 1.8, 7.3, Z)
        th = max(1, int(self.f * 0.12 / Z))
        cv2.line(img, (int(b[0]), int(b[1])), (int(t[0]), int(t[1])), float(0.35 * fog), th, cv2.LINE_AA)
        cv2.line(img, (int(t[0]), int(t[1])), (int(head[0]), int(head[1])), float(0.35 * fog), th, cv2.LINE_AA)
        cv2.circle(img, (int(head[0]), int(head[1])), max(1, int(self.f * 0.35 / Z)), float(fog ** 0.4), -1, cv2.LINE_AA)
        if Z < 6:
            return
        c = self._proj(X - side * 2.0, 0, Z)
        rx = max(1, min(int(self.f * 3.5 / Z), self.w // 2))
        ry = max(1, int(self.f * self.camy * 3.5 / (Z * Z)))
        cv2.ellipse(pool, (int(c[0]), int(c[1])), (rx, ry), 0, 0, 360, float(0.22 * fog), -1, cv2.LINE_AA)

    def render(self, cz, t, flare=0.0):
        h, w = self.h, self.w
        self.camx = 2.2 + 0.8 * np.sin(t * 0.35)      # driving in the right-hand lane
        self.camy = self.CAM_Y + 0.06 * np.sin(t * 6.5)
        flash = self.lightning.flash(t)
        img = self.base + self.sky_grad * flash * 0.55
        self.lightning.draw(img, t)
        # Skyline slides a little with the camera
        off = int(w * 0.3 - self.camx * 3)
        sl = self.skyline[:, off:off + w]
        img = np.where(sl > 0, sl * (1 - 0.4 * flash) + 0.02, img).astype(np.float32)
        img = np.maximum(img, self.vanish * (0.35 + 0.6 * flare))
        self._ground(img, cz)
        pool = np.zeros_like(img)

        # Towers, far to near
        for b in self.towers:
            Z0, Z1 = b["z0"] - cz, b["z1"] - cz
            if Z1 <= self.NEAR or Z0 > self.FAR:
                continue
            for ti, (xin, xout, z0, z1, y0, y1) in enumerate(b["tiers"]):
                za, zb = z0 - cz, z1 - cz
                if zb <= self.NEAR:
                    continue
                inner = self._texture((b["seed"], ti, 0), z1 - z0, y1 - y0, b["style"], b["seed"] + ti)
                self._face(img, (xin, za), (xin, zb), y0, y1, inner)
                if za > self.NEAR:
                    front = self._texture((b["seed"], ti, 1), abs(xout - xin), y1 - y0, b["style"],
                                          b["seed"] + 7 + ti)
                    self._face(img, (xout, za), (xin, za), y0, y1, front)
            if b["spire"] > 0:
                xin, xout, z0, z1, y0, y1 = b["tiers"][-1]
                xm, zm = (xin + xout) / 2, (z0 + z1) / 2 - cz
                if zm > self.NEAR:
                    p0, p1 = self._proj(xm, y1, zm), self._proj(xm, y1 + b["spire"], zm)
                    fog = np.exp(-zm / 210)
                    cv2.line(img, (int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1])), float(0.5 * fog),
                             max(1, int(self.f * 0.3 / zm)), cv2.LINE_AA)
                    if np.sin(t * 4 + b["seed"]) > 0.3:
                        cv2.circle(img, (int(p1[0]), int(p1[1])), max(1, int(self.f * 0.5 / zm)), 1.0, -1)

        # Lamps and people, far to near
        items = []
        for zl in self.lamps:
            Z = zl - cz
            if self.NEAR < Z < 200:
                items.append((Z, 0, zl))
        pz = self.p_z + self.p_v * t
        Zp = pz - cz
        vis = np.nonzero((Zp > 1.0) & (Zp < 140))[0]
        for i in vis:
            items.append((Zp[i], 1, i))
        items.sort(key=lambda it: -it[0])
        for Z, kind, ref in items:
            if kind == 0:
                for s in (-1, 1):
                    self._lamp(img, pool, s * (self.ROAD + 0.4), Z, s)
            else:
                i = ref
                self._person(img, self.p_x[i], Z, self.p_h[i], self.p_ph[i] + t * abs(self.p_v[i]) * 5.5,
                             self.p_tone[i])
        pool = cv2.GaussianBlur(pool, (0, 0), max(1.0, self.w / 120))
        img = img + pool * 0.6
        img += flash * 0.12
        return clamp01(img)


# ==========================================================================
# Falling characters and falling pixels
# ==========================================================================

class GlyphRain:
    """Columns of falling characters drawn on a fixed grid."""

    def __init__(self, w, h, cell=(11, 18), seed=5, density=0.6):
        self.w, self.h = w, h
        self.cw, self.ch = cell
        self.cols = w // self.cw
        self.rows = h // self.ch + 2
        r = np.random.default_rng(seed)
        self.active = r.random(self.cols) < density
        self.speed = r.uniform(3, 11, self.cols)
        self.phase = r.uniform(0, self.rows, self.cols)
        self.trail = r.integers(3, 11, self.cols)
        self.chars = r.integers(0, 10 ** 6, (self.rows, self.cols))
        self.rng = r

    def render(self, t, atlas: Atlas, strength=1.0):
        out = np.zeros((self.h, self.w, 3), np.float32)
        if strength <= 0:
            return out
        cycles = np.round(self.speed * LOOP / self.rows)      # seamless in LOOP
        head = (self.phase + cycles * self.rows * t / LOOP) % self.rows
        swap = self.rng.random(self.chars.shape) < 0.06
        self.chars[swap] = self.rng.integers(0, 10 ** 6, int(swap.sum()))
        cw, ch = self.cw, self.ch
        for c in np.nonzero(self.active)[0]:
            for k in range(int(self.trail[c])):
                row = int(head[c]) - k
                if row < 0 or row * ch + ch > self.h:
                    continue
                g = atlas.rain[self.chars[row, c] % len(atlas.rain)]
                a = (1.0 if k == 0 else 0.75 * (1 - k / self.trail[c])) * strength
                col = BRIGHT if k == 0 else DIM
                y0, x0 = row * ch, c * cw
                out[y0:y0 + ch, x0:x0 + cw] += atlas.tiles[g][..., None] * col * a
        return out


class PixelRain:
    """Tiny falling pixels and short streaks."""

    def __init__(self, w, h, n=700, seed=9):
        r = np.random.default_rng(seed)
        self.w, self.h = w, h
        self.x = r.integers(0, w, n)
        self.y0 = r.uniform(0, h, n)
        self.k = r.integers(2, 14, n)                      # whole screens per loop: seamless
        self.size = r.choice([1, 1, 2, 2, 3], n)
        self.b = r.uniform(0.35, 1.0, n).astype(np.float32)
        self.trail = (self.k > 8) * r.integers(3, 9, n)

    def render(self, t, strength=1.0):
        h, w = self.h, self.w
        img = np.zeros((h, w), np.float32)
        y = ((self.y0 + self.k * h * t / LOOP) % h).astype(np.int32)
        for s in (1, 2, 3):
            sel = self.size == s
            for dy in range(s):
                for dx in range(s):
                    yy = np.clip(y[sel] + dy, 0, h - 1)
                    xx = np.clip(self.x[sel] + dx, 0, w - 1)
                    img[yy, xx] = np.maximum(img[yy, xx], self.b[sel])
        tr = self.trail > 0
        for k in range(1, 9):
            sel = tr & (self.trail >= k)
            yy = np.clip(y[sel] - k * 2, 0, h - 1)
            img[yy, self.x[sel]] = np.maximum(img[yy, self.x[sel]], self.b[sel] * (1 - k / 9) * 0.6)
        return img[..., None] * BRIGHT * strength


# ==========================================================================
# Shatter
# ==========================================================================

class Shatter:
    def __init__(self, w, h, seed=13, n=80):
        r = np.random.default_rng(seed)
        self.w, self.h = w, h
        cx, cy = w * 0.5, h * 0.46
        ang = r.uniform(0, 2 * np.pi, n)
        rad = (r.random(n) ** 0.8) * max(w, h) * 0.75             # denser near the impact
        pts = np.stack([cx + np.cos(ang) * rad, cy + np.sin(ang) * rad], 1)
        border = [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1),
                  (w / 2, 0), (w / 2, h - 1), (0, h / 2), (w - 1, h / 2)]
        pts = np.vstack([pts, border])
        pts[:, 0] = np.clip(pts[:, 0], 0, w - 1)
        pts[:, 1] = np.clip(pts[:, 1], 0, h - 1)
        sub = cv2.Subdiv2D((0, 0, w, h))
        for p in pts:
            sub.insert((float(p[0]), float(p[1])))
        tris = sub.getTriangleList().reshape(-1, 3, 2)
        ok = np.all((tris[..., 0] >= -1) & (tris[..., 0] <= w) &
                    (tris[..., 1] >= -1) & (tris[..., 1] <= h), axis=1)
        self.tris = tris[ok].astype(np.float32)
        cent = self.tris.mean(axis=1)
        d = cent - np.array([cx, cy])
        dist = np.linalg.norm(d, axis=1) + 1e-3
        self.cent = cent
        self.dir = d / dist[:, None]
        self.delay = clamp01(dist / (max(w, h) * 0.8)) * 0.25      # centre breaks first
        self.speed = r.uniform(0.6, 1.4, len(self.tris)) * max(w, h) * 0.9
        self.spin = r.normal(0, 2.2, len(self.tris))
        self.flip = r.uniform(1.5, 5.0, len(self.tris)) * r.choice([-1, 1], len(self.tris))
        self.grow = r.uniform(0.3, 1.6, len(self.tris))

    def render(self, frame, background, p):
        """frame: the eye image to break; background: what shows through."""
        out = background.copy()
        h, w = self.h, self.w
        for i in np.argsort(self.grow):          # far shards first
            q = clamp01((p - self.delay[i]) / (1 - self.delay[i]))
            if q >= 1:
                continue
            e = q ** 1.6
            c = self.cent[i]
            ang = self.spin[i] * e
            sx = np.cos(self.flip[i] * e)        # fake 3D: the shard turns edge-on
            sc = 1 + self.grow[i] * e
            ca, sa = np.cos(ang), np.sin(ang)
            A = np.array([[ca * sc * sx, -sa * sc], [sa * sc * sx, ca * sc]], np.float32)
            move = c + self.dir[i] * self.speed[i] * e
            src = self.tris[i]
            dst = (src - c) @ A.T + move
            x0, y0 = np.floor(dst.min(0)).astype(int)
            x1, y1 = np.ceil(dst.max(0)).astype(int) + 1
            xa, ya, xb, yb = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
            if xb - xa < 2 or yb - ya < 2:
                continue
            M = cv2.getAffineTransform(src, (dst - [xa, ya]).astype(np.float32))
            patch = cv2.warpAffine(frame, M, (xb - xa, yb - ya), flags=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_CONSTANT)
            mask = np.zeros((yb - ya, xb - xa), np.float32)
            cv2.fillConvexPoly(mask, np.round(dst - [xa, ya]).astype(np.int32), 1.0, cv2.LINE_AA)
            sheen = 0.12 * abs(np.sin(self.flip[i] * e)) + 0.03 * (q > 0)
            patch = patch * (1 - 0.3 * q) + sheen * BRIGHT * 0.6
            fade = 1 - smooth(0.7, 1.0, q)
            m = mask[..., None] * fade
            out[ya:yb, xa:xb] = out[ya:yb, xa:xb] * (1 - m) + patch * m
            if q > 0:
                edge = np.round(dst).astype(np.int32).reshape(-1, 1, 2)
                cv2.polylines(out, [edge], True, (0.95 * fade,) * 3, 1, cv2.LINE_AA)
        return out


# ==========================================================================
# Timeline (seconds within the 24 s loop)
#
#   0.0 -  5.6  the eye looks around, blinks once (3.6 - 4.5)
#   5.6 -  7.6  the camera dives into the pupil
#   7.6 -  9.4  the eye shatters and the camera flies through it
#   7.6 - 20.0  moving forward down a city street at night
#  19.0 - 20.0  rushing toward the light at the end of the street
#  20.0 - 21.6  the eye re-forms, character by character (closed)
#  21.6 - 24.0  the eye opens and looks around again (loops to 0.0)
# ==========================================================================

T_ZOOM0, T_BREAK, T_BREAK_END = 5.6, 7.6, 9.4
T_REFORM0, T_REFORM1 = 20.0, 21.6


def gaze_at(t):
    w = 2 * np.pi / LOOP
    gx = 0.55 * np.sin(w * t * 3 + 0.4) + 0.25 * np.sin(w * t * 7 + 1.3)
    gy = 0.35 * np.sin(w * t * 4 + 2.0) + 0.15 * np.sin(w * t * 9)
    centre = smooth(T_ZOOM0 - 0.6, T_ZOOM0, t) * (1 - smooth(T_REFORM0, T_REFORM1 + 1.0, t))
    gx, gy = gx * (1 - centre), gy * (1 - centre)
    return float(np.clip(gx, -0.85, 0.85)), float(np.clip(gy, -0.7, 0.7))


def open_at(t):
    blink = 1 - smooth(3.6, 3.85, t) + smooth(4.15, 4.5, t)
    reform = smooth(T_REFORM1, T_REFORM1 + 0.6, t) if t > T_REFORM0 - 1 else 1.0
    return float(clamp01(min(blink, reform)))


def zoom_at(t):
    if t > T_BREAK + 1:
        return 1.0
    return 1 + 3.2 * smooth(T_ZOOM0, T_BREAK, t) ** 2.2


def city_z(t):
    """Distance travelled down the street at time t (metres)."""
    return (t - T_BREAK) * 9.0 + smooth(19.0, 20.3, t) ** 2 * 45.0


# ==========================================================================
# The whole animation
# ==========================================================================

class Animation:
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.iw, self.ih = w // 2, h // 2          # pictures are painted at half size
        self.eye = Eye(self.iw, self.ih)
        self.printer = Printer(w, h)
        self.city = City(self.iw, self.ih)
        self.rain = GlyphRain(w, h)
        self.rain_atlas = Atlas(self.rain.cw, self.rain.ch)
        self.pixels = PixelRain(w, h)
        self.shatter = Shatter(w, h)
        self.break_frame = None
        gh, gw = h // 10 + 1, w // 6 + 1
        self.dissolve = np.random.default_rng(99).random((gh, gw)).astype(np.float32)
        yy, xx = np.ogrid[0:h, 0:w]
        v = 1 - 0.40 * (((xx - w / 2) / (w * 0.7)) ** 2 + ((yy - h / 2) / (h * 0.7)) ** 2)
        self.vig = clamp01(v).astype(np.float32)[..., None]

    def eye_frame(self, t):
        lum, (gx, gy) = self.eye.draw(gaze_at(t), open_at(t))
        z = zoom_at(t)
        if z > 1.01:
            # Dive into the pupil: crop around it and blow it up
            cw, chh = self.iw / z, self.ih / z
            x0 = np.clip(gx - cw / 2, 0, self.iw - cw)
            y0 = np.clip(gy - chh / 2, 0, self.ih - chh)
            M = np.array([[z, 0, -x0 * z], [0, z, -y0 * z]], np.float32)
            lum = cv2.warpAffine(lum, M, (self.iw, self.ih), flags=cv2.INTER_LINEAR)
        return self.printer.print(lum, scale=1 + (z - 1) * 0.45, shimmer=0.06, gamma=0.9, under=0.32)

    def glow(self, img, amount):
        if amount <= 0:
            return img
        small = cv2.resize(img, (self.w // 8, self.h // 8), interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (0, 0), 6)
        bloom = cv2.resize(small, (self.w, self.h), interpolation=cv2.INTER_LINEAR)
        return img + bloom.mean(axis=2, keepdims=True) * GLOW * amount * 1.8

    def falling(self, t, amount):
        return (self.rain.render(t, self.rain_atlas, amount * 0.9) +
                self.pixels.render(t, amount))

    def city_scene(self, t, rain_amt=1.0):
        flare = smooth(19.0, 20.2, t)
        lum = self.city.render(city_z(t), t, flare)
        img = self.printer.print(lum, scale=1.0, shimmer=0.07, gamma=0.8, under=0.42)
        img += self.falling(t, rain_amt)
        return self.glow(img, 0.25 + 0.8 * flare + 0.6 * self.city.lightning.flash(t))

    def hud(self, img, t):
        a = smooth(3.75, 3.9, t) * (1 - smooth(4.1, 4.25, t))
        if a < 0.01:
            return img
        ov = np.zeros((self.h, self.w, 3), np.uint8)
        cv2.putText(ov, "IRIS_LOCK // OCCLUDED", (int(self.w * 0.52), int(self.h * 0.47)),
                    cv2.FONT_HERSHEY_PLAIN, 1.1, tuple(int(v * a) for v in HUD_PALE), 1, cv2.LINE_AA)
        return img + ov.astype(np.float32) / 255.0

    def frame(self, t):
        t = t % LOOP
        h, w = self.h, self.w

        if t < T_BREAK:
            img = self.eye_frame(t)
            img = self.glow(img, 0.2 + 0.8 * smooth(T_ZOOM0, T_BREAK, t))
            img += self.falling(t, 0.45)
            img = self.hud(img, t)
            self.break_frame = None

        elif t < T_BREAK_END:
            if self.break_frame is None:
                self.break_frame = self.glow(self.eye_frame(T_BREAK - 1e-3), 1.0).astype(np.float32)
            p = (t - T_BREAK) / (T_BREAK_END - T_BREAK)
            behind = self.city_scene(t, rain_amt=smooth(T_BREAK, T_BREAK_END, t))
            img = self.shatter.render(self.break_frame, behind, p)
            img += BRIGHT * 0.35 * (1 - smooth(T_BREAK, T_BREAK + 0.25, t))     # impact flash

        elif t < T_REFORM0:
            img = self.city_scene(t)

        else:
            k = smooth(T_REFORM0, T_REFORM1, t)
            eye_img = self.glow(self.eye_frame(t), 0.2) + self.falling(t, 0.45)
            if k < 1:
                behind = self.city_scene(min(t, T_REFORM0 + 0.8), rain_amt=1 - k)
                mask = (self.dissolve < k).astype(np.float32)
                mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)[..., None]
                img = eye_img * mask + behind * (1 - mask)
            else:
                img = eye_img

        img = img * self.vig + BG
        return cv2.convertScaleAbs(img, alpha=255.0)


# ==========================================================================
# Main
# ==========================================================================

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--width", type=int, help="width (default 540 to play, 720 to export)")
    ap.add_argument("--height", type=int, help="height (default 960 to play, 1280 to export)")
    ap.add_argument("--fps", type=int, default=30, help="frames per second (default 30)")
    ap.add_argument("--export", metavar="FILE.mp4", help="save the loop as a video instead of playing")
    ap.add_argument("--loops", type=int, default=1, help="how many loops to export (default 1)")
    ap.add_argument("--fullscreen", action="store_true")
    args = ap.parse_args(argv)
    if args.width is None or args.height is None:
        args.width, args.height = (720, 1280) if args.export else (540, 960)

    anim = Animation(args.width, args.height)

    if args.export:
        n = int(round(LOOP * args.fps)) * args.loops
        out = cv2.VideoWriter(args.export, cv2.VideoWriter_fourcc(*"mp4v"), args.fps,
                              (args.width, args.height))
        t0 = time.time()
        for i in range(n):
            out.write(anim.frame(i / args.fps))
            if i % args.fps == 0:
                print(f"\rExporting {i / n * 100:5.1f}%", end="", flush=True)
        out.release()
        print(f"\rSaved {args.export} ({n} frames, {time.time() - t0:.0f}s)")
        return

    win = "ASCII Eye Loop"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    scale = min(1.0, 900 / args.height)
    cv2.resizeWindow(win, int(args.width * scale), int(args.height * scale))
    if args.fullscreen:
        cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    print("Space pause   F fullscreen   Q / Esc quit")

    start = time.monotonic()
    paused_at = None
    fullscreen = args.fullscreen
    frame_time = 1.0 / args.fps
    while True:
        tick = time.monotonic()
        t = paused_at if paused_at is not None else tick - start
        cv2.imshow(win, anim.frame(t))
        wait = max(1, int((frame_time - (time.monotonic() - tick)) * 1000))
        key = cv2.waitKey(wait) & 0xFF
        if key in (27, ord("q")):
            break
        if key == ord(" "):
            if paused_at is None:
                paused_at = time.monotonic() - start
            else:
                start = time.monotonic() - paused_at
                paused_at = None
        if key == ord("f"):
            fullscreen = not fullscreen
            cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN,
                                  cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
        try:
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
        except cv2.error:
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
