"""Drive Crimson Eye with the palm of a hand in a mirrored webcam view."""

from __future__ import annotations

import argparse
import logging
import os
import sys
import threading
import time
import urllib.request
from collections import deque
from dataclasses import dataclass

# Media Foundation can take over a minute to negotiate hardware transforms
# on some Windows webcams. The CPU conversion path starts promptly.
if sys.platform == "win32":
    os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

import cv2
import numpy as np

log = logging.getLogger("hand_signal")

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")
MODEL_PATH = os.path.join(HERE, "models", "hand_landmarker.task")
FONT_PATH = os.path.join(HERE, "fonts", "DejaVuSansMono-Bold.ttf")

# Wrist + the base knuckle of each finger: their mean is a steady palm centre.
PALM = [0, 1, 5, 9, 13, 17]
HAND_LINES = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]
# Active box inside the camera view, as fractions (left, top, right, bottom).
BOX = (0.22, 0.12, 0.78, 0.88)

# Colours are BGR.
CRIMSON = (40, 20, 215)
PINK = (150, 120, 255)
PANEL_BG = (16, 10, 14)
TEXT = (225, 225, 230)
DIM = (140, 135, 145)


def ema_fps(stamps):
    if len(stamps) < 2 or stamps[-1] == stamps[0]:
        return 0.0
    return (len(stamps) - 1) / (stamps[-1] - stamps[0])


# ==========================================================================
# Camera + hand tracking. Capture and the model run on separate threads, so
# the camera preview always runs at the webcam's full frame rate and the model
# simply works on the newest frame whenever it is free.
# ==========================================================================

class Camera(threading.Thread):
    def __init__(self, index, width, height, fps):
        super().__init__(daemon=True)
        self.index, self.width, self.height, self.fps_req = index, width, height, fps
        self.lock = threading.Lock()
        self.frame = None
        self.frame_id = 0
        self.stamps = deque(maxlen=30)
        self.error = None
        self.running = True

    def _open(self):
        attempts = []
        if sys.platform == "win32":
            attempts = [cv2.CAP_DSHOW, cv2.CAP_MSMF]
        elif sys.platform == "darwin":
            attempts = [cv2.CAP_AVFOUNDATION]
        attempts.append(cv2.CAP_ANY)
        for backend in attempts:
            cap = cv2.VideoCapture(self.index, backend)
            if cap.isOpened():
                # MJPG is the big one: uncompressed video at 720p is often
                # capped at 5-10 fps over USB, MJPG runs at 30-60.
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                cap.set(cv2.CAP_PROP_FPS, self.fps_req)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                ok, _ = cap.read()
                if ok:
                    log.info("Camera %d open: %dx%d, %.0f fps requested",
                             self.index, cap.get(cv2.CAP_PROP_FRAME_WIDTH),
                             cap.get(cv2.CAP_PROP_FRAME_HEIGHT), self.fps_req)
                    return cap
            cap.release()
        return None

    def latest(self):
        with self.lock:
            return self.frame, self.frame_id

    @property
    def fps(self):
        with self.lock:
            return ema_fps(self.stamps)

    def run(self):
        cap = self._open()
        if cap is None:
            self.error = "No camera found"
            return
        while self.running:
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            frame = cv2.flip(frame, 1)  # mirror, so moving right looks right
            with self.lock:
                self.frame = frame
                self.frame_id += 1
                self.stamps.append(time.monotonic())
        cap.release()


@dataclass
class HandState:
    preview: np.ndarray | None = None      # mirrored camera frame (BGR)
    landmarks: list | None = None          # 21 (x, y) pairs, normalised
    target: tuple | None = None            # gaze target in [-1, 1]
    palm: tuple | None = None              # palm centre, normalised
    status: str = "Starting camera"
    cam_fps: float = 0.0
    fps: float = 0.0
    model_ms: float = 0.0


def ensure_model(path):
    if os.path.exists(path):
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    log.info("Downloading hand model (about 8 MB) ...")
    tmp = path + ".part"
    urllib.request.urlretrieve(MODEL_URL, tmp)
    os.replace(tmp, path)
    return path


class Tracker(threading.Thread):
    def __init__(self, camera: Camera, model_path, track_width=320):
        super().__init__(daemon=True)
        self.camera = camera
        self.model_path = model_path
        self.track_width = track_width
        self.lock = threading.Lock()
        self.landmarks = None
        self.palm = None
        self.target = None
        self.status = "Starting camera"
        self.model_ms = 0.0
        self.stamps = deque(maxlen=30)
        self.running = True

    def snapshot(self):
        frame, _ = self.camera.latest()
        with self.lock:
            status = self.camera.error or self.status
            return HandState(frame, self.landmarks, self.target, self.palm, status,
                             self.camera.fps, ema_fps(self.stamps), self.model_ms)

    def run(self):
        try:
            from mediapipe import Image, ImageFormat
            from mediapipe.tasks.python import BaseOptions
            from mediapipe.tasks.python import vision
        except ImportError:
            self.status = "mediapipe not installed"
            return
        try:
            ensure_model(self.model_path)
        except Exception as exc:  # noqa: BLE001
            log.error("Could not get model: %s", exc)
            self.status = "Model download failed"
            return

        landmarker = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=self.model_path),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=1,
                min_hand_detection_confidence=0.5,
                min_hand_presence_confidence=0.5,
                min_tracking_confidence=0.5,
            ))

        t0 = time.monotonic()
        last_ts, last_id = -1, -1
        self.status = "Waiting for hand"
        while self.running:
            frame, fid = self.camera.latest()
            if frame is None or fid == last_id:
                time.sleep(0.002)
                continue
            last_id = fid
            h, w = frame.shape[:2]
            small = cv2.resize(frame, (self.track_width, int(h * self.track_width / w)),
                               interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            ts = max(last_ts + 1, int((time.monotonic() - t0) * 1000))
            last_ts = ts

            m0 = time.perf_counter()
            result = landmarker.detect_for_video(
                Image(image_format=ImageFormat.SRGB, data=rgb), ts)
            model_ms = (time.perf_counter() - m0) * 1000

            landmarks = None
            if result.hand_landmarks:
                landmarks = [(p.x, p.y) for p in result.hand_landmarks[0]]

            left, top, right, bottom = BOX
            target = palm = None
            status = "Waiting for hand"
            if landmarks is not None:
                px, py = np.mean([landmarks[i] for i in PALM], axis=0)
                palm = (float(px), float(py))
                status = "Move palm into box"
                if left <= px <= right and top <= py <= bottom:
                    target = (2 * (px - left) / (right - left) - 1,
                              2 * (py - top) / (bottom - top) - 1)
                    status = "Tracking palm"

            with self.lock:
                self.landmarks, self.palm, self.target = landmarks, palm, target
                self.status, self.model_ms = status, model_ms
                self.stamps.append(time.monotonic())
        landmarker.close()


# ==========================================================================
# Glyphs: the eye is printed with real characters (brackets, digits, W's...)
# ==========================================================================

CHARSET = (" .'`,:;-_~^\"!|/\\()[]{}<>?+=*ilI1tfjrxnuvczYXJCLUQO0Zmwqpdbkhao"
           "234567589#%&$@MWB")


class GlyphAtlas:
    def __init__(self, cw, ch, levels=14, per_level=6):
        self.cw, self.ch = cw, ch
        tiles, cov, chars = self._render_all(cw, ch)
        cov_n = (cov - cov.min()) / max(1e-6, cov.max() - cov.min())
        self.tiles = tiles                      # (N, ch, cw) ink coverage 0..1
        self.chars = chars
        # For every brightness level keep several characters of similar ink,
        # so neighbouring cells do not all print the same letter.
        self.levels = levels
        self.table = np.zeros((levels, per_level), np.int32)
        for lv in range(levels):
            want = lv / (levels - 1)
            self.table[lv] = np.argsort(np.abs(cov_n - want))[:per_level]
        self.table[0] = int(np.argmin(cov))     # level 0 is always blank
        # "Hot" glyphs for glitch bursts
        self.hot = np.array([i for i, c in enumerate(chars) if c in "[]{}<>()01#%W@$/\\|"],
                            np.int32)
        self.digits = np.array([i for i, c in enumerate(chars) if c.isdigit()], np.int32)

    @staticmethod
    def _render_all(cw, ch):
        tiles, chars = [], []
        try:
            from PIL import Image, ImageDraw, ImageFont
            font = None
            for path in (FONT_PATH, "DejaVuSansMono-Bold.ttf", "consolab.ttf",
                         "/System/Library/Fonts/Menlo.ttc"):
                try:
                    font = ImageFont.truetype(path, size=int(ch * 1.05))
                    break
                except OSError:
                    continue
            if font is None:
                raise ImportError
            for c in CHARSET:
                im = Image.new("L", (cw * 3, ch * 3), 0)
                d = ImageDraw.Draw(im)
                bbox = d.textbbox((0, 0), c, font=font)
                gw, gh = bbox[2] - bbox[0], bbox[3] - bbox[1]
                d.text((cw * 1.5 - gw / 2 - bbox[0], ch * 1.5 - gh / 2 - bbox[1]), c,
                       font=font, fill=255)
                tiles.append(np.asarray(im, np.float32)[ch:ch * 2, cw:cw * 2] / 255.0)
                chars.append(c)
        except ImportError:
            for c in CHARSET:
                t = np.zeros((ch, cw), np.uint8)
                cv2.putText(t, c, (0, ch - 2), cv2.FONT_HERSHEY_PLAIN, ch / 13.0, 255, 1,
                            cv2.LINE_AA)
                tiles.append(t / 255.0)
                chars.append(c)
        tiles = np.stack(tiles).astype(np.float32)
        return tiles, tiles.mean(axis=(1, 2)), chars


# ==========================================================================
# The eye
# ==========================================================================

def smooth_noise(rng, h, w, scale):
    small = rng.random((max(2, h // scale), max(2, w // scale))).astype(np.float32)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


def fbm(rng, h, w, scales=(64, 24, 9, 3), weights=(0.5, 0.25, 0.15, 0.1)):
    out = np.zeros((h, w), np.float32)
    for s, wt in zip(scales, weights):
        out += wt * smooth_noise(rng, h, w, s)
    return out


class CrimsonEye:
    def __init__(self, w, h, cell=(6, 10), seed=11, glitch=True):
        self.w, self.h = w, h
        self.glitch = glitch
        self.rng = np.random.default_rng(seed)
        self.cw, self.ch = cell
        self.gw, self.gh = w // self.cw, h // self.ch
        self.PW, self.PH = self.gw * self.cw, self.gh * self.ch      # printed size
        # The picture under the letters is painted at half size: the glyph grid
        # is coarser than that anyway, and it roughly triples the frame rate.
        self.W, self.H = self.PW // 2, self.PH // 2
        self.atlas = GlyphAtlas(self.cw, self.ch)

        self.cx, self.cy = self.W * 0.5, self.H * 0.52
        self.rx, self.ry = self.W * 0.40, self.H * 0.30
        yy, xx = np.mgrid[0:self.H, 0:self.W].astype(np.float32)
        self.xx, self.yy = xx, yy
        self.nx = (xx - self.cx) / self.rx

        self.gaze = np.zeros(2)
        self.vel = np.zeros(2)
        self.idle_t = 0.0
        self.next_blink = time.monotonic() + 3
        self.blink_t = None
        self.burst_until = 0.0
        self.next_burst = time.monotonic() + 1.5
        self.jolt = np.zeros(2)

        self.skin = self._make_skin()
        self.sclera = self._make_sclera()
        self.iris_size = int(self.ry * 2 * 0.95)
        self.iris, self.iris_a = self._make_iris(self.iris_size)
        self.cell_pick = self.rng.integers(0, self.atlas.table.shape[1], (self.gh, self.gw))
        self.rain = self.rng.random(self.gw) * self.gh
        self.rain_speed = self.rng.uniform(4, 18, self.gw) * (self.rng.random(self.gw) < 0.18)

    # ---------------------------------------------------------- lid shape
    def lids(self, open_):
        nx = np.clip((np.arange(self.W, dtype=np.float32) - self.cx) / self.rx, -1, 1)
        skew = nx + 0.18 * (1 - nx * nx)               # fuller toward the inner corner
        upper = self.cy - self.ry * 1.05 * np.clip(1 - skew * skew, 0, 1) ** 0.85
        lower = self.cy + self.ry * 0.80 * np.clip(1 - nx * nx, 0, 1) ** 0.95
        closed = lower - 2                             # blink: upper lid falls to the lower
        return upper * open_ + closed * (1 - open_), lower

    # ---------------------------------------------------------- static layers
    def _make_skin(self):
        H, W = self.H, self.W
        r = self.rng
        n = fbm(r, H, W)
        upper, lower = self.lids(1.0)
        wr = np.sin((self.yy - upper[None, :]) * 0.55 + n * 9) * 0.5 + 0.5   # wrinkles
        skin = 0.10 + 0.22 * n + 0.06 * wr
        # Socket shading: dark around the eye, lighter on brow and cheek
        d = np.sqrt(self.nx ** 2 + ((self.yy - self.cy) / (self.ry * 2.3)) ** 2)
        skin *= np.clip(0.35 + 0.9 * (d - 0.55), 0.25, 1.1)
        # Creases following the lids
        for off, depth, width in ((-0.36, 0.75, 2.5), (-0.62, 0.5, 2), (0.30, 0.5, 2),
                                  (0.52, 0.35, 1.5)):
            ref = upper if off < 0 else lower
            band = np.exp(-((self.yy - (ref + off * self.ry)[None, :]) / width) ** 2)
            band *= np.clip(1 - np.abs(self.nx) * 1.1, 0, 1)
            skin *= 1 - depth * band
        skin = np.clip(skin, 0, 1)
        bgr = np.stack([skin * 0.55, skin * 0.42, skin * 1.25], -1)
        # Hot white specks that the printer turns into bright glyph clusters
        specks = (r.random((H, W)) < 0.0035).astype(np.float32)
        specks = cv2.GaussianBlur(specks, (0, 0), 1.3) * 9 * np.clip(d - 0.75, 0, 1)
        bgr += specks[..., None] * np.array([0.8, 0.8, 1.0], np.float32)
        return np.clip(bgr, 0, 1).astype(np.float32)

    def _make_sclera(self):
        H, W = self.H, self.W
        r = self.rng
        n = fbm(r, H, W, scales=(80, 30, 8), weights=(0.6, 0.3, 0.1))
        ny = (self.yy - self.cy) / self.ry
        sphere = np.clip(1 - (self.nx ** 2) * 0.75 - (ny ** 2) * 0.25, 0, 1) ** 0.8
        base = np.array([0.70, 0.76, 0.90], np.float32)          # warm, sickly cream
        corner = np.array([0.30, 0.30, 0.70], np.float32)        # inflamed pink-red
        t = np.clip(np.abs(self.nx) * 1.25 - 0.25, 0, 1) ** 1.3
        col = base * (1 - t[..., None]) + corner * t[..., None]
        col = col * (0.55 + 0.45 * sphere[..., None]) * (0.85 + 0.3 * n[..., None])

        # Veins: thick at the corners, branching thinner toward the iris
        veins = np.zeros((H, W), np.float32)
        k = W / 960
        for side in (-1, 1):
            for _ in range(26):
                y0 = self.cy + r.normal(0, self.ry * 0.35)
                x0 = self.cx + side * self.rx * r.uniform(0.80, 1.0)
                heading = np.arctan2(self.cy - y0, -side * self.rx) + r.normal(0, 0.45)
                self._branch(veins, x0, y0, heading, r.uniform(60, 220) * k,
                             r.uniform(1.6, 3.2) * k, 0)
        for _ in range(90):  # small capillaries everywhere
            x0 = self.cx + r.uniform(-1, 1) * self.rx
            y0 = self.cy + r.uniform(-0.8, 0.8) * self.ry
            self._branch(veins, x0, y0, r.uniform(0, 6.28), r.uniform(15, 50) * k, 1.0 * k, 2)
        halo = cv2.GaussianBlur(veins, (0, 0), 3)
        a = np.clip(veins * 1.4, 0, 1)[..., None]
        col = col * (1 - np.clip(halo * 0.9, 0, 0.7)[..., None] * np.array([0.6, 0.6, 0.1]))
        col = col * (1 - a) + np.array([0.08, 0.06, 0.55], np.float32) * a
        # Caruncle: pink flesh in the inner corner
        car = np.exp(-(((self.xx - (self.cx - self.rx * 0.93)) / (self.rx * 0.09)) ** 2 +
                       ((self.yy - (self.cy + self.ry * 0.12)) / (self.ry * 0.28)) ** 2))
        col = col * (1 - car[..., None]) + np.array([0.25, 0.25, 0.75], np.float32) * car[..., None]
        return np.clip(col, 0, 1).astype(np.float32)

    def _branch(self, img, x, y, heading, length, width, depth):
        r = self.rng
        step = 2.0
        for _ in range(int(length / step)):
            heading += r.normal(0, 0.28)
            nx, ny = x + np.cos(heading) * step, y + np.sin(heading) * step
            cv2.line(img, (int(x * 4), int(y * 4)), (int(nx * 4), int(ny * 4)),
                     float(min(1.0, 0.35 + width * 0.35)), max(1, int(round(width))),
                     cv2.LINE_AA, shift=2)
            x, y = nx, ny
            width = max(0.6, width * 0.985)
            if depth < 4 and r.random() < 0.06:
                self._branch(img, x, y, heading + r.choice([-1, 1]) * r.uniform(0.5, 1.1),
                             length * r.uniform(0.25, 0.5), width * 0.65, depth + 1)

    def _make_iris(self, size):
        """Built in polar space (angle x radius), then wrapped into a disc."""
        r = self.rng
        T, R = 1440, size // 2
        rad = np.linspace(0, 1, R, dtype=np.float32)[None, :]
        ang_i = np.arange(T)[:, None]

        def ring_noise(n):
            return cv2.resize(r.random((1, n)).astype(np.float32), (T, 1),
                              interpolation=cv2.INTER_CUBIC)[0][:, None]

        def fibres(freq, wiggle):
            base = ring_noise(freq)[:, 0]
            warp = (np.sin(rad * r.uniform(5, 11) + r.uniform(0, 6.3)) * wiggle +
                    rad * r.uniform(-30, 30))
            return base[(ang_i + warp.astype(np.int32)) % T]

        f = 0.45 * fibres(180, 10) + 0.30 * fibres(420, 6) + 0.25 * fibres(900, 3)
        f = (f - f.min()) / (f.max() - f.min())
        f = np.clip((f - 0.25) * 1.6, 0, 1)
        crypts = np.zeros((T, R), np.float32)                     # dark lacunae
        for _ in range(140):
            ca, cr = r.integers(0, T), r.uniform(0.35, 0.85) * R
            cv2.ellipse(crypts, (int(cr), int(ca)), (int(r.uniform(3, 10)), int(r.uniform(6, 24))),
                        0, 0, 360, 1.0, -1)
        crypts = cv2.GaussianBlur(crypts, (0, 0), 2.5)
        coll_r = 0.47 + 0.05 * ring_noise(40)                     # collarette
        coll = np.exp(-((rad - coll_r) / 0.035) ** 2)
        pup_r = 0.30 + 0.012 * ring_noise(60)                     # ragged pupil edge
        pupil = np.clip((pup_r - rad) / 0.015, 0, 1)
        ruff = np.exp(-((rad - pup_r - 0.02) / 0.02) ** 2)

        light = f * 0.85 + coll * 0.55 - crypts * 0.6
        light *= np.clip(1.05 - rad * 0.35, 0, 1)
        limbal = np.clip((rad - 0.82) / 0.18, 0, 1) ** 1.4        # dark outer ring
        light = np.clip(light * (1 - limbal * 0.92), 0, 1.3)

        # Pale, bloodshot cream between the fibres; the fibres are hot crimson.
        cream = np.array([0.62, 0.68, 0.92], np.float32)
        red = np.array([0.10, 0.06, 0.88], np.float32)
        deep = np.array([0.04, 0.02, 0.30], np.float32)
        fib = np.clip(f * 1.3 + coll * 0.4, 0, 1)[..., None]
        col = cream * (1 - fib) + red * fib
        col = col * (1 - np.clip(crypts * 0.9, 0, 0.85))[..., None] + deep * np.clip(crypts * 0.9, 0, 0.85)[..., None]
        col = col * (1 - limbal[..., None] * 0.9) + deep * 0.3 * limbal[..., None]
        col = col * (0.75 + 0.35 * np.clip(1.1 - rad, 0, 1))[..., None]
        col = col * (1 - ruff[..., None] * 0.7)
        col = col * (1 - pupil[..., None]) + np.array([0.02, 0.01, 0.03], np.float32) * pupil[..., None]

        polar = np.clip(col, 0, 1).astype(np.float32)
        # Wrap polar -> disc with an explicit lookup
        c = (size - 1) / 2
        yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
        dx, dy = xx - c, yy - c
        dist = np.sqrt(dx * dx + dy * dy)
        map_r = np.clip(dist / (size / 2) * (R - 1), 0, R - 1).astype(np.float32)
        map_t = ((np.arctan2(dy, dx) % (2 * np.pi)) / (2 * np.pi) * T).astype(np.float32)
        cart = cv2.remap(polar, map_r, map_t, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        alpha = np.clip((size / 2 - dist) / 1.5, 0, 1).astype(np.float32)
        return cart, alpha

    # ---------------------------------------------------------- motion
    def update(self, target, dt):
        now = time.monotonic()
        if target is None:
            self.idle_t += dt
            t = self.idle_t
            # Restless: slow drift plus sudden darts
            goal = np.array([0.45 * np.sin(t * 0.6) + 0.25 * np.sign(np.sin(t * 0.37)),
                             0.25 * np.sin(t * 0.9 + 1)])
            stiffness = 30.0
        else:
            goal = np.array(target, float)
            stiffness = 140.0
        damping = 2 * np.sqrt(stiffness) * 0.8
        self.vel += (stiffness * (goal - self.gaze) - damping * self.vel) * dt
        self.gaze = np.clip(self.gaze + self.vel * dt, -1.1, 1.1)

        if self.blink_t is None and now >= self.next_blink:
            self.blink_t = now
        if self.blink_t is not None and now - self.blink_t > 0.24:
            self.blink_t = None
            self.next_blink = now + self.rng.uniform(2.5, 7.0)

        if self.glitch and now >= self.next_burst:
            self.burst_until = now + self.rng.uniform(0.08, 0.35)
            self.next_burst = now + self.rng.uniform(0.8, 3.0)
            self.jolt = self.rng.normal(0, 1, 2) * np.array([18, 6])
        self.jolt *= 0.8

    def _open(self):
        if self.blink_t is None:
            return 1.0
        p = (time.monotonic() - self.blink_t) / 0.24
        return float(np.clip(abs(1 - 2 * p), 0, 1)) ** 0.7

    # ---------------------------------------------------------- render
    def render(self, t):
        H, W = self.H, self.W
        burst = self.glitch and time.monotonic() < self.burst_until
        upper, lower = self.lids(self._open())

        # Eye opening mask, with a soft edge
        m = np.clip(np.minimum(self.yy - upper[None, :], lower[None, :] - self.yy) / 1.5, 0, 1)
        m *= (np.abs(self.nx) < 1)

        # Sclera + iris
        eye = self.sclera.copy()
        S = self.iris_size
        gx = self.cx + self.gaze[0] * self.rx * 0.55 + self.jolt[0]
        gy = self.cy + self.gaze[1] * self.ry * 0.50 + self.jolt[1]
        squash = 1 - 0.28 * min(1.0, abs(self.gaze[0]))           # eyeball turning
        sw = max(8, int(S * squash))
        iris = cv2.resize(self.iris, (sw, S), interpolation=cv2.INTER_LINEAR)
        ia = cv2.resize(self.iris_a, (sw, S), interpolation=cv2.INTER_LINEAR)
        x0, y0 = int(gx - sw / 2), int(gy - S / 2)
        xa, ya, xb, yb = max(0, x0), max(0, y0), min(W, x0 + sw), min(H, y0 + S)
        if xb > xa and yb > ya:
            sl = (slice(ya, yb), slice(xa, xb))
            a = ia[ya - y0:yb - y0, xa - x0:xb - x0, None]
            eye[sl] = eye[sl] * (1 - a) + iris[ya - y0:yb - y0, xa - x0:xb - x0] * a
            # Corneal reflection: a soft window and a pinpoint
            pr = S * 0.5
            spec = np.zeros((yb - ya, xb - xa), np.float32)
            hx, hy = int(gx - pr * 0.32 * squash) - xa, int(gy - pr * 0.38) - ya
            cv2.ellipse(spec, (hx, hy), (int(pr * 0.13), int(pr * 0.09)), -25, 0, 360, 1.0, -1)
            cv2.circle(spec, (int(gx + pr * 0.22 * squash) - xa, int(gy + pr * 0.25) - ya),
                       max(1, int(pr * 0.035)), 0.8, -1)
            spec = cv2.GaussianBlur(spec, (0, 0), 1.6)
            eye[sl] = eye[sl] + spec[..., None] * 0.85 * a

        # Shadow cast by the upper lid; wet line on the lower lid
        lid_shadow = np.clip((self.yy - upper[None, :]) / (self.ry * 0.45), 0, 1) ** 0.6
        eye *= (0.25 + 0.75 * lid_shadow)[..., None]
        wet = np.exp(-((lower[None, :] - self.yy) / 1.8) ** 2) * (np.abs(self.nx) < 0.9)
        eye += wet[..., None] * np.array([0.35, 0.35, 0.55], np.float32)

        img = self.skin * (1 - m[..., None]) + eye * m[..., None]
        for line, thick, keep in ((upper, 1.4, 0.02), (lower, 1.0, 0.05)):   # lid margins
            band = np.exp(-((self.yy - line[None, :]) / thick) ** 2) * (np.abs(self.nx) < 1.0)
            img *= (1 - band * (1 - keep))[..., None]
        for i in range(70):                                                   # lashes
            u = -0.95 + 1.9 * (i + 0.5) / 70
            x = self.cx + u * self.rx
            y = upper[int(np.clip(x, 0, W - 1))]
            ang = -np.pi / 2 - u * 0.9 + 0.15 * np.sin(i * 7.1)
            L = (14 + 10 * np.sin(i * 3.3) ** 2) * (1 - 0.5 * u * u) * (W / 960)
            cv2.line(img, (int(x), int(y)), (int(x + np.cos(ang) * L), int(y + np.sin(ang) * L)),
                     (0.02, 0.01, 0.04), 1, cv2.LINE_AA)

        return self._print(img, m, burst)

    def _print(self, img, mask, burst):
        cw, ch, gw, gh = self.cw, self.ch, self.gw, self.gh
        rng = self.rng
        cells = cv2.resize(img, (gw, gh), interpolation=cv2.INTER_AREA)
        inside = cv2.resize(mask, (gw, gh), interpolation=cv2.INTER_AREA)

        lum = 0.55 * cells.max(axis=2) + 0.45 * cells.mean(axis=2)
        # Dark skin falls away to black so the glyphs cluster; the eye itself
        # stays mid-density so the letters do not wash it out to white.
        lv_out = np.clip((lum - 0.07) * 1.5, 0, 1) ** 1.2
        lv_in = np.clip(lum * 0.95, 0, 0.85) ** 0.9
        lv = lv_out * (1 - inside) + lv_in * inside
        level = np.clip((lv * (self.atlas.levels - 1)).round().astype(np.int32), 0,
                        self.atlas.levels - 1)

        # Shimmer: each cell re-picks among same-brightness glyphs now and then
        flip = rng.random((gh, gw)) < 0.06
        self.cell_pick[flip] = rng.integers(0, self.atlas.table.shape[1], flip.sum())
        glyph = self.atlas.table[level, self.cell_pick]

        # Glyph colour, brightened so even dark cells show faint red letters
        col = cells / np.maximum(lum, 0.05)[..., None] * (0.25 + 0.95 * lv[..., None])
        col = np.clip(col, 0, 1.2)

        # Data rain: a few background columns of falling digits
        self.rain = (self.rain + self.rain_speed * 0.033) % (gh + 20)
        tail = self.rain[None, :] - np.arange(gh)[:, None]
        rain = (tail >= 0) & (tail < 10) & (self.rain_speed[None, :] > 0) & (inside < 0.2)
        if rain.any():
            glyph[rain] = rng.choice(self.atlas.digits, rain.sum())
            fade = np.clip(1 - tail / 10, 0, 1)[..., None]
            col = np.where(rain[..., None],
                           np.maximum(col, np.array([0.35, 0.3, 1.0]) * fade), col)

        if self.glitch:
            # Constant low-level corruption
            k = rng.random((gh, gw)) < 0.012
            glyph[k] = rng.choice(self.atlas.hot, k.sum())
            col[k] = (0.9, 0.9, 1.0)
            if burst:
                # Blocks of scrambled glyphs and torn rows
                for _ in range(rng.integers(3, 9)):
                    y0, x0 = rng.integers(0, gh - 2), rng.integers(0, gw - 4)
                    blk = (slice(y0, y0 + rng.integers(1, 5)), slice(x0, x0 + rng.integers(4, 40)))
                    glyph[blk] = rng.choice(self.atlas.hot, glyph[blk].shape)
                    col[blk] = ((1, 1, 1), (1, 0.9, 0.3), (0.2, 0.1, 1))[rng.integers(0, 3)]
                for _ in range(rng.integers(2, 6)):
                    y0, bh, s = rng.integers(0, gh - 3), rng.integers(1, 4), rng.integers(-12, 12)
                    glyph[y0:y0 + bh] = np.roll(glyph[y0:y0 + bh], s, axis=1)
                    col[y0:y0 + bh] = np.roll(col[y0:y0 + bh], s, axis=1)

        # Paint glyph tiles
        tiles = self.atlas.tiles[glyph]                                   # gh, gw, ch, cw
        ink = tiles.transpose(0, 2, 1, 3).reshape(gh * ch, gw * cw)
        col_img = cv2.resize(col.astype(np.float32), (gw * cw, gh * ch),
                             interpolation=cv2.INTER_NEAREST)
        printed = col_img * ink[..., None]

        # Inside the eye keep a ghost of the real picture under the letters so it
        # reads as deep and detailed; outside it is all glyphs.
        size = (gw * cw, gh * ch)
        ins = cv2.resize(inside, size, interpolation=cv2.INTER_LINEAR)[..., None]
        under = cv2.resize(img, size, interpolation=cv2.INTER_LINEAR)
        out = under * (0.55 * ins + 0.05) + printed * (1.05 - 0.35 * ins)

        if self.glitch:
            k = 2 + (6 if burst else 0)                                   # RGB split
            out[..., 2] = np.roll(out[..., 2], k, axis=1)
            out[..., 0] = np.roll(out[..., 0], -k // 2, axis=1)
            if burst:
                for _ in range(rng.integers(1, 4)):
                    y = rng.integers(0, out.shape[0] - 30)
                    hh = rng.integers(4, 30)
                    out[y:y + hh] = np.roll(out[y:y + hh], rng.integers(-60, 60), axis=1)
        out = (np.clip(out, 0, 1) * 255).astype(np.uint8)
        out[1::2] = (out[1::2].astype(np.uint16) * 215 >> 8).astype(np.uint8)   # scanlines
        if out.shape[:2] != (self.h, self.w):
            out = cv2.copyMakeBorder(out, 0, self.h - out.shape[0], 0, self.w - out.shape[1],
                                     cv2.BORDER_CONSTANT, value=0)
        return out


# ==========================================================================
# Side panel
# ==========================================================================

def put(img, text, org, scale=0.45, color=TEXT, thick=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def draw_panel(width, height, hs: HandState, render_fps=0.0, demo=False):
    panel = np.full((height, width, 3), PANEL_BG, np.uint8)
    pad = 18
    put(panel, "HAND SIGNAL", (pad, 44), 0.55, TEXT, 1)

    pw = width - 2 * pad
    ph = int(pw * 0.75)
    py0 = 66
    if hs.preview is not None:
        g = cv2.cvtColor(cv2.resize(hs.preview, (pw, ph), interpolation=cv2.INTER_AREA),
                         cv2.COLOR_BGR2GRAY)
        view = cv2.cvtColor(cv2.convertScaleAbs(g, alpha=1.15, beta=-10), cv2.COLOR_GRAY2BGR)
    else:
        view = np.zeros((ph, pw, 3), np.uint8)
        put(view, "mouse mode" if demo else "no camera", (10, ph // 2), 0.45, DIM)

    l, t, r, b = BOX
    cv2.rectangle(view, (int(l * pw), int(t * ph)), (int(r * pw), int(b * ph)),
                  (235, 235, 235), 1, cv2.LINE_AA)
    if hs.landmarks is not None:
        pts = np.array([(int(x * pw), int(y * ph)) for x, y in hs.landmarks], np.int32)
        for a, bb in HAND_LINES:
            cv2.line(view, tuple(pts[a]), tuple(pts[bb]), (255, 255, 255), 1, cv2.LINE_AA)
        for p in pts:
            cv2.circle(view, tuple(p), 2, CRIMSON, -1, cv2.LINE_AA)
    if hs.palm is not None:
        cv2.circle(view, (int(hs.palm[0] * pw), int(hs.palm[1] * ph)), 6, PINK, 1, cv2.LINE_AA)
    panel[py0:py0 + ph, pad:pad + pw] = view

    y = py0 + ph + 28
    cv2.circle(panel, (pad + 5, y - 5), 5, CRIMSON if hs.target is not None else (70, 70, 80),
               -1, cv2.LINE_AA)
    put(panel, hs.status, (pad + 18, y), 0.5, TEXT)
    y += 14
    cv2.line(panel, (pad, y), (width - pad, y), (60, 50, 60), 1)

    def pair(p, pct=False):
        if p is None:
            return "--"
        return f"{p[0] * 100:.0f}%, {p[1] * 100:.0f}%" if pct else f"{p[0]:+.2f}, {p[1]:+.2f}"

    rows = [
        ("Palm X, Y", pair(hs.palm, True)),
        ("Gaze target X, Y", pair(hs.target)),
        ("Landmarks", str(len(hs.landmarks)) if hs.landmarks else "0"),
        ("Camera", f"{hs.cam_fps:.1f} fps"),
        ("Tracking rate", f"{hs.fps:.1f} fps"),
        ("Model time", f"{hs.model_ms:.1f} ms"),
        ("Render", f"{render_fps:.1f} fps"),
    ]
    y += 26
    for k, v in rows:
        put(panel, k, (pad, y), 0.42, DIM)
        put(panel, v, (int(width * 0.58), y), 0.42, TEXT)
        y += 22

    put(panel, "Q / Esc quit   G glitch   F fullscreen", (pad, height - 16), 0.36, DIM)
    return panel


# ==========================================================================
# Main loop
# ==========================================================================

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--camera", type=int, default=0, help="webcam index (default 0)")
    ap.add_argument("--cam-width", type=int, default=640, help="capture width (default 640)")
    ap.add_argument("--cam-height", type=int, default=480, help="capture height (default 480)")
    ap.add_argument("--cam-fps", type=int, default=60, help="requested camera fps (default 60)")
    ap.add_argument("--track-width", type=int, default=320,
                    help="width the hand model sees; lower is faster (default 320)")
    ap.add_argument("--width", type=int, default=1280, help="window width")
    ap.add_argument("--height", type=int, default=640, help="window height")
    ap.add_argument("--cell", default="6x10",
                    help="character cell size WxH; smaller = more detail (default 6x10)")
    ap.add_argument("--demo", action="store_true", help="no webcam: steer the eye with the mouse")
    ap.add_argument("--no-glitch", action="store_true", help="turn off glitch effects")
    ap.add_argument("--fullscreen", action="store_true")
    ap.add_argument("--model", default=MODEL_PATH, help="path to hand_landmarker.task")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cw, ch = (int(v) for v in args.cell.lower().split("x"))

    panel_w = max(280, int(args.width * 0.24))
    eye_w = args.width - panel_w
    eye = CrimsonEye(eye_w, args.height, cell=(cw, ch), glitch=not args.no_glitch)

    win = "Hand Signal"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, args.width, args.height)
    if args.fullscreen:
        cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    camera = tracker = None
    mouse = {"pos": None}
    if args.demo:
        def on_mouse(event, x, y, flags, param):
            if x < eye_w:
                mouse["pos"] = (float(np.clip(2 * x / eye_w - 1, -1, 1)),
                                float(np.clip(2 * y / args.height - 1, -1, 1)))
        cv2.setMouseCallback(win, on_mouse)
    else:
        camera = Camera(args.camera, args.cam_width, args.cam_height, args.cam_fps)
        camera.start()
        tracker = Tracker(camera, args.model, args.track_width)
        tracker.start()

    last = time.monotonic()
    frame_stamps = deque(maxlen=30)
    fullscreen = args.fullscreen
    while True:
        now = time.monotonic()
        dt = min(0.05, now - last)
        last = now
        frame_stamps.append(now)

        if tracker is not None:
            hs = tracker.snapshot()
        else:
            p = mouse["pos"]
            hs = HandState(status="Mouse steering" if p else "Move mouse over eye", target=p,
                           palm=None if p is None else ((p[0] + 1) / 2, (p[1] + 1) / 2))

        eye.update(hs.target, dt)
        frame = np.hstack([eye.render(now),
                           draw_panel(panel_w, args.height, hs, ema_fps(frame_stamps), args.demo)])
        cv2.imshow(win, frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")):
            break
        if key == ord("g"):
            eye.glitch = not eye.glitch
        if key == ord("f"):
            fullscreen = not fullscreen
            cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN,
                                  cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
        try:
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
        except cv2.error:
            break

    for th in (tracker, camera):
        if th is not None:
            th.running = False
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
