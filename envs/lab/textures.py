"""Procedural textures (floor, wood, ceiling, posters, screens). Drawn once into assets/lab_tex."""
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from ..utils.sim import ASSETS

DIR = os.path.join(ASSETS, "lab_tex")


def _noise(r, h, w, sx, sy):
    im = Image.fromarray((r.random((max(2, h // sy), max(2, w // sx))) * 255).astype("uint8")).resize((w, h), Image.BICUBIC)
    return np.asarray(im, float) / 255 - .5


def vinyl(r, c):
    a = np.ones((512, 512, 3)) * c + _noise(r, 512, 512, 3, 3)[..., None] * .05 + _noise(r, 512, 512, 60, 60)[..., None] * .03
    a[r.random((512, 512)) < .012] *= .88
    a[:2] *= .86; a[:, :2] *= .86
    return a


def wood(r, c):
    g = _noise(r, 512, 512, 6, 256) * .10 + _noise(r, 512, 512, 24, 512) * .10 + _noise(r, 512, 512, 2, 90) * .05
    return np.ones((512, 512, 3)) * c * (1 + g[..., None])


def ceiling(r, c):
    a = np.ones((512, 512, 3)) * .93 + _noise(r, 512, 512, 2, 2)[..., None] * .05
    a[r.random((512, 512)) < .02] *= .85
    a[:9] = .80; a[:, :9] = .80; a[9:12] = .66; a[:, 9:12] = .66
    return a


def _canvas(w, h, bg):
    im = Image.new("RGB", (w, h), bg)
    return im, ImageDraw.Draw(im)


def _lines(d, r, x, y, w, n, step, c=(90, 95, 100), t=3):
    for i in range(n):
        d.rectangle([x, y + i * step, x + w * r.uniform(.6, 1), y + i * step + t], fill=c)


def poster(r, c):
    im, d = _canvas(512, 720, (250, 250, 248))
    col = tuple(int(v * 255) for v in c)
    d.rectangle([0, 0, 512, 92], fill=col); _lines(d, r, 40, 26, 420, 2, 26, (255, 255, 255), 9)
    for i, (x, y) in enumerate([(24, 112), (268, 112), (24, 312), (268, 312), (24, 512), (268, 512)]):
        d.rectangle([x, y, x + 130, y + 8], fill=col)
        if i % 3 == 0:
            _lines(d, r, x, y + 22, 215, 12, 13)
        elif i % 3 == 1:
            for k in range(6):
                h = r.uniform(30, 130); d.rectangle([x + 10 + k * 34, y + 165 - h, x + 34 + k * 34, y + 165], fill=[col, (225, 140, 60), (90, 150, 120)][k % 3])
            d.line([x, y + 166, x + 215, y + 166], fill=(60, 60, 60), width=2)
        else:
            for k in range(26):
                u, v, q = r.uniform(10, 200), r.uniform(28, 160), r.uniform(5, 13)
                d.ellipse([x + u - q, y + v - q, x + u + q, y + v + q], fill=(196, 160, 205), outline=(120, 70, 140))
    return np.asarray(im, float) / 255


def notice(r, c):
    im, d = _canvas(256, 360, (252, 252, 250))
    d.polygon([(128, 24), (190, 128), (66, 128)], fill=(248, 200, 20), outline=(20, 20, 20)); d.rectangle([123, 62, 133, 100], fill=(20, 20, 20)); d.ellipse([122, 106, 134, 118], fill=(20, 20, 20))
    _lines(d, r, 30, 156, 196, 11, 17)
    return np.asarray(im, float) / 255


def whiteboard(r, c):
    im, d = _canvas(1024, 640, (247, 249, 249))
    pens = [(30, 60, 150), (180, 40, 40), (30, 120, 70), (40, 40, 40)]
    for k in range(9):
        x, y, p = 50 + (k % 3) * 330, 50 + (k // 3) * 195, pens[r.integers(4)]
        if k % 4 == 1:
            d.arc([x, y, x + 130, y + 130], 0, 330, fill=p, width=5); d.arc([x + 26, y + 26, x + 104, y + 104], 200, 300, fill=pens[1], width=7)
        elif k % 4 == 3:
            d.line([x, y + 130, x + 220, y + 130], fill=p, width=4); d.line([x, y, x, y + 130], fill=p, width=4)
            d.line([(x + i * 11, y + 124 - 105 / (1 + np.exp(-(i - 10) / 2))) for i in range(20)], fill=pens[1], width=4)
        else:
            for i in range(6):
                X = np.arange(0, r.uniform(110, 250), 7)
                d.line([(x + a, y + i * 25 + r.uniform(-6, 6)) for a in X], fill=p, width=3)
    return np.asarray(im, float) / 255


def screen(r, c):
    im, d = _canvas(640, 400, (22, 30, 42))
    d.rectangle([0, 0, 640, 26], fill=(48, 66, 92)); d.rectangle([0, 26, 130, 400], fill=(33, 43, 59)); _lines(d, r, 14, 44, 100, 12, 26, (130, 150, 175), 5)
    for k, p in enumerate([(90, 220, 140), (240, 170, 70), (100, 170, 250), (230, 100, 130), (190, 140, 240)]):
        d.line([(150 + i * 9.4, 355 - 290 / (1 + np.exp(-(i - 22 - k * 4) / 3))) for i in range(50)], fill=p, width=3)
    d.line([146, 360, 625, 360], fill=(150, 160, 175), width=2); d.line([146, 40, 146, 360], fill=(150, 160, 175), width=2)
    return np.asarray(im, float) / 255


def cells(r, c):
    im, d = _canvas(640, 400, (222, 228, 240))
    for _ in range(150):
        x, y, q = r.uniform(0, 640), r.uniform(0, 400), r.uniform(10, 20)
        d.ellipse([x - q, y - q, x + q, y + q], fill=(178, 168, 214), outline=(120, 106, 178), width=2); d.ellipse([x - q / 3, y - q / 3, x + q / 3, y + q / 3], fill=(120, 90, 170))
    return np.asarray(im.filter(ImageFilter.GaussianBlur(.8)), float) / 255


def sky(r, c):
    y = np.linspace(0, 1, 256)[:, None, None]
    a = np.array([.66, .80, .95]) * (1 - y) + np.array([.95, .97, .99]) * y
    a = np.repeat(a, 256, 1) + np.clip(_noise(r, 256, 256, 50, 24), 0, 1)[..., None] * .25
    h = 205 + (_noise(r, 256, 256, 14, 256)[0] * 34)
    for x in range(256):
        a[int(h[x]):, x] = np.array([.36, .48, .33]) * (1 + .15 * r.random())
    return a


def label(r, c):
    im, d = _canvas(128, 96, (250, 250, 246)); d.rectangle([0, 0, 128, 22], fill=tuple(int(v * 255) for v in c)); _lines(d, r, 12, 34, 100, 4, 14)
    return np.asarray(im, float) / 255


def make(kind, c=(.5, .5, .5), seed=0):
    os.makedirs(DIR, exist_ok=True)
    f = os.path.join(DIR, f"{kind}_{''.join('%02x' % int(255 * v) for v in c)}_{seed}.png")
    if not os.path.exists(f):
        a = globals()[kind](np.random.default_rng(seed), np.array(c, float))
        t = f + f".{os.getpid()}.tmp"
        Image.fromarray((np.clip(a, 0, 1) * 255).astype("uint8")).save(t, "PNG"); os.replace(t, f)
    return f
