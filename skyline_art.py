"""Drawn dusk scenes of Kadıköy and Üsküdar with one glowing object.

Used whenever no AI image is available, so a post never goes out on a plain background.
Needs no network, quota or key, and always looks the same way for the same input.
"""

from __future__ import annotations

import math
import random
import re
from typing import Callable, Iterable

from PIL import Image, ImageChops, ImageDraw, ImageFilter

from text_case import turkish_lower

Color = tuple[int, int, int]
SKY: tuple[tuple[float, Color], ...] = (
    (0.0, (7, 18, 48)),
    (0.4, (20, 52, 104)),
    (0.68, (62, 98, 148)),
    (0.86, (196, 138, 134)),
    (1.0, (255, 190, 128)),
)
DARK: Color = (13, 25, 54)
DARK_SOFT: Color = (24, 42, 80)
WINDOW: Color = (255, 205, 124)
GLASS: Color = (178, 218, 255)
RED: Color = (225, 38, 48)


def _mix(a: Color, b: Color, t: float) -> Color:
    return tuple(round(a[i] + (b[i] - a[i]) * t) for i in range(3))  # type: ignore[return-value]


def _sky_color(t: float) -> Color:
    for (start, first), (end, second) in zip(SKY, SKY[1:]):
        if t <= end:
            return _mix(first, second, (t - start) / (end - start))
    return SKY[-1][1]


def _add_glow(image: Image.Image, light: Image.Image, radius: float, strength: float) -> Image.Image:
    glow = light.filter(ImageFilter.GaussianBlur(radius)).point(lambda value: min(255, int(value * strength)))
    return ImageChops.screen(image, glow)


# ---------------------------------------------------------------- landmarks
# Each one draws at centre x, standing on the horizon y, with u = frame width.

def _windows(d: ImageDraw.ImageDraw, x0: float, y0: float, x1: float, y1: float, cols: int, rows: int, rng, lit=0.75) -> None:
    cw, ch = (x1 - x0) / cols, (y1 - y0) / rows
    for r in range(rows):
        for c in range(cols):
            x, y = x0 + (c + 0.3) * cw, y0 + (r + 0.22) * ch
            color = WINDOW if rng.random() < lit else (54, 72, 112)
            d.rounded_rectangle([x, y, x + cw * 0.4, y + ch * 0.56], radius=cw * 0.18, fill=color)


def _maidens_tower(d, x, y, u, rng) -> None:
    d.ellipse([x - 0.17 * u, y - 0.016 * u, x + 0.17 * u, y + 0.03 * u], fill=DARK)
    d.rectangle([x - 0.13 * u, y - 0.03 * u, x + 0.13 * u, y + 0.004 * u], fill=_mix(DARK, DARK_SOFT, 0.5))
    d.rectangle([x - 0.115 * u, y - 0.075 * u, x - 0.035 * u, y - 0.03 * u], fill=DARK_SOFT)
    d.polygon([(x - 0.125 * u, y - 0.075 * u), (x - 0.075 * u, y - 0.1 * u), (x - 0.025 * u, y - 0.075 * u)], fill=DARK)
    _windows(d, x - 0.112 * u, y - 0.07 * u, x - 0.04 * u, y - 0.034 * u, 3, 1, rng, 1)
    w = 0.04 * u
    d.rectangle([x - w, y - 0.17 * u, x + w, y - 0.03 * u], fill=DARK_SOFT)
    d.rectangle([x + w * 0.35, y - 0.17 * u, x + w, y - 0.03 * u], fill=_mix(DARK_SOFT, DARK, 0.6))
    _windows(d, x - w * 0.7, y - 0.155 * u, x + w * 0.7, y - 0.045 * u, 2, 3, rng, 0.9)
    d.rectangle([x - w * 1.3, y - 0.18 * u, x + w * 1.3, y - 0.17 * u], fill=DARK)
    d.rectangle([x - w * 0.72, y - 0.225 * u, x + w * 0.72, y - 0.18 * u], fill=DARK_SOFT)
    _windows(d, x - w * 0.66, y - 0.221 * u, x + w * 0.66, y - 0.183 * u, 3, 1, rng, 1)
    d.rectangle([x - w * 0.86, y - 0.231 * u, x + w * 0.86, y - 0.224 * u], fill=DARK)
    d.pieslice([x - w * 0.74, y - 0.262 * u, x + w * 0.74, y - 0.2 * u], 180, 360, fill=DARK)
    d.rectangle([x - w * 0.24, y - 0.282 * u, x + w * 0.24, y - 0.258 * u], fill=DARK_SOFT)
    d.polygon([(x - w * 0.32, y - 0.281 * u), (x, y - 0.355 * u), (x + w * 0.32, y - 0.281 * u)], fill=DARK)


def _haydarpasa(d, x, y, u, rng) -> None:
    half, top = 0.21 * u, y - 0.125 * u
    d.rectangle([x - 0.27 * u, y - 0.012 * u, x + 0.27 * u, y + 0.012 * u], fill=DARK)
    d.rectangle([x - half, top, x + half, y], fill=DARK_SOFT)
    d.polygon([(x - half, top), (x - half * 0.88, top - 0.055 * u), (x + half * 0.88, top - 0.055 * u), (x + half, top)], fill=DARK)
    _windows(d, x - half * 0.8, top + 0.008 * u, x + half * 0.8, y - 0.012 * u, 11, 3, rng)
    d.polygon([(x - 0.055 * u, top), (x - 0.055 * u, top - 0.05 * u), (x, top - 0.085 * u), (x + 0.055 * u, top - 0.05 * u), (x + 0.055 * u, top)], fill=DARK_SOFT)
    d.ellipse([x - 0.019 * u, top - 0.052 * u, x + 0.019 * u, top - 0.014 * u], fill=WINDOW)
    for side in (-1, 1):
        cx, r = x + side * half, 0.036 * u
        d.rectangle([cx - r, top - 0.03 * u, cx + r, y], fill=_mix(DARK_SOFT, (60, 84, 130), 0.35))
        d.polygon([(cx - r * 1.18, top - 0.03 * u), (cx, top - 0.14 * u), (cx + r * 1.18, top - 0.03 * u)], fill=DARK)
        d.line([(cx, top - 0.14 * u), (cx, top - 0.165 * u)], fill=DARK, width=max(2, int(0.003 * u)))
        _windows(d, cx - r * 0.8, top - 0.022 * u, cx + r * 0.8, y - 0.012 * u, 2, 4, rng)


def _bridge(d, x, y, u, rng) -> None:
    deck, towers = y - 0.085 * u, (0.2 * u, 0.86 * u)
    top, line = y - 0.33 * u, max(2, int(0.0028 * u))
    low = deck - 0.02 * u
    d.rectangle([-1, deck, u + 1, deck + 0.012 * u], fill=DARK)
    left, right = towers

    def cable(px: float) -> float:
        if left <= px <= right:
            t = (px - left) / (right - left) * 2 - 1
            return low - (low - top) * t * t
        edge, tower = (0, left) if px < left else (u, right)
        return top + (deck - top) * min(1.0, abs(px - tower) / max(1.0, abs(edge - tower) * 1.6))

    step = 0.022 * u
    px = 0.0
    points = []
    while px <= u + step:
        points.append((px, cable(px)))
        d.line([(px, cable(px)), (px, deck)], fill=(74, 98, 146), width=max(1, line // 2))
        px += step
    d.line(points, fill=(112, 140, 190), width=line, joint="curve")
    for tower in towers:
        for offset in (-0.016 * u, 0.012 * u):
            d.rectangle([tower + offset, top - 0.012 * u, tower + offset + 0.007 * u, y + 0.006 * u], fill=DARK)
        for level in (0.0, 0.33, 0.66):
            beam = top + (deck - top) * level
            d.rectangle([tower - 0.016 * u, beam, tower + 0.019 * u, beam + 0.009 * u], fill=DARK)
        d.ellipse([tower - 0.004 * u, top - 0.022 * u, tower + 0.008 * u, top - 0.01 * u], fill=RED)
    for index, (cx, cy) in enumerate(points):
        if index % 2 == 0:
            r = 0.0036 * u
            d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(196, 222, 255))
            d.ellipse([cx - r, deck - r, cx + r, deck + r], fill=WINDOW)


def _mosque(d, x, y, u, rng) -> None:
    d.rectangle([x - 0.26 * u, y - 0.03 * u, x + 0.26 * u, y + 0.008 * u], fill=DARK)

    def dome(cx: float, base: float, r: float, color: Color) -> None:
        d.pieslice([cx - r, base - r * 0.92, cx + r, base + r * 0.92], 180, 360, fill=color)
        d.line([(cx, base - r * 0.9), (cx, base - r * 1.2)], fill=color, width=max(2, int(0.003 * u)))

    d.rectangle([x - 0.15 * u, y - 0.085 * u, x + 0.15 * u, y], fill=DARK_SOFT)
    for offset, r in ((-0.115, 0.042), (0.115, 0.042)):
        dome(x + offset * u, y - 0.083 * u, r * u, DARK)
    d.rectangle([x - 0.088 * u, y - 0.128 * u, x + 0.088 * u, y - 0.05 * u], fill=DARK_SOFT)
    for offset in (-0.056, 0.056):
        dome(x + offset * u, y - 0.12 * u, 0.045 * u, DARK)
    dome(x, y - 0.13 * u, 0.083 * u, DARK)
    _windows(d, x - 0.14 * u, y - 0.074 * u, x + 0.14 * u, y - 0.044 * u, 11, 1, rng, 1)
    _windows(d, x - 0.13 * u, y - 0.036 * u, x + 0.13 * u, y - 0.006 * u, 9, 1, rng, 1)
    for offset in (-0.2, 0.2):
        cx, w = x + offset * u, 0.0085 * u
        d.rectangle([cx - w, y - 0.27 * u, cx + w, y], fill=DARK_SOFT)
        for level in (0.14, 0.215):
            d.rectangle([cx - w * 1.8, y - level * u, cx + w * 1.8, y - (level - 0.009) * u], fill=DARK)
            d.rectangle([cx - w * 1.4, y - (level + 0.004) * u, cx + w * 1.4, y - level * u], fill=WINDOW)
        d.polygon([(cx - w * 1.3, y - 0.27 * u), (cx, y - 0.345 * u), (cx + w * 1.3, y - 0.27 * u)], fill=DARK)


def _houses(d, x, y, u, rng) -> None:
    colors: tuple[Color, ...] = ((122, 58, 66), (52, 88, 124), (168, 118, 78), (66, 104, 104), (134, 82, 108), (92, 92, 132))
    px, index = -0.02 * u, rng.randrange(6)
    while px < u:
        w = (0.115 + rng.random() * 0.035) * u
        h = (0.17 + rng.random() * 0.06) * u
        color = _mix(colors[index % 6], DARK, 0.3)
        d.rectangle([px, y - h, px + w, y + 0.006 * u], fill=color)
        d.polygon([(px - 0.006 * u, y - h), (px + w / 2, y - h - 0.045 * u), (px + w + 0.006 * u, y - h)], fill=DARK)
        bay0, bay1 = px + w * 0.2, px + w * 0.8
        d.rectangle([bay0, y - h * 0.86, bay1, y - h * 0.34], fill=_mix(color, (255, 255, 255), 0.1))
        d.rectangle([bay0 - 0.004 * u, y - h * 0.35, bay1 + 0.004 * u, y - h * 0.31], fill=DARK)
        _windows(d, bay0, y - h * 0.84, bay1, y - h * 0.36, 3, 2, rng, 0.8)
        _windows(d, px + w * 0.1, y - h * 0.27, px + w * 0.9, y - h * 0.02, 3, 1, rng, 0.9)
        px, index = px + w + 0.003 * u, index + 1


def _lighthouse(d, x, y, u, rng) -> None:
    d.polygon([(x - 0.24 * u, y + 0.012 * u), (x - 0.12 * u, y - 0.03 * u), (x + 0.12 * u, y - 0.035 * u), (x + 0.34 * u, y + 0.012 * u)], fill=DARK)
    d.polygon([(x - 0.034 * u, y - 0.03 * u), (x - 0.021 * u, y - 0.225 * u), (x + 0.021 * u, y - 0.225 * u), (x + 0.034 * u, y - 0.03 * u)], fill=(176, 188, 214))
    d.polygon([(x + 0.008 * u, y - 0.03 * u), (x + 0.006 * u, y - 0.225 * u), (x + 0.021 * u, y - 0.225 * u), (x + 0.034 * u, y - 0.03 * u)], fill=(112, 128, 168))
    d.rectangle([x - 0.031 * u, y - 0.235 * u, x + 0.031 * u, y - 0.225 * u], fill=DARK)
    d.rectangle([x - 0.017 * u, y - 0.266 * u, x + 0.017 * u, y - 0.235 * u], fill=WINDOW)
    d.pieslice([x - 0.022 * u, y - 0.286 * u, x + 0.022 * u, y - 0.246 * u], 180, 360, fill=RED)
    d.rectangle([x + 0.05 * u, y - 0.09 * u, x + 0.16 * u, y - 0.03 * u], fill=DARK_SOFT)
    d.polygon([(x + 0.042 * u, y - 0.09 * u), (x + 0.105 * u, y - 0.125 * u), (x + 0.168 * u, y - 0.09 * u)], fill=DARK)
    _windows(d, x + 0.055 * u, y - 0.082 * u, x + 0.155 * u, y - 0.038 * u, 4, 1, rng, 1)


def _ferry(d, x, y, u) -> None:
    d.polygon([(x - 0.075 * u, y - 0.012 * u), (x + 0.085 * u, y - 0.012 * u), (x + 0.066 * u, y + 0.01 * u), (x - 0.064 * u, y + 0.01 * u)], fill=(16, 28, 56))
    d.rectangle([x - 0.062 * u, y - 0.029 * u, x + 0.062 * u, y - 0.012 * u], fill=(204, 212, 230))
    d.rectangle([x - 0.045 * u, y - 0.044 * u, x + 0.042 * u, y - 0.03 * u], fill=(176, 188, 214))
    for i in range(9):
        wx = x - 0.055 * u + i * 0.0128 * u
        d.rectangle([wx, y - 0.025 * u, wx + 0.007 * u, y - 0.017 * u], fill=WINDOW)
    d.rectangle([x - 0.01 * u, y - 0.063 * u, x + 0.008 * u, y - 0.043 * u], fill=(222, 172, 62))


LANDMARKS: dict[str, tuple[Callable, float]] = {
    "kiz-kulesi": (_maidens_tower, 0.74),
    "haydarpasa": (_haydarpasa, 0.7),
    "kuzguncuk": (_houses, 0.5),
    "kadikoy-iskele": (_haydarpasa, 0.72),
    "bogaz-koprusu": (_bridge, 0.5),
    "moda-tramvay": (_houses, 0.5),
    "uskudar-sahil": (_mosque, 0.7),
    "moda-sahil": (_lighthouse, 0.74),
    "camlica": (_bridge, 0.5),
    "fenerbahce": (_lighthouse, 0.72),
}


# ---------------------------------------------------------------- glowing objects
# Drawn on a transparent layer around (x, y); s is roughly half of the object's width.

def _glass(layer: Image.Image, points: list[tuple[float, float]], line: int, alpha: int = 78) -> None:
    piece = Image.new("RGBA", layer.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(piece)
    d.polygon(points, fill=(120, 178, 255, alpha))
    d.line([*points, points[0], points[1]], fill=(226, 242, 255, 255), width=line, joint="curve")
    layer.alpha_composite(piece)


def _round_box(x0: float, y0: float, x1: float, y1: float, r: float) -> list[tuple[float, float]]:
    points = []
    for cx, cy, start in ((x1 - r, y0 + r, -90), (x1 - r, y1 - r, 0), (x0 + r, y1 - r, 90), (x0 + r, y0 + r, 180)):
        for i in range(9):
            a = math.radians(start + i * 11.25)
            points.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return points


def _turn(points, x: float, y: float, degrees: float) -> list[tuple[float, float]]:
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return [(x + (px - x) * c - (py - y) * s, y + (px - x) * s + (py - y) * c) for px, py in points]


def _envelope(layer, x, y, s, line, tilt: float = -7) -> None:
    h = s * 0.66
    _glass(layer, _turn(_round_box(x - s, y - h, x + s, y + h, s * 0.1), x, y, tilt), line)
    d = ImageDraw.Draw(layer)
    for side in (-1, 1):
        d.line(_turn([(x + side * s * 0.93, y + h * 0.92), (x + side * s * 0.24, y + h * 0.02)], x, y, tilt), fill=(170, 208, 255, 190), width=max(2, line // 2))
    d.line(_turn([(x - s * 0.95, y - h * 0.9), (x, y + h * 0.22), (x + s * 0.95, y - h * 0.9)], x, y, tilt), fill=(236, 247, 255, 255), width=line, joint="curve")
    (cx, cy), r = _turn([(x, y + h * 0.2)], x, y, tilt)[0], s * 0.2
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(*RED, 255), outline=(255, 214, 210, 255), width=max(2, line // 2))
    d.line([(cx - r * 0.42, cy + r * 0.02), (cx - r * 0.1, cy + r * 0.36), (cx + r * 0.46, cy - r * 0.34)], fill=(255, 255, 255, 255), width=line, joint="curve")


def _pen(layer, x, y, s, line) -> None:
    d = ImageDraw.Draw(layer)
    curve = []
    for i in range(140):
        t = i / 139
        curve.append((x - s * 1.12 + t * s * 1.35, y + s * (0.74 + 0.26 * (1 - t) * math.sin(t * 15.5))))
    d.line(curve, fill=(255, 226, 168, 255), width=int(line * 1.4), joint="curve")
    tip = curve[-1]

    def at(px: float, py: float) -> tuple[float, float]:
        return _turn([(tip[0] + px * s, tip[1] - py * s)], tip[0], tip[1], 38)[0]

    _glass(layer, [at(-0.15, 0.42), at(0.15, 0.42), at(0.17, 1.62), at(0.1, 1.78), at(-0.1, 1.78), at(-0.17, 1.62)], line, 96)
    _glass(layer, [at(0, 0), at(0.14, 0.4), at(-0.14, 0.4)], line, 150)
    d.line([at(0, 0.04), at(0, 0.27)], fill=(255, 255, 255, 255), width=max(2, line // 2))
    d.line([at(-0.17, 1.12), at(0.17, 1.12)], fill=(*RED, 255), width=int(line * 1.8))


def _steps(layer, x, y, s, line) -> None:
    for i in range(4):
        cx, cy = x + (i - 1.5) * s * 0.58, y + (1.5 - i) * s * 0.42
        r = s * 0.25
        _glass(layer, _round_box(cx - r, cy - r, cx + r, cy + r, r * 0.34), line, 60 + 34 * i)
        d = ImageDraw.Draw(layer)
        if i < 3:
            for dot in range(3):
                t = 0.36 + dot * 0.14
                px, py, q = cx + s * 0.58 * t + r * 0.12, cy - s * 0.42 * t - r * 0.72, line * 0.7
                d.ellipse([px - q, py - q, px + q, py + q], fill=(214, 234, 255, 220))
        else:
            d.line([(cx - r * 0.45, cy), (cx - r * 0.1, cy + r * 0.36), (cx + r * 0.5, cy - r * 0.38)], fill=(255, 255, 255, 255), width=int(line * 1.6), joint="curve")


def _team(layer, x, y, s, line) -> None:
    d = ImageDraw.Draw(layer)
    nodes = [(x + s * 0.95 * math.cos(math.radians(a)), y + s * 0.8 * math.sin(math.radians(a))) for a in (-90, -18, 54, 126, 198)]
    for nx, ny in nodes:
        d.line([(x, y), (nx, ny)], fill=(150, 200, 255, 190), width=max(2, line // 2))
    d.line([*nodes, nodes[0]], fill=(120, 176, 246, 130), width=max(2, line // 2))
    for nx, ny in nodes:
        w, h = s * 0.22, s * 0.16
        _glass(layer, [(nx - w, ny - h), (nx - w * 0.2, ny - h), (nx, ny - h * 0.65), (nx + w, ny - h * 0.65), (nx + w, ny + h), (nx - w, ny + h)], max(2, int(line * 0.8)), 120)
    _envelope(layer, x, y, s * 0.4, max(2, int(line * 0.8)), 0)


def _bubble(layer, x, y, s, line) -> None:
    h = s * 0.7
    box = _round_box(x - s, y - h, x + s, y + h * 0.8, s * 0.3)
    _glass(layer, box, line, 64)
    _glass(layer, [(x - s * 0.5, y + h * 0.8), (x - s * 0.62, y + h * 1.26), (x - s * 0.12, y + h * 0.8)], line, 90)
    _envelope(layer, x, y - h * 0.1, s * 0.46, max(2, int(line * 0.85)), -5)


def _pin(layer, x, y, s, line) -> None:
    d = ImageDraw.Draw(layer)
    for i in (3, 2, 1):
        rx = s * 0.34 * i
        d.ellipse([x - rx, y + s * 0.86 - rx * 0.26, x + rx, y + s * 0.86 + rx * 0.26], outline=(150, 204, 255, 235 - 60 * i), width=max(2, line // 2))
    r, cy = s * 0.56, y - s * 0.3
    points = [(x + r * math.cos(math.radians(a)), cy + r * math.sin(math.radians(a))) for a in range(150, 391, 6)]
    _glass(layer, [*points, (x, y + s * 0.86)], line, 96)
    q = s * 0.2
    d.ellipse([x - q, cy - q, x + q, cy + q], fill=(*RED, 255), outline=(255, 226, 222, 255), width=max(2, line // 2))


def _hourglass(layer, x, y, s, line) -> None:
    w, h, neck = s * 0.5, s * 0.8, s * 0.06
    for sign in (-1, 1):
        _glass(layer, [(x - w, y + sign * h), (x + w, y + sign * h), (x + w * 0.9, y + sign * h * 0.55), (x + neck, y), (x - neck, y), (x - w * 0.9, y + sign * h * 0.55)], line, 70)
    d = ImageDraw.Draw(layer)
    sand = (255, 214, 140, 255)
    d.polygon([(x - w * 0.36, y - h * 0.26), (x + w * 0.36, y - h * 0.26), (x, y)], fill=sand)
    d.line([(x, y), (x, y + h * 0.75)], fill=sand, width=max(2, line // 2))
    d.polygon([(x - w * 0.82, y + h * 0.92), (x + w * 0.82, y + h * 0.92), (x, y + h * 0.42)], fill=sand)
    for sign in (-1, 1):
        d.rounded_rectangle([x - w * 1.18, y + sign * h - s * 0.05, x + w * 1.18, y + sign * h + s * 0.05], radius=s * 0.05, fill=(*RED, 255), outline=(255, 226, 222, 255), width=max(2, line // 2))


def _shield(layer, x, y, s, line) -> None:
    w, h = s * 0.72, s * 0.88
    right = [(0, -h), (w * 0.5, -h * 0.8), (w, -h * 0.72), (w * 0.97, -h * 0.1), (w * 0.8, h * 0.35), (w * 0.48, h * 0.72), (0, h)]
    for k, alpha in ((1.0, 74), (0.8, 60)):
        outline = [(x + px * k, y + py * k) for px, py in right] + [(x - px * k, y + py * k) for px, py in reversed(right[1:-1])]
        _glass(layer, outline, line if k == 1.0 else max(2, line // 2), alpha)
    r = s * 0.3
    d = ImageDraw.Draw(layer)
    d.ellipse([x - r, y - r, x + r, y + r], fill=(*RED, 255), outline=(255, 214, 210, 255), width=max(2, line // 2))
    d.line([(x - r * 0.45, y), (x - r * 0.1, y + r * 0.36), (x + r * 0.48, y - r * 0.36)], fill=(255, 255, 255, 255), width=int(line * 1.5), joint="curve")


def _phone(layer, x, y, s, line) -> None:
    w, h = s * 0.47, s * 0.92
    _glass(layer, _turn(_round_box(x - w, y - h, x + w, y + h, s * 0.14), x, y, 8), line, 80)
    d = ImageDraw.Draw(layer)
    d.line(_turn([(x - w * 0.25, y - h * 0.87), (x + w * 0.25, y - h * 0.87)], x, y, 8), fill=(226, 242, 255, 255), width=line)
    _envelope(layer, x + s * 0.12, y - s * 0.12, s * 0.54, line, -4)


OBJECTS: dict[str, Callable] = {
    "envelope": _envelope,
    "pen": _pen,
    "steps": _steps,
    "team": _team,
    "bubble": _bubble,
    "pin": _pin,
    "hourglass": _hourglass,
    "shield": _shield,
    "phone": _phone,
}
# What each object is, for the image model that refines the drawing.
OBJECT_WORDS: dict[str, str] = {
    "envelope": "a translucent glass envelope with a round red seal",
    "pen": "a translucent glass pen drawing one golden line of light",
    "steps": "four translucent glass tiles rising like steps, the last one with a check mark",
    "team": "a glass envelope connected by thin lines to five small glass folders",
    "bubble": "a translucent glass speech bubble with a small envelope inside",
    "pin": "a translucent glass map pin with a round red centre",
    "hourglass": "a translucent glass hourglass with golden sand and red caps",
    "shield": "a translucent glass shield with a round red check mark seal",
    "phone": "a translucent glass smartphone with an envelope in front of it",
}
PILLAR_OBJECTS: dict[str, str] = {
    "kep_bilgi": "envelope",
    "eimza_bilgi": "pen",
    "basvuru_sureci": "steps",
    "kurumsal": "team",
    "sss": "bubble",
    "konum_guven": "pin",
    "cta_kampanya": "envelope",
}
# The headline decides first, so each picture tells what its own slide says.
HEADLINE_OBJECTS: tuple[tuple[str, str], ...] = (
    ("hourglass", r"süre|yenile|zaman|gün|saniye|bekle|takip|randevu|saat"),
    ("phone", r"uzaktan|telefon|mobil|cebiniz|evden|gelmeden|gitme|e-devlet|bize ulaş|bize yaz"),
    ("shield", r"güven|delil|kanıt|ihtar|mahkeme|geçerli|sakla|kayıt|doğrula|zorunlu"),
    ("team", r"ekip|ekib|personel|muhasebe|kurumsal|evrak|belge|sözleşme|mutabakat"),
    ("steps", r"adım|süreç|başvuru|kurulum|nasıl"),
    ("pin", r"kadıköy|üsküdar|anadolu yakası"),
    ("pen", r"imza"),
    ("envelope", r"kep|adres|ileti|gönder"),
)


def choose_object(headline: str, pillar: str, used: Iterable[str] = ()) -> str:
    """An object that fits the headline and is not on another slide of the same post. Empty for greetings."""
    if pillar not in PILLAR_OBJECTS:
        return ""
    taken = set(used)
    text = turkish_lower(headline)
    fitting = [name for name, pattern in HEADLINE_OBJECTS if re.search(pattern, text)]
    for name in (*fitting, PILLAR_OBJECTS[pillar], *OBJECTS):
        if name not in taken:
            return name
    return PILLAR_OBJECTS[pillar]


# ---------------------------------------------------------------- scene

def draw_scene(size: tuple[int, int], place: str = "", symbol: str = "", seed: int = 0) -> Image.Image:
    """The dusk scene. Without an object (a greeting) the skyline stands alone."""
    rng = random.Random(f"{place}/{symbol}/{seed}")
    scale = 2
    w, h = size[0] * scale, size[1] * scale
    story = size[1] / size[0] > 1.5
    horizon = int(h * (0.47 if story else 0.53))
    landmark, at_x = LANDMARKS.get(place, LANDMARKS["kiz-kulesi"])
    object_x, ferry_x = 0.36, 0.24
    if story:  # The logo hangs top left on a story, so the picture is laid out the other way round.
        at_x, object_x, ferry_x = 1 - at_x, 1 - object_x, 1 - ferry_x

    column = Image.new("RGB", (1, h))
    for y in range(h):
        column.putpixel((0, y), _sky_color(min(1.0, y / horizon)))
    image = column.resize((w, h))

    # Stars, a low sun behind the landmark, thin clouds.
    lights = Image.new("RGB", (w, h))
    d = ImageDraw.Draw(lights)
    for _ in range(110):
        x, y, r = rng.random() * w, rng.random() ** 1.5 * horizon * 0.62, rng.choice((1, 1, 2, 3))
        shade = rng.randrange(90, 220)
        d.ellipse([x - r, y - r, x + r, y + r], fill=(shade, shade, min(255, shade + 25)))
    image = ImageChops.screen(image, lights)
    sun = Image.new("RGB", (w // 8, h // 8))
    sx, sy, sr = at_x * w / 8, horizon / 8, w / 8 * 0.16
    ImageDraw.Draw(sun).ellipse([sx - sr * 1.5, sy - sr, sx + sr * 1.5, sy + sr], fill=(255, 158, 88))
    image = ImageChops.screen(image, sun.filter(ImageFilter.GaussianBlur(w / 8 * 0.11)).resize((w, h)))
    clouds = Image.new("L", (w // 8, h // 8), 0)
    d = ImageDraw.Draw(clouds)
    for _ in range(16):
        cx, cy = rng.random() * w / 8, (0.36 + rng.random() * 0.56) * horizon / 8
        cw = (0.09 + rng.random() * 0.2) * w / 8
        d.ellipse([cx - cw, cy - cw * 0.055, cx + cw, cy + cw * 0.055], fill=rng.randrange(70, 150))
    clouds = clouds.filter(ImageFilter.GaussianBlur(w / 8 * 0.009)).resize((w, h))
    image = Image.composite(Image.new("RGB", (w, h), (255, 206, 188)), image, clouds.point(lambda v: int(v * 0.6)))

    # Far hills, then the landmark.
    d = ImageDraw.Draw(image)
    for depth, (height, color) in enumerate((((0.075), (104, 104, 146)), ((0.045), (58, 74, 122)))):
        phase = rng.random() * 6
        points = [(0, horizon)]
        for i in range(61):
            x = i / 60
            wave = 0.55 + 0.28 * math.sin(x * 5 + phase) + 0.17 * math.sin(x * 11 + phase * 2 + depth)
            points.append((x * w, horizon - wave * height * w))
        d.polygon([*points, (w, horizon)], fill=color)
        for _ in range(26 * (depth + 1)):
            x, y = rng.random() * w, horizon - rng.random() * height * w * 0.32
            d.ellipse([x - 2, y - 2, x + 2, y + 2], fill=(255, 208, 140))
    before = image.copy()
    landmark(d, at_x * w, horizon, w, rng)
    lit = ImageChops.subtract(image, before)
    image = _add_glow(image, lit, w * 0.012, 0.75)

    # Water: the mirrored view, darker and broken into ripples.
    depth_px = h - horizon
    mirror = image.crop((0, max(0, horizon - depth_px), w, horizon)).transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    mirror = mirror.resize((w, depth_px)).filter(ImageFilter.GaussianBlur(w * 0.0025))
    water = Image.new("RGB", (w, depth_px))
    band, y = max(3, int(w * 0.004)), 0
    while y < depth_px:
        t = y / depth_px
        shift = int(math.sin(y * 0.021 + rng.random() * 1.4) * w * (0.002 + 0.012 * t))
        strip = mirror.crop((0, y, w, min(depth_px, y + band)))
        water.paste(strip, (0, y))
        water.paste(strip, (shift, y))
        y += band
    shade = Image.new("L", (1, depth_px))
    for y in range(depth_px):
        shade.putpixel((0, y), int(105 + 110 * min(1.0, y / depth_px * 1.5)))
    water = Image.composite(Image.new("RGB", (w, depth_px), (7, 22, 54)), water, shade.resize((w, depth_px)))
    image.paste(water, (0, horizon))
    d = ImageDraw.Draw(image)
    for _ in range(150):
        t = rng.random() ** 1.6
        x, y = rng.gauss(at_x, 0.2) * w, horizon + 4 + t * depth_px * 0.5
        length = (0.006 + 0.03 * t) * w
        d.line([(x - length, y), (x + length, y)], fill=_mix((255, 196, 142), (60, 92, 146), min(1.0, t * 1.5)), width=max(2, int(w * 0.0011)))
    if place not in ("kuzguncuk", "moda-tramvay"):
        _ferry(d, ferry_x * w, horizon + 0.016 * w, w)

    # The object, with its bloom and a reflection.
    draw_object = OBJECTS.get(symbol)
    if draw_object:
        ox, oy, reach = object_x * w, horizon * (0.58 if story else 0.45), w * (0.23 if story else 0.2)
        layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw_object(layer, ox, oy, reach, max(3, int(w * 0.0042)))
        light = Image.new("RGB", (w, h))
        light.paste(layer.convert("RGB"), (0, 0), layer.getchannel("A"))
        small = light.resize((w // 4, h // 4))
        halo = Image.new("RGB", (w // 8, h // 8))
        hr = reach * 1.05 / 8
        ImageDraw.Draw(halo).ellipse([ox / 8 - hr, oy / 8 - hr, ox / 8 + hr, oy / 8 + hr], fill=(34, 92, 190))
        image = ImageChops.screen(image, halo.filter(ImageFilter.GaussianBlur(hr * 0.55)).resize((w, h)))
        for radius, strength in ((0.045, 1.5), (0.012, 0.9)):
            bloom = small.filter(ImageFilter.GaussianBlur(w / 4 * radius)).point(lambda v, k=strength: min(255, int(v * k)))
            image = ImageChops.screen(image, bloom.resize((w, h)))
        image.paste(layer.convert("RGB"), (0, 0), layer.getchannel("A"))
        sparks = ImageDraw.Draw(image)
        for _ in range(26):
            a, dist = rng.random() * math.tau, reach * (1.0 + rng.random() * 0.75)
            px, py, r = ox + math.cos(a) * dist, oy + math.sin(a) * dist * 0.8, rng.choice((2, 3, 4))
            sparks.ellipse([px - r, py - r, px + r, py + r], fill=(206, 230, 255))
    return image.resize(size, Image.Resampling.LANCZOS)
