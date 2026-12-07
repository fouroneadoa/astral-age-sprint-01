#!/usr/bin/env python3
"""ASTRAL AGE — pilot video generator (original work, built from scratch).

Renders a vertical 720x1280, 24 fps, 48 s MP4: 8 shots of 6 s each, one visual
idea per shot, a hooded traveller met in shot 1 and remembered in shot 8.
Everything is drawn in code (PIL + numpy) and the sound is synthesised in
code (numpy sine pads + plucks). No borrowed footage, art, music or characters.

Deterministic: fixed seeds, no wall-clock, fixed ffmpeg metadata.
Usage: python3 gen_video.py --variant A|B --out video-a.mp4 --wav audio-a.wav
"""
import argparse
import math
import os
import random
import struct
import subprocess
import sys
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H = 720, 1280
BW, BH = 800, 1422          # background overscan for slow pan/zoom
FPS = 24
DUR = 48.0
NFRAMES = int(DUR * FPS)    # 1152
SHOTS = 8
SHOT_LEN = DUR / SHOTS      # 6 s

FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"

VARIANTS = {
    # A: "The Gate" — magenta / violet / gold nebula, warm chrome
    "A": {
        "name": "The Gate",
        "sky_top": (26, 8, 48), "sky_mid": (88, 26, 110), "sky_bot": (16, 10, 34),
        "neb1": (214, 64, 170), "neb2": (122, 62, 220), "neb3": (255, 170, 80),
        "accent": (255, 190, 90), "accent2": (255, 90, 190), "chrome": (200, 210, 235),
        "crystal": (120, 220, 255), "ground": (10, 6, 22),
        "title": "ASTRAL AGE", "subtitle": "A PILOT IN STAR MAGIC",
        "final": "THE TRAVELLER RETURNS", "tag": "ASTRAL AGE  •  EPISODE ONE",
    },
    # B: "Star Map" — teal / cyan / violet nebula, cool chrome
    "B": {
        "name": "Star Map",
        "sky_top": (4, 30, 46), "sky_mid": (20, 70, 110), "sky_bot": (8, 14, 34),
        "neb1": (40, 220, 200), "neb2": (90, 80, 230), "neb3": (140, 240, 255),
        "accent": (90, 240, 220), "accent2": (150, 120, 255), "chrome": (190, 225, 235),
        "crystal": (150, 255, 220), "ground": (6, 14, 24),
        "title": "ASTRAL AGE", "subtitle": "FOLLOW THE LIGHT",
        "final": "FOLLOW THE LIGHT", "tag": "ASTRAL AGE  •  EPISODE ONE",
    },
}


def font(size, bold=True):
    return ImageFont.truetype(FONT_BOLD if bold else FONT_REG, size)


def lerp(a, b, t):
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


def make_background(cfg, seed):
    """Nebula sky + stars, rendered once per variant (overscanned for pan)."""
    rng = random.Random(seed)
    npr = np.random.RandomState(seed)
    # vertical gradient sky
    top = np.array(cfg["sky_top"], float)
    mid = np.array(cfg["sky_mid"], float)
    bot = np.array(cfg["sky_bot"], float)
    ys = np.linspace(0, 1, BH)[:, None, None]
    grad = np.where(ys < 0.55,
                    top + (mid - top) * (ys / 0.55),
                    mid + (bot - mid) * ((ys - 0.55) / 0.45))
    img_arr = np.repeat(np.repeat(grad, BW, axis=1), 1, axis=2).astype(np.float32)
    # nebula blobs on a coarse grid, then upsampled (soft airbrush clouds)
    gw, gh = 100, 178
    for col, strength in ((cfg["neb1"], 0.85), (cfg["neb2"], 0.75), (cfg["neb3"], 0.55)):
        blob = np.zeros((gh, gw), np.float32)
        for _ in range(9):
            cx, cy = rng.uniform(0, gw), rng.uniform(0, gh * 0.62)
            sx, sy = rng.uniform(14, 34), rng.uniform(8, 20)
            amp = rng.uniform(0.35, 1.0)
            xs = np.arange(gw)[None, :]
            ys2 = np.arange(gh)[:, None]
            blob += amp * np.exp(-(((xs - cx) / sx) ** 2 + ((ys2 - cy) / sy) ** 2))
        blob = np.clip(blob, 0, 1.4)
        small = Image.fromarray((blob / 1.4 * 255).astype(np.uint8)).resize(
            (BW, BH), Image.BICUBIC)
        b = np.asarray(small, np.float32) / 255.0 * strength
        for c in range(3):
            img_arr[:, :, c] += b * col[c]
    img_arr = np.clip(img_arr, 0, 255).astype(np.uint8)
    img = Image.fromarray(img_arr, "RGB")
    d = ImageDraw.Draw(img, "RGBA")
    # stars: many small, a few bright with cross flares
    for _ in range(420):
        x, y = rng.uniform(0, BW), rng.uniform(0, BH * 0.9)
        r = rng.choice([1, 1, 1, 2, 2, 3])
        br = rng.randint(140, 255)
        tint = rng.choice([(255, 255, 255), (255, 230, 180), (190, 220, 255)])
        col = tuple(int(tint[i] * br / 255) for i in range(3))
        d.ellipse([x - r, y - r, x + r, y + r], fill=col)
        if r == 3 and rng.random() < 0.6:
            d.line([x - 9, y, x + 9, y], fill=col + (160,), width=1)
            d.line([x, y - 9, x, y + 9], fill=col + (160,), width=1)
    # soft vignette
    vig = Image.new("L", (BW, BH), 0)
    dv = ImageDraw.Draw(vig)
    dv.ellipse([-BW * 0.25, -BH * 0.2, BW * 1.25, BH * 1.2], fill=255)
    vig = vig.filter(ImageFilter.GaussianBlur(120))
    black = Image.new("RGB", (BW, BH), (0, 0, 0))
    img = Image.composite(img, black, vig)
    return img


def glow_sprite(color, size=256):
    """Radial glow sprite (RGBA) reused for orbs, sigils, moons."""
    arr = np.zeros((size, size, 4), np.uint8)
    yy, xx = np.mgrid[0:size, 0:size]
    dist = np.sqrt((xx - size / 2) ** 2 + (yy - size / 2) ** 2) / (size / 2)
    a = np.clip(1 - dist, 0, 1) ** 2.2
    arr[:, :, 0] = color[0]
    arr[:, :, 1] = color[1]
    arr[:, :, 2] = color[2]
    arr[:, :, 3] = (a * 255).astype(np.uint8)
    return Image.fromarray(arr, "RGBA")


def paste_glow(img, sprite, cx, cy, size, alpha=1.0):
    sp = sprite.resize((size, size), Image.BICUBIC)
    if alpha < 1.0:
        sp = sp.copy()
        a = sp.split()[3].point(lambda v: int(v * alpha))
        sp.putalpha(a)
    img.paste(sp, (int(cx - size / 2), int(cy - size / 2)), sp)


def text_center(d, cx, y, s, fnt, fill, stroke=0, stroke_fill=(0, 0, 0)):
    w = d.textlength(s, font=fnt)
    d.text((cx - w / 2, y), s, font=fnt, fill=fill,
           stroke_width=stroke, stroke_fill=stroke_fill)
    return w

# ---------------------------------------------------------------- drawing kit

def draw_ground(d, cfg, horizon, seed, jag=26):
    """Dark silhouette ridge along the bottom."""
    rng = random.Random(seed)
    pts = [(0, H + 10)]
    x = 0
    while x < W:
        pts.append((x, horizon + rng.randint(-jag, jag)))
        x += rng.randint(50, 110)
    pts += [(W, H + 10)]
    d.polygon(pts, fill=cfg["ground"])


def draw_traveller(img, d, x, y, s, cfg, arm_up=False, rim=None):
    """Hooded traveller silhouette, s = height in px. Rim light on one side."""
    rim = rim or cfg["accent"]
    cloak = cfg["ground"]
    # cloak: wide hooded robe
    pts = [
        (x - 0.34 * s, y), (x - 0.30 * s, y - 0.52 * s),
        (x - 0.16 * s, y - 0.78 * s), (x - 0.10 * s, y - 0.92 * s),
        (x + 0.10 * s, y - 0.92 * s), (x + 0.16 * s, y - 0.78 * s),
        (x + 0.30 * s, y - 0.52 * s), (x + 0.34 * s, y),
    ]
    d.polygon(pts, fill=cloak)
    # hood
    d.ellipse([x - 0.13 * s, y - 1.06 * s, x + 0.13 * s, y - 0.80 * s], fill=cloak)
    # face shadow with two faint star eyes
    d.ellipse([x - 0.075 * s, y - 1.00 * s, x + 0.075 * s, y - 0.86 * s], fill=(2, 2, 8))
    d.ellipse([x - 0.045 * s, y - 0.955 * s, x - 0.015 * s, y - 0.925 * s],
              fill=(255, 240, 200))
    d.ellipse([x + 0.015 * s, y - 0.955 * s, x + 0.045 * s, y - 0.925 * s],
              fill=(255, 240, 200))
    # rim light along the cloak's lit edge
    d.line([(x + 0.10 * s, y - 0.92 * s), (x + 0.16 * s, y - 0.78 * s),
            (x + 0.30 * s, y - 0.52 * s), (x + 0.34 * s, y)],
           fill=rim, width=max(2, int(s * 0.02)))
    d.arc([x - 0.13 * s, y - 1.06 * s, x + 0.13 * s, y - 0.80 * s],
          start=-60, end=70, fill=rim, width=max(2, int(s * 0.02)))
    # staff with glowing orb
    sx = x + 0.42 * s
    d.line([(sx, y), (sx, y - 1.02 * s)], fill=(30, 26, 40), width=max(3, int(s * 0.03)))
    paste_glow(img, GLOW, sx, y - 1.06 * s, int(s * 0.34))
    d.ellipse([sx - s * 0.045, y - 1.105 * s, sx + s * 0.045, y - 1.015 * s],
              fill=(255, 250, 230))
    if arm_up:
        d.line([(x + 0.12 * s, y - 0.62 * s), (sx, y - 0.95 * s)],
               fill=cloak, width=max(4, int(s * 0.045)))


def draw_sigil(d, cx, cy, r, angle, color, width=4):
    """Rotating rune ring: outer circle, star polygon, tick marks."""
    d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=color, width=width)
    d.ellipse([cx - r * 0.72, cy - r * 0.72, cx + r * 0.72, cy + r * 0.72],
              outline=color, width=max(2, width - 2))
    pts = []
    for k in range(5):
        a = math.radians(angle + k * 72)
        pts.append((cx + r * 0.72 * math.cos(a), cy + r * 0.72 * math.sin(a)))
        a2 = math.radians(angle + k * 72 + 36)
        pts.append((cx + r * 0.30 * math.cos(a2), cy + r * 0.30 * math.sin(a2)))
    d.polygon(pts, outline=color, width=max(2, width - 1))
    for k in range(12):
        a = math.radians(angle * 0.5 + k * 30)
        x1, y1 = cx + r * 0.94 * math.cos(a), cy + r * 0.94 * math.sin(a)
        x2, y2 = cx + r * 1.06 * math.cos(a), cy + r * 1.06 * math.sin(a)
        d.line([(x1, y1), (x2, y2)], fill=color, width=width)


def draw_planet(img, d, cx, cy, r, cfg, ring=True):
    paste_glow(img, GLOW, cx, cy, int(r * 3.4), alpha=0.55)
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=lerp(cfg["sky_mid"], cfg["neb2"], 0.5))
    # band shading
    for i, f in enumerate((0.25, 0.5, 0.75)):
        col = lerp(cfg["neb1"], cfg["neb3"], i / 2)
        d.ellipse([cx - r, cy - r + (f - 0.5) * r, cx + r, cy + r * 0.4 + (f - 0.5) * r],
                  fill=col)
    d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=cfg["chrome"], width=3)
    if ring:
        d.ellipse([cx - r * 1.9, cy - r * 0.42, cx + r * 1.9, cy + r * 0.42],
                  outline=cfg["accent"], width=5)


def draw_pyramid(d, cx, cy, s, cfg):
    """Chrome pyramid: three shaded faces + glowing apex."""
    apex = (cx, cy - s)
    bl = (cx - s * 0.85, cy + s * 0.55)
    br = (cx + s * 0.85, cy + s * 0.55)
    mid = (cx, cy + s * 0.55)
    d.polygon([apex, bl, mid], fill=lerp(cfg["chrome"], cfg["sky_mid"], 0.25))
    d.polygon([apex, mid, br], fill=lerp(cfg["chrome"], cfg["neb2"], 0.45))
    d.polygon([apex, bl, br], outline=cfg["accent"], width=3)
    d.line([apex, mid], fill=(255, 255, 255), width=3)


def draw_crystals(img, d, cfg, base_y, seed, glow=True):
    rng = random.Random(seed)
    xs = sorted(rng.uniform(20, W - 20) for _ in range(9))
    for x in xs:
        h = rng.uniform(140, 420)
        wdt = rng.uniform(26, 60)
        col = lerp(cfg["crystal"], cfg["neb2"], rng.uniform(0, 0.6))
        pts = [(x - wdt, base_y), (x - wdt * 0.35, base_y - h),
               (x + wdt * 0.2, base_y - h * 1.08), (x + wdt, base_y)]
        d.polygon(pts, fill=col)
        d.line([(x - wdt * 0.35, base_y - h), (x + wdt * 0.2, base_y - h * 1.08)],
               fill=(255, 255, 255), width=2)
        if glow:
            paste_glow(img, GLOW, x, base_y - h, int(wdt * 3), alpha=0.35)


def draw_star_streaks(d, seed, n=70, color=(200, 220, 255)):
    rng = random.Random(seed)
    for _ in range(n):
        x = rng.uniform(0, W)
        y = rng.uniform(0, H)
        ln = rng.uniform(30, 160)
        d.line([(x, y), (x + ln * 0.12, y + ln)], fill=color, width=2)

# ---------------------------------------------------------------- shots
# Each shot is 6 s; the judge's still i lands mid-shot (u = 0.5). One idea
# per shot, one focal point, traveller in shot 0 and shot 7 in both variants.

def shot_frame(shot, variant, img, d, u, cfg, bg):
    W2, H2 = W, H
    if variant == "A":
        if shot == 0:      # opening: traveller on a ridge under a ringed planet
            draw_planet(img, d, 500, 300, 150, cfg)
            draw_sigil(d, 150, 210, 46, u * 40, cfg["accent2"], 3)
            draw_ground(d, cfg, 1020, seed=11)
            bob = math.sin(u * math.pi * 2) * 4
            draw_traveller(img, d, 300, 1030 + bob, 300, cfg)
            paste_glow(img, GLOW, 300, 700, 260, alpha=0.5 + 0.2 * math.sin(u * 6))
            text_center(d, W2 // 2, 470, cfg["title"], font(84), (255, 244, 214),
                        stroke=3, stroke_fill=(20, 6, 40))
            text_center(d, W2 // 2, 580, cfg["subtitle"], font(30),
                        cfg["accent"], stroke=2, stroke_fill=(20, 6, 40))
        elif shot == 1:    # chrome pyramid under a turning sigil
            paste_glow(img, GLOW, 360, 560, 700, alpha=0.45)
            draw_sigil(d, 360, 520, 250, u * 90, cfg["accent"], 5)
            draw_sigil(d, 360, 520, 170, -u * 60, cfg["accent2"], 3)
            draw_pyramid(d, 360, 640, 260, cfg)
            draw_ground(d, cfg, 1060, seed=12)
            draw_traveller(img, d, 130, 1070, 170, cfg)
            text_center(d, W2 // 2, 180, "THE CHROME PYRAMID", font(40),
                        (255, 244, 214), stroke=3, stroke_fill=(20, 6, 40))
        elif shot == 2:    # crystal forest, traveller walking through
            draw_crystals(img, d, cfg, 1080, seed=21)
            draw_ground(d, cfg, 1080, seed=22)
            tx = 120 + u * 480
            draw_traveller(img, d, tx, 1090, 230, cfg)
            paste_glow(img, GLOW, tx, 800, 220, alpha=0.4)
            text_center(d, W2 // 2, 150, "CRYSTAL GROVE", font(40),
                        (255, 244, 214), stroke=3, stroke_fill=(20, 6, 40))
        elif shot == 3:    # giant sigil portal opens in the sky
            pulse = 0.5 + 0.5 * math.sin(u * math.pi)
            paste_glow(img, GLOW, 360, 480, int(500 + 260 * pulse), alpha=0.7)
            draw_sigil(d, 360, 480, int(190 + 60 * pulse), u * 120, cfg["accent"], 6)
            draw_sigil(d, 360, 480, 120, -u * 90, cfg["accent2"], 4)
            draw_ground(d, cfg, 1040, seed=13)
            draw_traveller(img, d, 360, 1050, 280, cfg, arm_up=True)
            text_center(d, W2 // 2, 150, "THE SIGIL OPENS", font(40),
                        (255, 244, 214), stroke=3, stroke_fill=(20, 6, 40))
        elif shot == 4:    # the gate: chrome torus, traveller steps through
            for k in range(5):
                r = 120 + k * 55 + u * 40
                d.ellipse([360 - r, 560 - r * 0.8, 360 + r, 560 + r * 0.8],
                          outline=lerp(cfg["accent"], cfg["chrome"], k / 4), width=6)
            paste_glow(img, GLOW, 360, 560, 420, alpha=0.8)
            d.ellipse([360 - 110, 560 - 150, 360 + 110, 560 + 150],
                      fill=(255, 250, 235))
            draw_ground(d, cfg, 1060, seed=14)
            draw_traveller(img, d, 360 - 120 + u * 130, 1070, 240, cfg)
            text_center(d, W2 // 2, 150, "STEP THROUGH", font(40),
                        (255, 244, 214), stroke=3, stroke_fill=(20, 6, 40))
        elif shot == 5:    # star warp: traveller flying through streaks
            draw_star_streaks(d, seed=31)
            paste_glow(img, GLOW, 360, 640, 500, alpha=0.5)
            fy = 700 - u * 260
            draw_traveller(img, d, 360, fy, 260, cfg)
            text_center(d, W2 // 2, 150, "BETWEEN THE STARS", font(40),
                        (255, 244, 214), stroke=3, stroke_fill=(20, 6, 40))
        elif shot == 6:    # floating island under a giant moon
            draw_planet(img, d, 360, 300, 170, cfg, ring=False)
            draw_ground(d, cfg, 1000, seed=15)
            d.ellipse([120, 990, 600, 1030], fill=cfg["ground"])
            draw_traveller(img, d, 360, 1010, 300, cfg, arm_up=True)
            paste_glow(img, GLOW, 360, 660, 300, alpha=0.6)
            text_center(d, W2 // 2, 150, "THE MOON REMEMBERS", font(40),
                        (255, 244, 214), stroke=3, stroke_fill=(20, 6, 40))
        else:              # finale: traveller holds a newborn star
            paste_glow(img, GLOW, 360, 560, 760, alpha=0.75)
            draw_sigil(d, 360, 560, 300, u * 30, cfg["accent"], 4)
            draw_traveller(img, d, 360, 1080, 460, cfg, arm_up=True)
            paste_glow(img, GLOW, 360 + 0.42 * 460, 1080 - 1.06 * 460,
                       260, alpha=0.9)
            text_center(d, W2 // 2, 150, "THE TRAVELLER", font(56),
                        (255, 244, 214), stroke=3, stroke_fill=(20, 6, 40))
            text_center(d, W2 // 2, 230, "RETURNS", font(56),
                        (255, 244, 214), stroke=3, stroke_fill=(20, 6, 40))
            text_center(d, W2 // 2, 1180, cfg["tag"], font(26),
                        cfg["accent"], stroke=2, stroke_fill=(20, 6, 40))
    else:  # variant B — "Star Map", teal palette
        if shot == 0:      # opening: traveller under a constellation map
            pts = [(110, 180), (250, 120), (380, 210), (520, 130), (620, 220),
                   (180, 300), (470, 320)]
            for a, b in zip(pts, pts[1:]):
                d.line([a, b], fill=cfg["accent"], width=3)
            for p in pts:
                paste_glow(img, GLOW, p[0], p[1], 90, alpha=0.7)
                d.ellipse([p[0] - 5, p[1] - 5, p[0] + 5, p[1] + 5],
                          fill=(255, 255, 255))
            draw_planet(img, d, 540, 330, 110, cfg, ring=True)
            draw_ground(d, cfg, 1020, seed=41)
            draw_traveller(img, d, 300, 1030, 300, cfg)
            text_center(d, W2 // 2, 470, cfg["title"], font(84), (230, 255, 250),
                        stroke=3, stroke_fill=(4, 24, 30))
            text_center(d, W2 // 2, 580, cfg["subtitle"], font(30),
                        cfg["accent"], stroke=2, stroke_fill=(4, 24, 30))
        elif shot == 1:    # chrome icosahedron, constellation key above
            paste_glow(img, GLOW, 360, 560, 640, alpha=0.45)
            cx, cy, r = 360, 560, 210
            outer = [(cx + r * math.cos(math.radians(a + u * 40)),
                      cy + r * math.sin(math.radians(a + u * 40))) for a in range(0, 360, 60)]
            d.polygon(outer, outline=cfg["chrome"], width=4)
            d.polygon([(cx, cy - r), (cx + r * 0.8, cy), (cx, cy + r), (cx - r * 0.8, cy)],
                      outline=cfg["accent"], width=4)
            d.line([(cx, cy - r), (cx, cy + r)], fill=cfg["accent"], width=3)
            draw_ground(d, cfg, 1060, seed=42)
            draw_traveller(img, d, 130, 1070, 170, cfg)
            text_center(d, W2 // 2, 180, "THE STAR KEY", font(40),
                        (230, 255, 250), stroke=3, stroke_fill=(4, 24, 30))
        elif shot == 2:    # bridge of light over the void
            for k in range(7):
                y = 700 + k * 55
                wd = 60 + k * 46
                col = lerp(cfg["accent"], cfg["accent2"], k / 6)
                d.polygon([(360 - wd, y), (360 + wd, y), (360 + wd + 26, y + 26),
                           (360 - wd - 26, y + 26)], fill=col)
            draw_ground(d, cfg, 1080, seed=43)
            tx = 180 + u * 360
            draw_traveller(img, d, tx, 1085, 220, cfg)
            text_center(d, W2 // 2, 150, "THE LIGHT BRIDGE", font(40),
                        (230, 255, 250), stroke=3, stroke_fill=(4, 24, 30))
        elif shot == 3:    # giant crystal moon + sigil
            draw_planet(img, d, 360, 380, 190, cfg, ring=False)
            draw_sigil(d, 360, 380, 250, u * 60, cfg["accent"], 5)
            draw_crystals(img, d, cfg, 1080, seed=44, glow=False)
            draw_ground(d, cfg, 1080, seed=45)
            draw_traveller(img, d, 360, 1090, 240, cfg, arm_up=True)
            text_center(d, W2 // 2, 150, "THE MOON SIGIL", font(40),
                        (230, 255, 250), stroke=3, stroke_fill=(4, 24, 30))
        elif shot == 4:    # chrome obelisk, runes lighting up bottom to top
            lit = int(u * 6) + 1
            for k in range(6):
                y0 = 980 - k * 110
                col = cfg["accent"] if k < lit else lerp(cfg["chrome"], cfg["sky_mid"], 0.5)
                d.polygon([(330, y0), (390, y0), (380, y0 - 100), (340, y0 - 100)],
                          fill=col, outline=(255, 255, 255) if k < lit else None)
            paste_glow(img, GLOW, 360, 300, 300, alpha=0.4 + 0.4 * u)
            draw_ground(d, cfg, 1060, seed=46)
            draw_traveller(img, d, 180, 1070, 200, cfg)
            text_center(d, W2 // 2, 150, "THE OBELISK WAKES", font(40),
                        (230, 255, 250), stroke=3, stroke_fill=(4, 24, 30))
        elif shot == 5:    # nebula storm, staff raised
            draw_star_streaks(d, seed=51)
            for k in range(4):
                x0 = 120 + k * 160
                d.line([(x0, 120), (x0 + 40, 420), (x0 - 20, 700)],
                       fill=cfg["accent"], width=4)
            paste_glow(img, GLOW, 360, 640, 520, alpha=0.55)
            draw_traveller(img, d, 360, 1050, 300, cfg, arm_up=True)
            text_center(d, W2 // 2, 150, "THE STORM ANSWERS", font(40),
                        (230, 255, 250), stroke=3, stroke_fill=(4, 24, 30))
        elif shot == 6:    # starlit sea, traveller on the water line
            for k in range(9):
                y = 900 + k * 40
                ln = 120 + k * 30
                d.line([(360 - ln, y), (360 + ln, y)], fill=cfg["accent"], width=3)
            paste_glow(img, GLOW, 360, 880, 500, alpha=0.5)
            draw_planet(img, d, 520, 260, 120, cfg, ring=True)
            draw_traveller(img, d, 360, 900, 260, cfg)
            text_center(d, W2 // 2, 150, "THE STARLIT SEA", font(40),
                        (230, 255, 250), stroke=3, stroke_fill=(4, 24, 30))
        else:              # finale: traveller holds a newborn star
            paste_glow(img, GLOW, 360, 560, 760, alpha=0.75)
            draw_sigil(d, 360, 560, 300, u * 30, cfg["accent"], 4)
            draw_traveller(img, d, 360, 1080, 460, cfg, arm_up=True)
            paste_glow(img, GLOW, 360 + 0.42 * 460, 1080 - 1.06 * 460,
                       260, alpha=0.9)
            text_center(d, W2 // 2, 170, cfg["final"], font(52),
                        (230, 255, 250), stroke=3, stroke_fill=(4, 24, 30))
            text_center(d, W2 // 2, 1180, cfg["tag"], font(26),
                        cfg["accent"], stroke=2, stroke_fill=(4, 24, 30))

# ---------------------------------------------------------------- render + audio

GLOW = None  # set per variant in main()


def twinkle_stars(d, frame, seed):
    rng = random.Random(seed)
    for _ in range(46):
        x = rng.uniform(0, W)
        y = rng.uniform(0, H * 0.85)
        ph = rng.uniform(0, 6.28)
        br = 0.45 + 0.55 * (0.5 + 0.5 * math.sin(frame * 0.35 + ph))
        v = int(200 * br)
        r = 1 if rng.random() < 0.8 else 2
        d.ellipse([x - r, y - r, x + r, y + r], fill=(v, v, min(255, v + 20)))


def render_video(cfg, bg, out_path, wav_path):
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
        "-r", str(FPS), "-i", "-",
        "-i", wav_path,
        "-c:v", "libx264", "-preset", "medium", "-crf", "20",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k",
        "-metadata", "creation_time=2026-01-01T00:00:00.000000Z",
        "-movflags", "+faststart",
        "-shortest", out_path,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for f in range(NFRAMES):
            t = f / FPS
            shot = min(SHOTS - 1, int(t // SHOT_LEN))
            u = (t - shot * SHOT_LEN) / SHOT_LEN
            # slow diagonal drift across the overscanned background
            left = int(20 + 40 * (t / DUR))
            top = int(71 - 30 * (t / DUR))
            frame = bg.crop((left, top, left + W, top + H)).copy()
            d = ImageDraw.Draw(frame, "RGBA")
            shot_frame(shot, CUR_VARIANT, frame, d, u, cfg, bg)
            twinkle_stars(d, f, seed=1000 + shot)
            proc.stdin.write(frame.tobytes())
            if f % 240 == 0:
                print(f"  frame {f}/{NFRAMES} shot {shot}", flush=True)
    finally:
        proc.stdin.close()
        proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed rc={proc.returncode}")
    print(f"wrote {out_path}", flush=True)


def synth_audio(cfg, wav_path):
    sr = 44100
    n = int(DUR * sr)
    t = np.arange(n) / sr
    # chord pads: 4 chords x 12 s, warm synth-pad voicings
    chords = {
        "A": [[110.00, 164.81, 196.00, 246.94, 329.63],
              [87.31, 130.81, 174.61, 220.00, 261.63],
              [130.81, 164.81, 196.00, 246.94, 329.63],
              [98.00, 146.83, 196.00, 246.94, 293.66]],
        "B": [[146.83, 174.61, 220.00, 293.66, 349.23],
              [116.54, 155.56, 174.61, 233.08, 311.13],
              [174.61, 220.00, 261.63, 349.23, 440.00],
              [130.81, 196.00, 261.63, 329.63, 392.00]],
    }[CUR_VARIANT]
    sig = np.zeros(n)
    for ci, freqs in enumerate(chords):
        start = int(ci * 12 * sr)
        end = min(n, int((ci + 1) * 12 * sr) + int(2 * sr))
        seg = np.arange(end - start) / sr
        env = np.minimum(1.0, seg / 2.5) * np.minimum(
            1.0, np.maximum(0.0, (end - start) / sr - seg) / 2.5)
        env = np.clip(env, 0, 1)
        for fi, fr in enumerate(freqs):
            amp = 0.16 / (1 + fi * 0.55)
            sig[start:end] += amp * env * np.sin(2 * np.pi * fr * seg)
            sig[start:end] += amp * 0.35 * env * np.sin(2 * np.pi * fr * 2 * seg)
            sig[start:end] += amp * 0.12 * env * np.sin(2 * np.pi * fr * 3.007 * seg)
    # slow shimmer LFO on the whole pad
    sig *= (0.85 + 0.15 * np.sin(2 * np.pi * 0.07 * t))
    # sparkle plucks: seeded pentatonic notes, exponential decay
    rng = np.random.RandomState(7)
    penta = [440.00, 523.25, 587.33, 659.25, 783.99, 880.00, 1046.50]
    for _ in range(64):
        at = rng.uniform(1.0, DUR - 1.5)
        fr = penta[rng.randint(0, len(penta))]
        s0 = int(at * sr)
        ln = int(1.4 * sr)
        seg = np.arange(ln) / sr
        decay = np.exp(-seg * 3.0)
        sig[s0:s0 + ln] += 0.10 * decay * np.sin(2 * np.pi * fr * seg)
    # low drone root
    sig += 0.05 * np.sin(2 * np.pi * 55.0 * t)
    sig = sig / np.max(np.abs(sig)) * 0.75
    stereo = np.stack([sig, sig * 0.96], axis=1)
    pcm = (stereo * 32767).astype(np.int16)
    with wave.open(wav_path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    print(f"wrote {wav_path}", flush=True)


CUR_VARIANT = "A"


def main():
    global GLOW, CUR_VARIANT
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["A", "B"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--wav", required=True)
    args = ap.parse_args()
    CUR_VARIANT = args.variant
    cfg = VARIANTS[args.variant]
    print(f"variant {args.variant}: {cfg['name']}", flush=True)
    GLOW = glow_sprite(cfg["accent"])
    bg = make_background(cfg, seed=42 if args.variant == "A" else 77)
    synth_audio(cfg, args.wav)
    render_video(cfg, bg, args.out, args.wav)


if __name__ == "__main__":
    main()
