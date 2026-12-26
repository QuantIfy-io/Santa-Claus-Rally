"""16:9 LinkedIn article cover — seven-session Santa Claus window."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "santa-claus-rally-cover.png"

W, H = 1920, 1080
SCALE = 2
SW, SH = W * SCALE, H * SCALE

BG = (8, 14, 28)
TEXT = (244, 246, 248)
TEAL = (52, 196, 178)
AMBER = (232, 164, 64)
MUTED = (138, 151, 168)
CARD = (16, 28, 48)
CARD_JAN = (28, 24, 18)

HN = "/System/Library/Fonts/HelveticaNeue.ttc"


def _hn(size: int, *, index: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    try:
        return ImageFont.truetype(HN, size * SCALE, index=index)
    except OSError:
        return ImageFont.load_default()


def _glow(size: tuple[int, int], cx: float, cy: float, radius: float, color: tuple[int, int, int], alpha: int) -> Image.Image:
    w, h = size
    y, x = np.ogrid[:h, :w]
    d = np.sqrt((x - cx) ** 2 + (y - cy) ** 2) / radius
    a = np.clip(1.0 - d, 0, 1) ** 2.2
    arr = np.zeros((h, w, 4), dtype=np.uint8)
    arr[..., 0] = color[0]
    arr[..., 1] = color[1]
    arr[..., 2] = color[2]
    arr[..., 3] = (a * alpha).astype(np.uint8)
    return Image.fromarray(arr, "RGBA").filter(ImageFilter.GaussianBlur(radius=int(80 * SCALE / 2)))


def _grain(size: tuple[int, int], amount: int = 12) -> Image.Image:
    w, h = size
    noise = np.random.default_rng(11).integers(0, amount, (h, w), dtype=np.uint8)
    arr = np.dstack([noise, noise, noise, np.full((h, w), 22, dtype=np.uint8)])
    return Image.fromarray(arr, "RGBA")


def _text_width(draw: ImageDraw.ImageDraw, text: str, font) -> int:
    bbox = draw.textbbox((0, 0), text, font=font)
    return bbox[2] - bbox[0]


def _center_text(draw: ImageDraw.ImageDraw, text: str, y: int, font, fill) -> None:
    draw.text(((SW - _text_width(draw, text, font)) // 2, y), text, font=font, fill=fill)


def build_cover() -> Image.Image:
    base = Image.new("RGB", (SW, SH), BG).convert("RGBA")
    base = Image.alpha_composite(base, _glow((SW, SH), SW * 0.22, SH * 0.30, SW * 0.34, TEAL, 48))
    base = Image.alpha_composite(base, _glow((SW, SH), SW * 0.80, SH * 0.74, SW * 0.36, (28, 64, 112), 70))
    base = Image.alpha_composite(base, _grain((SW, SH)))

    draw = ImageDraw.Draw(base)
    kicker_font = _hn(22, index=1)
    thin = _hn(78, index=12)
    bold = _hn(78, index=1)
    session_font = _hn(18, index=1)
    day_font = _hn(28, index=1)
    month_font = _hn(14, index=1)

    kicker = "LAST FIVE DECEMBER SESSIONS  ·  FIRST TWO OF JANUARY"
    line1 = "Santa Claus"
    line2 = "Rally"

    kicker_h = kicker_font.getbbox(kicker)[3] - kicker_font.getbbox(kicker)[1]
    h1 = thin.getbbox(line1)[3] - thin.getbbox(line1)[1]
    h2 = bold.getbbox(line2)[3] - bold.getbbox(line2)[1]

    box_w, box_h = 148 * SCALE, 132 * SCALE
    gap = 18 * SCALE
    n = 7
    strip_w = n * box_w + (n - 1) * gap
    strip_h = box_h

    gap_kicker = 34 * SCALE
    gap_title = 14 * SCALE
    gap_strip = 56 * SCALE
    block = kicker_h + gap_kicker + h1 + gap_title + h2 + gap_strip + strip_h
    y0 = (SH - block) // 2

    _center_text(draw, kicker, y0, kicker_font, TEAL)
    y1 = y0 + kicker_h + gap_kicker
    _center_text(draw, line1, y1, thin, TEXT)
    _center_text(draw, line2, y1 + h1 + gap_title, bold, AMBER)

    x0 = (SW - strip_w) // 2
    yb = y1 + h1 + gap_title + h2 + gap_strip
    labels = [
        ("DEC", "1", TEAL, CARD),
        ("DEC", "2", TEAL, CARD),
        ("DEC", "3", TEAL, CARD),
        ("DEC", "4", TEAL, CARD),
        ("DEC", "5", TEAL, CARD),
        ("JAN", "1", AMBER, CARD_JAN),
        ("JAN", "2", AMBER, CARD_JAN),
    ]
    for i, (month, num, accent, fill) in enumerate(labels):
        x = x0 + i * (box_w + gap)
        draw.rounded_rectangle((x, yb, x + box_w, yb + box_h), radius=16 * SCALE, fill=fill, outline=accent, width=3 * SCALE)
        mw = _text_width(draw, month, month_font)
        nw = _text_width(draw, num, day_font)
        sw = _text_width(draw, "SESSION", session_font)
        draw.text((x + (box_w - mw) // 2, yb + 18 * SCALE), month, font=month_font, fill=accent)
        draw.text((x + (box_w - nw) // 2, yb + 46 * SCALE), num, font=day_font, fill=TEXT)
        draw.text((x + (box_w - sw) // 2, yb + 92 * SCALE), "SESSION", font=session_font, fill=MUTED)

    return base.convert("RGB").resize((W, H), Image.Resampling.LANCZOS)


def main() -> None:
    cover = build_cover()
    cover.save(OUT, quality=96, subsampling=0)
    print(f"Wrote {OUT} ({cover.size[0]}x{cover.size[1]})")


if __name__ == "__main__":
    main()
