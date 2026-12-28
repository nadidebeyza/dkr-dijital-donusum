"""Compose slides: crop the photo, add a bottom gradient, then the headline and text lines."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Literal

from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

import config
from fonts_loader import load_bold_font, load_regular_font

Role = Literal["cover", "content", "cta", "story"]
Font = ImageFont.FreeTypeFont | ImageFont.ImageFont

WHITE = (255, 255, 255)
SWIPE_SPACE_RATIO = 0.1


@dataclass
class SlideText:
    headline: str
    subline: str = ""
    role: Role = "content"
    contact_lines: list[str] = field(default_factory=list)
    shade: tuple[int, int, int] = config.BRAND_NAVY_DARK
    accent: bool = True
    button: str = ""
    swipe: bool = False


def cover_crop(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    return ImageOps.fit(image.convert("RGB"), size, method=Image.Resampling.LANCZOS, centering=(0.5, 0.45))


def apply_bottom_gradient(
    image: Image.Image, start_y: int, max_alpha: int = 225, color: tuple[int, int, int] = config.BRAND_NAVY_DARK
) -> Image.Image:
    width, height = image.size
    start_y = max(0, min(start_y, height - 1))
    mask = Image.new("L", (1, height), 0)
    span = max(1, height - start_y)
    for y in range(start_y, height):
        t = (y - start_y) / span
        mask.putpixel((0, y), int(max_alpha * min(1.0, t * 1.6) ** 1.2))
    mask = mask.resize((width, height))
    shade = Image.new("RGB", (width, height), color)
    return Image.composite(shade, image, mask)


def _text_width(font: Font, text: str) -> int:
    left, _, right, _ = font.getbbox(text)
    return int(right - left)


def _line_height(font: Font) -> int:
    _, top, _, bottom = font.getbbox("ÇĞİŞÖÜgjy")
    return int(bottom - top)


def wrap_text(text: str, font: Font, max_width: int) -> list[str]:
    lines: list[str] = []
    current = ""
    for word in text.split():
        candidate = f"{current} {word}".strip()
        if current and _text_width(font, candidate) > max_width:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines


class TextOverflowError(ValueError):
    """The text cannot be shown in full. Never cut it: ask for a shorter text instead."""


def balance_lines(text: str, font: Font, max_width: int) -> list[str]:
    """Same number of lines with even lengths, so no single word is left on the last line."""
    lines = wrap_text(text, font, max_width)
    best = lines
    width = max_width
    while len(lines) > 1 and width > max_width * 0.5:
        width -= max(4, max_width // 60)
        candidate = wrap_text(text, font, width)
        if len(candidate) != len(lines) or any(_text_width(font, line) > width for line in candidate):
            break
        best = candidate
    return best


def fit_text(text: str, load, size: int, max_width: int, max_lines: int, min_ratio: float) -> tuple[Font, list[str]]:
    """Largest font at or below size that shows the whole text."""
    minimum = int(size * min_ratio)
    while size >= minimum:
        font = load(size)
        lines = wrap_text(text, font, max_width)
        if len(lines) <= max_lines and all(_text_width(font, line) <= max_width for line in lines):
            return font, lines
        size = min(size - 1, int(size * 0.94))
    raise TextOverflowError(f"text does not fit on the image in full: '{text}'")


def type_scale(size: tuple[int, int]) -> dict[str, float]:
    return config.TYPE_SCALE["story" if size[1] / size[0] > 1.5 else "post"]


def fit_headline(text: str, size: tuple[int, int], max_width: int) -> tuple[Font, list[str]]:
    font_size = int(size[0] * type_scale(size)["headline"])
    font, _ = fit_text(text, load_bold_font, font_size, max_width, config.HEADLINE_MAX_LINES, 0.7)
    return font, balance_lines(text, font, max_width)


def fit_subline(text: str, size: tuple[int, int], max_width: int) -> tuple[Font, list[str]]:
    font_size = int(size[0] * type_scale(size)["subline"])
    font, _ = fit_text(text, load_regular_font, font_size, max_width, config.SUBLINE_MAX_LINES, 0.8)
    return font, balance_lines(text, font, max_width)


def check_text_fits(headline: str, subline: str, size: tuple[int, int]) -> None:
    """Raise TextOverflowError when this frame cannot show both texts in full."""
    width = size[0]
    # The narrowest case: a carousel cover, where the swipe arrow takes some room.
    max_width = width - 2 * int(width * config.EDGE_MARGIN_RATIO) - int(width * SWIPE_SPACE_RATIO)
    fit_headline(headline, size, max_width)
    if subline:
        fit_subline(subline, size, max_width)


@lru_cache(maxsize=4)
def _logo(width: int) -> Image.Image | None:
    if not config.LOGO_PATH.exists():
        print(f"Warning: logo missing — add {config.LOGO_PATH.name} to assets/logos.")
        return None
    logo = Image.open(config.LOGO_PATH).convert("RGBA")
    logo = logo.crop(logo.getchannel("A").getbbox())
    return logo.resize((width, round(logo.height * width / logo.width)), Image.Resampling.LANCZOS)


def _rounded_mask(size: tuple[int, int], radius: int, corners=(True, True, True, True)) -> Image.Image:
    """Antialiased rounded rectangle."""
    big = Image.new("L", (size[0] * 4, size[1] * 4), 0)
    ImageDraw.Draw(big).rounded_rectangle(
        [0, 0, big.width - 1, big.height - 1], radius=radius * 4, fill=255, corners=corners
    )
    return big.resize(size, Image.Resampling.LANCZOS)


def _darken(image: Image.Image, mask: Image.Image, blur: float, strength: float) -> Image.Image:
    soft = mask.filter(ImageFilter.GaussianBlur(blur)).point(lambda value: min(255, int(value * strength)))
    return Image.composite(Image.new("RGB", image.size, (0, 8, 22)), image, soft)


def place_logo(image: Image.Image, margin: int, story: bool) -> Image.Image:
    """The unmodified logo on a white label, hanging from the top edge like a bookmark.

    Top right on a post. Top left on a story, where Instagram prints the profile name in white over the
    top of the picture: that part of the bookmark is navy, so the name stays readable.
    """
    width, height = image.size
    logo = _logo(int(width * config.LOGO_WIDTH_RATIO))
    if logo is None:
        return image
    pad = int(width * 0.02)
    label = (logo.width + 2 * pad, logo.height + 2 * pad)
    left = margin if story else width - margin - label[0]
    top = int(height * config.STORY_TOP_ZONE_RATIO) if story else 0
    ribbon = (label[0], top + label[1])
    mask = _rounded_mask(ribbon, int(width * 0.022), (False, False, True, True))

    shadow = Image.new("L", image.size, 0)
    shadow.paste(mask, (left, int(width * 0.006)))
    image = _darken(image, shadow, width * 0.014, 0.4)
    face = Image.new("RGB", ribbon, WHITE)
    face.paste(config.BRAND_NAVY, (0, 0, ribbon[0], top))
    if story:
        face.paste(config.BRAND_RED, (0, top - int(width * 0.007), ribbon[0], top))
    image.paste(face, (left, 0), mask)
    image.paste(logo, (left + pad, top + pad), logo)
    return image


def _button_size(font: Font, text: str) -> tuple[int, int]:
    height = int(_line_height(font) * 2.1)
    return _text_width(font, text) + int(height * 1.1), height


def _draw_swipe_arrow(image: Image.Image, margin: int) -> None:
    """A small round arrow on a carousel cover: there is more to see."""
    width, height = image.size
    d = int(width * 0.075)
    x, y = width - margin - d, height - margin - d
    image.paste((255, 255, 255), (x, y), _rounded_mask((d, d), d // 2))
    draw = ImageDraw.Draw(image)
    cx, cy, r, w = x + d / 2, y + d / 2, d * 0.2, max(3, d // 15)
    draw.line([(cx - r, cy), (cx + r, cy)], fill=config.BRAND_NAVY, width=w)
    draw.line([(cx, cy - r), (cx + r, cy), (cx, cy + r)], fill=config.BRAND_NAVY, width=w, joint="curve")


def render_slide(background: Image.Image, size: tuple[int, int], text: SlideText) -> Image.Image:
    width, height = size
    margin = int(width * config.EDGE_MARGIN_RATIO)
    scale = type_scale(size)
    story = text.role == "story"
    safe_bottom = height - (int(height * config.STORY_SAFE_ZONE_RATIO) if story else margin)
    max_width = width - 2 * margin
    # Keep the swipe arrow clear of the text.
    sub_width = max_width - int(width * SWIPE_SPACE_RATIO) if text.swipe else max_width
    head_width = max_width if text.subline else sub_width

    # Every item is (text, font, x, y from the block top, colour); heights add up as we go.
    items: list[tuple[str, Font, int, int, tuple[int, int, int]]] = []
    y = 0

    def add_lines(lines: list[str], font: Font, gap: float, color: tuple[int, int, int]) -> None:
        nonlocal y
        line_h = _line_height(font)
        for index, line in enumerate(lines):
            if index:
                y += int(line_h * gap)
            items.append((line, font, margin, y, color))
            y += line_h

    head_font, head_lines = fit_headline(text.headline, size, head_width)
    add_lines(head_lines, head_font, 0.2, WHITE)
    if text.subline:
        sub_font, sub_lines = fit_subline(text.subline, size, sub_width)
        y += int(width * scale["gap_subline"])
        add_lines(sub_lines, sub_font, 0.42 if story else 0.35, (232, 237, 246))

    contact_size = int(width * scale["contact"])
    button_box = None
    if text.button:
        button_font = load_bold_font(contact_size)
        button_w, button_h = _button_size(button_font, text.button)
        y += int(width * scale["gap_button"])
        button_box = (margin, y, button_w, button_h)
        items.append((text.button, button_font, margin + int(button_h * 0.55), y + (button_h - _line_height(button_font)) // 2, WHITE))
        y += button_h
    if text.contact_lines:
        joined = "   |   ".join(text.contact_lines)
        try:
            contact_font, lines = fit_text(joined, load_regular_font, contact_size, max_width, 1, 0.8)
        except TextOverflowError:
            contact_font, lines = load_regular_font(contact_size), text.contact_lines
            for line in lines:
                font, _ = fit_text(line, load_regular_font, contact_size, max_width, 1, 0.4)
                contact_font = min(contact_font, font, key=lambda item: item.size)
        y += int(width * scale["gap_contact"])
        add_lines(lines, contact_font, 0.45, (232, 237, 246))

    block_top = safe_bottom - y
    image = cover_crop(background, size)
    image = apply_bottom_gradient(image, block_top - int(height * 0.22), color=text.shade)

    def draw_items(draw: ImageDraw.ImageDraw, fill=None) -> None:
        for line, font, x, offset, color in items:
            _, top, _, _ = font.getbbox("ÇĞİŞÖÜgjy")  # One reference for every line keeps the spacing even.
            draw.text((x, block_top + offset - int(top)), line, font=font, fill=color if fill is None else fill)

    shadow = Image.new("L", size, 0)
    draw_items(ImageDraw.Draw(shadow), fill=255)
    image = _darken(image, shadow, width * 0.007, 0.75)

    if text.accent:
        bar = max(6, int(width * 0.007))
        bar_y = block_top - int(width * 0.036)
        ImageDraw.Draw(image).rounded_rectangle(
            [margin, bar_y, margin + int(width * 0.085), bar_y + bar], radius=bar // 2, fill=config.BRAND_RED
        )
    if button_box:
        x, offset, w, h = button_box
        image.paste(config.BRAND_RED, (x, block_top + offset), _rounded_mask((w, h), h // 2))
    draw_items(ImageDraw.Draw(image))
    if text.swipe:
        _draw_swipe_arrow(image, margin)
    return place_logo(image, margin, story)


def save_image(image: Image.Image, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    image.convert("RGB").save(path, format="PNG", optimize=True)
    return path
