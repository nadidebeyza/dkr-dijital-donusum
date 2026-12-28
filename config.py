"""Layout constants and environment-backed settings for DKR TÜRKKEP automation."""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
ASSETS_DIR = BASE_DIR / "assets"
PHOTOS_DIR = ASSETS_DIR / "photos"
OUTPUT_DIR = BASE_DIR / "output"

BUSINESS_FACTS_PATH = DATA_DIR / "business_facts.json"
TOPICS_PATH = DATA_DIR / "topics.json"
SPECIAL_DAYS_PATH = DATA_DIR / "special_days.json"
PHOTOS_MANIFEST_PATH = PHOTOS_DIR / "photos.json"

POST_SIZE = (1080, 1350)
STORY_SIZE = (1080, 1920)

EDGE_MARGIN_RATIO = 0.065
# One type scale, as a share of the width. A story is read on a full screen, so it is slightly larger.
TYPE_SCALE = {
    "post": {"headline": 0.075, "subline": 0.0375, "contact": 0.031, "gap_subline": 0.026, "gap_button": 0.036, "gap_contact": 0.03},
    "story": {"headline": 0.084, "subline": 0.041, "contact": 0.034, "gap_subline": 0.042, "gap_button": 0.056, "gap_contact": 0.036},
}
STORY_SAFE_ZONE_RATIO = 0.15
STORY_TOP_ZONE_RATIO = 0.13  # Instagram draws the profile bar above this.
LOGO_PATH = ASSETS_DIR / "logos" / "dkr.png"
LOGO_WIDTH_RATIO = 0.2
HEADLINE_MAX_LINES = 3
SUBLINE_MAX_LINES = 3
HEADLINE_MAX_WORDS = 8

# Used only for the plain branded fallback background (from the DKR website).
BRAND_NAVY_DARK = (1, 24, 53)
BRAND_NAVY = (4, 37, 86)
BRAND_BLUE = (8, 73, 166)
BRAND_RED = (193, 18, 30)
BRAND_WHITE = (245, 246, 248)
FLAG_RED = (227, 10, 23)

# Instagram shows at most 5 hashtags per post (since December 2025).
MAX_HASHTAGS = 5
LOCAL_HASHTAGS = ("#kadıköy", "#üsküdar")
SERVICE_AREA_LINE = "Kadıköy ve Üsküdar'da KEP ve e-imza"
SERVICE_HASHTAGS = ("#kep", "#eimza")


def env(name: str, default: str = "") -> str:
    return (os.getenv(name) or default).strip()


def env_int(name: str, default: int) -> int:
    raw = env(name)
    try:
        return int(raw) if raw else default
    except ValueError:
        print(f"Warning: {name} is not an integer — using default {default}.")
        return default


def brand_name() -> str:
    return env("BRAND_NAME", "DKR TÜRKKEP Başvuru Merkezi")


def history_size() -> int:
    return env_int("CONTENT_HISTORY_SIZE", 30)


def pillar_cooldown() -> int:
    return env_int("PILLAR_COOLDOWN", 2)


def duplicate_retries() -> int:
    return max(1, env_int("DUPLICATE_CONTENT_RETRIES", 5))


def cross_channel_lookback() -> int:
    """How many of the other channel's posts count as 'the same content'."""
    return max(0, env_int("CROSS_CHANNEL_LOOKBACK", 10))

# "ai": the AI works the drawing out in more detail while the free quota lasts. "drawn": only the drawing.
PICTURE_SOURCE = "ai"
