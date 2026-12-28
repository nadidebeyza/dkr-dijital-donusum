"""Turkish special days: fixed texts, so a greeting never depends on generated wording."""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta
from functools import lru_cache
from typing import Any
from zoneinfo import ZoneInfo

import config
from gemini_client import ContentPlan, Slide

TURKEY = ZoneInfo("Europe/Istanbul")
PILLAR = "ozel_gun"
TOPIC_PREFIX = "ozel-"


def today_in_turkey() -> date:
    return datetime.now(TURKEY).date()


@lru_cache(maxsize=1)
def _load() -> dict[str, Any]:
    return json.loads(config.SPECIAL_DAYS_PATH.read_text(encoding="utf-8"))


def _nth_weekday(year: int, month: int, weekday: int, nth: int) -> date:
    first = date(year, month, 1)
    offset = (weekday - first.isoweekday()) % 7
    return first + timedelta(days=offset + 7 * (nth - 1))


def _falls_on(rule: str, day: date) -> bool:
    if rule.startswith("nth:"):
        month, weekday, nth = (int(part) for part in rule.split(":")[1:])
        return _nth_weekday(day.year, month, weekday, nth) == day
    if rule.startswith("table:"):
        return day.isoformat() in _load()["movable_dates"][rule.split(":", 1)[1]]
    return rule == day.strftime("%m-%d")


def warn_if_dates_missing(day: date) -> None:
    """Religious days move every year. Say so in the log instead of guessing a date."""
    for name, dates in _load()["movable_dates"].items():
        if name != "_doc" and not any(value.startswith(f"{day.year}-") for value in dates):
            print(f"Warning: data/special_days.json has no {day.year} date for '{name}' — add it from the Diyanet calendar.")


def find_special_day(day: date) -> dict[str, Any] | None:
    """A religious holiday wins when two special days share a date."""
    matches = [item for item in _load()["days"] if _falls_on(item["date"], day)]
    matches.sort(key=lambda item: not item["date"].startswith("table:"))
    return matches[0] if matches else None


def special_plan(kind: str, day: date, history: list[dict[str, Any]]) -> ContentPlan | None:
    """The greeting for this day, or None when there is none or it was already published."""
    item = find_special_day(day)
    if item is None:
        return None
    topic_id = f"{TOPIC_PREFIX}{item['id']}-{day.year}"
    if any(entry.get("topic_id") == topic_id for entry in history):
        return None
    text = item[kind]
    return ContentPlan(
        topic_id=topic_id,
        pillar=PILLAR,
        format="story" if kind == "story" else "single",
        slides=[
            Slide(
                headline=text["headline"],
                subline=text["subline"],
                image_prompt=text["scene"],
                visual="place",
                background=text["background"],
            )
        ],
        caption=item["caption"],
        hashtags=list(item["hashtags"]),
        show_contact=item["type"] == "meslek",
    )
