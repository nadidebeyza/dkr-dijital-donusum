from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
import special_days as sd  # noqa: E402
from content_history import build_entry, find_banned_phrases, plan_texts  # noqa: E402
from gemini_client import check_complete_texts  # noqa: E402
from main import compose_caption, obtain_plan  # noqa: E402

DAYS = sd._load()["days"]


@pytest.mark.parametrize(
    ("day", "expected"),
    [
        ("2027-01-01", "yilbasi"),
        ("2027-02-08", "ramazan-baslangici"),
        ("2027-03-09", "ramazan-bayrami"),
        ("2027-04-23", "23-nisan"),
        ("2027-05-09", "anneler-gunu"),
        ("2027-05-16", "kurban-bayrami"),
        ("2027-06-20", "babalar-gunu"),
        ("2027-10-29", "29-ekim"),
        ("2027-11-10", "10-kasim"),
        ("2028-05-14", "anneler-gunu"),
        ("2027-05-02", None),
        ("2027-10-30", None),
    ],
)
def test_calendar(day, expected):
    found = sd.find_special_day(date.fromisoformat(day))
    assert (found["id"] if found else None) == expected


@pytest.mark.parametrize("item", DAYS, ids=[item["id"] for item in DAYS])
@pytest.mark.parametrize("kind", ["story", "post"])
def test_every_greeting_is_complete_and_compliant(item, kind, monkeypatch):
    monkeypatch.setattr(sd, "find_special_day", lambda day: item)
    plan = sd.special_plan(kind, date(2027, 1, 1), [])
    check_complete_texts(plan, kind)
    assert find_banned_phrases(*plan_texts(plan)) == []
    assert plan.slides[0].background in ("flag", "dark") or plan.slides[0].image_prompt
    assert len(plan.hashtags) <= config.MAX_HASHTAGS


def test_days_of_remembrance_carry_no_advertising(monkeypatch):
    monkeypatch.setenv("BUSINESS_PHONE", "+90 (500) 000 00 00")
    plan = sd.special_plan("post", date(2027, 11, 10), [])
    caption = compose_caption(plan)
    assert "+90" not in caption and "#kep" not in caption


def test_a_greeting_is_published_once_and_returns_next_year():
    plan = sd.special_plan("post", date(2027, 10, 29), [])
    history = [build_entry(plan)]
    assert sd.special_plan("post", date(2027, 10, 29), history) is None
    assert sd.special_plan("post", date(2028, 10, 29), history) is not None


def test_preview_date_cannot_be_published():
    with pytest.raises(ValueError):
        obtain_plan("post", dry_run=False, model=None, day=date(2027, 10, 29))
