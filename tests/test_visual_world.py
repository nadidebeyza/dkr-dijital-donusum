from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
import gemini_client as gc  # noqa: E402
import visual_world as vw  # noqa: E402
from content_history import build_entry  # noqa: E402
from image_gen import CLOUDFLARE_PROMPT_LIMIT, build_image_prompt  # noqa: E402


def make_plan(prompt="a pen of light drawing one line"):
    slides = [gc.Slide("Birinci Başlık", image_prompt=prompt), gc.Slide("İkinci Başlık")]
    return gc.ContentPlan("eimza-nedir", "eimza_bilgi", "carousel", slides, "Bize yazın.")


def test_every_slide_joins_a_place_and_an_object():
    plan = gc.assign_places(make_plan(), ["kiz-kulesi", "haydarpasa"])
    assert "Maiden's Tower" in plan.slides[0].image_prompt and "pen of light" in plan.slides[0].image_prompt
    assert "Haydarpaşa" in plan.slides[1].image_prompt
    assert vw.DEFAULT_OBJECTS["eimza_bilgi"] in plan.slides[1].image_prompt


def test_places_rotate_across_stories_and_posts():
    first = vw.choose_places(3)
    entry = build_entry(gc.assign_places(make_plan(), first))
    assert entry["places"] == first[:2]
    assert not set(first[:2]) & set(vw.choose_places(3, [entry], []))
    assert len(set(vw.choose_places(gc.CAROUSEL_MAX, [entry], []))) == gc.CAROUSEL_MAX


@pytest.mark.parametrize("place", vw.PLACES)
def test_scene_prompts_are_not_cut_and_have_no_people(place):
    for size in (config.STORY_SIZE, config.POST_SIZE):
        prompt = build_image_prompt(vw.build_scene(place, "word " * 40), "world", size)
        assert len(prompt) < CLOUDFLARE_PROMPT_LIMIT
        assert "Turkish people" not in prompt and "graphic illustration" in prompt


def test_the_text_model_is_told_the_places():
    prompt = gc.build_prompt("post", [], other_history=[], places=["kuzguncuk", "camlica"])
    assert "slide 1: a narrow sloping street in Kuzguncuk" in prompt and "slide 2: the view from Çamlıca" in prompt
