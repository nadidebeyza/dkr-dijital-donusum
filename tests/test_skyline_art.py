from __future__ import annotations

import io
import sys
from pathlib import Path

import pytest
import requests
from PIL import Image, ImageStat

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
import gemini_client as gc  # noqa: E402
import image_gen  # noqa: E402
import main  # noqa: E402
import skyline_art as art  # noqa: E402
import visual_world as vw  # noqa: E402
from image_gen import DRAWN_SCENE, SlideImage  # noqa: E402

SMALL = (270, 338)


def test_every_place_and_pillar_has_a_drawing():
    assert set(art.LANDMARKS) == set(vw.PLACES)
    assert set(art.PILLAR_OBJECTS) == set(vw.DEFAULT_OBJECTS)


@pytest.mark.parametrize("place", vw.PLACES)
def test_places_are_drawn_and_never_plain(place):
    scene = art.draw_scene(SMALL, place)
    assert scene.size == SMALL
    assert min(ImageStat.Stat(scene).stddev) > 20


@pytest.mark.parametrize("symbol", art.OBJECTS)
def test_objects_change_the_scene(symbol):
    plain, scene = art.draw_scene(SMALL, "camlica"), art.draw_scene(SMALL, "camlica", symbol)
    assert plain.tobytes() != scene.tobytes()


@pytest.mark.parametrize("headline, pillar, expected", [
    ("E-İmzanızın Süresi Ne Zaman Doluyor?", "eimza_bilgi", "hourglass"),
    ("Ofise Gelmeden Başvurun", "basvuru_sureci", "phone"),
    ("E-İmza Nedir?", "eimza_bilgi", "pen"),
    ("KEP Nedir?", "kep_bilgi", "envelope"),
    ("Cumhuriyet Bayramı Kutlu Olsun", "ozel_gun", ""),
])
def test_object_fits_the_headline(headline, pillar, expected):
    assert art.choose_object(headline, pillar) == expected


def test_a_post_does_not_repeat_an_object():
    used: list[str] = []
    for _ in range(gc.CAROUSEL_MAX):
        used.append(art.choose_object("KEP Nedir?", "kep_bilgi", used))
    assert len(set(used)) == gc.CAROUSEL_MAX


def test_a_post_is_never_half_photo_half_drawing(tmp_path, monkeypatch):
    results = iter([
        SlideImage(Image.new("RGB", config.POST_SIZE, "white"), "cloudflare"),
        SlideImage(Image.new("RGB", config.POST_SIZE, "white"), DRAWN_SCENE),
    ])
    drawn = []
    monkeypatch.setattr(main, "get_slide_image", lambda **_: next(results))
    monkeypatch.setattr(main, "draw_scene", lambda size, place, symbol: drawn.append(symbol) or Image.new("RGB", size))
    slides = [gc.Slide("KEP Nedir?", place="camlica"), gc.Slide(gc.CTA_HEADLINE, place="kuzguncuk")]
    main.render_plan(gc.ContentPlan("kep-nedir", "kep_bilgi", "carousel", slides, "Yazın."), "post", tmp_path)
    assert drawn == ["envelope", "phone"]


def test_ai_refines_the_drawing_and_gets_it_as_reference(monkeypatch):
    sent = {}

    def fake(scene, size, visual, *, prompt, reference):
        sent.update(prompt=prompt, reference=reference)
        return reference.copy()

    monkeypatch.setattr(image_gen, "generate_cloudflare_image", fake)
    result = image_gen.get_slide_image(
        scene="", photo_tags=[], size=config.POST_SIZE, usage={}, visual="world", place="kiz-kulesi", symbol="pen"
    )
    assert result.source == "cloudflare" and sent["reference"].size == config.POST_SIZE
    assert "Maiden's Tower" in sent["prompt"] and "glass pen" in sent["prompt"]


def test_an_ai_picture_that_strays_is_replaced_by_the_drawing(monkeypatch):
    monkeypatch.setattr(
        image_gen, "generate_cloudflare_image", lambda *_, **__: Image.new("RGB", config.POST_SIZE, "white")
    )
    result = image_gen.get_slide_image(
        scene="", photo_tags=[], size=config.POST_SIZE, usage={}, visual="world", place="camlica", symbol="envelope"
    )
    assert result.source == DRAWN_SCENE


def test_reference_is_sent_within_cloudflares_limit(monkeypatch):
    seen = {}

    def fake_post(url, headers, files, timeout):
        seen.update(files)
        raise requests.ConnectionError

    monkeypatch.setattr(image_gen.requests, "post", fake_post)
    image_gen._cloudflare_request("a", "t", "flux-2-klein-9b", "p", 1088, 1920, Image.new("RGB", config.STORY_SIZE))
    assert max(Image.open(io.BytesIO(seen["input_image_0"][1])).size) < 512


def test_refine_prompts_are_not_cut():
    assert set(art.OBJECT_WORDS) == set(art.OBJECTS)
    for place in vw.PLACES:
        for symbol in art.OBJECTS:
            assert len(image_gen.build_refine_prompt(place, symbol)) < image_gen.CLOUDFLARE_PROMPT_LIMIT
