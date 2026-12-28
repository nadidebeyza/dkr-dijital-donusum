from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import canvas  # noqa: E402
import config  # noqa: E402
import gemini_client as gc  # noqa: E402
import image_gen  # noqa: E402
from main import compose_caption  # noqa: E402

GOOD_CAPTION = "İhtarınızın ulaştığını kanıtlamanız gerekebilir. KEP bunu kayıt altına alır. Bize DM'den yazın."


def plan(headline="E-İmzanızın Süresi Ne Zaman Doluyor?", subline="", caption=GOOD_CAPTION):
    return gc.ContentPlan("kep-nedir", "kep_bilgi", "single", [gc.Slide(headline, subline)], caption)


@pytest.mark.parametrize(
    "bad",
    [
        plan(headline="Şirketiniz İçin KEP Adresi Almanın En Kolay ve Güvenli"),
        plan(headline="Muhasebe Ofisleri ve"),
        plan(subline="Yenileme tarihini takip eder ve"),
        plan(subline="Belgelerinizi inceleriz,"),
        plan(caption="KEP ile yazışmalarınız kayıt altında. Ayrıca belgelerinizi"),
        plan(caption="KEP ile yazışmalarınız kayıt altında. Ayrıca..."),
        plan(caption="KEP ile yazışmalarınız kayıt altında. " * 60),
    ],
)
@pytest.mark.parametrize("kind", ["story", "post"])
def test_cut_off_texts_are_rejected(bad, kind):
    with pytest.raises(ValueError):
        gc.check_complete_texts(bad, kind)


@pytest.mark.parametrize("caption", [GOOD_CAPTION, GOOD_CAPTION + " 📩", "Bize 'BELGE' yazın, listeyi gönderelim!"])
def test_complete_texts_are_accepted(caption):
    gc.check_complete_texts(plan(subline="Tarihi birlikte kontrol edelim.", caption=caption), "story")


def test_headline_is_not_clipped():
    data = {"topic_id": "kep-nedir", "caption": "Metin.", "slides": [{"headline": "bir iki üç dört beş altı yedi sekiz dokuz"}]}
    assert len(gc.normalize_plan(data, "post").slides[0].headline.split()) == 9


def test_overlong_text_raises_instead_of_being_cut():
    with pytest.raises(canvas.TextOverflowError):
        canvas.check_text_fits("Kısa Başlık", "çok uzun bir cümle " * 20, config.POST_SIZE)


def test_caption_is_cleaned():
    assert gc._clean_caption("**Önemli** bilgi. #kep #eimza\n\n\n\nBize yazın.") == "Önemli bilgi.\n\nBize yazın."


def test_caption_has_at_most_five_hashtags():
    item = plan()
    item.hashtags = ["#malimüşavir", "#kep", "#yenişirket", "#fazla"]
    tags = [word for word in compose_caption(item).split() if word.startswith("#")]
    assert tags == ["#malimüşavir", "#kep", "#eimza", "#kadıköy", "#üsküdar"]


def test_story_and_post_address_different_readers():
    for day in range(1, 8):
        assert gc.audience_for("story", date(2027, 1, day)) != gc.audience_for("post", date(2027, 1, day))


def test_prompt_can_be_built():
    prompt = gc.build_prompt("post", [], other_history=[], today=date(2027, 1, 4), rejection_note="too long")
    assert gc.audience_for("post", date(2027, 1, 4)) in prompt and "too long" in prompt


def test_used_up_quota_moves_to_the_backup_model(monkeypatch):
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "a")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "t")
    monkeypatch.delenv("CLOUDFLARE_IMAGE_MODEL", raising=False)
    calls = []

    def request(account, token, model, prompt, width, height, reference=None):
        calls.append(model)
        if model == image_gen.CLOUDFLARE_BACKUP_MODEL:
            return Image.new("RGB", (width, height)), ""
        return None, "AiError: Bad input: not allowed"

    monkeypatch.setattr(image_gen, "_cloudflare_request", request)
    result = image_gen.generate_cloudflare_image("scene", config.POST_SIZE)
    assert result is not None
    assert calls == [image_gen.CLOUDFLARE_DEFAULT_MODEL, image_gen.CLOUDFLARE_BACKUP_MODEL]


@pytest.mark.parametrize("kind", ["story", "post"])
def test_every_topic_headline_fits_and_the_offline_plan_works(kind):
    size = config.STORY_SIZE if kind == "story" else config.POST_SIZE
    for topic in gc.load_topics():
        canvas.check_text_fits(gc.title_case(topic["headline"]), "", size)
    assert gc.offline_plan(kind, history=[], other_history=[]).slides


def test_object_scenes_do_not_ask_for_people():
    still = image_gen.build_image_prompt("a leather notebook on a romantic wooden desk, no people", "still")
    assert "Turkish people" not in still and "no people" in still
    assert "Turkish people" in image_gen.build_image_prompt("a teacher in a classroom", "place")


@pytest.mark.parametrize("text", ["Acıbadem'deki ofisimize bekleriz.", "Merkezimize gelin.", "Acıbadem'deyiz."])
def test_the_office_is_never_promoted(text):
    from content_history import find_banned_phrases

    assert find_banned_phrases(text)
    assert not find_banned_phrases("Kadıköy ve Üsküdar'daki muhasebe ofisleri için uzaktan başvuru.")


@pytest.mark.parametrize("role", ["cover", "story"])
def test_logo_is_on_every_image(role):
    size = config.STORY_SIZE if role == "story" else config.POST_SIZE
    dark = Image.new("RGB", size, (10, 10, 10))
    rendered = canvas.render_slide(dark, size, canvas.SlideText("Kısa Bir Başlık", role=role))
    margin = int(size[0] * config.EDGE_MARGIN_RATIO)
    top = int(size[1] * config.STORY_TOP_ZONE_RATIO) if role == "story" else 0
    assert rendered.size == size
    left, right = rendered.getpixel((margin + 60, top + 8)), rendered.getpixel((size[0] - margin - 60, top + 8))
    logo_side, other_side = (left, right) if role == "story" else (right, left)
    assert logo_side == (255, 255, 255) and other_side != (255, 255, 255)
    if role == "story":  # The bookmark reaches the top edge; Instagram's white profile name stays readable on it.
        assert rendered.getpixel((margin + 60, 2)) == config.BRAND_NAVY


def test_accepted_texts_always_render_on_a_carousel_cover():
    image = Image.new("RGB", config.POST_SIZE)
    for topic in gc.load_topics():
        headline = gc.title_case(topic["headline"])
        for subline in ("", "Gönderim ve teslim zamanını resmi olarak kaydeder, süreci sizin için kolaylaştırır."):
            canvas.check_text_fits(headline, subline, config.POST_SIZE)
            canvas.render_slide(image, config.POST_SIZE, canvas.SlideText(headline, subline, role="cover", swipe=True))


def test_headline_lines_are_balanced():
    _, lines = canvas.fit_headline("Başvuru İçin Bize Ulaşın", config.POST_SIZE, 800)
    assert lines == ["Başvuru İçin", "Bize Ulaşın"]
