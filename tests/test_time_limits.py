from __future__ import annotations

import sys
from pathlib import Path

import pytest
import requests
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
import gemini_client as gc  # noqa: E402
import image_gen  # noqa: E402
import main  # noqa: E402


@pytest.fixture(autouse=True)
def keys(monkeypatch):
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "a")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "t")
    monkeypatch.delenv("CLOUDFLARE_IMAGE_MODEL", raising=False)
    monkeypatch.setattr(image_gen, "_image_deadline", None)


def test_a_silent_image_service_is_asked_once_per_model_and_not_for_every_slide(tmp_path, monkeypatch):
    calls = []

    def silent(url, **kwargs):
        calls.append(kwargs["timeout"])
        raise requests.ReadTimeout

    monkeypatch.setattr(image_gen.requests, "post", silent)
    slides = [gc.Slide(f"Başlık {i}", place="camlica", visual="world") for i in range(5)]
    paths, _ = main.render_plan(gc.ContentPlan("kep-nedir", "kep_bilgi", "carousel", slides, "Yazın."), "post", tmp_path)
    assert len(paths) == 5
    assert calls == [image_gen.CLOUDFLARE_TIMEOUT_SECONDS] * 2


def test_no_image_is_requested_after_the_time_is_up(monkeypatch):
    monkeypatch.setattr(image_gen, "_image_deadline", 0.0)
    monkeypatch.setattr(image_gen, "_cloudflare_request", lambda *_: pytest.fail("too late"))
    assert image_gen.generate_cloudflare_image("scene", config.POST_SIZE) is None


def test_text_model_timeout_moves_to_the_next_model_and_respects_the_deadline(monkeypatch):
    class ReadTimeout(Exception):
        pass

    asked = []

    def call(client, model, prompt):
        asked.append(model)
        if model == "a":
            raise ReadTimeout
        return {"ok": True}

    monkeypatch.setattr(gc, "_call_model", call)
    assert gc._generate_once(None, ["a", "b"], "p") == {"ok": True}
    assert asked == ["a", "b"]
    with pytest.raises(RuntimeError, match="used up"):
        gc._generate_once(None, ["a", "b"], "p", deadline=0.0)
    assert asked == ["a", "b"]


def test_everything_fits_in_the_github_job():
    assert gc.TEXT_BUDGET_SECONDS + image_gen.IMAGE_BUDGET_SECONDS + 2 * image_gen.CLOUDFLARE_TIMEOUT_SECONDS < 16 * 60
