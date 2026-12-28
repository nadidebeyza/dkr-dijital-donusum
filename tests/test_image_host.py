from __future__ import annotations

import sys
from pathlib import Path

import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import image_host  # noqa: E402


class FakeResponse:
    def __init__(self, status=200, payload=None):
        self.status_code = status
        self._payload = payload or {}

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")


@pytest.fixture
def image(tmp_path, monkeypatch):
    monkeypatch.delenv("IMAGE_PUBLIC_BASE_URL", raising=False)
    monkeypatch.delenv("GITHUB_API_URL", raising=False)
    monkeypatch.setenv("GITHUB_TOKEN", "test-token")
    monkeypatch.setenv("GITHUB_REPOSITORY", "owner/repo")
    monkeypatch.setattr(image_host.time, "sleep", lambda _: None)
    monkeypatch.setattr(image_host, "_serves_size", lambda url, size: True)
    path = tmp_path / "final_story.png"
    path.write_bytes(b"png")
    return path


@pytest.mark.parametrize("branch_exists", [True, False])
def test_github_is_the_first_host(image, monkeypatch, branch_exists):
    calls = []

    def post(url, **kwargs):
        kind = url.rsplit("/", 1)[-1]
        calls.append((kind, kwargs["json"]))
        return FakeResponse(201, {"sha": f"{kind}-sha"})

    monkeypatch.setattr(image_host.requests, "post", post)
    monkeypatch.setattr(
        image_host.requests, "patch", lambda url, **kwargs: FakeResponse(200 if branch_exists else 422)
    )
    monkeypatch.setattr(image_host, "_verify_public_image_url", lambda url: True)

    url = image_host.get_public_image_url(image, (1080, 1920))

    assert url == "https://raw.githubusercontent.com/owner/repo/commits-sha/final_story.png"
    kinds = [kind for kind, _ in calls]
    assert kinds == ["blobs", "trees", "commits"] + ([] if branch_exists else ["refs"])
    assert dict(calls)["commits"]["parents"] == []


def test_github_failure_falls_back_to_the_next_host(image, monkeypatch):
    monkeypatch.setattr(image_host.requests, "post", lambda url, **kwargs: FakeResponse(403))
    monkeypatch.setattr(image_host, "_upload_to_catbox", lambda path: "https://files.catbox.moe/a.png")
    monkeypatch.setattr(image_host, "_verify_public_image_url", lambda url: True)
    assert image_host.get_public_image_url(image, (1080, 1920)) == "https://files.catbox.moe/a.png"


def test_github_is_skipped_without_a_token(image, monkeypatch):
    monkeypatch.delenv("GITHUB_TOKEN")
    monkeypatch.setattr(image_host, "_upload_to_catbox", lambda path: "https://files.catbox.moe/a.png")
    monkeypatch.setattr(image_host, "_verify_public_image_url", lambda url: True)
    assert image_host.get_public_image_url(image, (1080, 1920)) == "https://files.catbox.moe/a.png"


def test_a_story_file_is_never_accepted_as_a_post(monkeypatch):
    import io

    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (1080, 1920)).save(buffer, format="PNG")
    response = FakeResponse()
    response.content = buffer.getvalue()
    monkeypatch.setattr(image_host.requests, "get", lambda url, **kwargs: response)
    assert image_host._serves_size("https://example.com/a.png", (1080, 1920))
    assert not image_host._serves_size("https://example.com/a.png", (1080, 1350))
