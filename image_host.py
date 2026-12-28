"""Upload local images to a public URL for Instagram Graph API."""

from __future__ import annotations

import base64
import io
import os
import time
from pathlib import Path
from typing import Callable

import requests
from PIL import Image

BROWSER_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)
# Avoid Expect: 100-continue — some hosts (including Catbox) return 412 otherwise.
REQUEST_HEADERS = {"User-Agent": BROWSER_USER_AGENT, "Expect": ""}

TRUSTED_IMAGE_CDN_PREFIXES = (
    "https://files.catbox.moe/",
    "https://litter.catbox.moe/",
    "https://d.uguu.se/",
    "https://n.uguu.se/",
)


def _verify_public_image_url(url: str) -> bool:
    """Return True when URL serves a direct image Instagram can fetch."""
    try:
        response = requests.head(url, headers=REQUEST_HEADERS, timeout=30, allow_redirects=True)
        if response.status_code >= 400:
            response = requests.get(
                url,
                headers={**REQUEST_HEADERS, "Range": "bytes=0-511"},
                timeout=30,
                allow_redirects=True,
            )
        content_type = response.headers.get("Content-Type", "").lower()
        if content_type.startswith("image/"):
            return True
        if "text/html" in content_type:
            return False
    except requests.RequestException as exc:
        if url.startswith(TRUSTED_IMAGE_CDN_PREFIXES):
            print(f"Could not probe {url} locally ({exc}) — trusting CDN URL")
            return True
        return False
    return False


GITHUB_MEDIA_BRANCH = "instagram-media"
GITHUB_PROBE_ATTEMPTS = 5
GITHUB_PROBE_SECONDS = 2


def _upload_to_github(file_path: Path) -> str:
    """
    Serve the image from this repository's raw URL (the repository must be public).

    Each upload is a single-file commit without a parent. The media branch is moved to it,
    so main and the size of a normal checkout are not affected.
    """
    token = os.getenv("GITHUB_TOKEN", "").strip()
    repo = os.getenv("GITHUB_REPOSITORY", "").strip()
    if not token or not repo:
        raise ValueError("GITHUB_TOKEN or GITHUB_REPOSITORY is not set")
    print("Uploading image to GitHub...")
    api = f"{os.getenv('GITHUB_API_URL', 'https://api.github.com')}/repos/{repo}/git"
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"}

    def create(kind: str, payload: dict) -> str:
        response = requests.post(f"{api}/{kind}", json=payload, headers=headers, timeout=60)
        response.raise_for_status()
        return response.json()["sha"]

    content = base64.b64encode(file_path.read_bytes()).decode("ascii")
    blob = create("blobs", {"content": content, "encoding": "base64"})
    entry = {"path": file_path.name, "mode": "100644", "type": "blob", "sha": blob}
    tree = create("trees", {"tree": [entry]})
    commit = create("commits", {"message": f"Host {file_path.name}", "tree": tree, "parents": []})

    response = requests.patch(
        f"{api}/refs/heads/{GITHUB_MEDIA_BRANCH}",
        json={"sha": commit, "force": True},
        headers=headers,
        timeout=60,
    )
    if response.status_code in {404, 422}:  # The branch does not exist yet.
        response = requests.post(
            f"{api}/refs",
            json={"ref": f"refs/heads/{GITHUB_MEDIA_BRANCH}", "sha": commit},
            headers=headers,
            timeout=60,
        )
    response.raise_for_status()

    url = f"https://raw.githubusercontent.com/{repo}/{commit}/{file_path.name}"
    for attempt in range(1, GITHUB_PROBE_ATTEMPTS + 1):
        if _verify_public_image_url(url):
            break
        if attempt < GITHUB_PROBE_ATTEMPTS:
            time.sleep(GITHUB_PROBE_SECONDS)
    print(f"Hosted at GitHub — {url}")
    return url


def _upload_to_catbox(file_path: Path) -> str:
    print("Uploading image to Catbox...")
    with file_path.open("rb") as handle:
        response = requests.post(
            "https://catbox.moe/user/api.php",
            data={"reqtype": "fileupload"},
            files={"fileToUpload": (file_path.name, handle, "image/png")},
            headers=REQUEST_HEADERS,
            timeout=60,
        )
    response.raise_for_status()
    url = response.text.strip()
    if not url.startswith("https://"):
        raise ValueError(f"Unexpected Catbox response: {url[:200]}")
    print(f"Hosted at Catbox — {url}")
    return url


def _upload_to_litterbox(file_path: Path) -> str:
    print("Uploading image to Litterbox...")
    with file_path.open("rb") as handle:
        response = requests.post(
            "https://litterbox.catbox.moe/resources/internals/api.php",
            data={"reqtype": "fileupload", "time": "24h"},
            files={"fileToUpload": (file_path.name, handle, "image/png")},
            headers=REQUEST_HEADERS,
            timeout=60,
        )
    response.raise_for_status()
    url = response.text.strip()
    if not url.startswith("https://"):
        raise ValueError(f"Unexpected Litterbox response: {url[:200]}")
    print(f"Hosted at Litterbox — {url}")
    return url


def _upload_to_uguu(file_path: Path) -> str:
    print("Uploading image to Uguu...")
    with file_path.open("rb") as handle:
        response = requests.post(
            "https://uguu.se/upload",
            files={"files[]": (file_path.name, handle, "image/png")},
            headers=REQUEST_HEADERS,
            timeout=60,
        )
    response.raise_for_status()
    payload = response.json()
    files = payload.get("files") or []
    if not files or not files[0].get("url"):
        raise ValueError(f"Unexpected Uguu response: {response.text[:200]}")
    url = files[0]["url"]
    print(f"Hosted at Uguu — {url}")
    return url


def _serves_size(url: str, size: tuple[int, int]) -> bool:
    """Last check before publishing: a story file must never go out as a post, or the reverse."""
    try:
        response = requests.get(url, headers=REQUEST_HEADERS, timeout=60)
        response.raise_for_status()
        actual = Image.open(io.BytesIO(response.content)).size
    except (requests.RequestException, OSError) as exc:
        print(f"Could not read the hosted image back ({type(exc).__name__}).")
        return False
    if actual != size:
        print(f"Hosted image is {actual[0]}x{actual[1]}, expected {size[0]}x{size[1]}.")
    return actual == size


def get_public_image_url(file_path: Path, size: tuple[int, int]) -> str:
    """
    Upload and return an Instagram-compatible direct image URL.

    Uses IMAGE_PUBLIC_BASE_URL when set, otherwise GitHub → Catbox → Litterbox → Uguu.
    """
    base_url = os.getenv("IMAGE_PUBLIC_BASE_URL", "").rstrip("/")
    if base_url:
        url = f"{base_url}/{file_path.name}"
        if not _serves_size(url, size):
            raise RuntimeError(f"{url} does not serve the expected image")
        return url

    uploaders: list[tuple[str, Callable[[Path], str]]] = [
        ("GitHub", _upload_to_github),
        ("Catbox", _upload_to_catbox),
        ("Litterbox", _upload_to_litterbox),
        ("Uguu", _upload_to_uguu),
    ]
    errors: list[str] = []

    for name, upload in uploaders:
        try:
            url = upload(file_path)
            if _verify_public_image_url(url) and _serves_size(url, size):
                return url
            print(f"{name} does not serve the expected image — trying next host...")
            errors.append(f"{name}: URL does not serve the expected image")
        except (requests.RequestException, ValueError) as exc:
            errors.append(f"{name}: {exc}")
            print(f"{name} failed — trying next host...")

    raise RuntimeError("All image hosts failed — " + "; ".join(errors))


def get_public_image_urls(file_paths: list[Path], size: tuple[int, int]) -> list[str]:
    """Upload every slide; any single failure aborts so nothing partial is published."""
    urls: list[str] = []
    for index, path in enumerate(file_paths, 1):
        try:
            urls.append(get_public_image_url(path, size))
        except RuntimeError as exc:
            raise RuntimeError(f"Slide {index}/{len(file_paths)} could not be hosted: {exc}") from exc
    return urls
