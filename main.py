#!/usr/bin/env python3
"""
DKR TÜRKKEP Başvuru Merkezi — daily Instagram feed post (single 4:5 image or carousel).

Never run without --dry-run locally: a normal run publishes to the real account.
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from PIL import Image

import canvas
import config
from content_history import load_history, other_kind, photo_usage_counts, photos_used_by, record_published
from gemini_client import ContentPlan, generate_plan, offline_plan, plan_summary, topics_by_id
from image_gen import DRAWN_SCENE, SlideImage, drawn_background, get_slide_image
from skyline_art import choose_object, draw_scene
from special_days import special_plan, today_in_turkey, warn_if_dates_missing

Kind = Literal["story", "post"]


def build_parser(description: str = "Generate and publish the daily DKR Instagram feed post.") -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Render images into output/ and print the plan without publishing",
    )
    parser.add_argument("--model", default=None, help="Gemini text model placed first in the fallback chain")
    parser.add_argument(
        "--format",
        choices=("single", "carousel"),
        default=None,
        help="Force the post format (default: chosen by the plan)",
    )
    parser.add_argument(
        "--date",
        type=lambda value: date.fromisoformat(value) if value else None,
        default=None,
        help="Preview another day, e.g. 2027-10-29 (only with --dry-run)",
    )
    return parser


def contact_lines() -> list[str]:
    website = config.env("BUSINESS_WEBSITE").removeprefix("https://").removeprefix("http://").rstrip("/")
    return [value for value in (config.env("BUSINESS_PHONE"), website) if value]


def compose_caption(plan: ContentPlan) -> str:
    if not plan.show_contact:
        return "\n\n".join((plan.caption.strip(), " ".join(plan.hashtags[: config.MAX_HASHTAGS])))

    footer = [
        ("📍", config.env("BUSINESS_ADDRESS")),
        ("📞", config.env("BUSINESS_PHONE")),
        ("🕘", config.env("BUSINESS_HOURS")),
        ("🌐", config.env("BUSINESS_WEBSITE")),
    ]
    missing = [name for name, (_, value) in zip(
        ("BUSINESS_ADDRESS", "BUSINESS_PHONE", "BUSINESS_HOURS", "BUSINESS_WEBSITE"), footer
    ) if not value]
    if missing:
        print("Warning: caption footer is missing " + ", ".join(missing))

    # One topic tag, the two services, then Kadıköy and Üsküdar.
    topic_tags = [tag for tag in plan.hashtags if tag not in config.SERVICE_HASHTAGS + config.LOCAL_HASHTAGS][:1]
    hashtags = list(dict.fromkeys([*topic_tags, *config.SERVICE_HASHTAGS, *config.LOCAL_HASHTAGS]))
    hashtags = hashtags[: config.MAX_HASHTAGS]
    parts = [plan.caption.strip()]
    footer_text = "\n".join(f"{icon} {value}" for icon, value in footer if value)
    if footer_text:
        parts.append(footer_text)
    parts.append(" ".join(hashtags))
    return "\n\n".join(parts)


def print_plan(plan: ContentPlan, caption: str | None, paths: list[Path]) -> None:
    print(plan_summary(plan))
    for path in paths:
        print(f"  Image: {path.relative_to(config.BASE_DIR)}")
    if caption is not None:
        print(f"\nCaption:\n{caption}\n")


def obtain_plan(
    kind: Kind, *, dry_run: bool, model: str | None, requested_format=None, day: date | None = None
) -> ContentPlan:
    if day is not None and not dry_run:
        raise ValueError("--date is only for previews; use it with --dry-run.")
    history = load_history(kind)
    day = day or today_in_turkey()
    warn_if_dates_missing(day)
    greeting = special_plan(kind, day, history)
    if greeting is not None:
        print(f"Special day: {greeting.topic_id}")
        return greeting
    if dry_run and not config.env("GEMINI_API_KEY"):
        print("Note: GEMINI_API_KEY is not set — dry run uses an offline plan from topics.json.")
        return offline_plan(kind, requested_format=requested_format, history=history)
    return generate_plan(kind, model=model, requested_format=requested_format, history=history)


def preflight(dry_run: bool) -> None:
    from instagram_setup import verify_instagram_setup

    if not dry_run:
        verify_instagram_setup()
        return
    if config.env("INSTAGRAM_ACCESS_TOKEN"):
        try:
            verify_instagram_setup()
        except Exception as exc:
            print(f"Warning (dry run): Instagram check failed — {exc}")


def render_plan(plan: ContentPlan, kind: Kind, out_dir: Path) -> tuple[list[Path], list[str]]:
    size = config.STORY_SIZE if kind == "story" else config.POST_SIZE
    topic = topics_by_id().get(plan.topic_id, {})
    tags = list(topic.get("photo_tags", []))
    usage = photo_usage_counts(kind)
    blocked = photos_used_by(other_kind(kind))
    used: set[str] = set()
    paths: list[Path] = []
    last = len(plan.slides) - 1

    symbols: list[str] = []
    for slide in plan.slides:
        symbols.append(choose_object(slide.headline, plan.pillar, symbols))
    sources: list[SlideImage] = []
    for slide, symbol in zip(plan.slides, symbols):
        if slide.background:
            source = SlideImage(drawn_background(slide.background, size), "drawn")
        elif any(earlier.source == DRAWN_SCENE for earlier in sources):
            # The whole post will be drawn, so asking the AI again only costs time and quota.
            source = SlideImage(draw_scene(size, slide.place, symbol), DRAWN_SCENE)
        else:
            source = get_slide_image(
                scene=slide.image_prompt or topic.get("description", ""),
                photo_tags=tags,
                size=size,
                usage=usage,
                exclude=used | blocked,
                visual=slide.visual,
                place=slide.place,
                symbol=symbol,
            )
        if source.photo:
            used.add(source.photo)
        sources.append(source)
        print(f"Slide {len(sources)}: {slide.visual} visual from {source.source}")
    if len({source.source == DRAWN_SCENE for source in sources}) > 1:
        # Two levels of detail in one post look careless, so the whole post is drawn.
        print("Note: not every slide got an AI image — drawing the whole post in one style.")
        used.clear()
        sources = [
            source if slide.background else SlideImage(draw_scene(size, slide.place, symbol), DRAWN_SCENE)
            for source, slide, symbol in zip(sources, plan.slides, symbols)
        ]

    for index, slide in enumerate(plan.slides):
        if kind == "story":
            # A story has no caption, so the way to reach us must be on the image.
            text = canvas.SlideText(slide.headline, slide.subline, role="story")
            if plan.show_contact:
                text.button, text.contact_lines = "Bilgi için DM'den yazın", contact_lines()
        elif plan.format == "carousel" and index == last:
            text = canvas.SlideText(
                slide.headline,
                config.SERVICE_AREA_LINE,
                role="cta",
                contact_lines=contact_lines(),
                button="DM'den yazın",
            )
        else:
            text = canvas.SlideText(
                slide.headline,
                slide.subline,
                role="cover" if index == 0 else "content",
                swipe=plan.format == "carousel" and index == 0,
            )

        source = sources[index]
        if slide.background:
            text.accent = False
            text.shade = (90, 0, 8) if slide.background == "flag" else (8, 8, 10)
        name = "final_story.png" if kind == "story" else f"final_post_{index + 1}.png"
        saved = canvas.save_image(canvas.render_slide(source.image, size, text), out_dir / name)
        with Image.open(saved) as rendered:
            if rendered.size != size:
                raise RuntimeError(
                    f"{saved.name} is {rendered.size[0]}x{rendered.size[1]}, "
                    f"expected {size[0]}x{size[1]} for a {kind}"
                )
        paths.append(saved)
    return paths, sorted(used)


def run_post_pipeline(
    *, dry_run: bool = False, model: str | None = None, requested_format=None, day: date | None = None
) -> None:
    preflight(dry_run)
    plan = obtain_plan("post", dry_run=dry_run, model=model, requested_format=requested_format, day=day)
    caption = compose_caption(plan)
    out_dir = config.OUTPUT_DIR if dry_run else config.BASE_DIR
    paths, photos = render_plan(plan, "post", out_dir)
    print_plan(plan, caption, paths)

    if dry_run:
        print("Dry run — nothing was published and history is unchanged.")
        return

    from image_host import get_public_image_urls
    from instagram_client import InstagramClient

    urls = get_public_image_urls(paths, config.POST_SIZE)
    client = InstagramClient()
    if plan.format == "carousel":
        media_id = client.publish_carousel(urls, caption)
    else:
        media_id = client.publish_post(urls[0], caption)
    print(f"Published post: media_id={media_id}")
    record_published("post", plan, photos)


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    args = build_parser().parse_args(argv)
    try:
        run_post_pipeline(dry_run=args.dry_run, model=args.model, requested_format=args.format, day=args.date)
        return 0
    except EnvironmentError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Post pipeline failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
