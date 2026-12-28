"""One picture world for every post: real places in Kadıköy and Üsküdar meeting luminous digital objects.

The places are described here, not by the text model, so landmarks stay recognisable and the look stays the same.
The text model only writes the digital object that explains the slide.
"""

from __future__ import annotations

from typing import Any, Iterable

PLACES: dict[str, str] = {
    "kiz-kulesi": (
        "Maiden's Tower, a small pale stone tower with a dark dome and a thin spire, standing alone on its tiny islet "
        "in the middle of the Bosphorus with open water on every side, seen from the Üsküdar shore"
    ),
    "haydarpasa": (
        "Haydarpaşa railway station in Kadıköy, a monumental sandstone building with two round corner towers and "
        "steep pointed roofs rising directly from the waterfront, seen from the sea"
    ),
    "kuzguncuk": (
        "a narrow sloping street in Kuzguncuk, Üsküdar, lined with colorful three-storey wooden houses with bay windows"
    ),
    "kadikoy-iskele": (
        "the Kadıköy ferry pier with a classic white Istanbul passenger ferry arriving and a few seagulls in the air"
    ),
    "bogaz-koprusu": (
        "the Bosphorus suspension bridge seen from the Beylerbeyi shore in Üsküdar, with old waterfront mansions below"
    ),
    "moda-tramvay": "the small nostalgic red tram on a tree-lined cobbled street in Moda, Kadıköy",
    "uskudar-sahil": (
        "the wide stone steps of the Üsküdar waterfront with the silhouettes of the old city's domes and minarets "
        "across the calm Bosphorus"
    ),
    "moda-sahil": "the Moda seaside in Kadıköy with umbrella pines, rocks and the Princes' Islands on the horizon",
    "camlica": "the view from Çamlıca hill in Üsküdar over rooftops and trees down to the winding Bosphorus",
    "fenerbahce": "the old white Fenerbahçe lighthouse in Kadıköy beside a quiet marina with sailing boats",
}

# Used when the text model gives no object.
DEFAULT_OBJECTS: dict[str, str] = {
    "kep_bilgi": "a large translucent glass envelope with a glowing round seal, floating and leaving a fine trail of light",
    "eimza_bilgi": "a giant elegant fountain pen made of glass and light, drawing one flowing luminous line through the air",
    "basvuru_sureci": "four floating glass stepping stones of light leading forward, the last one glowing brightest",
    "kurumsal": "a ring of translucent glass folders connected by fine lines of light",
    "sss": "a floating glass sphere with a small glowing envelope and a pen of light inside",
    "konum_guven": "a tall luminous glass map pin hovering gently, with rings of light spreading around it",
    "cta_kampanya": "an open translucent glass envelope releasing a warm stream of light",
}
FALLBACK_OBJECT = DEFAULT_OBJECTS["kep_bilgi"]


def choose_places(count: int, *histories: Iterable[dict[str, Any]]) -> list[str]:
    """The places that were not shown for the longest time, across stories and posts."""
    entries = [entry for history in histories for entry in history]
    entries.sort(key=lambda entry: str(entry.get("published_at", "")))
    last_seen: dict[str, int] = {}
    for index, entry in enumerate(entries):
        for place in entry.get("places") or []:
            last_seen[place] = index
    ranked = sorted(PLACES, key=lambda place: last_seen.get(place, -1))
    return [ranked[index % len(ranked)] for index in range(count)]


def build_scene(place: str, digital_object: str, pillar: str = "") -> str:
    detail = digital_object.strip().rstrip(".") or DEFAULT_OBJECTS.get(pillar, FALLBACK_OBJECT)
    return (
        f"{PLACES[place]}. In the foreground, large and clearly the main subject, {detail}. "
        "Its light reflects softly on the real surroundings, as if it belongs there"
    )
