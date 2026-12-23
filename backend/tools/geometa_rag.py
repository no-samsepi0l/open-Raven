"""Local offline GeoMeta RAG engine ($0, < 2 ms, zero external dependencies).

Indexes curated GeoGuessr/OSINT physical meta signatures (bollards, utility poles, license plates,
road markings, chevrons, street signs, postboxes, scripts/diacritics, architecture, phone prefixes)
to ground VLM hypotheses with deterministic country scores and disambiguation checklists.
"""

from __future__ import annotations

import json
import math
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from backend.schemas.investigation import VisualClue

KB_PATH = Path(__file__).resolve().parent.parent / "data" / "geometa_kb.json"
_TOKEN_RE = re.compile(r"[a-z0-9\u00c0-\u024f]+", re.IGNORECASE)

_SYNONYMS: dict[str, tuple[str, ...]] = {
    "bollard": ("guidepost", "delineator", "reflector"),
    "plate": ("license", "licence", "registration", "numberplate"),
    "crosswalk": ("zebra", "pedestrian", "crossing"),
    "mailbox": ("postbox", "pillar", "mail"),
    "chevron": ("curve", "arrow"),
    "guardrail": ("w-beam", "crash"),
    "phone": ("telephone", "prefix", "area", "tel"),
}

_GENERIC_STOP_TOKENS: frozenset[str] = frozenset(
    {
        "the", "and", "with", "for", "from", "into", "near", "over", "under", "along",
        "white", "black", "red", "blue", "green", "yellow", "orange", "gray", "grey", "brown",
        "metal", "steel", "plastic", "wood", "wooden", "concrete", "stone", "brick",
        "street", "road", "building", "buildings", "wall", "walls", "sign", "signs",
        "pole", "poles", "post", "posts", "balcony", "balconies", "window", "windows",
        "car", "cars", "vehicle", "vehicles", "curb", "curbs", "asphalt", "urban",
        "residential", "commercial", "modern", "apartment", "apartments", "city", "town",
        "rural", "village", "countryside", "suburban", "house", "houses", "roof", "roofs",
        "tree", "trees", "grass", "hedge", "hedges", "evergreen", "evergreens",
        "sidewalk", "pavement", "junction", "lane", "lanes", "parking", "lot",
        "block", "median", "highway", "expressway", "overhead", "verge", "shoulder",
        "hill", "hills", "compound", "perimeter", "divided", "dual", "carriageway",
        "track", "path", "dirt", "plain", "roadside", "elevated", "long", "line",
        "cylindrical", "framed", "double", "walkway", "paver", "cover", "gravel",
        "border", "foundation", "side", "corner", "lower", "upper", "smooth", "front", "rear",
        "europe", "european", "southern", "northern", "western", "eastern", "central",
        "small", "large", "tall", "narrow", "wide", "dark", "light", "curved", "flat",
    }
)

_LANGUAGE_TO_COUNTRIES: dict[str, frozenset[str]] = {
    "italian": frozenset({"italy", "switzerland", "san marino", "vatican"}),
    "french": frozenset({"france", "belgium", "switzerland", "luxembourg", "monaco", "canada"}),
    "german": frozenset({"germany", "austria", "switzerland", "liechtenstein", "luxembourg", "italy"}),
    "spanish": frozenset({"spain", "mexico", "argentina", "colombia", "chile", "peru", "uruguay", "ecuador"}),
    "portuguese": frozenset({"portugal", "brazil"}),
    "dutch": frozenset({"netherlands", "belgium"}),
    "polish": frozenset({"poland"}),
    "czech": frozenset({"czechia", "czech republic"}),
    "slovak": frozenset({"slovakia"}),
    "hungarian": frozenset({"hungary"}),
    "romanian": frozenset({"romania", "moldova"}),
    "turkish": frozenset({"turkey", "cyprus"}),
    "greek": frozenset({"greece", "cyprus"}),
    "japanese": frozenset({"japan"}),
    "korean": frozenset({"south korea", "korea"}),
    "ukrainian": frozenset({"ukraine"}),
    "russian": frozenset({"russia", "belarus", "kazakhstan", "ukraine"}),
    "swedish": frozenset({"sweden", "finland"}),
    "norwegian": frozenset({"norway"}),
    "danish": frozenset({"denmark"}),
    "finnish": frozenset({"finland"}),
    "estonian": frozenset({"estonia"}),
    "latvian": frozenset({"latvia"}),
    "lithuanian": frozenset({"lithuania"}),
}

_META_CLUE_CATEGORIES: frozenset[str] = frozenset(
    {
        "bollard",
        "utility_pole",
        "license_plate",
        "vehicle",
        "road_sign",
        "road_marking",
        "street_furniture",
        "drainage_curb",
        "soil_geology",
        "architecture",
        "language_script",
    }
)


def _tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text or "") if len(t) >= 2]


def _expand_query_tokens(tokens: list[str]) -> list[str]:
    expanded = list(tokens)
    seen = set(tokens)
    for tok in tokens:
        for base, syns in _SYNONYMS.items():
            if tok == base or tok in syns:
                for cand in (base, *syns):
                    if cand not in seen:
                        expanded.append(cand)
                        seen.add(cand)
    return expanded


@lru_cache(maxsize=1)
def _load_geometa_index() -> tuple[list[dict[str, Any]], dict[str, float], list[dict[str, float]], float]:
    """Load `geometa_kb.json` once and precompute BM25 IDF weights & term-frequency maps."""
    entries: list[dict[str, Any]] = json.loads(KB_PATH.read_text(encoding="utf-8"))
    n_docs = max(1, len(entries))
    df: dict[str, int] = {}
    doc_tfs: list[dict[str, float]] = []
    lengths: list[float] = []

    for entry in entries:
        # Weight keywords & title higher than prose for crisp visual feature matching
        weighted_fields = [
            (" ".join(entry.get("keywords") or []), 2.4),
            (str(entry.get("title") or ""), 1.8),
            (str(entry.get("category") or "").replace("_", " "), 1.6),
            (" ".join(entry.get("countries") or []), 1.3),
            (str(entry.get("signature") or ""), 1.0),
            (str(entry.get("disambiguation") or ""), 0.8),
        ]
        tf: dict[str, float] = {}
        doc_len = 0.0
        for field_text, weight in weighted_fields:
            for tok in _tokenize(field_text):
                tf[tok] = tf.get(tok, 0.0) + weight
                doc_len += weight
        doc_tfs.append(tf)
        lengths.append(max(1.0, doc_len))
        for tok in tf:
            df[tok] = df.get(tok, 0) + 1

    idf = {
        tok: math.log((n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
        for tok, freq in df.items()
    }
    avg_len = sum(lengths) / max(1, len(lengths))
    return entries, idf, doc_tfs, avg_len


def get_geometa_kb_size() -> int:
    entries, _, _, _ = _load_geometa_index()
    return len(entries)


def search_geometa_kb(
    query: str,
    *,
    category: str | None = None,
    region_hint: str | None = None,
    top_k: int = 5,
) -> dict[str, Any]:
    """
    Retrieve the best-matching physical OSINT/GeoMeta cards using hybrid BM25 + category boost.
    Returns matched cards, disambiguation checklists, and aggregated country priority scores.
    """
    entries, idf, doc_tfs, avg_len = _load_geometa_index()
    base_tokens = _tokenize(query)
    if region_hint:
        base_tokens.extend(_tokenize(region_hint))
    if not base_tokens and not category:
        return {"query": query, "match_count": 0, "matches": [], "country_rankings": []}

    # Deduplicate query tokens so repeated words across label/description/geo_implication
    # never artificially inflate BM25 or double-count distinctive_hits!
    unique_base_tokens = list(dict.fromkeys(base_tokens))
    base_token_set = set(unique_base_tokens)
    q_tokens = _expand_query_tokens(unique_base_tokens)
    cat_norm = (category or "").strip().lower()
    k1 = 1.4
    b = 0.65

    scored: list[tuple[float, dict[str, Any], int]] = []
    for entry, tf in zip(entries, doc_tfs, strict=True):
        doc_len = sum(tf.values()) or 1.0
        bm25 = 0.0
        distinctive_hits = 0
        for tok in q_tokens:
            freq = tf.get(tok, 0.0)
            if freq <= 0.0:
                continue
            tok_idf = idf.get(tok, 0.5)
            # Slight discount for expanded synonym tokens vs exact user query tokens
            tok_mult = 1.0 if tok in base_token_set else 0.45
            bm25 += tok_mult * tok_idf * ((freq * (k1 + 1.0)) / (freq + k1 * (1.0 - b + b * (doc_len / avg_len))))
            if tok in base_token_set and tok not in _GENERIC_STOP_TOKENS:
                distinctive_hits += 1

        # NEVER boost an entry with zero lexical match or purely generic stop-word overlap!
        if bm25 <= 0.15 or distinctive_hits == 0:
            continue

        entry_cat = str(entry.get("category") or "").lower()
        cat_matches = bool(cat_norm and entry_cat == cat_norm)
        # Guard against stray 1-word collisions on long multi-word queries across unrelated categories
        query_distinctive_count = sum(1 for t in base_token_set if t not in _GENERIC_STOP_TOKENS)
        if not cat_matches and query_distinctive_count >= 5 and distinctive_hits == 1 and bm25 < 3.0:
            continue

        if cat_matches:
            bm25 = bm25 * 1.25 + 0.45

        spec = float(entry.get("specificity") or 0.85)
        scored.append((bm25 * (0.7 + 0.3 * spec), entry, distinctive_hits))

    scored.sort(key=lambda pair: (pair[0], pair[2]), reverse=True)
    top_items = scored[: max(1, min(8, int(top_k)))]

    country_weights: dict[str, float] = {}
    country_metas: dict[str, list[str]] = {}
    matches_out: list[dict[str, Any]] = []
    for raw_sc, entry, dist_hits in top_items:
        matches_out.append(
            {
                "id": entry["id"],
                "category": entry["category"],
                "title": entry["title"],
                "countries": list(entry.get("countries") or []),
                "primary_countries": list(entry.get("primary_countries") or []),
                "signature": entry["signature"],
                "disambiguation": entry["disambiguation"],
                "specificity": float(entry.get("specificity") or 0.85),
                "score": round(raw_sc, 2),
                "distinctive_hits": dist_hits,
            }
        )
        prim_set = set(entry.get("primary_countries") or [])
        for c_name in entry.get("countries") or []:
            w = raw_sc * float(entry.get("specificity") or 0.85) * (1.25 if c_name in prim_set else 0.65)
            country_weights[c_name] = country_weights.get(c_name, 0.0) + w
            country_metas.setdefault(c_name, []).append(str(entry["id"]))

    total_cw = sum(country_weights.values()) or 1.0
    country_rankings = [
        {
            "country": cname,
            "relative_weight": round(cw / total_cw, 3),
            "matched_metas": country_metas.get(cname, [])[:4],
        }
        for cname, cw in sorted(country_weights.items(), key=lambda kv: kv[1], reverse=True)[:6]
    ]

    return {
        "query": query,
        "category": cat_norm or None,
        "match_count": len(matches_out),
        "matches": matches_out,
        "country_rankings": country_rankings,
    }


def build_forensic_geometa_brief(
    clues: list[VisualClue],
    *,
    detected_languages: list[str] | None = None,
    max_cards: int = 4,
) -> str:
    """
    Match high-precision physical OSINT meta clues (bollards, utility poles, license plates,
    road signs, road markings, scripts) against the local GeoMeta KB (< 2 ms) while strictly
    suppressing generic false positives (e.g. generic brick/balcony/metal pole matches).
    """
    relevant = [c for c in clues if c.category in _META_CLUE_CATEGORIES]
    if not relevant:
        return ""

    # Derive expected countries from clearly detected local languages (e.g. Italian -> Italy/CH/SM)
    lang_countries: set[str] = set()
    for lang in detected_languages or []:
        key = lang.strip().lower()
        for l_name, c_set in _LANGUAGE_TO_COUNTRIES.items():
            if l_name in key:
                lang_countries.update(c_set)

    best_by_id: dict[str, tuple[float, dict[str, Any]]] = {}
    for clue in relevant[:12]:
        q = f"{clue.label} {clue.description} {clue.ocr_text or ''} {clue.geo_implication}".strip()
        res = search_geometa_kb(q, category=clue.category, top_k=2)
        matches = res.get("matches") or []
        top_score = float(matches[0].get("score") or 0.0) if matches else 0.0
        top_primary = {str(c).strip().lower() for c in (matches[0].get("primary_countries") or [])} if matches else set()
        for idx_m, m in enumerate(matches):
            dist_hits = int(m.get("distinctive_hits") or 0)
            raw_score = float(m.get("score") or 0.0)
            sc = raw_score * max(0.45, float(clue.confidence))
            # Suppress noisy runner-up cards from unrelated countries when match #1 clearly dominates
            if idx_m > 0 and top_score > 0.0:
                m_primary = {str(c).strip().lower() for c in (m.get("primary_countries") or [])}
                if top_primary and m_primary and not (top_primary & m_primary) and raw_score < top_score * 0.80:
                    continue
            if clue.category == "architecture":
                # Architecture clues are noisy unless they hit a same-category regional vernacular signature
                if str(m.get("category") or "").lower() != "architecture" or dist_hits < 2 or sc < 9.5:
                    continue
            elif clue.category == "vehicle":
                # Generic vehicle clues must NOT pollute; only explicit same-category vehicle signatures qualify
                if str(m.get("category") or "").lower() != "vehicle" or dist_hits < 2 or sc < 6.0:
                    continue
            elif dist_hits < 2 or sc < 3.2:
                continue
            card_countries = {str(c).strip().lower() for c in (m.get("countries") or [])}
            if lang_countries and card_countries and not (lang_countries & card_countries):
                # Do NOT inject unrelated-country cards (e.g. Polish/Baltic cards on an Italian street)
                # unless the physical signature match is extraordinarily strong!
                if sc < 6.0 or dist_hits < 3:
                    continue
            mid = str(m["id"])
            prev = best_by_id.get(mid)
            if prev is None or sc > prev[0]:
                best_by_id[mid] = (sc, m)

    if not best_by_id:
        return ""

    ranked = sorted(best_by_id.values(), key=lambda item: item[0], reverse=True)[:max_cards]
    lines = [
        "\n=== LOCAL GEOMETA REFERENCE HINTS (VERIFY AGAINST OCR & VISUALS — DISCARD IF CONTRADICTED) ===",
    ]
    for _sc, card in ranked:
        countries_str = ", ".join(card["primary_countries"] or card["countries"][:3])
        lines.append(
            f"- [{card['category']}] {card['title']} -> Primary: {countries_str}\n"
            f"  Disambiguation: {card['disambiguation']}"
        )
    return "\n".join(lines) + "\n"
