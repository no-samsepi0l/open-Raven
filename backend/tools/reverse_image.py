"""Multi-source reverse image search: reasoning-model visual identity ranking for human review + strict >= 95% gate."""

from __future__ import annotations

import asyncio
import io
import logging
import time
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import httpx
from ddgs import DDGS
from google.genai import types
from PIL import Image
from pydantic import BaseModel, Field

from backend.schemas.investigation import ReverseImageSample

if TYPE_CHECKING:
    from backend.agents.base import AgentContext

logger = logging.getLogger(__name__)

REVERSE_IMAGE_MIN_IDENTITY_SCORE = 95
COMMONS_API_URL = "https://commons.wikimedia.org/w/api.php"
SERPAPI_SEARCH_URL = "https://serpapi.com/search.json"


@dataclass
class _CandidateVisualHit:
    source: str
    title: str
    page_url: str
    image_url: str
    lat: float | None = None
    lng: float | None = None
    jpeg_bytes: bytes | None = None


class _RawSingleMatchAudit(BaseModel):
    candidate_number: int = Field(ge=1, le=8)
    is_exact_same_physical_place: bool = False
    identity_score: int = Field(default=0, ge=0, le=100)
    extracted_location_name: str | None = None
    major_structural_contradictions: list[str] = Field(default_factory=list)
    critical_justification: str = ""


class _RawReverseImageAuditOutput(BaseModel):
    audits: list[_RawSingleMatchAudit] = Field(default_factory=list)


def _crop_target_for_reverse(image_bytes: bytes, bbox_0_1000: list[int] | None) -> bytes:
    """Optionally crops the target building/landmark on [0, 1000] to isolate the subject."""
    if not bbox_0_1000 or len(bbox_0_1000) != 4:
        return image_bytes
    try:
        ymin, xmin, ymax, xmax = (max(0, min(1000, int(v))) for v in bbox_0_1000)
        if ymax - ymin < 60 or xmax - xmin < 60:
            return image_bytes
        with Image.open(io.BytesIO(image_bytes)) as img:
            rgb = img.convert("RGB")
            w, h = rgb.size
            pad_x = int(w * 0.08)
            pad_y = int(h * 0.08)
            left = max(0, int((xmin / 1000.0) * w) - pad_x)
            top = max(0, int((ymin / 1000.0) * h) - pad_y)
            right = min(w, int((xmax / 1000.0) * w) + pad_x)
            bottom = min(h, int((ymax / 1000.0) * h) + pad_y)
            crop = rgb.crop((left, top, right, bottom))
            crop.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            crop.save(buf, format="JPEG", quality=88)
            return buf.getvalue()
    except Exception:
        return image_bytes


def _normalize_candidate_thumb(raw_bytes: bytes) -> bytes | None:
    """Validates and normalizes a remote thumbnail to a compact JPEG (<= 768px) for Gemini comparison and UI display."""
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            rgb = img.convert("RGB")
            if rgb.width < 80 or rgb.height < 80:
                return None
            rgb.thumbnail((768, 768), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=84)
            return buf.getvalue()
    except Exception:
        return None


def _ddgs_images_sync(query: str, max_results: int = 5) -> list[_CandidateVisualHit]:
    hits: list[_CandidateVisualHit] = []
    try:
        with DDGS(timeout=8) as ddgs:
            raw = list(ddgs.images(query, safesearch="off", max_results=max_results))
        for item in raw:
            thumb = str(item.get("thumbnail") or item.get("image") or "").strip()
            page = str(item.get("url") or item.get("image") or "").strip()
            title = str(item.get("title") or "").strip()
            if thumb and title:
                hits.append(
                    _CandidateVisualHit(
                        source="ddgs_images",
                        title=title,
                        page_url=page,
                        image_url=thumb,
                    )
                )
    except Exception as exc:
        logger.debug("DDGS images unavailable (%s): %s", query, exc)
    return hits


async def _search_wikimedia_visual_candidates(
    query: str,
    client: httpx.AsyncClient,
    limit: int = 4,
) -> list[_CandidateVisualHit]:
    hits: list[_CandidateVisualHit] = []
    params = {
        "action": "query",
        "generator": "search",
        "gsrsearch": query,
        "gsrnamespace": 6,
        "gsrlimit": limit,
        "prop": "imageinfo|coordinates",
        "iiprop": "url|mime",
        "iiurlwidth": 800,
        "format": "json",
    }
    try:
        resp = await client.get(COMMONS_API_URL, params=params)
        if resp.status_code != 200:
            return []
        pages = ((resp.json() or {}).get("query") or {}).get("pages") or {}
        for page in pages.values():
            if not isinstance(page, dict):
                continue
            infos = page.get("imageinfo") or []
            if not infos:
                continue
            ii = infos[0]
            mime = str(ii.get("mime") or "")
            if not mime.startswith("image/") or "svg" in mime:
                continue
            thumb = str(ii.get("thumburl") or ii.get("url") or "").strip()
            desc_url = str(ii.get("descriptionurl") or thumb).strip()
            title = str(page.get("title") or "").replace("File:", "").strip()
            coords = page.get("coordinates") or []
            lat = float(coords[0]["lat"]) if coords and "lat" in coords[0] else None
            lng = float(coords[0]["lon"]) if coords and "lon" in coords[0] else None
            if thumb and title:
                hits.append(
                    _CandidateVisualHit(
                        source="wikimedia_commons",
                        title=title,
                        page_url=desc_url,
                        image_url=thumb,
                        lat=lat,
                        lng=lng,
                    )
                )
    except Exception as exc:
        logger.debug("Wikimedia visual search unavailable (%s): %s", query, exc)
    return hits


async def _search_serpapi_google_lens_optional(
    query: str,
    api_key: str,
    client: httpx.AsyncClient,
    *,
    image_url_for_lens: str | None = None,
) -> list[_CandidateVisualHit]:
    """
    Queries SerpApi (optional):
      - If a public `image_url_for_lens` is provided: true pixel-based `engine=google_lens` + `engine=yandex_images`.
      - Otherwise: dual visual search via `google_images` + `yandex_images` (Yandex excels on facades/Europe/Asia).
    """
    clean_key = api_key.strip()
    if not clean_key:
        return []
    hits: list[_CandidateVisualHit] = []

    if image_url_for_lens and image_url_for_lens.startswith(("http://", "https://")):
        # True pixel-based Google Lens + Yandex Reverse Image search
        try:
            r_lens = await client.get(
                SERPAPI_SEARCH_URL,
                params={"engine": "google_lens", "url": image_url_for_lens, "api_key": clean_key},
            )
            if r_lens.status_code == 200:
                for item in (r_lens.json().get("visual_matches") or [])[:4]:
                    thumb = str(item.get("thumbnail") or "").strip()
                    link = str(item.get("link") or "").strip()
                    title = str(item.get("title") or "").strip()
                    if thumb and title:
                        hits.append(
                            _CandidateVisualHit(
                                source="google_lens_serpapi",
                                title=title,
                                page_url=link,
                                image_url=thumb,
                            )
                        )
        except Exception:
            pass

        try:
            r_yan = await client.get(
                SERPAPI_SEARCH_URL,
                params={"engine": "yandex_images", "url": image_url_for_lens, "api_key": clean_key},
            )
            if r_yan.status_code == 200:
                data_y = r_yan.json()
                for item in (data_y.get("similar_images") or data_y.get("images_results") or [])[:3]:
                    thumb = str(item.get("thumbnail") or item.get("original") or "").strip()
                    link = str(item.get("link") or "").strip()
                    title = str(item.get("title") or "Yandex visual match").strip()
                    if thumb:
                        hits.append(
                            _CandidateVisualHit(
                                source="yandex_serpapi",
                                title=title,
                                page_url=link,
                                image_url=thumb,
                            )
                        )
        except Exception:
            pass
        if hits:
            return hits

    # Multi-engine text-to-image fallback (Google Images + Yandex Images)
    for engine, src_label, q_param in (
        ("google_images", "google_images_serpapi", "q"),
        ("yandex_images", "yandex_serpapi", "text"),
    ):
        try:
            params: dict[str, Any] = {"engine": engine, q_param: query, "api_key": clean_key}
            if engine == "google_images":
                params["num"] = 4
            resp = await client.get(SERPAPI_SEARCH_URL, params=params)
            if resp.status_code != 200:
                continue
            for item in (resp.json().get("images_results") or [])[:3]:
                thumb = str(item.get("thumbnail") or item.get("original") or "").strip()
                link = str(item.get("link") or "").strip()
                title = str(item.get("title") or "").strip()
                if thumb and title:
                    hits.append(
                        _CandidateVisualHit(
                            source=src_label,
                            title=title,
                            page_url=link,
                            image_url=thumb,
                        )
                    )
        except Exception:
            continue
    return hits


def filter_verified_reverse_matches(
    candidates: list[_CandidateVisualHit],
    audits: list[_RawSingleMatchAudit],
    *,
    min_score: int = REVERSE_IMAGE_MIN_IDENTITY_SCORE,
) -> tuple[list[dict[str, Any]], int]:
    """
    Strict deterministic filter for the AI: automatically rejects any result below `min_score` (95%)
    or carrying any major structural contradiction.
    """
    verified: list[dict[str, Any]] = []
    best_raw_score = 0
    for audit in audits:
        best_raw_score = max(best_raw_score, int(audit.identity_score))
        idx = audit.candidate_number - 1
        if idx < 0 or idx >= len(candidates):
            continue
        has_contradictions = any(str(c).strip() for c in (audit.major_structural_contradictions or []))
        if not audit.is_exact_same_physical_place or int(audit.identity_score) < min_score or has_contradictions:
            continue
        cand = candidates[idx]
        entry: dict[str, Any] = {
            "source": cand.source,
            "title": cand.title,
            "url": cand.page_url,
            "identity_score": int(audit.identity_score),
            "extracted_location": audit.extracted_location_name or cand.title,
            "justification": audit.critical_justification,
        }
        if cand.lat is not None and cand.lng is not None:
            entry["lat"] = round(cand.lat, 6)
            entry["lng"] = round(cand.lng, 6)
        verified.append(entry)

    verified.sort(key=lambda x: int(x["identity_score"]), reverse=True)
    return verified, best_raw_score


async def reverse_image_search_and_verify(
    *,
    visual_query: str,
    ctx: AgentContext,
    secondary_query: str | None = None,
    crop_bbox_0_1000: list[int] | None = None,
    serpapi_api_key: str = "",
    user_agent: str = "OpenRaven-GEOINT/1.0",
) -> tuple[dict[str, Any], int]:
    """
    Fetches candidate visual samples, ranks them by AI similarity score (0..100%),
    stores them in `ctx.state.reverse_image_samples` (with proxied thumbnails so the user
    can manually confirm or reject each sample), and only allows the AI to use samples
    scoring >= 95% automatically.
    """
    t0 = time.monotonic()
    clean_query = visual_query.strip()
    if not clean_query:
        return {"accepted": False, "error": "Empty visual query.", "verified_matches": []}, 0

    async with httpx.AsyncClient(
        timeout=httpx.Timeout(8.5, connect=4.5),
        follow_redirects=True,
        headers={"User-Agent": user_agent},
    ) as client:
        tasks: list[Any] = [
            asyncio.to_thread(_ddgs_images_sync, clean_query, 4),
            _search_wikimedia_visual_candidates(clean_query, client, limit=3),
            _search_serpapi_google_lens_optional(clean_query, serpapi_api_key, client),
        ]
        if secondary_query and secondary_query.strip() and secondary_query.strip() != clean_query:
            tasks.append(asyncio.to_thread(_ddgs_images_sync, secondary_query.strip(), 3))
            tasks.append(_search_wikimedia_visual_candidates(secondary_query.strip(), client, limit=2))

        batches = await asyncio.gather(*tasks)
        flat_hits = [h for batch in batches for h in batch]

        existing_page_urls = {s.page_url for s in ctx.state.reverse_image_samples}
        merged: list[_CandidateVisualHit] = []
        seen_urls: set[str] = set()
        for hit in flat_hits:
            if hit.image_url not in seen_urls and hit.page_url not in existing_page_urls:
                seen_urls.add(hit.image_url)
                merged.append(hit)
            if len(merged) >= 7:
                break

        async def _dl(hit: _CandidateVisualHit) -> _CandidateVisualHit | None:
            try:
                r = await client.get(hit.image_url)
                if r.status_code == 200 and len(r.content) <= 2_500_000:
                    norm = _normalize_candidate_thumb(r.content)
                    if norm:
                        hit.jpeg_bytes = norm
                        return hit
            except Exception:
                pass
            return None

        dl_results = await asyncio.gather(*(_dl(h) for h in merged[:6]))
        downloaded = [h for h in dl_results if h is not None][:5]

    if not downloaded:
        elapsed = int((time.monotonic() - t0) * 1000)
        return (
            {
                "accepted": False,
                "threshold_required": REVERSE_IMAGE_MIN_IDENTITY_SCORE,
                "best_score": 0,
                "verified_matches": [],
                "message": "No candidate images retrieved — disregard.",
            },
            elapsed,
        )

    target_crop = _crop_target_for_reverse(
        ctx.full_res_image_bytes or ctx.gemini_image_bytes,
        crop_bbox_0_1000,
    )
    crop_proxy_url: str | None = None
    if ctx.session_store is not None:
        crop_id = f"revcrop_{uuid.uuid4().hex[:6]}"
        crop_proxy_url = ctx.session_store.register_photo(
            ctx.state.investigation_id,
            crop_id,
            target_crop,
            media_type="image/jpeg",
        )

    contents: list[Any] = [types.Part.from_bytes(data=target_crop, mime_type="image/jpeg")]
    desc_lines = ["IMAGE #0 = Target photo (or crop of the searched building/place)."]
    for idx, cand in enumerate(downloaded, start=1):
        assert cand.jpeg_bytes is not None
        contents.append(types.Part.from_bytes(data=cand.jpeg_bytes, mime_type="image/jpeg"))
        desc_lines.append(f"CANDIDATE #{idx} ({cand.source}) — Title: {cand.title} | URL: {cand.page_url}")

    audit_prompt = (
        "\n".join(desc_lines)
        + "\n\nVISUAL AUDIT AND RANKING MISSION (REVERSE IMAGE SAMPLES):\n"
        "Evaluate EACH candidate #1..#N (you must provide 1 `audits` entry per candidate) by comparing its pixels "
        "and exact architectural geometry against IMAGE #0 (window counts/shapes, floor count, roofline, facade "
        "ornamentation, street/neighbor layout, and signage):\n"
        "- List ANY structural discrepancy in `major_structural_contradictions` (empty list ONLY if zero major "
        "structural contradictions exist).\n"
        "- 0 to 45: Clearly a different place.\n"
        "- 46 to 74: Similar architectural style or regional lookalike, but a different building -> "
        "is_exact_same_physical_place=false.\n"
        "- 75 to 94: Strong resemblance (different angle, different season, or possibly the same street) but not proven "
        "at 95% -> is_exact_same_physical_place=false (will be shown to the human user for manual confirmation).\n"
        "- 95 to 100 ONLY: >= 95% certainty that it is THE EXACT SAME PHYSICAL BUILDING / LANDMARK with ZERO major "
        "structural contradictions (`major_structural_contradictions=[]`) -> is_exact_same_physical_place=true. "
        "If ANY major structural mismatch exists (different floor count, window rhythm, roofline, or facade bays), "
        "you MUST cap `identity_score` <= 74 and set `is_exact_same_physical_place=false`.\n"
        "Fill in `extracted_location_name` (city + street/landmark mentioned in the title/URL) and `critical_justification` in English."
    )
    contents.append(audit_prompt)

    audit_out, _ = await ctx.gateway.generate_structured(
        contents=contents,
        response_schema=_RawReverseImageAuditOutput,
        config=ctx.state.config,
        role="reasoning",
        thinking_level="low",
        api_keys=ctx.api_keys,
        paid_api_key=ctx.paid_api_key,
        openrouter_api_keys=ctx.openrouter_api_keys,
        timeout_override_s=ctx.call_timeout_seconds(floor_s=20.0, ceiling_s=45.0),
        deadline_monotonic=ctx.deadline_monotonic,
        on_model_switch=None,
    )

    audit_by_num = {a.candidate_number: a for a in audit_out.audits}
    new_samples: list[ReverseImageSample] = []
    for idx, cand in enumerate(downloaded, start=1):
        aud = audit_by_num.get(idx)
        score = int(aud.identity_score) if aud else 15
        has_contradictions = bool(
            aud and any(str(c).strip() for c in (aud.major_structural_contradictions or []))
        )
        exact_95 = bool(
            aud
            and aud.is_exact_same_physical_place
            and score >= REVERSE_IMAGE_MIN_IDENTITY_SCORE
            and not has_contradictions
        )
        sample_id = f"rev_{ctx.state.current_cycle}_{uuid.uuid4().hex[:6]}"
        proxy_url = None
        if ctx.session_store is not None and cand.jpeg_bytes:
            proxy_url = ctx.session_store.register_photo(
                ctx.state.investigation_id,
                sample_id,
                cand.jpeg_bytes,
                media_type="image/jpeg",
            )
        new_samples.append(
            ReverseImageSample(
                id=sample_id,
                cycle=ctx.state.current_cycle,
                source=cand.source,
                title=cand.title,
                page_url=cand.page_url,
                image_url=cand.image_url,
                proxy_url=proxy_url,
                crop_proxy_url=crop_proxy_url,
                extracted_location=(aud.extracted_location_name if aud and aud.extracted_location_name else cand.title),
                lat=cand.lat,
                lng=cand.lng,
                similarity_score=max(0, min(100, score)),
                is_exact_match_95=exact_95,
                ai_rationale=(
                    aud.critical_justification.strip()
                    if aud and aud.critical_justification
                    else "Candidate visual sample evaluated."
                ),
                user_decision="pending",
            )
        )

    # Sort all samples by descending AI visual similarity
    merged_samples = [*ctx.state.reverse_image_samples, *new_samples]
    merged_samples.sort(key=lambda s: s.similarity_score, reverse=True)
    ctx.state.reverse_image_samples = merged_samples[:10]

    ctx.emit(
        "reverse_samples_ready",
        {"samples": [s.model_dump(mode="json") for s in ctx.state.reverse_image_samples]},
        agent="GeoHypothesizerAgent",
    )

    verified_matches, best_score = filter_verified_reverse_matches(
        downloaded,
        audit_out.audits,
        min_score=REVERSE_IMAGE_MIN_IDENTITY_SCORE,
    )
    elapsed = int((time.monotonic() - t0) * 1000)

    if not verified_matches:
        return (
            {
                "accepted": False,
                "threshold_required": REVERSE_IMAGE_MIN_IDENTITY_SCORE,
                "best_rejected_score": best_score,
                "samples_presented_to_user": len(new_samples),
                "verified_matches": [],
                "message": (
                    f"THRESHOLD < 95% (best score {best_score}%): no sample auto-approved for the AI "
                    "(samples were ranked and shown to the user for optional manual confirmation). "
                    "Ignore them completely for this cycle to prevent false positives."
                ),
            },
            elapsed,
        )

    return (
        {
            "accepted": True,
            "threshold_required": REVERSE_IMAGE_MIN_IDENTITY_SCORE,
            "best_score": best_score,
            "verified_matches": verified_matches,
            "message": (
                f"EXACT MATCH CONFIRMED (>= {REVERSE_IMAGE_MIN_IDENTITY_SCORE}%): identical building verified. "
                "Lock its exact coordinates via geocode_place."
            ),
        },
        elapsed,
    )
