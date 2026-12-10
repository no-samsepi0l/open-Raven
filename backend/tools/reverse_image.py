"""True pixel-based Google Lens & Google Cloud Vision Web Detection reverse image search (100% user-triggered on-demand)."""

from __future__ import annotations

import asyncio
import base64
import io
import logging
import time
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import urlparse

import httpx
from PIL import Image
from pydantic import BaseModel, Field

from backend.schemas.investigation import ReverseImageSample
from backend.schemas.models import GoogleLensKnowledgeGraph, GoogleLensSearchResponse

if TYPE_CHECKING:
    from backend.core.session_store import SessionStore

logger = logging.getLogger(__name__)

REVERSE_IMAGE_MIN_IDENTITY_SCORE = 95
SERPAPI_IMAGE_UPLOAD_URL = "https://serpapi.com/image"
SERPAPI_SEARCH_URL = "https://serpapi.com/search.json"
GOOGLE_VISION_ANNOTATE_URL = "https://vision.googleapis.com/v1/images:annotate"
SERPAPI_MAX_IMAGE_BYTES = 480_000  # SerpApi Image API enforces a strict 500 KB upload ceiling


@dataclass
class _CandidateVisualHit:
    source: str
    title: str
    page_url: str
    image_url: str
    match_type: Literal["exact_match", "visual_match", "knowledge_graph", "web_entity"] = "visual_match"
    source_domain: str | None = None
    snippet: str | None = None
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


def filter_verified_reverse_matches(
    candidates: list[_CandidateVisualHit],
    audits: list[_RawSingleMatchAudit],
    *,
    min_score: int = REVERSE_IMAGE_MIN_IDENTITY_SCORE,
) -> tuple[list[dict[str, Any]], int]:
    """
    Deterministic filter: rejects any audited match below `min_score` (95%)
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


def _extract_domain(url: str) -> str | None:
    try:
        host = (urlparse(url).hostname or "").strip().lower()
        if host.startswith("www."):
            host = host[4:]
        return host or None
    except Exception:
        return None


def _prepare_lens_jpeg(
    image_bytes: bytes,
    crop_bbox_0_1000: list[int] | None = None,
    *,
    max_bytes: int = SERPAPI_MAX_IMAGE_BYTES,
) -> bytes:
    """
    Optionally crops the user-selected region on [0..1000] and encodes a crisp RGB JPEG
    strictly below `max_bytes` (480 KB) for direct upload to SerpApi Image API or Vision API.
    """
    with Image.open(io.BytesIO(image_bytes)) as img:
        rgb = img.convert("RGB")
        w, h = rgb.size

        if crop_bbox_0_1000 and len(crop_bbox_0_1000) == 4:
            ymin, xmin, ymax, xmax = (max(0, min(1000, int(v))) for v in crop_bbox_0_1000)
            if ymax - ymin >= 30 and xmax - xmin >= 30:
                left = max(0, int(round((xmin / 1000.0) * w)))
                top = max(0, int(round((ymin / 1000.0) * h)))
                right = min(w, int(round((xmax / 1000.0) * w)))
                bottom = min(h, int(round((ymax / 1000.0) * h)))
                if right - left >= 24 and bottom - top >= 24:
                    rgb = rgb.crop((left, top, right, bottom))

        for max_side in (1440, 1200, 960, 768, 600):
            candidate = rgb.copy()
            candidate.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            for quality in (88, 80, 72, 62, 52):
                buf = io.BytesIO()
                candidate.save(buf, format="JPEG", quality=quality, optimize=True)
                data = buf.getvalue()
                if len(data) <= max_bytes:
                    return data

        # Extreme fallback for very high-frequency noise images
        candidate = rgb.copy()
        candidate.thumbnail((480, 480), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        candidate.save(buf, format="JPEG", quality=45, optimize=True)
        return buf.getvalue()


def _normalize_candidate_thumb(raw_bytes: bytes) -> bytes | None:
    """Validates and normalizes a remote thumbnail to a compact JPEG (<= 640px) for reliable UI display."""
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            rgb = img.convert("RGB")
            if rgb.width < 40 or rgb.height < 40:
                return None
            rgb.thumbnail((640, 640), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=82)
            return buf.getvalue()
    except Exception:
        return None


async def _upload_to_serpapi_image_api(
    jpeg_bytes: bytes,
    api_key: str,
    client: httpx.AsyncClient,
) -> str:
    """
    Uploads the local JPEG directly to SerpApi's ephemeral Image API (expires in 10 min,
    free — does not consume search credits) and returns an `image_id` for `engine=google_lens`.
    """
    resp = await client.post(
        SERPAPI_IMAGE_UPLOAD_URL,
        data={"api_key": api_key.strip()},
        files={"image": ("open-raven-lens.jpg", jpeg_bytes, "image/jpeg")},
    )
    if resp.status_code != 200:
        detail = ""
        try:
            payload = resp.json()
            detail = str(payload.get("error") or payload.get("message") or "").strip()
        except Exception:
            detail = resp.text[:180].strip()
        raise RuntimeError(
            f"SerpApi image upload failed (HTTP {resp.status_code})"
            + (f": {detail}" if detail else ".")
        )
    data = resp.json() or {}
    image_id = str(data.get("image_id") or "").strip()
    if not image_id:
        err = str(data.get("error") or "Missing image_id in SerpApi response.").strip()
        raise RuntimeError(f"SerpApi image upload error: {err}")
    return image_id


async def _query_serpapi_google_lens(
    image_id: str,
    api_key: str,
    client: httpx.AsyncClient,
    *,
    search_type: Literal["all", "exact_matches", "visual_matches"] = "all",
    max_results: int = 12,
) -> tuple[list[_CandidateVisualHit], list[GoogleLensKnowledgeGraph]]:
    """Queries true consumer Google Lens via SerpApi using an uploaded `image_id`."""
    params: dict[str, Any] = {
        "engine": "google_lens",
        "image_id": image_id,
        "type": search_type,
        "hl": "en",
        "api_key": api_key.strip(),
    }
    resp = await client.get(SERPAPI_SEARCH_URL, params=params)
    if resp.status_code != 200:
        detail = ""
        try:
            body = resp.json()
            detail = str(body.get("error") or "").strip()
        except Exception:
            detail = resp.text[:180].strip()
        raise RuntimeError(
            f"SerpApi Google Lens request failed (HTTP {resp.status_code})"
            + (f": {detail}" if detail else ".")
        )

    data = resp.json() or {}
    if data.get("error"):
        raise RuntimeError(f"SerpApi Google Lens error: {data['error']}")

    kg_cards: list[GoogleLensKnowledgeGraph] = []
    raw_kg = data.get("knowledge_graph")
    kg_items = raw_kg if isinstance(raw_kg, list) else ([raw_kg] if isinstance(raw_kg, dict) else [])
    for kg in kg_items[:4]:
        if not isinstance(kg, dict):
            continue
        title = str(kg.get("title") or "").strip()
        if not title:
            continue
        kg_cards.append(
            GoogleLensKnowledgeGraph(
                title=title,
                subtitle=str(kg.get("subtitle") or kg.get("description") or "").strip() or None,
                link=str(kg.get("link") or "").strip() or None,
                thumbnail=str(kg.get("thumbnail") or "").strip() or None,
            )
        )

    hits: list[_CandidateVisualHit] = []
    seen_pages: set[str] = set()

    def _append_items(
        raw_list: Any,
        match_type: Literal["exact_match", "visual_match"],
        limit: int,
    ) -> None:
        if not isinstance(raw_list, list):
            return
        added = 0
        for item in raw_list:
            if not isinstance(item, dict):
                continue
            title = str(item.get("title") or "").strip()
            link = str(item.get("link") or "").strip()
            thumb = str(item.get("thumbnail") or item.get("image") or "").strip()
            if not link and not thumb:
                continue
            dedup_key = link or thumb
            if dedup_key in seen_pages:
                continue
            seen_pages.add(dedup_key)
            source_name = str(item.get("source") or "").strip() or _extract_domain(link)
            snippet_parts: list[str] = []
            if source_name:
                snippet_parts.append(source_name)
            if item.get("actual_image_width") and item.get("actual_image_height"):
                snippet_parts.append(f"{item['actual_image_width']}×{item['actual_image_height']}")
            elif item.get("price") and isinstance(item["price"], dict) and item["price"].get("value"):
                snippet_parts.append(str(item["price"]["value"]))
            hits.append(
                _CandidateVisualHit(
                    source="google_lens_serpapi",
                    match_type=match_type,
                    source_domain=source_name,
                    title=title or source_name or "Google Lens Match",
                    page_url=link or thumb,
                    image_url=thumb or link,
                    snippet=" · ".join(snippet_parts) if snippet_parts else None,
                )
            )
            added += 1
            if added >= limit:
                break

    _append_items(data.get("exact_matches"), "exact_match", max_results)
    remaining = max(0, max_results - len(hits))
    if remaining > 0:
        _append_items(data.get("visual_matches"), "visual_match", remaining)

    return hits, kg_cards


async def _query_google_cloud_vision_web_detection(
    jpeg_bytes: bytes,
    api_key: str,
    client: httpx.AsyncClient,
    *,
    search_type: Literal["all", "exact_matches", "visual_matches"] = "all",
    max_results: int = 12,
) -> tuple[list[_CandidateVisualHit], list[GoogleLensKnowledgeGraph]]:
    """
    Queries Google's official Cloud Vision API (`WEB_DETECTION`) with direct Base64 upload
    (zero third-party image hosting, 1,000 free units/month on GCP).
    """
    payload = {
        "requests": [
            {
                "image": {"content": base64.b64encode(jpeg_bytes).decode("ascii")},
                "features": [{"type": "WEB_DETECTION", "maxResults": max_results}],
            }
        ]
    }
    resp = await client.post(
        GOOGLE_VISION_ANNOTATE_URL,
        params={"key": api_key.strip()},
        json=payload,
    )
    if resp.status_code != 200:
        detail = ""
        try:
            body = resp.json()
            detail = str((body.get("error") or {}).get("message") or "").strip()
        except Exception:
            detail = resp.text[:180].strip()
        raise RuntimeError(
            f"Google Cloud Vision API failed (HTTP {resp.status_code})"
            + (f": {detail}" if detail else ".")
        )

    responses = (resp.json() or {}).get("responses") or []
    first = responses[0] if responses and isinstance(responses[0], dict) else {}
    if first.get("error"):
        err_msg = str((first["error"] or {}).get("message") or first["error"])
        raise RuntimeError(f"Google Cloud Vision error: {err_msg}")

    web_det = first.get("webDetection") or {}
    kg_cards: list[GoogleLensKnowledgeGraph] = []

    best_guesses = [
        str(g.get("label") or "").strip()
        for g in (web_det.get("bestGuessLabels") or [])
        if isinstance(g, dict) and str(g.get("label") or "").strip()
    ]
    if best_guesses:
        kg_cards.append(
            GoogleLensKnowledgeGraph(
                title=best_guesses[0],
                subtitle="Google Vision Best Guess",
            )
        )
    for ent in (web_det.get("webEntities") or [])[:3]:
        if not isinstance(ent, dict):
            continue
        desc = str(ent.get("description") or "").strip()
        score = ent.get("score")
        if desc and desc not in best_guesses:
            sub = f"Web Entity · score {float(score):.2f}" if isinstance(score, (int, float)) else "Web Entity"
            kg_cards.append(GoogleLensKnowledgeGraph(title=desc, subtitle=sub))

    hits: list[_CandidateVisualHit] = []
    seen_urls: set[str] = set()

    if search_type in ("all", "exact_matches"):
        for page in (web_det.get("pagesWithMatchingImages") or [])[:max_results]:
            if not isinstance(page, dict):
                continue
            page_url = str(page.get("url") or "").strip()
            if not page_url or page_url in seen_urls:
                continue
            seen_urls.add(page_url)
            full_imgs = page.get("fullMatchingImages") or []
            partial_imgs = page.get("partialMatchingImages") or []
            thumb = ""
            if full_imgs and isinstance(full_imgs[0], dict):
                thumb = str(full_imgs[0].get("url") or "").strip()
            elif partial_imgs and isinstance(partial_imgs[0], dict):
                thumb = str(partial_imgs[0].get("url") or "").strip()
            title = str(page.get("pageTitle") or "").strip()
            # Clean simple HTML bold tags that Vision occasionally includes in pageTitle
            title = title.replace("<b>", "").replace("</b>", "").strip()
            dom = _extract_domain(page_url)
            hits.append(
                _CandidateVisualHit(
                    source="google_cloud_vision",
                    match_type="exact_match",
                    source_domain=dom,
                    title=title or dom or "Matching Page",
                    page_url=page_url,
                    image_url=thumb or page_url,
                    snippet="Full image match" if full_imgs else "Partial image match",
                )
            )

    if search_type in ("all", "visual_matches") and len(hits) < max_results:
        for img in (web_det.get("visuallySimilarImages") or [])[: max_results - len(hits)]:
            if not isinstance(img, dict):
                continue
            img_url = str(img.get("url") or "").strip()
            if not img_url or img_url in seen_urls:
                continue
            seen_urls.add(img_url)
            dom = _extract_domain(img_url)
            hits.append(
                _CandidateVisualHit(
                    source="google_cloud_vision",
                    match_type="visual_match",
                    source_domain=dom,
                    title=dom or "Visually Similar Image",
                    page_url=img_url,
                    image_url=img_url,
                    snippet="Google Vision visually similar match",
                )
            )

    return hits, kg_cards


async def run_google_lens_search(
    *,
    image_bytes: bytes,
    crop_bbox_0_1000: list[int] | None = None,
    search_type: Literal["all", "exact_matches", "visual_matches"] = "all",
    engine_preference: Literal["auto", "serpapi_lens", "google_vision"] = "auto",
    serpapi_api_key: str = "",
    google_vision_api_key: str = "",
    investigation_id: str | None = None,
    current_cycle: int = 1,
    session_store: SessionStore | None = None,
    user_agent: str = "OpenRaven-GEOINT/1.0",
    max_results: int = 12,
) -> tuple[GoogleLensSearchResponse, list[ReverseImageSample]]:
    """
    Executes a strictly user-triggered, true pixel-based Google reverse image search:
      1. Primary: SerpApi Google Lens (`POST /image` -> `image_id` + `engine=google_lens`).
      2. Secondary: Official Google Cloud Vision API (`WEB_DETECTION`, direct Base64).
      3. If neither key is configured: returns `needs_configuration=True` immediately so the UI
         can guide the user to either configure a free key or use the $0 direct `lens.google.com` button.
    Zero Gemini quota is consumed.
    """
    t0 = time.monotonic()
    clean_serpapi = serpapi_api_key.strip()
    if clean_serpapi == "your_serpapi_key_here":
        clean_serpapi = ""
    clean_vision = google_vision_api_key.strip()
    if clean_vision == "your_google_vision_api_key_here":
        clean_vision = ""

    use_serpapi = False
    use_vision = False
    if engine_preference == "serpapi_lens":
        use_serpapi = bool(clean_serpapi)
    elif engine_preference == "google_vision":
        use_vision = bool(clean_vision)
    else:
        if clean_serpapi:
            use_serpapi = True
        elif clean_vision:
            use_vision = True

    if not use_serpapi and not use_vision:
        elapsed = int((time.monotonic() - t0) * 1000)
        return (
            GoogleLensSearchResponse(
                engine_used="unconfigured",
                search_type=search_type,
                duration_ms=elapsed,
                needs_configuration=True,
                message=(
                    "No Google Lens API key is configured yet. Add a free SerpApi key (250 Google Lens searches/month, "
                    "no credit card) or a Google Cloud Vision key in AI Settings, or use the $0 'Copy & Open lens.google.com' button."
                ),
            ),
            [],
        )

    lens_jpeg = await asyncio.to_thread(
        _prepare_lens_jpeg,
        image_bytes,
        crop_bbox_0_1000,
        max_bytes=SERPAPI_MAX_IMAGE_BYTES,
    )

    crop_proxy_url: str | None = None
    if session_store is not None and investigation_id:
        crop_id = f"lenscrop_{uuid.uuid4().hex[:6]}"
        crop_proxy_url = session_store.register_photo(
            investigation_id,
            crop_id,
            lens_jpeg,
            media_type="image/jpeg",
        )

    async with httpx.AsyncClient(
        timeout=httpx.Timeout(18.0, connect=6.0),
        follow_redirects=True,
        headers={"User-Agent": user_agent},
    ) as client:
        if use_serpapi:
            engine_used: Literal["google_lens_serpapi", "google_cloud_vision"] = "google_lens_serpapi"
            image_id = await _upload_to_serpapi_image_api(lens_jpeg, clean_serpapi, client)
            hits, kg_cards = await _query_serpapi_google_lens(
                image_id,
                clean_serpapi,
                client,
                search_type=search_type,
                max_results=max_results,
            )
        else:
            engine_used = "google_cloud_vision"
            hits, kg_cards = await _query_google_cloud_vision_web_detection(
                lens_jpeg,
                clean_vision,
                client,
                search_type=search_type,
                max_results=max_results,
            )

        # Best-effort thumbnail proxying when an investigation session exists (prevents hotlink blocks)
        if session_store is not None and investigation_id and hits:
            async def _fetch_thumb(hit: _CandidateVisualHit) -> None:
                if not hit.image_url or not hit.image_url.startswith(("http://", "https://")):
                    return
                try:
                    r = await client.get(hit.image_url, timeout=4.5)
                    if r.status_code == 200 and len(r.content) <= 2_500_000:
                        norm = _normalize_candidate_thumb(r.content)
                        if norm:
                            hit.jpeg_bytes = norm
                except Exception:
                    return

            await asyncio.gather(*(_fetch_thumb(h) for h in hits[:max_results]))

    samples: list[ReverseImageSample] = []
    exact_count = 0
    visual_count = 0
    visual_rank = 0
    for hit in hits[:max_results]:
        sample_id = f"lens_{current_cycle}_{uuid.uuid4().hex[:6]}"
        proxy_url: str | None = None
        if session_store is not None and investigation_id and hit.jpeg_bytes:
            proxy_url = session_store.register_photo(
                investigation_id,
                sample_id,
                hit.jpeg_bytes,
                media_type="image/jpeg",
            )
        if hit.match_type == "exact_match":
            exact_count += 1
            display_score = 95
        else:
            visual_count += 1
            display_score = max(55, 88 - visual_rank * 3)
            visual_rank += 1

        # Always keep user_decision='pending' and is_exact_match_95=False so the user
        # explicitly chooses which Google Lens match (if any) to feed into the investigation.
        samples.append(
            ReverseImageSample(
                id=sample_id,
                cycle=current_cycle,
                source=hit.source,
                match_type=hit.match_type,
                source_domain=hit.source_domain,
                title=hit.title,
                page_url=hit.page_url,
                image_url=hit.image_url,
                proxy_url=proxy_url,
                crop_proxy_url=crop_proxy_url,
                extracted_location=hit.title,
                snippet=hit.snippet,
                lat=hit.lat,
                lng=hit.lng,
                similarity_score=display_score,
                is_exact_match_95=False,
                ai_rationale=hit.snippet or (
                    "Exact visual match returned by Google Lens."
                    if hit.match_type == "exact_match"
                    else "Visual match returned by Google Lens."
                ),
                user_decision="pending",
            )
        )

    elapsed = int((time.monotonic() - t0) * 1000)
    resp_obj = GoogleLensSearchResponse(
        engine_used=engine_used,
        search_type=search_type,
        duration_ms=elapsed,
        knowledge_graph=kg_cards,
        exact_matches_count=exact_count,
        visual_matches_count=visual_count,
        samples=[s.model_dump(mode="json") for s in samples],
        needs_configuration=False,
        message=(
            None
            if samples or kg_cards
            else "Google Lens returned no visual matches for this crop. Try adjusting the selection box or using the full image."
        ),
    )
    return resp_obj, samples
