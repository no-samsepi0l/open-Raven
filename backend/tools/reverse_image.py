"""Recherche visuelle inversée multi-sources : tri par score IA pour validation utilisateur + seuil automatique >= 95 %."""

from __future__ import annotations

import asyncio
import io
import logging
import time
import uuid
from dataclasses import dataclass
from typing import Any

import httpx
from ddgs import DDGS
from google.genai import types
from PIL import Image
from pydantic import BaseModel, Field

from backend.agents.base import AgentContext
from backend.schemas.investigation import ReverseImageSample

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
    critical_justification: str = ""


class _RawReverseImageAuditOutput(BaseModel):
    audits: list[_RawSingleMatchAudit] = Field(default_factory=list)


def _crop_target_for_reverse(image_bytes: bytes, bbox_0_1000: list[int] | None) -> bytes:
    """Découpe optionnellement le bâtiment/monument d'intérêt sur [0, 1000] pour isoler le sujet."""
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
    """Valide et normalise une vignette distante en JPEG compact (<= 768px) pour comparaison Gemini & UI."""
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
        logger.debug("DDGS images indisponible (%s): %s", query, exc)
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
        logger.debug("Wikimedia visual search indisponible (%s): %s", query, exc)
    return hits


async def _search_serpapi_google_lens_optional(
    query: str,
    api_key: str,
    client: httpx.AsyncClient,
) -> list[_CandidateVisualHit]:
    if not api_key.strip():
        return []
    hits: list[_CandidateVisualHit] = []
    try:
        resp = await client.get(
            SERPAPI_SEARCH_URL,
            params={"engine": "google_images", "q": query, "api_key": api_key.strip(), "num": 4},
        )
        if resp.status_code != 200:
            return []
        for item in (resp.json().get("images_results") or [])[:4]:
            thumb = str(item.get("thumbnail") or item.get("original") or "").strip()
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
    return hits


def filter_verified_reverse_matches(
    candidates: list[_CandidateVisualHit],
    audits: list[_RawSingleMatchAudit],
    *,
    min_score: int = REVERSE_IMAGE_MIN_IDENTITY_SCORE,
) -> tuple[list[dict[str, Any]], int]:
    """
    Filtre déterministe strict pour l'IA : rejette automatiquement tout résultat < `min_score` (95 %).
    """
    verified: list[dict[str, Any]] = []
    best_raw_score = 0
    for audit in audits:
        best_raw_score = max(best_raw_score, int(audit.identity_score))
        idx = audit.candidate_number - 1
        if idx < 0 or idx >= len(candidates):
            continue
        if not audit.is_exact_same_physical_place or int(audit.identity_score) < min_score:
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
    Récupère des échantillons visuels candidats, les trie par score de similarité IA (0..100 %),
    les enregistre dans `ctx.state.reverse_image_samples` (avec vignettes proxy pour que l'utilisateur
    puisse confirmer/rejeter manuellement chaque échantillon), et n'autorise l'IA à exploiter d'office
    QUE ceux atteignant >= 95 %.
    """
    t0 = time.monotonic()
    clean_query = visual_query.strip()
    if not clean_query:
        return {"accepted": False, "error": "Descripteur visuel vide.", "verified_matches": []}, 0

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
                "message": "Aucune image candidate récupérée — ne pas en tenir compte.",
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
    desc_lines = ["IMAGE #0 = Photo cible (ou découpe du bâtiment/lieu recherché)."]
    for idx, cand in enumerate(downloaded, start=1):
        assert cand.jpeg_bytes is not None
        contents.append(types.Part.from_bytes(data=cand.jpeg_bytes, mime_type="image/jpeg"))
        desc_lines.append(f"CANDIDAT #{idx} ({cand.source}) — Titre: {cand.title} | URL: {cand.page_url}")

    audit_prompt = (
        "\n".join(desc_lines)
        + "\n\nMISSION D'AUDIT ET DE TRI VISUEL (ÉCHANTILLONS RECHERCHE INVERSÉE) :\n"
        "Évalue CHAQUE candidat #1..#N (fournis obligatoirement 1 entrée `audits` par candidat) en comparant ses pixels "
        "et son architecture exacte à IMAGE #0 :\n"
        "- 0 à 45 : Lieu clairement différent.\n"
        "- 46 à 74 : Style architectural ou ambiance proche (sosie régional), mais autre bâtiment -> is_exact_same_physical_place=false.\n"
        "- 75 à 94 : Ressemblance forte (angle différent, saison différente ou même rue possible) mais non prouvé à 95 % -> "
        "is_exact_same_physical_place=false (sera présenté à l'utilisateur humain pour confirmation manuelle !).\n"
        "- 95 à 100 UNIQUEMENT : Certitude >= 95 % qu'il s'agit DU MÊME BÂTIMENT / MONUMENT PHYSIQUE EXACT -> "
        "is_exact_same_physical_place=true.\n"
        "Renseigne `extracted_location_name` (ville + rue/monument mentionné dans le titre/URL) et `critical_justification` en français."
    )
    contents.append(audit_prompt)

    audit_out, _ = await ctx.gateway.generate_structured(
        contents=contents,
        response_schema=_RawReverseImageAuditOutput,
        config=ctx.state.config,
        role="fast",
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
        exact_95 = bool(aud and aud.is_exact_same_physical_place and score >= REVERSE_IMAGE_MIN_IDENTITY_SCORE)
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
                    else "Échantillon visuel candidat évalué."
                ),
                user_decision="confirmed" if exact_95 else "pending",
            )
        )

    # Trie tous les échantillons par pertinence visuelle IA décroissante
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
                    f"SEUIL < 95 % (meilleur score {best_score}%) : aucun échantillon n'est validé d'office pour l'IA "
                    "(ils ont été triés et affichés à l'utilisateur pour confirmation manuelle éventuelle). "
                    "Pour ce cycle, ignore-les totalement afin d'éviter tout faux positif."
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
                f"MATCH EXACT CONFIRMÉ (>= {REVERSE_IMAGE_MIN_IDENTITY_SCORE}%) : bâtiment identique reconnu. "
                "Verrouille ses coordonnées exactes via geocode_place."
            ),
        },
        elapsed,
    )
