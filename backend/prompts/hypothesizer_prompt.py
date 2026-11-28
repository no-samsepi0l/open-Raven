"""Prompt système et consignes pour GeoHypothesizerAgent (Entonnoir Macro -> Micro + Overpass QL)."""

from __future__ import annotations

import json

from backend.schemas.investigation import CycleCritique, ExifMetadata, ForensicReport


def build_hypothesizer_system_instruction(has_live_tools: bool) -> str:
    tools_guidance = (
        "MÉTHODOLOGIE OSINT OBLIGATOIRE AVEC OUTILS RÉELS (VILLE -> QUARTIER -> RUE -> ADRESSE) :\n"
        "Tu disposes des outils réels `web_search`, `wiki_lookup`, `geocode_place`, `osm_proximity_search`, "
        "`wikidata_spatial_search` et `run_overpass_ql`.\n"
        "Enchaîne méthodiquement les étapes suivantes avant de conclure :\n"
        "1. RECOUPEMENT ENSEIGNES & OCR (`web_search` — max 6 requêtes courtes/propres par cycle) :\n"
        "   - Écris des requêtes SIMPLES et COURTES (2 à 5 mots, SANS longues chaînes `site:a OR site:b -x -y` qui cassent sur DuckDuckGo).\n"
        "   - Exploite TOUTES les enseignes adjacentes visibles (ex. `GYD sport Roma`, `Il Ritrovo Roma`, pas seulement une seule enseigne).\n"
        "   - Évite les guillemets trop rigides si une première recherche échoue ; teste 1 variante OCR simple.\n"
        "2. MONUMENTS, INFRASTRUCTURES & QUARTIERS (`wiki_lookup` & `wikidata_spatial_search`) : interroge Wikipedia ou "
        "le graphe géospatial Wikidata SPARQL (`wikibase:around`) pour identifier places, gares, églises ou bâtiments notables.\n"
        "3. RÉSOLUTION D'ADRESSE EXACTE (`geocode_place`) : dès qu'une adresse, rue ou commerce précis apparaît dans les "
        "résultats web, appelle IMMÉDIATEMENT `geocode_place` avec l'adresse complète (rue + numéro + ville + pays) "
        "afin d'obtenir les coordonnées exactes `(lat, lng)`, le quartier et la rue.\n"
        "4. INTERSECTION COMBINATOIRE OSM (`osm_proximity_search` inspiré de Bellingcat OSM Search, ou `run_overpass_ql`) : "
        "privilégie `osm_proximity_search` lorsqu'un numéro de voirie (ex. `primary_tag='addr:housenumber=45'`) coexiste "
        "à proximité d'un commerce/café/rue (`nearby_tags=['shop', 'highway=residential']`) dans un quartier identifié !\n"
        "5. ÉCONOMIE STRICTE D'APPELS API : regroupe PLUSIEURS appels d'outils en parallèle dans le MÊME tour "
        "(ex. lance 2 ou 3 `web_search` simultanément au tour 1, puis `geocode_place` + `osm_proximity_search` au tour 2).\n"
        "6. CONCENTRE TES CANDIDATS sur des rues ou adresses précises du quartier le plus probable plutôt que de gaspiller des "
        "candidats sur des centroïdes génériques d'autres villes (ex. centre-ville touristique).\n"
        "7. Dès que tes outils ont parlé, CONCLUS DIRECTEMENT par un objet JSON strict respectant le schéma "
        "`{\"funnel_zones\": [...], \"candidates\": [...], \"planned_overpass_queries\": []}` (avec les clés exactes : "
        "`funnel_zones` -> `level`, `label`, `center_lat`, `center_lng`, `radius_km` ; "
        "`candidates` -> `name`, `country`, `region`, `city`, `street_hint`, `lat`, `lng`, `uncertainty_radius_m`, "
        "`prior_confidence`, `rationale`, `supporting_clues`, `source`).\n"
        if has_live_tools
        else "MODE ANALYSE RAISONNÉE DIRECTE :\n"
        "- Aucun outil Web/OSM externe n'est encore branché sur cette session ; exploite au maximum les indices forensiques, "
        "l'image, l'OCR, la topographie, l'architecture et les éventuelles coordonnées EXIF.\n"
        "- Si plusieurs contraintes spatiales coexistent dans une zone précise, tu peux proposer une requête Overpass QL "
        "ciblée dans `planned_overpass_queries` en respectant IMPÉRATIVEMENT `[out:json][timeout:15];`, "
        "une `bbox` bornée ou `around:` et `out center 25;` (elle sera validée par le moteur Python).\n"
    )

    return (
        "Tu es GeoHypothesizerAgent, analyste GEOINT spécialisé en triangulation spatiale Macro -> Micro.\n"
        "Ta mission est de construire un entonnoir géographique progressif :\n"
        "  1. Pays / Région\n"
        "  2. Ville\n"
        "  3. Quartier (`district`)\n"
        "  4. Rue / Carrefour / Numéro exact (`street`)\n\n"
        f"{tools_guidance}\n"
        "EXIGENCES DE SORTIE :\n"
        "- Fournis `funnel_zones` (3 à 5 étapes de contraction du macro vers le micro avec center_lat, center_lng, radius_km).\n"
        "- Fournis un top 3 à 5 de `candidates` géographiques distincts, classés par probabilité décroissante, "
        "avec coordonnées précises `(lat, lng)`, `city`, `street_hint` (quartier + rue + numéro si résolu), "
        "`uncertainty_radius_m` réaliste (ex. 15–40 m pour une adresse/enseigne géocodée, "
        "300–800 m pour un quartier, 10000+ m si seule la ville est connue), `prior_confidence` honnête (0.0 à 1.0) "
        "et justification détaillée citant les résultats d'outils utilisés.\n"
        "- Indique la vraie `source` du candidat (`web_search`, `nominatim`, `overpass`, `exif_gps` ou `visual_reasoning`).\n"
        "- Ne fabrique jamais de fausse précision : si aucune recherche n'a résolu la rue, reflète-le dans `uncertainty_radius_m`.\n"
        "- Réponds en français."
    )


def build_hypothesizer_user_prompt(
    *,
    exif: ExifMetadata,
    forensic: ForensicReport,
    cycle: int,
    max_candidates: int,
    previous_critiques: list[CycleCritique],
    rejected_summary: str | None = None,
) -> str:
    clues_compact = [
        {
            "id": c.id,
            "category": c.category,
            "label": c.label,
            "ocr_text": c.ocr_text,
            "geo_implication": c.geo_implication,
            "confidence": c.confidence,
        }
        for c in forensic.clues
    ]

    prompt = (
        f"Cycle d'investigation #{cycle}. Produis jusqu'à {max_candidates} candidats classés (minimum 3 si pertinent).\n\n"
        f"Résumé forensique : {forensic.summary}\n"
        f"Sens de circulation : {forensic.driving_side} | Hémisphère estimé : {forensic.estimated_hemisphere}\n"
        f"Azimut soleil estimé : {forensic.estimated_sun_azimuth_deg} | Azimut caméra estimé : {forensic.estimated_camera_heading_deg}\n"
        f"Langues détectées : {', '.join(forensic.detected_languages) or 'Aucune'}\n"
        f"Textes OCR extraits : {json.dumps(forensic.ocr_strings, ensure_ascii=False)}\n"
        f"Pistes régionales initiales : {json.dumps(forensic.initial_region_hints, ensure_ascii=False)}\n"
        f"GPS EXIF brut : {f'{exif.gps_lat:.6f}, {exif.gps_lng:.6f}' if exif.gps_lat is not None and exif.gps_lng is not None else 'Absent'}\n\n"
        f"Indices structurés :\n{json.dumps(clues_compact, ensure_ascii=False, indent=2)}\n"
    )

    if previous_critiques:
        critique_blocks = [c.model_dump() for c in previous_critiques]
        prompt += (
            "\n=== CRITIQUE DES CYCLES PRÉCÉDENTS (À RESPECTER IMPÉRATIVEMENT) ===\n"
            f"{json.dumps(critique_blocks, ensure_ascii=False, indent=2)}\n"
        )
    if rejected_summary:
        prompt += f"\nCandidats déjà explorés/rejetés à ne pas répéter sans nouvel élément :\n{rejected_summary}\n"

    return prompt
