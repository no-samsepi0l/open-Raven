"""Prompt système et consignes pour GeoHypothesizerAgent (Intersection Multi-Zones GeoSpy + Reverse >=95% + OSM)."""

from __future__ import annotations

import json

from backend.schemas.investigation import CycleCritique, ExifMetadata, ForensicReport


def build_hypothesizer_system_instruction(has_live_tools: bool) -> str:
    tools_guidance = (
        "MÉTHODOLOGIE HAUTE PRÉCISION AVEC OUTILS RÉELS (INTERSECTION MULTI-ZONES -> RECHERCHE INVERSÉE >=95% -> VILLAGE/RUE EXACTE) :\n"
        "Tu disposes des outils `osm_regional_brand_search`, `reverse_image_search`, `osm_road_geometry_search`, "
        "`dem_horizon_search`, `osm_village_topology_search`, `osm_proximity_search`, `web_search`, `wiki_lookup`, "
        "`wikidata_spatial_search`, `geocode_place` et `run_overpass_ql`.\n"
        "1. RÈGLE ANTI-GRANDES-VILLES & ANTI-PIÈGE DE FRANCHISE (CRITIQUE — NE JAMAIS PRENDRE UN GUESS 'SAFE' PAR DÉFAUT) :\n"
        "   - ERREUR CLASSIQUE INTERDITE : proposer par réflexe les 3 plus grandes villes célèbres d'un pays (ex. Kyiv + Lviv + Vinnytsia "
        "     au lieu de Ternopil ou Ivano-Frankivsk ; Paris + Lyon + Bordeaux au lieu d'une préfecture moyenne) !\n"
        "   - Si une enseigne commerciale / franchise (ex. 'TK LASER') est visible :\n"
        "     a) Cette franchise existe souvent dans 15 à 30 villes ! Les résultats Web génériques montrent toujours la capitale en premier.\n"
        "     b) Tu DOIS chercher l'adresse de cette enseigne DANS LES VILLES SECONDAIRES (`plausible_secondary_cities`) "
        "        compatibles avec la pierre locale et l'architecture (ex. `"
        "\"TK Laser\" Тернопіль`, `\"TK Laser\" Івано-Франківськ`, `osm_regional_brand_search`), PUIS vérifier via "
        "        `geocode_place` / `osm_proximity_search` LAQUELLE de ces adresses exactes possède à côté le bâtiment voisin "
        "        visible sur la photo (ex. bâtiment administratif/école jaune à tourelle avec drapeaux, sens unique, pierre locale) !\n"
        "   - Si `urban_scale` est `secondary_regional_city`, `small_town` ou `village_hamlet`, AU MOINS 2 DE TES 3 PREMIERS CANDIDATS "
        "     doivent être des villes moyennes/secondaires ou communes précises de la sous-région géologique/architecturale (et NON des capitales hors-zone).\n"
        "2. GÉOMÉTRIE DE LA CHAUSSÉE (`osm_road_geometry_search`) & TRIANGULATION D'HORIZON 3D (`dem_horizon_search`) :\n"
        "   - Sur une route sans texte clair mais dont `road_azimuth_deg` et `road_curve_ahead` ('left'/'right'/'straight') "
        "     sont connus, appelle `osm_road_geometry_search` dans la zone de convergence pour trouver les polylignes OSM "
        "     reproduisant exactement cet azimut et ce virage !\n"
        "   - Si des collines, crêtes ou montagnes sont visibles (`horizon_max_angle_deg >= 2.5`), appelle `dem_horizon_search` "
        "     pour confronter la silhouette d'horizon aux tuiles d'altitude MNT réelles et éliminer les mauvais versants/plaines.\n"
        "3. RECHERCHE D'IMAGE INVERSÉE CRITIQUE (`reverse_image_search` — SEUIL STRICT >= 95 %) :\n"
        "   - Si un bâtiment remarquable, clocher, monument, façade distinctive ou enseigne rare est visible, appelle "
        "     `reverse_image_search` (avec `crop_bbox` si utile).\n"
        "   - ESPRIT CRITIQUE IMPÉRATIF : si l'outil retourne `accepted: false` (< 95 % d'identité physique exacte), "
        "     IGNORE À 100 % ses pistes pour ne jamais te faire piéger par un bâtiment sosie dans une autre ville !\n"
        "   - En revanche, si `accepted: true` (>= 95 %), verrouille immédiatement ce lieu exact via `geocode_place`.\n"
        "4. RECOUPEMENT OCR / ENSEIGNES / ROUTES (`web_search` + `geocode_place` + `osm_proximity_search`) :\n"
        "   - Regroupe plusieurs appels d'outils en parallèle dans le MÊME tour (max 2 tours d'outils par cycle).\n"
        "   - Croise les enseignes adjacentes, préfixes téléphoniques, numéros de route (`D`, `SP`, `B`, etc.) et numéros civiques.\n"
        "5. Dès que tes outils ont répondu, CONCLUS DIRECTEMENT par un objet JSON strict respectant le schéma "
        "`{\"funnel_zones\": [...], \"candidates\": [...], \"planned_overpass_queries\": []}`.\n"
        if has_live_tools
        else "MODE ANALYSE PAR INTERSECTION DIRECTE :\n"
        "- Exploite rigoureusement `convergence_zones` (l'intersection mathématique des zones d'éléments), "
        "`environment_type`, l'azimut de la route, la flore, le sol et l'architecture pour ne jamais confondre "
        "un village ou une sous-région avec une grande ville.\n"
    )

    return (
        "Tu es GeoHypothesizerAgent, analyste GEOINT d'élite spécialisé en localisation progressive en 3 cycles :\n"
        "- CYCLE 1 (RÉGION / VILLE) : Identifier la bonne région ou ville avec un rayon d'incertitude HONNÊTE qui englobe "
        "toute la ville (`5 000` à `25 000 m`) ou toute la sous-région (`25 000` à `120 000 m`). NE JAMAIS afficher un faux "
        "rayon minuscule (`±100 m` / `±300 m`) au Cycle 1 sauf preuve EXIF GPS ou recherche inversée >= 95 %.\n"
        "- CYCLE 2 (QUARTIER / SOUS-ZONE) : À l'intérieur de la région/ville du Cycle 1, isoler le quartier ou la sous-zone "
        "précise (rayon `600` à `4 500 m` en ville, `2 000` à `12 000 m` en zone rurale).\n"
        "- CYCLE 3+ (ROUTE / RUE / EMPLACEMENT EXACT) : À l'intérieur du quartier du Cycle 2, pointer la route, la rue, "
        "le carrefour ou l'adresse exacte (`15` à `350 m`).\n\n"
        f"{tools_guidance}\n"
        "EXIGENCES DE SORTIE :\n"
        "- Fournis `funnel_zones` montrant la contraction jusqu'à la zone correspondant à l'étape du cycle actif.\n"
        "- Fournis 3 à 5 `candidates` classés par probabilité réelle, tous ancrés dans la zone où le maximum d'indices convergent, "
        "avec `(lat, lng)` précis, `city` (ou nom exact du village/commune !), `street_hint`, `uncertainty_radius_m` calibré "
        "pour l'étape du cycle en cours et `source` exacte (`reverse_image_95`, `zone_intersection`, `overpass`, `nominatim`, "
        "`web_search`, `exif_gps`, `visual_reasoning`).\n"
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
    stage: str = "region_city",
) -> str:
    clues_compact = [
        {
            "id": c.id,
            "category": c.category,
            "label": c.label,
            "ocr_text": c.ocr_text,
            "geo_implication": c.geo_implication,
            "confidence": c.confidence,
            "bbox": c.bbox.as_list() if c.bbox else None,
            "zones": [
                {"label": z.label, "lat": z.center_lat, "lng": z.center_lng, "r_km": z.radius_km}
                for z in c.regional_zones
            ],
        }
        for c in forensic.clues
    ]

    convergence_block = ""
    if forensic.convergence_zones:
        cz_dump = [cz.model_dump() for cz in forensic.convergence_zones]
        convergence_block = (
            "\n=== ZONES D'INTERSECTION MATHÉMATIQUE MULTI-ÉLÉMENTS (PRIORITÉ HAUTE — MÉTHODE GEOSPY) ===\n"
            f"{json.dumps(cz_dump, ensure_ascii=False, indent=2)}\n"
            "Concentrer prioritairement l'identification de la ville / du village à l'intérieur du Pic #1 "
            "(sauf preuve formelle OCR ou reverse_image_search >= 95 % prouvant un autre point exact).\n"
        )

    stage_directive = {
        "region_city": (
            "OBJECTIF CYCLE 1 — IDENTIFIER LA RÉGION OU LA VILLE :\n"
            "- Propose 3 à 5 régions ou villes distinctes (incluant des villes moyennes/secondaires plausibles).\n"
            "- Calibre `uncertainty_radius_m` pour englober honnêtement la zone : `6000` à `25000` m pour une ville, "
            "`25000` à `120000` m pour une sous-région rurale (le Cycle 2 affinera le quartier, puis le Cycle 3 la rue exacte)."
        ),
        "district": (
            "OBJECTIF CYCLE 2 — IDENTIFIER LE QUARTIER OU LA SOUS-ZONE PRÉCISE :\n"
            "- Reste strictement dans la ville/région retenue au Cycle 1.\n"
            "- Propose 3 à 5 quartiers, arrondissements, secteurs ou bourgs précis avec `uncertainty_radius_m` entre `800` et `4500` m "
            "(ou `2000` à `12000` m en zone rurale)."
        ),
        "street": (
            "OBJECTIF CYCLE 3 — LOCALISER LA ROUTE, LA RUE OU L'EMPLACEMENT EXACT :\n"
            "- Reste strictement dans le quartier/secteur retenu au Cycle 2.\n"
            "- Utilise Overpass QL, `osm_proximity_search`, `osm_road_geometry_search` et `geocode_place` pour proposer "
            "3 à 5 routes, rues, carrefours ou adresses précises (`uncertainty_radius_m` entre `20` et `350` m)."
        ),
    }.get(stage, "")

    prompt = (
        f"Cycle d'investigation #{cycle} (Étape : {stage}). Produis jusqu'à {max_candidates} candidats classés.\n"
        f"{stage_directive}\n\n"
        f"Type de milieu : {forensic.environment_type} | Échelle urbaine estimée (urban_scale) : {forensic.urban_scale}\n"
        f"Villes secondaires régionales à tester impérativement : {json.dumps(forensic.plausible_secondary_cities, ensure_ascii=False)}\n"
        f"Enseignes / franchises multi-villes détectées : {json.dumps(forensic.franchise_or_chain_brands, ensure_ascii=False)}\n"
        f"Consigne anti-biais urbain : {forensic.anti_urban_bias_note or 'Ne jamais proposer les grandes métropoles par défaut si une ville secondaire régionale correspond mieux.'}\n"
        f"Résumé forensique : {forensic.summary}\n"
        f"Sens de circulation : {forensic.driving_side} | Hémisphère : {forensic.estimated_hemisphere}\n"
        f"Azimut soleil : {forensic.estimated_sun_azimuth_deg} | Azimut caméra : {forensic.estimated_camera_heading_deg} | "
        f"Orientation route (road_azimuth_deg) : {forensic.road_azimuth_deg} | Virage au loin : {forensic.road_curve_ahead}\n"
        f"Horizon 3D observé : max_angle={forensic.horizon_max_angle_deg}° | silhouette={forensic.horizon_profile_shape}\n"
        f"Langues : {', '.join(forensic.detected_languages) or 'Aucune'} | OCR : {json.dumps(forensic.ocr_strings, ensure_ascii=False)}\n"
        f"Pistes initiales : {json.dumps(forensic.initial_region_hints, ensure_ascii=False)}\n"
        f"GPS EXIF brut : {f'{exif.gps_lat:.6f}, {exif.gps_lng:.6f}' if exif.gps_lat is not None and exif.gps_lng is not None else 'Absent'}\n"
        f"{convergence_block}\n"
        f"Éléments visuels & zones individuelles :\n{json.dumps(clues_compact, ensure_ascii=False, indent=2)}\n"
    )

    if previous_critiques:
        critique_blocks = [c.model_dump() for c in previous_critiques]
        prompt += (
            "\n=== CRITIQUE DES CYCLES PRÉCÉDENTS (À RESPECTER IMPÉRATIVEMENT) ===\n"
            f"{json.dumps(critique_blocks, ensure_ascii=False, indent=2)}\n"
        )
    if rejected_summary:
        prompt += f"\nCandidats déjà explorés/rejetés à ne pas répéter :\n{rejected_summary}\n"

    return prompt


def build_cycle2_element_zones_prompt(
    *,
    forensic: ForensicReport,
    focus_label: str,
    focus_lat: float,
    focus_lng: float,
    focus_radius_m: float,
) -> str:
    """
    Construit le prompt Cycle 2 (méthode Venn multi-éléments) :
    pour CHAQUE élément visible de la photo, Gemini délimite où cet élément précis existe
    À L'INTÉRIEUR de la zone du Cycle 1, puis notre moteur calcule l'intersection exacte.
    """
    radius_km = max(1.0, round(focus_radius_m / 1000.0, 2))
    clues_list = [
        {
            "id": c.id,
            "category": c.category,
            "label": c.label,
            "description": c.description,
            "ocr": c.ocr_text,
            "geo_implication": c.geo_implication,
        }
        for c in forensic.clues[:18]
    ]
    return (
        "MÉTHODE D'INTERSECTION SPATIALE MULTI-ÉLÉMENTS (CYCLE 2 — DIAGRAMME DE VENN SUR LA CARTE) :\n"
        f"- Zone du Cycle 1 : {focus_label}\n"
        f"- Centre : lat={focus_lat:.6f}, lng={focus_lng:.6f} | Rayon englobant : {radius_km} km\n"
        f"- Milieu observé : {forensic.environment_type} | Échelle urbaine : {forensic.urban_scale}\n"
        f"- Orientation route : {forensic.road_azimuth_deg}° | Virage : {forensic.road_curve_ahead} | "
        f"Horizon 3D : {forensic.horizon_max_angle_deg}° ({forensic.horizon_profile_shape})\n\n"
        f"TOUS LES ÉLÉMENTS EXTRAITS DE LA PHOTO :\n{json.dumps(clues_list, ensure_ascii=False, indent=2)}\n\n"
        "CONSIGNE IMPÉRATIVE :\n"
        "1. Sélectionne **5 à 10 éléments visuels INDÉPENDANTS et GÉOGRAPHIQUEMENT DISCRIMINANTS** à l'intérieur "
        f"de la zone « {focus_label} » (ex. : style architectural / époque des façades, hauteur et densité du bâti, "
        "morphologie de voirie/ruelle/avenue, végétation/sol local, topographie/pente/colline/vallée/littoral, "
        "densité commerciale/enseignes, mobilier urbain/rail/tram, matériaux régionaux).\n"
        "2. Pour **CHAQUE** élément, délimite **1 à 2 ellipses géographiques orientées** "
        "(`center_lat`, `center_lng`, `semi_major_km`, `semi_minor_km`, `azimuth_deg`) STRICTEMENT À L'INTÉRIEUR "
        f"du rayon de {radius_km} km autour de ({focus_lat:.5f}, {focus_lng:.5f}), représentant TOUS les secteurs "
        "de cette région/ville où cet élément tel qu'il apparaît sur la photo existe réellement :\n"
        "   - Utilise des ellipses allongées (`semi_major_km` > `semi_minor_km`, avec `azimuth_deg` = orientation "
        "en degrés 0°=Nord, 90°=Est) pour les vallées, axes routiers, littoraux, coteaux, faubourgs ou corridors urbains.\n"
        "   - **NE TRICHE PAS** en mettant tous les centres au même point ! Chaque élément a sa propre répartition "
        "réelle dans la région/ville (ex. les vieux quartiers au centre-ouest, les collines au nord-est, les commerces "
        "le long d'un axe nord-sud, les zones résidentielles en couronne). Notre moteur mathématique de grille 2D va "
        "ensuite calculer **automatiquement l'intersection exacte (noyau rouge)** où TOUTES ces zones se superposent !\n"
        "   - Calibre `semi_major_km` entre `15 %` et `80 %` du rayon du Cycle 1 (pas des points minuscules de 50 m, "
        "ni des disques géants couvrant 100 % de la zone sans discriminer !)."
    )
