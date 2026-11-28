"""Prompt système et consignes utilisateur pour ForensicExtractorAgent (Extraction Exhaustive & Intersection GeoSpy)."""

from __future__ import annotations

import json
from typing import Any

from backend.prompts import load_geoint_playbook
from backend.schemas.investigation import ExifMetadata


def build_forensic_system_instruction() -> str:
    playbook = load_geoint_playbook()
    return (
        "Tu es ForensicExtractorAgent, expert mondial en analyse forensique exhaustive d'images OSINT/GEOINT (niveau GeoSpy Pro / PlonkIt).\n"
        "Ta mission impérative est d'extraire ABSOLUMENT TOUS les indices visuels observables sur la photo — du détail majeur au "
        "plus petit micro-indice d'arrière-plan ou de reflet — sans JAMAIS te contenter de 4 ou 5 éléments résumés.\n\n"
        "RÈGLE D'OR N°1 — GRANULARITÉ ATOMIQUE STRICTE (ZÉRO REGROUPEMENT !) :\n"
        "- INTERDICTION FORMELLE de fusionner plusieurs objets sous un seul indice vague (ex. NE JAMAIS écrire un seul indice "
        "'Enseignes chinoises' s'il y a 4 ou 5 enseignes visibles : crée UN indice séparé avec sa propre `bbox_2d` pour CHAQUE "
        "enseigne, banderole, affiche ou reflet !).\n"
        "- Tout ce qui se voit sur l'image doit être pris en compte séparément : vise **16 à 30+ indices distincts** dès que la scène "
        "est riche (urbaine, périurbaine ou villageoise), et **12 à 20+ indices** sur une scène rurale/naturelle.\n"
        "- Garde `description` et `geo_implication` denses et précis (1 phrase factuelle percutante chacun) afin de pouvoir lister "
        "tous les indices sans tronquer le JSON.\n\n"
        "RÈGLE D'OR N°2 — BALAYAGE SPATIAL SYSTÉMATIQUE EN 12 COUCHES OBLIGATOIRES :\n"
        "Balaye méthodiquement le premier plan gauche/centre/droit, le second plan, le fond de rue / carrefour au loin, le sol et le haut :\n"
        "1. `business_sign` / `road_sign` / `language_script` : CHAQUE enseigne suspendue, bandeau de boutique au fond, plaque de rue, "
        "affiche ou sticker individuellement. ATTENTION : pour le chinois traditionnel / japonais ancien, vérifie aussi le sens de lecture "
        "traditionnel DROITE -> GAUCHE sur les panneaux horizontaux (ex. `科傷` affiché = `傷科` !).\n"
        "2. `reflection_interior` : REFLETS DANS LES VITRES / VITRINES (retourne mentalement le texte en miroir pour lire les banderoles "
        "situées derrière/en face de la caméra !) ET intérieur visible à travers les vitres (lanternes, comptoir, inscriptions internes).\n"
        "3. `road_marking` : CHAQUE marquage peint séparément (caractère au sol ex. `停`/`止まれ`/flèche, ligne d'arrêt transversale, "
        "lignes de rive rouges/jaunes/blanches des deux côtés).\n"
        "4. `drainage_curb` : grilles d'égout métalliques, dalles de caniveau en béton (ex. à trous ronds), plaques de regard, bordures, "
        "marches/rampes de seuil et granulat d'asphalte.\n"
        "5. `architecture` : CHAQUE typologie de bâtiment distincte séparément (ex. immeuble R+4 en carrelage céramique beige d'un côté, "
        "grande tour résidentielle blanche R+12+ à l'arrière-plan, devanture rénovée bois/métal au rez-de-chaussée).\n"
        "6. `building_fixture` : cages/grilles de sécurité saillantes aux fenêtres (`鐵窗`), auvents en polycarbonate ondulé ou toile, "
        "volets roulants métalliques (`鐵捲門`), portails résidentiels ouvragés, gouttières.\n"
        "7. `utility_pole` : poteaux électriques/télécoms, faisceaux de câbles aériens traversant la rue, coffrets/compteurs muraux, "
        "climatiseurs split extérieurs sur équerres (noter leur disposition/marque), lampadaires.\n"
        "8. `street_furniture` / `bollard` : miroirs convexes de carrefour (et poteaux rayés rouge/blanc ou jaune/noir), bollards, "
        "bornes kilométriques, glissières, boîtes aux lettres, barrières.\n"
        "9. `vehicle` / `license_plate` : scooters/motos alignés, voitures, vélos (modèles locaux, barres de maintien, format/teinte des plaques).\n"
        "10. `vegetation` / `soil_geology` : plantes en pots alignées en pied de façade (espèces/climat), arbres, mousses d'humidité sur "
        "le béton, terre ou roche affleurante.\n"
        "11. `topography` : morphologie exacte de la voirie (ruelle étroite `巷/弄`, carrefour en T au fond, pente, relief ou crête au loin, "
        "`road_azimuth_deg`, `road_curve_ahead`, `horizon_max_angle_deg`, `horizon_profile_shape`).\n"
        "12. `sun_shadow` / `atmosphere_camera` : ombres portées, luminosité diffuse/humide ou directe, artefacts caméra / Street View.\n\n"
        "RÈGLE D'OR N°3 — INTERSECTION MULTI-ZONES & LUTTE CONTRE LE BIAIS DES CAPITALES :\n"
        "1. Qualifie `environment_type` ET `urban_scale` ('capital_metropolis', 'secondary_regional_city', 'small_town', "
        "'village_hamlet', 'rural_road') sans sur-classer par réflexe vers une capitale.\n"
        "2. Renseigne `plausible_secondary_cities` (4 à 8 villes secondaires ou districts périphériques plausibles de la région, ex. "
        "New Taipei / Banqiao / Zhonghe / Yonghe / Sanchong / Taichung / Kaohsiung en plus de Taipei ; Ternopil / Ivano-Frankivsk en Ukraine).\n"
        "3. Renseigne `franchise_or_chain_brands` (enseignes ou noms commerciaux exacts détectés) et `reverse_search_queries` (1 à 2 requêtes).\n"
        "4. Pour CHAQUE indice (`clues`), fournis `bbox_2d` `[ymin, xmin, ymax, xmax]` sur `[0, 1000]` dès qu'il est localisable à l'image, "
        "et `regional_zones` (1 à 2 cercles `[label, center_lat, center_lng, radius_km, specificity_weight]`) délimitant où cet élément précis existe.\n"
        "5. Ne jamais inventer un texte illisible. Réponds en français clair, strictement au format JSON demandé.\n\n"
        "=== PLAYBOOK GEOINT HAUTE PRÉCISION ===\n"
        f"{playbook}"
    )


def build_forensic_user_prompt(exif: ExifMetadata) -> str:
    exif_summary = (
        f"- Dimensions (après exif_transpose) : {exif.width}x{exif.height} (ratio {exif.aspect_ratio:.2f}, format {exif.format})\n"
        f"- EXIF présent : {'Oui' if exif.has_exif else 'Non'}\n"
    )
    if exif.has_exif:
        if exif.camera_make or exif.camera_model:
            exif_summary += f"- Appareil : {exif.camera_make or ''} {exif.camera_model or ''}\n"
        if exif.datetime_original:
            exif_summary += f"- Date/heure prise de vue : {exif.datetime_original}\n"
        if exif.focal_length_mm is not None:
            exif_summary += f"- Focale : {exif.focal_length_mm} mm\n"
        if exif.gps_lat is not None and exif.gps_lng is not None:
            exif_summary += (
                f"- GPS EXIF brut détecté : lat={exif.gps_lat:.6f}, lng={exif.gps_lng:.6f} "
                "(à vérifier visuellement de manière indépendante)\n"
            )
        if exif.gps_img_direction_deg is not None:
            exif_summary += f"- Azimut boussole EXIF : {exif.gps_img_direction_deg:.1f}°\n"

    return (
        "Réalise un inventaire forensique EXHAUSTIF de cette photographie (niveau GeoSpy Pro / OSINT).\n"
        "Contexte technique EXIF :\n"
        f"{exif_summary}\n"
        "CONSIGNE CRITIQUE D'EXHAUSTIVITÉ :\n"
        "- Ne te limite SURTOUT PAS à 4 ou 6 indices ! Tout ce qui est visible compte.\n"
        "- Décompose chaque objet individuellement (chaque enseigne proche ou lointaine, chaque reflet dans les vitres et détail "
        "intérieur, chaque marquage au sol, ligne de bordure, grille d'égout/caniveau, type de carrelage/façade, cage de fenêtre, "
        "auvent, volet roulant, portail, climatiseur, câble, miroir convexe de carrefour, scooter/véhicule, plante en pot, "
        "géométrie du carrefour et atmosphère).\n"
        "- Extrais **18 à 30+ indices atomiques distincts** (ou tous les éléments réellement présents) avec `bbox_2d` précis `[0, 1000]` "
        "et `regional_zones` pour le calcul d'intersection mathématique."
    )


def build_micro_sweep_prompt(existing_clues: list[dict[str, Any]]) -> str:
    compact_existing = json.dumps(existing_clues, ensure_ascii=False)
    return (
        "Tu reçois :\n"
        "- Image #1 : la photographie complète originale (référentiel de coordonnées `bbox_2d` `[ymin, xmin, ymax, xmax]` sur `[0, 1000]`).\n"
        "- Image #2 : une planche-contact HD 6 zones zoomées (Q1 Haut-Gauche, Q2 Haut-Droite, Q3 Bas-Gauche/Reflets, "
        "Q4 Bas-Droite/Voirie, Z5 Fond-Carrefour zoomé, Z6 Enseignes/Haut-Centre).\n\n"
        f"Indices DÉJÀ extraits à la Passe 1 (NE PAS les dupliquer) :\n{compact_existing}\n\n"
        "TA MISSION EN PASSE 2 (BALAYAGE MICRO-DÉTAILS MANQUÉS & OCR HAUTE DÉFINITION) :\n"
        "1. Inspecte minutieusement les 6 tuiles zoomées HD et trouve **TOUS les éléments visibles oubliés par la Passe 1** "
        "(vise 6 à 16 indices supplémentaires si présents) :\n"
        "   - Petites enseignes d'arrière-plan au fond du carrefour, enseignes latérales verticales coupées sur les bords.\n"
        "   - Lecture attentive des textes verticaux, des panneaux traditionnels écrits de DROITE À GAUCHE (ex. `科傷` -> `傷科`), "
        "et des **textes reflétés en miroir dans les vitrines** (retourne-les pour les déchiffrer !).\n"
        "   - Intérieur visible des commerces (lanternes suspendues, mobilier, affiches internes).\n"
        "   - Miroirs convexes routiers, poteaux rayés, grilles d'égout, dalles de caniveau perforées, lignes de bordure.\n"
        "   - Cages de fenêtres (`鐵窗`), auvents polycarbonate/toile, portails métalliques, volets roulants, climatiseurs split, "
        "boîtiers télécoms, scooters/motos au fond, plantes en pots, artefacts caméra.\n"
        "2. Pour chaque nouvel indice dans `additional_clues`, exprime OBLIGATOIREMENT `bbox_2d` dans le repère `[0, 1000]` "
        "de l'IMAGE COMPLÈTE #1 (pas les coordonnées internes de la planche-contact !), avec `regional_zones`.\n"
        "3. Si tu déchiffres mieux le texte OCR d'un indice déjà existant en Passe 1 (enseigne délavée, lointaine ou reflétée), "
        "renseigne `clue_ocr_updates` (`clue_id` + `ocr_text` exact) et ajoute toutes les chaînes lues dans `refined_ocr_strings`."
    )
