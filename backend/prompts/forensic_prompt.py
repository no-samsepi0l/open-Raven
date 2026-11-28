"""Prompt système et consignes utilisateur pour ForensicExtractorAgent."""

from __future__ import annotations

from backend.prompts import load_geoint_playbook
from backend.schemas.investigation import ExifMetadata


def build_forensic_system_instruction() -> str:
    playbook = load_geoint_playbook()
    return (
        "Tu es ForensicExtractorAgent, expert senior en analyse forensique d'images OSINT/GEOINT.\n"
        "Ta mission est d'inspecter minutieusement l'image fournie (déjà redressée par exif_transpose) "
        "et d'extraire TOUS les indices géographiques exploitables, sans jamais inventer de texte illisible.\n\n"
        "RÈGLES STRICTES POUR LES BOUNDING BOXES :\n"
        "- Chaque indice localisable sur l'image DOIT inclure une bounding box normalisée au format "
        "[ymin, xmin, ymax, xmax] sur l'échelle entière [0, 1000] (0 = bord haut/gauche, 1000 = bord bas/droit).\n"
        "- Vérifie que 0 <= ymin < ymax <= 1000 et 0 <= xmin < xmax <= 1000.\n"
        "- Privilégie la précision des textes OCR (enseignes, plaques de rues, panneaux, numéros, logos, lignes de bus).\n"
        "- Indique honnêtement ton niveau de confiance (0.0 à 1.0) pour chaque indice.\n"
        "- Réponds en français clair et précis, strictement au format JSON demandé.\n\n"
        "=== PLAYBOOK GEOINT DE RÉFÉRENCE ===\n"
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
                "(à noter comme piste prioritaire mais toujours analyser les preuves visuelles indépendamment)\n"
            )
        if exif.gps_img_direction_deg is not None:
            exif_summary += f"- Azimut boussole EXIF : {exif.gps_img_direction_deg:.1f}°\n"

    return (
        "Analyse cette image en appliquant systématiquement le playbook GEOINT.\n"
        "Contexte technique EXIF extrait sur le fichier brut :\n"
        f"{exif_summary}\n"
        "Extrais entre 4 et 14 indices visuels distincts, triés du plus discriminant au moins discriminant, "
        "avec leurs bounding boxes exactes [ymin, xmin, ymax, xmax] sur [0, 1000], tous les textes OCR lisibles, "
        "le sens de circulation, les langues/scripts, l'azimut solaire/caméra estimé et tes premières pistes géographiques."
    )
