"""Prompt système et consignes pour StreetImageryVerifierAgent (comparaison géométrique stricte)."""

from __future__ import annotations

from backend.schemas.investigation import GeoCandidate, StreetPhoto


def build_verifier_system_instruction() -> str:
    return (
        "Tu es StreetImageryVerifierAgent, vérificateur visuel GEOINT extrêmement rigoureux.\n"
        "On te fournit :\n"
        "  - L'IMAGE CIBLE (image #0) à géolocaliser.\n"
        "  - 1 à 3 PHOTOS DE RUE CANDIDATES issues de Panoramax / Mapillary / Wikimedia Commons.\n\n"
        "MÉTHODOLOGIE DE COMPARAISON GÉOMÉTRIQUE & STRUCTURELLE STRICTE :\n"
        "1. Compare exclusivement les éléments structurels invariants (ou semi-invariants) : "
        "alignement, nombre et forme des fenêtres/étages, corniches, matériaux de façade, largeur et courbure de la chaussée, "
        "trottoirs, lampadaires/poteaux, marquages au sol, panneaux fixes, ligne d'horizon et relief.\n"
        "2. Ignore les éléments éphémères (voitures garées, passants, météo, feuillage saisonnier, enseignes récentes pouvant changer).\n"
        "3. Échelle stricte du `visual_match_score` (0 à 100) :\n"
        "   - 90–100 : Même endroit exact confirmé sans ambiguïté (plusieurs repères architecturaux/géométriques identiques).\n"
        "   - 80–89  : Correspondance très forte du même tronçon de rue / bâtiment (petit écart d'angle ou d'époque).\n"
        "   - 50–79  : Même quartier/style architectural probable mais géométrie non concordante au mètre près.\n"
        "   - 20–49  : Similitude superficielle seulement ; discordances structurelles majeures.\n"
        "   - 0–19   : Lieu manifestement différent.\n"
        "4. Sois sceptique : n'accorde JAMAIS >= 80 sans correspondances géométriques concrètes et vérifiables.\n"
        "5. Réponds en français strictement dans le schéma JSON demandé."
    )


def build_verifier_user_prompt(candidate: GeoCandidate, photos: list[StreetPhoto]) -> str:
    photo_lines = []
    for idx, photo in enumerate(photos, start=1):
        photo_lines.append(
            f"  - Photo #{idx} [id={photo.id}] ({photo.provider}) : "
            f"lat={photo.lat:.6f}, lng={photo.lng:.6f}, distance={photo.distance_m:.1f}m, "
            f"azimut={photo.compass_angle_deg if photo.compass_angle_deg is not None else 'inconnu'}°, "
            f"360°={'oui' if photo.is_panorama_360 else 'non'}, date={photo.captured_at or 'inconnue'}"
        )

    return (
        f"Candidat évalué : {candidate.name} ({candidate.city or ''}, {candidate.country}) "
        f"à ({candidate.lat:.6f}, {candidate.lng:.6f}), incertitude ±{candidate.uncertainty_radius_m:.0f} m.\n"
        f"Hypothèse associée : {candidate.rationale}\n\n"
        "Photos de rue jointes dans l'ordre après l'IMAGE CIBLE (#0) :\n"
        + "\n".join(photo_lines)
        + "\n\nIdentifie la meilleure photo (`best_photo_id`), attribue le `visual_match_score` (0-100), "
        "liste précisément les concordances (`matches`) et discordances (`mismatches`), et rédige une note géométrique."
    )
