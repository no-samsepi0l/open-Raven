# Open-Raven

**Open-Raven** est une plateforme locale **OSINT / GEOINT** de géolocalisation d'images pilotée par un pipeline multi-agents asynchrone, conçue pour fonctionner à **0 € de coût d'API tierces** (Gemini Free Tier + OpenStreetMap / Overpass / Nominatim / Wikidata + DuckDuckGo + Panoramax / Mapillary / Wikimedia Commons + Globe 3D MapLibre).

> [!WARNING]
> **Projet en cours de développement actif (WIP)** — Certaines briques d'interface et d'affinage sont encore en cours d'amélioration.

---

## Fonctionnalités principales

- **Pipeline Multi-Agents GEOINT spécialisés** :
  1. **`ForensicExtractorAgent`** : lecture EXIF brute (avant `exif_transpose`), **extraction forensique exhaustive en 2 passes** (inventaire atomique sur 12 couches visuelles + mosaïque HD 6 zones dès `640 px` couvrant reflets de vitrines, lecture CJK droite-gauche, marquages, drainage, équipements muraux et arrière-plan), *bounding boxes* normalisées `[0, 1000]` et **intersection mathématique multi-zones** (inspirée de *GeoSpy*).
  2. **`GeoHypothesizerAgent`** : entonnoir spatial *Macro → Micro* (*Pays → Région/Ville secondaire → Quartier → Rue & Numéro*) avec **lutte anti-biais des grandes métropoles**, balayage régional des enseignes/franchises OpenStreetMap, **appariement vectoriel de géométrie routière OSM** (azimut + courbure), **ray-casting d'horizon MNT 3D** (*Terrarium DEM*), **recherche d'image inversée critique** (seuil strict `>= 95 %` + échantillons triés par IA confirmables par l'analyste), requêtes **Wikidata SPARQL `wikibase:around`**, géocodage Nominatim/Photon et mémoire d'exclusion.
  3. **`StreetImageryVerifierAgent`** : *Street Scout* parallèle (`50 m → 150 m`) sur **Panoramax STAC**, **KartaView**, **Mapillary Graph v4** (optionnel) et **Wikimedia Geosearch**, découpage latéral multi-angles (`±85°`) des panoramas 360°, ainsi qu'un **vérificateur d'orthophoto aérienne centrée** (*Esri World Imagery* Zoom 18/19) lorsque la couverture street-level ouverte est absente.
  4. **`OrchestratorAgent`** : exécution interactive **cycle par cycle** avec budget temps configurable par cycle, diffusion temps réel **SSE** (*Server-Sent Events* avec tampon de relecture), critique inter-cycles et export Markdown / JSON.
- **Interface Tactique 3D (inspirée de GeoSpy Raven & OceanIR)** :
  - Globe 3D **MapLibre GL JS v5** avec **ciel étoilé 3D anthracite (`#353535`)**, shader WebGL d'éclairage directionnel et d'atmosphère concentrique style **OceanIR**, palette monochrome haute lisibilité (`OpenFreeMap Dark` re-stylisé sans clé API + bascule satellite Esri).
  - Inventaire forensique interactif dans le panneau gauche, comparateur temps réel **Street-Level + mini-carte satellite synchronisée** dans le panneau droit, et validation humaine en 1 clic des échantillons d'images inversées.
  - Workflow central étape par étape : choix de la durée du cycle → suivi temps réel des agents → zoom sur le candidat #1 avec cercle d'incertitude → choix entre **Continuer dans la zone**, **Exclure & Refaire**, ou **Résultat Final** (avec liens directs *Google Street View, Panoramax, Mapillary, OpenStreetMap*).
  - **Graphe dynamique des Agents** visualisant en direct l'état et le rôle de chaque agent et outil connecté.
- **Passerelle Gemini résiliente pour le Free Tier** :
  - Cascade automatique sur **7 modèles gratuits** à quotas indépendants (`gemini-4-hydrogen` → `gemini-3.8-flash` → `gemini-3.7-flash` → `gemini-3.6-flash` → `gemini-3.5-flash` → `gemini-3.5-flash-lite` → `gemini-3.1-flash-lite`).
  - Rotation multi-clés API avec transfert automatique du contexte d'enquête (*handoff*).

---

## Architecture

```mermaid
flowchart LR
    UI["Frontend React 19 + MapLibre Globe 3D"] -- "REST + SSE" --> API["FastAPI Backend"]
    API --> ORCH["OrchestratorAgent"]
    ORCH --> A1["1. ForensicExtractorAgent\n(EXIF + BBoxes + Zoom OCR)"]
    ORCH --> A2["2. GeoHypothesizerAgent\n(DDG + Bellingcat OSM + Wikidata)"]
    ORCH --> A3["3. StreetImageryVerifierAgent\n(Panoramax + Mapillary + 360° Crops)"]
    A1 & A2 & A3 --> GW["GeminiGateway\n(Multi-Clés + Cascade 7 Modèles)"]
```

---

## Stack 100 % Gratuite (`0 €`)

| Brique | Solution intégrée | Clé API requise ? |
| :--- | :--- | :---: |
| Vision & Raisonnement | Google Gemini API (*Free Tier* via Google AI Studio) | Oui (gratuite) |
| Globe 3D & Tuiles | MapLibre GL JS v5 + OpenFreeMap Vector + Esri Imagery | Non |
| Recherche Web & Encyclopédique | DuckDuckGo (`ddgs`) + Wikipedia + Wikidata SPARQL | Non |
| Géocodage & Géospatial | Nominatim + Photon Komoot + Overpass QL validé | Non |
| Imagerie Street-Level | Panoramax STAC + Wikimedia Geosearch (+ Mapillary optionnel) | Non (Mapillary opt.) |

---

## Installation & Démarrage rapide

### Prérequis
- **Python 3.11+**
- **Node.js 20+** & `npm`
- Une clé API gratuite **Google AI Studio** ([aistudio.google.com/apikey](https://aistudio.google.com/apikey))

### 1. Configuration de l'environnement
```bash
cp .env.example .env
```
Ouvrez `.env` et renseignez votre clé `GEMINI_API_KEY=...` (le fichier `.env` est strictement ignoré par Git et protégé par un hook `pre-commit`).

### 2. Installation des dépendances
```bash
python3 -m venv backend/.venv
backend/.venv/bin/pip install -r backend/requirements.txt
npm --prefix frontend install
```

### 3. Lancement (Backend `:8000` + Frontend `:5173`)
```bash
./dev.sh
```
Puis ouvrez `http://127.0.0.1:5173` dans votre navigateur.

### Test en ligne de commande (CLI)
```bash
backend/.venv/bin/python backend/cli_test.py --cycles 1 /chemin/vers/photo.jpg
```

### Tests automatisés & vérification de sécurité
```bash
backend/.venv/bin/pytest backend/tests/ -v
npm --prefix frontend run build
bash scripts/check_secrets.sh --all
```

---

## Protection des clés API
- `.env` et toutes ses variantes (`**/.env*` hors `.env.example`) sont exclus dans `.gitignore`.
- Le script `scripts/check_secrets.sh` (installable en `.git/hooks/pre-commit`) bloque automatiquement tout commit contenant une clé `AIza...`, un token Mapillary/GitHub ou un fichier `.env`.
- Les clés saisies dans *Paramètres IA* côté interface restent exclusivement dans le `localStorage` du navigateur et ne sont jamais incluses dans les exports JSON/Markdown.

---

## Usage éthique & responsable
Open-Raven est conçu pour la **vérification journalistique (fact-checking)**, la recherche académique en vision/géolocalisation, les défis **OSINT / CTF / GeoGuessr** et la documentation d'intérêt public. N'utilisez jamais cet outil pour le harcèlement, le *doxxing*, la surveillance illicite de personnes privées ou toute activité contraire aux lois en vigueur.

---

## Licence
Distribué sous licence [MIT](LICENSE).
