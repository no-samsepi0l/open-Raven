<div align="center">

<br />

```text
  ██████╗ ██████╗ ███████╗███╗   ██╗      ██████╗  █████╗ ██╗   ██╗███████╗███╗   ██╗
 ██╔═══██╗██╔══██╗██╔════╝████╗  ██║      ██╔══██╗██╔══██╗██║   ██║██╔════╝████╗  ██║
 ██║   ██║██████╔╝█████╗  ██╔██╗ ██║█████╗██████╔╝███████║██║   ██║█████╗  ██╔██╗ ██║
 ██║   ██║██╔═══╝ ██╔══╝  ██║╚██╗██║╚════╝██╔══██╗██╔══██║╚██╗ ██╔╝██╔══╝  ██║╚██╗██║
 ╚██████╔╝██║     ███████╗██║ ╚████║      ██║  ██║██║  ██║ ╚████╔╝ ███████╗██║ ╚████║
  ╚═════╝ ╚═╝     ╚══════╝╚═╝  ╚═══╝      ╚═╝  ╚═╝╚═╝  ╚═╝  ╚═══╝  ╚══════╝╚═╝  ╚═══╝
```

### Plateforme Locale Multi-Agents de Géolocalisation OSINT / GEOINT (`0 €` First)

**Vision multimodale · Intersection spatiale Venn · Moteur local PyTorch VPR + LightGlue · Globe 3D tactique**

<br />

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-111111?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Async%20SSE-111111?style=for-the-badge&logo=fastapi&logoColor=009688)](https://fastapi.tiangolo.com/)
[![React 19](https://img.shields.io/badge/React-19%20%2B%20TypeScript-111111?style=for-the-badge&logo=react&logoColor=61DAFB)](https://react.dev/)
[![MapLibre GL 3D](https://img.shields.io/badge/MapLibre%20GL-v5%203D%20Globe-111111?style=for-the-badge&logo=mapbox&logoColor=white)](https://maplibre.org/)
[![PyTorch CPU](https://img.shields.io/badge/PyTorch-VPR%20%2B%20LightGlue-111111?style=for-the-badge&logo=pytorch&logoColor=EE4C2C)](https://pytorch.org/)
[![Gemini & OpenRouter](https://img.shields.io/badge/AI-Gemini%204%20%2B%20OpenRouter-111111?style=for-the-badge&logo=googlegemini&logoColor=8AB4F8)](https://aistudio.google.com/)
[![Cost 0 EUR](https://img.shields.io/badge/Co%C3%BBt%20API-0%20%E2%82%AC%20Free%20Tier-0a7d4f?style=for-the-badge)](#stack-100--gratuite-0-)
[![License MIT](https://img.shields.io/badge/Licence-MIT-222222?style=for-the-badge)](LICENSE)

<br />

[Architecture](#architecture-du-système) · [Entonnoir 3 Cycles](#entonnoir-géospatial-en-3-cycles) · [Comment ça fonctionne](#comment-ça-fonctionne--moteurs-danalyse) · [Passerelle IA](#passerelle-ia-résiliente-free-tier-openrouter--option-tier-1-neon) · [Installation](#installation--démarrage-rapide) · [Sécurité](#sécurité-éthique--licence)

</div>

---

> [!NOTE]
> **Open-Raven** est conçu pour fonctionner **100 % en local** à **0 € de coût d'API tierces** grâce au Free Tier Google AI Studio (multi-projets), à un relais optionnel OpenRouter Vision, à des sources géospatiales ouvertes (*OpenStreetMap, Overpass, Nominatim, Photon, Wikidata, AWS Terrarium DEM, Panoramax, KartaView, Wikimedia*) et à un moteur de vision géométrique **PyTorch CPU local** (*EigenPlaces / ConvNeXt-GeM + DISK/LightGlue + MAGSAC++*). Une **option dédiée API Payante (Tier 1)** strictement isolée est également disponible pour activer **`gemini-4-neon`** sans jamais impacter le mode gratuit.

---

## Vue d'ensemble & Capacités Clés

| Domaine | Capacités intégrées |
| :--- | :--- |
| **Forensique Multimodale** | Lecture EXIF brute avant redressement d'orientation, extraction en **2 passes** (12 catégories d'indices + mosaïque HD 6 zones dès `640 px` pour reflets, enseignes lointaines et textes droite-gauche), zones d'indices encadrées directement sur la photo. |
| **Triangulation Multi-Photos** | Import de **1 à 5 photos** dès le lancement ou en cours d'enquête avec contrainte de distance sélectionnable par cliché : **`Même endroit pile (≤ 30 m)`** ou **`Zone < 500 m`**, exploitée simultanément par l'IA et PyTorch. |
| **Recherche Spécifique** | Mode dédié permettant de désigner intuitivement une **région** ou une **ville** (barre de recherche intégrée + surbrillance des contours administratifs au survol de la souris sur le globe 3D) et de **démarrer directement au Cycle 2**. |
| **Intersection Spatiale Venn** | Au Cycle 2, dessin d'une zone ovale par indice visuel et calcul exact de leurs superpositions pour isoler sur le globe le noyau de recoupement maximal (zones partielles en vert, noyau central en rouge). |
| **Chasseur de Rue PyTorch (Cycle 3)** | Balayage massif des clichés *Panoramax / KartaView / Mapillary / Wikimedia* autour du quartier en **0 appel API IA** : pré-filtrage visuel global puis vérification géométrique point par point en local sur CPU + secours vue satellite. |
| **Vérification Terrain & Aérienne** | *Street Scout* multi-sources (`50 m → 150 m`), découpage de panoramas 360°, comparaison de forme de route OpenStreetMap, profil d'horizon 3D en montagne et vue aérienne centrée *Esri Zoom 18/19*. |
| **Interface Tactique 3D OceanIR** | Globe 3D **MapLibre GL JS v5**, ciel étoilé WebGL anthracite, suivi temps réel **SSE**, retour arrière de cycle (*rollback*), mémoire d'exclusion des faux positifs, graphe dynamique des agents et export Markdown / JSON. |

---

## Architecture du Système

```mermaid
flowchart TB
    subgraph FE["Frontend Tactique 3D (React 19 + TypeScript + MapLibre GL v5)"]
        UI_DOSSIER["Panneau Dossier\n(Multi-Photos + EXIF + Indices)"]
        UI_GLOBE["Globe 3D OceanIR\n(Venn · Candidats · Recherche Spécifique)"]
        UI_FEED["Flux SSE Live & Comparateur\n(Street-Level + Mini-Carte + Graphe Agents)"]
    end

    subgraph API["Backend FastAPI Asynchrone (REST + SSE Replay Buffer)"]
        ROUTES["/api/investigate · /drilldown · /rollback-cycle\n/extra-photos · /geo/area-at · /openrouter/models"]
        STORE["SessionStore TTL + Proxy Images Sécurisé"]
    end

    subgraph AGENTS["Pipeline Multi-Agents GEOINT"]
        ORCH["OrchestratorAgent\n(Cycle-par-Cycle · Critique · Verdict)"]
        A1["1. ForensicExtractorAgent\n(EXIF + 2 Passes HD + Zones d'indices)"]
        A2["2. GeoHypothesizerAgent\n(Outils OSINT · Venn · Chasseur Cycle 3)"]
        A3["3. StreetImageryVerifierAgent\n(Panoramax · KartaView · 360° · Orthophoto)"]
    end

    subgraph ENGINES["Moteurs Locaux & Outils Ouverts (0 €)"]
        PYTORCH["Moteur PyTorch CPU Local\n(Empreinte visuelle VPR + Points clés LightGlue)"]
        GEO["OSM Overpass · Nominatim · Photon\nWikidata · DuckDuckGo · Reverse Image"]
        PHYS["Forme des routes OSM\nProfil d'horizon 3D · Imagerie Satellite Esri"]
    end

    subgraph AI["Passerelle IA Hybride (GeminiGateway · Streaming natif)"]
        FAST["Rôle fast (0 € Free Tier) : gemini-3.5-flash-lite\n(Forensics · Triage · Verdict)"]
        REASON["Rôle reasoning : Rotation Free Tier\nHydrogen → 3.8-Flash → 3.6-Flash → Nemotron OR"]
        PAID["Option isolée Tier 1 Payant\ngemini-4-neon / 4-hydrogen (si activé)"]
    end

    FE -- "REST + SSE" --> ROUTES
    ROUTES --> STORE
    ROUTES --> ORCH
    ORCH --> A1 & A2 & A3
    A2 --> GEO & PHYS & PYTORCH
    A3 --> PYTORCH & PHYS
    A1 --> FAST
    A2 & A3 --> REASON
    A2 & A3 -. "si option Tier 1 ON" .-> PAID
    ORCH --> FAST
```

---

## Entonnoir Géospatial en 3 Cycles

Open-Raven resserre progressivement l'échelle géographique étape par étape afin d'éviter de deviner une rue au hasard trop tôt ou de tomber dans le biais des grandes capitales :

```mermaid
flowchart LR
    START(["Import 1–5 Photos\n(Standard ou Recherche Spécifique)"])

    START -- "Mode Standard" --> C1["Cycle 1 · Région / Ville\nRayon calibré : 6,5–35 km (urbain)\nou 25–140 km (rural)"]
    START -- "Recherche Spécifique\n(Région / Ville sélectionnée)" --> C2
    C1 -- "Validation analyste\n(ou Exclure & Refaire)" --> C2["Cycle 2 · Quartier / Secteur\nIntersection spatiale Venn +\nRayon calibré : 0,8–4,5 km (urbain)\nou 2–12 km (rural)"]
    C2 -- "Validation analyste\n(ou Rollback Cycle)" --> C3["Cycle 3 · Rue & Point Exact\nChasseur PyTorch local +\nStreet Scout + Orthophoto\nRayon calibré : 15–600 m"]
    C3 --> FINAL(["Verdict Verrouillé\n+ Liens Street View / Panoramax / OSM\n+ Export JSON / Markdown"])
```

---

## Comment ça fonctionne : Moteurs d'Analyse

Open-Raven ne se contente pas de demander une réponse à une IA : chaque piste visuelle est croisée, filtrée et recoupée sur le terrain par **5 mécanismes complémentaires**.

### 1. Zones d'Indices & Intersection Spatiale (Cycle 2 — Style GeoSpy)

<div align="center">
  <img src="docs/assets/spatial-intersection-geospy.svg" alt="Schéma d'intersection spatiale multi-indices style GeoSpy — Open-Raven" width="100%" />
</div>

<br />

Au lieu de chercher un point unique à l'aveugle, Open-Raven raisonne **par croisement d'indices**, exactement comme un enquêteur qui superpose des calques transparents sur une carte :

1. **Une zone par indice visuel** *(ellipses violettes en pointillés)* : chaque indice distinct observé sur la photo — orientation de la lumière et des ombres, type de végétation et relief, style d'architecture et matériaux de construction, mobilier urbain — dessine sa propre zone géographique probable à l'intérieur de la région trouvée au Cycle 1.
2. **Recouvrements partiels** *(en vert)* : partout où plusieurs ellipses se chevauchent, plusieurs indices indépendants pointent simultanément vers le même secteur. Les zones isolées qui ne satisfont qu'un seul critère sont naturellement dépriorisées.
3. **Noyau d'intersection maximal** *(en rouge)* : l'endroit exact où **tous les indices concordent en même temps** forme un noyau central beaucoup plus petit que la zone initiale. Open-Raven découpe proprement ces formes à l'intérieur du périmètre de recherche et place ses candidats prioritaires (`01`, `02`…) directement dans ce cœur pour le passage au Cycle 3.

---

### 2. Chasseur de Rue Local en PyTorch (Cycle 3 — 0 appel API IA)

Quand on passe à l'échelle de la rue exacte, comparer manuellement des dizaines de photos Street-Level avec un LLM serait trop lent et trop coûteux. Open-Raven embarque donc un **moteur de vision 100 % local sur ton CPU** (`local_vision_vpr.py` + `cycle3_street_hunter.py`) qui fonctionne en deux temps :

- **Étape 1 — Tri visuel ultra-rapide (empreinte globale)** : l'IA locale résume ta photo cible ainsi que toutes les photos de rue publiques (*Panoramax, KartaView, Mapillary, Wikimedia*) collectées autour du quartier en une « empreinte visuelle » compacte. En quelques fractions de seconde, elle classe les rues par ressemblance globale et écarte les endroits manifestement différents.
- **Étape 2 — Comparaison point par point & garde-fou anti-faux-positifs** : sur les meilleures pistes retenues, le moteur repère des centaines de points clés (angles de fenêtres, arêtes de toitures, poteaux, perspectives) et vérifie qu'ils s'alignent de façon géométriquement cohérente sur **toute la scène**. Un garde-fou empêche un faux verrouillage : si seuls quelques détails regroupés dans un coin se ressemblent (par exemple un panneau ou un logo courant), le score est automatiquement plafonné pour éviter toute fausse certitude.

---

### 3. Lecture du Relief & Profil d'Horizon 3D (Zones rurales et montagnes)

Dans les zones de campagne ou de montagne sans couverture Street View, le relief lui-même sert de signature géographique :

- Open-Raven télécharge gratuitement les données d'altitude mondiales (*AWS Terrarium*) autour de chaque lieu candidat.
- À partir de la position supposée du photographe et de la direction dans laquelle pointe l'appareil, le moteur simule **5 lignes de vue en éventail** (de la gauche vers la droite) en tenant compte de la courbure de la Terre.
- Il en déduit automatiquement la forme réelle de l'horizon visible depuis ce point précis (*terrain plat, pic central, vallée en U, crête montante vers la gauche ou vers la droite*) et élimine les candidats dont la silhouette de montagne contredit la photo.

---

### 4. Lecture de la Géométrie Routière (OpenStreetMap)

Une route photographiée porte des indices géométriques très fiables : sens de la chaussée, virage à gauche ou à droite, carrefour en T ou en croix.

- Open-Raven extrait directement les tracés vectoriels d'OpenStreetMap autour de chaque candidat et mesure l'orientation ainsi que la courbure de chaque segment de voie.
- Dès qu'une route s'incurve franchement (plus d'environ 11°), elle est étiquetée comme **virage à gauche** ou **virage à droite** ; sinon comme **ligne droite**. Les points où plusieurs voies distinctes se rejoignent sont automatiquement identifiés comme **carrefours**.
- Cela permet d'écarter d'office une avenue rectiligne quand la photo montre clairement une courbe ou une intersection.

---

### 5. Triangulation Multi-Photos

Si tu disposes de plusieurs clichés liés à la même scène (jusqu'à **5 photos** par enquête), tu peux les charger ensemble dès le départ ou en ajouter en cours d'analyse en précisant leur proximité réelle :

- **`Même endroit pile (≤ 30 m)`** : les photos montrent le même lieu sous différents angles. Open-Raven croise tous les détails sur un mouchoir de poche et les confronte simultanément aux vues de rue.
- **`Zone < 500 m`** : les photos proviennent du même quartier (rues voisines, façades proches). Les agents recherchent les commerces, rues et repères coexistant dans un rayon de 500 mètres autour du point cible.

---

## Passerelle IA Résiliente (Free Tier, OpenRouter & Option Tier 1 Neon)

Open-Raven combine un mode **`0 €` par défaut ultra-résilient** (streaming natif + rotation multi-projets) et une **option API Payante (Tier 1)** strictement isolée pour les enquêtes demandant **`gemini-4-neon`** sans aucun pic `503` :

```mermaid
flowchart LR
    CALL["Appel Agent"] --> SPLIT{"Rôle ?"}
    SPLIT -- "fast · toujours 0 € si clé Free Tier\n(Forensics · Triage · Verdict)" --> LITE["gemini-3.5-flash-lite\n(Free Tier rapide)"]
    SPLIT -- "reasoning + Option Tier 1 ON" --> PAID["Clé Gemini Payante (Tier 1)\ngemini-4-neon ou 4-hydrogen\n(60 RPM · 0 erreur 503 Free Tier)"]
    SPLIT -- "reasoning · Mode 0 € Free Tier\n(Hypotheses · Venn · Verifier B)" --> H1["gemini-4-hydrogen\nRotation Horizontale\nClé #1 → #2 → ... → #N"]
    H1 -- "429 / vague 503\n(retry poli + cooldown court)" --> F38["gemini-3.8-flash\nClé #1 → #2 → ... → #N"]
    F38 -- "épuisé" --> F36["gemini-3.6-flash\nClé #1 → #2 → ... → #N"]
    F36 -- "si clé OpenRouter" --> OR["nvidia/nemotron-3.5-super-vl:free\n(OpenRouter Vision)"]
    OR -- "ultime filet" --> LITE2["gemini-3.5-flash-lite\n→ gemini-3.1-flash-lite"]
```

- **Smart Role Split (`0 €` maximal)** : l'extraction forensique, le pré-tri visuel, l'audit de recherche inversée et le verdict final tournent sur `gemini-3.5-flash-lite` (Free Tier), réservant **100 % du modèle de raisonnement** aux étapes critiques (Hypothèses, Venn, Vérification haute précision).
- **Rotation Horizontale Multi-Projets (Free Tier)** : chaque clé issue d'un projet Google Cloud distinct possède son propre quota. En cas de `429` ou de `503` après un retry poli, seule la clé courante passe en pause courte et la clé suivante du **même modèle fort** reprend la main en conservant le contexte.
- **Option API Payante Tier 1 (`gemini-4-neon`) strictement isolée** : activable d'un clic dans *Paramètres IA* (ou via `GEMINI_PAID_API_KEY` dans `.env`). Quand l'option est **désactivée**, la clé payante n'est **jamais appelée (`0 €` garanti)**. Quand elle est **activée**, seul le raisonnement passe sur la clé Tier 1 (`gemini-4-neon` ou `gemini-4-hydrogen`), tandis que les tâches rapides continuent à tourner gratuitement sur tes clés Free Tier.
- **Mode Hybride OpenRouter** : en ajoutant une clé gratuite `openrouter.ai/keys`, tu peux soit utiliser `nvidia/nemotron-3.5-super-vl:free` en modèle principal (avec bascule automatique sur la chaîne horizontale Gemini), soit le garder en relais anti-saturation avant `flash-lite`.

---

## Stack 100 % Gratuite (`0 €`)

| Couche | Technologies & Sources | Clé API requise ? |
| :--- | :--- | :---: |
| **IA Multimodale** | Google Gemini API (`gemini-4-hydrogen`, `3.8-flash`, `3.6-flash`, `3.5-flash-lite`), OpenRouter Vision optionnel, **Option Tier 1 `gemini-4-neon`** | Oui (gratuite · Tier 1 opt.) |
| **Vision Locale (Cycle 3)** | PyTorch CPU · EigenPlaces / ConvNeXt-Tiny GeM · Kornia DISK + LightGlue · OpenCV MAGSAC++ | Non (100 % local) |
| **Globe 3D & Cartographie** | MapLibre GL JS v5 · OpenFreeMap Vector Dark · Esri World Imagery Satellite | Non |
| **OSINT & Encyclopédie** | DuckDuckGo (`ddgs`) · Wikipedia · Wikidata SPARQL | Non |
| **Géospatial & Relief 3D** | OpenStreetMap Overpass QL (validé) · Nominatim · Photon Komoot · AWS Terrarium DEM | Non |
| **Imagerie Street-Level** | Panoramax STAC · KartaView · Wikimedia Geosearch · *(Mapillary Graph v4 optionnel)* | Non *(Mapillary opt.)* |

---

## Installation & Démarrage Rapide

### Prérequis
- **Python 3.11+**
- **Node.js 20+** & `npm`
- Une ou plusieurs clés API gratuites **Google AI Studio** ([aistudio.google.com/apikey](https://aistudio.google.com/apikey)) — *idéalement dans des projets Google Cloud distincts pour multiplier le pool de requêtes* — et/ou une clé **OpenRouter** ([openrouter.ai/keys](https://openrouter.ai/keys)).

### 1. Cloner & configurer `.env`
```bash
git clone https://github.com/no-samsepi0l/open-Raven.git
cd open-Raven
cp .env.example .env
```
Renseigne dans `.env` :
```dotenv
GEMINI_API_KEY=votre_cle_projet_1
# Optionnel : plusieurs clés de projets Google Cloud distincts pour rotation horizontale continue
GEMINI_API_KEYS=votre_cle_projet_2,votre_cle_projet_3
# Optionnel : clé dédiée Tier 1 payante pour activer gemini-4-neon (jamais appelée si l'option reste OFF)
GEMINI_PAID_API_KEY=
# Optionnel : clé gratuite OpenRouter (https://openrouter.ai/keys)
OPENROUTER_API_KEY=
```

### 2. Installer les dépendances Backend & Frontend
```bash
python3 -m venv backend/.venv
backend/.venv/bin/pip install -r backend/requirements.txt
npm --prefix frontend install
```

#### Optionnel (recommandé) — Activer le moteur local PyTorch Cycle 3 (CPU)
```bash
backend/.venv/bin/pip install -e "./backend[vision]"
```
> Sans ce supplément optionnel, Open-Raven fonctionne normalement et se replie proprement sur la vérification street-level classique.

### 3. Lancer l'application (`:8000` + `:5173`)
```bash
./dev.sh
```
Puis ouvre **[http://127.0.0.1:5173](http://127.0.0.1:5173)** dans ton navigateur.

---

## CLI, Tests & Benchmark

```bash
# Analyse en ligne de commande
backend/.venv/bin/python backend/cli_test.py --cycles 1 /chemin/vers/photo.jpg

# Suite complète de tests unitaires & d'intégration (50 tests)
backend/.venv/bin/pytest -q

# Vérification TypeScript & build production frontend
./frontend/node_modules/.bin/tsc -p frontend/tsconfig.json --noEmit
npm --prefix frontend run build

# Scan anti-fuite de secrets (fichiers suivis + non suivis)
bash scripts/check_secrets.sh --all
```

---

## Sécurité, Éthique & Licence

### Hygiène & Protection des Secrets
- `.env` et toutes ses variantes (`**/.env*` hors `.env.example`) sont strictement exclus dans `.gitignore`.
- Le script [`scripts/check_secrets.sh`](scripts/check_secrets.sh) bloque automatiquement tout commit contenant une clé Google `AIza...`, un token OpenRouter `sk-...`, Mapillary ou GitHub.
- Les clés renseignées dans *Paramètres IA* côté interface (Free Tier, Tier 1 Payant, OpenRouter) restent confinées au `localStorage` du navigateur, transitent uniquement en mémoire vive par session et **ne sont jamais écrites dans l'état ni dans les exports JSON/Markdown**.
- Les images externes sont servies via un proxy interne par identifiant validé par regex (aucun paramètre `?url=` arbitraire, protection anti-SSRF).

### Usage Responsable
Open-Raven est destiné à la **vérification journalistique (*fact-checking*)**, à la recherche académique en vision par ordinateur / géolocalisation, et aux défis **OSINT / CTF / GeoGuessr**. Il ne doit jamais être utilisé pour le harcèlement, le *doxxing*, la surveillance illicite d'individus privés ou toute activité illégale.

### Licence
Distribué sous licence **[MIT](LICENSE)**.
