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

[Architecture](#architecture-du-système) · [Entonnoir 3 Cycles](#entonnoir-géospatial-en-3-cycles) · [Modèles Mathématiques](#fondements-mathématiques--moteurs-géométriques) · [Passerelle IA](#passerelle-ia-résiliente-gemini--openrouter) · [Installation](#installation--démarrage-rapide) · [Sécurité](#sécurité-éthique--licence)

</div>

---

> [!NOTE]
> **Open-Raven** est conçu pour fonctionner **100 % en local** à **0 € de coût d'API tierces** grâce au Free Tier Google AI Studio (multi-projets), à un relais optionnel OpenRouter Vision, à des sources géospatiales ouvertes (*OpenStreetMap, Overpass, Nominatim, Photon, Wikidata, AWS Terrarium DEM, Panoramax, KartaView, Wikimedia*) et à un moteur de vision géométrique **PyTorch CPU local** (*EigenPlaces / ConvNeXt-GeM + DISK/LightGlue + MAGSAC++*).

---

## Vue d'ensemble & Capacités Clés

| Domaine | Capacités intégrées |
| :--- | :--- |
| **Forensique Multimodale** | Lecture EXIF brute avant `exif_transpose`, extraction en **2 passes** (12 couches visuelles + mosaïque HD 6 zones dès `640 px` pour reflets, enseignes lointaines, CJK droite-gauche), *bounding boxes* normalisées `[0, 1000]`. |
| **Triangulation Multi-Photos** | Import de **1 à 5 photos** dès le lancement ou en cours d'enquête avec contrainte de distance sélectionnable par cliché : **`Même endroit pile (≤ 30 m)`** ou **`Zone < 500 m`**, exploitée simultanément par Gemini et PyTorch. |
| **Recherche Spécifique** | Mode dédié permettant de désigner intuitivement une **région** ou une **ville** (barre de recherche intégrée + surbrillance des contours administratifs GeoJSON au survol de la souris sur le globe 3D) et de **démarrer directement au Cycle 2**. |
| **Intersection Spatiale Venn** | Au Cycle 2, génération d'ellipses géodésiques par indice visuel, calcul sur grille dense `61 × 61`, découpage polygonal **Sutherland–Hodgman** et extraction du noyau de recouvrement maximal. |
| **Chasseur de Rue PyTorch (Cycle 3)** | Balayage massif des clichés *Panoramax / KartaView / Mapillary / Wikimedia* autour du quartier en **0 appel API LLM** : filtrage global **EigenPlaces / ConvNeXt-GeM VPR** + appariement local **DISK + LightGlue + MAGSAC++ RANSAC** + fallback **Cross-View Satellite**. |
| **Vérification Terrain & Aérienne** | *Street Scout* multi-sources (`50 m → 150 m`), découpage panoramique 360° (`±85°`), appariement vectoriel de polylignes routières OSM, **ray-casting d'horizon MNT 3D**, et orthophoto satellite centrée *Esri Zoom 18/19*. |
| **Interface Tactique 3D OceanIR** | Globe 3D **MapLibre GL JS v5**, ciel étoilé WebGL anthracite (`#353535`), suivi temps réel **SSE**, retour arrière de cycle (*rollback*), mémoire d'exclusion des faux positifs, graphe dynamique des agents et export Markdown / JSON. |

---

## Architecture du Système

```mermaid
flowchart TB
    subgraph FE["Frontend Tactique 3D (React 19 + TypeScript + MapLibre GL v5)"]
        UI_DOSSIER["Panneau Dossier\n(Multi-Photos + EXIF + Indices BBox)"]
        UI_GLOBE["Globe 3D OceanIR\n(Venn · Candidats · Recherche Spécifique)"]
        UI_FEED["Flux SSE Live & Comparateur\n(Street-Level + Mini-Carte + Graphe Agents)"]
    end

    subgraph API["Backend FastAPI Asynchrone (REST + SSE Replay Buffer)"]
        ROUTES["/api/investigate · /drilldown · /rollback-cycle\n/extra-photos · /geo/area-at · /openrouter/models"]
        STORE["SessionStore TTL + Proxy Images Sécurisé"]
    end

    subgraph AGENTS["Pipeline Multi-Agents GEOINT"]
        ORCH["OrchestratorAgent\n(Cycle-par-Cycle · Critique · Verdict)"]
        A1["1. ForensicExtractorAgent\n(EXIF + 2 Passes HD + BBox)"]
        A2["2. GeoHypothesizerAgent\n(Outils OSINT · Venn · Chasseur Cycle 3)"]
        A3["3. StreetImageryVerifierAgent\n(Panoramax · KartaView · 360° · Orthophoto)"]
    end

    subgraph ENGINES["Moteurs Locaux & Outils Ouverts (0 €)"]
        PYTORCH["Moteur PyTorch CPU Local\n(EigenPlaces/ConvNeXt-GeM + DISK/LightGlue + MAGSAC++)"]
        GEO["OSM Overpass · Nominatim · Photon\nWikidata SPARQL · DuckDuckGo · Reverse Image"]
        PHYS["Géométrie Routière OSM\nRay-Casting MNT AWS Terrarium · Esri Imagery"]
    end

    subgraph AI["Passerelle IA Hybride (GeminiGateway)"]
        FAST["Rôle fast : gemini-3.5-flash-lite\n(Forensics · Triage · Verdict)"]
        REASON["Rôle reasoning : Rotation Multi-Projets\nHydrogen → 3.8-Flash → 3.6-Flash → Nemotron OR"]
    end

    FE -- "REST + SSE" --> ROUTES
    ROUTES --> STORE
    ROUTES --> ORCH
    ORCH --> A1 & A2 & A3
    A2 --> GEO & PHYS & PYTORCH
    A3 --> PYTORCH & PHYS
    A1 --> FAST
    A2 & A3 --> REASON
    ORCH --> FAST
```

---

## Entonnoir Géospatial en 3 Cycles

Open-Raven calibre strictement la précision géographique étape par étape afin d'éliminer l'hallucination de coordonnées prématurées et le biais des grandes capitales :

```mermaid
flowchart LR
    START(["Import 1–5 Photos\n(Standard ou Recherche Spécifique)"])

    START -- "Mode Standard" --> C1["Cycle 1 · Région / Ville\nRayon calibré : 6,5–35 km (urbain)\nou 25–140 km (rural)"]
    START -- "Recherche Spécifique\n(Région / Ville sélectionnée)" --> C2
    C1 -- "Validation analyste\n(ou Exclure & Refaire)" --> C2["Cycle 2 · Quartier / Secteur\nIntersection Venn 61×61 +\nRayon calibré : 0,8–4,5 km (urbain)\nou 2–12 km (rural)"]
    C2 -- "Validation analyste\n(ou Rollback Cycle)" --> C3["Cycle 3 · Rue & Point Exact\nChasseur PyTorch VPR/LightGlue +\nStreet Scout + Orthophoto\nRayon calibré : 15–600 m"]
    C3 --> FINAL(["Verdict Verrouillé\n+ Liens Street View / Panoramax / OSM\n+ Export JSON / Markdown"])
```

---

## Fondements Mathématiques & Moteurs Géométriques

Open-Raven ne se contente pas d'interroger un LLM : les hypothèses visuelles sont contraintes et vérifiées par **5 moteurs mathématiques déterministes**.

### 1. Intersection Spatiale Multi-Éléments (Cycle 2 — Venn & Sutherland–Hodgman)

Pour chaque indice visuel $k \in \{1, \dots, M\}$ détecté sur la photo (ou la pile de photos), l'agent délimite sa zone géographique plausible à l'intérieur du cercle de recherche courant $(\varphi_0, \lambda_0, R)$ par une union d'ellipses géodésiques orientées $(c_k, a_k, b_k, \theta_k)$.

En projection tangente locale ENU (*East–North–Up*) centrée sur l'ellipse $(\varphi_c, \lambda_c)$ :

$$\Delta x = R_\oplus \cos(\varphi_c)\,(\lambda - \lambda_c), \qquad \Delta y = R_\oplus\,(\varphi - \varphi_c)$$

Un point $p = (\Delta x, \Delta y)$ appartient à l'ellipse orientée d'angle $\theta_k$ (sens horaire depuis le Nord) et de demi-axes $(a_k, b_k)$ si et seulement si :

$$\left(\frac{\Delta x \cos\theta_k + \Delta y \sin\theta_k}{a_k}\right)^2 + \left(\frac{-\Delta x \sin\theta_k + \Delta y \cos\theta_k}{b_k}\right)^2 \le 1$$

Sur une grille d'échantillonnage dense $61 \times 61$ couvrant la zone du Cycle 1, la densité de recouvrement $D(p)$ compte le nombre d'indices distincts simultanément satisfaits :

$$D(p) = \sum_{k=1}^{M} \mathbf{1}\!\left[p \in \mathcal{E}_k\right], \qquad \mathcal{K}_{\max} = \arg\max_{p \in \mathcal{G}_{61\times 61}} D(p)$$

Les polygones d'empreintes sont découpés de façon exacte contre l'enveloppe de recherche via l'algorithme de **Sutherland–Hodgman**, puis restitués sur le globe 3D (*recouvrements partiels en vert, noyau d'intersection maximal en rouge*).

---

### 2. Vision Locale PyTorch Cycle 3 : VPR (GeM) + DISK/LightGlue + MAGSAC++

Au Cycle 3, le chasseur local (`local_vision_vpr.py` + `cycle3_street_hunter.py`) inspecte des dizaines de clichés de rue **sans consommer aucun quota IA** en deux étages :

#### Étage A — Descripteur Global VPR (*EigenPlaces* ou *ConvNeXt-Tiny + GeM*)

Chaque image $I$ produit une carte de caractéristiques $X \in \mathbb{R}^{C \times H \times W}$ agrégée par **Generalized Mean Pooling (GeM)** d'exposant $p = 3$ puis normalisée $L_2$ :

$$\mathbf{f}_{\text{GeM}}(X)_c = \left(\frac{1}{H W}\sum_{u=1}^{H}\sum_{v=1}^{W} \max(X_{c,u,v}, \varepsilon)^{p}\right)^{1/p}, \qquad \mathbf{v} = \frac{\mathbf{f}_{\text{GeM}}}{\|\mathbf{f}_{\text{GeM}}\|_2}$$

La similarité globale requête–candidat est mesurée par produit scalaire cosinus :

$$s_{\text{VPR}}(\mathbf{v}_q, \mathbf{v}_c) = \langle \mathbf{v}_q, \mathbf{v}_c \rangle \in [-1, 1], \qquad S_{\text{VPR}} = 100 \cdot \mathrm{clip}\!\left(\frac{s_{\text{VPR}} - 0.15}{0.72},\, 0,\, 1\right)$$

#### Étage B — Appariement Géométrique Épipolaire (*DISK + LightGlue + MAGSAC++*)

Les meilleures vues VPR subissent un appariement de points clés locaux filtrés par confiance LightGlue ($\ge 0.25$), puis une estimation géométrique robuste par **USAC-MAGSAC++** (*matrice fondamentale / homographie*). Afin d'éliminer les faux positifs dus à une grappe locale (ex. logo isolé), le nombre d'inliers $N_{\text{in}}$ est pondéré par la dispersion spatiale $\sigma_{\text{spread}}$ des correspondances dans l'image :

$$N_{\text{eff}} = N_{\text{in}} \cdot \alpha(\sigma_{\text{spread}}), \qquad \alpha(\sigma) = \begin{cases} 1.00 & \text{si } \sigma \ge 0.08 \\ 0.78 & \text{si } 0.04 \le \sigma < 0.08 \\ 0.55 & \text{si } \sigma < 0.04 \end{cases}$$

Le score composite final $S_{\text{total}} \in [0, 99]$ applique un **garde-fou anti-faux-verrous** strict :

$$S_{\text{total}} = \begin{cases} \mathrm{clip}_{[0,99]}\!\big(0.72\,S_{\text{geo}}(N_{\text{eff}}, r_{\text{in}}) + 0.28\,S_{\text{VPR}}\big) & \text{si } N_{\text{in}} \ge 28 \;\land\; \sigma_{\text{spread}} \ge 0.05 \;\land\; s_{\text{VPR}} \ge 0.32 \\[6pt] \mathrm{clip}_{[0,72]}\!\big(0.42\,S_{\text{geo}}(N_{\text{eff}}, r_{\text{in}}) + 0.58\,S_{\text{VPR}}\big) & \text{sinon (plafonné à } 72/100\text{)} \end{cases}$$

---

### 3. Triangulation d'Horizon 3D (Ray-Casting sur MNT AWS Terrarium)

Pour les scènes montagneuses ou rurales sans couverture Street-Level, Open-Raven télécharge les tuiles altimétriques ouvertes **AWS Terrarium PNG** (`0 €`, aucune clé) et décode chaque pixel $(R, G, B)$ en altitude réelle :

$$h(R, G, B) = \left(256\,R + G + \frac{B}{256}\right) - 32768 \quad [\text{m}]$$

Les coordonnées géographiques $(\varphi, \lambda)$ sont projetées sur la grille Web Mercator de zoom $z$ :

$$x_t = \frac{\lambda + 180^\circ}{360^\circ}\,2^z, \qquad y_t = \frac{1 - \dfrac{\ln\!\big(\tan\varphi + \sec\varphi\big)}{\pi}}{2}\,2^z$$

Pour un observateur à l'altitude $h_0$ regardant selon le cap $\psi_0$, 5 rayons d'azimuts $\psi \in \psi_0 + \{-30^\circ, -15^\circ, 0^\circ, +15^\circ, +30^\circ\}$ calculent l'angle d'élévation maximal de la ligne de crête en tenant compte de la courbure terrestre ($R_\oplus = 6\,371\,000\,\text{m}$) :

$$\alpha_{\max}(\psi) = \max_{d \in [d_{\min}, d_{\max}]} \arctan\!\left(\frac{h(\psi, d) - h_0 - \dfrac{d^2}{2 R_\oplus}}{d}\right)$$

Le vecteur de 5 angles classe automatiquement la signature d'horizon (`flat`, `central_peak`, `valley_u`, `ridge_wall`, `rising_left_to_right`, `rising_right_to_left`).

---

### 4. Appariement Vectoriel de Géométrie Routière OpenStreetMap

Les polylignes `way` extraites d'Overpass sont analysées géométriquement par azimut géodésique initial entre deux sommets consécutifs $(\varphi_1, \lambda_1) \to (\varphi_2, \lambda_2)$ :

$$\beta = \Big(\operatorname{atan2}\!\big(\sin\Delta\lambda\cos\varphi_2,\; \cos\varphi_1\sin\varphi_2 - \sin\varphi_1\cos\varphi_2\cos\Delta\lambda\big) + 360^\circ\Big) \bmod 360^\circ$$

La courbure en aval est mesurée par la déviation angulaire signée :

$$\Delta\beta = \Big((\beta_{\text{aval}} - \beta_{\text{amont}} + 540^\circ) \bmod 360^\circ\Big) - 180^\circ \in [-180^\circ, +180^\circ]$$

- $\Delta\beta > +11^\circ \implies$ virage à **droite** (`right`)
- $\Delta\beta < -11^\circ \implies$ virage à **gauche** (`left`)
- $|\Delta\beta| \le 11^\circ \implies$ **ligne droite** (`straight`)
- **Détection topologique de carrefours** : un nœud OSM $v$ est qualifié d'intersection si son degré de voies distinctes vérifie $\deg_{\text{ways}}(v) \ge 2$.

---

### 5. Contraintes Multi-Photos & Calibrage Géodésique

Lorsque l'analyste ajoute des photos complémentaires $I_2, \dots, I_k$, leurs indices (enseignes, façades, carrefours, EXIF éventuel) imposent une contrainte métrique géodésique Haversine $d_{\mathcal{H}}(p_1, p_j)$ autour du point cible $p_1$ :

$$d_{\mathcal{H}}(p_1, p_j) = 2 R_\oplus \arcsin\!\sqrt{\sin^2\!\left(\frac{\Delta\varphi}{2}\right) + \cos\varphi_1 \cos\varphi_j \sin^2\!\left(\frac{\Delta\lambda}{2}\right)}$$

- **`exact_spot`** : $d_{\mathcal{H}}(p_1, p_j) \le 30\,\text{m}$ *(même point GPS exact, requête Overpass `around:40` + appariement PyTorch multi-angles)*
- **`within_500m`** : $d_{\mathcal{H}}(p_1, p_j) \le 500\,\text{m}$ *(même quartier / rues adjacentes, triangulation Overpass `around:500`)*

---

## Passerelle IA Résiliente (Gemini + OpenRouter)

Pour exploiter pleinement le **Free Tier Google AI Studio (`0 €`)** sans souffrir des quotas RPM/RPD ni des pics `503 UNAVAILABLE` :

```mermaid
flowchart LR
    CALL["Appel Agent"] --> SPLIT{"Rôle ?"}
    SPLIT -- "fast\n(Forensics · Triage · Verdict)" --> LITE["gemini-3.5-flash-lite\n(~15 RPM · ~500 RPD)"]
    SPLIT -- "reasoning\n(Hypotheses · Venn · Verifier B)" --> H1["gemini-4-hydrogen\nRotation Horizontale\nClé #1 → #2 → ... → #N"]
    H1 -- "429 / 3×503\n(retry poli + cooldown court)" --> F38["gemini-3.8-flash\nClé #1 → #2 → ... → #N"]
    F38 -- "épuisé" --> F36["gemini-3.6-flash\nClé #1 → #2 → ... → #N"]
    F36 -- "si clé OpenRouter" --> OR["nvidia/nemotron-3.5-super-vl:free\n(OpenRouter Vision)"]
    OR -- "ultime filet" --> LITE2["gemini-3.5-flash-lite\n→ gemini-3.1-flash-lite"]
```

- **Smart Role Split** : l'extraction forensique initiale, le pré-tri sur planche-contact et le verdict final tournent sur `gemini-3.5-flash-lite`, réservant **100 % du quota `gemini-4-hydrogen`** au raisonnement géographique complexe.
- **Rotation Horizontale Multi-Projets** : chaque clé issue d'un projet Google Cloud distinct dispose de son propre quota (~5 RPM / ~20 RPD par modèle). Sur `429` par minute ou `503` après 1 retry poli (2–3 s), seule la clé courante passe en cooldown court (`45–55 s`) et la clé suivante du **même modèle fort** prend immédiatement le relais avec transfert automatique du contexte (*handoff*).
- **Mode Hybride OpenRouter** : en ajoutant une clé gratuite `openrouter.ai/keys`, tu peux soit utiliser `nvidia/nemotron-3.5-super-vl:free` en modèle principal (avec bascule automatique sur la chaîne horizontale Gemini et assainissement automatique des appels d'outils `thought_signature`), soit le garder en relais anti-saturation avant `flash-lite`.

---

## Stack 100 % Gratuite (`0 €`)

| Couche | Technologies & Sources | Clé API requise ? |
| :--- | :--- | :---: |
| **IA Multimodale** | Google Gemini API (`gemini-4-hydrogen`, `3.8-flash`, `3.6-flash`, `3.5-flash-lite`) + OpenRouter Vision optionnel | Oui (gratuite) |
| **Vision Locale (Cycle 3)** | PyTorch CPU · EigenPlaces / ConvNeXt-Tiny GeM · Kornia DISK + LightGlue · OpenCV MAGSAC++ | Non (100 % local) |
| **Globe 3D & Cartographie** | MapLibre GL JS v5 · OpenFreeMap Vector Dark · Esri World Imagery Satellite | Non |
| **OSINT & Encyclopédie** | DuckDuckGo (`ddgs`) · Wikipedia · Wikidata SPARQL (`wikibase:around`) | Non |
| **Géospatial & Relief 3D** | OpenStreetMap Overpass QL (validé) · Nominatim · Photon Komoot · AWS Terrarium DEM | Non |
| **Imagerie Street-Level** | Panoramax STAC · KartaView · Wikimedia Geosearch · *(Mapillary Graph v4 optionnel)* | Non *(Mapillary opt.)* |

---

## Installation & Démarrage Rapide

### Prérequis
- **Python 3.11+**
- **Node.js 20+** & `npm`
- Une ou plusieurs clés API gratuites **Google AI Studio** ([aistudio.google.com/apikey](https://aistudio.google.com/apikey)) — *idéalement dans des projets Google Cloud distincts pour multiplier le pool RPM/RPD* — et/ou une clé **OpenRouter** ([openrouter.ai/keys](https://openrouter.ai/keys)).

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

# Suite complète de tests unitaires & d'intégration (48 tests)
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
- Les clés renseignées dans *Paramètres IA* côté interface restent confinées au `localStorage` du navigateur, transitent uniquement en mémoire vive par session et **ne sont jamais écrites dans l'état ni dans les exports JSON/Markdown**.
- Les images externes sont servies via un proxy interne par identifiant validé par regex (aucun paramètre `?url=` arbitraire, protection anti-SSRF).

### Usage Responsable
Open-Raven est destiné à la **vérification journalistique (*fact-checking*)**, à la recherche académique en vision par ordinateur / géolocalisation, et aux défis **OSINT / CTF / GeoGuessr**. Il ne doit jamais être utilisé pour le harcèlement, le *doxxing*, la surveillance illicite d'individus privés ou toute activité illégale.

### Licence
Distribué sous licence **[MIT](LICENSE)**.
