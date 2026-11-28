# Plan Stratégique — Atteindre la Localisation Exacte (Rue & Bâtiment) à Chaque Enquête

> **Objectif :** Passer d'une estimation à l'échelle de la ville ou du quartier (~1 à 10 km) à une **localisation exacte au mètre près** (rue, numéro de voirie, façade validée visuellement), de manière reproductible et fiable.

---

## 1. Pourquoi une IA seule échoue parfois à descendre sous 1 km

L'analyse du test réel sur `IMG_7142.jpeg` (*Via Michele Amari 45, Rome* estimée à *Via Tuscolana*, à 1,29 km) illustre parfaitement les **4 verrous réels du GEOINT** :
1. **Résolution OCR insuffisante sur image complète :** les enseignes secondaires (ici `IL RITROVO`, le commerce suivant et la plaque `45`) sont petites sur l'image globale → une seule passe globale manque parfois une lettre critique (`GYD` vs `GYM`, texte flou).
2. **Couverture inégale des moteurs de recherche gratuits :** DuckDuckGo indexe moins profondément les anciens petits commerces locaux (ex. capture Street View de 2021 d'une boutique fermée depuis) que Google Maps / annuaires nationaux spécialisés.
3. **Bruit dans l'espace de recherche :** tester des centroïdes de villes ou des points aléatoires sans pré-filtrage structurel produit des photos street-level hors sujet.
4. **Angle de vue des panoramas 360° :** sur une rue étroite, le centre d'un panorama regarde la route devant la voiture, pas les façades commerciales situées à ±85°.

---

## 2. Architecture en 5 Piliers pour Maximiser le Taux de Succès

```mermaid
flowchart TD
    A["Image Cible<br/>(EXIF brut + exif_transpose)"] --> B["Pilier 1 : Forensique & Zoom OCR<br/>Crops haute résolution sur chaque BBox texte/enseigne"]
    B --> C["Pilier 2 : Entonnoir Interactif Guidé<br/>Pays → Ville → Quartier (validation humaine ou auto)"]
    C --> D["Pilier 3 : Pré-filtrage Structurel Multi-Sources<br/>Annuaires locaux + Overpass QL (n° voirie, géométrie rue, POIs)"]
    D --> E["Pilier 4 : Street Scout Multi-Angles & Embeddings<br/>Mapillary/Panoramax ±85° + pré-tri visuel local (0 €)"]
    E --> F["Pilier 5 : Vérification Géométrique Stricte<br/>Planche-contact 6 vues → Comparaison HD gagnant → Target Lock"]
    F -->|"< 80% & budget restant"| D
```

---

### Pilier 1 — Extraction Forensique Multi-Échelles (Zoom OCR sur Crops)
- **Principe :** Après la 1re passe de `ForensicExtractorAgent` (image 2048px), découper automatiquement dans l'**image originale pleine résolution** chaque bounding box de type `business_sign`, `road_sign`, `license_plate`, `other` (numéro de rue) avec une marge de +15 %.
- **Gain :** Envoyer ces 3–5 vignettes agrandies en 1 seul appel de relecture OCR haute précision permet de lire des textes minuscules (noms de rues, numéros de téléphone, enseignes secondaires comme `IL RITROVO` + 3e boutique à gauche, plaques d'immatriculation) invisibles sur l'image réduite.
- **Analyse solaire exacte (`pysolar` / `astral`) :** si EXIF `DateTimeOriginal` + ombres nettes sont présentes, calculer la courbe d'azimut/élévation solaire pour éliminer immédiatement les mauvaises orientations de rues (ex. façade exposée Est vs Ouest).

### Pilier 2 — Entonnoir Progressif Piloté (Ville → Quartier → Rue Exacte) *(implémenté dès maintenant)*
- **Étape 1 (Macro — Pays / Ville) :** Identifier pays, région, ville et typologie architecturale (ex. immeubles *cortina* des années 60–70 à Rome) en consommant un budget minimal.
- **Étape 2 (Méso — Quartier, rayon 1–3 km) :** L'utilisateur choisit de continuer dans la ville/zone retenue (avec son niveau de réflexion et temps imparti). Les agents concentrent **100 % des requêtes** uniquement dans cette ville (plus aucune dispersion sur Milan ou Naples).
- **Étape 3 (Micro — Rue & Numéro exact, rayon 50–1500 m) :** L'utilisateur verrouille le quartier ; l'agent combine Overpass structurel + annuaires + Street Scout multi-angles uniquement dans ce périmètre réduit.

### Pilier 3 — Triangulation Structurelle OSM + Annuaires Locaux
- **Requêtes Overpass structurelles (au-delà du simple nom de commerce) :**
  - Combiner les **invariants physiques** présents sur l'image dans la bbox du quartier (~2 km²) :
    - Numéro de voirie (`addr:housenumber=45`, ou `43`/`45`/`47`) ;
    - Orientation de rue (azimut estimé par ombres ±25°) ;
    - Largeur / classe de rue (`highway=residential|tertiary|unclassified`, sens unique `oneway=yes`) ;
    - Co-occurrence de 2+ éléments proches (`shop=*` + `amenity=cafe|restaurant`, arrêt de bus/tram, carrefour en T, pente).
  - Cette intersection réduit un quartier entier (200 rues) à **5–25 points candidats exacts** en moins de 3 secondes (0 €).
- **Recherche OSINT intelligente :**
  - Combiner les **paires d'enseignes adjacentes** (ex. `GYD sport` ET `Il Ritrovo` dans la même rue) et requêter les annuaires locaux par pays (Italie : PagineGialle / Registro Imprese / TuttoCittà ; France : PagesJaunes / Annuaire Entreprises `recherche-entreprises.api.gouv.fr` **gratuit et sans clé !** ; UK : Companies House API gratuit ; Allemagne : Gelbe Seiten).
  - **Option haute précision (clé payante ou quota Grounding) :** activer le toggle `Search Grounding` (Google Search) sur l'étape Micro résout instantanément les anciens commerces indexés sur Google Maps/Street View.

### Pilier 4 — Recherche Visuelle Locale à 0 € (VPR / Embeddings de Rue) *(Évolution recommandée)*
Pour réellement "inspecter toutes les rues d'un quartier" sans exploser les quotas API Gemini :
1. **Collecte gratuite :** Télécharger les miniatures Mapillary/Panoramax le long des rues candidates filtrées par Overpass (par ex. 100 à 300 images pour 15 rues du quartier).
2. **Pré-filtrage local sur CPU/GPU (`0 €` d'API) :**
   - Encoder l'image cible + les 200 miniatures avec un modèle open-source léger de reconnaissance de lieux (**DINOv2-small**, **OpenCLIP ViT-B/32**, ou **MegaLoc / EigenPlaces** dédiés au *Visual Place Recognition*).
   - Calculer la similarité cosinus en < 2 secondes localement pour extraire le **Top 6 des façades les plus ressemblantes** sur tout le quartier !
3. **Vérification finale Gemini (1 à 2 appels seulement) :** Envoyer ce Top 6 en planche-contact à `gemini-4-hydrogen` (ou modèle actif) pour confirmer géométriquement la façade exacte (fenêtres, balcons, stores, numéro).
- **Résultat :** On inspecte **30× à 50× plus de rues** dans le quartier pour **1 seul appel API Gemini** !

### Pilier 5 — Résilience Multi-Clés API & Continuité de Contexte *(implémenté dès maintenant)*
- **Pool de clés API Gemini :** rotation automatique Clé #1 → Clé #2 → Clé #N sur `HTTP 429` **en restant d'abord sur le meilleur modèle (`gemini-4-hydrogen`)** avant de descendre vers `gemini-3.8-flash`.
- **Handoff complet de contexte :** chaque bascule de clé ou de modèle transfère intégralement l'état accumulé (`forensic_report`, requêtes déjà jouées, points OSM extraits, candidats rejetés, zone verrouillée et objectif restant) + respect strict du **budget temps imparti** configuré par l'utilisateur.

---

## 3. Benchmark des Meilleurs Outils Open-Source & Incorporation dans Open-Raven

| Outil Open-Source | Méthode clé qui fait sa force | Décision pour Open-Raven |
| :--- | :--- | :--- |
| **GeoAgent (CVPR)** (`HVision-NKU/GeoAgent`) | Recherche arborescente multi-agents (LATS) + relecture zoomée des enseignes + agent de cohérence rejetant les faux positifs | **Incorporé** : **Zoom OCR Multi-Crops** pleine résolution dans `ForensicExtractorAgent` + **mémoire d'exclusion négative** (`excluded_locations`) entre cycles |
| **Bellingcat OSM Search** (`bellingcat/osm-search`) | Recherche combinatoire de proximité entre 2 à 4 éléments OSM (ex. commerce + numéro 45 + rue résidentielle à < 80 m) sans écrire d'Overpass complexe | **Incorporé** : outil déterministe `osm_proximity_search` compilant automatiquement du Overpass QL multi-ensembles valide |
| **Bellingcat Shadow Finder** | Géométrie solaire calculant le point subsolaire / azimut exact du soleil à partir de l'horodatage pour éliminer les mauvaises orientations | **Incorporé** : calculateur astronomique pur Python (`backend/tools/solar_calc.py`) injecté dans le rapport forensique |
| **Wikidata Query Service (`wikibase:around`)** | Recherche SPARQL géospatiale par rayon sur des millions d'entités, gares, monuments et entreprises avec coordonnées `P625` | **Incorporé** : outil `wikidata_spatial_search` (0 €, sans clé) |
| **GeoCLIP / MegaLoc / Netryx** | Embeddings visuels locaux sur GPU (1,5 à 4 Go de poids PyTorch) comparant des centaines de miniatures Street View | **Optionnel P2 (sidecar GPU)** : non imposé par défaut pour garder l'application légère, mais remplacé à 0 Mo par le **découpage ±85° + planche-contact 6 vues** |

---

## 4. Feuille de Route Concrète d'Implémentation

| Priorité | Capacité | Coût API | Statut |
| :---: | :--- | :---: | :--- |
| **P0** | Multi-clés API Gemini + handoff contexte + budget temps par cycle | 0 € | **Actif** |
| **P0** | Workflow interactif cycle par cycle (**Choix durée → Cycle → Continuer / Exclure & Refaire / Verrouiller**) | 0 € | **Actif** |
| **P0** | **Zoom OCR Multi-Crops** pleine résolution sur BBoxes d'enseignes/panneaux | 0 € | **Actif** |
| **P0** | **Bellingcat OSM Proximity** + **Wikidata SPARQL `around`** + **Calculateur Solaire** | 0 € | **Actif** |
| **P0** | Découpage panoramas ±85° + Planche-contact 6 vues | 0 € | **Actif** |
| **P2** | Pré-tri local VPR (**GeoCLIP / MegaLoc** sur GPU local) | 0 € | Extension optionnelle |
