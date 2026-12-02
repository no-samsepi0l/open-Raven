# Strategic Plan — Achieving Exact Street & Building Localization on Every Investigation

> **Objective:** Move from city- or district-scale estimates (~1 to 10 km) to **meter-accurate localization** (exact street, house number, visually confirmed facade) reproducibly and reliably.

---

## 1. Why an AI Alone Sometimes Fails to Narrow Below 1 km

The real-world test on `IMG_7142.jpeg` (*Via Michele Amari 45, Rome* estimated as *Via Tuscolana*, 1.29 km away) cleanly illustrates the **4 real bottlenecks of GEOINT**:
1. **Insufficient OCR resolution on full images:** secondary storefronts (here `IL RITROVO`, the adjacent shop, and the `45` plaque) are tiny on the full frame → a single global pass occasionally misses a critical character (`GYD` vs `GYM`, blurry text).
2. **Uneven coverage of free search engines:** DuckDuckGo indexes older small local shops (e.g., a 2021 Street View capture of a now-closed store) less deeply than Google Maps or specialized national business directories.
3. **Search-space noise:** probing city centroids or random coordinates without structural pre-filtering yields off-target street-level photos.
4. **360° panorama viewing angle:** on a narrow street, the center of a panorama faces straight down the road ahead of the car rather than the commercial facades at ±85°.

---

## 2. 5-Pillar Architecture to Maximize Success Rate

```mermaid
flowchart TD
    A["Target Image<br/>(raw EXIF + exif_transpose)"] --> B["Pillar 1: Forensics & Zoom OCR<br/>High-res crops on every text/storefront BBox"]
    B --> C["Pillar 2: Guided Interactive Funnel<br/>Country → City → District (human or auto confirmation)"]
    C --> D["Pillar 3: Multi-Source Structural Pre-Filtering<br/>Local directories + Overpass QL (house no., road geometry, POIs)"]
    D --> E["Pillar 4: Multi-Angle Street Scout & Embeddings<br/>Mapillary/Panoramax ±85° + local visual pre-ranking ($0)"]
    E --> F["Pillar 5: Strict Geometric Verification<br/>6-view contact sheet → HD winner comparison → Target Lock"]
    F -->|"< 80% & remaining budget"| D
```

---

### Pillar 1 — Multi-Scale Forensic Extraction (Zoom OCR on Crops)
- **Principle:** After `ForensicExtractorAgent`'s 1st pass (2048px image), automatically crop each `business_sign`, `road_sign`, `license_plate`, and `other` (house number) bounding box from the **full-resolution original image** with a +15% margin.
- **Payoff:** Sending these 3–5 enlarged crops in a single high-precision OCR pass reads tiny text (street names, phone numbers, secondary storefronts like `IL RITROVO` + the 3rd shop on the left, license plates) that was unreadable on the downscaled image.
- **Exact solar analysis (`pysolar` / `astral`):** when EXIF `DateTimeOriginal` + crisp shadows are present, compute the solar azimuth/elevation curve to immediately eliminate wrong street orientations (e.g., East-facing vs West-facing facade).

### Pillar 2 — Guided Progressive Funnel (City → District → Exact Street) *(implemented now)*
- **Step 1 (Macro — Country / City):** Identify country, region, city, and architectural typology (e.g., 1960s–70s *cortina* brick apartment blocks in Rome) at minimal budget cost.
- **Step 2 (Meso — District, 1–3 km radius):** The user chooses to continue inside the selected city/zone (with their preferred thinking level and time budget). Agents concentrate **100% of queries** solely inside that city (zero drift toward Milan or Naples).
- **Step 3 (Micro — Exact Street & House Number, 50–1500 m radius):** The user locks the neighborhood; the agent combines structural Overpass + directories + multi-angle Street Scout strictly within this tightened perimeter.

### Pillar 3 — OSM Structural Triangulation + Local Business Directories
- **Structural Overpass queries (beyond raw business names):**
  - Combine the **physical invariants** visible in the image inside the neighborhood bbox (~2 km²):
    - House number (`addr:housenumber=45`, or `43`/`45`/`47`);
    - Street heading (shadow-estimated azimuth ±25°);
    - Street width / class (`highway=residential|tertiary|unclassified`, one-way `oneway=yes`);
    - Co-occurrence of 2+ nearby elements (`shop=*` + `amenity=cafe|restaurant`, bus/tram stop, T-junction, slope).
  - This intersection collapses an entire district (200 streets) to **5–25 exact candidate points** in under 3 seconds ($0).
- **Smart OSINT search:**
  - Combine **adjacent storefront pairs** (e.g., `GYD sport` AND `Il Ritrovo` on the same street) and query country-specific directories (Italy: PagineGialle / Registro Imprese / TuttoCittà; France: PagesJaunes / Annuaire Entreprises `recherche-entreprises.api.gouv.fr` **free & keyless**; UK: free Companies House API; Germany: Gelbe Seiten).
  - **High-precision option (paid key or Grounding quota):** enabling the `Search Grounding` toggle (Google Search) at the Micro stage instantly resolves legacy businesses indexed on Google Maps/Street View.

### Pillar 4 — $0 Local Visual Search (Street VPR / Embeddings) *(Recommended Evolution)*
To genuinely "inspect every street in a neighborhood" without blowing through Gemini API quotas:
1. **Free collection:** Download Mapillary/Panoramax thumbnails along Overpass-filtered candidate streets (e.g., 100 to 300 images across 15 neighborhood streets).
2. **Local CPU/GPU pre-filtering (`$0` API cost):**
   - Encode the target image + the 200 thumbnails with a lightweight open-source place-recognition model (**DINOv2-small**, **OpenCLIP ViT-B/32**, or **MegaLoc / EigenPlaces** tailored for *Visual Place Recognition*).
   - Compute cosine similarity locally in < 2 seconds to extract the **Top 6 closest-matching facades** across the entire neighborhood.
3. **Final Gemini verification (only 1–2 calls):** Send this Top 6 contact sheet to `gemini-4-hydrogen` (or active model) to geometrically confirm the exact facade (windows, balconies, awnings, house number).
- **Result:** Inspect **30× to 50× more streets** in the district for **just 1 Gemini API call**.

### Pillar 5 — Multi-Key API Resilience & Context Continuity *(implemented now)*
- **Gemini API key pool:** automatic rotation Key #1 → Key #2 → Key #N on `HTTP 429` **while staying on the top reasoning model (`gemini-4-hydrogen`) first** before downgrading to `gemini-3.8-flash`.
- **Full context handoff:** every key or model switch transfers the complete accumulated state (`forensic_report`, previously executed queries, extracted OSM points, rejected candidates, locked zone, and remaining goal) while strictly honoring the user-configured **time budget**.

---

## 3. Benchmark of Leading Open-Source Tools & Incorporation into Open-Raven

| Open-Source Tool | Core Differentiating Method | Decision for Open-Raven |
| :--- | :--- | :--- |
| **GeoAgent (CVPR)** (`HVision-NKU/GeoAgent`) | Multi-agent tree search (LATS) + zoomed storefront re-reading + consistency checker rejecting false positives | **Incorporated**: full-resolution **Multi-Crop Zoom OCR** in `ForensicExtractorAgent` + **negative exclusion memory** (`excluded_locations`) across cycles |
| **Bellingcat OSM Search** (`bellingcat/osm-search`) | Combinatorial proximity search across 2–4 OSM features (e.g., shop + house number 45 + residential street within < 80 m) without hand-writing complex Overpass | **Incorporated**: deterministic `osm_proximity_search` tool compiling valid multi-set Overpass QL automatically |
| **Bellingcat Shadow Finder** | Solar geometry computing exact subsolar point / solar azimuth from timestamp to rule out invalid headings | **Incorporated**: pure-Python astronomical calculator (`backend/tools/solar_calc.py`) injected into the forensic report |
| **Wikidata Query Service (`wikibase:around`)** | Radius-based geospatial SPARQL search across millions of entities, stations, monuments, and businesses with `P625` coordinates | **Incorporated**: `wikidata_spatial_search` tool ($0, no API key) |
| **GeoCLIP / MegaLoc / Netryx** | Local GPU visual embeddings (1.5–4 GB PyTorch weights) comparing hundreds of Street View thumbnails | **Optional P2 (GPU sidecar)**: not required by default to keep the app lightweight, replaced at 0 MB footprint by **±85° cropping + 6-view contact sheet** |

---

## 4. Concrete Implementation Roadmap

| Priority | Capability | API Cost | Status |
| :---: | :--- | :---: | :--- |
| **P0** | Multi-key Gemini API pool + context handoff + per-cycle time budget | $0 | **Active** |
| **P0** | Interactive cycle-by-cycle workflow (**Pick duration → Cycle → Continue / Exclude & Retry / Lock**) | $0 | **Active** |
| **P0** | Full-resolution **Multi-Crop Zoom OCR** on sign/storefront BBoxes | $0 | **Active** |
| **P0** | **Bellingcat OSM Proximity** + **Wikidata SPARQL `around`** + **Solar Calculator** | $0 | **Active** |
| **P0** | ±85° panorama cropping + 6-view contact sheet | $0 | **Active** |
| **P2** | Local VPR pre-ranking (**GeoCLIP / MegaLoc** on local GPU) | $0 | Optional extension |
