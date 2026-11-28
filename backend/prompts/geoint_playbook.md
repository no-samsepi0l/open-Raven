# Playbook Forensique OSINT / GEOINT — Open-Raven

Ce référentiel structure l'extraction visuelle systématique d'une image afin de réduire la zone de recherche de l'échelle planétaire jusqu'à la rue et au bâtiment exacts. **Règle d'or : ne jamais deviner un lieu sans corréler plusieurs indices indépendants.**

---

## 1. Plaques d'immatriculation
- **Union Européenne :** Bande bleue gauche (`Euroband`) + code pays (`F`, `D`, `I`, `E`, `B`, `NL`, `PL`, `CZ`, `PT`, `A`, `CH` sans bande bleue, etc.).
  - **France :** Bande bleue gauche + bande bleue droite (logo région + n° département), format `AA-123-AA`, fond blanc.
  - **Italie :** Bande bleue gauche + bande bleue droite (plus courte à l'avant), format `AA 123 AA`.
  - **Royaume-Uni :** Blanc à l'avant, **jaune** à l'arrière, police Charles Wright.
  - **Pays-Bas & Luxembourg :** Fond **jaune** avant et arrière.
  - **Belgique :** Fond blanc, caractères **rouge bordeaux** (`1-ABC-123`).
  - **Suisse :** Compacte à l'avant, drapeau suisse + écusson cantonal (ex. `GE`, `VD`, `ZH`) sans Euroband.
  - **Norvège / Suède / Danemark :** Formats courts ; plaques vertes commerciales en Norvège ; bordure rouge au Danemark (utilitaires jaune/blanc).
- **Amérique du Nord :** Format court (30×15 cm), absence fréquente de plaque avant dans certains États/provinces (ex. Québec, Floride, Pennsylvanie, Alberta), couleurs/designs distincts par État.
- **Japon :** Format court quasi carré ; fond blanc/lettres vertes (particuliers), **fond jaune/lettres noires** (Kei cars), fond vert/lettres blanches (commerciaux).
- **Corée du Sud :** Plaques longues blanches (ou anciennes vertes), caractères Hangul au centre.
- **Australie / Nouvelle-Zélande :** Formats courts variés par État ; Nouvelle-Zélande fond blanc simple `ABC123`.

---

## 2. Signalisation routière & Typographie
- **Convention de Vienne (Europe, majeure partie Asie/Afrique) :** Triangles à bordure rouge pour danger, disques bleus pour obligation, disques bordure rouge pour interdiction.
  - **Passages piétons :** Nombre de rayures + silhouette (ex. 5 rayures Espagne/France, 8 rayures Allemagne/Suisse, fond bleu/jaune en Suède/Pologne, ceinture/chapeau selon pays).
  - **Panneaux de direction :**
    - France : Autoroutes bleu, grandes directions vert, locales blanc, cartouches `A` rouge, `N` rouge, `D` jaune, `C` blanc ; police *Caractères*.
    - Allemagne : Autoroutes bleu, fédérales (`B`) jaune avec texte noir ; police *DIN 1451*.
    - Suisse : Autoroutes **vert**, routes principales **bleu**, locales blanc.
    - Italie : Autoroutes **vert**, routes locales bleu/blanc ; police *Alfabeto Normale*.
    - Espagne : Autoroutes bleu (`AP`/`A`), nationales rouge, police *Carretera Convencional*.
    - Royaume-Uni : Autoroutes bleu, routes primaires vert (texte blanc/jaune), police *Transport*.
- **MUTCD (USA, Canada, Australie, Nouvelle-Zélande, Amérique latine) :** Losanges **jaunes** pour les dangers ; panneaux d'intersection verts/bleus ; limitation en `MPH` (USA/UK) vs `km/h` (Canada, Australie, reste du monde) ; `STOP` vs `ARRÊT` (Québec) vs `ALTO` (Mexique/Amérique centrale) vs `PARE` (Amérique du Sud).
- **Japon :** Triangle inversé rouge `止まれ` (STOP), panneaux de direction bleus avec romaji + kanji, miroirs convexes ronds oranges aux carrefours étroits.

---

## 3. Bollards, Bornes & Glissières
- **France :** Potelet blanc cylindrique/trapézoïdal avec **anneau réflecteur rouge** unique en partie haute (ou gris pour virages).
- **Allemagne :** Potelet blanc avec bandeau noir incliné en haut + **réflecteur blanc rectangulaire** (droite) / deux ronds blancs (gauche).
- **Autriche :** Bandeau noir incliné avec **réflecteur rouge rectangulaire** (droite) / blanc (gauche).
- **Suisse :** Bandeau noir avec réflecteur blanc rectangulaire et capuchon arrondi.
- **Italie :** Potelet blanc à tête noire inclinée avec réflecteur rouge (droite) / blanc (gauche) en forme de trapèze.
- **Espagne :** Potelet blanc fin avec bande noire oblique et réflecteur jaune/blanc.
- **Pologne / Tchéquie / Slovaquie :** Bande rouge horizontale (Pologne : 1 bande rouge + réflecteur rouge ; Tchéquie : 2 bandes orange sur certains tronçons).
- **Australie / Nouvelle-Zélande :** Poteaux blancs fins avec réflecteur rouge (gauche) / blanc (droite) ; NZ bande rouge enveloppante.

---

## 4. Poteaux électriques, Mobilier urbain & Réseaux
- **Poteaux béton à alvéoles (trous) :** Très caractéristiques de la **France** (section carrée/trapézoïdale), **Pologne** (trous circulaires/ovales en échelle), **Roumanie** (base peinte en blanc, trous), **Hongrie**, **Italie** (poteaux cylindriques lisses ou béton fin).
- **Bandes de signalisation diagonales jaunes et noires :** Japon (bandes verticales/obliques basses), Taïwan (bandes diagonales jusqu'au sol), Corée du Sud (bandes jaunes/noires hautes).
- **Poteaux bois cylindriques + transformateurs cylindriques gris suspendus :** Amérique du Nord (USA/Canada).
- **Plaques de rues :**
  - Paris / France : Émaillées **bleu marine bordure verte/blanche** avec arrondissement (`11e ARR.`).
  - Londres : Blanc bordure noire + nom du Borough en rouge/noir.
  - Belgique : Bleu avec mention bilingue FR/NL (Bruxelles) ou code postal.
  - Japon : Plaques verticales métalliques indiquant quartier (`chōme-ban-gō`).
- **Bouches d'incendie, boîtes aux lettres, poubelles, abribus (JCDecaux, ClearChannel), caténaires de tramway.**

---

## 5. Marquages au sol & Sens de circulation
- **Conduite à gauche :** Royaume-Uni, Irlande, Japon, Australie, Nouvelle-Zélande, Afrique du Sud, Thaïlande, Inde, Indonésie, Malaisie, Singapour, Hong Kong, Chypre, Malte, Kenya, etc. (observer le côté des panneaux, l'orientation des véhicules garés, les lignes stop).
- **Lignes jaunes centrales :** Amérique du Nord (double jaune continue), Amérique latine, Corée du Sud, Japon (ligne orange continue = interdiction de dépasser), Norvège (ligne centrale jaune), Afrique du Sud (bordure jaune extérieure).
- **Lignes blanches intégrales :** Majeure partie de l'Europe continentale.
- **Pistes cyclables teintées en rouge/brique :** Pays-Bas, Belgique (Flandre), Danemark (bandes bleues aux intersections).
- **Zig-zags blancs aux passages piétons :** Royaume-Uni, Australie, Singapour, Hong Kong.

---

## 6. Architecture, Matériaux & Urbanisme
- **Toitures :** Ardoise sombre (Nord/Ouest France, Belgique, Pays de Galles, Ardennes), tuiles canal terre cuite (Sud Europe / Méditerranée), tuiles plates vernissées (Bourgogne, Europe centrale), tôle ondulée peinte (Nordiques, Océanie, zones tropicales), toits en croupe sombres vernis (Japon).
- **Façades :** Haussmannien pierre de taille + balcons filants au 2e et 5e étage (Paris/grandes villes FR), brique rouge + joints clairs (Nord FR, Belgique, Pays-Bas, UK), façades pastel + volets persiennes (Italie, Provence, Espagne), colombages (Alsace, Allemagne, Normandie), bardage bois peint rouge/ocre/blanc (Scandinavie, Amérique du Nord).
- **Fenêtres :** À guillotine (UK, Irlande, USA), oscillo-battantes ouvrant vers l'intérieur + volets roulants intégrés (Allemagne, Europe centrale), volets battants bois/PVC (France, Italie, Espagne).

---

## 7. Végétation, Sols & Topographie
- **Biomes & flore :** Conifères/bouleaux (boréal/nordique), chênes/hêtres/platanes d'alignement (Europe tempérée, Sud France), oliviers/cyprès/pins parasols/lauriers-roses (Méditerranée), eucalyptus (Australie, Portugal, Californie), palmiers Washingtonia/Phoenix (Californie, Côte d'Azur, Espagne, Floride, Moyen-Orient), bambous/cèdres japonais (Asie de l'Est).
- **Couleur des sols :** Latérite rouge-orangé (Brésil, Australie intérieure, Afrique subsaharienne, Sud-Est asiatique), calcaire blanc/beige (bassin méditerranéen), basalte noir (Islande, Açores, Canaries, Hawaï, Japon volcanique).

---

## 8. Analyse Solaire, Ombres & Azimut
- **Estimation de l'hémisphère :** Hors tropiques, à midi solaire, le soleil est au **Sud** dans l'hémisphère Nord (ombres pointant vers le Nord) et au **Nord** dans l'hémisphère Sud (ombres pointant vers le Sud).
- **Estimation de l'azimut caméra (`estimated_camera_heading_deg`) :** Combiner l'orientation des ombres portées, la hauteur du soleil (ombres longues = matin/fin d'après-midi ou haute latitude ; ombres courtes = midi/basse latitude), et l'orientation des façades ou d'éventuelles indications EXIF (`datetime_original`, `GPSImgDirection`).

---

## 9. Langues, Scripts, Diacritiques & Indices Commerciaux
- **Scripts distinctifs :** Cyrillique (distinguer `І/Ї/Є` ukrainien, `Ђ/Љ/Њ` serbe, `Ъ` bulgare, `Й/Ы/Э` russe), Grec, Hangul (coréen : cercles/barres géométriques), Hiragana/Katakana + Kanji (japonais), Chinois simplifié vs traditionnel (Taïwan/HK), Thaï, Arabe, Hébreu, Devanagari.
- **Diacritiques latins diagnostiques :**
  - Polonais (`ł, ź, ż, ą, ę, ć, ś, ń`), Tchèque/Slovaque (`ř, ě, č, š, ž, ů`), Roumain (`ă, â, î, ș, ț`), Turc (`ğ, ş, ı, İ`), Hongrois (`ő, ű`), Allemand (`ß, ä, ö, ü`), Nordiques (`å, ø, æ` DK/NO vs `å, ä, ö` SE/FI), Espagnol (`ñ, ¿, ¡`), Portugais (`ã, õ, ç`), Français (`é, è, ê, ç, œ`), Croate/Slovène (`č, ć, đ, š, ž`).
- **OCR haute valeur :** Noms de commerces, numéros de téléphone (indicatifs régionaux, longueur, groupement par 2 en France `01 42 ...`), noms de rues, sites web (TLD `.fr`, `.de`, `.co.uk`, `.jp`, `.es`, `.it`, `.pl`, `.nl`, `.ch`), numéros de lignes de bus/tramway, noms de banques/supermarchés/pharmacies locales.
