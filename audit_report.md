# Audit du pipeline : articles scientifiques → papers_dataset.csv

## 1. Protocole
- Échantillon : `python papers_pipeline.py --root papers --audit-sample 5` → `audit_sample.csv` (stratifié par éditeur, graine fixe).
- Pour chaque (article, champ), comparaison avec le PDF original, verdict : `ok` / `wrong` / `missed` / `absent`.
  - `missed` = le champ existe dans le PDF mais n'a pas été détecté (échec du pipeline).
  - `absent` = le champ n'existe pas dans le papier (vide = correct ; rempli = faux positif).
- Précision : `python papers_pipeline.py --audit-score audit_sample.csv`.
- Exigence du TP : ≥ 5 articles, ≥ 3 éditeurs. **À compléter : liste des articles audités.**

## 2. Résultats
**À compléter** : coller le tableau « Précision (%) par éditeur x champ » et le tableau « Taux d'extraction (%) » (`--build`).
Observé à ce stade (corpus de 2 articles IEEE Access, tous champs détectés) : aucune comparaison inter-éditeurs possible tant que le corpus ne contient qu'un éditeur.

## 3. Un faux positif ou une extraction manquée (regex)
**DOI coupé par l'extraction.** Sur l'article zero-day, PyPDF2 produit `10.1 109/ACCESS.2024.3455410` (espace dans le préfixe).
- Regex naïve `10\.\d{4,9}/\S+` : **0 DOI** trouvé sur la page 1 (extraction manquée).
- Regex tolérante (espace autorisé dans le préfixe, puis normalisation) : 1 DOI, `10.1109/ACCESS.2024.3455410`.

**Faux positifs évités.** Le même document contient 54 DOI, dont 53 dans la liste de références. Chercher dans tout le texte reviendrait à prendre le DOI d'un autre article. Règle retenue : DOI de la page 1, de préférence précédé de « Digital Object Identifier » ; un DOI trouvé seulement plus loin est ignoré et noté.

## 4. Un champ manquant
- `journal` et `publisher` ne sont **pas écrits dans le texte de la page 1** des articles IEEE Access : le bandeau « IEEE Access » est une image. Ils sont déduits du DOI (`10.1109` → IEEE ; suffixe `ACCESS` → IEEE Access) et la colonne `*_source` garde la méthode.
- **À compléter avec un champ réellement manquant de ton corpus** (voir `missing_fields` et `extraction_notes` dans le CSV), en précisant s'il est absent du papier ou non détecté.

## 5. Une limite de l'extraction de texte PDF
- **Tableaux en image.** Sur l'article FL-IDS (35 pages), les pages 8, 15, 18, 22 et 26 ne livrent qu'environ 180 caractères chacune : seule la légende (« TABLE 1. … ») est extraite, le contenu du tableau est perdu. Les tableaux 1, 4, 5, 6, 7 sont pivotés ; PyPDF2 ne les lit pas, et l'OCR est hors périmètre. Le pipeline ne les compte pas comme pages vides ; il les signale dans `extraction_notes` (« little text on pages [...] »).
- **Sauts de ligne et espaces perdus (PyPDF2).** Sur un chapitre Springer à texte justifié, PyPDF2 3.0.1 colle des mots (`presentan` pour « present an ») et laisse des césures non recollées (`val-ues`) ; `pypdf`, son successeur, les extrait correctement. Le pipeline compare un score de « mots collés » sur les 3 premières pages (wordninja) et bascule sur pypdf seulement si l'écart est net (score 43 → 16 sur ce PDF) ; sur les articles IEEE il ne bascule pas. La colonne `text_engine` du CSV garde le moteur utilisé.
- **Page de couverture éditeur (Taylor & Francis).** Le PDF commence par une page de couverture (« Full Terms & Conditions… », « To cite this article ») : sur la page 1, ni abstract, ni mots-clés, ni affiliations. Le pipeline reconnaît cette couverture, lit le titre, les auteurs, l'abstract et les mots-clés sur la page 2, et garde la couverture pour le DOI, l'année (« Published online ») et la revue (citation « …, Transportation Letters, DOI: »). Le titre du dictionnaire PDF est tronqué à 100 caractères (`…imbalanced hete`) : il est remplacé par le titre complet de la page.
- **Symbole du correspondant (Springer).** L'enveloppe après le nom de l'auteur sort en `(&)` ; sans cue « Corresponding author », l'auteur correspondant est déduit de ce symbole et son email de la partie de l'email qui contient son nom.
- **Exposants séparés des noms.** `LIP YEE POR` et son exposant `1,` arrivent sur des lignes différentes : le lien auteur → affiliation demande une reconstruction par règles.
- **Deux colonnes.** Le corps du texte suit l'ordre des colonnes, à vérifier si l'abstract passe sur une page à deux colonnes.

## 6. Hétérogénéité entre éditeurs (section 5 du TP)
**À compléter** quand le corpus contient plusieurs éditeurs. Questions à traiter avec les chiffres du CSV :
1. Email du correspondant : même regex pour IEEE (« Corresponding authors: Nom (email) ») et Elsevier (« E-mail address: email (Nom) ») ?
2. Détection de l'abstract : « Abstract » / « ABSTRACT » / « Summary » / sans titre ; marqueurs de fin utilisés.
3. Plusieurs auteurs et affiliations : lien conservé via `author_affiliation_map` (IEEE : exposants chiffrés ; autres mises en page non gérées).
4. DOI manquant, coupé ou dans les références : voir section 3.
5. Plusieurs auteurs correspondants : valeurs séparées par `;` et note « several corresponding authors (n) ».
6. Année : priorité date de publication > en ligne > version courante > ©, jamais received/accepted.

## 7. Règles ou NLP ?
- Règles : DOI, emails, années, titres de section (formats fixes, testables).
- spaCy (NER) : utile pour institutions et pays, mais se trompe sur les noms en MAJUSCULES avec exposants (rappel 0 % et 50 % sur le bloc auteurs brut) et classe « Universiti Malaya » comme lieu.
- Conclusion : pipeline hybride (règles + NER + validation et traçabilité).

## 8. Pipeline hybride : règles + GROBID + mise en page
- **Briques** : règles (regex + heuristiques par éditeur), GROBID (modèle appris, serveur Docker), titre par taille de police (PyMuPDF), OCR Tesseract pour les pages scannées, spaCy pour les organisations et pays. Chaque brique est facultative.
- **Fusion champ par champ** (`FUSION_POLICY` dans `grobid_client.py`) : règles prioritaires pour DOI, année, titre, abstract, mots-clés ; GROBID prioritaire pour auteurs et affiliations ; l'autre source sert de repli quand la source préférée est vide. Un auteur manquant d'un côté n'est jamais perdu (on garde la liste la plus complète). La colonne `fusion_sources` garde la source de chaque champ.
- **Mesure** : `python papers_pipeline.py --root papers --build` affiche, par éditeur, l'**accord** règles/GROBID (1 = identique). L'accord n'est pas la précision : les cas de désaccord sont ceux à vérifier à la main dans l'audit, et la précision de chaque source se mesure avec `--audit-sample` puis `--audit-score`.
- **À compléter avec tes chiffres** : tableau d'accord par éditeur, 2 ou 3 exemples de désaccord expliqués (qui avait raison, pourquoi), et la politique de fusion retenue après mesure.