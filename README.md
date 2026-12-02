# PaperExtract — extraction d’informations depuis des articles scientifiques

PaperExtract transforme un dossier d’articles scientifiques au format PDF en un dataset CSV ou Excel. Le projet contient aussi une application web locale permettant de déposer des PDF, de consulter les fiches extraites et de télécharger les résultats.

Le traitement principal repose sur l’extraction de texte, des règles adaptées à plusieurs mises en page scientifiques et, si elles sont disponibles, des briques complémentaires comme PyMuPDF, Tesseract, spaCy et OpenAlex.

> **GROBID et Docker ne sont pas nécessaires** pour utiliser le pipeline décrit dans ce guide.

## Sommaire

1. [Fonctionnalités](#fonctionnalités)
2. [Organisation du projet](#organisation-du-projet)
3. [Prérequis](#prérequis)
4. [Installation sous Windows et VS Code](#installation-sous-windows-et-vs-code)
5. [Installer les outils complémentaires](#installer-les-outils-complémentaires)
6. [Placer les articles PDF](#placer-les-articles-pdf)
7. [Utiliser le pipeline en ligne de commande](#utiliser-le-pipeline-en-ligne-de-commande)
8. [Collecter automatiquement 100 articles](#collecter-automatiquement-100-articles)
9. [Utiliser l’application web](#utiliser-lapplication-web)
10. [Comprendre les colonnes du dataset](#comprendre-les-colonnes-du-dataset)
11. [Contrôler la qualité et mesurer la précision](#contrôler-la-qualité-et-mesurer-la-précision)
12. [Limites et interprétation des résultats](#limites-et-interprétation-des-résultats)
13. [Dépannage](#dépannage)

## Fonctionnalités

- Parcourt récursivement un dossier et repère les fichiers PDF.
- Extrait le texte page par page et conserve les numéros de page.
- Cherche les principales métadonnées : titre, revue, éditeur, auteurs, affiliations, auteur correspondant, adresse e-mail, résumé, année, DOI et mots-clés.
- Utilise des règles de mise en page et des motifs textuels pour tenir compte de formats d’éditeurs différents.
- Tente une reconnaissance OCR des pages sans texte lorsque Tesseract est installé.
- Complète certains champs encore vides avec le manifeste local, OpenAlex et Crossref lorsque leurs métadonnées concordent avec l’article.
- Enregistre la source de plusieurs champs afin de distinguer une extraction du PDF d’un complément externe.
- Produit un rapport de qualité, un CSV et, si demandé, un classeur Excel.
- Fournit une application web locale pour déposer des documents, consulter les articles enregistrés et exporter le dataset.
- Permet de produire un échantillon d’audit manuel pour estimer la précision des extractions.

## Comment fonctionne le pipeline

Le traitement suit cette chaîne :

~~~mermaid
flowchart LR
    A[PDF] --> B[Extraction du texte]
    B --> C[Nettoyage et repérage des sections]
    C --> D[Regex et règles de mise en page]
    A --> E[OCR facultatif]
    E --> C
    D --> F[Complément par manifeste, OpenAlex ou Crossref]
    G[Manifeste et DOI] --> F
    F --> H[Contrôles de qualité]
    H --> I[CSV et Excel]
~~~

1. **Inventaire** — le pipeline parcourt les sous-dossiers, compte les pages, identifie les fichiers illisibles et retire du traitement les copies PDF strictement identiques.
2. **Extraction du texte** — PyPDF2 lit chaque page et les métadonnées internes du fichier PDF. En mode automatique, le pipeline peut réextraire le texte avec pypdf lorsque l’espacement ou les sauts de ligne sont fortement dégradés.
3. **Nettoyage** — les ligatures courantes sont remplacées, les césures de fin de ligne sont réparées et les espaces inutiles sont normalisés en conservant les lignes, qui aident à repérer les blocs du document.
4. **Repérage bibliographique** — les expressions régulières cherchent notamment les DOI, les années, les e-mails, les titres de sections et les rubriques de mots-clés. Le DOI est recherché en priorité sur la première page avec son contexte, afin d’éviter de prendre un DOI de la bibliographie pour celui de l’article. Les années sont cherchées dans les indices de publication plutôt que dans les dates des références.
5. **Titre, auteurs et affiliations** — les règles utilisent des indices visuels et textuels : ordre des blocs, exposants d’affiliation, marqueurs d’auteurs et bandeaux d’éditeur. Des cas particuliers sont prévus pour plusieurs mises en page, notamment IEEE, MDPI, Springer, Nature et Elsevier. PyMuPDF peut compléter le titre en utilisant la taille et la position du texte sur la page.
6. **Résumé, mots-clés et correspondance** — le pipeline recherche les titres de section tels que Abstract, Summary, Keywords et Index Terms, puis utilise les sections suivantes ou Introduction comme limites. Il attribue une adresse e-mail à un auteur correspondant quand le PDF le désigne ou quand une seule correspondance avec son nom est possible.
7. **OCR et NLP facultatifs** — Tesseract lit les pages sans texte parmi les six premières pages. spaCy peut aider à repérer organisations et lieux dans les affiliations ; des règles simples restent disponibles si son modèle n’est pas installé.
8. **Complément bibliographique** — pour les champs vides, le pipeline consulte d’abord la correspondance exacte du PDF dans le manifeste de collecte, puis OpenAlex via l’identifiant ou le DOI. Si le DOI manque, il interroge aussi Crossref par titre, année et premier auteur, et n’accepte qu’une correspondance très proche. Il conserve la provenance de chaque valeur ajoutée. Un résumé OpenAlex peut être reconstitué à partir de son index de mots ; les descripteurs OpenAlex sont des mots-clés automatiques et non nécessairement ceux des auteurs.
9. **Dataset et contrôles** — les résultats sont assemblés en lignes, puis le programme calcule les champs encore manquants, les taux de présence, les doublons de DOI et les vérifications de format avant l’export.

## Organisation du projet

~~~text
DEVOIR/
├── app.py                         # application web Flask locale
├── papers_pipeline.py             # extraction PDF, règles, rapport et exports
├── enrichers.py                   # OCR, lecture de mise en page, Excel et aides NLP
├── openalex_fallback.py           # complément bibliographique OpenAlex/Crossref
├── collect_papers.py              # recherche et téléchargement d’articles en accès ouvert
├── requirements.txt               # dépendances Python
├── papers/                        # corpus PDF utilisé par le pipeline
├── uploads/                       # PDF déposés dans l’application web
├── data/
│   ├── collection_manifest.csv    # références des PDF collectés
│   ├── openalex_metadata_cache.json # cache local OpenAlex et Crossref
│   ├── papers_dataset_100.csv    # export du corpus de 100 articles
│   ├── papers_dataset_100.xlsx   # export Excel correspondant
│   ├── papers_web.csv            # base interne de l’application web
│   ├── papers_dataset.csv        # export de l’application web
│   └── papers_dataset.xlsx       # export Excel de l’application web
└── audit_sample.csv               # échantillon d’audit manuel, s’il est généré
~~~

Les fichiers de sortie ne sont créés que lorsque la commande ou l’application qui les produit est lancée. Certains fichiers de données peuvent donc ne pas être présents sur une nouvelle installation.

## Prérequis

- Windows 10 ou 11, ou un environnement Python compatible.
- Python **3.10 ou plus récent** ; Python 3.11 est conseillé pour installer les dépendances du projet.
- Une connexion Internet est utile pour la collecte OpenAlex et le complément de métadonnées. L’extraction des PDF reste utilisable sans connexion.
- VS Code est conseillé pour ouvrir le projet, mais il n’est pas indispensable.
- Tesseract OCR et le modèle spaCy sont facultatifs. Ils ajoutent des fonctions, mais ne sont pas requis pour le traitement de base.

## Installation sous Windows et VS Code

Ouvre le dossier du projet dans VS Code, puis ouvre un terminal PowerShell dans ce dossier. Les commandes ci-dessous supposent que le terminal se trouve à la racine de DEVOIR.

Si Python n’est pas installé, télécharge un installateur depuis la page officielle [Python pour Windows](https://www.python.org/downloads/windows/). Installe Python 3.11 ou une version compatible avec les bibliothèques utilisées par le projet.

### 1. Créer l’environnement Python

Si Python 3.11 est installé :

~~~powershell
py -3.11 -m venv .venv
~~~

Si Python 3.11 n’est pas installé, remplace 3.11 par le numéro d’une version compatible déjà présente, par exemple 3.10 :

~~~powershell
py -3 -m venv .venv
~~~

La commande de création ne se lance qu’une fois. Pour les utilisations suivantes, réactive l’environnement :

~~~powershell
.\.venv\Scripts\Activate.ps1
~~~

Si PowerShell bloque l’activation du script, autorise-la uniquement dans le terminal courant, puis réessaie :

~~~powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
~~~

### 2. Installer les dépendances du projet

~~~powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
~~~

Le fichier requirements.txt installe les bibliothèques Python nécessaires au pipeline, à l’application web et aux fonctions complémentaires. L’exécutable Tesseract et le modèle spaCy ne sont pas installés par pip.

### 3. Sélectionner le bon interpréteur dans VS Code

Dans VS Code :

1. Ouvre la palette de commandes avec Ctrl+Shift+P.
2. Choisis **Python: Select Interpreter**.
3. Sélectionne l’interpréteur situé dans .venv\Scripts\python.exe.

Cela permet à VS Code d’utiliser les bibliothèques installées pour ce projet.

Si tu ne veux pas activer l’environnement dans PowerShell, utilise directement son interpréteur :

~~~powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe papers_pipeline.py --root papers
~~~

## Installer les outils complémentaires

### Tesseract OCR — facultatif

Tesseract permet de lire certaines pages PDF scannées sous forme d’images. Sous Windows, tu peux installer une version proposée par [UB Mannheim](https://github.com/UB-Mannheim/tesseract/wiki). La bibliothèque Python pytesseract ne remplace pas le programme Tesseract lui-même : les deux sont nécessaires pour effectuer l’OCR.

Si Tesseract n’est pas trouvé automatiquement, indique son chemin dans PowerShell :

~~~powershell
$env:TESSERACT_CMD = "C:\Program Files\Tesseract-OCR\tesseract.exe"
~~~

La variable ne vaut que pour le terminal courant. Le code utilise eng comme langue OCR par défaut. Pour choisir une autre langue, installe ses données Tesseract puis indique son code, par exemple :

~~~powershell
$env:TESSERACT_LANG = "eng"
~~~

Le pipeline tente l’OCR des pages sans texte parmi les six premières pages du PDF. L’OCR peut introduire des erreurs de reconnaissance ; les lignes concernées reçoivent une note dans extraction_notes.

### Modèle spaCy — facultatif

Le modèle anglais spaCy sert notamment à reconnaître des organisations et des lieux dans les affiliations. Installe-le dans l’environnement du projet :

~~~powershell
python -m spacy download en_core_web_sm
~~~

Sans ce modèle, les règles simples du projet continuent de fonctionner, mais les résultats de reconnaissance d’entités peuvent être moins complets. Voir la documentation officielle [spaCy — modèles et langues](https://spacy.io/usage/models/).

### OpenAlex et Crossref — compléments bibliographiques

Le complément OpenAlex utilise la bibliothèque requests, déjà présente dans requirements.txt. Il cherche en priorité à relier un PDF à son identifiant OpenAlex dans data/collection_manifest.csv ; sinon il peut utiliser le DOI extrait du PDF.

Quand un DOI manque ou qu’un résumé absent peut être vérifié, le pipeline consulte également l’API publique Crossref. Une recherche par titre n’est retenue que si le titre est presque identique et si l’année et le premier auteur concordent lorsqu’ils sont fournis. Les réponses sont gardées dans data/openalex_metadata_cache.json pour éviter les recherches répétées. Crossref ne possède pas toutes les notices ni tous les résumés ; une absence dans Crossref ne prouve donc pas qu’un article n’a jamais reçu de DOI.

Une clé API peut être fournie dans OPENALEX_API_KEY, mais le code n’en exige pas pour son utilisation habituelle :

~~~powershell
$env:OPENALEX_API_KEY = "votre_cle"
~~~

Ne place pas une clé personnelle dans un fichier partagé ou dans le dépôt Git. Les réponses récupérées d’OpenAlex et Crossref sont conservées dans data/openalex_metadata_cache.json pour éviter les mêmes requêtes aux lancements suivants. La documentation OpenAlex décrit les [attributs des articles](https://help.openalex.org/data/works/attributes/) et les [filtres par DOI ou identifiant](https://help.openalex.org/api/filtering/). La documentation Crossref présente son [API REST de métadonnées](https://www.crossref.org/documentation/retrieve-metadata/rest-api/).

Le pipeline peut aussi fonctionner sans complément externe :

~~~powershell
python papers_pipeline.py --root papers --build --metadata-fallback off
~~~

## Placer les articles PDF

Le pipeline cherche les PDF dans le dossier donné par --root et dans ses sous-dossiers. La structure conseillée classe les fichiers par éditeur :

~~~text
papers/
├── Elsevier/
│   └── article_1.pdf
├── IEEE/
│   └── article_2.pdf
└── MDPI/
    └── article_3.pdf
~~~

Le nom du dossier peut aider à identifier l’éditeur, mais il reste un indice faible : les informations visibles dans l’article et le DOI sont prioritaires. Les fichiers PDF peuvent aussi être directement placés dans papers/.

## Utiliser le pipeline en ligne de commande

Toutes les commandes se lancent depuis la racine du projet, avec l’environnement .venv activé.

### Inspecter le corpus

~~~powershell
python papers_pipeline.py --root papers
~~~

Cette commande affiche les fichiers trouvés, les éditeurs déduits des dossiers, le nombre de pages, les PDF illisibles et un aperçu de l’extraction.

### Construire le dataset

Pour produire le dataset CSV et le classeur des 100 articles :

~~~powershell
python papers_pipeline.py --root papers --build --out data/papers_dataset_100.csv --xlsx data/papers_dataset_100.xlsx
~~~

Le complément OpenAlex/Crossref est actif par défaut et le pipeline consulte data/collection_manifest.csv lorsqu’il existe. Les noms de sortie peuvent être adaptés avec --out et --xlsx.

Le texte brut conservé dans raw_text comprend les trois premières pages par défaut. Pour enregistrer toutes les pages :

~~~powershell
python papers_pipeline.py --root papers --build --raw-pages 0 --out data/papers_dataset_100.csv
~~~

### Options principales du pipeline

| Option | Rôle |
|---|---|
| --root DOSSIER | Dossier contenant les PDF ; défaut : papers. |
| --build | Construit le dataset et affiche le rapport de qualité. |
| --out FICHIER.csv | Choisit le chemin du CSV produit. |
| --xlsx FICHIER.xlsx | Demande également un classeur Excel. |
| --raw-pages N | Nombre de pages copiées dans raw_text ; 0 signifie toutes les pages. |
| --engine auto | Utilise PyPDF2 et peut réextraire avec pypdf lorsque le texte est mal espacé. |
| --engine pypdf2 | Désactive cette réextraction automatique. |
| --ocr auto | Essaie l’OCR des pages sans texte si Tesseract est installé. |
| --ocr off | Désactive l’OCR. |
| --metadata-fallback openalex | Complète les champs vides avec le manifeste, OpenAlex et Crossref ; réglage par défaut. |
| --metadata-fallback off | Désactive le complément de métadonnées. |
| --manifest FICHIER.csv | Indique un autre manifeste de collecte. |
| --metadata-cache FICHIER.json | Indique un autre emplacement pour le cache OpenAlex et Crossref. |
| --show-page1 FICHIER.pdf | Affiche le texte extrait de la première page pour diagnostiquer un PDF. |
| --nlp | Produit le rapport NLP optionnel disponible dans le projet. |
| --test-regex | Lance les vérifications internes des règles d’extraction et quitte. |

Exemple pour examiner une première page :

~~~powershell
python papers_pipeline.py --show-page1 "papers\MDPI\article.pdf"
~~~

## Collecter automatiquement 100 articles

Le script de collecte interroge OpenAlex pour trouver des articles en accès ouvert avec un lien PDF direct. Par défaut, la recherche porte sur l’intelligence artificielle, le machine learning et le deep learning.

~~~powershell
python collect_papers.py --target-total 100
~~~

Les PDF déjà présents dans papers/ sont comptés dans l’objectif. À la fin, le script lance le pipeline et produit par défaut :

- data/papers_dataset_100.csv
- data/papers_dataset_100.xlsx
- data/collection_manifest.csv

Le collecteur conserve les PDF présents, évite les doublons détectés et n’écrit pas dans le dataset principal de l’application web. La recherche et le téléchargement nécessitent une connexion Internet.

Options de collecte courantes :

~~~powershell
# Limiter la période de publication
python collect_papers.py --target-total 100 --start-year 2018 --end-year 2026

# Changer les mots recherchés
python collect_papers.py --target-total 100 --query '"machine learning" OR "artificial intelligence"'

# Télécharger les PDF sans construire le dataset tout de suite
python collect_papers.py --target-total 100 --skip-build
~~~

Les options --root, --manifest, --known-dataset, --out et --xlsx permettent de personnaliser les dossiers, le manifeste et les fichiers produits. Le collecteur limite par défaut la taille d’un PDF à 25 Mo.

## Utiliser l’application web

Depuis la racine du projet :

~~~powershell
python app.py
~~~

Ouvre ensuite [http://127.0.0.1:5050](http://127.0.0.1:5050). Le serveur écoute uniquement sur la machine locale. Pour choisir un autre port :

~~~powershell
$env:PORT = "5051"
python app.py
~~~

Appuie sur Ctrl+C dans le terminal pour arrêter le serveur.

L’interface permet de déposer un ou plusieurs PDF, de consulter les articles enregistrés, d’ouvrir le PDF associé, de supprimer une fiche et de télécharger les exports. Les PDF déposés sont conservés sous uploads/. La base interne se trouve dans data/papers_web.csv.

Au lancement et après les changements de la bibliothèque, l’application régénère :

- data/papers_dataset.csv
- data/papers_dataset.xlsx

Ces fichiers sont les exports de l’application web. Ils sont distincts de data/papers_dataset_100.csv et de data/papers_dataset_100.xlsx, utilisés pour la collection du corpus de 100 articles.

## Comprendre les colonnes du dataset

### Champs extraits

| Colonne | Contenu |
|---|---|
| source_file | Chemin relatif du PDF dans le corpus. |
| title | Titre de l’article. |
| journal | Revue ou source de publication identifiée. |
| publisher | Éditeur identifié. |
| authors | Liste des auteurs, séparés par ;. |
| affiliations | Affiliations des auteurs, avec les marqueurs trouvés lorsqu’ils sont disponibles. |
| corresponding_author | Auteur correspondant identifié. |
| corresponding_email | Adresse e-mail associée à l’auteur correspondant. |
| abstract | Résumé extrait du PDF ou complété depuis OpenAlex/Crossref, selon la provenance indiquée. |
| year | Année de publication. |
| doi | DOI normalisé, sans le préfixe https://doi.org/. |
| keywords | Mots-clés du PDF ou descripteurs externes, à interpréter selon leur source. |
| raw_text | Texte brut conservé, trois pages par défaut ou tout le document si --raw-pages 0. |
| extraction_notes | Avertissements, cas particuliers et compléments appliqués. |

### Colonnes de traçabilité et de qualité

Les colonnes telles que title_source, doi_source, year_source, abstract_source, authors_source, affiliations_source, corresponding_source et keywords_source indiquent comment les valeurs ont été obtenues. openalex_id conserve l’identifiant de la référence OpenAlex utilisée.

- missing_fields liste les champs qui semblent présents dans les sources examinées mais que le pipeline n’a pas réussi à extraire.
- absent_fields liste les champs que les contrôles du PDF n’ont pas trouvés dans l’article, par exemple un DOI non imprimé ou un auteur correspondant non désigné.
- author_affiliation_map conserve la relation entre les auteurs et leurs affiliations lorsque cette relation a pu être lue.
- text_engine précise le moteur de texte utilisé.
- title_layout, affiliation_orgs et affiliation_countries contiennent des informations complémentaires calculées par les briques de mise en page et de NLP.

Un champ absent reste vide et figure dans absent_fields : le pipeline ne le remplace pas par une valeur devinée. Les compléments OpenAlex et Crossref retirent ce statut lorsqu’ils fournissent ensuite une valeur concordante. OpenAlex ne fournit pas les e-mails des auteurs correspondants ; les adresses e-mail proviennent du PDF et ne sont associées que si le nom peut être vérifié.

## Contrôler la qualité et mesurer la précision

Le rapport généré lors de --build présente, par champ, les extractions manquées et les informations non indiquées dans le PDF, puis le taux de présence par éditeur, les DOI en double et les formats invalides. **Un taux de présence indique seulement qu’une cellule n’est pas vide ; il ne prouve pas que l’information est correcte.**

Pour préparer un audit manuel de cinq articles, répartis entre les éditeurs du corpus :

~~~powershell
python papers_pipeline.py --root papers --audit-sample 5
~~~

Le fichier audit_sample.csv contient une ligne par champ à vérifier dans chaque PDF. Remplis la colonne verdict avec l’une de ces valeurs :

| Verdict | Signification |
|---|---|
| ok | La valeur extraite est correcte. |
| wrong | La valeur extraite est fausse ou incomplète. |
| missed | Le champ est présent dans l’article, mais le pipeline ne l’a pas trouvé. |
| absent | Le champ n’est pas présent dans l’article. |

Ajoute un commentaire si un cas demande une explication, enregistre le CSV, puis calcule les résultats :

~~~powershell
python papers_pipeline.py --audit-score audit_sample.csv
~~~

Le score d’audit est une estimation de la précision sur l’échantillon contrôlé. Il ne faut pas le confondre avec le taux de présence calculé automatiquement.

## Limites et interprétation des résultats

- Les articles n’ont pas tous la même mise en page. Le pipeline utilise des règles pour plusieurs formats, mais une nouvelle présentation peut nécessiter des règles supplémentaires.
- Les PDF scannés nécessitent OCR. Sans Tesseract, une page image peut produire peu ou pas de texte.
- Un DOI absent ou illisible empêche parfois de retrouver la notice bibliographique externe.
- OpenAlex et Crossref peuvent ne pas contenir toutes les informations d’un article. Si les sources examinées ne donnent pas un champ, il reste vide et est distingué d’un échec d’extraction dans absent_fields.
- Les descripteurs OpenAlex ne sont pas nécessairement les mots-clés fournis par les auteurs ; keywords_source sert à faire cette distinction.
- Une adresse e-mail ne doit être attribuée à un auteur correspondant que si le PDF permet de l’associer. Les adresses trouvées sans indice de correspondance ne sont pas attribuées automatiquement.
- Les résumés reconstitués depuis OpenAlex et les textes OCR doivent être contrôlés lorsqu’une précision importante est nécessaire.
- raw_text est limité aux premières pages par défaut pour réduire la taille des exports ; les champs extraits sont recherchés dans le document selon les fonctions du pipeline.
- L’extraction automatique facilite la préparation du dataset, mais l’audit manuel reste nécessaire pour estimer sa précision.

## Dépannage

### Module Python introuvable

Vérifie que l’environnement du projet est activé et que tu as installé les dépendances :

~~~powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
~~~

Dans VS Code, vérifie également que l’interpréteur sélectionné est celui de .venv.

### Le texte d’un PDF est vide ou incomplet

Le document peut être un scan, être chiffré ou utiliser une mise en page atypique. Installe Tesseract pour les pages scannées, puis consulte les notes extraction_notes. Pour examiner la première page :

~~~powershell
python papers_pipeline.py --show-page1 "chemin\vers\article.pdf"
~~~

### Tesseract est installé mais le pipeline ne le trouve pas

Indique le chemin complet de son exécutable dans le terminal courant :

~~~powershell
$env:TESSERACT_CMD = "C:\Program Files\Tesseract-OCR\tesseract.exe"
~~~

### Les champs restent vides après les compléments bibliographiques

Vérifie que le PDF correspond à une entrée du manifeste et que la connexion Internet fonctionne. Le pipeline peut aussi réutiliser les informations déjà présentes dans data/openalex_metadata_cache.json. Les champs qui ne sont pas indiqués dans l’article ou qui ne sont pas déposés dans les catalogues, comme certains e-mails, restent vides et sont signalés dans absent_fields.

Pour désactiver explicitement les recherches externes :

~~~powershell
python papers_pipeline.py --root papers --build --metadata-fallback off
~~~

### Le classeur Excel ne s’actualise pas

Ferme le fichier dans Excel puis relance la commande d’export. L’application web affiche également l’état d’export lorsqu’un fichier est verrouillé.

### Le site web n’est pas accessible

Vérifie que python app.py est toujours actif dans son terminal et ouvre l’adresse affichée par le programme. Si le port 5050 est occupé, choisis un autre port avec la variable PORT.

## Références techniques

- [Documentation Python pour Windows](https://docs.python.org/3/using/windows.html)
- [Téléchargements Python pour Windows](https://www.python.org/downloads/windows/)
- [Environnements virtuels Python](https://docs.python.org/3/library/venv.html)
- [Documentation spaCy — modèles](https://spacy.io/usage/models/)
- [Installation Windows de Tesseract — UB Mannheim](https://github.com/UB-Mannheim/tesseract/wiki)
- [OpenAlex — attributs des articles](https://help.openalex.org/data/works/attributes/)
- [OpenAlex — référence API](https://help.openalex.org/api/)
- [OpenAlex — filtres API](https://help.openalex.org/api/filtering/)
