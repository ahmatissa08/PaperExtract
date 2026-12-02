"""
Pipeline : articles scientifiques (PDF) -> papers_dataset.csv
Étape A : inspection du corpus (fichiers, éditeurs, nombre de pages, fichiers illisibles).
Étape B : extraction du texte page par page (PyPDF2) + métadonnées PDF.
Étape C : regex (DOI, email, année, titres de section) + tests (--test-regex).
Étape D : éditeur, revue, titre, auteurs, affiliations (heuristiques IEEE, voir docstrings).
Étape E : auteur correspondant, abstract, mots-clés (+ NLTK pour les contrôles de qualité).
Étape F : dataset pandas, rapport qualité, export papers_dataset.csv + relecture (--build).
Étape G : échantillon d'audit (--audit-sample N) et précision par éditeur x champ (--audit-score).
Complément : les champs absents du PDF peuvent être recherchés dans le manifeste local, OpenAlex et Crossref.

Usage :
    pip install PyPDF2 pandas requests
    python papers_pipeline.py --root papers --build --out data/papers_dataset.csv
    python papers_pipeline.py --root papers --build --metadata-fallback off  # sans source externe
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import logging
import unicodedata
from pathlib import Path

import pandas as pd
from PyPDF2 import PdfReader

try:                       # briques optionnelles : le pipeline fonctionne sans elles
    import enrichers as enr
except ImportError:
    enr = None
OCR_MODE = "auto"          # "auto" : OCR des pages sans texte si Tesseract est installé ; "off"
OCR_MAX_PAGES = 6          # l'OCR ne porte que sur les premières pages (suffisant pour les métadonnées)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger("papers")
logging.getLogger("PyPDF2").setLevel(logging.ERROR)  # PyPDF2 est très bavard
logging.getLogger("pypdf").setLevel(logging.ERROR)


# ----------------------------------------------------------------------
# A. Inspection du corpus
# ----------------------------------------------------------------------
def infer_publisher_from_path(pdf_path: Path, root: Path) -> str:
    """Éditeur déduit du 1er sous-dossier (papers/ieee/x.pdf -> 'ieee').
    Si le fichier est directement dans root : 'unknown' (sera affiné à l'étape D)."""
    rel = pdf_path.relative_to(root)
    return rel.parts[0].lower() if len(rel.parts) > 1 else "unknown"


def list_files(root: Path) -> pd.DataFrame:
    """Liste TOUS les fichiers (pas seulement les PDF) avec extension et dossier éditeur."""
    rows = [
        {
            "source_file": str(p.relative_to(root)),
            "extension": p.suffix.lower(),
            "folder_publisher": infer_publisher_from_path(p, root),
        }
        for p in sorted(root.rglob("*"))
        if p.is_file()
    ]
    return pd.DataFrame(rows, columns=["source_file", "extension", "folder_publisher"])


def inspect_pdf(pdf_path: Path) -> dict:
    """Ouvre un PDF et renvoie nombre de pages / statut. Ne lève jamais d'exception."""
    info = {"n_pages": None, "readable": False, "encrypted": False, "error": ""}
    try:
        with open(pdf_path, "rb") as fh:
            reader = PdfReader(fh)
            info["encrypted"] = bool(reader.is_encrypted)
            if reader.is_encrypted:
                # Beaucoup de PDF éditeurs sont chiffrés avec mot de passe vide
                try:
                    reader.decrypt("")
                except Exception as exc:  # noqa: BLE001
                    info["error"] = f"encrypted: {exc}"
                    return info
            info["n_pages"] = len(reader.pages)
            info["readable"] = True
    except Exception as exc:  # noqa: BLE001 - on veut tout attraper et le signaler
        info["error"] = f"{type(exc).__name__}: {exc}"
    return info


def inspect_corpus(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Retourne (inventaire de tous les fichiers, inventaire détaillé des PDF)."""
    if not root.is_dir():
        raise FileNotFoundError(f"Dossier introuvable : {root.resolve()}")

    all_files = list_files(root)
    pdfs = [p for p in sorted(root.rglob("*")) if p.is_file() and p.suffix.lower() == ".pdf"]

    rows = []
    for p in pdfs:  # boucle : aucun nom de fichier codé en dur
        rows.append(
            {
                "source_file": str(p.relative_to(root)),
                "folder_publisher": infer_publisher_from_path(p, root),
                **inspect_pdf(p),
            }
        )
        if not rows[-1]["readable"]:
            log.warning("PDF illisible : %s (%s)", p.name, rows[-1]["error"])

    pdf_df = pd.DataFrame(
        rows,
        columns=["source_file", "folder_publisher", "n_pages", "readable", "encrypted", "error"],
    )
    return all_files, pdf_df


def report_corpus(all_files: pd.DataFrame, pdf_df: pd.DataFrame) -> None:
    print("\n=== Extensions présentes ===")
    print(all_files["extension"].value_counts().to_string())

    print("\n=== PDF par éditeur (dossier) ===")
    print(pdf_df["folder_publisher"].value_counts().to_string())

    print("\n=== Pages par fichier ===")
    print(pdf_df[["source_file", "n_pages", "readable"]].to_string(index=False))

    bad = pdf_df[~pdf_df["readable"]]
    print(f"\n=== Fichiers non ouvrables : {len(bad)} ===")
    if len(bad):
        print(bad[["source_file", "error"]].to_string(index=False))



# ----------------------------------------------------------------------
# B. Extraction du texte + métadonnées PDF
# ----------------------------------------------------------------------
import re
from dataclasses import dataclass, field

# Mot coupé en fin de ligne : "intru-\nsion" -> "intrusion".
# On ne recolle que si la suite commence par une minuscule (évite "zero-\nDay" ou "IEEE-\nSA").
_HYPHEN_BREAK = re.compile(r"(?<=[A-Za-z])-\n(?=[a-z])")
# Ligatures fréquentes dans les PDF éditeurs
_LIGATURES = {"\ufb01": "fi", "\ufb02": "fl", "\ufb00": "ff", "\ufb03": "ffi", "\ufb04": "ffl"}


def clean_page_text(text: str) -> str:
    """Nettoyage léger et réversible : ligatures, césures, espaces. Les sauts de ligne sont conservés
    (ils servent aux heuristiques des étapes suivantes : titre, auteurs, abstract)."""
    for k, v in _LIGATURES.items():
        text = text.replace(k, v)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _HYPHEN_BREAK.sub("", text)
    text = re.sub(r"[ \t\u00a0]+", " ", text)
    return text.strip()


@dataclass
class PdfContent:
    pages: list[str] = field(default_factory=list)      # texte nettoyé, une entrée par page
    n_pages: int = 0
    empty_pages: list[int] = field(default_factory=list)  # numéros de pages (1-indexés) sans texte
    metadata: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    readable: bool = False
    engine: str = "PyPDF2"

    @property
    def text(self) -> str:
        return "\n\n".join(self.pages)


def read_pdf_metadata(reader: PdfReader) -> dict:
    """Dictionnaire de métadonnées PDF (title, author, creation date). Souvent vide ou faux."""
    out = {"meta_title": "", "meta_author": "", "meta_creation_date": ""}
    try:
        meta = reader.metadata
        if meta:
            out["meta_title"] = str(meta.get("/Title") or "").strip()
            out["meta_author"] = str(meta.get("/Author") or "").strip()
            out["meta_creation_date"] = str(meta.get("/CreationDate") or "").strip()
    except Exception as exc:  # noqa: BLE001
        out["meta_error"] = f"{type(exc).__name__}: {exc}"
    return out


def assess_metadata_trust(meta: dict, first_page_text: str) -> str:
    """Compare le titre des métadonnées au texte de la 1re page.
    Retourne 'absent', 'untrusted' ou 'consistent'. Règle volontairement simple et documentée."""
    title = meta.get("meta_title", "")
    if not title:
        return "absent"
    # Titres techniques typiques : nom de fichier, "Microsoft Word - ...", "untitled"
    if re.search(r"(?i)\.(docx?|pdf|tex|dvi)\b|microsoft word|untitled|^\s*paper\s*\d*\s*$", title):
        return "untrusted"
    norm = lambda t: re.sub(r"\W+", "", t.lower())            # sans espaces : robuste aux mots collés ou coupés
    return "consistent" if norm(title) in norm(first_page_text) else "untrusted"


def extract_pdf_content(pdf_path: Path, max_pages: int | None = None) -> PdfContent:
    """Extrait le texte page par page avec PyPDF2. Ne lève jamais d'exception :
    toute anomalie est consignée dans `notes` (réutilisées plus tard dans extraction_notes)."""
    res = PdfContent()
    try:
        with open(pdf_path, "rb") as fh:
            reader = PdfReader(fh)
            if reader.is_encrypted:
                try:
                    reader.decrypt("")
                except Exception as exc:  # noqa: BLE001
                    res.notes.append(f"encrypted PDF, decrypt failed: {exc}")
                    return res
            res.n_pages = len(reader.pages)
            res.metadata = read_pdf_metadata(reader)

            for i, page in enumerate(reader.pages, start=1):
                if max_pages and i > max_pages:
                    break
                try:
                    raw = page.extract_text() or ""
                except Exception as exc:  # noqa: BLE001 - une page cassée ne doit pas tuer le document
                    res.notes.append(f"page {i}: extraction error ({type(exc).__name__})")
                    raw = ""
                cleaned = clean_page_text(raw)
                if not cleaned:
                    res.empty_pages.append(i)
                res.pages.append(cleaned)
            res.readable = True
    except Exception as exc:  # noqa: BLE001
        res.notes.append(f"unreadable PDF: {type(exc).__name__}: {exc}")
        return res

    if ENGINE_MODE == "auto" and res.readable and res.pages:
        head = _reextract_with_pypdf(pdf_path, max_pages=3)
        old_score, new_score = _glue_score("\n".join(res.pages[:3])), (_glue_score("\n".join(head)) if head else None)
        # bascule seulement si l'écart est net (>= 12 mots et >= 35 % de moins) : les PDF où PyPDF2 va bien ne changent pas
        if old_score is not None and new_score is not None and old_score - new_score >= 12 and new_score <= 0.65 * old_score:
            full = _reextract_with_pypdf(pdf_path)
            if full and len(full) == len(res.pages):
                res.pages = full
                res.empty_pages = [i for i, t in enumerate(full, start=1) if not t]
                res.engine = "pypdf (auto)"
                res.notes.append(f"text re-extracted with pypdf: PyPDF2 lost line breaks/spaces (glued-word score {old_score} -> {new_score})")
    if res.pages and len(res.pages[0]) > 300 and space_ratio(res.pages[0]) < 0.10:
        ratio = space_ratio(res.pages[0])
        alt = _reextract_with_pypdf(pdf_path)
        if alt and len(alt) == len(res.pages):
            better = [i for i, (a, o) in enumerate(zip(alt, res.pages)) if space_ratio(a) > space_ratio(o) + 0.03]
            for i in better:
                res.pages[i] = alt[i]
            res.notes.append(f"PyPDF2 merged words on page 1 (spaces/letters={ratio:.2f}); "
                             + (f"re-extracted {len(better)} page(s) with pypdf" if better else "pypdf did not improve it"))
        else:
            res.notes.append(f"PyPDF2 merged words on page 1 (spaces/letters={ratio:.2f}); "
                             "install pypdf (pip install pypdf) or use PyMuPDF to re-extract")
    if OCR_MODE == "auto" and res.readable and res.empty_pages and enr is not None:
        targets = [n for n in res.empty_pages if n <= OCR_MAX_PAGES]
        if targets:
            status = enr.ocr_status()
            if status == "ok":
                done = []
                for n, txt in enr.ocr_pages(pdf_path, targets).items():
                    txt = clean_page_text(txt)
                    if txt:
                        res.pages[n - 1] = txt
                        done.append(n)
                if done:
                    res.empty_pages = [n for n in res.empty_pages if n not in done]
                    res.engine += "+ocr"
                    res.notes.append(f"OCR (Tesseract) applied to pages {done}: text may contain recognition errors")
            else:
                res.notes.append(f"pages without text and OCR unavailable: {status}")
    if res.empty_pages:
        res.notes.append(f"empty text on pages {res.empty_pages} (scanned? OCR needed)")
    lens = sorted(len(t) for t in res.pages if t)
    if len(lens) >= 5:
        median = lens[len(lens) // 2]
        sparse = [i for i, t in enumerate(res.pages, start=1) if t and i < len(res.pages) and len(t) < 0.15 * median]
        if sparse:                                   # page non vide mais quasi sans texte : tableau/figure en image
            res.notes.append(f"little text on pages {sparse} (tables/figures as images? content not extracted)")
    if res.readable and not res.text.strip():
        res.notes.append("no extractable text at all: image-only PDF, OCR required")

    trust = assess_metadata_trust(res.metadata, res.pages[0] if res.pages else "")
    res.metadata["meta_trust"] = trust
    if trust == "untrusted":
        res.notes.append("PDF metadata title does not match page 1: not used")
    return res


def inspect_text_extraction(root: Path, preview_chars: int = 600) -> pd.DataFrame:
    """Étape B : pour chaque PDF, résumé de l'extraction + aperçu de la page 1."""
    rows = []
    for p in sorted(root.rglob("*.pdf")):
        c = extract_pdf_content(p)
        first = c.pages[0] if c.pages else ""
        rows.append(
            {
                "source_file": str(p.relative_to(root)),
                "n_pages": c.n_pages,
                "chars_total": len(c.text),
                "empty_pages": len(c.empty_pages),
                "meta_title": c.metadata.get("meta_title", ""),
                "meta_author": c.metadata.get("meta_author", ""),
                "meta_creation_date": c.metadata.get("meta_creation_date", ""),
                "meta_trust": c.metadata.get("meta_trust", "n/a"),
                "notes": " | ".join(c.notes),
            }
        )
        print(f"\n--- {p.name} : aperçu page 1 ---\n{first[:preview_chars]}\n")
    return pd.DataFrame(rows)

# ----------------------------------------------------------------------
# C. Regex : DOI, email, année, titres de section
# ----------------------------------------------------------------------
# DOI : "10." + registrant (4-9 chiffres) + "/" + suffixe.
# Tolérant aux espaces parasites introduits par l'extraction dans le préfixe
# (observé ici : "10.1 109/ACCESS.2024.3455410"). On capture le préfixe avec espaces
# possibles, puis on le normalise dans normalize_doi().
DOI_RE = re.compile(
    r"""\b10\.(?P<prefix>\d(?:[ ]?\d){3,8})   # registrant, chiffres éventuellement séparés par 1 espace
        \s?/\s?                                # slash (espaces/retour ligne tolérés autour)
        (?P<suffix>[^\s"'<>]+)                 # suffixe : tout jusqu'au prochain espace
    """,
    re.VERBOSE,
)
# Ancres qui indiquent que le DOI est celui DE L'ARTICLE (et non d'une référence)
DOI_ANCHOR_RE = re.compile(r"(?i)(digital object identifier|doi\s*[:.]?|doi\.org/)\s*$")

# Email : partie locale + @ + domaine + TLD. Pas de validation RFC (inutile ici).
EMAIL_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._%+\-]*@[A-Za-z0-9][A-Za-z0-9.\-]*\.[A-Za-z]{2,}")

# Année : on ne cherche JAMAIS un \d{4} nu dans le texte (références, citations, numéros de grant...).
# On ne l'accepte qu'après un mot-clé de publication. 'received'/'accepted' sont volontairement absents.
YEAR_CUES = [
    ("date of publication", re.compile(r"(?i)date\s*of\s*publication\s*:?\s*(?:\d{1,2}\s*)?(?:[A-Za-z]{3,9}\.?\s*)?((?:19|20)\d{2})\b")),
    ("published online",    re.compile(r"(?i)(?:published(?:\s*online)?|available\s*online)\s*:?\s*(?:\d{1,2}\s*)?(?:[A-Za-z]{3,9}\.?\s*)?((?:19|20)\d{2})\b")),
    ("current version",     re.compile(r"(?i)date\s*of\s*current\s*version\s*:?\s*(?:\d{1,2}\s*)?(?:[A-Za-z]{3,9}\.?\s*)?((?:19|20)\d{2})\b")),
    ("copyright",           re.compile(r"(?:©|\(c\)|copyright)\s*((?:19|20)\d{2})\b", re.I)),
    ("copyright line",      re.compile(r"(?:©|\(c\)|copyright)[^\n]{0,60}?\b((?:19|20)\d{2})\b", re.I)),   # '© Springer Nature Switzerland AG 2019'
]

# Titres de section (en début de ligne uniquement, insensible à la casse : Abstract / ABSTRACT / Summary)
_ABS = r"(?:abstract|summary|a ?b ?s ?t ?r ?a ?c ?t)"
_KW = r"(?:index\s+terms|key\s*words?|k ?e ?y ?w ?o ?r ?d ?s)"
ABSTRACT_HEAD_RE = re.compile(r"(?im)^\s*" + _ABS + r"\b\s*[:.\u2014\u2013\-]?\s*")
KEYWORDS_HEAD_RE = re.compile(r"(?im)^\s*" + _KW + r"\b\s*[:.\u2014\u2013\-]?\s*")
# Fin d'abstract : mots-clés, ou "I. INTRODUCTION" / "1 Introduction" / "1.Introduction" (espace perdu)
ABSTRACT_END_RE = re.compile(
    r"(?im)^\s*(?:©|" + _KW + r"\b|(?:[IVX]+\.|\d+\.?)\s*introduction\b|introduction\s*$|article\s+history\b)"
)


def prep_headings(text: str) -> str:
    """Remet à la ligne les titres de section collés au texte précédent par l'extraction
    ('Edge ComputingABSTRACT Healthcare', 'simulatora b s t r a c t Real-time', '... research. 1.Introduction The')."""
    text = re.sub(r"(?<=[a-z\)\.])(?=(?:ABSTRACT|Abstract|A B S T R A C T|a b s t r a c t)\b)", "\n", text)
    text = re.sub(r"(?<=[a-z\)\.])(?=(?:ARTICLE HISTORY|KEYWORDS)\b)", "\n", text)      # 'F1-score.ARTICLE HISTORY' (Taylor & Francis)
    # 'Systematic literature review ABSTRACT' : titre en MAJUSCULES collé à la fin de la ligne précédente, avec un espace
    text = re.sub(r"(?<=\S)[ ]+(?=(?:ABSTRACT|A B S T R A C T)[ ]*(?:\n|$))", "\n", text, flags=re.M)
    text = re.sub(r"(?<=[a-z\.]) (?=(?:1|I)\.\s*Introduction\b)", "\n", text)
    return text


def normalize_doi(prefix: str, suffix: str) -> str:
    """Retire les espaces du préfixe et la ponctuation finale du suffixe -> '10.xxxx/xxxxx'."""
    prefix = prefix.replace(" ", "")
    suffix = suffix.rstrip(".,;:)]}>\u201d\u2019\"'")
    return f"10.{prefix}/{suffix}"


def find_dois(text: str) -> list[tuple[str, int]]:
    """Tous les DOI du texte : liste de (doi_normalisé, position)."""
    return [(normalize_doi(m.group("prefix"), m.group("suffix")), m.start()) for m in DOI_RE.finditer(text)]


def find_article_doi(pages: list[str]) -> tuple[str, str]:
    """DOI de l'article lui-même. Retourne (doi, note).
    Stratégie : 1) DOI précédé d'une ancre ('Digital Object Identifier', 'doi') sur la page 1 ;
    2) premier DOI de la page 1 ; 3) sinon aucun (on NE prend PAS un DOI de la liste de références,
    qui est celui d'un autre article) ; la note explique le cas."""
    if not pages:
        return "", "no text"
    p1 = pages[0]
    for m in DOI_RE.finditer(p1):
        before = p1[max(0, m.start() - 40): m.start()]
        if DOI_ANCHOR_RE.search(before) or "doi.org/" in before.lower():
            return normalize_doi(m.group("prefix"), m.group("suffix")), "doi anchored on page 1"
    found = find_dois(p1)
    if found:
        return found[0][0], "first doi on page 1 (no anchor)"
    if any(find_dois(p) for p in pages[1:]):
        return "", "missing own DOI: DOIs only found later in document (likely references), ignored"
    return "", "missing DOI"


def find_emails(text: str) -> list[str]:
    seen, out = set(), []
    for e in EMAIL_RE.findall(text):
        e = e.rstrip(".").lower()
        if e not in seen:
            seen.add(e)
            out.append(e)
    return out


def find_year(first_page: str) -> tuple[int | None, str]:
    """Année de publication : première règle ancrée qui matche, dans l'ordre de priorité de YEAR_CUES.
    On ne regarde que la page 1 (là où se trouvent les dates de l'article, pas celles des citations)."""
    for name, rx in YEAR_CUES:
        m = rx.search(first_page)
        if m:
            return int(m.group(1)), name
    return None, "no publication-year cue found"


def split_abstract_region(first_page: str) -> tuple[str, str]:
    """Aperçu brut pour l'étape C : renvoie (texte après le titre 'Abstract', texte après 'Index Terms').
    L'extraction propre de l'abstract (étape E) s'appuie sur ces mêmes regex."""
    first_page = prep_headings(first_page)
    a = ABSTRACT_HEAD_RE.search(first_page)
    k = KEYWORDS_HEAD_RE.search(first_page)
    return (first_page[a.end():] if a else ""), (first_page[k.end():] if k else "")


# ----- Tests : cas attendus ET cas pièges ---------------------------------------------------
def run_regex_tests() -> None:
    # DOI
    assert find_dois("Digital Object Identifier 10.1 109/ACCESS.2024.3455410")[0][0] == "10.1109/ACCESS.2024.3455410"
    assert find_dois("https://doi.org/10.1016/j.ijmedinf.2024.105640")[0][0] == "10.1016/j.ijmedinf.2024.105640"
    assert find_dois("doi: 10.1016/j.cose.2020.101906.")[0][0] == "10.1016/j.cose.2020.101906"      # point final retiré
    assert find_dois("(doi 10.3390/app12031759),")[0][0] == "10.3390/app12031759"                    # parenthèse + virgule
    assert find_dois("Section 10.2 shows results, see 10.5 for details") == []                      # faux positif évité
    # DOI de l'article vs référence
    pages = ["Title\nno doi here", "[3] A. B., 'X,' doi: 10.1016/j.asoc.2015.07.029."]
    doi, note = find_article_doi(pages)
    assert doi == "" and "references" in note
    # Email
    assert find_emails("Corresponding authors: Lip Yee Por (porlip@um.edu.my) and Chin Soon Ku (kucs@utar.edu.my)") == [
        "porlip@um.edu.my", "kucs@utar.edu.my"]
    assert find_emails("E-mail address: sara.elamrani@um5r.ac.ma (S. El Amrani).") == ["sara.elamrani@um5r.ac.ma"]
    assert find_emails("see user@host without tld") == []
    # Année
    assert find_year("Received 24 July 2024, accepted 2 September 2024, date of publication 6 September 2024, "
                     "date of current version 11 October 2024.")[0] == 2024
    assert find_year("Received 12 March 2024; Accepted 10 June 2024; Available online 15 June 2024 ... © 2024 Elsevier")[0] == 2024
    assert find_year("Received 3 May 2019, accepted 1 Jan 2020. as shown in [12] (2015)")[0] is None  # received/accepted/citation ignorés
    # Titres de section
    assert ABSTRACT_HEAD_RE.search("foo\nABSTRACT The detection of")
    assert ABSTRACT_HEAD_RE.search("x\nSummary: we study")
    assert not ABSTRACT_HEAD_RE.search("this is an abstract concept in the middle of a line")     # pas en début de ligne
    assert KEYWORDS_HEAD_RE.search("a\nINDEX TERMS Zero-day attack")
    assert KEYWORDS_HEAD_RE.search("a\nKey words: IoT; FL")
    assert ABSTRACT_END_RE.search("end.\nI. INTRODUCTION\nCyber")
    assert ABSTRACT_END_RE.search("end.\n1 Introduction\nCyber")
    print("OK : tous les tests regex passent.")


# ----------------------------------------------------------------------
# D. Éditeur, revue, titre, auteurs, affiliations
# ----------------------------------------------------------------------
# Heuristiques validées sur la mise en page IEEE Access (nom d'auteur en MAJUSCULES + exposants chiffrés,
# affiliations "1Department ..."). Pour une autre mise en page (Elsevier : "Sara El Amrani a,*"),
# le parseur ne devine pas : il renvoie vide + une note dans extraction_notes.
PUBLISHER_BY_DOI_PREFIX = {
    "10.1109": "IEEE", "10.1016": "Elsevier", "10.1007": "Springer", "10.1002": "Wiley", "10.1111": "Wiley",
    "10.3390": "MDPI", "10.1145": "ACM", "10.1080": "Taylor & Francis", "10.1038": "Springer Nature",
}
PUBLISHER_NAMES = {"ieee": "IEEE", "elsevier": "Elsevier", "springer": "Springer", "wiley": "Wiley",
                   "mdpi": "MDPI", "acm": "ACM", "taylor & francis": "Taylor & Francis"}
COPYRIGHT_PUBLISHER_RE = re.compile(
    r"(?i)(?:©|\(c\)|copyright)[^\n]{0,60}?\b(elsevier|springer|wiley|mdpi|ieee|acm|taylor\s*&\s*francis)\b")
# Acronyme de revue dans un DOI IEEE : 10.1109/ACCESS.2024.xxxx -> ACCESS
IEEE_DOI_ACRONYM_RE = re.compile(r"^10\.1109/([A-Za-z\-]+)\d*\.(?:19|20)\d{2}\.\d+")
IEEE_ACRONYM_TO_JOURNAL = {"ACCESS": "IEEE Access"}  # à compléter avec les revues rencontrées
ARTICLE_TYPE_TAGS = {"SURVEY", "REGULAR PAPER", "INVITED PAPER", "LETTER", "REVIEW"}

AFF_START_RE = re.compile(r"^(\d{1,2})\s?([A-Za-z].*)$")
AFF_STOP_RE = re.compile(r"(?i)^(corresponding|this work|abstract|the associate|received|e-?mail|index terms|keywords?)\b")
AUTHOR_TOKEN_RE = re.compile(
    r"(?P<name>[A-Z][A-Z.'\-]*(?:\s+[A-Z][A-Z.'\-]*)*?)\s*(?P<marks>\d{1,2}(?:\s*,\s*\d{1,2})*)(?!\d)")


def infer_publisher(own_doi: str, first_page: str, folder_publisher: str) -> tuple[str, str]:
    """Retourne (éditeur, comment il a été déduit). Ordre : préfixe DOI > ligne de copyright > dossier."""
    m = re.match(r"(10\.\d{4,9})/", own_doi or "")
    if m and m.group(1) in PUBLISHER_BY_DOI_PREFIX:
        return PUBLISHER_BY_DOI_PREFIX[m.group(1)], f"doi prefix {m.group(1)}"
    m = COPYRIGHT_PUBLISHER_RE.search(first_page)
    if m:
        key = re.sub(r"\s+", " ", m.group(1).lower())
        return PUBLISHER_NAMES.get(key, m.group(1)), "copyright line"
    key = (folder_publisher or "").lower()
    if key in PUBLISHER_NAMES:
        return PUBLISHER_NAMES[key], "folder name (weak: no explicit cue in text)"
    return "", "no publisher cue"


def infer_journal(own_doi: str, first_page: str) -> tuple[str, str]:
    """Retourne (revue, source). Elsevier : bandeau 'Contents lists available at ScienceDirect'.
    IEEE : le bandeau 'IEEE Access' est une image (absent du texte), on passe par le suffixe du DOI."""
    m = re.search(r"(?im)^contents lists available at\s+sciencedirect\s*\n(.+)$", first_page)
    if m:
        return m.group(1).strip(), "ScienceDirect banner"
    m = IEEE_DOI_ACRONYM_RE.match(own_doi or "")
    if m:
        acr = m.group(1).upper()
        if acr in IEEE_ACRONYM_TO_JOURNAL:
            return IEEE_ACRONYM_TO_JOURNAL[acr], f"doi suffix 10.1109/{acr}"
        return "", f"IEEE doi acronym '{acr}' not in mapping"
    m = re.search(r",\s*([A-Z][A-Za-z&:'\- ]{3,80}?),\s*DOI:\s*10\.", re.sub(r"\s+", " ", first_page))
    if m:
        return m.group(1).strip(), "cover page citation ('..., Journal, DOI:')"
    m = re.search(r"\(Eds?\.\)\s*:\s*(.+?),\s*pp\.", re.sub(r"\s+", " ", first_page))
    if m:
        return m.group(1).strip(), "proceedings line '(Ed.): ..., pp.' (Springer)"
    if (own_doi or "").lower().startswith("10.1007/"):
        # Les articles Springer de revue placent souvent le nom de la revue juste avant l'URL DOI.
        # On exige un indice explicite de revue pour ne pas prendre le titre de l'article pour le journal.
        m = re.search(r"(?im)^\s*(?P<journal>[^\n]{5,120})\s*\n\s*https?://doi\.org/10\.1007/", first_page)
        if m and re.search(r"(?i)\b(journal|transactions|letters|review)\b", m.group("journal")):
            return re.sub(r"\s+", " ", m.group("journal")).strip(), "Springer journal banner before DOI"
    if re.match(r"(?i)^10\.1038/s41592-", own_doi or ""):
        return "Nature Methods", "Nature journal code in DOI (s41592)"
    mdpi = re.match(r"(?i)^10\.3390/([a-z-]+)", own_doi or "")
    if mdpi:
        journal = {"life": "Life", "safety": "Safety", "biomedinformatics": "BioMedInformatics"}.get(mdpi.group(1).lower())
        if journal:
            return journal, f"MDPI journal slug in DOI ({mdpi.group(1)})"
    return "", "no journal cue"


def _is_author_line(line: str) -> bool:
    letters = [c for c in line if c.isalpha()]
    if len(letters) < 4:
        return False
    return sum(c.isupper() for c in letters) / len(letters) >= 0.7


def locate_header_blocks(first_page: str) -> dict:
    """Découpe la page 1 en blocs : titre / auteurs / affiliations, à partir de la ligne DOI.
    Hypothèse (IEEE) : titre en casse mixte, puis auteurs en MAJUSCULES, puis lignes '1Affiliation'."""
    lines = [l.strip() for l in first_page.split("\n")]
    start = next((i + 1 for i, l in enumerate(lines) if re.search(r"(?i)digital object identifier", l)), None)
    if start is None:
        return {"title": [], "authors": [], "affiliations": [], "ok": False}
    i = start
    while i < len(lines) and lines[i].upper() in ARTICLE_TYPE_TAGS:
        i += 1
    title = []
    while i < len(lines) and not _is_author_line(lines[i]) and len(title) < 6:
        title.append(lines[i]); i += 1
    authors = []
    while i < len(lines) and not AFF_START_RE.match(lines[i]) and not AFF_STOP_RE.match(lines[i]):
        authors.append(lines[i]); i += 1
    affs: list[str] = []
    while i < len(lines):
        m = AFF_START_RE.match(lines[i])
        if m:
            affs.append(f"{m.group(1)}|{m.group(2).strip()}")
        elif affs and affs[-1].endswith(",") and lines[i] and not AFF_STOP_RE.match(lines[i]):
            affs[-1] += " " + lines[i]          # suite d'une affiliation coupée en fin de ligne
        else:
            break
        i += 1
    return {"title": title, "authors": authors, "affiliations": affs, "ok": True}


def parse_authors(author_lines: list[str]) -> list[tuple[str, list[str]]]:
    """'LIP YEE POR 1, (Senior Member, IEEE), ZHEN DAI 1, ... AND CHIN SOON KU 3'
    -> [('Lip Yee Por', ['1']), ('Zhen Dai', ['1']), ...]. Les exposants '1,2' sont gardés ensemble."""
    s = " ".join(author_lines)
    s = re.sub(r"\([^)]*\)", " ", s)          # '(Senior Member, IEEE)'
    s = re.sub(r"\bAND\b", ",", s)
    out = []
    for m in AUTHOR_TOKEN_RE.finditer(s):
        name = re.sub(r"\s+", " ", m.group("name")).strip().title()
        marks = [x.strip() for x in m.group("marks").split(",")]
        out.append((name, marks))
    return out


def parse_affiliations(aff_items: list[str]) -> dict[str, str]:
    return {a.split("|", 1)[0]: a.split("|", 1)[1].strip().rstrip(",") for a in aff_items}


# ----- Mise en page générique (Elsevier, MDPI...) : on part d'une ANCRE ('ARTICLE INFO', 'Abstract', 'Keywords')
# et on remonte : affiliations -> auteurs -> titre. Les noms sont en casse mixte (Title Case).
ARTICLE_INFO_RE = re.compile(r"(?im)^\s*a ?r ?t ?i ?c ?l ?e\s+i ?n ?f ?o\b")
INSTITUTION_RE = re.compile(
    r"(?i)\b(universit\w*|laborator\w*|department|institut\w*|faculty|school|college|clinic|unit|unité|cent(?:er|re)|research|"
    r"team|group|hospital|academy|ministry|lab|универс\w*|институт\w*|кафедр\w*|факультет\w*|медицин\w*|"
    r"лаборатор\w*|центр\w*|колледж\w*)\b")
NON_PERSON_NAME_RE = re.compile(
    r"(?i)\b(?:artificial intelligence|computer science|information technology|machine learning|deep learning|"
    r"scientific research|strategic decision[- ]making|peer review information|computer engineering|"
    r"manuscript id|discover applied sciences|applied sciences)\b")
_PARTICLES = r"(?:de|van|von|el|al|bin|ibn|da|dos|du|le|la)"
NAME_SHAPE_RE = re.compile(rf"^[A-Z][\w.'\-]*(?:\s+(?:[A-Z][\w.'\-]*|{_PARTICLES})){{1,5}}$")
TITLE_STOP_RE = re.compile(
    r"(?i)journal homepage|contents lists available|©|available online|^\d{4}-\d{3}[\dX]\b|creativecommons|"
    r"\(\d{4}\)\s*\d+\s*$|doi\.org|^https?://|^(?:article|review|systematic review|communication|perspective|"
    r"opinion|editorial|concept paper|data descriptor)\s*$")
JOURNAL_CITATION_RE = re.compile(
    r"\.\s*([A-Z][A-Za-z]+(?:\s[A-Z][A-Za-z]+)*)\s+(?:19|20)\d{2}\s*,\s*\d+\s*,\s*\d+\.")   # MDPI : '... Imaging. BioMedInformatics 2025 ,5, 51.'


CORR_MARK_RE = re.compile(r"\s*\(\s*[&B✉⌧\u2709\u2327]\s*\)")   # Springer/LNCS : '(&)' = symbole enveloppe mal décodé


def _name_tokens(author_text: str, letter_marks: set[str] | None = None) -> list[tuple[str, list[str]]]:
    """'Naima Goubraim 1,*, Zouhair El Amrani 2 and Hajar M. 3' ou 'Elassada,∗, Hajar Mousannifa' ->
    [(nom, [marqueurs])]. Marqueurs : chiffres (MDPI) ou lettres collées au nom (Elsevier : 'Mousannifa')."""
    s = CORR_MARK_RE.sub("✉", author_text)                   # on garde une trace : cet auteur est le correspondant
    s = re.sub(r"[∗*†‡§✩]", "", s)
    s = re.sub(r"(?<=\d)\s*,\s*(?=\d)", ";", s)             # '1,2' -> '1;2' pour ne pas couper les marqueurs
    s = re.sub(r"(?<=\s[a-d]),(?=[a-d](?=\s|,|$))", ";", s)  # ' a,b' -> ' a;b' (marqueurs-lettres séparés du nom)
    s = re.sub(r"\band\b", ",", s)
    out = []
    for tok in s.split(","):
        flagged = "✉" in tok
        tok = tok.replace("✉", "").strip()
        if not tok:
            continue
        m = re.search(r"\s*([\d;]+)$", tok)
        marks = m.group(1).split(";") if m else []
        name = tok[: m.start()].strip() if m else tok
        if not marks:
            m2 = re.search(r"\s+([a-d](?:;[a-d])*)$", name)      # 'Elassad a;b'
            if m2:
                marks, name = m2.group(1).split(";"), name[: m2.start()].strip()
        if letter_marks and len(letter_marks) > 1 and not marks and name and name[-1] in letter_marks:
            marks, name = [name[-1]], name[:-1]               # 'Mousannifa' -> 'Mousannif' + marqueur 'a'
        if " " not in name and re.search(r"[a-z][A-Z]", name):  # espaces perdus : 'ZouhairElamrani' -> 'Zouhair Elamrani'
            name = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name)
        if NAME_SHAPE_RE.match(name) and not INSTITUTION_RE.search(name) and not NON_PERSON_NAME_RE.search(name):
            out.append((name, marks + (["✉"] if flagged else [])))
    return out


def _looks_like_author_line(line: str) -> bool:
    line = re.sub(r"^[a-d](?:,[a-d])*(?=\s*,)", "", line.strip())      # marqueurs du nom précédent en début de ligne
    protected = re.sub(r"(?<=\d)\s*,\s*(?=\d)", ";", re.sub(r"[∗*†‡§✩]", "", CORR_MARK_RE.sub("", line)))   # '1,2' reste un seul marqueur
    protected = re.sub(r"(?<=\s[a-d]),(?=[a-d](?=\s|,|$))", ";", protected)
    raw = [t for t in protected.replace(" and ", ",").split(",") if t.strip()]
    return bool(raw) and len(_name_tokens(line)) / len(raw) >= 0.7


def _has_author_features(line: str) -> bool:
    """Une ligne d'auteurs porte une virgule, un marqueur (chiffre, *, †...) ou 'and' ; un titre en Title Case, non."""
    return bool(re.search(r"[,*∗†‡§\d]|\band\b", line))


EMAIL_STRIP_RE = re.compile(r"[;,\s]*" + EMAIL_RE.pattern + r"(?:\s*\([^)]{0,30}\))?")


def locate_header_generic(first_page: str) -> dict:
    """Retourne title / authors / affiliations d'une première page Elsevier ou MDPI, ou ok=False."""
    lines = [l.strip() for l in prep_headings(first_page).split("\n")]
    anchor = next((i for i, l in enumerate(lines)
                   if ARTICLE_INFO_RE.match(l) or ABSTRACT_HEAD_RE.match(l) or KEYWORDS_HEAD_RE.match(l)), None)
    if anchor is None:
        return {"ok": False}
    j = next((i for i in range(anchor - 1, -1, -1) if lines[i] and _looks_like_author_line(lines[i])), None)
    if j is None:
        return {"ok": False}
    j0 = j
    while (j0 > 0 and lines[j0 - 1] and _looks_like_author_line(lines[j0 - 1])
           and (_has_author_features(lines[j0 - 1]) or lines[j0].lstrip().startswith(","))):
        j0 -= 1
    # affiliations : lignes entre le bloc auteurs et l'ancre (hors adresses mail / 'Correspondence')
    affs: dict[str, str] = {}
    last = None
    block = [l for l in lines[j + 1: anchor] if l and not re.search(r"(?i)correspond", l)]
    joined = EMAIL_STRIP_RE.sub("", " ".join(block)).strip(" ;")
    if re.match(r"^[a-d]\s?[A-Z]", joined) and re.search(r";\s*[a-d]\s?[A-Z]", joined):
        parts = re.split(r"(?:^|;\s*)([a-d])\s?(?=[A-Z])", joined)     # Taylor & Francis : lettres sur leur propre ligne
        if len(parts) >= 5:
            affs = {parts[i]: re.sub(r"\s+", " ", parts[i + 1]).strip(" ;") for i in range(1, len(parts) - 1, 2)}
    for l in ([] if affs else lines[j + 1: anchor]):
        if not l or re.search(r"(?i)correspond", l):
            continue
        l = EMAIL_STRIP_RE.sub("", l).strip(" ;")           # emails d'auteurs collés aux affiliations (MDPI)
        if not l:
            continue
        m = re.match(r"^([a-d])(?=[A-Z])(.*)$", l) or re.match(r"^(\d{1,2})\s*([A-Za-z].*)$", l)
        if m:
            last = m.group(1)
            affs[last] = m.group(2).strip()
        elif last and (affs[last].endswith(",") or (not INSTITUTION_RE.search(l) and len(l) < 80 and "http" not in l)):
            affs[last] += " " + l
        elif INSTITUTION_RE.search(l):
            last = f"_{len(affs) + 1}"
            affs[last] = l
    affs = {k: v.rstrip("; ") for k, v in affs.items()}
    letter_marks = {k for k in affs if k in "abcd" and len(k) == 1}
    people = _name_tokens(" ".join(lines[j0: j + 1]), letter_marks)
    # titre : lignes au-dessus des auteurs, jusqu'à une ligne de bandeau/copyright/type d'article
    title: list[str] = []
    for l in reversed(lines[max(0, j0 - 6): j0]):
        if not l:
            break
        if TITLE_STOP_RE.search(l):
            m = re.search(r"\)\.\s*([A-Z].+)$", l)          # titre collé après '... license ( https://... ).The application'
            if m:
                title.append(m.group(1).strip())
            break
        title.append(l)
    title = [re.sub(r"[✩∗*†‡§]+$", "", t).strip() for t in reversed(title)]
    return {"ok": True, "title": " ".join(title).strip(), "people": people, "affs": affs}


def locate_header_springer(first_page: str) -> dict:
    """Parse la ligne d'auteurs Springer avec exposants, séparateurs médians et affiliations numérotées.

    PyPDF2/pypdf gardent souvent les noms mais perdent leur mise en page; cette règle s'appuie donc sur les
    marqueurs visibles du bloc d'auteurs (· + exposants) et sur les numéros placés devant les affiliations.
    """
    lines = [re.sub(r"\s+", " ", line).strip() for line in first_page.splitlines()]
    received = next((i for i, line in enumerate(lines) if re.search(r"(?i)\b(?:received|submitted)\s*:", line)), None)
    if received is None:
        return {"ok": False}

    # Les lignes d'auteurs sont celles avec le séparateur médian Springer et un exposant final.
    medians = [i for i, line in enumerate(lines[:received]) if re.search(r"[·•]\s*[^·•]+\d\s*(?:[�*†‡✉])?", line)]
    if not medians:
        return {"ok": False}
    start = medians[0]
    if start > 0 and re.search(r"\d\s*(?:[�*†‡✉])?$", lines[start - 1]):
        start -= 1
    author_text = " ".join(lines[start:received])
    people = []
    for fragment in re.split(r"[·•]", author_text):
        fragment = unicodedata.normalize("NFKC", fragment).strip(" ,;\t")
        m = re.match(r"^(?P<name>.+?)\s*(?P<marks>\d{1,2}(?:\s*,\s*\d{1,2})*)\s*(?P<flag>[�*†‡✉⌧\u2709]?)$", fragment)
        if not m:
            continue
        name = re.sub(r"\s+", " ", m.group("name")).strip(" ,")
        marks = [x.strip() for x in m.group("marks").split(",")]
        # Dans ce PDF, l'icône d'enveloppe est sortie comme caractère de remplacement après l'exposant.
        # On ne la traite comme marqueur correspondant que si un email contient bien le nom.
        if m.group("flag") and any(_email_matches_author(email, name) for email in EMAIL_RE.findall(first_page)):
            marks.append("✉")
        if NAME_SHAPE_RE.match(name) and not INSTITUTION_RE.search(name) and not NON_PERSON_NAME_RE.search(name):
            people.append((name, marks))
    if len(people) < 2:
        return {"ok": False}

    # Les affiliations Springer peuvent être réparties en colonnes et extraites loin de la liste des emails.
    email_lines = [i for i, line in enumerate(lines) if EMAIL_RE.search(line)]
    scan_from = max(email_lines, default=received) + 1
    affiliations: dict[str, str] = {}
    i = scan_from
    while i < len(lines):
        marker, text = "", ""
        inline = re.match(r"^(\d{1,2})\s+(.+)$", lines[i])
        if inline:
            marker, text = inline.group(1), inline.group(2).strip()
        elif re.fullmatch(r"\d{1,2}", lines[i]) and i + 1 < len(lines):
            marker, text = lines[i], lines[i + 1]
        if marker and INSTITUTION_RE.search(text):
            parts = [text]
            j = i + 1 if inline else i + 2
            while j < len(lines) and len(parts) < 4:
                line = lines[j]
                if re.match(r"(?i)^\s*(?:\d{1,2}\s+)?introduction\b", line) or EMAIL_RE.search(line):
                    break
                if re.fullmatch(r"\d{1,3}", line):  # numéro de page après la dernière affiliation
                    break
                next_inline = re.match(r"^(\d{1,2})\s+(.+)$", line)
                next_separate = j + 1 < len(lines) and re.fullmatch(r"\d{1,2}", line) and INSTITUTION_RE.search(lines[j + 1])
                if next_inline and INSTITUTION_RE.search(next_inline.group(2)) or next_separate:
                    break
                if line:
                    parts.append(line)
                j += 1
            affiliations[marker] = re.sub(r"\s+", " ", " ".join(parts)).strip(" ,;")
            i = j
        else:
            i += 1

    if not affiliations:
        return {"ok": False}
    return {"ok": True, "people": people, "affs": affiliations}


def _email_matches_author(email: str, name: str) -> bool:
    local = re.sub(r"[^a-z]", "", email.split("@", 1)[0].lower())
    tokens = [token for token in _norm_name(name).split() if len(token) >= 4]
    return bool(tokens and all(token in local for token in tokens))


def locate_header_mdpi(first_page: str) -> dict:
    """Parse le bloc MDPI titre/auteurs puis les affiliations numérotées avant l'abstract.

    Certaines extractions mêlent les colonnes et prennent le nom cité dans la bibliographie comme auteur. Cette règle
    borne les auteurs avant « Citation: » et lit les affiliations dans le bloc situé entre Copyright et Abstract.
    """
    lines = [unicodedata.normalize("NFKC", line).strip() for line in first_page.splitlines()]
    citation = next((i for i, line in enumerate(lines) if re.match(r"(?i)^\s*citation\s*:", line)), None)
    if citation is None:
        return {"ok": False}
    author_start = next((i for i, line in enumerate(lines[:citation])
                         if re.search(r"\b\d{1,2}\s*(?:,\s*\d{1,2})?\s*,?\s*[*†‡]?\s*$", line)
                         and re.search(r"[A-ZÀ-ÖØ-Þ][^\n]{2,}", line)), None)
    if author_start is None:
        return {"ok": False}
    author_text = " ".join(lines[author_start:citation])
    author_text = re.sub(r"[\x00-\x1f\ufffd]+", " ", author_text)
    fragments = re.split(r",\s*", author_text)
    people: list[tuple[str, list[str]]] = []
    for fragment in fragments:
        fragment = fragment.strip(" ,;\t")
        leading_marker_and_author = re.match(r"^(?P<marker>\d{1,2})\s+and\s+(?P<rest>.+)$", fragment, re.I)
        if leading_marker_and_author and people:
            people[-1][1].append(leading_marker_and_author.group("marker"))
            fragment = leading_marker_and_author.group("rest")
        fragment = re.sub(r"(?i)^and\s+", "", fragment)
        if not fragment:
            continue
        if re.fullmatch(r"\d{1,2}", fragment) or fragment in {"*", "†", "‡"}:
            if people:
                if fragment.isdigit():
                    people[-1][1].append(fragment)
                elif fragment == "*":
                    people[-1][1].append("✉")
            continue
        m = re.match(r"^(?P<name>.+?)\s+(?P<marker>\d{1,2})\s*[*†‡]?$", fragment)
        if not m:
            continue
        name = re.sub(r"\s*ˇ\s*(?=[A-Za-z])", "", m.group("name"))
        name = re.sub(r"\s+", " ", name).strip(" ,")
        if name and name[0].isupper() and len(name.split()) >= 2 and not INSTITUTION_RE.search(name) \
                and not NON_PERSON_NAME_RE.search(name):
            people.append((name, [m.group("marker")]))
    if len(people) < 2:
        return {"ok": False}

    copyright_idx = next((i for i, line in enumerate(lines) if re.match(r"(?i)^\s*copyright\s*:", line)), None)
    abstract_idx = next((i for i, line in enumerate(lines) if re.match(r"(?i)^\s*abstract\s*:?", line)), None)
    if copyright_idx is None or abstract_idx is None or abstract_idx <= copyright_idx:
        return {"ok": False}
    region = lines[copyright_idx + 1:abstract_idx]
    affiliations: dict[str, str] = {}
    i = 0
    while i < len(region):
        marker = ""
        text = ""
        inline = re.match(r"^(\d{1,2})\s+(.+)$", region[i])
        if inline:
            marker, text = inline.group(1), inline.group(2)
        elif re.fullmatch(r"\d{1,2}", region[i]) and i + 1 < len(region):
            marker, text = region[i], region[i + 1]
        if not marker or not (INSTITUTION_RE.search(text) or re.search(r"(?i)\bESMINT\b", text)):
            i += 1
            continue
        parts = [text]
        j = i + 1 if inline else i + 2
        while j < len(region):
            line = region[j]
            if line == "*" or re.match(r"(?i)^\s*correspondence\b", line):
                break
            next_inline = re.match(r"^(\d{1,2})\s+(.+)$", line)
            next_separate = j + 1 < len(region) and re.fullmatch(r"\d{1,2}", line) and (
                INSTITUTION_RE.search(region[j + 1]) or re.search(r"(?i)\bESMINT\b", region[j + 1]))
            if (next_inline and (INSTITUTION_RE.search(next_inline.group(2)) or re.search(r"(?i)\bESMINT\b", next_inline.group(2)))) or next_separate:
                break
            if line:
                parts.append(line)
            j += 1
        value = " ".join(parts)
        value = EMAIL_RE.sub("", value)
        value = re.sub(r"\s*\([A-ZÀ-ÖØ-Þ](?:[.\s-]*[A-Za-zÀ-ÖØ-öø-ÿ]){1,12}\.?(?:\s*[A-Z])?\)", "", value)
        value = re.sub(r"\s+", " ", value).strip(" ;,")
        affiliations[marker] = value
        i = j
    if not affiliations:
        return {"ok": False}
    return {"ok": True, "people": people, "affs": affiliations}


def _meta_authors(metadata: dict | None, first_page: str) -> list[str]:
    """Auteurs du dictionnaire PDF, acceptés seulement si CHAQUE nom figure sur la page 1."""
    raw = (metadata or {}).get("meta_author", "")
    if not raw:
        return []
    names = [n.strip() for n in re.split(r",|;|\band\b", raw) if n.strip()]
    norm = lambda t: re.sub(r"[^a-z]", "", t.lower())
    page = norm(first_page)
    return names if names and all(norm(n) in page for n in names) else []


def _fix_merged_words(name: str) -> str:
    """'Knowledge-BasedSystems' -> 'Knowledge-Based Systems' (espaces perdus), seulement si aucun espace."""
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name) if " " not in name and len(name) > 12 else name


def repair_merged_words(text: str, min_run: int = 18) -> tuple[str, bool]:
    """Re-segmente les longues suites de lettres sans espace ('crasheventsaregenerally' -> 'crash events are generally')
    avec wordninja (modèle de fréquences de mots). APPROXIMATIF : réservé aux textes dont l'extraction a perdu les espaces."""
    try:
        import wordninja
    except ImportError:
        return text, False
    changed = False

    def fix(m: re.Match) -> str:
        nonlocal changed
        parts = wordninja.split(m.group())
        if len(parts) < 2:
            return m.group()
        changed = True
        return " ".join(parts)

    return re.sub(rf"[A-Za-z]{{{min_run},}}", fix, text), changed


COVER_CUES = [r"Full Terms & Conditions of access and use", r"To cite this article:", r"Submit your article to this journal",
              r"View Crossmark data", r"To link to this article:"]


def is_cover_page(text: str) -> bool:
    """Page de couverture ajoutée par l'éditeur (Taylor & Francis...) : la vraie 1re page de l'article est la page 2."""
    return sum(bool(re.search(c, text)) for c in COVER_CUES) >= 2


def structural_pages(pages: list[str]) -> list[str]:
    """Pages où chercher titre, auteurs, abstract, mots-clés : on saute la page de couverture éditeur."""
    return pages[1:] if len(pages) > 1 and is_cover_page(pages[0]) else pages


def front_text(pages: list[str]) -> str:
    """Texte où chercher DOI, année, revue, éditeur : couverture + 1re page réelle."""
    if not pages:
        return ""
    return pages[0] + ("\n" + pages[1] if structural_pages(pages) is not pages else "")


def space_ratio(text: str) -> float:
    letters = sum(c.isalpha() for c in text)
    return text.count(" ") / letters if letters else 1.0


def extract_header_fields(pages: list[str], folder_publisher: str, metadata: dict | None = None) -> dict:
    """Champs de l'en-tête : publisher, journal, title, authors, affiliations (+ lien auteur->affiliation).
    1) mise en page IEEE (ligne DOI -> titre -> auteurs en MAJUSCULES) ; 2) mise en page générique (Elsevier, MDPI) ;
    3) à défaut : titre/auteurs du dictionnaire PDF, s'ils sont confirmés par la page 1."""
    notes: list[str] = []
    body = structural_pages(pages)
    p1 = body[0] if body else ""
    meta = front_text(pages)
    if body is not pages:
        notes.append("publisher cover page detected: title/authors/abstract read from page 2")
    doi, doi_note = find_article_doi(pages)
    publisher, pub_src = infer_publisher(doi, meta, folder_publisher)
    if folder_publisher and folder_publisher.lower() != "unknown" and publisher and folder_publisher.lower() != publisher.lower() and "folder" not in pub_src:
        notes.append(f"folder says '{folder_publisher}' but text says '{publisher}'")
    journal, jr_src = infer_journal(doi, meta)
    if not journal:
        m = JOURNAL_CITATION_RE.search(re.sub(r"\s+", " ", meta))
        if m:
            journal, jr_src = m.group(1), "citation line (MDPI style)"
    elif jr_src == "ScienceDirect banner":
        journal = _fix_merged_words(journal)
    if not journal:
        notes.append(f"journal not found ({jr_src})")

    md = metadata or {}
    blocks = locate_header_blocks(p1)
    title = " ".join(blocks["title"]).strip() if blocks["ok"] else ""
    title_src = "page-1 layout (between DOI line and author line)"
    people = parse_authors(blocks["authors"]) if blocks["ok"] else []
    affs = parse_affiliations(blocks["affiliations"]) if blocks["ok"] else {}
    authors_src = "ieee layout"

    if not people:
        mdpi = locate_header_mdpi(p1) if publisher == "MDPI" else {"ok": False}
        springer = locate_header_springer(p1) if publisher == "Springer" else {"ok": False}
        if mdpi["ok"]:
            people, affs, authors_src = mdpi["people"], mdpi["affs"], "MDPI numbered-author layout"
        elif springer["ok"]:
            people, affs, authors_src = springer["people"], springer["affs"], "Springer numbered-author layout"
        else:
            g = locate_header_generic(p1)
            if g["ok"]:
                people, affs, authors_src = g["people"], g["affs"], "generic layout (anchor: article info / abstract)"
            if not title:
                if g.get("ok"):
                    norm = lambda t: re.sub(r"[^a-z0-9]", "", t.lower())
                    mt, lt = (md.get("meta_title", "") if md.get("meta_trust") == "consistent" else ""), g["title"]
                    if mt and lt and norm(lt).startswith(norm(mt)) and len(norm(lt)) > len(norm(mt)):
                        title, title_src = lt, "generic layout (PDF metadata title is truncated)"
                    elif mt:
                        title, title_src = mt, "pdf metadata (consistent with page 1)"
                    else:
                        title, title_src = lt, "generic layout (above author block)"
    if not title:
        if md.get("meta_trust") == "consistent":
            title, title_src = md["meta_title"], "pdf metadata (consistent with page 1)"
        else:
            title, title_src = "", "not located"
            notes.append("title not located")
    if title and len(title) > 25 and space_ratio(title) < 0.08:
        fixed, ok = repair_merged_words(title, min_run=14)
        if ok:
            title = fixed
            notes.append("title re-segmented with wordninja (approximate, check manually): PDF extraction merged words")
        else:
            notes.append("title has no spaces: PDF extraction merged words (pip install wordninja to re-segment)")
    ma_check = _meta_authors(md, p1)
    if ma_check and people and not authors_src.startswith("pdf metadata"):
        have = {re.sub(r"[^a-z]", "", n.lower()) for n, _ in people}
        missing = [n for n in ma_check if re.sub(r"[^a-z]", "", n.lower()) not in have]
        if missing:
            notes.append(f"authors listed in PDF metadata but not parsed: {missing}")
    if not people:
        ma = ma_check
        if ma:
            people, authors_src = [(n, []) for n in ma], "pdf metadata (every name confirmed on page 1)"
            notes.append("authors taken from PDF metadata (may be incomplete; affiliations not linked)")
    if not people:
        notes.append("authors not parsed (layout not recognised)")
    affiliations_src = authors_src if affs else ""
    if not affs:
        fallback_affiliations = _header_institution_fallback(p1)
        if fallback_affiliations:
            affs = {"_": fallback_affiliations}
            affiliations_src = "institution lines in PDF header"
            notes.append("affiliations recovered from institution lines in the PDF header")
        else:
            notes.append("affiliations not parsed (layout not recognised)")

    unmarked = [v for k, v in affs.items() if k.startswith("_")]
    link, unresolved = [], set()
    for name, marks in people:
        real = [m for m in marks if m != "✉"]
        resolved = [affs[m] for m in real if m in affs]
        if not real and unmarked and len(affs) == len(unmarked):
            resolved = list(unmarked)                      # une seule affiliation sans marqueur : valable pour tous
        unresolved |= {m for m in real if m not in affs}
        link.append({"author": name, "markers": marks, "affiliations": resolved})
    if unresolved:
        notes.append(f"affiliation markers without text: {sorted(unresolved)}")
    aff_text = "; ".join(f"[{k.lstrip('_')}] {v}" if not k.startswith("_") else v for k, v in affs.items())

    return {
        "title": title, "title_source": title_src,
        "journal": journal, "journal_source": jr_src,
        "publisher": publisher, "publisher_source": pub_src,
        "authors": "; ".join(n for n, _ in people), "authors_source": authors_src,
        "affiliations": aff_text, "affiliations_source": affiliations_src if aff_text else "",
        "author_affiliation_map": link,
        "corresponding_marked": [n for n, marks in people if "✉" in marks],
        "notes": notes,
    }


def _header_institution_fallback(page: str) -> str:
    """Collects explicit institution/department lines before the article body begins."""
    if not page:
        return ""
    lines = page.splitlines()
    end = len(lines)
    for index, line in enumerate(lines):
        if re.match(
            r"(?i)^\s*(?:abstract|summary|keywords?|index terms?|introduction|\d+\.?\s+introduction|"
            r"received|accepted|available online|copyright)\b",
            line,
        ):
            end = index
            break
    candidates: list[str] = []
    for line in lines[: min(end, 100)]:
        value = re.sub(r"^\s*(?:\[?\d{1,2}\]?|[*†‡])\s*", "", line).strip(" ,;.")
        if not value or len(value) > 240 or not INSTITUTION_RE.search(value):
            continue
        if re.search(r"(?i)https?://|\bdoi\b|\bissn\b|@|copyright|all rights reserved", value):
            continue
        normalized = re.sub(r"\s+", " ", value).casefold()
        if not any(re.sub(r"\s+", " ", existing).casefold() == normalized for existing in candidates):
            candidates.append(value)
    return "; ".join(candidates)


def run_header_tests() -> None:
    a = parse_authors(["LIP YEE POR", "1, (Senior Member, IEEE), ZHEN DAI", "1, SIEW JUAN LEEM1, YI CHEN1,",
                       "JING YANG", "1, (Graduate Student Member, IEEE), FARID BINBESHR", "2,", "KOO YUEN PHAN",
                       "3, AND CHIN SOON KU", "3"])
    assert [n for n, _ in a] == ["Lip Yee Por", "Zhen Dai", "Siew Juan Leem", "Yi Chen", "Jing Yang",
                                 "Farid Binbeshr", "Koo Yuen Phan", "Chin Soon Ku"], a
    assert dict(a)["Farid Binbeshr"] == ["2"]
    b = parse_authors(["NUHA A. HAMAD1,2, KHAIRUL AZMI ABU BAKAR", "1, (Member, IEEE),", "FAIZAN QAMAR",
                       "1, (Member, IEEE), AHMED MAHDI JUBAIR", "3,", "RAJINA R. MOHAMED4, AND MOHAMAD AFENDEE MOHAMED", "5"])
    assert dict(b)["Nuha A. Hamad"] == ["1", "2"], b            # exposants multiples
    assert dict(b)["Mohamad Afendee Mohamed"] == ["5"]
    assert parse_authors(["Sara El Amrani a,*, Ahmed Benali b"]) == []   # mise en page Elsevier : non géré, pas de faux auteur
    assert infer_publisher("10.1109/ACCESS.2024.3455410", "", "")[0] == "IEEE"
    assert infer_publisher("", "© 2024 Elsevier B.V. All rights reserved.", "")[0] == "Elsevier"
    assert infer_publisher("", "no cue", "mdpi")[1].startswith("folder")
    assert infer_journal("10.1109/ACCESS.2025.3574672", "")[0] == "IEEE Access"
    assert infer_journal("10.1109/ICTC55196.2022.9952381", "")[0] == ""      # acronyme non mappé -> vide + note
    assert infer_journal("", "Contents lists available at ScienceDirect\nInternational Journal of Medical Informatics")[0] \
        == "International Journal of Medical Informatics"
    print("OK : tous les tests de l'étape D passent.")


# ----------------------------------------------------------------------
# NLP (optionnel, --nlp) : spaCy (NER) et NLTK (phrases, tokens)
# Les règles ci-dessus restent la référence ; ici on MESURE ce que le NER apporte (section 6 du TP).
# Installation : pip install spacy nltk && python -m spacy download en_core_web_sm
# ----------------------------------------------------------------------
def load_spacy(model: str = "en_core_web_sm"):
    """Charge spaCy si disponible. Retourne (nlp|None, message)."""
    try:
        import spacy
        return spacy.load(model), ""
    except Exception as exc:  # noqa: BLE001
        return None, f"spaCy unavailable ({type(exc).__name__}); run: pip install spacy && python -m spacy download {model}"


def ner_entities(nlp, text: str) -> dict[str, list[str]]:
    """Entités nommées uniques par étiquette (PERSON, ORG, GPE...), ordre d'apparition conservé."""
    out: dict[str, list[str]] = {}
    for ent in nlp(text).ents:
        out.setdefault(ent.label_, [])
        if ent.text not in out[ent.label_]:
            out[ent.label_].append(ent.text)
    return out


def _norm_name(s: str) -> str:
    normalized = unicodedata.normalize("NFKD", s)
    normalized = "".join(ch for ch in normalized if not unicodedata.combining(ch))
    return re.sub(r"[^a-z ]", "", normalized.lower()).strip()


def _parse_nature_author_block(text: str) -> list[tuple[str, list[str]]]:
    """Lit les noms et exposants de la première page des articles Nature Methods."""
    text = unicodedata.normalize("NFKC", text or "")
    text = re.sub(r"[\u2009\u200a\u202f\u00a0]+", " ", text)
    text = re.sub(r"(?<=\d)\s*&\s*(?=[A-ZÀ-ÖØ-Þ])", ", ", text)
    people: list[list] = []
    for fragment in text.replace("\n", " ").split(","):
        fragment = re.sub(r"\s+", " ", fragment).strip(" .;\t")
        if not fragment:
            continue
        if re.fullmatch(r"\d{1,2}", fragment):
            if people and fragment not in people[-1][1]:
                people[-1][1].append(fragment)
            continue
        match = re.fullmatch(r"(?P<name>.*?[A-Za-zÀ-ÖØ-öø-ÿ])\s*(?P<marker>\d{1,2})?", fragment)
        if not match:
            continue
        name = match.group("name").strip(" ,&")
        if len(name.split()) < 2:
            continue
        markers = [match.group("marker")] if match.group("marker") else []
        people.append([name, markers])
    return [(name, markers) for name, markers in people]


def locate_header_nature(pdf_path: Path) -> dict:
    """Extrait les blocs positionnés des articles Nature Methods dont les colonnes trompent PyPDF2."""
    if enr is None or not hasattr(enr, "pymupdf_pages_blocks"):
        return {"ok": False}
    pages = enr.pymupdf_pages_blocks(pdf_path)
    if not pages:
        return {"ok": False}

    front = pages[0]
    author_candidates = [b for b in front if b[0] > 100 and 180 <= b[1] <= 350 and len(b[4]) > 100]
    if not author_candidates:
        return {"ok": False}
    author_block = max(author_candidates, key=lambda b: len(b[4]))
    people = _parse_nature_author_block(author_block[4])
    if len(people) < 2:
        return {"ok": False}

    abstract_candidates = [b for b in front if b[0] > 150 and b[1] >= author_block[3] and b[1] < 620
                           and len(b[4].strip()) >= 350]
    abstract = ""
    if abstract_candidates:
        block = min(abstract_candidates, key=lambda b: b[1])
        abstract = re.sub(r"\s+", " ", clean_page_text(block[4])).strip()
        abstract = abstract.replace("�s", "’s")

    marker_re = re.compile(r"(?<!\d)(?P<id>1[0-4]|[1-9])(?=[A-ZÀ-ÖØ-Þ])")
    affiliation_pages = []
    for page in pages[1:]:
        page_text = "\n".join(b[4] for b in page)
        markers = list(marker_re.finditer(page_text))
        ids = [int(m.group("id")) for m in markers]
        if ids[:9] == list(range(1, 10)) and len(ids) >= 10 and re.search(r"(?i)department of", page_text):
            affiliation_pages.append((len(ids), page_text, markers))
    affs: dict[str, str] = {}
    if affiliation_pages:
        _, page_text, markers = max(affiliation_pages, key=lambda item: item[0])
        for i, marker in enumerate(markers):
            marker_id = marker.group("id")
            if marker_id == "14":  # dans cet article, 14 désigne une note de contribution, pas une institution
                continue
            end = markers[i + 1].start() if i + 1 < len(markers) else len(page_text)
            value = re.sub(r"\s+", " ", clean_page_text(page_text[marker.end():end])).strip(" .;\n")
            if value:
                affs[marker_id] = value

    if len(affs) < 8 or not abstract:
        return {"ok": False}
    linked = []
    for name, marks in people:
        valid_marks = [m for m in marks if m in affs]
        linked.append({"author": name, "markers": valid_marks,
                       "affiliations": [affs[m] for m in valid_marks]})
    return {"ok": True, "people": people, "affs": affs, "author_affiliation_map": linked,
            "abstract": abstract, "authors_source": "Nature Methods positioned author block",
            "affiliations_source": "numbered affiliation block at end of article"}


def evaluate_header_ner(nlp, pages: list[str]) -> dict:
    """Compare regex et spaCy sur l'en-tête de la page 1.
    - auteurs : NER PERSON sur le bloc auteurs brut (MAJUSCULES + exposants) puis sur sa version normalisée ;
      accord = part des auteurs trouvés par les règles que spaCy retrouve aussi.
    - affiliations : accord sur le pays (dernier segment de l'affiliation) avec les entités GPE de spaCy."""
    blocks = locate_header_blocks(pages[0]) if pages else {"ok": False}
    if not blocks.get("ok"):
        return {"error": "header blocks not located"}
    rule_authors = [n for n, _ in parse_authors(blocks["authors"])]
    raw_block = " ".join(blocks["authors"])
    clean_block = ", ".join(rule_authors)  # version normalisée (casse mixte, sans exposants)

    def recall(persons: list[str]) -> float:
        got = {_norm_name(p) for p in persons}
        return round(sum(_norm_name(a) in got for a in rule_authors) / len(rule_authors), 2) if rule_authors else float("nan")

    affs = parse_affiliations(blocks["affiliations"])
    aff_text = "\n".join(affs.values())
    ents_aff = ner_entities(nlp, aff_text)
    gpe = {_norm_name(g) for g in ents_aff.get("GPE", [])}
    countries = {k: _norm_name(v.split(",")[-1]) for k, v in affs.items()}
    country_hits = sum(c in gpe for c in countries.values())
    return {
        "n_rule_authors": len(rule_authors),
        "ner_persons_raw_uppercase": ner_entities(nlp, raw_block).get("PERSON", []),
        "author_recall_raw_uppercase": recall(ner_entities(nlp, raw_block).get("PERSON", [])),
        "author_recall_normalised": recall(ner_entities(nlp, clean_block).get("PERSON", [])),
        "ner_orgs": ents_aff.get("ORG", []),
        "ner_gpe": ents_aff.get("GPE", []),
        "country_agreement": f"{country_hits}/{len(countries)}",
    }


_NLTK_READY = False


def nltk_text_stats(text: str, top_n: int = 8) -> dict:
    """Phrases et tokens avec NLTK (repli sur regex si les ressources manquent). Utile pour les colonnes
    'NLP-ready' (longueur de l'abstract) et pour repérer des mots-clés fréquents."""
    try:
        import nltk
        from nltk.corpus import stopwords
        global _NLTK_READY
        if not _NLTK_READY:
            for res in ("punkt", "punkt_tab", "stopwords"):
                nltk.download(res, quiet=True)
            _NLTK_READY = True
        sents = nltk.sent_tokenize(text)
        words = [w.lower() for w in nltk.word_tokenize(text) if w.isalpha()]
        stop = set(stopwords.words("english"))
        freq = nltk.FreqDist(w for w in words if w not in stop and len(w) > 2)
        return {"n_sentences": len(sents), "n_words": len(words), "top_terms": freq.most_common(top_n), "backend": "nltk"}
    except Exception as exc:  # noqa: BLE001
        sents = re.split(r"(?<=[.!?])\s+", text.strip())
        words = re.findall(r"[A-Za-z]+", text.lower())
        return {"n_sentences": len(sents), "n_words": len(words), "top_terms": [], "backend": f"regex fallback ({type(exc).__name__})"}


def run_nlp_report(root: Path) -> None:
    nlp, msg = load_spacy()
    if nlp is None:
        print(msg)
    for p in sorted(root.rglob("*.pdf")):
        c = extract_pdf_content(p)
        if not c.readable:
            continue
        print(f"\n{p.name[:70]}")
        if nlp is not None:
            for k, v in evaluate_header_ner(nlp, c.pages).items():
                print(f"  spaCy | {k}: {v}")
        a, _ = split_abstract_region(c.pages[0])
        end = KEYWORDS_HEAD_RE.search(a)
        rough_abstract = a[: end.start()] if end else a   # abstract provisoire (version propre : étape E)
        print(f"  NLTK  | {nltk_text_stats(rough_abstract)}")


# ----------------------------------------------------------------------
# E. Auteur correspondant, abstract, mots-clés
# ----------------------------------------------------------------------
CORR_CUE_RE = re.compile(
    r"(?i)(?:\bcorresponding\s*authors?(?:\s+at)?\s*(?:[:.]|$)|\bcorrespondence(?:\s+to)?\s*(?::|$))"
)
EMAIL_PAT = r"[A-Za-z0-9][A-Za-z0-9._%+\-]*@[A-Za-z0-9][A-Za-z0-9.\-]*\.[A-Za-z]{2,}"
# Style IEEE : "Lip Yee Por (porlip@um.edu.my) and Chin Soon Ku (kucs@utar.edu.my)"
NAME_THEN_EMAIL_RE = re.compile(
    r"(?P<name>[A-Z][\w.'\-]*(?:\s+(?:[A-Z][\w.'\-]*|de|van|von|el|al|bin|ibn|da|dos))*)\s*\(\s*(?P<email>" + EMAIL_PAT + r")\s*\)")
# Style Elsevier : "E-mail address: sara.elamrani@um5r.ac.ma (S. El Amrani)."
EMAIL_THEN_NAME_RE = re.compile(r"(?P<email>" + EMAIL_PAT + r")\s*\(\s*(?P<name>[^()@]+?)\s*\)")
GENERIC_LOCALPARTS = {"info", "contact", "office", "admin", "support", "editor", "secretary", "hello", "mail"}
KEYWORDS_STOP_RE = re.compile(
    r"(?im)^\s*(?:(?:[IVX]+\.|\d+\.?)\s*introduction\b|introduction\s*$|article\s+history\b|" + _ABS + r"\b|the associate editor|©|corresponding|received\b)")


def resolve_author_name(fragment: str, authors: list[str]) -> str:
    """Rattache 'S. El Amrani' ou 'Amrani' à un nom complet de la liste d'auteurs (sur le dernier mot)."""
    key = _norm_name(fragment).split()
    if not key:
        return fragment
    glued = "".join(key)
    for a in authors:
        last = _norm_name(a).split()[-1:]
        if last == key[-1:] or (last and len(last[0]) > 3 and glued.endswith(last[0])):
            return a
    return fragment


def _looks_like_person_name(value: str) -> bool:
    normalized = _norm_name(value)
    words = normalized.split()
    return (
        (2 <= len(words) <= 7 or (len(words) == 1 and len(words[0]) >= 3))
        and not NON_PERSON_NAME_RE.search(value)
        and not INSTITUTION_RE.search(value)
        and not re.search(r"(?i)(?:[@():]|\b(?:e-?mail|contact|author|correspondence)\b)", value)
    )


def _authors_mentioned_in_text(text: str, authors: list[str]) -> list[str]:
    """Retourne les auteurs dont le nom complet apparaît dans un petit bloc de texte."""
    normalized_input = re.sub(r"\s+", " ", text)
    normalized_text = f" {_norm_name(normalized_input)} "
    found: list[tuple[int, str]] = []
    for author in authors:
        normalized_author = _norm_name(author)
        position = normalized_text.find(f" {normalized_author} ")
        if normalized_author and position >= 0:
            found.append((position, author))
    return [author for _, author in sorted(found, key=lambda item: item[0])]


def _email_matches_author_uniquely(email: str, name: str, authors: list[str]) -> bool:
    """Associe un email à un seul auteur quand son identifiant contient un de ses noms distinctifs."""
    local = re.sub(r"[^a-z]", "", email.split("@", 1)[0].lower())
    matches = []
    for author in authors:
        tokens = [token for token in _norm_name(author).split() if len(token) >= 4]
        if any(token in local for token in tokens):
            matches.append(author)
    return len(matches) == 1 and _norm_name(matches[0]) == _norm_name(name)


def extract_corresponding(first_page: str, authors: list[str], marked: list[str] | None = None) -> dict:
    """Auteur(s) correspondant(s) + email(s). Les emails SANS indice 'corresponding' ne sont jamais attribués."""
    notes: list[str] = []
    lines = first_page.split("\n")
    region_lines: list[str] = []
    cue_index: int | None = None
    for i, l in enumerate(lines):
        if CORR_CUE_RE.search(l):
            cue_index = i
            region_lines.append(l)
            # Certains éditeurs placent les affiliations entre l'indice et l'adresse email.
            if not re.search(EMAIL_PAT, l):
                for nxt in lines[i + 1: i + 81]:
                    if re.match(r"(?i)^\s*(?:\d{1,2}\.?)?\s*(?:introduction|references|bibliography)\b", nxt):
                        break
                    region_lines.append(nxt)
                    if re.search(EMAIL_PAT, nxt):
                        break
            break
    all_emails = find_emails(first_page)
    if not region_lines:
        mc = re.search(r"(?m)^\s*CONTACT\s+(?P<name>[A-Z][^@\n]*?)\s+(?P<email>" + EMAIL_PAT + r")", first_page)
        if mc:
            contact_name = mc.group("name").strip()
            name = next((a for a in authors if _norm_name(a) == _norm_name(contact_name)), "")
            if not name and not authors and _looks_like_person_name(contact_name):
                name = contact_name
            if name:
                email = mc.group("email").lower()
                others = [e for e in all_emails if e != email]
                if others:
                    notes.append(f"{len(others)} other email(s) on page 1 not attributed")
                return {"corresponding_author": name, "corresponding_email": email, "notes": notes,
                        "source": "CONTACT line (Taylor & Francis)"}
        # Springer peut placer une icône d'enveloppe dans le bloc auteurs, puis la retranscrire comme « B »
        # devant le nom dans le bloc de contacts. On accepte seulement si ce nom est un auteur connu et si
        # l'adresse contient à la fois son prénom et son nom : les emails des co-auteurs restent exclus.
        sm = re.search(r"(?im)^\s*B\s+(?P<name>[A-Z][^@\n]{3,80})\s*\n\s*(?P<email>" + EMAIL_PAT + r")\b", first_page)
        if sm:
            candidate = resolve_author_name(sm.group("name").strip(), authors)
            if any(_norm_name(candidate) == _norm_name(author) for author in authors) and _email_matches_author(sm.group("email"), candidate):
                others = [e for e in all_emails if e.lower() != sm.group("email").lower()]
                if others:
                    notes.append(f"{len(others)} other email(s) on page 1 not attributed")
                return {"corresponding_author": candidate, "corresponding_email": sm.group("email").lower(),
                        "notes": notes, "source": "Springer contact marker + matching author email"}
    if not region_lines and marked:
        # Springer/LNCS : pas de phrase 'Corresponding author', mais un symbole enveloppe après le nom de l'auteur ;
        # son email est celui qui contient une partie de son nom.
        pairs = []
        for name in marked:
            toks = [t for t in _norm_name(name).split() if len(t) >= 4]
            email = next((e for e in all_emails if any(t in re.sub(r"[^a-z]", "", e.split("@")[0]) for t in toks)), "")
            pairs.append((name, email))
            if not email:
                notes.append(f"no email attributable to {name}")
        if len(pairs) > 1:
            notes.append(f"several corresponding authors ({len(pairs)})")
        used = {e for _, e in pairs if e}
        others = [e for e in all_emails if e not in used]
        if others:
            notes.append(f"{len(others)} other email(s) on page 1 not attributed")
        return {"corresponding_author": "; ".join(n for n, _ in pairs),
                "corresponding_email": "; ".join(e for _, e in pairs if e), "notes": notes,
                "source": "author marker (envelope symbol)"}
    if not region_lines:
        # Si le PDF ne montre qu'une adresse sur la première page et que son identifiant correspond
        # exactement à un seul auteur extrait, on peut l'attribuer sans ambiguïté.
        if len(authors) == 1 and _looks_like_person_name(authors[0]):
            if len(all_emails) == 1:
                return {"corresponding_author": authors[0], "corresponding_email": all_emails[0],
                        "notes": ["single author and single first-page email"],
                        "source": "single author + single first-page email"}
            return {"corresponding_author": authors[0], "corresponding_email": "",
                    "notes": ["single-author paper; sole author used as corresponding author"],
                    "source": "single author"}
        if len(all_emails) == 1:
            matches = [author for author in authors
                       if _email_matches_author_uniquely(all_emails[0], author, authors)]
            if len(matches) == 1:
                return {"corresponding_author": matches[0], "corresponding_email": all_emails[0],
                        "notes": notes, "source": "unique first-page email matching one author"}
        notes.append("no 'corresponding author' cue" + (f"; {len(all_emails)} email(s) on page 1 not attributed" if all_emails else ""))
        return {"corresponding_author": "", "corresponding_email": "", "notes": notes, "source": "none"}
    region = " ".join(region_lines)
    cue_line = lines[cue_index] if cue_index is not None else ""
    cue_plural = bool(re.search(r"(?i)\bcorresponding\s*authors\b", cue_line))
    cue_context = "\n".join(lines[cue_index: cue_index + 3]) if cue_index is not None else ""
    cue_names = _authors_mentioned_in_text(cue_context, authors)
    if not cue_names and cue_index is not None:
        named_cue = re.match(
            r"(?i)^\s*(?:[*†‡]\s*)?(?:corresponding\s+authors?|correspondence(?:\s+to)?)\s*[:.]\s*([^,\n;]{2,80})",
            cue_line,
        )
        candidate = named_cue.group(1).strip() if named_cue else ""
        if _looks_like_person_name(candidate):
            matched_author = next((a for a in authors if _norm_name(a) == _norm_name(candidate)), "")
            cue_names = [matched_author or candidate]
    if not cue_names and len(authors) == 1 and _looks_like_person_name(authors[0]):
        cue_names = list(authors)
    if cue_names and not cue_plural:
        cue_names = cue_names[:1]
    head, _, tail = region.partition(":")
    if tail and "@" not in head and re.search(r"(?i)correspond", head):
        region = tail

    pairs: list[tuple[str, str]] = []
    for m in NAME_THEN_EMAIL_RE.finditer(region):
        pairs.append((m.group("name").strip(), m.group("email").lower()))
    if not pairs:
        for m in EMAIL_THEN_NAME_RE.finditer(region):
            pairs.append((resolve_author_name(m.group("name"), authors), m.group("email").lower()))
    region_emails = find_emails(region)
    if cue_names:
        # Si le nom est explicitement indiqué comme correspondant, élimine les emails des co-auteurs.
        if pairs:
            allowed = {_norm_name(name) for name in cue_names}
            pairs = [
                (name, email) for name, email in pairs
                if _norm_name(resolve_author_name(name, authors)) in allowed
                or any(_email_matches_author_uniquely(email, candidate, authors) for candidate in cue_names)
            ]
        if not pairs:
            for name in cue_names:
                matches = [e for e in region_emails if _email_matches_author_uniquely(e, name, authors)]
                if len(matches) == 1:
                    pairs.append((name, matches[0]))
        if not pairs and region_emails:
            # Certains PDF listent les auteurs puis leurs emails dans le même bloc, dans le même ordre.
            # On utilise cette association seulement si chaque nom du bloc a exactement une adresse.
            block_authors = _authors_mentioned_in_text(region, authors)
            if len(block_authors) == len(region_emails):
                allowed = {_norm_name(name) for name in cue_names}
                pairs = [(name, email) for name, email in zip(block_authors, region_emails)
                         if _norm_name(name) in allowed]
        if not pairs and len(cue_names) == 1 and len(region_emails) == 1:
            # Le libellé peut nommer explicitement le correspondant sans que l'en-tête ait permis
            # d'extraire sa liste d'auteurs (cas courant dans les articles très courts).
            email_matches = [
                author for author in authors
                if _email_matches_author_uniquely(region_emails[0], author, authors)
            ]
            if not email_matches:
                pairs.append((cue_names[0], region_emails[0]))
    elif not pairs and region_emails:
        # Certaines mises en page indiquent les emails sous « Corresponding author » sans répéter le nom.
        for email in region_emails:
            matches = [author for author in authors
                       if _email_matches_author_uniquely(email, author, authors)]
            if len(matches) == 1:
                pairs.append((matches[0], email))
    elif not pairs and len(region_emails) == 1:
        # Email isolé dans un bloc explicitement marqué comme correspondance.
        e = region_emails[0]
        local = re.sub(r"[^a-z]", "", e.split("@", 1)[0].lower())
        who = next((a for a in authors if _norm_name(a).split()[-1] in local), "")
        pairs.append((who, e))
        if not who:
            notes.append(f"corresponding name not identifiable for {e}")
    elif not pairs and region_emails:
        notes.append("multiple emails in correspondence block; author association ambiguous")

    pairs = [
        (name, email) for name, email in pairs
        if _looks_like_person_name(resolve_author_name(name, authors) if authors else name)
    ]

    if not pairs:
        if cue_names:
            notes.append("corresponding author identified but no safely attributable email found")
            return {"corresponding_author": "; ".join(cue_names), "corresponding_email": "",
                    "notes": notes, "source": "corresponding cue (name only)"}
        notes.append("corresponding cue present but no email found")
        return {"corresponding_author": "", "corresponding_email": "", "notes": notes, "source": "cue without email"}

    names = [n for n, _ in pairs]
    emails = [e for _, e in pairs]
    if len(pairs) > 1:
        notes.append(f"several corresponding authors ({len(pairs)})")
    if len(set(emails)) < len(emails):
        notes.append("shared email between corresponding authors")
    if any(e.split("@")[0] in GENERIC_LOCALPARTS for e in emails):
        notes.append("generic/institutional email address")
    unknown = [n for n in names if n and authors and not any(_norm_name(n) == _norm_name(a) for a in authors)]
    if unknown:
        notes.append(f"name(s) not matching header authors: {unknown}")
    others = [e for e in all_emails if e not in emails]
    if others:
        notes.append(f"{len(others)} other email(s) on page 1 not attributed")
    return {"corresponding_author": "; ".join(n for n in names if n), "corresponding_email": "; ".join(emails),
            "notes": notes, "source": "corresponding cue"}


def _find_abstract_end(region: str) -> int | None:
    m = ABSTRACT_END_RE.search(region)
    return m.start() if m else None


def _join_lines(text: str) -> str:
    return re.sub(r"\s+", " ", " ".join(l.strip() for l in text.split("\n") if l.strip())).strip()


def extract_abstract(pages: list[str], max_words: int = 450) -> tuple[str, str, list[str]]:
    """Retourne (abstract, source, notes). Cas gérés : titre Abstract/ABSTRACT/Summary/'Abstract—', fin sur
    mots-clés ou Introduction, abstract qui déborde sur la page 2, absence de titre (repli heuristique)."""
    notes: list[str] = []
    if not pages:
        return "", "no text", ["no text"]
    p1 = prep_headings(pages[0])
    m = ABSTRACT_HEAD_RE.search(p1)
    if m:
        region, source = p1[m.end():], "heading"
        end = _find_abstract_end(region)
        if end is None and len(pages) > 1:
            region += "\n" + prep_headings(pages[1])
            end = _find_abstract_end(region)
            notes.append("abstract continues on page 2" if end is not None else "no end marker found")
        elif end is None:
            notes.append("no end marker found")
        abstract = _join_lines(region[:end] if end is not None else region)
    else:
        # Pas de titre : on remonte depuis les mots-clés / l'introduction jusqu'au bloc affiliations/notes.
        stop = _find_abstract_end(p1)
        if stop is None:
            return "", "not found", ["abstract heading not found and no end marker to anchor a fallback"]
        collected: list[str] = []
        for l in reversed(p1[:stop].split("\n")):
            s = l.strip()
            if not s or AFF_STOP_RE.match(s) or AFF_START_RE.match(s) or len(collected) > 40:
                if collected and len(" ".join(collected).split()) >= 40:
                    break
                if not s:
                    continue
                break
            collected.append(s)
        abstract = _join_lines("\n".join(reversed(collected)))
        if len(abstract.split()) < 40:          # trop court pour être un abstract : on préfère ne rien inventer
            return "", "not found", ["abstract heading not found; fallback text too short (<40 words), left empty"]
        source = "no-heading heuristic (text before keywords/introduction)"
        notes.append("abstract heading not found; heuristic used")
    words = abstract.split()
    if len(words) > max_words:
        abstract = " ".join(words[:max_words])
        notes.append(f"abstract truncated at {max_words} words (end marker unreliable)")
    if len(words) < 50:
        notes.append(f"abstract unusually short ({len(words)} words)")
    elif abstract and abstract[-1] not in ".!?)":
        notes.append("abstract may be truncated (no final punctuation)")
    return abstract, source, notes


def _split_keywords(text: str) -> list[str]:
    """Découpe sur , ou ; en ignorant ceux entre parenthèses : 'Intrusion detection system (IDS, IoT), FL'."""
    out, depth, cur = [], 0, ""
    for ch in text:
        depth += ch == "("
        depth -= ch == ")"
        if ch in ",;" and depth <= 0:
            out.append(cur); cur = ""
        else:
            cur += ch
    out.append(cur)
    return [re.sub(r"\s+", " ", k).strip(" .") for k in out if k.strip(" .")]


def extract_keywords(pages: list[str]) -> tuple[list[str], str]:
    if not pages:
        return [], "no text"
    match = None
    p1 = ""
    for page in pages[:3]:
        candidate = prep_headings(page)
        m = KEYWORDS_HEAD_RE.search(candidate)
        if m:
            p1, match = candidate, m
            break
    if match is None:
        return [], "keywords heading not found"
    region = p1[match.end():]
    stop = KEYWORDS_STOP_RE.search(region)
    region = region[: stop.start()] if stop else region[:600]
    # Springer peut placer une note de contribution immédiatement après les mots-clés, sans titre de section.
    # Elle ne fait pas partie des mots-clés : remonter les deux lignes qui la composent avant de découper la liste.
    kw_lines = region.splitlines()
    contribution_line = next((i for i, line in enumerate(kw_lines)
                              if re.search(r"(?i)\b(?:have|has)\s+contributed\b", line)
                              or (re.search(r"(?i)\bcontributed\b", line)
                                  and i + 1 < len(kw_lines)
                                  and re.search(r"(?i)^\s*equally\b", kw_lines[i + 1]))), None)
    if contribution_line is not None:
        region = "\n".join(kw_lines[:max(0, contribution_line - 1)])
    lines = [l.strip() for l in region.split("\n") if l.strip()]
    text = " ".join(lines)
    text = re.sub(r"\s*(?:/C\d{1,3}|[·⋅•])\s*", "; ", text)     # Springer : le point médian '·' sort en '/C1'
    if "," in text or ";" in text:
        kws = _split_keywords(text)
    else:                                            # une rubrique par ligne (style Elsevier)
        kws = [l.strip(" .") for l in lines]
    return kws, "heading"


def extract_content_fields(pages: list[str], authors: list[str], marked: list[str] | None = None) -> dict:
    """Regroupe auteur correspondant, abstract, mots-clés et leurs notes (-> extraction_notes)."""
    pages = structural_pages(pages)
    corr = extract_corresponding(pages[0] if pages else "", authors, marked)
    abstract, abs_src, abs_notes = extract_abstract(pages)
    kws, kw_src = extract_keywords(pages)
    notes = list(corr["notes"]) + abs_notes
    if not abstract:
        notes_stats = {"abstract_n_sentences": 0, "abstract_n_words": 0}
    merged = bool(abstract) and space_ratio(abstract) < 0.13
    if merged:
        fixed, ok = repair_merged_words(abstract, min_run=18)
        if ok:
            abstract = fixed
            kws = [repair_merged_words(k, min_run=14)[0] if " " not in k else k for k in kws]
            notes.append("abstract/keywords re-segmented with wordninja (approximate, check manually): PDF extraction merged words")
        else:
            notes.append("abstract has few spaces: PDF extraction merged words (pip install wordninja to re-segment)")
    if abstract:
        st = nltk_text_stats(abstract, top_n=0)
        notes_stats = {"abstract_n_sentences": st["n_sentences"], "abstract_n_words": st["n_words"]}
    if not kws:
        notes.append(f"keywords not found ({kw_src})")
    return {
        "corresponding_author": corr["corresponding_author"], "corresponding_email": corr["corresponding_email"],
        "corresponding_source": corr["source"],
        "abstract": abstract, "abstract_source": abs_src,
        "keywords": "; ".join(kws), "keywords_source": kw_src,
        **notes_stats, "notes": notes,
    }


def run_content_tests() -> None:
    A = ["Lip Yee Por", "Chin Soon Ku"]
    # Auteur correspondant : style IEEE avec deux auteurs
    r = extract_corresponding("Corresponding authors: Lip Yee Por (porlip@um.edu.my) and Chin Soon Ku (kucs@utar.edu.my)", A)
    assert r["corresponding_email"] == "porlip@um.edu.my; kucs@utar.edu.my" and "several" in " ".join(r["notes"]), r
    # Style Elsevier : nom abrégé entre parenthèses -> rattaché à l'auteur complet
    r = extract_corresponding("* Corresponding author.\nE-mail address: sara.elamrani@um5r.ac.ma (S. El Amrani).",
                              ["Sara El Amrani", "Ahmed Benali"])
    assert r["corresponding_author"] == "Sara El Amrani", r
    # Piège : email d'un co-auteur NON attribué
    r = extract_corresponding("Corresponding author: Lip Yee Por (porlip@um.edu.my)\nco-author: kucs@utar.edu.my", A)
    assert r["corresponding_email"] == "porlip@um.edu.my" and "other email" in " ".join(r["notes"])
    # Pas d'indice 'corresponding' -> vide + note
    r = extract_corresponding("Contact us at lab@univ.edu", A)
    assert r["corresponding_email"] == "" and "no 'corresponding author' cue" in r["notes"][0]
    # Le libellé peut contenir les emails mais omettre le nom ; on les rattache uniquement par nom unique.
    r = extract_corresponding(
        "Corresponding author: (e-mail: ashrafimran@univ.edu; masamad@univ.edu)",
        ["Imran Ashraf", "Md Abdu Samad", "Other Researcher"],
    )
    assert r["corresponding_author"] == "Imran Ashraf; Md Abdu Samad"
    assert r["corresponding_email"] == "ashrafimran@univ.edu; masamad@univ.edu", r
    # Certaines revues placent l'adresse après le résumé et les affiliations.
    r = extract_corresponding(
        "* Corresponding author at: Department of Communication\n" + "Affiliation information\n" * 18
        + "E-mail address: hamed.taherdoost@example.org (H. Taherdoost).\nIntroduction\nBody",
        ["Hamed Taherdoost", "Second Author"],
    )
    assert r["corresponding_email"] == "hamed.taherdoost@example.org", r
    # Un article signé par une seule personne n'a pas de co-auteur à confondre avec le correspondant.
    r = extract_corresponding("E-mail: chg@ceh.ac.uk", ["Chris Huntingford"])
    assert r["corresponding_author"] == "Chris Huntingford" and r["corresponding_email"] == "chg@ceh.ac.uk", r
    r = extract_corresponding("* Corresponding author", ["Harsh Vaidya"])
    assert r["corresponding_author"] == "Harsh Vaidya" and r["corresponding_email"] == "", r
    r = extract_corresponding(
        "Correspondence : O. \u015eahap Atik, MD. Turkish Joint Diseases Foundation\nE-mail: satikmd@gmail.com",
        [],
    )
    assert r["corresponding_author"] == "O. \u015eahap Atik" and r["corresponding_email"] == "satikmd@gmail.com", r
    # Le nom et l'email peuvent être séparés par les affiliations sur la première page.
    r = extract_corresponding(
        "Correspondence to:\nJung Hwan Baek, MD, Department of Radiology\nAsan Medical Center\n"
        "Fax: +82-2-000-0000\nE-mail: jhbaek@hospital.edu\nABSTRACT\nStudy text",
        ["Jung Hwan Baek", "Sun Min Park"],
    )
    assert r["corresponding_author"] == "Jung Hwan Baek" and r["corresponding_email"] == "jhbaek@hospital.edu", r
    # Plusieurs emails dans le bloc : seule l'adresse qui correspond au nom désigné est retenue.
    r = extract_corresponding(
        "Corresponding author: Wallapak\nTavanapong. )\n"
        "Wallapak Tavanapong and Mohammed Khaleel are with the university\n"
        "(e-mail: x1@univ.edu; x2@univ.edu)\nABSTRACT\nStudy text",
        ["Wallapak Tavanapong", "Mohammed Khaleel"],
    )
    assert r["corresponding_author"] == "Wallapak Tavanapong" and r["corresponding_email"] == "x1@univ.edu", r
    # Une adresse appartenant à un co-auteur ne doit pas être attribuée au correspondant.
    r = extract_corresponding(
        "Corresponding author: Alice First\nAlice First and Bob Second\nE-mail: bob.second@univ.edu",
        ["Alice First", "Bob Second"],
    )
    assert r["corresponding_author"] == "Alice First" and r["corresponding_email"] == "", r
    # Une mention dans le texte (« available from the corresponding author ») n'est pas un libellé de contact.
    r = extract_corresponding("Data available from the corresponding author upon reasonable request.", A)
    assert r["corresponding_author"] == "" and r["corresponding_email"] == "", r
    # Email partagé / générique
    r = extract_corresponding("Corresponding authors: A One (info@lab.org) and B Two (info@lab.org)", [])
    assert "shared email" in " ".join(r["notes"]) and "generic" in " ".join(r["notes"])

    long_txt = " ".join(["This study evaluates detection methods across several datasets and reports clear findings."] * 6)
    # Abstract : titre ABSTRACT inline, fin sur INDEX TERMS
    a, src, n = extract_abstract([f"Title\nABSTRACT {long_txt}\nmore text here.\nINDEX TERMS a, b\nI. INTRODUCTION\nBody"])
    assert a.endswith("more text here.") and "INDEX" not in a and src == "heading", (a[-40:], n)
    # 'Summary' + fin sur '1 Introduction'
    a, _, _ = extract_abstract([f"Summary: {long_txt}\n1 Introduction\nBody"])
    assert a.startswith("This study") and "Introduction" not in a
    # Abstract structuré : les sous-titres sont conservés
    a, _, _ = extract_abstract([f"Abstract\nBackground: {long_txt}\nMethods: we did X.\nKeywords: a; b\n"])
    assert "Background:" in a and "Methods:" in a
    # Abstract qui continue sur la page 2
    a, _, n = extract_abstract([f"ABSTRACT {long_txt}", "second column continues here.\nKeywords: x, y\nIntro"])
    assert "second column" in a and "continues on page 2" in " ".join(n)
    # Pas de titre : repli sur le texte avant les mots-clés
    page = f"1Dept of X, Univ Y, Country\nThis work was supported by grant 1.\n{long_txt}\nIndex Terms—a, b\nI. INTRODUCTION\nx"
    a, src, n = extract_abstract([page])
    assert a.startswith("This study") and "heuristic" in src, (a[:40], src)
    # Un mot 'abstract' en plein milieu d'une phrase ne déclenche rien
    assert extract_abstract(["we discuss an abstract idea here\nIntroduction\nz"])[0] == ""
    # Mots-clés : virgules, parenthèses, une-par-ligne
    assert extract_keywords(["INDEX TERMS Intrusion detection system (IDS, IoT), deep learning (DL), DDoS attacks.\nI. INTRODUCTION"])[0] \
        == ["Intrusion detection system (IDS, IoT)", "deep learning (DL)", "DDoS attacks"]
    assert extract_keywords(["Keywords:\nHospital readmission\nDeep learning\nABSTRACT x"])[0] == ["Hospital readmission", "Deep learning"]
    print("OK : tous les tests de l'étape E passent.")


# ----------------------------------------------------------------------
# F. Dataset : assemblage, qualité, export CSV, relecture de contrôle
# ----------------------------------------------------------------------
import json
from datetime import date

SCHEMA_COLUMNS = [
    "source_file", "title", "journal", "publisher", "authors", "affiliations", "corresponding_author",
    "corresponding_email", "abstract", "year", "doi", "keywords", "raw_text", "extraction_notes",
]
# Colonnes de traçabilité en plus du schéma (comment chaque champ a été obtenu)
PROVENANCE_COLUMNS = [
    "publisher_source", "journal_source", "title_source", "doi_source", "year_source", "abstract_source",
    "author_affiliation_map", "n_pages", "missing_fields", "absent_fields", "text_engine",
    "title_layout", "affiliation_orgs", "affiliation_countries",
    "authors_source", "affiliations_source", "corresponding_source", "keywords_source", "openalex_id",
]
FIELDS_TO_MEASURE = [
    "title", "journal", "publisher", "authors", "affiliations", "corresponding_author", "corresponding_email",
    "abstract", "year", "doi", "keywords",
]
DOI_VALID_RE = re.compile(r"^10\.\d{4,9}/\S+$")


_BANNER_WORDS = {"sciencedirect", "elsevier", "springer", "springerlink", "wiley", "wileyonlinelibrary", "mdpi", "ieee",
                 "ieeexplore", "taylorfrancis", "researcharticle", "originalarticle", "reviewarticle", "article"}


def sane_layout_title(layout: str, journal: str = "", publisher: str = "") -> str:
    """Le titre « par mise en page » (plus grande police de la page) tombe parfois sur la bannière de l'éditeur :
    chez Elsevier il renvoie le NOM DE LA REVUE (« Computers & Security »). Ce garde-fou l'écarte quand il est
    identique à la revue ou à l'éditeur, ou réduit à un mot de bannière, ou quand il tient dans le nom de la revue.
    Sans lui, la fusion pourrait préférer ce faux titre et le CSV deviendrait faux."""
    norm = lambda t: re.sub(r"[^a-z0-9]", "", (t or "").lower())
    lt = norm(layout)
    if not lt:
        return ""
    jr, pub = norm(journal), norm(publisher)
    if lt in _BANNER_WORDS or (pub and lt == pub) or (jr and (lt == jr or (len(lt) >= 8 and lt in jr))):
        return ""
    if len(layout.split()) < 3 and jr and jr.startswith(lt):          # début du nom de revue seul (ex. « Knowledge-Based »)
        return ""
    return layout


def _alnum(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (text or "").lower())


def merge_layout_title(rules_title: str, rules_src: str, layout: str, merged_words: bool = False) -> tuple[str, str, list[str]]:
    """Titre final à partir du titre des règles et du titre « de mise en page » (PyMuPDF). Retourne (titre, source, notes).
    - règles vides                      -> titre de mise en page (à vérifier) ;
    - règles aux mots collés (PyPDF2)   -> titre de mise en page s'il est quasi identique (PyMuPDF rétablit les espaces) ;
    - titre des règles tronqué          -> complété par le titre de mise en page ;
    - titres très différents            -> on garde les règles et on le signale."""
    r, l = _alnum(rules_title), _alnum(layout)
    if not l:
        return rules_title, rules_src, []
    if not r:
        return layout, "page layout (fallback: font size)", ["title taken from page layout (rules found none)"]
    ratio = difflib.SequenceMatcher(None, r[:800], l[:800]).ratio()
    if merged_words and ratio >= 0.85:
        return layout, "page layout (PDF text had merged words)", ["title taken from page layout (PDF text had merged words)"]
    if l.startswith(r) and len(l) > len(r) + 5:
        return layout, "page layout (rules title was truncated)", ["title completed from page layout (rules title was truncated)"]
    notes = []
    if ratio < 0.6 and not r.startswith(l):
        notes.append(f"title differs between rules and layout (similarity {ratio:.3f})")
    return rules_title, rules_src, notes


def build_record(pdf_path: Path, root: Path, raw_pages: int = 3, progress=None) -> dict:
    """Une ligne du dataset. Ne lève jamais d'exception : un PDF illisible donne une ligne quasi vide + note.
    `progress(étape, champs)` (facultatif) est appelé à la FIN de chaque étape réelle : « text », « header », « content »,
    « affil », avec les valeurs déjà trouvées. Utilisé par l'interface web pour montrer l'extraction en direct."""
    def emit(stage: str, fields: dict | None = None) -> None:
        if progress:
            try:
                progress(stage, fields or {})
            except Exception:  # noqa: BLE001 - l'affichage ne doit jamais casser l'extraction
                pass

    rel = pdf_path.relative_to(root).as_posix()
    rec = {c: "" for c in SCHEMA_COLUMNS + PROVENANCE_COLUMNS}
    rec["source_file"] = rel
    notes: list[str] = []
    try:
        c = extract_pdf_content(pdf_path)
        notes += c.notes
        rec["n_pages"] = c.n_pages
        rec["text_engine"] = c.engine
        if not c.readable or not c.pages or not c.text.strip():
            folder_pub, why = infer_publisher("", "", infer_publisher_from_path(pdf_path, root))
            if folder_pub:                      # seul indice disponible pour un PDF illisible
                rec["publisher"], rec["publisher_source"] = folder_pub, why
            rec["extraction_notes"] = " | ".join(notes or ["no text extracted"])
            rec["missing_fields"] = ";".join(f for f in FIELDS_TO_MEASURE if rec[f] in ("", None))
            return rec
        emit("text", {"n_pages": c.n_pages})

        doi, doi_note = find_article_doi(c.pages)
        year, year_src = find_year(front_text(c.pages))
        parse_pages = c.pages
        folder_publisher = infer_publisher_from_path(pdf_path, root)
        publisher_hint, _ = infer_publisher(doi, front_text(c.pages), folder_publisher)
        if publisher_hint == "MDPI" and enr is not None:
            # MDPI first pages can be read in the wrong column order by PyPDF2; use MuPDF just for structural fields.
            layout_front = enr.pymupdf_page_text(pdf_path, 0)
            if layout_front:
                parse_pages = [layout_front] + c.pages[1:]
        h = extract_header_fields(parse_pages, folder_publisher, c.metadata)
        nature = locate_header_nature(pdf_path) if doi.lower().startswith("10.1038/s41592-") else {"ok": False}
        if nature["ok"]:
            h["journal"] = "Nature Methods"
            h["journal_source"] = "Nature journal code in DOI (s41592)"
            h["authors"] = "; ".join(name for name, _ in nature["people"])
            h["authors_source"] = nature["authors_source"]
            h["affiliations"] = "; ".join(f"[{marker}] {value}" for marker, value in nature["affs"].items())
            h["affiliations_source"] = nature["affiliations_source"]
            h["author_affiliation_map"] = nature["author_affiliation_map"]
            h["corresponding_marked"] = []
            h["notes"] = [n for n in h["notes"] if not n.startswith((
                "journal not found", "authors taken from PDF metadata", "authors listed in PDF metadata but not parsed",
                "affiliations not parsed", "affiliation markers without text",
            ))]

        # Titre par mise en page (PyMuPDF) : écarte la bannière de revue, puis fusion avec le titre des règles
        page_idx = 1 if len(c.pages) > 1 and is_cover_page(c.pages[0]) else 0
        layout = ""
        if enr is not None:
            ignore = [x for x in (h["journal"], h["publisher"]) if x]
            try:
                layout = enr.layout_title(pdf_path, page_idx, ignore=ignore)
            except TypeError:                   # ancienne version d'enrichers.py sans le paramètre `ignore`
                layout = enr.layout_title(pdf_path, page_idx)
        layout = sane_layout_title(layout, h["journal"], h["publisher"])
        rec["title_layout"] = layout
        merged = any(n.startswith(("title re-segmented", "title has no spaces")) for n in h["notes"])
        title, title_src, title_notes = merge_layout_title(h["title"], h["title_source"], layout, merged)
        if title_notes and title_notes[0].startswith("title taken from page layout (PDF text had merged"):
            h["notes"] = [n for n in h["notes"] if not n.startswith(("title re-segmented", "title has no spaces"))]
        h["title"], h["title_source"] = title, title_src
        notes += title_notes

        authors_list = [a for a in h["authors"].split("; ") if a]
        emit("header", {"title": h["title"], "authors": h["authors"], "journal": h["journal"],
                        "publisher": h["publisher"], "year": year if year is not None else "", "doi": doi})
        e = extract_content_fields(parse_pages, authors_list, h.get("corresponding_marked"))
        absent_fields: list[str] = []
        if nature["ok"]:
            e["abstract"] = nature["abstract"]
            e["abstract_source"] = "Nature Methods first-page abstract block"
            full_text = "\n".join(c.pages)
            if not re.search(r"(?i)\bkeywords?\b|\bindex terms?\b", full_text):
                absent_fields.append("keywords")
                e["keywords"] = ""
                e["notes"] = [n for n in e["notes"] if not n.startswith("keywords not found")]
                e["notes"].append("keywords not listed in the PDF (full document checked)")
            e["notes"] = [n for n in e["notes"] if not n.startswith("abstract heading not found")]
        emit("content", {"abstract": e["abstract"], "keywords": e["keywords"],
                         "corresponding_author": e["corresponding_author"], "corresponding_email": e["corresponding_email"]})

        rec.update({
            "title": h["title"], "journal": h["journal"], "publisher": h["publisher"], "authors": h["authors"],
            "affiliations": h["affiliations"], "corresponding_author": e["corresponding_author"],
            "corresponding_email": e["corresponding_email"], "abstract": e["abstract"],
            "year": year if year is not None else "", "doi": doi, "keywords": e["keywords"],
            "publisher_source": h["publisher_source"], "journal_source": h["journal_source"],
            "title_source": h["title_source"], "doi_source": doi_note, "year_source": year_src,
            "abstract_source": e["abstract_source"], "authors_source": h["authors_source"],
            "affiliations_source": h["affiliations_source"],
            "corresponding_source": e["corresponding_source"], "keywords_source": e["keywords_source"],
            "author_affiliation_map": json.dumps(h["author_affiliation_map"], ensure_ascii=False),
            "absent_fields": ";".join(absent_fields),
        })
        if not doi:
            notes.append(doi_note)
        if year is None:
            notes.append(f"year not found ({year_src})")
        notes += h["notes"] + e["notes"]

        # Organisations et pays des affiliations (spaCy + règles)
        orgs, countries = (enr.affiliation_entities(rec["affiliations"]) if enr is not None else ([], []))
        rec["affiliation_orgs"], rec["affiliation_countries"] = "; ".join(orgs), "; ".join(countries)
        emit("affil", {"affiliations": rec["affiliations"], "affiliation_orgs": rec["affiliation_orgs"],
                       "affiliation_countries": rec["affiliation_countries"]})

        kept = c.pages if raw_pages <= 0 else c.pages[:raw_pages]
        rec["raw_text"] = "\n\n".join(kept)
        if len(kept) < c.n_pages:
            notes.append(f"raw_text limited to first {len(kept)} of {c.n_pages} pages")
        notes.extend(_mark_pdf_absences(rec, c.pages))
    except Exception as exc:  # noqa: BLE001 - dernier filet : on garde la ligne et on trace l'erreur
        notes.append(f"pipeline error: {type(exc).__name__}: {exc}")

    absent_fields = {f.strip() for f in str(rec.get("absent_fields", "")).split(";") if f.strip()}
    rec["missing_fields"] = ";".join(f for f in FIELDS_TO_MEASURE if f not in absent_fields and rec[f] in ("", None))
    rec["extraction_notes"] = " | ".join(dict.fromkeys(n for n in notes if n))  # sans doublons, ordre conservé
    return rec


def _refresh_missing_fields(record: dict) -> None:
    absent = {f.strip() for f in str(record.get("absent_fields", "")).split(";") if f.strip()}
    record["missing_fields"] = ";".join(
        field for field in FIELDS_TO_MEASURE
        if field not in absent and not str(record.get(field) or "").strip()
    )


def _mark_pdf_absences(record: dict, pages: list[str]) -> list[str]:
    """Separates information not stated in the PDF from extraction failures."""
    if not pages:
        return []
    full_text = "\n".join(pages)
    front_pages = structural_pages(pages)[:3]
    front_text = "\n".join(front_pages)
    first_page = structural_pages(pages)[0] if structural_pages(pages) else ""
    absent = {
        value.strip()
        for value in str(record.get("absent_fields") or "").split(";")
        if value.strip()
    }
    newly_absent: list[str] = []

    def mark(field: str) -> None:
        if field not in absent:
            absent.add(field)
            newly_absent.append(field)

    corr_cue = any(CORR_CUE_RE.search(line) for line in front_text.splitlines())
    marked_author = str(record.get("corresponding_source") or "").startswith("author marker")
    if not str(record.get("corresponding_author") or "").strip() and not corr_cue and not marked_author:
        mark("corresponding_author")
    if not str(record.get("corresponding_email") or "").strip():
        has_any_front_email = bool(EMAIL_RE.search(front_text))
        if not corr_cue and not marked_author:
            mark("corresponding_email")
        elif not has_any_front_email:
            mark("corresponding_email")

    if not str(record.get("abstract") or "").strip() and not ABSTRACT_HEAD_RE.search(full_text):
        mark("abstract")
    if not str(record.get("keywords") or "").strip() and not KEYWORDS_HEAD_RE.search(full_text):
        mark("keywords")
    if not str(record.get("affiliations") or "").strip() and not _header_institution_fallback(first_page):
        mark("affiliations")
    if not str(record.get("doi") or "").strip() and not find_dois(first_page):
        mark("doi")

    record["absent_fields"] = ";".join(sorted(absent))
    if newly_absent:
        return ["champs non indiqués dans le PDF : " + ", ".join(newly_absent)]
    return []


def enrich_record_metadata(
    record: dict,
    pdf_path: Path,
    root: Path,
    manifest_path: Path | None = None,
    cache_path: Path | None = None,
) -> dict:
    """Applique le même complément OpenAlex à un PDF traité seul (interface web)."""
    try:
        import openalex_fallback as oa
        rows, warnings = oa.enrich_records(
            [record], [pdf_path], root,
            manifest_path=manifest_path,
            cache_path=cache_path,
        )
        for warning in warnings:
            log.warning("%s", warning)
        record = rows[0]
        _refresh_missing_fields(record)
        if enr is not None and str(record.get("affiliations") or "").strip():
            orgs, countries = enr.affiliation_entities(record["affiliations"])
            record["affiliation_orgs"] = "; ".join(orgs)
            record["affiliation_countries"] = "; ".join(countries)
    except Exception as exc:  # un service externe ne doit pas empêcher l'import du PDF
        log.warning("Complément bibliographique ignoré (%s: %s)", type(exc).__name__, exc)
    return record


def build_dataset(
    root: Path,
    raw_pages: int = 3,
    metadata_fallback: str = "openalex",
    manifest_path: Path | None = None,
    metadata_cache: Path | None = None,
) -> pd.DataFrame:
    pdfs = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() == ".pdf")
    # Copies exactes du même fichier (même contenu, chemins différents) : on n'en garde qu'une, de préférence celle rangée
    # dans un dossier d'éditeur, sinon chaque article serait compté deux fois dans les statistiques par éditeur.
    seen: dict[str, str] = {}
    kept, dups = [], []
    for p in sorted(pdfs, key=lambda q: (len(q.relative_to(root).parts) == 1, q.as_posix())):
        digest = hashlib.sha1(p.read_bytes()).hexdigest()
        rel = p.relative_to(root).as_posix()
        if digest in seen:
            dups.append((rel, seen[digest]))
        else:
            seen[digest] = rel
            kept.append(p)
    if dups:
        print(f"\nATTENTION : {len(dups)} fichier(s) identique(s) à un autre ignoré(s) (copie exacte) :")
        for dup, original in dups:
            print(f"  {dup}  =  {original}")
    kept = sorted(kept)
    records = [build_record(p, root, raw_pages) for p in kept]
    if metadata_fallback == "openalex":
        try:
            import openalex_fallback as oa
            records, warnings = oa.enrich_records(
                records,
                kept,
                root,
                manifest_path=manifest_path,
                cache_path=metadata_cache,
            )
            for warning in warnings:
                log.warning("%s", warning)
            for record in records:
                _refresh_missing_fields(record)
                if enr is not None and str(record.get("affiliations") or "").strip():
                    orgs, countries = enr.affiliation_entities(record["affiliations"])
                    record["affiliation_orgs"] = "; ".join(orgs)
                    record["affiliation_countries"] = "; ".join(countries)
        except Exception as exc:  # le complément ne doit jamais bloquer le pipeline PDF
            log.warning("Complément OpenAlex ignoré (%s: %s)", type(exc).__name__, exc)
    df = pd.DataFrame(records, columns=SCHEMA_COLUMNS + PROVENANCE_COLUMNS)
    df["year"] = pd.to_numeric(df["year"], errors="coerce").astype("Int64")
    # Doublons de DOI : on trace la paire dans extraction_notes, sans supprimer de ligne
    dup = df["doi"].ne("") & df.duplicated("doi", keep=False)
    for i in df.index[dup]:
        others = df.loc[dup & (df["doi"] == df.at[i, "doi"]) & (df.index != i), "source_file"].tolist()
        df.at[i, "extraction_notes"] = (df.at[i, "extraction_notes"] + " | " if df.at[i, "extraction_notes"] else "") \
            + f"duplicate DOI shared with {others}"
    return df


def extraction_rates(df: pd.DataFrame) -> pd.DataFrame:
    """Taux de présence (%) de chaque champ, par éditeur. Source unique : pipeline (CLI) ET app web.
    - 'publisher' n'est pas mesuré : on groupe par éditeur, son taux serait forcément 100 % (circulaire) et la colonne
      entrerait en collision avec l'index (« publisher » / « publisher.1 » dans l'Excel).
    - Il s'agit d'un taux de PRÉSENCE, pas d'exactitude : l'exactitude vient de l'audit (--audit-sample / --audit-score)."""
    if df.empty:
        return pd.DataFrame()
    fields = [f for f in FIELDS_TO_MEASURE if f != "publisher"]
    present = pd.DataFrame({f: df[f].notna() & df[f].astype(str).ne("") for f in fields})   # AVANT de renommer les vides
    group = df["publisher"].fillna("").replace("", "unknown")
    absent = df.get("absent_fields", pd.Series("", index=df.index)).fillna("").astype(str)
    out = pd.DataFrame(index=group.unique())
    out["n_papers"] = group.value_counts()
    for field in fields:
        applicable = ~absent.map(lambda value: field in {x.strip() for x in value.split(";") if x.strip()})
        values = {}
        for publisher in group.unique():
            rows = group.index[group == publisher]
            denominator = int(applicable.loc[rows].sum())
            numerator = int((present[field] & applicable).loc[rows].sum())
            values[publisher] = round(100 * numerator / denominator) if denominator else float("nan")
        out[field] = pd.Series(values)
    out["n_papers"] = out["n_papers"].astype(int)
    out = out[["n_papers", *fields]]
    out.index.name = "publisher"
    return out


def quality_report(df: pd.DataFrame) -> pd.DataFrame:
    """Valeurs manquantes par colonne, taux d'extraction par éditeur x champ, doublons de DOI, validité des formats.
    Retourne le tableau éditeur x champ (taux d'extraction, en %)."""
    work = df.copy()
    present = pd.DataFrame({f: work[f].notna() & work[f].astype(str).ne("") for f in FIELDS_TO_MEASURE})
    work["publisher"] = work["publisher"].replace("", "unknown")
    absent = work.get("absent_fields", pd.Series("", index=work.index)).fillna("").astype(str)
    applicable = pd.DataFrame({f: ~absent.map(lambda value: f in {x.strip() for x in value.split(";") if x.strip()})
                               for f in FIELDS_TO_MEASURE})

    print("\n=== Valeurs manquantes par colonne ===")
    miss = ((~present) & applicable).sum().rename("missing").to_frame()
    miss["not_indicated_in_pdf"] = (~applicable).sum()
    miss["of"] = applicable.sum()
    print(miss.to_string())

    rates = extraction_rates(df)
    print("\n=== Taux de PRÉSENCE (%) par éditeur x champ (≠ exactitude : voir --audit-sample) ===")
    print(rates.to_string())

    d = work[work["doi"].ne("") & work.duplicated("doi", keep=False)]
    print(f"\n=== Doublons de DOI : {d['doi'].nunique()} DOI concerné(s) ===")
    if len(d):
        print(d[["doi", "source_file"]].to_string(index=False))

    bad_doi = work[work["doi"].ne("") & ~work["doi"].apply(lambda x: bool(DOI_VALID_RE.match(x)))]
    this_year = date.today().year
    bad_year = work[work["year"].notna() & ~work["year"].between(1900, this_year + 1)]
    print(f"\n=== Formats : DOI invalides = {len(bad_doi)} | années hors [1900, {this_year + 1}] = {len(bad_year)} ===")
    return rates


def export_and_verify(df: pd.DataFrame, out: Path) -> bool:
    """Écrit le CSV (UTF-8 avec BOM pour Excel) puis le relit et contrôle lignes, colonnes, clé et formats."""
    df.to_csv(out, index=False, encoding="utf-8-sig")
    back = pd.read_csv(out, encoding="utf-8-sig", dtype={"year": "Int64"}, keep_default_na=False, na_values=[""])
    checks = {
        "row count identique": len(back) == len(df),
        "colonnes du schéma présentes, dans l'ordre": list(back.columns[: len(SCHEMA_COLUMNS)]) == SCHEMA_COLUMNS,
        "source_file unique (1 ligne par article)": back["source_file"].is_unique,
        "year entier à 4 chiffres ou vide": bool(back["year"].dropna().between(1000, 9999).all()),
        "doi au format 10.xxxx/xxxxx ou vide": bool(back["doi"].dropna().apply(lambda x: bool(DOI_VALID_RE.match(x))).all()),
        "raw_text non perdu (aucune ligne lisible sans texte)": bool(
            back.loc[back["n_pages"].fillna(0) > 0, "raw_text"].notna().all()),
    }
    print(f"\n=== Relecture de {out.name} : {len(back)} lignes x {len(back.columns)} colonnes ===")
    for k, v in checks.items():
        print(f"  [{'OK' if v else 'ÉCHEC'}] {k}")
    return all(checks.values())


# ----------------------------------------------------------------------
# G. Audit manuel : échantillon à vérifier + calcul de la précision par éditeur x champ
# ----------------------------------------------------------------------
import random

AUDIT_VERDICTS = {"ok", "wrong", "missed", "absent"}
# ok     : la valeur extraite est correcte (comparée au PDF)
# wrong  : valeur extraite fausse ou incomplète (faux positif)
# missed : le champ existe dans le PDF mais le pipeline ne l'a pas trouvé (échec de détection)
# absent : le champ n'existe vraiment pas dans le papier (vide = correct ; non vide = faux positif)


def make_audit_sample(df: pd.DataFrame, out: Path, n_papers: int = 5, seed: int = 42) -> pd.DataFrame:
    """Échantillon stratifié par éditeur (tirage à tour de rôle pour couvrir un maximum d'éditeurs),
    au format long : une ligne par (article, champ) avec 'verdict' à remplir à la main."""
    work = df.copy()
    work["_pub"] = work["publisher"].replace("", "unknown")
    rng = random.Random(seed)
    pools = {p: g.index.tolist() for p, g in work.groupby("_pub")}
    for v in pools.values():
        rng.shuffle(v)
    chosen: list[int] = []
    target = min(n_papers, len(work))
    while len(chosen) < target:
        for p in sorted(pools):
            if pools[p] and len(chosen) < target:
                chosen.append(pools[p].pop())
    rows = []
    for i in sorted(chosen, key=lambda k: (work.at[k, "_pub"], work.at[k, "source_file"])):
        for f in FIELDS_TO_MEASURE:
            v = work.at[i, f]
            rows.append({"source_file": work.at[i, "source_file"], "publisher": work.at[i, "_pub"], "field": f,
                         "extracted": "" if pd.isna(v) or v == "" else str(v)[:300], "verdict": "", "comment": ""})
    sample = pd.DataFrame(rows)
    sample.to_csv(out, index=False, encoding="utf-8-sig")
    n_pub = sample["publisher"].nunique()
    print(f"Échantillon : {len(chosen)} articles, {n_pub} éditeur(s) -> {out}")
    if len(chosen) < 5 or n_pub < 3:
        print("ATTENTION : le TP demande au moins 5 articles et 3 éditeurs différents ; complète le corpus (dossier papers/).")
    print("Remplis la colonne 'verdict' avec : ok / wrong / missed / absent, puis lance --audit-score.")
    return sample


def score_audit(path: Path) -> pd.DataFrame:
    """Précision par éditeur x champ à partir du fichier rempli. Un champ 'absent' correctement vide compte juste ;
    'absent' mais rempli, 'wrong' et 'missed' comptent faux."""
    a = pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)
    a["verdict"] = a["verdict"].astype(str).str.strip().str.lower()
    todo = (~a["verdict"].isin(AUDIT_VERDICTS)).sum()
    if todo:
        print(f"ATTENTION : {todo} ligne(s) sans verdict valide ignorée(s) (valeurs permises : {sorted(AUDIT_VERDICTS)}).")
    b = a[a["verdict"].isin(AUDIT_VERDICTS)].copy()
    if b.empty:
        print("Aucun verdict rempli.")
        return b
    b["correct"] = b["verdict"].eq("ok") | (b["verdict"].eq("absent") & b["extracted"].eq(""))
    print(f"\n=== Audit : {b['source_file'].nunique()} article(s), {b['publisher'].nunique()} éditeur(s) ===")
    acc = b.pivot_table(index="publisher", columns="field", values="correct", aggfunc="mean").mul(100).round(0)
    print("\nPrécision (%) par éditeur x champ :")
    print(acc.to_string())
    print("\nErreurs par type :")
    print(b["verdict"].value_counts().to_string())
    errs = b[~b["correct"]][["source_file", "field", "verdict", "extracted", "comment"]]
    if len(errs):
        print("\nÀ expliquer dans le rapport (faux positifs / champs manqués) :")
        with pd.option_context("display.max_colwidth", 50, "display.width", 200):
            print(errs.to_string(index=False))
    return acc


ENGINE_MODE = "auto"   # "auto" : PyPDF2, puis pypdf si PyPDF2 a clairement perdu des sauts de ligne ; "pypdf2" : jamais de bascule


def _glue_score(text: str) -> int | None:
    """Nombre de mots (>= 7 lettres) que wordninja doit couper en deux : proxy des mots collés ('presentan').
    None si wordninja n'est pas installé."""
    try:
        import wordninja
    except ImportError:
        return None
    return sum(len(wordninja.split(w)) > 1 for w in re.findall(r"[A-Za-z]{7,}", text))


def _reextract_with_pypdf(pdf_path: Path, max_pages: int | None = None) -> list[str] | None:
    """Repli quand PyPDF2 colle les mots : pypdf (successeur de PyPDF2) gère mieux les espaces. Optionnel."""
    try:
        import pypdf
    except ImportError:
        return None
    try:
        with open(pdf_path, "rb") as fh:
            r = pypdf.PdfReader(fh)
            if r.is_encrypted:
                r.decrypt("")
            pages = r.pages if not max_pages else r.pages[:max_pages]
            return [clean_page_text(pg.extract_text() or "") for pg in pages]
    except Exception:  # noqa: BLE001
        return None


def run_layout_tests() -> None:
    """Mises en page reconstituées à partir des sorties réelles Elsevier (4 variantes) et MDPI."""
    # 1) Elsevier, une seule affiliation sans marqueur, mots-clés AVANT l'abstract collé ('ComputingABSTRACT')
    p = ("Multimodal cyber threat intelligence fusion for healthcare cybersecurity \nrisk assessment: A systematic review\n"
         "Oluseun Akeredolu*\n, Gregory Epiphaniou, Carsten Maple\n"
         "Secure Cyber Systems Research Group (SCSRG), WMG, University of Warwick, CV4 7AL, Coventry, United Kingdom\n"
         "ARTICLE INFO\nDataset link: https://osf.io/86bdg/\nKeywords:\nCybersecurity risk assessment\nCyber threat intelligence\n"
         "Edge ComputingABSTRACT Healthcare's digital transformation has drastically expanded its attack surface. " + "This review addresses the gap. " * 8 +
         "\n1.Introduction Healthcare delivery is undergoing a profound digital transformation\n*Corresponding author.\n"
         "E-mail address: Olu.Akeredolu@warwick.ac.uk (O. Akeredolu).")
    h = extract_header_fields([p], "elsevier", {})
    assert h["authors"] == "Oluseun Akeredolu; Gregory Epiphaniou; Carsten Maple", h["authors"]
    assert h["title"].startswith("Multimodal cyber threat") and h["title"].endswith("A systematic review"), h["title"]
    assert all("Warwick" in x["affiliations"][0] for x in h["author_affiliation_map"])
    kws, _ = extract_keywords([p])
    assert kws == ["Cybersecurity risk assessment", "Cyber threat intelligence", "Edge Computing"], kws
    a, src, _ = extract_abstract([p])
    assert a.startswith("Healthcare's digital") and "Introduction" not in a and src == "heading", a[:60]
    c = extract_corresponding(p, ["Oluseun Akeredolu"])
    assert c["corresponding_author"] == "Oluseun Akeredolu"
    # 2) Elsevier à deux affiliations 'a'/'b' collées aux noms, bandeau journal, 'A B S T R A C T'
    p = ("Engineering Applications of Artificial Intelligence 87 (2020) 103312\nContents lists available at ScienceDirect\n"
         "Engineering Applications of Artificial Intelligence\njournal homepage: www.elsevier.com/locate/engappai\n"
         "The application of machine learning techniques for driving behavior\n"
         "analysis: A conceptual framework and a systematic literature review✩\n"
         "Zouhair Elamrani Abou Elassada,∗, Hajar Mousannifa, Hassan Al Moatassimeb, Aimad Karkouchb\n"
         "aLISI Laboratory, Computer Science Department, FSSM, Cadi Ayyad University, Morocco\n"
         "bOSER Research Team, Computer Science Department, FSTG, Cadi Ayyad University, Morocco\n"
         "A R T I C L E I N F O\nKeywords:\nMachine learning\nA B S T R A C T\nDriving Behavior is complex. " + "More text here. " * 10)
    h = extract_header_fields([p], "elsevier", {})
    assert h["authors"] == "Zouhair Elamrani Abou Elassad; Hajar Mousannif; Hassan Al Moatassime; Aimad Karkouch", h["authors"]
    assert h["title"].endswith("systematic literature review"), h["title"]
    assert h["journal"] == "Engineering Applications of Artificial Intelligence"
    m = {x["author"]: x["markers"] for x in h["author_affiliation_map"]}
    assert m["Hajar Mousannif"] == ["a"] and m["Aimad Karkouch"] == ["b"], m
    assert extract_abstract([p])[0].startswith("Driving Behavior is complex")
    # 3) Elsevier sans espaces (extraction PyPDF2 défaillante) : noms recollés par CamelCase, signalé en note
    p = ("Knowledge-BasedSystems205(2020)106314\nContents lists available at ScienceDirect\nKnowledge-BasedSystems\n"
         "journal homepage: www.elsevier.com/locate/knosys\nAproactivedecisionsupportsystemforpredictingtrafficcrashevents:\n"
         "Acriticalanalysisofimbalancedclassdistribution\n"
         "ZouhairElamraniAbouElassada,∗,HajarMousannifa,HassanAlMoatassimeb\n"
         "aLISI Laboratory, Computer Science Department, FSSM, Cadi Ayyad University, Morocco\n"
         "bOSER Research Team, Computer Science Department, FSTG, Cadi Ayyad University, Morocco\n"
         "a r t i c l e i n f o\nKeywords:\nCrashprediction\nDrivingsimulatora b s t r a c t Real-timecrashprediction plays\n")
    h = extract_header_fields([p], "elsevier", {})
    assert h["authors"] == "Zouhair Elamrani Abou Elassad; Hajar Mousannif; Hassan Al Moatassime", h["authors"]
    assert h["journal"] == "Knowledge-Based Systems", h["journal"]
    assert "merged words" in " ".join(h["notes"]), h["notes"]
    assert extract_keywords([p])[0] == ["Crashprediction", "Drivingsimulator"], extract_keywords([p])
    # 4) Années sans espaces
    assert find_year("Receivedinrevisedform2July2020 Accepted22July2020 Availableonline25July2020")[0] == 2020
    # 5) Elsevier, une affiliation, titre collé après la ligne de licence
    p = ("Smart Agricultural Technology 7 (2024) 100425\nAvailable online 11 March 2024\n"
         "2772-3755/© 2024 The Authors. Published by Elsevier B.V. This is an open access article under the CC BY license "
         "( http://creativecommons.org/licenses/by/4.0/ ).The application of machine learning techniques for smart irrigation \n"
         "systems: A systematic literature review \nAbiadi Younes*, Zouhair Elamrani Abou Elassad , Othmane El Meslouhi , \n"
         "Dauha Elamrani Abou Elassad , Ed-dahbi Abdel Majid \n"
         "SARS Research Team, Computer Science Department, ENSAS, Cadi Ayyad University, Morocco \nARTICLE INFO \nKeywords: \nSmart irrigation \n")
    h = extract_header_fields([p], "elsevier", {})
    assert h["authors"].count(";") == 4 and "Ed-dahbi Abdel Majid" in h["authors"], h["authors"]
    assert h["title"] == "The application of machine learning techniques for smart irrigation systems: A systematic literature review", h["title"]
    assert all(x["affiliations"] and "ENSAS" in x["affiliations"][0] for x in h["author_affiliation_map"])
    # 6) MDPI : journal dans la ligne 'Citation', 'Correspondence:', affiliations numérotées, titre sous 'Article'
    p = ("Academic Editor: James C. L. Chow\nReceived: 7 July 2025\nPublished: 4 September 2025\n"
         "Citation: Marzoug, N.; Halab, K.; El\nMeslouhi, O.; Abou Elassad, Z.E.;\nAkhloufi, M.A. Quantum-Enhanced\n"
         "Dual-Backbone Architecture for Accurate Gastrointestinal Disease\nDetection Using Endoscopic Imaging.\n"
         "BioMedInformatics 2025 ,5, 51.\nhttps://doi.org/10.3390/\nbiomedinformatics5030051\n"
         "Copyright: © 2025 by the authors.\n(https://creativecommons.org/licenses/by/4.0/).\nArticle\n"
         "Quantum-Enhanced Dual-Backbone Architecture for Accurate Gastrointestinal Disease Detection Using Endoscopic Imaging\n"
         "Nesrine Marzoug 1,*, Khaoula Halab 2, Othmane El Meslouhi 3, Zouhair Elamrani Abou Elassad 3 and Moulay A. Akhloufi 1\n"
         "1 Perception, Robotics, and Intelligent Machines Research Group (PRIME), Université de Moncton, Moncton, NB E1A 3E9, Canada\n"
         "2 Laboratory X, Cadi Ayyad University, Marrakech, Morocco\n3 Laboratory of Y, Cadi Ayyad University, Morocco\n"
         "* Correspondence: moulay.akhloufi@umoncton.ca\nAbstract: Background: Quantum machine learning. " + "More. " * 12)
    h = extract_header_fields([p], "mdpi", {})
    assert h["journal"] == "BioMedInformatics" and h["publisher"] == "MDPI" and h["publisher_source"].startswith("doi prefix"), (h["journal"], h["publisher_source"])
    assert h["authors"] == "Nesrine Marzoug; Khaoula Halab; Othmane El Meslouhi; Zouhair Elamrani Abou Elassad; Moulay A. Akhloufi", h["authors"]
    assert h["title"].startswith("Quantum-Enhanced Dual-Backbone") and "Article" not in h["title"], h["title"]
    m = {x["author"]: x["markers"] for x in h["author_affiliation_map"]}
    assert m["Nesrine Marzoug"] == ["1"] and m["Othmane El Meslouhi"] == ["3"], m
    c = extract_corresponding(p, [n for n in h["authors"].split("; ")])
    assert c["corresponding_author"] == "Moulay A. Akhloufi" and c["corresponding_email"] == "moulay.akhloufi@umoncton.ca", c
    # 7) Auteurs du dictionnaire PDF : acceptés seulement s'ils figurent sur la page 1
    assert _meta_authors({"meta_author": "Naima Goubraim, Hajar Mousannif and Mohamed Ameksa"},
                         "Naima Goubraim 1,*, Hajar Mousannif 2 and Mohamed Ameksa 3") == ["Naima Goubraim", "Hajar Mousannif", "Mohamed Ameksa"]
    assert _meta_authors({"meta_author": "John Doe"}, "Naima Goubraim") == []
    # 8) Texte RÉEL de la page 1 (MDPI, BioMedInformatics) : titre sur 2 lignes en Title Case, marqueurs collés,
    #    emails d'auteurs mêlés aux affiliations, 'Correspondence:'
    real = 'Academic Editor: James C. L. Chow\nReceived: 7 July 2025\nRevised: 14 August 2025\nAccepted: 29 August 2025\nPublished: 4 September 2025\nCitation: Marzoug, N.; Halab, K.; El\nMeslouhi, O.; Abou Elassad, Z.E.;\nAkhloufi, M.A. Quantum-Enhanced\nDual-Backbone Architecture for\nAccurate Gastrointestinal Disease\nDetection Using Endoscopic Imaging.\nBioMedInformatics 2025 ,5, 51.\nhttps://doi.org/10.3390/\nbiomedinformatics5030051\nCopyright: © 2025 by the authors.\nLicensee MDPI, Basel, Switzerland.\nThis article is an open access article\ndistributed under the terms and\nconditions of the Creative Commons\nAttribution (CC BY) license\n(https://creativecommons.org/\nlicenses/by/4.0/).\nArticle\nQuantum-Enhanced Dual-Backbone Architecture for Accurate\nGastrointestinal Disease Detection Using Endoscopic Imaging\nNabil Marzoug1\n, Khidhr Halab1\n, Othmane El Meslouhi2\n, Zouhair Elamrani Abou Elassad3\nand Moulay A. Akhloufi1,*\n1Perception, Robotics, and Intelligent Machines (PRIME), Department of Computer Science, Université de\nMoncton, Moncton, NB E1A 3E9, Canada; emn3789@umoncton.ca (N.M.); ekh3790@umoncton.ca (K.H.)\n2LMPEQ Laboratory, National School of Applied Sciences, Cadi Ayyad University, Safi 46000, Morocco;\nothmane.elmeslouhi@uca.ac.ma\n3LISI Laboratory, Faculty of Sciences Semlalia, Cadi Ayyad University, Marrakech 40000, Morocco;\nz.elamrani@uca.ac.ma\n*Correspondence: moulay.akhloufi@umoncton.ca\nAbstract\nBackground: Quantum machine learning (QML) holds significant promise for advancing medical image classification. However, its practical application to large-scale, highresolution datasets is constrained by the limited number of qubits and the inherent noise\nin current quantum hardware. Methods: In this study, we propose the Fused Quantum\nDual-Backbone Network (FQDN), a novel hybrid architecture that integrates classical convolutional neural networks (CNNs) with quantum circuits. This design is optimized for the\nnoisy intermediate-scale quantum (NISQ), enabling efficient computation despite hardware\nlimitations. We evaluate FQDN on the task of gastrointestinal (GI) disease classification\nusing wireless capsule endoscopy (WCE) images. Results: The proposed model achieves a\nsubstantial reduction in parameter complexity, with a 29.04% decrease in total parameters\nand a 94.44% reduction in trainable parameters, while outperforming its classical counterpart. FQDN achieves an accuracy of 95.80% on the validation set and 95.42% on the test\nset.Conclusions: These results demonstrate the potential of QML to enhance diagnostic\naccuracy in medical imaging.\nKeywords: endoscopy images; quantum machine learning; models fusion; classification\n1. Introduction\nArtificial intelligence (AI) is currently playing a major role in the field of computer\nvision. It has helped so much in advancing medical imaging thanks to machine (ML) and\ndeep learning (DL) [ 1,2].\nBioMedInformatics 2025 ,5, 51 https://doi.org/10.3390/biomedinformatics5030051\n'
    h = extract_header_fields([real], "MDPI", {})
    assert h["authors"] == ("Nabil Marzoug; Khidhr Halab; Othmane El Meslouhi; Zouhair Elamrani Abou Elassad; "
                            "Moulay A. Akhloufi"), h["authors"]
    assert h["title"] == ("Quantum-Enhanced Dual-Backbone Architecture for Accurate "
                          "Gastrointestinal Disease Detection Using Endoscopic Imaging"), h["title"]
    assert "emn3789" not in h["affiliations"] and "Moncton, Moncton, NB E1A 3E9, Canada" in h["affiliations"], h["affiliations"]
    assert ";;" not in h["affiliations"]
    e = extract_content_fields([real], h["authors"].split("; "))
    assert e["corresponding_author"] == "Moulay A. Akhloufi" and e["abstract_n_words"] > 100
    assert e["keywords"] == "endoscopy images; quantum machine learning; models fusion; classification"
    # 9) Texte RÉEL Elsevier (Knowledge-Based Systems) : mots collés, 'a b s t r a c t' collé, © avant l'introduction
    real = 'Knowledge-BasedSystems205(2020)106314\nContents lists available at ScienceDirect\nKnowledge-BasedSystems\njournal homepage: www.elsevier.com/locate/knosys\nAproactivedecisionsupportsystemforpredictingtrafficcrashevents:\nAcriticalanalysisofimbalancedclassdistribution\nZouhairElamraniAbouElassada,∗,HajarMousannifa,HassanAlMoatassimeb\naLISI Laboratory, Computer Science Department, FSSM, Cadi Ayyad University, Morocco\nbOSER Research Team, Computer Science Department, FSTG, Cadi Ayyad University, Morocco\na r t i c l e i n f o\nArticle history:\nReceived30January2020\nReceivedinrevisedform2July2020\nAccepted22July2020\nAvailableonline25July2020\nKeywords:\nCrashprediction\nProactivedecisionsupportsystem\nMachinelearning\nClass-imbalance\nDrivingsimulatora b s t r a c t\nReal-timecrashpredictionplaysakeyroleinenhancingtrafficsafetyaswellasmitigatingdisruptions\nto road users. The further improvements of predictability require the systemic analysis of crash\nlikelihoodwithinthedriver–vehicle–environmenttriptych.Thisstudypresentsaproactivedecision\nsupportsystemthatcanpredictcrasheventsbasedonvehiclekinematics,driverinputs,roadway\ngeometric features and real-time weather data. Modeling approaches that rely on Random forest,\nSupport Vector Machine and Multilayer Perceptron machine learning techniques were applied to\nestablishefficientcrashpredictions.Moreover,crasheventsaregenerallyunexpectedandoccurrarely,\nthusclassificationresultscanyielddeceivinglyhighpredictionperformancewhichareusuallydriven\nby the majority class at the expense of having poor performance on the crucial minority class.\nTherefore,thispaperattemptstoaddtothecurrentknowledgebyinvestigatingcrashlikelihoodbased\noncompareddifferentdatabalancingtechniquestoimprovethepredictiveperformancethroughthree\nbalancingtechniques:over-sampling,under-samplingandsyntheticminorityover-sampling(SMOTE).\nThehighestperformanceshavebeenacquiredusingSMOTEstrategyasMLPachieveda94.5%precision,\n94.2%f1-score,93.7%AUCand95.3%recall,whileSVMachieveda91.5%g-mean.Furthermore,results\nindicatedthatmorethan62%oftotalcrasheshavebeenreportedindownhillsandcurveddownhills,\nand44%ofallcrashinstanceshavebeenreportedduringbothsnowandrainweatherpatterns.Overall,\nthefindingshighlightedthesignificanceoftheexplanatoryvariablesassociatedwithpotentialcrash\neventsandcansuggesttodecision-makersasafeandcrediblesystemforenhancingtrafficsafety.\n©2020PublishedbyElsevierB.V.\n1. Introduction\nTrafficaccidentsareoneofthemostseriousandthreatening\nproblemsthatencounterssocietiesnowadays,havingadetrimentalinfluencebothonapersonandcommunitylevel,resulting\n∗Correspondingauthor.\nE-mail address: z.elamrani@uca.ma(Z.ElamraniAbouElassad).forcrashcollisionsforecastingandproactivesafetyanalysisis\nhttps://doi.org/10.1016/j.knosys.2020.106314\n0950-7051/ ©2020PublishedbyElsevierB.V.\n'
    h = extract_header_fields([real], "Elsevier", {})
    assert h["authors"] == "Zouhair Elamrani Abou Elassad; Hajar Mousannif; Hassan Al Moatassime", h["authors"]
    assert h["journal"] == "Knowledge-Based Systems" and find_year(real)[0] == 2020
    e = extract_content_fields([real], h["authors"].split("; "))
    assert e["corresponding_author"] == "Zouhair Elamrani Abou Elassad" and e["corresponding_email"] == "z.elamrani@uca.ma", e
    assert e["abstract"].startswith("Real-time crash prediction") and "©" not in e["abstract"], e["abstract"][:60]
    assert e["keywords"].split("; ")[:3] == ["Crash prediction", "Proactive decision support system", "Machine learning"], e["keywords"]
    # 10) Texte RÉEL MDPI (Safety) : marqueurs '1,2' répartis sur deux lignes, 'Correspondence:' sans nom
    real = 'Academic Editor: Raphael Grzebieta\nReceived: 29 September 2025\nRevised: 26 November 2025\nAccepted: 27 November 2025\nPublished: 9 December 2025\nCitation: Goubraim, N.; Elassad,\nZ.E.A.; Mousannif, H.; Ameksa, M.\nBoosting Traffic Crash Prediction\nPerformance with Ensemble\nTechniques and Hyperparameter\nTuning. Safety 2025 ,11, 121. https://\ndoi.org/10.3390/safety11040121\nCopyright: © 2025 by the authors.\nLicensee MDPI, Basel, Switzerland.\nThis article is an open access article\ndistributed under the terms and\nconditions of the Creative Commons\nAttribution (CC BY) license\n(https://creativecommons.org/\nlicenses/by/4.0/).\nArticle\nBoosting Traffic Crash Prediction Performance with Ensemble\nTechniques and Hyperparameter T uning\nNaima Goubraim1,*\n, Zouhair Elamrani Abou Elassad1,2\n, Hajar Mousannif1\nand Mohamed Ameksa1\n1LISI Laboratory, Faculty of Science Semlalia, Cadi Ayyad University, Marrakesh 40000, Morocco\n2Data Science Lab, Faculty of Science and Information Technology, Daffodil International University,\nBirulia 1216, Bangladesh\n*Correspondence: n.goubraim.ced@uca.ac.ma\nAbstract\nRoad traffic crashes are a major global challenge, resulting in significant loss of life, economic burden, and societal impact. This study seeks to enhance the precision of traffic\naccident prediction using advanced machine learning techniques. This study employs an ensemble learning approach combining the Random Forest, the Bagging Classifier (Bootstrap\nAggregating), the Extreme Gradient Boosting (XGBoost) and the Light Gradient Boosting\nMachine (LightGBM) algorithms.\nKeywords: traffic crash prediction; machine learning; optimization\n1. Introduction\n1.1. Problem Definition\n'
    h = extract_header_fields([real], "MDPI", {})
    assert h["authors"] == "Naima Goubraim; Zouhair Elamrani Abou Elassad; Hajar Mousannif; Mohamed Ameksa", h["authors"]
    assert {x["author"]: x["markers"] for x in h["author_affiliation_map"]}["Zouhair Elamrani Abou Elassad"] == ["1", "2"]
    e = extract_content_fields([real], h["authors"].split("; "))
    assert e["corresponding_author"] == "Naima Goubraim", e
    # 11) Texte RÉEL Elsevier (Smart Agricultural Technology) : 'ABSTRACT' collé en fin de ligne après le dernier mot-clé
    real = ("Smart Agricultural Technology 7 (2024) 100425\nAvailable online 11 March 2024\n" +
            "SARS Research Team, Computer Science Department, ENSAS, Cadi Ayyad University, Morocco \n" + "ARTICLE INFO \nKeywords: \nSmart irrigation system \nMachine learning \nSystematic literature review ABSTRACT \nSmart Irrigation System is a complex concept used to control, monitor and automate the irrigation of yields by \nintegrating artificial intelligence techniques such as Machine Learning strategies. SIS has endorsed various \nmachine learning models. However, there has been no attempt to analyze the empirical evidence on ML models \nin a systematic way. Moreover, ML based SIS often face problems and raise questions that must be resolved. \nTo this end, and based on the outcomes obtained in this work, future guidelines have been provided to \nthe major contributions and challenges in the state-of-the-art research. \n1.Introduction \nThe world knows emergency problems")
    assert extract_keywords([real])[0] == ["Smart irrigation system", "Machine learning", "Systematic literature review"], extract_keywords([real])
    a, src, _ = extract_abstract([real])
    assert a.startswith("Smart Irrigation System is a complex concept") and a.endswith("state-of-the-art research.") and src == "heading", (a[:50], a[-40:])
    # 12) Texte RÉEL Springer (LNCS) : auteur correspondant = symbole enveloppe '(&)', emails sur la ligne d'affiliation,
    #     mots-clés séparés par '/C1', revue = ligne '(Ed.): AI2SD 2018, AISC 915, pp.', année dans '© Springer ... 2019'
    for real in ('Understanding Driving Behavior:\nMeasurement, Modeling and Analysis\nZouhair Elamrani Abou Elassad(&)and Hajar Mousannif\nLISI Laboratory, Cadi Ayyad University, Marrakesh, Morocco\nz.elamrani@uca.ma, mousannif@uca.ac.ma\nAbstract. Human factors contribute in the manifestation of 95% of all\naccidents; recently there has been a research emphasis on driving behavior\nestablished as an outcome of individual actions as well as psychophysical val-ues. This paper pursues the guidelines of systematic literature reviews to presentan unbiased survey of the existing research on driving behavior in line with the\npsychophysical state as well as the behavioral operations of the driver and to\ndevelop unconventional taxonomies based upon the nature of the conductedstudy, measurement patterns and supervision motives underlying the detection\nand prediction models of driving behavior. A discussion on each classi fication is\nprovided with a focus on the dominant mechanisms thought to be involved. Theproposed overview gives insights into the scope of the problem and paves the\nway for grasping the major contributions and shortcomings in the state-of-the-art\nresearch.\nKeywords: Driving behavior\n/C1Driving measures /C1Driving studies /C1Detection\nmodels /C1Prediction models\n1 Introduction\nThe World Health Organization stated that 1.3 million people die each year and tens of\nmillions are injured on the world ’s roads [ 1]. In Morocco, an average of 10 civilians are\nkilled and another 33 are seriously wounded every day [ 2]. Many studies have been\nconducted to identify the causes of traf fic road crashes. Based on the study of 2041\ntraffic accidents conducted by [ 3], it was inferred that human factors took part in the\nmanifestation of 95% of all accidents. In [ 4], it was depicted that in three out of five\ncrashes driver-related behavioral factors were the cause of motor vehicle accidents.Hence, it becomes crucial to study the driver behavior and attitudes that may lead todangerous outcomes.\nThe psychophysical state aspects along with the behavioral actions of the driver are\nconsidered to be key components to enhance traf fice fficiency and to mitigate hazards\nof accidents threatening not only the driver ’s safety, but also the safety of other road\nusers. In this direction, it is substantial to be able to detect driver ’s state and behavior in\norder to assess the driving risk-level to avoid dangerous situations from happening. In\ncontrast, anticipating such attitudes could prevent critical conditions even before theyoccur. The literature on detection and prediction of the driver behavior shows a variety\n©Springer Nature Switzerland AG 2019\nM. Ezziyyani (Ed.): AI2SD 2018, AISC 915, pp. 452 –464, 2019.\nhttps://doi.org/10.1007/978-3-030-11928-7_41', 'Understanding Driving Behavior:\nMeasurement, Modeling and Analysis\nZouhair Elamrani Abou Elassad (&) and Hajar Mousannif\nLISI Laboratory, Cadi Ayyad University, Marrakesh, Morocco\nz.elamrani@uca.ma, mousannif@uca.ac.ma\nAbstract. Human factors contribute in the manifestation of 95% of all\naccidents; recently there has been a research emphasis on driving behavior\nestablished as an outcome of individual actions as well as psychophysical values. This paper pursues the guidelines of systematic literature reviews to present\nan unbiased survey of the existing research on driving behavior in line with the\npsychophysical state as well as the behavioral operations of the driver and to\ndevelop unconventional taxonomies based upon the nature of the conducted\nstudy, measurement patterns and supervision motives underlying the detection\nand prediction models of driving behavior. A discussion on each classi fication is\nprovided with a focus on the dominant mechanisms thought to be involved. The\nproposed overview gives insights into the scope of the problem and paves the\nway for grasping the major contributions and shortcomings in the state-of-the-art\nresearch.\nKeywords: Driving behavior\n/C1Driving measures /C1Driving studies /C1Detection\nmodels /C1Prediction models\n1 Introduction\nThe World Health Organization stated that 1.3 million people die each year and tens of\nmillions are injured on the world ’s roads [ 1]. In Morocco, an average of 10 civilians are\nkilled and another 33 are seriously wounded every day [ 2]. Many studies have been\nconducted to identify the causes of traf fic road crashes. Based on the study of 2041\ntraffic accidents conducted by [ 3], it was inferred that human factors took part in the\nmanifestation of 95% of all accidents. In [ 4], it was depicted that in three out of five\ncrashes driver-related behavioral factors were the cause of motor vehicle accidents.\nHence, it becomes crucial to study the driver behavior and attitudes that may lead to\ndangerous outcomes.\nThe psychophysical state aspects along with the behavioral actions of the driver are\nconsidered to be key components to enhance traf fice f ficiency and to mitigate hazards\nof accidents threatening not only the driver ’s safety, but also the safety of other road\nusers. In this direction, it is substantial to be able to detect driver ’s state and behavior in\norder to assess the driving risk-level to avoid dangerous situations from happening. In\ncontrast, anticipating such attitudes could prevent critical conditions even before they\noccur. The literature on detection and prediction of the driver behavior shows a variety\n© Springer Nature Switzerland AG 2019\nM. Ezziyyani (Ed.): AI2SD 2018, AISC 915, pp. 452 –464, 2019.\nhttps://doi.org/10.1007/978-3-030-11928-7_41'):     # 1) sortie PyPDF2 (sauts de ligne perdus) 2) sortie pypdf
        h = extract_header_fields([real], "unknown", {})
        assert h["authors"] == "Zouhair Elamrani Abou Elassad; Hajar Mousannif", h["authors"]
        assert h["corresponding_marked"] == ["Zouhair Elamrani Abou Elassad"], h["corresponding_marked"]
        assert h["journal"] == "AI2SD 2018, AISC 915" and h["publisher"] == "Springer", (h["journal"], h["publisher"])
        assert "folder says" not in " ".join(h["notes"]) and "not parsed" not in " ".join(h["notes"]), h["notes"]
        e = extract_content_fields([real], h["authors"].split("; "), h["corresponding_marked"])
        assert e["corresponding_author"] == "Zouhair Elamrani Abou Elassad" and e["corresponding_email"] == "z.elamrani@uca.ma", e
        assert e["keywords"] == "Driving behavior; Driving measures; Driving studies; Detection models; Prediction models", e["keywords"]
        assert e["abstract"].startswith("Human factors contribute") and e["abstract"].endswith("state-of-the-art research."), e["abstract"][-40:]
        assert find_year(real)[0] == 2019
    # 13) Texte RÉEL Taylor & Francis : page de couverture éditeur, marqueurs 'a,b' en début de ligne, affiliations
    #     'aSARS ...; bData ...; cPRIME ...', titre du dictionnaire PDF tronqué, 'F1-score.ARTICLE HISTORY', ligne CONTACT
    cover, page2 = 'Full Terms & Conditions of access and use can be found at\nhttps://www.tandfonline.com/action/journalInformation?journalCode=ytrl20\nTransportation Letters\nThe International Journal of Transportation Research\nISSN: (Print) (Online) Journal homepage: www.tandfonline.com/journals/ytrl20\nA human-in-the-loop ensemble fusion framework\nfor road crash prediction: coping with imbalanced\nheterogeneous data from the driver-vehicleenvironment system\nDauha Elamrani Abou Elassad, Zouhair Elamrani Abou Elassad, Abdel Majid\nEd-Dahbi, Othmane El Meslouhi, Mustapha Kardouchi, Moulay Akhloufi &\nNusrat Jahan\nTo cite this article: Dauha Elamrani Abou Elassad, Zouhair Elamrani Abou Elassad, Abdel Majid\nEd-Dahbi, Othmane El Meslouhi, Mustapha Kardouchi, Moulay Akhloufi & Nusrat Jahan (03 Sep\n2024): A human-in-the-loop ensemble fusion framework for road crash prediction: coping with\nimbalanced heterogeneous data from the driver-vehicle-environment system, Transportation\nLetters, DOI: 10.1080/19427867.2024.2392063\nTo link to this article: https://doi.org/10.1080/19427867.2024.2392063\nPublished online: 03 Sep 2024.\nSubmit your article to this journal \nView related articles \nView Crossmark data', 'A human-in-the-loop ensemble fusion framework for road crash prediction: coping \nwith imbalanced heterogeneous data from the driver-vehicle-environment system\nDauha Elamrani Abou Elassada, Zouhair Elamrani Abou Elassad\na,b, Abdel Majid Ed-Dahbia, Othmane El Meslouhia, \nMustapha Kardouchic, Moulay Akhloufic and Nusrat Jahanb\naSARS Research Team, Computer Science Department, ENSAS, Cadi Ayyad University, Marrakesh, Morocco; bData Science Laboratory, Information \nTechnology & Management Department, Daffodil International University, Birulia, Bangladesh; cPRIME Laboratory, Computer Science Department, \nMoncton University, Moncton, Canada\nABSTRACT\nRoad accidents are an inevitable aspect of daily life, and predicting crashes is crucial for minimizing \ndisruptions and advancing intelligent transportation technologies. This study aims to design an ensemble \nfusion decision system using various base classifiers and a meta-classifier to improve crash prediction \nefficiency within the driver-vehicle-environment system. We adopted a data-driven strategy to analyze \nfour categories of features—driver demographics, vehicle telemetry, driver inputs, and environmental \nconditions—collected from a driving simulator. Optimized modeling strategies using AdaBoost, XGBoost, \nGBM, LightGBM, and CatBoost were implemented. Moreover, statistical logit models were also used to assess \nthe likelihood of crashes and the correlations among key variables. Furthermore, three resampling strategies, \nSMOTE-TL, SMOTE-ENN, and ADASYN, were employed to address class imbalance. The best performance was \nachieved with GBM, XGBoost, and AdaBoost as base classifiers, SMOTE-TL for balancing, and CatBoost as the \nmeta-classifier, with 89.78% precision, 95.69% recall, and 92.64% F1-score.ARTICLE HISTORY \nReceived 11 April 2023 \nAccepted 9 August 2024 \nKEYWORDS \nCrash prediction; machine \nlearning; data heterogeneity; \nfusion framework; balancing \ntechniques\nIntroduction\nIn spite of ongoing improvements made in the area of traffic safety \ntechnology throughout recent decades, road crashes continue to \nremain one of the leading causes of death and injury across the \nCONTACT Dauha Elamrani Abou Elassad \n d.abouelassad@gmail.com \n SARS Research Team, Computer Science Department, ENSAS, Cadi Ayyad University, Route '
    pages = [cover, page2]
    assert is_cover_page(cover) and structural_pages(pages) == [page2]
    h = extract_header_fields(pages, "unknown", {"meta_title": "A human-in-the-loop ensemble fusion framework for road crash prediction: coping with imbalanced hete", "meta_trust": "consistent"})
    assert h["journal"] == "Transportation Letters" and h["publisher"] == "Taylor & Francis", (h["journal"], h["publisher"])
    assert h["authors"].split("; ") == ["Dauha Elamrani Abou Elassad", "Zouhair Elamrani Abou Elassad", "Abdel Majid Ed-Dahbi",
                                        "Othmane El Meslouhi", "Mustapha Kardouchi", "Moulay Akhloufi", "Nusrat Jahan"], h["authors"]
    assert h["title"].endswith("driver-vehicle-environment system") and "truncated" in h["title_source"], h["title"]
    m = {x["author"]: x["markers"] for x in h["author_affiliation_map"]}
    assert m["Zouhair Elamrani Abou Elassad"] == ["a", "b"] and m["Nusrat Jahan"] == ["b"] and m["Moulay Akhloufi"] == ["c"], m
    assert h["affiliations"].count("[") == 3 and "Moncton University, Moncton, Canada" in h["affiliations"], h["affiliations"]
    e = extract_content_fields(pages, h["authors"].split("; "), h["corresponding_marked"])
    assert e["corresponding_author"] == "Dauha Elamrani Abou Elassad" and e["corresponding_email"] == "d.abouelassad@gmail.com", e
    assert e["keywords"] == "Crash prediction; machine learning; data heterogeneity; fusion framework; balancing techniques", e["keywords"]
    assert e["abstract"].startswith("Road accidents are an inevitable") and e["abstract"].endswith("92.64% F1-score."), e["abstract"][-40:]
    assert find_year(front_text(pages))[0] == 2024
    print("OK : tous les tests de mises en page (Elsevier, MDPI, Springer, Taylor & Francis) passent.")


def run_fix_tests() -> None:
    """Tests des corrections : garde-fou du titre de mise en page, tableau des taux d'extraction."""
    # Cas réels vus dans papers_dataset.csv : le « titre » de mise en page était le nom de la revue (Elsevier)
    for journal in ["Computers & Security", "Knowledge-Based Systems", "Engineering Applications of Artificial Intelligence",
                    "Smart Agricultural Technology"]:
        assert sane_layout_title(journal, journal, "Elsevier") == "", journal
    assert sane_layout_title("ScienceDirect", "Computers & Security", "Elsevier") == ""
    assert sane_layout_title("Elsevier", "", "Elsevier") == ""
    # un vrai titre est conservé, même s'il contient un mot de la revue ou si journal/éditeur sont inconnus
    t = "A Systematic Literature Review on AI-Based Methods and Challenges in Detecting Zero-Day Attacks"
    assert sane_layout_title(t, "IEEE Access", "IEEE") == t
    assert sane_layout_title("Safety assessment of autonomous vehicles", "Safety", "MDPI") == "Safety assessment of autonomous vehicles"
    assert sane_layout_title(t, "", "") == t and sane_layout_title("", "x", "y") == ""

    df = pd.DataFrame({f: ["x", "x", ""] for f in FIELDS_TO_MEASURE})
    df["publisher"] = ["IEEE", "IEEE", ""]
    df["abstract"] = ["a", "", ""]
    r = extraction_rates(df)
    assert "publisher" not in r.columns and r.index.name == "publisher", (list(r.columns), r.index.name)
    assert list(r.index) == ["IEEE", "unknown"] and r.loc["IEEE", "n_papers"] == 2
    assert r.loc["IEEE", "abstract"] == 50 and r.loc["IEEE", "title"] == 100 and r.loc["unknown", "title"] == 0
    assert extraction_rates(df.iloc[0:0]).empty
    # fusion règles / mise en page (remplace l'ancienne fusion GROBID, qui ne gérait que le titre)
    lay = "Understanding Driving Behavior: Measurement, Modeling and Analysis"
    assert merge_layout_title("Understanding Driving", "title block", lay)[1].startswith("page layout (rules title was truncated")
    assert merge_layout_title("", "none", lay)[0] == lay                                          # règles vides -> mise en page
    assert merge_layout_title("UnderstandingDrivingBehavior: Measurement, Modeling and Analysis", "x", lay, merged_words=True)[0] == lay
    assert merge_layout_title(lay, "title block", lay) == (lay, "title block", [])                # identiques : rien à signaler
    assert merge_layout_title(lay, "title block", "")[0] == lay                                   # pas de titre de mise en page
    t, src, notes = merge_layout_title("A study of metadata extraction", "title block", "Totally unrelated heading text")
    assert t == "A study of metadata extraction" and notes and notes[0].startswith("title differs between rules and layout")
    print("OK : garde-fou titre de mise en page + fusion du titre + taux d'extraction.")


def write_excel_safe(df: pd.DataFrame, rates, path: Path) -> Path:
    """Écrit le classeur Excel. Si le fichier est verrouillé (ouvert dans Excel), écrit à côté un fichier horodaté
    au lieu de planter, et le dit."""
    from datetime import datetime
    try:
        enr.write_excel(df, rates, path)
        return path
    except PermissionError:
        alt = path.with_name(f"{path.stem}_{datetime.now():%H%M%S}{path.suffix}")
        enr.write_excel(df, rates, alt)
        print(f"ATTENTION : {path.name} est ouvert dans Excel (verrouillé) : classeur écrit sous un autre nom.")
        return alt


def main() -> None:
    ap = argparse.ArgumentParser(description="Pipeline articles -> dataset")
    ap.add_argument("--root", default="papers", help="dossier racine du corpus")
    ap.add_argument("--test-regex", action="store_true", help="lance les tests des regex (étape C) et quitte")
    ap.add_argument("--build", action="store_true", help="étape F : construit le dataset, contrôle la qualité, exporte le CSV")
    ap.add_argument("--out", default="papers_dataset.csv", help="fichier CSV de sortie (avec --build)")
    ap.add_argument("--raw-pages", type=int, default=3, help="nombre de pages gardées dans raw_text (0 = toutes)")
    ap.add_argument("--audit-sample", type=int, metavar="N", help="étape G : écrit audit_sample.csv (N articles, stratifié par éditeur)")
    ap.add_argument("--audit-score", metavar="FICHIER", help="étape G : calcule la précision à partir du fichier d'audit rempli")
    ap.add_argument("--show-page1", metavar="PDF", help="affiche le texte brut de la page 1 d'un PDF (pour diagnostiquer une mise en page)")
    ap.add_argument("--engine", choices=["auto", "pypdf2"], default="auto",
                    help="auto : PyPDF2 puis pypdf si PyPDF2 perd des sauts de ligne ; pypdf2 : PyPDF2 uniquement")
    ap.add_argument("--ocr", choices=["auto", "off"], default="auto", help="OCR Tesseract des pages sans texte")
    ap.add_argument("--xlsx", metavar="FICHIER", default=None, help="avec --build : écrit aussi un classeur Excel")
    ap.add_argument("--manifest", default="data/collection_manifest.csv",
                    help="journal de collecte utilisé pour relier un PDF à ses métadonnées OpenAlex")
    ap.add_argument("--metadata-cache", default="data/openalex_metadata_cache.json",
                    help="cache local OpenAlex/Crossref (évite de répéter les requêtes)")
    ap.add_argument("--metadata-fallback", choices=["openalex", "off"], default="openalex",
                    help="complète les champs PDF vides avec le manifeste, OpenAlex et Crossref, ou désactive ce complément")
    ap.add_argument("--nlp", action="store_true", help="comparaison optionnelle spaCy / NLTK (nécessite ces bibliothèques)")
    args = ap.parse_args()

    global ENGINE_MODE, OCR_MODE
    ENGINE_MODE, OCR_MODE = args.engine, args.ocr

    if args.test_regex:
        run_regex_tests()
        run_header_tests()
        run_content_tests()
        run_layout_tests()
        run_fix_tests()
        return

    if args.nlp:
        run_nlp_report(Path(args.root))
        return

    if args.show_page1:
        c = extract_pdf_content(Path(args.show_page1), max_pages=1)
        print(c.pages[0] if c.pages else f"(aucun texte) {c.notes}")
        return

    if args.audit_score:
        score_audit(Path(args.audit_score))
        return

    if args.audit_sample:
        make_audit_sample(
            build_dataset(
                Path(args.root), args.raw_pages, args.metadata_fallback,
                Path(args.manifest), Path(args.metadata_cache),
            ),
            Path("audit_sample.csv"),
            args.audit_sample,
        )
        return

    if args.build:
        df = build_dataset(
            Path(args.root), args.raw_pages, args.metadata_fallback,
            Path(args.manifest), Path(args.metadata_cache),
        )
        rates = quality_report(df)
        try:
            ok = export_and_verify(df, Path(args.out))
        except PermissionError:
            print(f"\nERREUR : impossible d'écrire {args.out} (ouvert dans Excel ? ferme-le puis relance la commande).")
            return
        if args.xlsx:
            if enr is None:
                print("Excel : module enrichers.py introuvable.")
            else:
                print(f"Excel écrit : {write_excel_safe(df, rates, Path(args.xlsx))}")
        print("\nExport terminé." if ok else "\nExport terminé AVEC ÉCHECS de contrôle (voir ci-dessus).")
        return

    all_files, pdf_df = inspect_corpus(Path(args.root))
    report_corpus(all_files, pdf_df)

    print("\n=== Étape B : texte et métadonnées PDF ===")
    summary = inspect_text_extraction(Path(args.root))
    with pd.option_context("display.max_colwidth", 60, "display.width", 200):
        print(summary.drop(columns=["notes"]).to_string(index=False))
    print("\nNotes :")
    for _, r in summary.iterrows():
        print(f"  {r['source_file']}: {r['notes'] or 'RAS'}")

    print("\n=== Étape C : regex appliquées à chaque article ===")
    for p in sorted(Path(args.root).rglob("*.pdf")):
        c = extract_pdf_content(p)
        if not c.readable:
            continue
        doi, doi_note = find_article_doi(c.pages)
        year, year_cue = find_year(c.pages[0])
        a, k = split_abstract_region(c.pages[0])
        print(f"\n{p.name}")
        print(f"  doi    : {doi or '-'}  ({doi_note})")
        print(f"  year   : {year}  (cue: {year_cue})")
        print(f"  emails : {find_emails(c.pages[0])}")
        print(f"  abstract heading: {'found' if a else 'NOT found'} | keywords heading: {'found' if k else 'NOT found'}")

        h = extract_header_fields(c.pages, infer_publisher_from_path(p, Path(args.root)), c.metadata)
        print("  -- Étape D --")
        print(f"  publisher : {h['publisher']}  (via {h['publisher_source']})")
        print(f"  journal   : {h['journal']}  (via {h['journal_source']})")
        print(f"  title     : {h['title']}  (via {h['title_source']})")
        print(f"  authors   : {h['authors']}")
        for item in h["author_affiliation_map"]:
            print(f"     {item['author']} {item['markers']} -> {item['affiliations']}")
        print(f"  notes     : {h['notes'] or 'RAS'}")

        authors_list = [a for a in h["authors"].split("; ") if a]
        e = extract_content_fields(c.pages, authors_list, h.get("corresponding_marked"))
        print("  -- Étape E --")
        print(f"  corresponding : {e['corresponding_author']} <{e['corresponding_email']}>  (via {e['corresponding_source']})")
        print(f"  keywords      : {e['keywords']}")
        print(f"  abstract      : [{e['abstract_n_words']} mots, {e['abstract_n_sentences']} phrases, via {e['abstract_source']}]")
        print(f"                  {e['abstract'][:160]}...  ...{e['abstract'][-80:]}")
        print(f"  notes E       : {e['notes'] or 'RAS'}")


if __name__ == "__main__":
    main()
