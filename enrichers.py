"""
Enrichissements optionnels du pipeline (chaque brique est facultative : si une bibliothèque manque, la fonction
renvoie un résultat vide et le pipeline continue).

- layout_title()             PyMuPDF : titre = texte de plus grande police en haut de page (indépendant de l'éditeur)
- ocr_pages()                PyMuPDF (rendu en image) + Tesseract : texte des pages scannées
- affiliation_entities()     spaCy (NER) + règles : organisations et pays des affiliations
- write_excel()              pandas + openpyxl : export Excel mis en forme

Installation :
    pip install pymupdf pytesseract pillow spacy openpyxl
    python -m spacy download en_core_web_sm
    Tesseract (OCR) : installeur Windows « UB-Mannheim », puis éventuellement
    set TESSERACT_CMD=C:\\Program Files\\Tesseract-OCR\\tesseract.exe
"""
from __future__ import annotations

import os
import re
from pathlib import Path


# ----------------------------------------------------------------------
# PyMuPDF
# ----------------------------------------------------------------------
def _pymupdf():
    try:
        import pymupdf  # nom actuel
        return pymupdf
    except ImportError:
        try:
            import fitz  # ancien nom
            return fitz
        except ImportError:
            return None


def pymupdf_available() -> bool:
    return _pymupdf() is not None


def pymupdf_page_text(pdf_path: Path, page_index: int = 0) -> str:
    """Texte d'une page avec l'ordre de lecture conservé par MuPDF; vide si le moteur n'est pas installé."""
    mu = _pymupdf()
    if mu is None:
        return ""
    try:
        with mu.open(str(pdf_path)) as doc:
            return doc[page_index].get_text("text") if 0 <= page_index < len(doc) else ""
    except Exception:  # noqa: BLE001 - enrichissement optionnel
        return ""


def pymupdf_page_blocks(pdf_path: Path, page_index: int = 0) -> list[tuple[float, float, float, float, str]]:
    """Blocs textuels et leurs positions, utiles quand l'ordre de lecture du PDF est en colonnes."""
    mu = _pymupdf()
    if mu is None:
        return []
    try:
        with mu.open(str(pdf_path)) as doc:
            if page_index < 0:
                page_index += len(doc)
            if not 0 <= page_index < len(doc):
                return []
            return [(float(b[0]), float(b[1]), float(b[2]), float(b[3]), str(b[4]))
                    for b in doc[page_index].get_text("blocks") if len(b) >= 5 and isinstance(b[4], str)]
    except Exception:  # noqa: BLE001 - enrichissement optionnel
        return []


def pymupdf_pages_blocks(pdf_path: Path) -> list[list[tuple[float, float, float, float, str]]]:
    """Blocs textuels de tout le PDF, extraits en une seule ouverture du document."""
    mu = _pymupdf()
    if mu is None:
        return []
    try:
        with mu.open(str(pdf_path)) as doc:
            return [[(float(b[0]), float(b[1]), float(b[2]), float(b[3]), str(b[4]))
                     for b in page.get_text("blocks") if len(b) >= 5 and isinstance(b[4], str)]
                    for page in doc]
    except Exception:  # noqa: BLE001 - enrichissement optionnel
        return []


_BANNER_LINES = {"sciencedirect", "elsevier", "springer", "wiley", "mdpi", "ieee", "researcharticle", "originalarticle",
                 "reviewarticle", "article", "contentslistsavailableatsciencedirect"}


def layout_title(pdf_path: Path, page_index: int = 0, ignore=()) -> str:
    """Titre déduit de la mise en page : lignes de plus grande police dans le haut de la page.
    `ignore` : textes à écarter (nom de la revue, de l'éditeur). Sans cela, la bannière Elsevier (« Computers & Security »),
    souvent en plus grande police que le titre, était prise pour le titre. Les lignes de bannière connues sont aussi écartées."""
    mu = _pymupdf()
    if mu is None:
        return ""
    norm = lambda t: re.sub(r"[^a-z0-9]", "", (t or "").lower())
    skip = {norm(x) for x in ignore if norm(x)}

    def is_banner(text: str) -> bool:
        n = norm(text)
        return n in _BANNER_LINES or any(n == k or (len(n) >= 6 and n in k) for k in skip)

    try:
        with mu.open(str(pdf_path)) as doc:
            if page_index >= len(doc):
                page_index = 0
            page = doc[page_index]
            height = page.rect.height
            lines = []
            for block in page.get_text("dict")["blocks"]:
                if block.get("type") != 0:
                    continue
                for line in block["lines"]:
                    spans = [s for s in line["spans"] if s["text"].strip()]
                    if not spans:
                        continue
                    text = re.sub(r"\s+", " ", "".join(s["text"] for s in spans)).strip()
                    letters = sum(c.isalpha() for c in text)
                    y0 = line["bbox"][1]
                    if y0 > 0.6 * height or letters < 4 or letters / max(len(text), 1) < 0.6 or re.match(r"https?://", text):
                        continue
                    if is_banner(text):
                        continue
                    lines.append((y0, max(s["size"] for s in spans), text, tuple(line["bbox"])))
        if not lines:
            return ""
        biggest = max(l[1] for l in lines)
        cand = sorted((l for l in lines if l[1] >= 0.9 * biggest), key=lambda l: l[0])
        group = [cand[0]]
        for prev, cur in zip(cand, cand[1:]):
            if cur[0] - prev[0] <= 2.2 * biggest:   # lignes consécutives du même bloc de titre
                group.append(cur)
            else:
                break
        out = ""
        with mu.open(str(pdf_path)) as doc2:
            page2 = doc2[page_index]
            for _, _, text, bbox in group:
                # texte relu dans la boîte de la ligne : PyMuPDF y rétablit les espaces entre mots (les spans bruts
                # de certains PDF n'en contiennent pas : 'UnderstandingDrivingBehavior')
                clipped = re.sub(r"\s+", " ", page2.get_text("text", clip=mu.Rect(*bbox))).strip() or text
                out = out + clipped if out.endswith("-") else (out + " " + clipped if out else clipped)
        return re.sub(r"[✩∗*†‡§]+$", "", out).strip()
    except Exception:  # noqa: BLE001 - un PDF atypique ne doit jamais bloquer l'extraction
        return ""


# ----------------------------------------------------------------------
# OCR (Tesseract)
# ----------------------------------------------------------------------
def ocr_status() -> str:
    """'ok' ou la raison pour laquelle l'OCR est indisponible."""
    if _pymupdf() is None:
        return "PyMuPDF missing (pip install pymupdf)"
    try:
        import pytesseract
        from PIL import Image  # noqa: F401
    except ImportError:
        return "pytesseract/pillow missing (pip install pytesseract pillow)"
    cmd = os.environ.get("TESSERACT_CMD")
    if cmd:
        pytesseract.pytesseract.tesseract_cmd = cmd
    try:
        pytesseract.get_tesseract_version()
    except Exception:  # noqa: BLE001
        return "Tesseract program not found (install it, or set TESSERACT_CMD)"
    return "ok"


def ocr_pages(pdf_path: Path, page_numbers: list[int], dpi: int = 200) -> dict[int, str]:
    """Texte OCR des pages demandées (numéros 1-indexés). Dictionnaire vide si l'OCR est indisponible."""
    if ocr_status() != "ok":
        return {}
    import pytesseract
    from PIL import Image
    mu = _pymupdf()
    lang = os.environ.get("TESSERACT_LANG", "eng")
    out: dict[int, str] = {}
    with mu.open(str(pdf_path)) as doc:
        for n in page_numbers:
            if 1 <= n <= len(doc):
                pix = doc[n - 1].get_pixmap(dpi=dpi)
                img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                out[n] = pytesseract.image_to_string(img, lang=lang)
    return out


# ----------------------------------------------------------------------
# spaCy : organisations et pays des affiliations
# ----------------------------------------------------------------------
_INSTITUTION = re.compile(
    r"(?i)\b(universit\w*|laborator\w*|department|institut\w*|faculty|school|college|cent(?:er|re)|hospital|academy|ministry)\b")
_NLP = None
_NLP_TRIED = False


def spacy_available() -> bool:
    global _NLP, _NLP_TRIED
    if not _NLP_TRIED:
        _NLP_TRIED = True
        try:
            import spacy
            _NLP = spacy.load("en_core_web_sm")
        except Exception:  # noqa: BLE001
            _NLP = None
    return _NLP is not None


def affiliation_entities(affiliations: str) -> tuple[list[str], list[str]]:
    """(organisations, pays) à partir du texte des affiliations ('[1] Dept..., Univ, City, Country; [2] ...').
    Organisations = segments contenant un mot d'institution (règle) + entités ORG de spaCy ;
    pays = dernier segment de chaque affiliation quand spaCy le reconnaît comme lieu (GPE)."""
    if not affiliations:
        return [], []
    orgs: list[str] = []
    countries: list[str] = []
    nlp = _NLP if spacy_available() else None
    for entry in [e for e in affiliations.split("; ") if e.strip()]:
        entry = re.sub(r"^\[[^\]]*\]\s*", "", entry).strip()
        segments = [s.strip() for s in entry.split(",") if s.strip()]
        orgs += [s for s in segments if _INSTITUTION.search(s) and not re.search(r"\d{4}", s)]
        last = re.sub(r"[\d\s]+$", "", segments[-1]).strip() if segments else ""
        if nlp is not None:
            doc = nlp(entry)
            orgs += [e.text.strip() for e in doc.ents if e.label_ == "ORG" and len(e.text) > 3]
            places = {e.text.strip().lower() for e in doc.ents if e.label_ == "GPE"}
            if last and last.lower() in places and not _INSTITUTION.search(last):
                countries.append(last)
        elif last and len(last.split()) <= 3 and last[:1].isupper() and not _INSTITUTION.search(last):
            countries.append(last)      # sans spaCy : dernier segment, à vérifier
    dedupe = lambda xs: list(dict.fromkeys(x for x in xs if x))
    return dedupe(orgs), dedupe(countries)


# ----------------------------------------------------------------------
# Excel
# ----------------------------------------------------------------------
def write_excel(df, rates, path: Path) -> None:
    """Classeur Excel : feuille 'papers' (dataset, raw_text tronqué à 32 000 caractères : limite d'une cellule Excel)
    et feuille 'taux_extraction' (éditeur x champ)."""
    import pandas as pd
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    data = df.copy()
    # openpyxl/XML refuses C0 control characters occasionally present in extracted PDF text (notably NUL).
    # Keep the source CSV untouched; remove only characters that Excel cannot store from this workbook copy.
    illegal_xml = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
    for column in data.columns:
        data[column] = data[column].map(
            lambda value: illegal_xml.sub("", value) if isinstance(value, str) else value
        )
    if "raw_text" in data.columns:
        data["raw_text"] = data["raw_text"].astype(str).str.slice(0, 32000)
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        data.to_excel(xw, sheet_name="papers", index=False)
        if rates is not None and len(rates):
            rates.to_excel(xw, sheet_name="taux_extraction")
        for ws in xw.book.worksheets:
            ws.freeze_panes = "A2"
            for cell in ws[1]:
                cell.font = Font(bold=True, color="FFFFFF")
                cell.fill = PatternFill("solid", fgColor="16365F")
                cell.alignment = Alignment(vertical="center", wrap_text=True)
            for i, col in enumerate(ws.columns, start=1):
                longest = max((len(str(c.value)) for c in list(col)[:60] if c.value is not None), default=8)
                ws.column_dimensions[get_column_letter(i)].width = min(max(longest + 2, 10), 60)
            if ws.title == "papers":
                for row in ws.iter_rows(min_row=2):
                    for cell in row:
                        cell.alignment = Alignment(vertical="top", wrap_text=False)
