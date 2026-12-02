"""
PaperExtract : site web "dépose un PDF -> extraction des informations -> stockage CSV".

Lancer (dans le dossier qui contient papers_pipeline.py) :
    pip install flask PyPDF2 pandas
    python app.py
puis ouvrir http://127.0.0.1:5050   (autre port : set PORT=5051 avant de lancer)

- Réutilise tout le pipeline du TP (papers_pipeline.build_record) : un seul code d'extraction.
- Base : data/papers_web.csv (une ligne par article, colonnes internes comprises) ; les PDF déposés sont gardés dans uploads/.
- Dataset : data/papers_dataset.csv et data/papers_dataset.xlsx sont RÉGÉNÉRÉS automatiquement après chaque dépôt et chaque
  suppression (et au démarrage). Si l'un est ouvert dans Excel (verrouillé), l'autre est quand même mis à jour et le message
  l'explique ; le fichier verrouillé se met à jour au prochain dépôt ou via « Mettre à jour maintenant ».
- L'extraction est suivie en direct : /api/jobs lance le traitement d'un PDF, /api/jobs/<id> donne les étapes réelles
  terminées (lecture, en-tête, abstract, affiliations, enregistrement, export) avec les valeurs déjà trouvées.
- Usage local : le serveur n'écoute que sur 127.0.0.1. Pas de GROBID : extraction par règles + mise en page.
"""
from __future__ import annotations

import hashlib
import io
import re
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

import pandas as pd
from flask import Flask, Response, abort, jsonify, request, send_file

import papers_pipeline as pp

BASE = Path(__file__).resolve().parent
UPLOAD_DIR = BASE / "uploads"
DATA_DIR = BASE / "data"
CSV_PATH = DATA_DIR / "papers_web.csv"                    # base interne
EXPORT_CSV = DATA_DIR / "papers_dataset.csv"              # dataset propre, régénéré automatiquement
EXPORT_XLSX = DATA_DIR / "papers_dataset.xlsx"
UPLOAD_DIR.mkdir(exist_ok=True)
DATA_DIR.mkdir(exist_ok=True)

DB_COLUMNS = ["id", "uploaded_at", "sha1"] + pp.SCHEMA_COLUMNS + pp.PROVENANCE_COLUMNS
LIGHT_COLUMNS = [c for c in DB_COLUMNS if c != "raw_text"]      # raw_text est volumineux : lu seulement si nécessaire
ID_RE = re.compile(r"^[a-f0-9]{8}$")
LOCK = threading.Lock()
EXPORT_LOCK = threading.Lock()
JOBS_LOCK = threading.Lock()
JOBS: dict[str, dict] = {}
JOB_RE = re.compile(r"^[a-f0-9]{12}$")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024   # 200 Mo par requête
CSV_LOCKED_MSG = "papers_web.csv est verrouillé (ouvert dans Excel ?) : ferme-le puis recommence."


@app.errorhandler(413)
def too_large(_e):
    return jsonify({"error": "requête trop volumineuse (limite 200 Mo) : dépose moins de fichiers à la fois"}), 413


# ----------------------------------------------------------------------
# Stockage CSV
# ----------------------------------------------------------------------
def load_db(cols: list[str] | None = None) -> pd.DataFrame:
    """Lit le CSV. `cols` limite la lecture à certaines colonnes (évite de charger raw_text pour rien)."""
    wanted = cols or DB_COLUMNS
    if not CSV_PATH.exists():
        return pd.DataFrame(columns=wanted)
    df = pd.read_csv(CSV_PATH, encoding="utf-8-sig", dtype=str, keep_default_na=False, usecols=lambda c: c in wanted)
    for c in wanted:
        if c not in df.columns:
            df[c] = ""
    return df[wanted]


def save_db(df: pd.DataFrame) -> None:
    """Écriture atomique : fichier temporaire puis remplacement, un plantage ne laisse jamais un CSV tronqué."""
    tmp = CSV_PATH.with_suffix(".csv.tmp")
    try:
        df.to_csv(tmp, index=False, encoding="utf-8-sig")
        tmp.replace(CSV_PATH)
    except PermissionError:
        tmp.unlink(missing_ok=True)
        raise


EXPORT_STATE = {"csv": {"at": "", "error": ""}, "xlsx": {"at": "", "error": ""}}


def export_status() -> dict:
    return {"dir": str(DATA_DIR), "csv": {"file": EXPORT_CSV.name, **EXPORT_STATE["csv"]},
            "xlsx": {"file": EXPORT_XLSX.name, **EXPORT_STATE["xlsx"]}}


def export_files() -> dict:
    """Régénère data/papers_dataset.csv et data/papers_dataset.xlsx depuis la base (sans la colonne interne sha1).
    Ne lève jamais d'exception : chaque fichier est écrit à part, dans un fichier temporaire puis remplacé (jamais de
    fichier à moitié écrit). Un fichier verrouillé (ouvert dans Excel) donne un message, l'autre est mis à jour quand même,
    et la date de dernière mise à jour réussie est conservée."""
    with LOCK:
        db = load_db()
    if db.empty:
        return export_status()
    out = db.drop(columns=["sha1"])
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def attempt(key: str, dest: Path, tmp: Path, write) -> None:
        try:
            write(tmp)
            tmp.replace(dest)
            EXPORT_STATE[key] = {"at": now, "error": ""}
        except PermissionError:
            tmp.unlink(missing_ok=True)
            EXPORT_STATE[key]["error"] = f"{dest.name} est ouvert dans une autre application (Excel ?) : ferme-le, il sera mis à jour au prochain import."
        except ImportError as exc:
            tmp.unlink(missing_ok=True)
            EXPORT_STATE[key]["error"] = f"{dest.name} : bibliothèque manquante ({exc.name or 'openpyxl'}) : pip install openpyxl"
        except Exception as exc:  # noqa: BLE001
            tmp.unlink(missing_ok=True)
            EXPORT_STATE[key]["error"] = f"{dest.name} : écriture impossible ({type(exc).__name__})"

    with EXPORT_LOCK:
        attempt("csv", EXPORT_CSV, EXPORT_CSV.with_suffix(".csv.tmp"), lambda t: out.to_csv(t, index=False, encoding="utf-8-sig"))
        if pp.enr is None:
            EXPORT_STATE["xlsx"]["error"] = "enrichers.py introuvable : l'Excel ne peut pas être généré."
        else:
            attempt("xlsx", EXPORT_XLSX, DATA_DIR / "papers_dataset.tmp.xlsx", lambda t: pp.enr.write_excel(out, pp.extraction_rates(db), t))
    return export_status()


def explain_note(note: str) -> tuple[str, str] | None:
    """Traduit une note technique du pipeline en (niveau, message lisible).
    niveau « warn » = à vérifier à la main ; « info » = simple information (n'entre pas dans le statut qualité).
    Une note inconnue reste « warn » avec son texte d'origine : on préfère une fausse alerte à un problème caché."""
    n = note.strip()
    pages = re.search(r"\[[\d, ]+\]", n)
    count = re.match(r"(\d+)", n)
    rules: list[tuple[str, str, str]] = [
        ("raw_text limited", "", ""),                                                     # masqué
        # Masquées : le champ vide apparaît déjà dans la liste « À vérifier » (champ manquant)
        ("journal not found", "", ""), ("title not located", "", ""), ("authors not parsed", "", ""),
        ("affiliations not parsed", "", ""), ("year not found", "", ""), ("keywords not found", "", ""),
        ("missing doi", "", ""), ("no text", "", ""),
        ("missing own doi", "info", "Aucun DOI sur la première page : ceux trouvés plus loin (références) sont ignorés."),
        ("pdf metadata title does not match", "info", "Titre des métadonnées du PDF ignoré : il ne correspond pas à la page 1."),
        ("abstract continues on page 2", "info", "L'abstract continue sur la page 2."),
        ("keywords not listed in the pdf", "info", "L’article ne présente pas de rubrique de mots-clés."),
        ("encrypted pdf", "warn", "PDF chiffré : déchiffrement impossible, texte peut-être incomplet."),
        ("unreadable pdf", "warn", "PDF illisible."),
        ("ocr (tesseract) applied", "warn", "OCR appliqué : le texte peut contenir des erreurs de reconnaissance."),
        ("pages without text and ocr unavailable", "warn", "Pages sans texte et OCR indisponible : contenu non lu."),
        ("empty text on pages", "warn", "Pages sans texte (PDF scanné ? un OCR est nécessaire)."),
        ("no extractable text", "warn", "Aucun texte extractible : PDF composé d'images, un OCR est nécessaire."),
        ("no end marker found", "warn", "Fin de l'abstract non repérée : à vérifier."),
        ("abstract heading not found", "warn", "Titre « Abstract » introuvable : abstract déduit, à vérifier."),
        ("abstract truncated at", "warn", "Abstract coupé à une longueur maximale : la fin n'est pas fiable."),
        ("abstract unusually short", "warn", "Abstract très court : peut-être incomplet."),
        ("abstract may be truncated", "warn", "L'abstract ne se termine pas par une ponctuation : peut-être tronqué."),
        ("abstract has few spaces", "warn", "Abstract aux mots collés (PDF) : corrige à la main, ou installe wordninja."),
        ("text re-extracted with pypdf", "info", "Texte relu avec un second moteur : le PDF perdait des espaces."),
        ("publisher cover page detected", "info", "Page de garde de l'éditeur ignorée : les informations viennent de la page 2."),
        ("little text on pages", "info", f"Peu de texte sur les pages {pages.group(0) if pages else ''} : tableaux ou figures non lus."),
        ("several corresponding authors", "info", "Plusieurs auteurs correspondants : vérifie la liste."),
        ("shared email between", "info", "Un même email est partagé entre plusieurs auteurs correspondants."),
        ("generic/institutional email", "info", "L'email du correspondant est une adresse générique ou institutionnelle."),
        ("no 'corresponding author' cue", "info", "Aucun auteur correspondant n'est indiqué sur la première page."),
        ("title has no spaces", "warn", "Titre sans espaces (mots collés dans le PDF) : à corriger à la main, ou installe wordninja."),
        ("title re-segmented", "warn", "Titre recoupé automatiquement (mots collés dans le PDF) : à relire."),
        ("abstract/keywords re-segmented", "warn", "Abstract ou mots-clés recoupés automatiquement (mots collés dans le PDF) : à relire."),
        ("pypdf2 merged words", "warn", "Mots collés dans le texte du PDF : titre et abstract à vérifier."),
        ("title differs between rules and layout", "warn", "Le titre diffère de celui de la mise en page : à comparer au PDF."),
        ("title completed from page layout", "info", "Titre complété d'après la mise en page : il était tronqué dans le texte."),
        ("title taken from page layout (pdf text had merged", "info", "Titre repris de la mise en page : le texte du PDF avait des mots collés."),
        ("title taken from page layout", "warn", "Titre lu d'après la taille de la police (aucun titre trouvé par les règles) : à vérifier."),
        ("authors taken from pdf metadata", "warn", "Auteurs lus dans les métadonnées du PDF : liste peut-être incomplète."),
        ("authors listed in pdf metadata but not parsed", "warn", "Des auteurs présents dans les métadonnées du PDF n'ont pas été reconnus sur la page."),
        ("affiliation markers without text", "warn", "Des renvois d'affiliation n'ont pas de texte correspondant."),
        ("corresponding name not identifiable", "warn", "Le nom du correspondant n'a pas pu être identifié."),
        ("corresponding cue present but no email", "warn", "Auteur correspondant indiqué, mais aucun email trouvé."),
        ("no email attributable", "warn", "Aucun email attribuable à l'auteur marqué comme correspondant."),
        ("name(s) not matching header authors", "warn", "Le nom du correspondant ne correspond à aucun auteur de l'en-tête."),
        ("folder says", "warn", "L'éditeur choisi ne correspond pas à celui lu dans le texte du PDF."),
        ("pipeline error", "warn", "Erreur interne pendant l'extraction : " + n.split(":", 1)[-1].strip()),
    ]
    low = n.lower()
    if re.match(r"page \d+: extraction error", low):
        return "warn", "Une page du PDF n'a pas pu être lue : texte incomplet."
    for prefix, level, msg in rules:
        if low.startswith(prefix):
            return (level, msg) if level else None
    if count and re.match(r"\d+ other email", n):
        k = int(count.group(1))
        return "info", f"{k} autre{'s' if k > 1 else ''} email{'s' if k > 1 else ''} en page 1 non attribué{'s' if k > 1 else ''}."
    return "warn", n


def public(row, full: bool = False) -> dict:
    """Enregistrement renvoyé au navigateur : sans raw_text (volumineux), avec alertes lisibles et statut qualité.
    issues  : [{level: warn|info, text}] en français ; quality : « complete » ou « review » (champ manquant ou alerte warn)."""
    rec = {k: ("" if v is None else str(v)) for k, v in dict(row).items()}
    notes = [n for n in rec.get("extraction_notes", "").split(" | ") if n]
    rec["issues"] = [{"level": e[0], "text": e[1]} for e in map(explain_note, notes) if e]
    rec["missing"] = [m for m in rec.get("missing_fields", "").split(";") if m]
    rec["absent"] = [m for m in rec.get("absent_fields", "").split(";") if m]
    rec["quality"] = "review" if rec["missing"] or any(i["level"] == "warn" for i in rec["issues"]) else "complete"
    raw = rec.pop("raw_text", "")
    if full:
        rec["raw_text_preview"] = raw[:3000]
    return rec


# ----------------------------------------------------------------------
# Traitement d'un PDF déposé
# ----------------------------------------------------------------------
def find_duplicate(sha1: str, doi: str = "") -> tuple[str, str] | None:
    """(raison, id de l'article existant) si ce fichier ou ce DOI est déjà en base. À appeler verrou LOCK pris."""
    db = load_db(["id", "sha1", "doi"])
    hit = db[db["sha1"] == sha1]
    if len(hit):
        return "même fichier déjà enregistré", hit.iloc[0]["id"]
    if doi:
        hit = db[db["doi"].str.lower() == doi.lower()]            # les DOI ne sont pas sensibles à la casse
        if len(hit):
            return f"DOI déjà enregistré ({doi})", hit.iloc[0]["id"]
    return None


def duplicate_result(filename: str, reason: str, pid: str) -> dict:
    """Réponse « doublon » avec la fiche déjà enregistrée. À appeler verrou LOCK pris."""
    db = load_db(LIGHT_COLUMNS)
    return {"filename": filename, "status": "duplicate", "reason": reason, "record": public(db[db["id"] == pid].iloc[0])}


def process_pdf(data: bytes, filename: str, publisher_hint: str, with_nlp: bool, progress=None) -> dict:
    """Traite un PDF déposé. `progress(étape, champs)` reçoit les étapes RÉELLES terminées, dans l'ordre :
    validate, text, header, content, affil (pipeline), save, export. Utilisé par /api/jobs pour l'affichage en direct."""
    def emit(stage: str, fields: dict | None = None) -> None:
        if progress:
            try:
                progress(stage, fields or {})
            except Exception:  # noqa: BLE001
                pass

    if not data.startswith(b"%PDF"):
        return {"filename": filename, "status": "error", "reason": "ce fichier n'est pas un PDF valide"}
    sha1 = hashlib.sha1(data).hexdigest()
    with LOCK:
        dup = find_duplicate(sha1)
        if dup:
            return duplicate_result(filename, *dup)
    emit("validate", {"size_kb": max(1, len(data) // 1024)})

    pid = uuid.uuid4().hex[:8]
    hint = re.sub(r"[^a-z0-9_-]", "", (publisher_hint or "").lower())
    folder = UPLOAD_DIR / hint if hint else UPLOAD_DIR          # le dossier sert d'indice d'éditeur (faible)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{pid}.pdf"
    path.write_bytes(data)

    rec = pp.build_record(path, UPLOAD_DIR, raw_pages=3, progress=emit)
    rec = pp.enrich_record_metadata(
        rec,
        path,
        UPLOAD_DIR,
        manifest_path=DATA_DIR / "collection_manifest.csv",
        cache_path=DATA_DIR / "openalex_metadata_cache.json",
    )
    if "unreadable PDF" in rec["extraction_notes"] or not rec["raw_text"].strip():
        path.unlink(missing_ok=True)
        return {"filename": filename, "status": "error",
                "reason": "PDF illisible ou sans texte (PDF scanné ? l'OCR n'est pas inclus)",
                "warnings": rec["extraction_notes"].split(" | ")}
    rec.update(id=pid, uploaded_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"), sha1=sha1, source_file=filename)
    rec = {c: ("" if rec.get(c) is None else str(rec.get(c, ""))) for c in DB_COLUMNS}

    with LOCK:
        dup = find_duplicate(sha1, rec["doi"])                  # revérifié ici : deux dépôts simultanés du même fichier
        if dup:                                                 # ou même article sous un autre fichier
            path.unlink(missing_ok=True)
            return duplicate_result(filename, *dup)
        try:
            save_db(pd.concat([load_db(), pd.DataFrame([rec])], ignore_index=True))
        except PermissionError:
            path.unlink(missing_ok=True)
            return {"filename": filename, "status": "error", "reason": CSV_LOCKED_MSG}
    emit("save", {"id": pid})

    ex = export_files()                                         # CSV + Excel à jour, hors verrou LOCK
    errors = [ex[k]["error"] for k in ("csv", "xlsx") if ex[k]["error"]]
    emit("export", {"csv": not ex["csv"]["error"], "xlsx": not ex["xlsx"]["error"], "errors": errors})

    out = {"filename": filename, "status": "partial" if rec["missing_fields"] else "ok", "record": public(rec),
           "export": {"dir": ex["dir"], "csv": not ex["csv"]["error"], "xlsx": not ex["xlsx"]["error"], "errors": errors}}
    if with_nlp and rec["abstract"]:
        try:                                                    # l'article est déjà enregistré : NLTK absent ne doit pas tout casser
            out["top_terms"] = pp.nltk_text_stats(rec["abstract"], top_n=8).get("top_terms", [])
        except Exception as exc:  # noqa: BLE001
            out["nlp_error"] = f"analyse NLP indisponible ({type(exc).__name__})"
    return out


def start_job(data: bytes, filename: str, hint: str, with_nlp: bool) -> str:
    """Lance le traitement d'un PDF en arrière-plan ; retourne l'identifiant de la tâche."""
    jid = uuid.uuid4().hex[:12]
    job = {"filename": filename, "events": [], "done": False, "result": None}
    with JOBS_LOCK:
        for old in [k for k, v in JOBS.items() if v["done"]][:-40]:      # on ne garde que les 40 dernières tâches finies
            JOBS.pop(old, None)
        JOBS[jid] = job

    def run() -> None:
        try:
            job["result"] = process_pdf(data, filename, hint, with_nlp, lambda st, f: job["events"].append({"stage": st, "fields": f}))
        except Exception as exc:  # noqa: BLE001
            job["result"] = {"filename": filename, "status": "error",
                             "reason": f"erreur interne ({type(exc).__name__}) : réessaie, ou signale ce fichier"}
        job["done"] = True

    threading.Thread(target=run, daemon=True).start()
    return jid


# ----------------------------------------------------------------------
# API
# ----------------------------------------------------------------------
@app.post("/api/upload")
def api_upload():
    files = request.files.getlist("files")
    if not files:
        return jsonify({"error": "aucun fichier reçu"}), 400
    hint = request.form.get("publisher", "")
    with_nlp = request.form.get("nlp") == "1"
    results = [process_pdf(f.read(), f.filename or "sans_nom.pdf", hint, with_nlp) for f in files]
    return jsonify({"results": results})


@app.post("/api/jobs")
def api_job_start():
    f = request.files.get("files")
    if f is None:
        return jsonify({"error": "aucun fichier reçu"}), 400
    jid = start_job(f.read(), f.filename or "sans_nom.pdf", request.form.get("publisher", ""), request.form.get("nlp") == "1")
    return jsonify({"id": jid})


@app.get("/api/jobs/<jid>")
def api_job(jid: str):
    job = JOBS.get(jid) if JOB_RE.match(jid) else None
    if job is None:
        abort(404)
    done = job["done"]                                    # lu AVANT les événements : un événement ne peut pas manquer
    return jsonify({"events": list(job["events"]), "done": done, "result": job["result"] if done else None})


@app.get("/api/export-status")
def api_export_status():
    return jsonify(export_status())


@app.post("/api/export")
def api_export_now():
    return jsonify(export_files())


@app.get("/api/papers")
def api_list():
    with LOCK:
        db = load_db(LIGHT_COLUMNS)
    rows = [public(r) for _, r in db.iloc[::-1].iterrows()]
    return jsonify({"count": len(rows), "papers": rows})


@app.get("/api/papers/<pid>")
def api_get(pid: str):
    if not ID_RE.match(pid):
        abort(404)
    with LOCK:
        db = load_db()
    row = db[db["id"] == pid]
    if row.empty:
        abort(404)
    return jsonify(public(row.iloc[0], full=True))


@app.delete("/api/papers/<pid>")
def api_delete(pid: str):
    if not ID_RE.match(pid):
        abort(404)
    with LOCK:
        db = load_db()
        if pid not in set(db["id"]):
            abort(404)
        try:
            save_db(db[db["id"] != pid])
        except PermissionError:
            return jsonify({"error": CSV_LOCKED_MSG}), 423
    for f in UPLOAD_DIR.rglob(f"{pid}.pdf"):
        f.unlink(missing_ok=True)
    return jsonify({"deleted": pid, "export": export_files()})


@app.get("/pdf/<pid>")
def serve_pdf(pid: str):
    if not ID_RE.match(pid):
        abort(404)
    found = next(UPLOAD_DIR.rglob(f"{pid}.pdf"), None)
    if not found:
        abort(404)
    return send_file(found, mimetype="application/pdf")


@app.get("/download.csv")
def download_csv():
    with LOCK:
        db = load_db()
    cols = [c for c in db.columns if c not in ("sha1",)]
    body = db[cols].to_csv(index=False)
    return Response("\ufeff" + body, mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=papers_dataset.csv"})


@app.get("/download.json")
def download_json():
    with LOCK:
        db = load_db()
    return Response(db.drop(columns=["sha1"]).to_json(orient="records", force_ascii=False, indent=2),
                    mimetype="application/json",
                    headers={"Content-Disposition": "attachment; filename=papers_dataset.json"})


@app.get("/api/status")
def api_status():
    """Quelles briques sont disponibles ? (affiché en haut de la page)"""
    return jsonify({
        "pymupdf": bool(pp.enr and pp.enr.pymupdf_available()),
        "spacy": bool(pp.enr and pp.enr.spacy_available()),
        "ocr": pp.enr.ocr_status() if pp.enr else "enrichers.py missing",
    })


@app.get("/download.xlsx")
def download_xlsx():
    if pp.enr is None:
        abort(501)
    with LOCK:
        db = load_db()
    buf = io.BytesIO()
    pp.enr.write_excel(db.drop(columns=["sha1"]), pp.extraction_rates(db), buf)    # même calcul que le pipeline
    buf.seek(0)
    return send_file(buf, as_attachment=True, download_name="papers_dataset.xlsx",
                     mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")


@app.get("/")
def index():
    return Response(HTML, mimetype="text/html")


# ----------------------------------------------------------------------
# Interface (HTML + CSS + JS, sans dépendance externe). Tout texte venant des PDF est inséré avec
# createTextNode : jamais interprété comme du HTML.
# ----------------------------------------------------------------------
HTML = r"""<!doctype html>
<html lang="fr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PaperExtract</title>
<style>
:root{
  --paper:#f2f5f6; --surface:#ffffff; --ink:#13232c; --muted:#53636c; --faint:#7d8d96;
  --rule:#d6dee2; --rule-soft:#e6ecef;
  --brand:#16365f; --on-brand:#ffffff; --brand-soft:#e3ebf7;
  --mark:#ffe27a;
  --ok:#17633f; --ok-bg:#dff1e7; --warn:#80470a; --warn-bg:#fdecc8; --bad:#a3231b; --bad-bg:#fbe3e0;
  --serif:"Charter","Bitstream Charter","Sitka Text",Cambria,Georgia,serif;
  --sans:system-ui,-apple-system,"Segoe UI",Roboto,"Helvetica Neue",sans-serif;
}
@media (prefers-color-scheme:dark){:root{
  --paper:#0e171c; --surface:#152229; --ink:#e5edf0; --muted:#9bacb5; --faint:#71828b;
  --rule:#2a3a43; --rule-soft:#1f2d35;
  --brand:#8db3ee; --on-brand:#0c1b2e; --brand-soft:#1b2c42;
  --mark:#6d5c14;
  --ok:#7fdca9; --ok-bg:#123324; --warn:#f3c26b; --warn-bg:#3a2a0b; --bad:#ff9d94; --bad-bg:#3b1816;
}}
*{box-sizing:border-box}
html{-webkit-text-size-adjust:100%}
body{margin:0;background:var(--paper);color:var(--ink);font:15px/1.55 var(--sans)}
button,input,select{font:inherit;color:inherit}
:focus-visible{outline:2px solid var(--brand);outline-offset:2px}
[hidden]{display:none!important}
a{color:var(--brand)}

/* ---------- barre du haut ---------- */
.top{background:var(--surface);border-bottom:1px solid var(--rule)}
.top-in{max-width:1120px;margin:0 auto;padding:0 20px;display:flex;align-items:center;gap:0 32px;min-height:60px;flex-wrap:wrap}
.brand{display:flex;align-items:center;gap:10px;font:600 19px/1 var(--serif);letter-spacing:.1px;color:var(--ink)}
.brand svg{width:26px;height:26px;color:var(--brand)}
nav{display:flex;gap:6px}
.tab{background:none;border:0;padding:19px 8px 17px;cursor:pointer;color:var(--muted);font-weight:500;border-bottom:3px solid transparent}
.tab span.lbl{background:linear-gradient(transparent 62%,transparent 62%);padding:0 2px}
.tab[aria-selected=true]{color:var(--ink);font-weight:600}
.tab[aria-selected=true] span.lbl{background:linear-gradient(transparent 58%,var(--mark) 58%)}
.tab:hover{color:var(--ink)}
.count{display:inline-block;min-width:22px;padding:0 6px;margin-left:6px;border-radius:99px;background:var(--rule-soft);color:var(--muted);font-size:12px;text-align:center}

main{max-width:1120px;margin:0 auto;padding:36px 20px 56px}
h1{margin:0 0 6px;font:600 30px/1.2 var(--serif)}
.lede{margin:0 0 26px;color:var(--muted);max-width:62ch}

/* ---------- boutons ---------- */
.btn{display:inline-flex;align-items:center;gap:8px;padding:9px 16px;border:1px solid var(--rule);border-radius:6px;background:var(--surface);cursor:pointer;font-weight:500;text-decoration:none;color:var(--ink)}
.btn:hover{border-color:var(--faint)}
.btn.primary{background:var(--brand);border-color:var(--brand);color:var(--on-brand)}
.btn.primary:hover{filter:brightness(1.12)}
.btn:disabled{opacity:.45;cursor:not-allowed;filter:none}
.btn.small{padding:5px 10px;font-size:13px}
.text-btn{background:none;border:0;padding:4px 6px;margin:-4px -6px;cursor:pointer;color:var(--brand);font-weight:500;border-radius:4px}
.text-btn:hover{text-decoration:underline}
.text-btn.danger{color:var(--bad)}

/* ---------- import ---------- */
#drop{display:flex;align-items:center;gap:24px;padding:34px 32px;border:1.5px dashed var(--faint);border-radius:10px;background:var(--surface);cursor:pointer}
#drop:hover,#drop.over{border-color:var(--brand);background:var(--brand-soft)}
#drop .sheet-ico{flex:none;width:54px;height:54px;color:var(--brand)}
#drop strong{display:block;font:600 19px/1.3 var(--serif)}
#drop p{margin:2px 0 0;color:var(--muted)}
.opts{display:flex;flex-wrap:wrap;gap:14px 24px;align-items:center;margin:18px 0 0}
.opts label{display:flex;align-items:center;gap:8px;color:var(--muted)}
.opts select{padding:7px 10px;border:1px solid var(--rule);border-radius:6px;background:var(--surface);color:var(--ink)}
.opts .grow{flex:1}
#queue{list-style:none;margin:16px 0 0;padding:0;border-top:1px solid var(--rule)}
#queue li{display:flex;align-items:center;gap:12px;padding:9px 2px;border-bottom:1px solid var(--rule-soft)}
#queue .nm{flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
#queue .sz{color:var(--faint);font-size:13px;font-variant-numeric:tabular-nums}
.x{background:none;border:0;width:28px;height:28px;border-radius:6px;cursor:pointer;color:var(--muted);display:grid;place-items:center}
.x:hover{background:var(--rule-soft);color:var(--ink)}
.x svg{width:16px;height:16px}
.note{margin:14px 0 0;color:var(--muted);font-size:14px}
.note.err{color:var(--bad)}
.progress{margin:22px 0 0}
.progress p{margin:0 0 6px;color:var(--muted)}
progress{width:100%;height:6px;appearance:none;-webkit-appearance:none;border:0;border-radius:99px;background:var(--rule-soft);overflow:hidden}
progress::-webkit-progress-bar{background:var(--rule-soft)}
progress::-webkit-progress-value{background:var(--brand)}
progress::-moz-progress-bar{background:var(--brand)}
.results-head{display:flex;align-items:baseline;justify-content:space-between;gap:16px;flex-wrap:wrap;margin:40px 0 4px}
.results-head h2{margin:0;font:600 21px/1.3 var(--serif)}

/* ---------- liste d'articles (import + bibliothèque) ---------- */
.list{border-top:1px solid var(--rule)}
.entry{display:grid;grid-template-columns:1fr auto;gap:4px 28px;padding:15px 2px;border-bottom:1px solid var(--rule)}
.e-main{min-width:0}
.e-authors{color:var(--muted);font-size:14px}
.e-title{margin:2px 0 4px;font:600 18px/1.35 var(--serif)}
.e-title button{all:unset;cursor:pointer;display:inline}
.e-title button:hover{text-decoration:underline;text-decoration-color:var(--mark);text-decoration-thickness:3px;text-underline-offset:3px}
.e-title button:focus-visible{outline:2px solid var(--brand);outline-offset:3px;border-radius:2px}
.e-ref{display:flex;flex-wrap:wrap;gap:2px 18px;color:var(--muted);font-size:14px}
.e-ref em{color:var(--ink)}
.e-side{display:flex;flex-direction:column;align-items:flex-end;gap:6px;text-align:right}
.e-doi{font-size:13px;color:var(--muted);font-variant-numeric:tabular-nums;word-break:break-all;max-width:260px}
.e-doi a{color:inherit}
.e-actions{grid-column:1/-1;display:flex;gap:18px;margin-top:2px}
.pill{display:inline-block;padding:2px 10px;border-radius:99px;font-size:12.5px;font-weight:600;white-space:nowrap}
.pill.ok{background:var(--ok-bg);color:var(--ok)}
.pill.warn{background:var(--warn-bg);color:var(--warn)}
.pill.bad{background:var(--bad-bg);color:var(--bad)}
.pill.info{background:var(--brand-soft);color:var(--brand)}
.reason{margin:4px 0 0;font-size:14px}
.reason.bad{color:var(--bad)}
@media (max-width:700px){
  .entry{grid-template-columns:1fr}
  .e-side{flex-direction:row;align-items:center;justify-content:space-between;text-align:left;flex-wrap:wrap}
  #drop{flex-direction:column;text-align:center;padding:26px 18px}
}

/* ---------- bibliothèque ---------- */
.toolbar{display:flex;flex-wrap:wrap;gap:12px;align-items:center;margin:0 0 14px}
.toolbar .search{flex:1 1 200px;position:relative}
.toolbar .search svg{position:absolute;left:11px;top:50%;transform:translateY(-50%);width:17px;height:17px;color:var(--faint)}
.toolbar input[type=search]{width:100%;padding:9px 12px 9px 36px;border:1px solid var(--rule);border-radius:6px;background:var(--surface)}
.toolbar select{padding:9px 10px;border:1px solid var(--rule);border-radius:6px;background:var(--surface)}
.seg{display:inline-flex;border:1px solid var(--rule);border-radius:6px;overflow:hidden;background:var(--surface)}
.seg button{border:0;background:none;padding:8px 14px;cursor:pointer;color:var(--muted);border-right:1px solid var(--rule)}
.seg button:last-child{border-right:0}
.seg button[aria-pressed=true]{background:var(--brand-soft);color:var(--ink);font-weight:600}
.seg b{font-weight:600;margin-left:6px;font-variant-numeric:tabular-nums}
.menu{position:relative}
.menu summary{list-style:none;cursor:pointer}
.menu summary::-webkit-details-marker{display:none}
.menu .panel{position:absolute;right:0;top:calc(100% + 6px);z-index:5;min-width:210px;padding:6px;background:var(--surface);border:1px solid var(--rule);border-radius:8px;box-shadow:0 12px 30px rgba(10,25,35,.18)}
.menu .panel a{display:block;padding:8px 10px;border-radius:5px;text-decoration:none;color:var(--ink)}
.menu .panel a:hover{background:var(--rule-soft)}
.menu .panel small{display:block;color:var(--muted)}
.empty{padding:56px 12px;text-align:center;color:var(--muted)}
.empty strong{display:block;margin-bottom:4px;font:600 19px/1.3 var(--serif);color:var(--ink)}
.empty .btn{margin-top:16px}
.sum{margin:0 0 4px;color:var(--muted);font-size:14px}

footer{max-width:1120px;margin:0 auto;padding:0 20px 36px;color:var(--faint);font-size:13px;display:flex;flex-wrap:wrap;gap:4px 18px}
footer span.on::before,footer span.off::before{content:"";display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:6px;background:var(--ok)}
footer span.off::before{background:transparent;border:1.5px solid var(--faint)}

/* ---------- fiche de vérification ---------- */
dialog.sheet{width:min(1280px,96vw);height:min(92vh,920px);padding:0;border:1px solid var(--rule);border-radius:10px;background:var(--surface);color:var(--ink);box-shadow:0 28px 70px rgba(5,15,25,.35);overflow:hidden}
dialog.sheet[open]{display:flex;flex-direction:column}
dialog.sheet::backdrop{background:rgba(8,18,26,.55)}
.vhead{display:flex;align-items:center;justify-content:space-between;gap:12px;padding:10px 14px;border-bottom:1px solid var(--rule);background:var(--paper)}
.vnav{display:flex;align-items:center;gap:6px;color:var(--muted);font-size:14px;white-space:nowrap}
.vnav .x{border:1px solid var(--rule);background:var(--surface)}
.vnav .x:disabled{opacity:.35;cursor:default}
.vact{display:flex;gap:8px}
.vbody{flex:1;min-height:0;display:grid;grid-template-columns:minmax(380px,5fr) 6fr}
.vfields{overflow:auto;padding:26px 30px 40px}
.vpdf{border-left:1px solid var(--rule);background:var(--paper);display:flex;flex-direction:column}
.vpdf iframe{flex:1;width:100%;border:0}
.vpdf p{margin:0;padding:8px 14px;font-size:13px;color:var(--muted);border-bottom:1px solid var(--rule)}
.vfields h2{margin:0 0 8px;font:600 23px/1.3 var(--serif)}
.vfields h3{margin:28px 0 8px;font:600 16px/1.3 var(--serif)}
.vfields h3 small{font:400 13px var(--sans);color:var(--muted);margin-left:8px}
.fiche-meta{display:flex;gap:10px;align-items:center;flex-wrap:wrap;color:var(--muted);font-size:13px}
dl.f{display:grid;grid-template-columns:130px 1fr;gap:10px 18px;margin:0}
dl.f dt{color:var(--muted);font-size:14px;padding-top:1px}
dl.f dd{margin:0;word-break:break-word}
dl.f dd .val{display:inline-block;max-width:100%;border-radius:2px;padding:0 1px}
dl.f dd:hover .val{background:var(--mark)}
.none{color:var(--bad);font-style:italic}
.corr{display:inline-block;margin-left:8px;padding:0 8px;border-radius:99px;background:var(--brand-soft);color:var(--brand);font-size:12px;font-weight:600}
ul.plain{margin:0;padding:0;list-style:none}
ul.plain li{padding:3px 0}
ul.todo{margin:0;padding:0;list-style:none;display:grid;gap:6px}
ul.todo li{padding:8px 12px;border-left:3px solid var(--warn);background:var(--warn-bg);color:var(--warn);border-radius:0 6px 6px 0}
.abs{margin:0;max-width:68ch;font-family:var(--serif);line-height:1.65}
.chips{display:flex;flex-wrap:wrap;gap:6px}
.chip{padding:2px 10px;border-radius:99px;background:var(--brand-soft);color:var(--brand);font-size:13.5px}
details.tech{margin-top:30px;border-top:1px solid var(--rule);padding-top:12px}
details.tech summary{cursor:pointer;color:var(--muted);font-weight:500}
details.tech dl.f{margin-top:12px;font-size:14px}
pre.raw{white-space:pre-wrap;max-height:260px;overflow:auto;margin:8px 0 0;padding:12px;background:var(--paper);border:1px solid var(--rule);border-radius:6px;font:13px/1.5 var(--sans)}
@media (max-width:900px){
  dialog.sheet{width:100vw;height:100vh;max-width:none;max-height:none;border-radius:0}
  .vbody{display:block;overflow:auto}
  .vfields{overflow:visible;padding:20px 18px 30px}
  .vpdf{border-left:0;border-top:1px solid var(--rule);height:80vh}
  dl.f{grid-template-columns:1fr;gap:2px}
  dl.f dd{margin-bottom:10px}
}
/* ---------- extraction en direct ---------- */
.live{margin:26px 0 0;padding:22px 24px 18px;border:1px solid var(--rule);border-radius:10px;background:var(--surface)}
.live-top{display:flex;align-items:center;justify-content:space-between;gap:16px 24px;flex-wrap:wrap;margin-bottom:20px}
.live-name{font:600 18px/1.3 var(--serif);overflow-wrap:anywhere}
.live-count{color:var(--muted);font-size:14px}
.live-top progress{width:190px}
.live-body{display:grid;grid-template-columns:96px minmax(240px,1fr) minmax(0,1.5fr);gap:12px 30px;align-items:start}
.scan{position:relative;width:88px;height:114px;border:2px solid var(--brand);border-radius:6px;overflow:hidden;background:var(--surface)}
.scan i{position:absolute;left:12px;height:5px;border-radius:3px;background:var(--rule)}
.scan b{position:absolute;left:0;right:0;top:-18px;height:16px;background:var(--mark);opacity:.85}
.live.done .scan b{opacity:0}
.live.done .scan i{background:var(--brand-soft)}
.steps{list-style:none;margin:0;padding:0}
.step{display:flex;gap:12px;align-items:flex-start;padding:7px 0;color:var(--faint)}
.step .dot{flex:none;width:20px;height:20px;margin-top:1px;border-radius:50%;border:2px solid var(--rule);display:grid;place-items:center}
.step .dot svg{width:11px;height:11px;opacity:0}
.step .lbl{display:block;font-weight:500}
.step .det{display:block;font-size:13px;color:var(--muted)}
.step.active,.step.done,.step.failed,.step.stopped{color:var(--ink)}
.step.active .dot{border-color:var(--rule);border-top-color:var(--brand)}
.step.done .dot{background:var(--ok);border-color:var(--ok)}
.step.done .dot svg{opacity:1;stroke:var(--surface)}
.step.failed .dot{border-color:var(--bad);background:var(--bad)}
.step.stopped .dot{border-color:var(--brand);background:var(--brand-soft)}
.found-title{margin:0 0 10px;font:600 16px/1.3 var(--serif)}
dl.found{display:grid;grid-template-columns:104px 1fr;gap:9px 14px;margin:0;font-size:14px}
dl.found dt{color:var(--muted)}
dl.found dd{margin:0;min-height:21px;overflow-wrap:anywhere}
.sk{display:block;height:11px;margin-top:5px;width:62%;border-radius:6px;background:var(--rule-soft)}
.sk.long{width:92%}
.clamp3{display:-webkit-box;-webkit-line-clamp:3;-webkit-box-orient:vertical;overflow:hidden}
.calm{margin:18px 0 0;padding-top:14px;border-top:1px solid var(--rule-soft);color:var(--muted);font-size:14px}
.dsbar{display:flex;gap:6px 18px;align-items:baseline;justify-content:space-between;flex-wrap:wrap;margin:0 0 18px;padding:10px 14px;border-left:3px solid var(--ok);background:var(--surface);font-size:14px;color:var(--muted)}
.dsbar.warn{border-left-color:var(--warn);color:var(--warn);background:var(--warn-bg)}
.dsbar p{margin:0;max-width:78ch}
.dsbar code{font:inherit;font-weight:600;color:var(--ink);overflow-wrap:anywhere}
.dsbar.warn code{color:inherit}
@media (max-width:900px){
  .live-body{grid-template-columns:1fr}
  .scan{display:none}
  .live{padding:18px 16px 14px}
}
@media (prefers-reduced-motion:no-preference){
  .spin,.step.active .dot{animation:s .9s linear infinite}
  .scan b{animation:scan 3.8s ease-in-out infinite}
  .sk{animation:breathe 2.6s ease-in-out infinite}
  .fresh{animation:fresh 2s ease-out}
}
@media (prefers-reduced-motion:reduce){
  .step.active .dot{border-top-color:var(--brand);border-color:var(--brand)}
  .scan b{top:46px}
}
@keyframes s{to{transform:rotate(360deg)}}
@keyframes scan{0%,100%{top:-18px}50%{top:116px}}
@keyframes breathe{50%{opacity:.4}}
@keyframes fresh{from{background:var(--mark)}to{background:transparent}}
</style>
</head>
<body>
<header class="top"><div class="top-in">
  <div class="brand">
    <svg viewBox="0 0 28 28" fill="none" aria-hidden="true"><path d="M7 3h10l5 5v17H7z" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round"/><path d="M10 12h9M10 21h9" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/><rect x="9" y="15" width="11" height="3.4" rx=".6" fill="#ffd84a"/></svg>
    PaperExtract
  </div>
  <nav role="tablist" aria-label="Sections">
    <button class="tab" role="tab" id="tab-import" aria-selected="true"><span class="lbl">Importer</span></button>
    <button class="tab" role="tab" id="tab-library" aria-selected="false"><span class="lbl">Bibliothèque</span><span class="count" id="count">0</span></button>
  </nav>
</div></header>

<main>
  <!-- ================= IMPORTER ================= -->
  <section id="view-import" aria-labelledby="h-import">
    <h1 id="h-import">Importer des articles</h1>
    <p class="lede">Dépose des PDF d'articles scientifiques. Le titre, les auteurs, les affiliations, le DOI, l'abstract et les mots-clés sont extraits, puis ajoutés à ta bibliothèque.</p>

    <div id="drop" role="button" tabindex="0" aria-label="Choisir des fichiers PDF">
      <svg class="sheet-ico" viewBox="0 0 54 54" fill="none" aria-hidden="true"><path d="M13 5h20l10 10v34H13z" stroke="currentColor" stroke-width="2.2" stroke-linejoin="round"/><path d="M33 5v10h10" stroke="currentColor" stroke-width="2.2" stroke-linejoin="round"/><path d="M27 41V28m0 0-5 5m5-5 5 5" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/></svg>
      <div><strong>Dépose tes PDF ici</strong><p>ou clique pour les choisir sur ton ordinateur</p></div>
      <input id="file" type="file" accept="application/pdf,.pdf" multiple hidden>
    </div>
    <p id="skipped" class="note err" hidden></p>
    <ul id="queue" hidden></ul>

    <div class="opts">
      <label>Éditeur
        <select id="pub">
          <option value="">Détection automatique</option>
          <option value="ieee">IEEE</option><option value="elsevier">Elsevier</option><option value="mdpi">MDPI</option>
          <option value="springer">Springer</option><option value="wiley">Wiley</option><option value="acm">ACM</option>
        </select>
      </label>
      <label><input id="nlp" type="checkbox"> Calculer les termes fréquents de l'abstract</label>
      <span class="grow"></span>
      <button id="go" class="btn primary" disabled>Extraire les informations</button>
    </div>

    <section id="live" class="live" hidden aria-live="polite" aria-label="Extraction en cours">
      <div class="live-top">
        <div><div class="live-name" id="lv-name"></div><div class="live-count" id="lv-count"></div></div>
        <progress id="pbar" value="0" max="1" aria-label="Progression du lot"></progress>
      </div>
      <div class="live-body">
        <div class="scan" aria-hidden="true">
          <i style="top:14px;right:34px"></i><i style="top:25px;right:14px"></i><i style="top:36px;right:22px"></i><i style="top:47px;right:14px"></i>
          <i style="top:58px;right:40px"></i><i style="top:69px;right:14px"></i><i style="top:80px;right:26px"></i><i style="top:91px;right:48px"></i>
          <b></b>
        </div>
        <ol class="steps" id="steps"></ol>
        <div><h3 class="found-title">Ce qui est trouvé dans le PDF</h3><dl class="found" id="found"></dl></div>
      </div>
      <p class="calm" id="calm"></p>
    </section>

    <div id="results" hidden>
      <div class="results-head"><h2 id="rtitle">Résultats</h2><button id="to-lib" class="btn small" hidden>Ouvrir la bibliothèque</button></div>
      <p id="rnote" class="note" hidden></p>
      <div id="rlist" class="list"></div>
    </div>
  </section>

  <!-- ================= BIBLIOTHÈQUE ================= -->
  <section id="view-library" aria-labelledby="h-lib" hidden>
    <h1 id="h-lib">Bibliothèque</h1>
    <p class="lede">Tous les articles importés. Ouvre une fiche pour comparer les champs extraits au PDF d'origine.</p>
    <div id="dsbar" class="dsbar" hidden><p id="dstext"></p><button class="text-btn" id="dsrefresh">Mettre à jour maintenant</button></div>

    <div class="toolbar">
      <div class="search">
        <svg viewBox="0 0 20 20" fill="none" aria-hidden="true"><circle cx="9" cy="9" r="5.5" stroke="currentColor" stroke-width="1.7"/><path d="m13.5 13.5 4 4" stroke="currentColor" stroke-width="1.7" stroke-linecap="round"/></svg>
        <input id="q" type="search" placeholder="Titre, auteur, mot-clé, DOI" aria-label="Rechercher">
      </div>
      <div class="seg" role="group" aria-label="Filtrer par état">
        <button data-f="all" aria-pressed="true">Tous<b id="n-all">0</b></button>
        <button data-f="complete" aria-pressed="false">Complets<b id="n-complete">0</b></button>
        <button data-f="review" aria-pressed="false">À vérifier<b id="n-review">0</b></button>
      </div>
      <select id="pubf" aria-label="Filtrer par éditeur"><option value="">Tous les éditeurs</option></select>
      <select id="sort" aria-label="Trier">
        <option value="recent">Ajoutés récemment</option><option value="year">Année, du plus récent</option><option value="title">Titre, de A à Z</option>
      </select>
      <details class="menu" id="export">
        <summary class="btn">Exporter
          <svg width="14" height="14" viewBox="0 0 14 14" fill="none" aria-hidden="true"><path d="m3 5 4 4 4-4" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/></svg>
        </summary>
        <div class="panel">
          <a href="/download.csv" download>Fichier CSV<small>lisible dans Excel</small></a>
          <a href="/download.xlsx" download>Classeur Excel<small>avec les taux d'extraction</small></a>
          <a href="/download.json" download>Fichier JSON<small>pour un autre programme</small></a>
        </div>
      </details>
    </div>
    <p id="sum" class="sum"></p>
    <div id="lib" class="list"></div>
  </section>
</main>
<footer id="engines" aria-label="Moteurs d'extraction"></footer>

<!-- ================= FICHE DE VÉRIFICATION ================= -->
<dialog id="dlg" class="sheet" aria-label="Fiche de l'article">
  <div class="vhead">
    <div class="vnav">
      <button class="x" id="prev" aria-label="Article précédent"></button>
      <button class="x" id="next" aria-label="Article suivant"></button>
      <span id="vpos"></span>
    </div>
    <div class="vact">
      <a class="btn small" id="vopen" target="_blank" rel="noopener">Ouvrir le PDF</a>
      <button class="btn small" id="close">Fermer</button>
    </div>
  </div>
  <div class="vbody">
    <div class="vfields" id="vfields"></div>
    <div class="vpdf"><p>PDF d'origine : compare avec les champs extraits.</p><iframe id="vframe" title="PDF d'origine"></iframe></div>
  </div>
</dialog>

<script>
const $ = (s) => document.querySelector(s);
// Tout texte venant des PDF est inséré avec createTextNode : jamais interprété comme du HTML.
function h(tag, props = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k === "class") e.className = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (v !== null && v !== undefined && v !== false) e.setAttribute(k, v === true ? "" : v);
  }
  for (const kid of kids.flat(Infinity)) {
    if (kid === null || kid === undefined || kid === false) continue;
    e.append(kid.nodeType ? kid : document.createTextNode(String(kid)));
  }
  return e;
}
const ICONS = {  // icônes constantes (aucune donnée externe)
  close: '<svg viewBox="0 0 16 16" fill="none"><path d="m3.5 3.5 9 9m0-9-9 9" stroke="currentColor" stroke-width="1.7" stroke-linecap="round"/></svg>',
  left: '<svg viewBox="0 0 16 16" width="16" height="16" fill="none"><path d="m10 3.5-4.5 4.5 4.5 4.5" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg>',
  right: '<svg viewBox="0 0 16 16" width="16" height="16" fill="none"><path d="m6 3.5 4.5 4.5L6 12.5" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg>',
};
function icon(name) { const t = document.createElement("template"); t.innerHTML = ICONS[name]; return t.content.firstChild; }

const LABELS = {title:"Titre", authors:"Auteurs", affiliations:"Affiliations", journal:"Revue", publisher:"Éditeur", year:"Année",
  doi:"DOI", corresponding_author:"Auteur correspondant", corresponding_email:"Email du correspondant", keywords:"Mots-clés", abstract:"Abstract"};
const DOI_RE = /^10\.\d{4,9}\/\S+$/;
const state = {papers: [], filter: "all", pub: "", q: "", sort: "recent", queue: [], results: [], extras: {}, nav: [], navIdx: -1, busy: false};

/* ---------- navigation entre écrans ---------- */
function setView(v) {
  const lib = v === "library";
  $("#view-import").hidden = lib; $("#view-library").hidden = !lib;
  $("#tab-import").setAttribute("aria-selected", String(!lib)); $("#tab-library").setAttribute("aria-selected", String(lib));
  if (location.hash !== (lib ? "#bibliotheque" : "#importer")) history.replaceState(null, "", lib ? "#bibliotheque" : "#importer");
  if (lib) refresh();
}
$("#tab-import").addEventListener("click", () => setView("import"));
$("#tab-library").addEventListener("click", () => setView("library"));
$("#to-lib").addEventListener("click", () => setView("library"));

/* ---------- éléments communs ---------- */
function authorsShort(a) {
  const list = (a || "").split("; ").filter(Boolean);
  if (!list.length) return "";
  return list.slice(0, 3).join(", ") + (list.length > 3 ? " et " + (list.length - 3) + " autre" + (list.length > 4 ? "s" : "") : "");
}
function problems(r) {
  return [...(r.missing || []).map(m => "Aucune valeur détectée pour « " + (LABELS[m] || m) + " »"), ...(r.issues || []).filter(i => i.level === "warn").map(i => i.text)];
}
function pill(r) {
  const p = problems(r);
  return r.quality === "complete" ? h("span", {class: "pill ok", title: "Tous les champs sont renseignés"}, "Complet")
    : h("span", {class: "pill warn", title: p.join("\n")}, "À vérifier");
}
function doiLink(doi) {
  return DOI_RE.test(doi) ? h("a", {href: "https://doi.org/" + encodeURI(doi), target: "_blank", rel: "noopener"}, doi) : doi;
}
function entry(r, actions) {
  const side = h("div", {class: "e-side"}, pill(r), r.doi ? h("div", {class: "e-doi"}, doiLink(r.doi)) : null);
  return h("article", {class: "entry"},
    h("div", {class: "e-main"},
      h("div", {class: "e-authors"}, authorsShort(r.authors) || "Auteurs non détectés"),
      h("h3", {class: "e-title"}, h("button", {onclick: actions.open, title: "Ouvrir la fiche de vérification"}, r.title || "(titre non détecté)")),
      h("div", {class: "e-ref"}, r.journal ? h("em", {}, r.journal) : null, r.publisher ? h("span", {}, r.publisher) : null, r.year ? h("span", {}, r.year) : null)),
    side,
    h("div", {class: "e-actions"},
      h("button", {class: "text-btn", onclick: actions.open}, "Vérifier la fiche"),
      actions.remove ? h("button", {class: "text-btn danger", onclick: actions.remove}, "Supprimer") : null));
}

/* ---------- import ---------- */
const drop = $("#drop"), input = $("#file");
const fmtSize = (n) => n > 1048576 ? (n / 1048576).toFixed(1).replace(".", ",") + " Mo" : Math.max(1, Math.round(n / 1024)) + " Ko";
function addFiles(list) {
  const incoming = [...list], pdfs = incoming.filter(f => f.name.toLowerCase().endsWith(".pdf"));
  for (const f of pdfs) if (!state.queue.some(q => q.name === f.name && q.size === f.size)) state.queue.push(f);
  const skipped = incoming.length - pdfs.length;
  $("#skipped").hidden = !skipped;
  $("#skipped").textContent = skipped ? skipped + " fichier" + (skipped > 1 ? "s" : "") + " ignoré" + (skipped > 1 ? "s" : "") + " : seuls les PDF sont acceptés." : "";
  drawQueue();
}
function drawQueue() {
  const ul = $("#queue");
  ul.hidden = !state.queue.length || state.busy;       // pendant l'extraction, seul le panneau en direct reste
  ul.replaceChildren(...state.queue.map((f, i) => h("li", {},
    h("span", {class: "nm"}, f.name), h("span", {class: "sz"}, fmtSize(f.size)),
    h("button", {class: "x", "aria-label": "Retirer " + f.name, disabled: state.busy, onclick: () => { state.queue.splice(i, 1); drawQueue(); }}, icon("close")))));
  const n = state.queue.length;
  $("#go").disabled = !n || state.busy;
  $("#go").textContent = n > 1 ? "Extraire les " + n + " articles" : "Extraire les informations";
}
drop.addEventListener("click", () => input.click());
drop.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); input.click(); } });
input.addEventListener("change", () => { addFiles(input.files); input.value = ""; });
["dragenter", "dragover"].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", e => addFiles(e.dataTransfer.files));

// ---- Extraction en direct : le serveur signale les étapes RÉELLES terminées (/api/jobs), l'écran les montre une à une ----
const sleep = (ms) => new Promise(r => setTimeout(r, ms));
const CHECK = '<svg viewBox="0 0 12 12" fill="none" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="m2.5 6.4 2.4 2.4 4.6-5.2"/></svg>';
const n = (k, one, many) => k + " " + (k > 1 ? many : one);
const STEPS = [
  {id: "validate", label: "Vérification du fichier", det: f => f.size_kb ? "PDF valide, " + fmtSize(f.size_kb * 1024) : ""},
  {id: "text", label: "Lecture du texte", det: f => f.n_pages ? n(f.n_pages, "page lue", "pages lues") : ""},
  {id: "header", label: "Titre, auteurs, revue et DOI", det: f => { const k = (f.authors || "").split("; ").filter(Boolean).length; return k ? n(k, "auteur trouvé", "auteurs trouvés") : ""; }},
  {id: "content", label: "Abstract et mots-clés", det: f => { const w = f.abstract ? f.abstract.split(/\s+/).length : 0; return w ? "abstract de " + w + " mots" : ""; }},
  {id: "affil", label: "Affiliations et pays", det: f => f.affiliation_countries ? f.affiliation_countries.split("; ").join(", ") : ""},
  {id: "save", label: "Ajout à la bibliothèque", det: () => "enregistré"},
  {id: "export", label: "Mise à jour du CSV et de l'Excel", det: f => f.csv && f.xlsx ? "les deux fichiers sont à jour" : (f.csv ? "CSV à jour, Excel en attente" : "fichiers en attente")},
];
const FOUND = [["title", "Titre"], ["authors", "Auteurs"], ["journal", "Revue"], ["publisher", "Éditeur"], ["year", "Année"], ["doi", "DOI"],
  ["keywords", "Mots-clés"], ["abstract", "Abstract"], ["corresponding_author", "Correspondant"], ["affiliation_countries", "Pays"]];
const CALM_NOW = "Tout se passe sur ton ordinateur : rien n'est envoyé sur Internet. Un article prend en général quelques secondes.";
const CALM_LONG = "Cette étape prend un peu plus de temps, surtout sur les PDF longs. Tout continue, tu peux laisser la page ouverte.";

function buildLive(name, idx, total) {
  $("#live").classList.remove("done");
  $("#lv-name").textContent = name;
  $("#lv-count").textContent = total > 1 ? "Fichier " + (idx + 1) + " sur " + total : "Un seul fichier";
  $("#steps").replaceChildren(...STEPS.map((st, i) => {
    const dot = h("span", {class: "dot"}); dot.innerHTML = CHECK;          // icône constante
    return h("li", {class: "step " + (i === 0 ? "active" : "pending"), "data-id": st.id}, dot, h("div", {}, h("span", {class: "lbl"}, st.label), h("span", {class: "det"})));
  }));
  $("#found").replaceChildren(...FOUND.flatMap(([k, label]) => [h("dt", {}, label), h("dd", {"data-k": k}, h("span", {class: "sk" + (k === "abstract" || k === "title" ? " long" : "")}))]));
  setCalm(false);
}
function setCalm(long) { $("#calm").textContent = long ? CALM_LONG : CALM_NOW; }
function fillFound(fields) {
  for (const [k] of FOUND) {
    if (!(k in fields)) continue;
    const dd = $('#found dd[data-k="' + k + '"]'), v = fields[k];
    if (!dd) continue;
    let node;
    if (v === "" || v === null || v === undefined) node = h("span", {class: "none"}, "Non trouvé");
    else if (k === "authors") node = h("span", {}, authorsShort(String(v)));
    else if (k === "keywords") node = h("span", {class: "chips"}, String(v).split("; ").slice(0, 6).map(x => h("span", {class: "chip"}, x)));
    else if (k === "affiliation_countries") node = h("span", {}, String(v).split("; ").join(", "));
    else if (k === "abstract") node = h("span", {class: "clamp3"}, String(v));
    else node = h("span", {}, String(v));
    node.classList.add("fresh");
    dd.replaceChildren(node);
  }
}
function applyEvent(ev) {
  const steps = [...document.querySelectorAll("#steps .step")], i = STEPS.findIndex(s => s.id === ev.stage);
  if (i < 0) return;
  steps.forEach((li, j) => {
    if (j < i) { if (li.classList.contains("active")) { li.className = "step done"; } }
    else if (j === i) {
      li.className = "step done";
      const d = STEPS[i].det(ev.fields || {}); li.querySelector(".det").textContent = d;
    } else if (j === i + 1) li.className = "step active";
  });
  fillFound(ev.fields || {});
}
function finishLive(result) {
  const live = $("#live"), steps = [...document.querySelectorAll("#steps .step")], active = steps.find(li => li.classList.contains("active"));
  if (result.status === "error" && active) { active.className = "step failed"; active.querySelector(".det").textContent = "interrompu"; }
  else if (result.status === "duplicate" && active) { active.className = "step stopped"; active.querySelector(".det").textContent = "déjà dans la bibliothèque"; }
  else if (result.status === "ok" || result.status === "partial") { steps.forEach(li => { li.className = "step done"; }); live.classList.add("done"); }
}
async function runJob(file, idx, total) {
  const dwell = total > 4 ? 140 : 480;          // rythme calme : une étape à la fois, sans jamais retarder le travail réel
  buildLive(file.name, idx, total);
  const fd = new FormData();
  fd.append("files", file); fd.append("publisher", $("#pub").value); fd.append("nlp", $("#nlp").checked ? "1" : "0");
  let id;
  try {
    const resp = await fetch("/api/jobs", {method: "POST", body: fd});
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) throw new Error(data.error || "erreur serveur " + resp.status);
    id = data.id;
  } catch (e) { return {filename: file.name, status: "error", reason: e.message}; }
  let shown = 0, lastEvent = Date.now(), failures = 0, job;
  for (;;) {
    try { job = await (await fetch("/api/jobs/" + id)).json(); failures = 0; }
    catch (e) {
      if (++failures > 20) return {filename: file.name, status: "error", reason: "le serveur ne répond plus"};
      await sleep(600); continue;
    }
    while (shown < job.events.length) { applyEvent(job.events[shown++]); lastEvent = Date.now(); setCalm(false); await sleep(dwell); }
    if (job.done) break;
    if (Date.now() - lastEvent > 6000) setCalm(true);
    await sleep(250);
  }
  finishLive(job.result);
  await sleep(job.result.status === "ok" || job.result.status === "partial" ? (total > 4 ? 200 : 900) : 600);
  return job.result;
}
async function upload() {
  const files = state.queue.slice();
  state.results = []; state.busy = true; drawQueue();
  $("#live").hidden = false; $("#to-lib").hidden = true; $("#rnote").hidden = true;
  $("#pbar").max = files.length; $("#pbar").value = 0;
  try {
    for (let i = 0; i < files.length; i++) {
      let res;
      try { res = await runJob(files[i], i, files.length); }
      catch (e) { res = {filename: files[i].name, status: "error", reason: "erreur d'affichage (" + e.message + ")"}; }
      state.results.push(res);
      $("#pbar").value = i + 1;
      renderResults(false);
    }
  } finally {                                    // quoi qu'il arrive, l'écran ne reste jamais figé en « en cours »
    state.queue = []; state.busy = false; drawQueue();
    $("#live").hidden = true;
    renderResults(true);
    await refresh();
  }
}
function resultRow(res, i) {
  const open = () => {
    state.nav = state.results.filter(r => r.record && r.record.id).map(r => r.record.id);
    openDetail(res.record.id);
  };
  if (res.status === "error")
    return h("article", {class: "entry"}, h("div", {class: "e-main"}, h("h3", {class: "e-title"}, res.filename),
      h("p", {class: "reason bad"}, res.reason + ". Vérifie que le PDF contient du texte sélectionnable, puis réessaie.")), h("div", {class: "e-side"}, h("span", {class: "pill bad"}, "Échec")));
  if (res.status === "duplicate") {
    const r = res.record;
    return h("article", {class: "entry"}, h("div", {class: "e-main"},
      h("div", {class: "e-authors"}, res.filename),
      h("h3", {class: "e-title"}, h("button", {onclick: () => { state.nav = [r.id]; openDetail(r.id); }}, r.title || "(titre non détecté)")),
      h("p", {class: "reason"}, "Déjà dans la bibliothèque : " + res.reason + ". Rien n'a été ajouté.")), h("div", {class: "e-side"}, h("span", {class: "pill info"}, "Doublon")));
  }
  state.extras[res.record.id] = res;
  return entry(res.record, {open});
}
function renderResults(done) {
  $("#results").hidden = false;
  const nb = (s) => state.results.filter(r => r.status === s).length;
  const added = nb("ok") + nb("partial"), dup = nb("duplicate"), err = nb("error");
  const bits = [added + " ajouté" + (added > 1 ? "s" : ""), dup ? dup + " doublon" + (dup > 1 ? "s" : "") : "", err ? err + " échec" + (err > 1 ? "s" : "") : ""].filter(Boolean);
  $("#rtitle").textContent = done ? "Terminé : " + bits.join(", ") : "Résultats en cours";
  $("#to-lib").hidden = !(done && added);
  const ex = state.results.map(r => r.export).filter(Boolean), errs = [...new Set(ex.flatMap(e => e.errors || []))], note = $("#rnote");
  note.hidden = !(done && ex.length);                       // un doublon ou un échec n'a pas d'export : rien à dire alors
  if (done && ex.length) {
    note.className = "note" + (errs.length ? " err" : "");
    note.textContent = errs.length ? errs.join(" ") : "Le CSV et l'Excel du dataset sont à jour : " + ex[ex.length - 1].dir;
  }
  $("#rlist").replaceChildren(...state.results.map(resultRow));
}
$("#go").addEventListener("click", upload);

/* ---------- bibliothèque ---------- */
async function loadExport() {
  try {
    const st = await (await fetch("/api/export-status")).json(), bar = $("#dsbar");
    const errs = [st.csv.error, st.xlsx.error].filter(Boolean), last = [st.csv.at, st.xlsx.at].filter(Boolean).sort().pop();
    bar.hidden = !(last || errs.length);
    bar.classList.toggle("warn", errs.length > 0);
    $("#dstext").replaceChildren(
      "Ton dataset est enregistré dans ", h("code", {}, st.dir), " : ", h("code", {}, st.csv.file), " et ", h("code", {}, st.xlsx.file),
      ". Il est mis à jour automatiquement à chaque import et à chaque suppression." + (last ? " Dernière mise à jour : " + last.slice(11, 16) + "." : ""),
      errs.length ? " " + errs.join(" ") : "");
  } catch (e) { /* bandeau facultatif */ }
}
$("#dsrefresh").addEventListener("click", async () => { await fetch("/api/export", {method: "POST"}); await loadExport(); });
async function refresh() {
  loadExport();
  try {
    const data = await (await fetch("/api/papers")).json();
    state.papers = data.papers;
  } catch (e) { /* on garde la liste précédente */ }
  $("#count").textContent = state.papers.length;
  drawLibrary();
}
function drawLibrary() {
  const all = state.papers;
  $("#n-all").textContent = all.length;
  $("#n-complete").textContent = all.filter(p => p.quality === "complete").length;
  $("#n-review").textContent = all.filter(p => p.quality !== "complete").length;
  const sel = $("#pubf"), pubs = [...new Set(all.map(p => p.publisher).filter(Boolean))].sort();
  sel.replaceChildren(h("option", {value: ""}, "Tous les éditeurs"), ...pubs.map(p => h("option", {value: p}, p)));
  if (!pubs.includes(state.pub)) state.pub = "";
  sel.value = state.pub;

  const q = state.q.trim().toLowerCase();
  let rows = all.filter(p =>
    (state.filter === "all" || (state.filter === "complete") === (p.quality === "complete")) &&
    (!state.pub || p.publisher === state.pub) &&
    (!q || [p.title, p.authors, p.keywords, p.doi, p.journal, p.publisher, p.affiliation_countries].join(" ").toLowerCase().includes(q)));
  if (state.sort === "year") rows = rows.slice().sort((a, b) => (+b.year || 0) - (+a.year || 0));
  else if (state.sort === "title") rows = rows.slice().sort((a, b) => (a.title || "").localeCompare(b.title || "", "fr"));

  const box = $("#lib");
  $("#sum").textContent = all.length ? rows.length + " article" + (rows.length > 1 ? "s" : "") + " affiché" + (rows.length > 1 ? "s" : "") + " sur " + all.length : "";
  if (!rows.length) {
    box.replaceChildren(all.length
      ? h("div", {class: "empty"}, h("strong", {}, "Aucun article ne correspond"), "Modifie la recherche ou retire un filtre.",
          h("div", {}, h("button", {class: "btn", onclick: () => { state.q = ""; state.filter = "all"; state.pub = ""; $("#q").value = ""; syncSeg(); drawLibrary(); }}, "Réinitialiser les filtres")))
      : h("div", {class: "empty"}, h("strong", {}, "Ta bibliothèque est vide"), "Importe un premier PDF pour voir ses informations ici.",
          h("div", {}, h("button", {class: "btn primary", onclick: () => setView("import")}, "Importer des articles"))));
    return;
  }
  const ids = rows.map(r => r.id);
  box.replaceChildren(...rows.map(p => entry(p, {
    open: () => { state.nav = ids; openDetail(p.id); },
    remove: () => remove(p),
  })));
}
function syncSeg() { document.querySelectorAll(".seg button").forEach(b => b.setAttribute("aria-pressed", String(b.dataset.f === state.filter))); }
document.querySelectorAll(".seg button").forEach(b => b.addEventListener("click", () => { state.filter = b.dataset.f; syncSeg(); drawLibrary(); }));
$("#q").addEventListener("input", e => { state.q = e.target.value; drawLibrary(); });
$("#pubf").addEventListener("change", e => { state.pub = e.target.value; drawLibrary(); });
$("#sort").addEventListener("change", e => { state.sort = e.target.value; drawLibrary(); });
document.addEventListener("click", e => { const m = $("#export"); if (m.open && !m.contains(e.target)) m.open = false; });

async function remove(p) {
  if (!confirm("Supprimer « " + (p.title || "cet article") + " » de la bibliothèque ?\nLe PDF enregistré sera aussi supprimé.")) return;
  const resp = await fetch("/api/papers/" + p.id, {method: "DELETE"});
  if (!resp.ok) {
    const err = await resp.json().catch(() => ({}));
    alert(err.error || "Suppression impossible (erreur " + resp.status + ").");
    return;
  }
  await refresh();
}

/* ---------- fiche de vérification ---------- */
const dlg = $("#dlg");
$("#prev").append(icon("left")); $("#next").append(icon("right"));
const none = (r, fieldKey) => h("span", {class: "none"}, (r.absent || []).includes(fieldKey) ? "Non indiqué dans l’article" : "Non détecté");
function field(r, label, value, node, fieldKey) {
  return [h("dt", {}, label), h("dd", {}, value ? h("span", {class: "val"}, node || value) : none(r, fieldKey))];
}
function fiche(r, extra) {
  const root = h("div", {});
  root.append(h("h2", {}, r.title || "(titre non détecté)"),
    h("div", {class: "fiche-meta"}, pill(r), r.uploaded_at ? h("span", {}, "Ajouté le " + r.uploaded_at.slice(0, 10) + " à " + r.uploaded_at.slice(11, 16)) : null, r.n_pages ? h("span", {}, r.n_pages + (+r.n_pages > 1 ? " pages" : " page")) : null));

  const todo = problems(r);
  if (todo.length) root.append(h("h3", {}, "À vérifier sur le PDF"), h("ul", {class: "todo"}, todo.map(t => h("li", {}, t))));

  let map = [];
  try { map = JSON.parse(r.author_affiliation_map || "[]"); } catch (e) { /* pas de carte auteurs/affiliations */ }
  const authors = map.length
    ? h("ul", {class: "plain"}, map.map(m => h("li", {}, m.author,
        (m.markers || []).filter(x => x !== "✉").length ? h("sup", {}, " " + m.markers.filter(x => x !== "✉").join(",")) : null,
        m.author === r.corresponding_author ? h("span", {class: "corr"}, "correspondant") : null)))
    : (r.authors ? h("span", {}, r.authors.split("; ").join(", ")) : null);

  root.append(h("h3", {}, "Référence"));
  root.append(h("dl", {class: "f"},
    ...field(r, LABELS.authors, r.authors, authors, "authors"),
    ...field(r, LABELS.journal, r.journal, h("em", {}, r.journal), "journal"),
    ...field(r, LABELS.publisher, r.publisher, null, "publisher"), ...field(r, LABELS.year, r.year, null, "year"),
    ...field(r, LABELS.doi, r.doi, doiLink(r.doi), "doi")));

  const affs = (r.affiliations || "").split("; ").filter(Boolean);
  root.append(h("h3", {}, "Affiliations"));
  root.append(affs.length ? h("ul", {class: "plain"}, affs.map(a => h("li", {}, a))) : none(r, "affiliations"));
  if (r.affiliation_orgs || r.affiliation_countries)
    root.append(h("dl", {class: "f", style: "margin-top:12px"},
      r.affiliation_orgs ? [h("dt", {}, "Organisations"), h("dd", {}, r.affiliation_orgs.split("; ").join(", "))] : null,
      r.affiliation_countries ? [h("dt", {}, "Pays"), h("dd", {}, r.affiliation_countries.split("; ").join(", "))] : null));

  root.append(h("h3", {}, "Contact"));
  root.append(h("dl", {class: "f"},
    ...field(r, LABELS.corresponding_author, r.corresponding_author, null, "corresponding_author"),
    ...field(r, LABELS.corresponding_email, r.corresponding_email,
      r.corresponding_email ? h("a", {href: "mailto:" + r.corresponding_email.split("; ")[0]}, r.corresponding_email) : null, "corresponding_email")));

  const words = r.abstract ? r.abstract.split(/\s+/).length : 0;
  root.append(h("h3", {}, "Abstract", words ? h("small", {}, words + " mots") : null));
  root.append(r.abstract ? h("p", {class: "abs"}, r.abstract) : none(r, "abstract"));

  root.append(h("h3", {}, "Mots-clés"));
  root.append(r.keywords ? h("div", {class: "chips"}, r.keywords.split("; ").map(k => h("span", {class: "chip"}, k))) : none(r, "keywords"));
  if (extra && extra.top_terms && extra.top_terms.length) {
    root.append(h("h3", {}, "Termes fréquents de l'abstract"));
    root.append(h("div", {class: "chips"}, extra.top_terms.map(t => h("span", {class: "chip"}, t[0] + " (" + t[1] + ")"))));
  }

  const how = [["publisher_source", "Éditeur lu via"], ["journal_source", "Revue lue via"], ["title_source", "Titre lu via"],
    ["doi_source", "DOI lu via"], ["year_source", "Année lue via"], ["abstract_source", "Abstract lu via"]].filter(([k]) => r[k]);
  const infos = (r.issues || []).filter(i => i.level === "info");
  root.append(h("details", {class: "tech"}, h("summary", {}, "Détails techniques"),
    infos.length ? h("ul", {class: "plain", style: "margin-top:12px"}, infos.map(i => h("li", {}, i.text))) : null,
    h("dl", {class: "f"}, how.map(([k, l]) => [h("dt", {}, l), h("dd", {}, r[k])]), r.text_engine ? [h("dt", {}, "Moteur de texte"), h("dd", {}, r.text_engine)] : null),
    r.raw_text_preview ? [h("p", {style: "margin:14px 0 0;color:var(--muted);font-size:14px"}, "Début du texte brut extrait"), h("pre", {class: "raw"}, r.raw_text_preview)] : null));
  return root;
}
async function openDetail(id) {
  state.navIdx = state.nav.indexOf(id);
  if (state.navIdx < 0) { state.nav = [id]; state.navIdx = 0; }
  let rec;
  try {
    const resp = await fetch("/api/papers/" + id);
    if (!resp.ok) throw new Error();
    rec = await resp.json();
  } catch (e) { alert("Impossible d'ouvrir cette fiche. Recharge la page et réessaie."); return; }
  const extra = (state.extras[id] || {});
  $("#vfields").replaceChildren(fiche(rec, extra)); $("#vfields").scrollTop = 0;
  $("#vframe").src = "/pdf/" + id + "#view=FitH";
  $("#vopen").href = "/pdf/" + id;
  $("#vpos").textContent = state.nav.length > 1 ? (state.navIdx + 1) + " sur " + state.nav.length : "";
  $("#prev").disabled = state.navIdx <= 0; $("#next").disabled = state.navIdx >= state.nav.length - 1;
  if (!dlg.open) dlg.showModal();
}
const step = (d) => { const id = state.nav[state.navIdx + d]; if (id) openDetail(id); };
$("#prev").addEventListener("click", () => step(-1));
$("#next").addEventListener("click", () => step(1));
$("#close").addEventListener("click", () => dlg.close());
dlg.addEventListener("close", () => { $("#vframe").src = "about:blank"; });
dlg.addEventListener("click", e => { if (e.target === dlg) dlg.close(); });
dlg.addEventListener("keydown", e => { if (e.altKey && e.key === "ArrowLeft") step(-1); if (e.altKey && e.key === "ArrowRight") step(1); });

/* ---------- moteurs (pied de page) ---------- */
async function engines() {
  try {
    const st = await (await fetch("/api/status")).json();
    const mk = (ok, label) => h("span", {class: ok ? "on" : "off"}, label + (ok ? " actif" : " indisponible"));
    $("#engines").replaceChildren(mk(st.pymupdf, "PyMuPDF"), mk(st.spacy, "spaCy"), mk(st.ocr === "ok", "OCR Tesseract"));
  } catch (e) { /* pied de page facultatif */ }
}
engines();
setView(location.hash === "#bibliotheque" ? "library" : "import");
refresh();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    import os
    port = int(os.environ.get("PORT", 5050))     # 5000 est souvent pris (MLflow, AirPlay...) : défaut 5050, modifiable
    export_files()                                  # CSV et Excel du dataset à jour dès le démarrage
    print(f"PaperExtract : http://127.0.0.1:{port}   (Ctrl+C pour arrêter)")
    print(f"Dataset      : {EXPORT_CSV}  et  {EXPORT_XLSX}  (mis à jour à chaque dépôt)")
    app.run(host="127.0.0.1", port=port, debug=False)
