#!/usr/bin/env python3
"""Collecter des articles scientifiques en PDF ouvert avant papers_pipeline.py.

Depuis le dossier du projet :
    python collect_papers.py --target-total 100

Les PDF existants sont conservés. Le script évite les doublons connus, écrit
data/collection_manifest.csv et exporte le dataset vers de nouveaux fichiers
(papers_dataset_100.csv/.xlsx) sans remplacer data/papers_dataset.csv.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import re
import subprocess
import sys
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


PROJECT_DIR = Path(__file__).resolve().parent
OPENALEX_WORKS_URL = "https://api.openalex.org/works"
DEFAULT_QUERY = '"machine learning" OR "artificial intelligence" OR "deep learning"'
DEFAULT_SELECT = ",".join(
    (
        "id",
        "doi",
        "title",
        "publication_year",
        "type",
        "primary_location",
        "best_oa_location",
        "locations",
        "open_access",
    )
)
MANIFEST_FIELDS = (
    "collected_at",
    "query",
    "openalex_id",
    "doi",
    "title",
    "year",
    "publisher_or_host",
    "oa_version",
    "landing_page_url",
    "pdf_url",
    "pdf_path",
    "sha256",
    "status",
    "details",
)
DOI_RE = re.compile(r"\b10\.\d{4,9}/[-._;()/:A-Z0-9]+", re.IGNORECASE)
INVALID_WINDOWS_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def project_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_DIR / path).resolve()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def normalize_doi(value: str | None) -> str:
    if not value:
        return ""
    doi = value.strip().lower()
    doi = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", doi)
    doi = doi.removeprefix("doi:").strip()
    return doi.rstrip(".,;:)]}>")


def normalize_title(value: str | None) -> str:
    if not value:
        return ""
    decomposed = unicodedata.normalize("NFKD", value.casefold())
    return "".join(ch for ch in decomposed if ch.isalnum())


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_folder_name(value: str | None) -> str:
    name = (value or "Autre").strip()
    aliases = (
        ("Elsevier", ("elsevier",)),
        ("IEEE", ("ieee", "institute of electrical and electronics engineers")),
        ("MDPI", ("mdpi", "multidisciplinary digital publishing institute")),
        ("Springer_Nature", ("springer nature", "springer")),
        ("Taylor_and_Francis", ("taylor & francis", "taylor and francis", "informa")),
        ("Wiley", ("wiley",)),
        ("Frontiers", ("frontiers",)),
        ("PLOS", ("plos",)),
        ("Nature", ("nature portfolio", "nature publishing")),
    )
    folded = name.casefold()
    for canonical, needles in aliases:
        if any(needle in folded for needle in needles):
            return canonical
    name = INVALID_WINDOWS_CHARS.sub("_", name)
    name = re.sub(r"\s+", "_", name).strip(" ._")[:64]
    if not name or name.upper() in {"CON", "PRN", "AUX", "NUL"}:
        return "Autre"
    return name


def location_source_name(location: dict[str, Any] | None) -> str:
    if not location:
        return ""
    source = location.get("source") or {}
    return str(source.get("host_organization_name") or source.get("display_name") or "").strip()


def choose_oa_pdf(work: dict[str, Any]) -> tuple[str, dict[str, Any] | None]:
    best = work.get("best_oa_location")
    candidates: list[dict[str, Any]] = []
    if isinstance(best, dict):
        candidates.append(best)
    primary = work.get("primary_location")
    if isinstance(primary, dict) and primary not in candidates:
        candidates.append(primary)
    for location in work.get("locations") or []:
        if isinstance(location, dict) and location not in candidates:
            candidates.append(location)

    for location in candidates:
        is_best_open = location is best and bool((work.get("open_access") or {}).get("is_oa"))
        if not (location.get("is_oa") is True or is_best_open):
            continue
        url = str(location.get("pdf_url") or "").strip()
        if urlparse(url).scheme in {"http", "https"}:
            return url, location
    return "", None


def publisher_for(work: dict[str, Any], oa_location: dict[str, Any] | None) -> str:
    primary = work.get("primary_location") or {}
    primary_source = primary.get("source") or {}
    return str(
        primary_source.get("host_organization_name")
        or primary_source.get("display_name")
        or location_source_name(oa_location)
        or "Autre"
    ).strip()


def filename_for(work: dict[str, Any]) -> str:
    doi = normalize_doi(work.get("doi"))
    base = doi if doi else str(work.get("id") or "article").rsplit("/", 1)[-1]
    base = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._")[:150]
    return (base or "article") + ".pdf"


def read_csv_signatures(csv_path: Path) -> tuple[set[str], set[str]]:
    dois: set[str] = set()
    titles: set[str] = set()
    if not csv_path.is_file():
        return dois, titles
    try:
        with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                doi = normalize_doi(row.get("doi"))
                title = normalize_title(row.get("title"))
                if doi:
                    dois.add(doi)
                if title:
                    titles.add(title)
    except (OSError, csv.Error) as exc:
        print(f"Attention : lecture de {csv_path} impossible ({exc}).")
    return dois, titles


def read_manifest_signatures(manifest_path: Path) -> tuple[set[str], set[str]]:
    dois: set[str] = set()
    titles: set[str] = set()
    if not manifest_path.is_file():
        return dois, titles
    try:
        with manifest_path.open("r", encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                if row.get("status") == "downloaded":
                    doi = normalize_doi(row.get("doi"))
                    title = normalize_title(row.get("title"))
                    if doi:
                        dois.add(doi)
                    if title:
                        titles.add(title)
    except (OSError, csv.Error) as exc:
        print(f"Attention : lecture de {manifest_path} impossible ({exc}).")
    return dois, titles


def extract_existing_dois(pdf_paths: list[Path]) -> set[str]:
    """Repérer les DOI des PDF présents, y compris ceux hors dataset actuel."""
    try:
        from PyPDF2 import PdfReader
    except ImportError:
        return set()

    dois: set[str] = set()
    for pdf_path in pdf_paths:
        try:
            reader = PdfReader(str(pdf_path), strict=False)
            first_pages = "\n".join((page.extract_text() or "") for page in reader.pages[:2])
            for match in DOI_RE.findall(first_pages):
                doi = normalize_doi(match)
                if doi:
                    dois.add(doi)
        except Exception:
            continue
    return dois


def create_session() -> requests.Session:
    retry = Retry(
        total=4,
        connect=4,
        read=3,
        backoff_factor=1.0,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset({"GET"}),
        respect_retry_after_header=True,
    )
    adapter = HTTPAdapter(max_retries=retry)
    session = requests.Session()
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update({"User-Agent": "ScientificPapersCollector/1.0"})
    return session


def append_manifest(manifest_path: Path, row: dict[str, Any]) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    needs_header = not manifest_path.exists() or manifest_path.stat().st_size == 0
    with manifest_path.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=MANIFEST_FIELDS, extrasaction="ignore")
        if needs_header:
            writer.writeheader()
        writer.writerow({field: row.get(field, "") for field in MANIFEST_FIELDS})


def record_result(
    manifest_path: Path,
    query: str,
    work: dict[str, Any],
    status: str,
    details: str = "",
    oa_location: dict[str, Any] | None = None,
    pdf_url: str = "",
    pdf_path: Path | None = None,
    digest: str = "",
) -> None:
    append_manifest(
        manifest_path,
        {
            "collected_at": utc_now(),
            "query": query,
            "openalex_id": work.get("id", ""),
            "doi": normalize_doi(work.get("doi")),
            "title": work.get("title", ""),
            "year": work.get("publication_year", ""),
            "publisher_or_host": publisher_for(work, oa_location),
            "oa_version": (oa_location or {}).get("version", ""),
            "landing_page_url": (oa_location or {}).get("landing_page_url", ""),
            "pdf_url": pdf_url,
            "pdf_path": str(pdf_path) if pdf_path else "",
            "sha256": digest,
            "status": status,
            "details": details,
        },
    )


def download_pdf(
    session: requests.Session,
    url: str,
    destination: Path,
    max_bytes: int,
    timeout: tuple[int, int],
) -> tuple[str, str]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".part")
    digest = hashlib.sha256()
    total = 0
    header = bytearray()
    try:
        with session.get(url, stream=True, allow_redirects=True, timeout=timeout) as response:
            response.raise_for_status()
            length = response.headers.get("Content-Length")
            if length and int(length) > max_bytes:
                raise ValueError(f"fichier supérieur à la limite de {max_bytes // (1024 * 1024)} Mo")
            with temporary.open("wb") as output:
                for chunk in response.iter_content(chunk_size=128 * 1024):
                    if not chunk:
                        continue
                    total += len(chunk)
                    if total > max_bytes:
                        raise ValueError(f"fichier supérieur à la limite de {max_bytes // (1024 * 1024)} Mo")
                    if len(header) < 1024:
                        header.extend(chunk[: 1024 - len(header)])
                    output.write(chunk)
                    digest.update(chunk)
        if b"%PDF-" not in header:
            raise ValueError("la réponse reçue n’est pas un PDF")
        if total == 0:
            raise ValueError("fichier vide")
        os.replace(temporary, destination)
        return digest.hexdigest(), ""
    except Exception as exc:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass
        return "", f"{type(exc).__name__}: {exc}"


def api_params(query: str, page: int, args: argparse.Namespace) -> dict[str, Any]:
    filters = ["type:article", "is_oa:true", "has_pdf_url:true"]
    if args.start_year:
        filters.append(f"from_publication_date:{args.start_year}-01-01")
    if args.end_year:
        filters.append(f"to_publication_date:{args.end_year}-12-31")
    params: dict[str, Any] = {
        "search": query,
        "filter": ",".join(filters),
        "per_page": 100,
        "page": page,
        "select": DEFAULT_SELECT,
    }
    api_key = os.environ.get("OPENALEX_API_KEY", "").strip()
    if api_key:
        params["api_key"] = api_key
    return params


def collect(args: argparse.Namespace) -> tuple[int, int, int]:
    root = project_path(args.root)
    manifest_path = project_path(args.manifest)
    source_csv = project_path(args.known_dataset)
    existing_pdfs = sorted(root.rglob("*.pdf")) if root.exists() else []
    downloaded_total = len(existing_pdfs)
    needed = max(0, args.target_total - downloaded_total)
    print(f"Dossier : {root}")
    print(f"PDF déjà présents : {downloaded_total} ; cible : {args.target_total} ; à trouver : {needed}.")
    print(f"Recherche OpenAlex : {args.query}")
    if needed == 0:
        return downloaded_total, 0, 0

    known_dois, known_titles = read_csv_signatures(source_csv)
    manifest_dois, manifest_titles = read_manifest_signatures(manifest_path)
    known_dois.update(manifest_dois)
    known_titles.update(manifest_titles)
    known_dois.update(extract_existing_dois(existing_pdfs))
    known_hashes: set[str] = set()
    for existing in existing_pdfs:
        try:
            known_hashes.add(sha256_file(existing))
        except OSError:
            continue

    session = create_session()
    downloaded_new = 0
    failed = 0
    pages_scanned = 0
    max_bytes = args.max_file_mb * 1024 * 1024
    if os.environ.get("OPENALEX_API_KEY", "").strip():
        print("Clé OpenAlex détectée dans OPENALEX_API_KEY.")

    for page in range(1, args.max_pages + 1):
        try:
            response = session.get(
                OPENALEX_WORKS_URL,
                params=api_params(args.query, page, args),
                timeout=(15, 60),
            )
            response.raise_for_status()
            payload = response.json()
            works = payload.get("results") or []
        except Exception as exc:
            print(f"Recherche interrompue à la page {page} : {type(exc).__name__}: {exc}")
            failed += 1
            break

        pages_scanned += 1
        if not works:
            break
        for work in works:
            if downloaded_total >= args.target_total:
                break
            title = str(work.get("title") or "").strip()
            doi = normalize_doi(work.get("doi"))
            normalized_title = normalize_title(title)
            if (doi and doi in known_dois) or (normalized_title and normalized_title in known_titles):
                record_result(manifest_path, args.query, work, "skipped_duplicate_metadata", "DOI ou titre déjà connu")
                continue

            pdf_url, oa_location = choose_oa_pdf(work)
            if not pdf_url or not title:
                failed += 1
                record_result(
                    manifest_path,
                    args.query,
                    work,
                    "skipped_no_direct_pdf",
                    "aucun lien PDF ouvert direct",
                    oa_location,
                )
                continue

            publisher = publisher_for(work, oa_location)
            destination = root / safe_folder_name(publisher) / filename_for(work)
            if destination.exists():
                failed += 1
                record_result(
                    manifest_path,
                    args.query,
                    work,
                    "skipped_existing_path",
                    "le nom de fichier existe déjà",
                    oa_location,
                    pdf_url,
                    destination,
                )
                continue

            digest, error = download_pdf(
                session,
                pdf_url,
                destination,
                max_bytes=max_bytes,
                timeout=(15, args.download_timeout),
            )
            if error:
                failed += 1
                record_result(
                    manifest_path,
                    args.query,
                    work,
                    "download_failed",
                    error,
                    oa_location,
                    pdf_url,
                )
                print(f"Échec : {title[:90]} — {error}")
                time.sleep(args.delay)
                continue
            if digest in known_hashes:
                destination.unlink(missing_ok=True)
                failed += 1
                record_result(
                    manifest_path,
                    args.query,
                    work,
                    "skipped_duplicate_file",
                    "empreinte PDF déjà présente",
                    oa_location,
                    pdf_url,
                    digest=digest,
                )
                time.sleep(args.delay)
                continue

            downloaded_total += 1
            downloaded_new += 1
            known_hashes.add(digest)
            if doi:
                known_dois.add(doi)
            if normalized_title:
                known_titles.add(normalized_title)
            record_result(
                manifest_path,
                args.query,
                work,
                "downloaded",
                "",
                oa_location,
                pdf_url,
                destination,
                digest,
            )
            print(f"[{downloaded_total}/{args.target_total}] {destination.relative_to(PROJECT_DIR)} — {title[:100]}")
            time.sleep(args.delay)

        if downloaded_total >= args.target_total or len(works) < 100:
            break

    session.close()
    print(
        f"Collecte terminée : {downloaded_new} nouveau(x) PDF ; {downloaded_total} au total ; "
        f"{failed} candidat(s) ignoré(s)/en échec ; {pages_scanned} page(s) de recherche."
    )
    return downloaded_total, downloaded_new, failed


def build_dataset(args: argparse.Namespace) -> int:
    pipeline = PROJECT_DIR / "papers_pipeline.py"
    if not pipeline.is_file():
        print(f"Pipeline introuvable : {pipeline}")
        return 1
    root = project_path(args.root)
    manifest_path = project_path(args.manifest)
    out_csv = project_path(args.out)
    out_xlsx = project_path(args.xlsx) if args.xlsx else None
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    if out_xlsx:
        out_xlsx.parent.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        str(pipeline),
        "--root",
        str(root),
        "--build",
        "--out",
        str(out_csv),
        "--manifest",
        str(manifest_path),
        "--metadata-fallback",
        "openalex",
    ]
    if out_xlsx:
        command.extend(("--xlsx", str(out_xlsx)))
    print("\nConstruction du dataset à partir du dossier papers/…")
    environment = os.environ.copy()
    environment["PYTHONIOENCODING"] = "utf-8:replace"
    completed = subprocess.run(command, cwd=PROJECT_DIR, check=False, env=environment)
    return int(completed.returncode or 0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Trouver des articles en accès ouvert, ranger leurs PDF, puis alimenter papers_pipeline.py."
    )
    parser.add_argument("--target-total", type=int, default=100, help="nombre total de PDF visé (défaut : 100)")
    parser.add_argument("--root", default="papers", help="dossier racine du corpus (défaut : papers)")
    parser.add_argument("--query", default=DEFAULT_QUERY, help="requête OpenAlex ; défaut : IA et apprentissage automatique")
    parser.add_argument("--start-year", type=int, help="année de publication minimale, facultative")
    parser.add_argument("--end-year", type=int, help="année de publication maximale, facultative")
    parser.add_argument("--max-pages", type=int, default=100, help="nombre maximal de pages OpenAlex à parcourir")
    parser.add_argument("--max-file-mb", type=int, default=25, help="taille maximale autorisée par PDF (défaut : 25 Mo)")
    parser.add_argument("--download-timeout", type=int, default=90, help="délai maximal par PDF, en secondes")
    parser.add_argument("--delay", type=float, default=0.3, help="pause entre téléchargements, en secondes")
    parser.add_argument("--manifest", default="data/collection_manifest.csv", help="journal détaillé de collecte")
    parser.add_argument("--known-dataset", default="data/papers_dataset.csv", help="dataset consulté pour éviter les doublons")
    parser.add_argument("--out", default="data/papers_dataset_100.csv", help="nouvel export CSV du pipeline")
    parser.add_argument("--xlsx", default="data/papers_dataset_100.xlsx", help="nouvel export Excel du pipeline")
    parser.add_argument("--skip-build", action="store_true", help="télécharger les PDF sans lancer le pipeline ensuite")
    args = parser.parse_args()
    if args.target_total < 0:
        parser.error("--target-total doit être positif ou nul")
    if args.max_pages < 1 or args.max_file_mb < 1 or args.download_timeout < 1 or args.delay < 0:
        parser.error("--max-pages, --max-file-mb et --download-timeout doivent être positifs ; --delay doit être positif ou nul")
    if args.start_year and args.end_year and args.start_year > args.end_year:
        parser.error("--start-year ne peut pas être postérieur à --end-year")
    if not args.query.strip():
        parser.error("--query ne peut pas être vide")
    return args


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args()
    if args.target_total == 0:
        print("La cible est 0 : aucune collecte demandée.")
        return 0
    total, downloaded_new, _ = collect(args)
    if total < args.target_total:
        print(f"Attention : objectif non atteint ({total}/{args.target_total} PDF). Consulte le journal de collecte pour les causes.")
    if args.skip_build:
        return 0
    if downloaded_new > 0 or total >= args.target_total:
        return build_dataset(args)
    print("Pipeline non lancé : aucun PDF nouveau n’a été obtenu.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
