"""Fallback bibliographique du manifeste, OpenAlex et Crossref pour les champs absents des PDF.

Le module ne remplace jamais une valeur déjà extraite du document. Il complète
uniquement les champs vides, conserve la provenance et continue sans erreur si
les services bibliographiques ne sont pas joignables.
"""
from __future__ import annotations

import csv
import html
import json
import os
import re
import tempfile
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

try:
    import requests
except ImportError:  # le pipeline PDF reste utilisable hors ligne / sans requests
    requests = None


OPENALEX_WORKS_URL = "https://api.openalex.org/works"
CROSSREF_WORKS_URL = "https://api.crossref.org/works"
EMAIL_RE = re.compile(r"[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}", re.IGNORECASE)
SELECT_FIELDS = ",".join(
    (
        "id",
        "doi",
        "title",
        "publication_year",
        "primary_location",
        "best_oa_location",
        "authorships",
        "abstract_inverted_index",
        "corresponding_author_ids",
        "keywords",
    )
)
DOI_RE = re.compile(r"^10\.\d{4,9}/\S+$", re.IGNORECASE)
WORK_ID_RE = re.compile(r"(?:^|/)(W\d+)$", re.IGNORECASE)
PROJECT_DIR = Path(__file__).resolve().parent


def normalize_doi(value: Any) -> str:
    doi = str(value or "").strip().lower()
    doi = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", doi)
    doi = re.sub(r"^doi:\s*", "", doi)
    doi = doi.rstrip(".,;:)]}>\"'")
    return doi if DOI_RE.fullmatch(doi) else ""


def normalize_work_id(value: Any) -> str:
    match = WORK_ID_RE.search(str(value or "").strip())
    return match.group(1).upper() if match else ""


def _normalized_text(value: Any) -> str:
    value = unicodedata.normalize("NFKD", str(value or ""))
    value = "".join(char for char in value if not unicodedata.combining(char))
    return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()


def _name_tokens(value: Any) -> list[str]:
    return [token for token in _normalized_text(value).split() if len(token) >= 4]


def _looks_like_person_name(value: Any) -> bool:
    words = _normalized_text(value).split()
    if not words or any(word in {
        "artificial", "intelligence", "computer", "science", "engineering", "information",
        "technology", "model", "review", "research", "study", "article", "department",
        "university", "institution", "abstract", "keywords", "editorial",
    } for word in words):
        return False
    return len(words) >= 2 or (len(words) == 1 and len(words[0]) >= 3)


def _clean_crossref_abstract(value: Any) -> str:
    text = html.unescape(str(value or ""))
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    return re.sub(r"(?i)^abstract\s*[:.]?\s*", "", text)


def _matched_pdf_emails(record: dict[str, Any], metadata_authors: list[str] | None = None) -> list[str]:
    """Finds PDF emails whose local part uniquely matches a known corresponding author."""
    text = str(record.get("raw_text") or "")
    if not text:
        return []
    corresponding = [
        value.strip() for value in str(record.get("corresponding_author") or "").split(";")
        if value.strip()
    ]
    authors = [value.strip() for value in str(record.get("authors") or "").split(";") if value.strip()]
    authors.extend(value.strip() for value in (metadata_authors or []) if value.strip())
    authors = list(dict.fromkeys(authors))
    if not corresponding or not authors:
        return []
    corresponding_keys = {_normalized_text(value) for value in corresponding}
    all_emails = list(dict.fromkeys(email.lower().rstrip(".") for email in EMAIL_RE.findall(text)))
    author_keys = {_normalized_text(value) for value in authors}
    if (
        len(authors) == 1
        and len(corresponding) == 1
        and author_keys == corresponding_keys
        and len(all_emails) == 1
    ):
        return all_emails
    found: list[str] = []
    for email in EMAIL_RE.findall(text):
        local_raw = email.split("@", 1)[0].lower()
        local = re.sub(r"[^a-z0-9]", "", local_raw)
        local_parts = set(re.findall(r"[a-z0-9]+", local_raw))
        matching_authors = [
            author for author in authors
            if any(token in local for token in _name_tokens(author))
            or any(
                len(token) >= 3 and token in local_parts
                for token in _normalized_text(author).split()
            )
        ]
        matching_keys = {_normalized_text(author) for author in matching_authors}
        if len(matching_keys) == 1 and matching_keys.issubset(corresponding_keys):
            normalized_email = email.lower().rstrip(".")
            if normalized_email not in found:
                found.append(normalized_email)
    return found


def _crossref_title_key(title: str, year: Any, authors: list[str]) -> str:
    first_author = _normalized_text(authors[0]).split()[-1] if authors and _normalized_text(authors[0]) else ""
    return f"{_normalized_text(title)}|{str(year or '').strip()}|{first_author}"


def _crossref_year(item: dict[str, Any]) -> int | None:
    for key in ("published", "published-print", "published-online", "issued"):
        value = item.get(key)
        parts = value.get("date-parts") if isinstance(value, dict) else None
        if isinstance(parts, list) and parts and isinstance(parts[0], list) and parts[0]:
            try:
                return int(parts[0][0])
            except (TypeError, ValueError):
                continue
    return None


def _crossref_doi_by_title(
    title: str,
    year: Any,
    authors: list[str],
    cache: dict[str, Any],
    online: bool,
) -> tuple[str, str, str, bool]:
    """Looks up DOI/abstract by title; accepts only a close title/year/author match."""
    title = str(title or "").strip()
    key = _crossref_title_key(title, year, authors)
    cached = cache.setdefault("crossref_by_title", {}).get(key)
    if isinstance(cached, dict):
        return normalize_doi(cached.get("doi")), _clean_crossref_abstract(cached.get("abstract")), "", False
    if not online or not title or requests is None:
        return "", "", "", False

    session = requests.Session()
    session.headers.update({"User-Agent": "ScientificPapersPipeline/1.0"})
    try:
        response = session.get(
            CROSSREF_WORKS_URL,
            params={
                "query.title": title,
                "rows": "5",
                "select": "DOI,title,author,published,published-print,published-online,issued,abstract",
            },
            timeout=(3.05, 12),
        )
        response.raise_for_status()
        payload = response.json()
        message = payload.get("message") if isinstance(payload, dict) else {}
        items = message.get("items", []) if isinstance(message, dict) else []
    except Exception as exc:  # Crossref must never prevent local PDF extraction
        return "", "", type(exc).__name__, False
    finally:
        session.close()

    normalized_title = _normalized_text(title)
    source_year = None
    try:
        source_year = int(year) if str(year or "").strip() else None
    except (TypeError, ValueError):
        pass
    source_surname = _normalized_text(authors[0]).split()[-1:] if authors else []
    candidates: list[tuple[float, str, str, str]] = []
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict):
            continue
        titles = item.get("title")
        candidate_title = str(titles[0] if isinstance(titles, list) and titles else "").strip()
        doi = normalize_doi(item.get("DOI"))
        normalized_candidate = _normalized_text(candidate_title)
        if not doi or not normalized_candidate:
            continue
        similarity = SequenceMatcher(None, normalized_title, normalized_candidate).ratio()
        if similarity < 0.94:
            continue
        candidate_year = _crossref_year(item)
        if source_year and candidate_year and abs(source_year - candidate_year) > 1:
            continue
        crossref_authors = item.get("author")
        candidate_surnames = [
            _normalized_text(author.get("family"))
            for author in crossref_authors
            if isinstance(author, dict) and author.get("family")
        ] if isinstance(crossref_authors, list) else []
        if source_surname and candidate_surnames and source_surname[0] not in candidate_surnames:
            continue
        candidates.append((similarity, doi, candidate_title, _clean_crossref_abstract(item.get("abstract"))))

    candidates.sort(reverse=True)
    doi = ""
    best_title = ""
    abstract = ""
    if candidates:
        top_score = candidates[0][0]
        top_dois = {candidate[1] for candidate in candidates if top_score - candidate[0] < 0.01}
        if len(top_dois) == 1:
            doi = candidates[0][1]
            best_title = candidates[0][2]
            abstract = candidates[0][3]
    cache.setdefault("crossref_by_title", {})[key] = {
        "doi": doi,
        "title": best_title,
        "abstract": abstract,
        "similarity": candidates[0][0] if doi and candidates else 0,
    }
    return doi, abstract, "", True


def _crossref_abstract_by_doi(
    doi: str,
    cache: dict[str, Any],
    online: bool,
) -> tuple[str, str, bool]:
    doi = normalize_doi(doi)
    cached = cache.setdefault("crossref_by_doi", {}).get(doi)
    if isinstance(cached, dict):
        return _clean_crossref_abstract(cached.get("abstract")), "", False
    if not online or not doi or requests is None:
        return "", "", False
    session = requests.Session()
    session.headers.update({"User-Agent": "ScientificPapersPipeline/1.0"})
    try:
        from urllib.parse import quote

        response = session.get(
            f"{CROSSREF_WORKS_URL}/{quote(doi, safe='')}",
            timeout=(3.05, 12),
        )
        if response.status_code == 404:
            abstract = ""
        else:
            response.raise_for_status()
            payload = response.json()
            message = payload.get("message") if isinstance(payload, dict) else {}
            abstract = _clean_crossref_abstract(message.get("abstract")) if isinstance(message, dict) else ""
    except Exception as exc:  # Crossref must never prevent local PDF extraction
        return "", type(exc).__name__, False
    finally:
        session.close()
    cache.setdefault("crossref_by_doi", {})[doi] = {"abstract": abstract}
    return abstract, "", True


def _path_key(path: str | Path) -> str:
    return os.path.normcase(os.path.abspath(os.path.normpath(str(path))))


def _resolve_manifest_path(value: str, root: Path) -> Path | None:
    value = str(value or "").strip()
    if not value:
        return None
    candidate = Path(value.strip())
    if not candidate.is_absolute():
        project_candidate = (PROJECT_DIR / candidate).resolve()
        root_candidate = (root / candidate).resolve()
        candidate = project_candidate if project_candidate.exists() else root_candidate
    try:
        return candidate.resolve()
    except OSError:
        return candidate


def load_manifest(manifest_path: Path, root: Path) -> dict[str, dict[str, str]]:
    """Indexe les enregistrements collectés par chemin exact du PDF."""
    out: dict[str, dict[str, str]] = {}
    if not manifest_path.is_file():
        return out
    try:
        with manifest_path.open("r", encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                if row.get("status", "").strip() != "downloaded":
                    continue
                pdf = _resolve_manifest_path(row.get("pdf_path", ""), root)
                if pdf is None:
                    continue
                out[_path_key(pdf)] = {
                    "openalex_id": normalize_work_id(row.get("openalex_id")),
                    "doi": normalize_doi(row.get("doi")),
                    "title": str(row.get("title") or "").strip(),
                    "year": str(row.get("year") or "").strip(),
                    "publisher": str(row.get("publisher_or_host") or "").strip(),
                }
    except (OSError, csv.Error, UnicodeError):
        return {}
    return out


def reconstruct_abstract(inverted_index: Any) -> str:
    if not isinstance(inverted_index, dict):
        return ""
    words: dict[int, str] = {}
    for token, positions in inverted_index.items():
        if not isinstance(positions, list):
            continue
        for position in positions:
            if isinstance(position, int) and position >= 0:
                words.setdefault(position, str(token))
    return " ".join(words[position] for position in sorted(words)).strip()


def _work_id_from_result(work: dict[str, Any]) -> str:
    return normalize_work_id(work.get("id"))


def _work_doi_from_result(work: dict[str, Any]) -> str:
    return normalize_doi(work.get("doi"))


def _load_cache(path: Path) -> dict[str, Any]:
    empty = {"by_id": {}, "by_doi": {}, "crossref_by_title": {}, "crossref_by_doi": {}}
    if not path.is_file():
        return empty
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            return empty
        by_id = payload.get("by_id") if isinstance(payload.get("by_id"), dict) else {}
        by_doi = payload.get("by_doi") if isinstance(payload.get("by_doi"), dict) else {}
        crossref_by_title = payload.get("crossref_by_title")
        crossref_by_title = crossref_by_title if isinstance(crossref_by_title, dict) else {}
        crossref_by_doi = payload.get("crossref_by_doi")
        crossref_by_doi = crossref_by_doi if isinstance(crossref_by_doi, dict) else {}
        return {
            "by_id": by_id,
            "by_doi": by_doi,
            "crossref_by_title": crossref_by_title,
            "crossref_by_doi": crossref_by_doi,
        }
    except (OSError, json.JSONDecodeError, UnicodeError):
        return empty


def _save_cache(path: Path, cache: dict[str, dict[str, dict[str, Any]]]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", newline="", dir=path.parent, delete=False
        ) as stream:
            json.dump(cache, stream, ensure_ascii=False)
            temporary = Path(stream.name)
        os.replace(temporary, path)
    except OSError:
        try:
            temporary.unlink(missing_ok=True)
        except (OSError, UnboundLocalError):
            pass


def _fetch_batches(
    identifiers: list[str],
    kind: str,
    cache: dict[str, Any],
) -> tuple[int, str]:
    if requests is None:
        return 0, "requests n'est pas installé"
    if not identifiers:
        return 0, ""

    session = requests.Session()
    session.headers.update({"User-Agent": "ScientificPapersPipeline/1.0"})
    api_key = os.environ.get("OPENALEX_API_KEY", "").strip()
    fetched = 0
    try:
        for offset in range(0, len(identifiers), 100):
            batch = identifiers[offset:offset + 100]
            if kind == "id":
                filter_value = "ids.openalex:" + "|".join(batch)
            else:
                doi_values = [
                    f"https://doi.org/{doi}" if "," not in doi else f'"https://doi.org/{doi}"'
                    for doi in batch
                ]
                filter_value = "doi:" + "|".join(doi_values)
            params: dict[str, str] = {
                "filter": filter_value,
                "per_page": "100",
                "select": SELECT_FIELDS,
            }
            if api_key:
                params["api_key"] = api_key
            response = session.get(
                OPENALEX_WORKS_URL,
                params=params,
                timeout=(3.05, 12),
            )
            response.raise_for_status()
            payload = response.json()
            for work in payload.get("results", []):
                if not isinstance(work, dict):
                    continue
                work_id = _work_id_from_result(work)
                doi = _work_doi_from_result(work)
                if work_id:
                    cache["by_id"][work_id] = work
                if doi:
                    cache["by_doi"][doi] = work
                fetched += 1
    except Exception as exc:  # OpenAlex must never prevent local PDF extraction
        # Ne pas afficher l'URL d'erreur : elle peut contenir la clé API en paramètre.
        return fetched, type(exc).__name__
    finally:
        session.close()
    return fetched, ""


def _source_objects(work: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    primary = work.get("primary_location")
    best_oa = work.get("best_oa_location")
    primary = primary if isinstance(primary, dict) else {}
    best_oa = best_oa if isinstance(best_oa, dict) else {}
    primary_source = primary.get("source")
    best_source = best_oa.get("source")
    primary_source = primary_source if isinstance(primary_source, dict) else {}
    best_source = best_source if isinstance(best_source, dict) else {}
    return primary_source, best_source


def _authors_and_affiliations(work: dict[str, Any]) -> tuple[list[str], list[str], list[dict[str, Any]], list[str]]:
    names: list[str] = []
    affiliations: list[str] = []
    author_map: list[dict[str, Any]] = []
    corresponding: list[str] = []
    corresponding_ids = {
        str(value).rstrip("/").split("/")[-1].upper()
        for value in (work.get("corresponding_author_ids") or [])
        if value
    }

    for authorship in work.get("authorships") or []:
        if not isinstance(authorship, dict):
            continue
        author = authorship.get("author")
        author = author if isinstance(author, dict) else {}
        name = str(author.get("display_name") or "").strip()
        if not name:
            continue
        names.append(name)
        raw_affiliations = [
            str(value).strip()
            for value in (authorship.get("raw_affiliation_strings") or [])
            if str(value).strip()
        ]
        if not raw_affiliations:
            raw_affiliations = [
                str(item.get("display_name") or "").strip()
                for item in (authorship.get("institutions") or [])
                if isinstance(item, dict) and str(item.get("display_name") or "").strip()
            ]
        raw_affiliations = list(dict.fromkeys(raw_affiliations))
        affiliations.extend(raw_affiliations)
        author_id = str(author.get("id") or "").rstrip("/").split("/")[-1].upper()
        if authorship.get("is_corresponding") is True or (author_id and author_id in corresponding_ids):
            corresponding.append(name)
        author_map.append({
            "author": name,
            "markers": [],
            "affiliations": raw_affiliations,
        })

    return (
        list(dict.fromkeys(names)),
        list(dict.fromkeys(affiliations)),
        author_map,
        list(dict.fromkeys(corresponding)),
    )


def _fill_if_blank(
    record: dict[str, Any],
    field: str,
    value: Any,
    source_field: str,
    source: str,
    changed: list[str],
) -> None:
    absent = {
        item.strip()
        for item in str(record.get("absent_fields") or "").split(";")
        if item.strip()
    }
    if value is None:
        return
    value = str(value).strip()
    if value and not str(record.get(field) or "").strip():
        if field in absent:
            absent.remove(field)
            record["absent_fields"] = ";".join(sorted(absent))
        record[field] = value
        if source_field:
            record[source_field] = source
        changed.append(field)


def enrich_records(
    records: list[dict[str, Any]],
    pdf_paths: list[Path],
    root: Path,
    manifest_path: Path | None = None,
    cache_path: Path | None = None,
    online: bool = True,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Complète les champs vides depuis le manifeste local, OpenAlex et Crossref.

    Les valeurs déjà lues dans le PDF restent prioritaires. Les informations
    absentes des sources vérifiées restent vides et sont classées par le pipeline.
    """
    if not records or len(records) != len(pdf_paths):
        return records, []

    root = root.resolve()
    manifest_path = manifest_path or (PROJECT_DIR / "data" / "collection_manifest.csv")
    cache_path = cache_path or (PROJECT_DIR / "data" / "openalex_metadata_cache.json")
    if not manifest_path.is_absolute():
        manifest_path = PROJECT_DIR / manifest_path
    if not cache_path.is_absolute():
        cache_path = PROJECT_DIR / cache_path
    manifest_path = manifest_path.resolve()
    cache_path = cache_path.resolve()
    manifest = load_manifest(manifest_path, root)
    cache = _load_cache(cache_path)
    manifest_rows: list[dict[str, str]] = []
    ids_needed: set[str] = set()
    dois_needed: set[str] = set()

    for record, pdf_path in zip(records, pdf_paths):
        local = manifest.get(_path_key(pdf_path.resolve()), {})
        manifest_rows.append(local)
        work_id = normalize_work_id(local.get("openalex_id") or record.get("openalex_id"))
        doi = normalize_doi(record.get("doi")) or normalize_doi(local.get("doi"))
        if work_id and work_id not in cache["by_id"]:
            ids_needed.add(work_id)
        elif doi and doi not in cache["by_doi"]:
            dois_needed.add(doi)

    warnings: list[str] = []
    fetched_any = False
    crossref_cache_changed = False
    if online:
        fetched, error = _fetch_batches(sorted(ids_needed), "id", cache)
        fetched_any |= fetched > 0
        if error:
            warnings.append(f"OpenAlex indisponible; l'extraction PDF continue sans ce complément ({error})")
        if not error:
            fetched, error = _fetch_batches(sorted(dois_needed), "doi", cache)
            fetched_any |= fetched > 0
            if error:
                warnings.append(f"OpenAlex indisponible; l'extraction PDF continue sans ce complément ({error})")
    for record, local in zip(records, manifest_rows):
        work_id = normalize_work_id(local.get("openalex_id") or record.get("openalex_id"))
        doi = normalize_doi(record.get("doi")) or normalize_doi(local.get("doi"))
        if work_id:
            record["openalex_id"] = f"https://openalex.org/{work_id}"
        work = cache["by_id"].get(work_id) if work_id else None
        if not work and doi:
            work = cache["by_doi"].get(doi)
        if not isinstance(work, dict):
            work = {}

        matched_source = "OpenAlex (identifiant de l’œuvre)" if work_id else "OpenAlex (DOI)"
        title = work.get("title") or local.get("title")
        year = work.get("publication_year") or local.get("year")
        work_doi = _work_doi_from_result(work) or local.get("doi")
        primary_source, best_source = _source_objects(work)
        journal = primary_source.get("display_name") or best_source.get("display_name")
        publisher = (
            primary_source.get("host_organization_name")
            or best_source.get("host_organization_name")
            or local.get("publisher")
        )

        changed: list[str] = []
        _fill_if_blank(record, "title", title, "title_source",
                       matched_source if work else "manifeste de collecte", changed)
        _fill_if_blank(record, "journal", journal, "journal_source", matched_source, changed)
        _fill_if_blank(record, "publisher", publisher, "publisher_source",
                       matched_source if work else "manifeste de collecte", changed)
        _fill_if_blank(record, "year", year, "year_source",
                       matched_source if work else "manifeste de collecte", changed)
        _fill_if_blank(record, "doi", work_doi, "doi_source",
                       matched_source if work else "manifeste de collecte", changed)

        names, affiliations, author_map, corresponding = _authors_and_affiliations(work)
        _fill_if_blank(record, "authors", "; ".join(names), "authors_source", matched_source, changed)
        _fill_if_blank(record, "affiliations", "; ".join(
            f"[OA-{index}] {value}" for index, value in enumerate(affiliations, 1)
        ), "affiliations_source", matched_source, changed)
        existing_map = str(record.get("author_affiliation_map") or "").strip()
        try:
            parsed_map = json.loads(existing_map) if existing_map else []
        except json.JSONDecodeError:
            parsed_map = [existing_map] if existing_map else []
        if author_map and not parsed_map:
            record["author_affiliation_map"] = json.dumps(author_map, ensure_ascii=False)
        _fill_if_blank(record, "corresponding_author", "; ".join(corresponding),
                       "corresponding_source", matched_source, changed)

        current_corresponding = str(record.get("corresponding_author") or "").strip()
        if not current_corresponding and len(names) == 1 and _looks_like_person_name(names[0]):
            _fill_if_blank(
                record,
                "corresponding_author",
                names[0],
                "corresponding_source",
                "OpenAlex (auteur unique; attribution prudente)",
                changed,
            )
        matched_emails = _matched_pdf_emails(record, names)
        if matched_emails and not str(record.get("corresponding_email") or "").strip():
            _fill_if_blank(
                record,
                "corresponding_email",
                "; ".join(matched_emails),
                "",
                "",
                changed,
            )
            source_note = "email du PDF associé sans ambiguïté au nom correspondant"
            existing_source = str(record.get("corresponding_source") or "").strip()
            record["corresponding_source"] = "; ".join(
                item for item in (existing_source, source_note) if item
            )

        abstract = reconstruct_abstract(work.get("abstract_inverted_index"))
        _fill_if_blank(record, "abstract", abstract, "abstract_source",
                       "OpenAlex (résumé reconstitué de l’index)", changed)
        keywords = [
            str(item.get("display_name") or "").strip()
            for item in (work.get("keywords") or [])
            if isinstance(item, dict) and str(item.get("display_name") or "").strip()
        ]
        _fill_if_blank(record, "keywords", "; ".join(dict.fromkeys(keywords)),
                       "keywords_source",
                       "OpenAlex (descripteurs automatiques, non fournis par les auteurs)", changed)

        current_doi = normalize_doi(record.get("doi"))
        crossref_title = str(work.get("title") or local.get("title") or record.get("title") or "").strip()
        crossref_year = year or record.get("year")
        crossref_authors = names or [
            value.strip() for value in str(record.get("authors") or "").split(";") if value.strip()
        ]
        if not current_doi:
            crossref_doi, crossref_abstract, error, cache_changed = _crossref_doi_by_title(
                crossref_title, crossref_year, crossref_authors, cache, online
            )
            crossref_cache_changed |= cache_changed
            if error:
                warnings.append(f"Crossref indisponible; l'extraction PDF continue sans ce complément ({error})")
            _fill_if_blank(
                record,
                "doi",
                crossref_doi,
                "doi_source",
                "Crossref (titre concordant, métadonnées recoupées quand disponibles)",
                changed,
            )
            if crossref_abstract:
                _fill_if_blank(
                    record,
                    "abstract",
                    crossref_abstract,
                    "abstract_source",
                    "Crossref (résumé déposé par l'éditeur)",
                    changed,
                )
        elif not str(record.get("abstract") or "").strip() and current_doi:
            crossref_abstract, error, cache_changed = _crossref_abstract_by_doi(current_doi, cache, online)
            crossref_cache_changed |= cache_changed
            if error:
                warnings.append(f"Crossref indisponible; l'extraction PDF continue sans ce complément ({error})")
            _fill_if_blank(
                record,
                "abstract",
                crossref_abstract,
                "abstract_source",
                "Crossref (résumé déposé par l'éditeur)",
                changed,
            )

        if work_id:
            record["openalex_id"] = f"https://openalex.org/{work_id}"
        elif work.get("id"):
            record["openalex_id"] = str(work["id"])

        if changed:
            notes = [value for value in str(record.get("extraction_notes") or "").split(" | ") if value]
            notes.append("complément manifeste/OpenAlex/Crossref : " + ", ".join(dict.fromkeys(changed)))
            record["extraction_notes"] = " | ".join(dict.fromkeys(notes))

    if fetched_any or crossref_cache_changed:
        _save_cache(cache_path, cache)
    return records, list(dict.fromkeys(warnings))
