"""
Per-result links and badges, shared by the Streamlit UI and the REST API.
Pure string logic on a result row (dict or pandas Series) — no network.
"""
import re

_PREPRINT_SERVERS = {"BioRxiv": "biorxiv", "MedRxiv": "medrxiv"}
_PREPRINT_DOI_PREFIXES = ("10.1101/", "10.64898/")
# Trial statuses worth a label (others, e.g. "Unknown", are left out).
_TRIAL_STATUS_LABELS = {"Recruiting", "Not yet recruiting", "Active, not recruiting",
                        "Enrolling by invitation", "Completed", "Terminated", "Withdrawn", "Suspended"}

# PubMed publication types worth surfacing, in display order.
_TYPE_BADGES = [
    ("Retracted Publication", "Retracted"),
    ("Retraction Notice", "Retraction notice"),
    ("Published Erratum", "Erratum"),
    ("Meta-Analysis", "Meta-analysis"),
    ("Systematic Review", "Systematic review"),
    ("Review", "Review"),
    ("Randomized Controlled Trial", "RCT"),
    ("Clinical Trial", "Clinical trial"),
    ("Case Reports", "Case report"),
    ("Conference abstract", "Conference abstract"),
    ("Preprint", "Preprint"),
]


def _clean(value) -> str:
    text = str(value or "").strip()
    return "" if text.lower() in ("", "none", "nan", "na") else text


def _publication_types(row) -> set:
    return {t.strip() for t in _clean(row.get("pub_type")).split(";") if t.strip()}


def is_retracted(row) -> bool:
    return ("Retracted Publication" in _publication_types(row)
            or _clean(row.get("title")).upper().startswith("RETRACTED"))


def linkable_doi(doi) -> str:
    """The DOI if doi.org can resolve it, else ''. Older PubMed records lost the
    <...> part of SICI DOIs ('...(2002)021<1423:afvots>2.0.co;2') in parsing; those
    end in 'co;2' without a '<' and lead nowhere."""
    doi = _clean(doi)
    if not doi.startswith("10.") or "/" not in doi:
        return ""
    if re.search(r"co;2", doi, re.IGNORECASE) and "<" not in doi:
        return ""
    return doi


MAX_STRUCTURE_LINKS = 6          # of the entries of one study; the rest are listed in structure_ids


def _ids(value) -> list:
    return [i.strip() for i in _clean(value).split(";") if i.strip()]


def structure_ids(row) -> list:
    """All PDB and EMDB ids of a Structures row."""
    return _ids(row.get("pdb_ids")) + _ids(row.get("emdb_ids"))


def _publications(row) -> list:
    """Links to the first papers named by a trial or dataset."""
    return [("Publication", f"https://pubmed.ncbi.nlm.nih.gov/{p}/") for p in _ids(row.get("pmids")) if p.isdigit()][:2]


def build_links(row) -> list:
    """Returns [(label, url), …]; the first entry is the primary link (or [] if none)."""
    links = []
    doi = _clean(row.get("doi"))
    source = _clean(row.get("source"))

    if source == "Structures":
        asked = row.get("matched_terms")          # an id in the query comes first among the links
        asked = set(asked) if isinstance(asked, (list, tuple, set)) else set()
        pdb, emdb = (sorted(_ids(row.get(c)), key=lambda i: i.replace("-", "").lower() not in asked)
                     for c in ("pdb_ids", "emdb_ids"))
        links = [(i, f"https://www.rcsb.org/structure/{i}") for i in pdb[:MAX_STRUCTURE_LINKS]]
        links += [(i, f"https://www.ebi.ac.uk/emdb/{i}") for i in emdb[:MAX_STRUCTURE_LINKS if not pdb else 2]]
        if linkable_doi(row.get("citation_doi")):
            links.append(("Paper", f"https://doi.org/{linkable_doi(row.get('citation_doi'))}"))
        if _clean(row.get("citation_pmid")).isdigit():
            links.append(("PubMed", f"https://pubmed.ncbi.nlm.nih.gov/{_clean(row.get('citation_pmid'))}/"))
        return links

    geo = _clean(row.get("geo_id"))
    if geo:
        return [("GEO", f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={geo}")] + _publications(row)

    protein = _clean(row.get("protein_id"))
    if protein.startswith("CHEMBL"):
        return [("ChEMBL", f"https://www.ebi.ac.uk/chembl/explore/compound/{protein}")]
    if protein:
        viral = re.search(r"vir(?:us|inae|idae)|phage", _clean(row.get("organism")), re.IGNORECASE)      # not in AlphaFold DB
        return ([("UniProt", f"https://www.uniprot.org/uniprotkb/{protein}/entry")]
                + ([] if viral else [("AlphaFold", f"https://alphafold.ebi.ac.uk/entry/{protein}")])
                + [(i, f"https://www.rcsb.org/structure/{i}") for i in _ids(row.get("pdb_ids"))[:MAX_STRUCTURE_LINKS]]
                + _publications(row))

    patent = _clean(row.get("patent_id"))
    if patent:
        plain = patent.replace("-", "")
        return [("Google Patents", f"https://patents.google.com/patent/{plain}/en"),
                ("SureChEMBL", f"https://www.surechembl.org/patent/{patent}")]

    grant = _clean(row.get("grant_id"))
    if grant and _clean(row.get("grant_url")).startswith("https://"):
        return [(_clean(row.get("funder")) or "Grant", _clean(row.get("grant_url")))]
    if grant:
        appl = _clean(row.get("appl_id")).split(".")[0]
        url = (f"https://reporter.nih.gov/project-details/{appl}" if appl.isdigit()
               else f"https://reporter.nih.gov/search/results?query={grant}")
        return [("NIH RePORTER", url)]

    nct = _clean(row.get("nct_id"))
    if nct:
        links.append(("ClinicalTrials.gov", f"https://clinicaltrials.gov/study/{nct}") if nct.startswith("NCT")
                     else ("EU Clinical Trials", f"https://euclinicaltrials.eu/ctis-public/view/{nct}"))
        return links + _publications(row)

    if "arxiv.org" in doi:
        links.append(("arXiv", doi))
        links.append(("PDF", doi.replace("/abs/", "/pdf/")))
    elif linkable_doi(doi):
        links.append(("DOI", f"https://doi.org/{doi}"))

    pmcid = _clean(row.get("pmcid"))
    if pmcid.startswith("PMC"):
        links.append(("Free full text", f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/"))

    pmid = _clean(row.get("pmid"))
    if pmid.isdigit():
        links.append(("PubMed", f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"))

    server = _PREPRINT_SERVERS.get(source)
    if server and doi.startswith(_PREPRINT_DOI_PREFIXES):
        version = _clean(row.get("version"))
        version = version if version.isdigit() else "1"
        links.append(("PDF", f"https://www.{server}.org/content/{doi}v{version}.full.pdf"))

    published = _clean(row.get("published_doi"))
    if published:
        links.append(("Published version", f"https://doi.org/{published}"))

    published_pmid = _clean(row.get("published_pmid")).split(".")[0]
    if published_pmid.isdigit() and not any(label == "PubMed" for label, _ in links):
        links.append(("PubMed", f"https://pubmed.ncbi.nlm.nih.gov/{published_pmid}/"))

    preprint = _clean(row.get("preprint_doi"))
    if preprint:
        links.append(("Preprint", f"https://doi.org/{preprint}"))

    return links


def primary_link(row):
    links = build_links(row)
    return links[0][1] if links else None


STATUS_LABELS = ("Published", "Preprint")


def publication_status(row) -> str:
    """'Published' (a journal version exists), 'Preprint' (not yet), or '' for grants,
    trials and conference abstracts, where neither applies."""
    source = _clean(row.get("source"))
    if source in ("Grants", "ClinicalTrials", "Structures", "GEO", "Proteins", "Patents"):
        return ""
    if source in (*_PREPRINT_SERVERS, "Preprints", "arXiv"):
        return "Published" if _clean(row.get("published_doi")) or _clean(row.get("published_pmid")) else "Preprint"
    types = _publication_types(row)
    if "Conference abstract" in types:
        return ""
    if "Preprint" in types:          # PubMed also lists some preprints (NIH Preprint Pilot)
        return "Preprint"
    return "Published" if source in ("PubMed", "OpenAlex", "External") else ""


def badges(row) -> list:
    """Short labels for notable publication types; 'Retracted' always comes first."""
    if _clean(row.get("source")) == "Structures":
        labels = _ids(row.get("method"))
        res, n = _clean(row.get("resolution")), len(_ids(row.get("pdb_ids"))) or len(_ids(row.get("emdb_ids")))
        if res:
            labels.append(f"{'best ' if n > 1 else ''}{float(res):.1f} Å")
        if n > 1:
            labels.append(f"{n} {'structures' if _ids(row.get('pdb_ids')) else 'maps'}")
        return labels
    if _clean(row.get("geo_id")):
        n = _clean(row.get("n_samples")).split(".")[0]
        kinds = _ids(row.get("data_type"))
        return kinds[:2] + ([f"{int(n):,} samples"] if n.isdigit() and int(n) > 1 else [])
    if _clean(row.get("protein_id")):
        n = len(_ids(row.get("pdb_ids")))
        return ([f"{n}{'+' if n >= 40 else ''} structure{'s' if n > 1 else ''}"] if n else []) + \
            (["Therapeutic antibody"] if _clean(row.get("protein_id")).startswith("CHEMBL") else [])
    if _clean(row.get("patent_id")):
        numbers = _ids(row.get("patent_numbers"))
        granted = any(re.search(r"-(?:B\d?|C\d?)$", n) for n in numbers)
        return ["Granted" if granted else "Application"] + ([f"{len(numbers)} filings"] if len(numbers) > 1 else [])
    if _clean(row.get("grant_id")):
        return [x for x in (_clean(row.get("activity_code")), _clean(row.get("ic"))) if x]
    if _clean(row.get("nct_id")):
        labels = [p for p in _clean(row.get("trial_phase")).split("/") if p]
        status = _clean(row.get("trial_status"))
        if status in _TRIAL_STATUS_LABELS:
            labels.append(status)
        if str(row.get("has_results")).lower() == "true":
            labels.append("Has results")
        return labels
    types = _publication_types(row)
    labels = [label for name, label in _TYPE_BADGES if name in types]
    if is_retracted(row) and "Retracted" not in labels:
        labels.insert(0, "Retracted")
    # Every paper says whether it is published or a preprint, right after "Retracted".
    labels = [lab for lab in labels if lab not in STATUS_LABELS]
    status = publication_status(row)
    if status:
        labels.insert(1 if labels[:1] == ["Retracted"] else 0, status)
    if _clean(row.get("preprint_doi")):
        labels.append("Has preprint")
    if _clean(row.get("pmcid")).startswith("PMC"):
        labels.append("Free full text")
    # "Review" is redundant next to "Systematic review"
    if "Systematic review" in labels and "Review" in labels:
        labels.remove("Review")
    return list(dict.fromkeys(labels))


def year_of(row):
    match = re.search(r"\d{4}", _clean(row.get("date")))
    return int(match.group(0)) if match else None
