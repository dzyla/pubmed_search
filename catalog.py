"""
What both web pages (web_app.py and the Streamlit pbmss_app.py) say about records:
database names and colours, the "Search in" choices, short author lists and the
BibTeX / RIS / CSV exports. No web framework in here.
"""
import re

import pandas as pd

import paper_links
import textclean

INK, EOSIN = "#2A2250", "#C8336B"
# Methyl green (a classic counterstain) for trials, keeping the histology palette.
SOURCE_COLORS = {"PubMed": INK, "BioRxiv": EOSIN, "MedRxiv": "#7A6FB0", "arXiv": "#B7832F",
                 "ClinicalTrials": "#3E7D63", "Preprints": "#A0507A", "Grants": "#56708F",
                 "OpenAlex": "#8C5A3C", "Structures": "#2F7F93", "GEO": "#6B7A2E",
                 "Proteins": "#7D4E9E", "Patents": "#8A6D1F"}
SOURCE_NAMES = {"PubMed": "PubMed", "BioRxiv": "bioRxiv", "MedRxiv": "medRxiv", "arXiv": "arXiv",
                "ClinicalTrials": "Clinical trials", "Preprints": "Other preprints", "OpenAlex": "Other journals",
                "Grants": "Grants", "Structures": "Structures (PDB, EMDB)", "GEO": "GEO datasets",
                "Proteins": "Proteins (UniProt, ChEMBL)", "Patents": "Patents",
                "External": "Not in this index"}
PAPER_SOURCES = ["PubMed", "BioRxiv", "MedRxiv", "arXiv", "Preprints", "OpenAlex", "ClinicalTrials"]
# "Search in": what each choice searches, and an example of what to type
SCOPES = {"Papers": PAPER_SOURCES, "Structures": ["Structures"], "Proteins": ["Proteins"], "Datasets": ["GEO"],
          "Patents": ["Patents"], "Grants": ["Grants"],
          "Everything": PAPER_SOURCES + ["Structures", "Proteins", "GEO", "Patents", "Grants"]}
SCOPE_ICONS = {"Papers": ":material/article:", "Structures": ":material/deployed_code:", "Datasets": ":material/dataset:",
               "Proteins": ":material/genetics:", "Patents": ":material/gavel:",
               "Grants": ":material/payments:", "Everything": ":material/select_all:"}
SCOPE_EXAMPLES = {
    "Papers": "e.g. How do potent monoclonal antibodies neutralize measles virus, "
              "and which epitopes on the fusion protein do they target?",
    "Structures": "e.g. Mouse antibody bound to influenza hemagglutinin, better than 3 Å\nor an entry: 8UT2, EMD-42356",
    "Proteins": "e.g. Viral protein that blocks interferon signalling\nor therapeutic antibody against IL-6; or an accession: P69353",
    "Patents": "e.g. Stabilized prefusion RSV F protein vaccine\nor a number: US-8563002-B2",
    "Datasets": "e.g. Single-cell RNA sequencing of human heart failure\nor an accession: GSE145154",
    "Grants": "e.g. Engineering enzymes that break down plastic waste",
    "Everything": "e.g. How does the lysosomal channel TMEM175 contribute to Parkinson's disease?"}
# The start page's clickable examples
PAGE_EXAMPLES = {
    "Papers": ["How do antibodies neutralize the measles virus fusion protein?",
               "Why do some people never get sick from influenza?",
               "Gut bacteria that change how cancer immunotherapy works"],
    "Structures": ["Mouse antibody bound to influenza hemagglutinin, better than 3 Å",
                   "Human Mediator complex, cryo-EM", "E. coli pilus at high resolution"],
    "Proteins": ["Viral protein that blocks interferon signalling", "Therapeutic antibody against IL-6",
                 "Enzyme that repairs double-strand DNA breaks"],
    "Datasets": ["Single-cell RNA sequencing of human heart failure", "Mouse liver after a high-fat diet",
                 "T cells from patients with long COVID"],
    "Patents": ["Stabilized prefusion RSV F protein vaccine", "Enzyme that degrades PET plastic",
                "Lipid nanoparticle delivery of mRNA to the lung"],
    "Grants": ["Engineering enzymes that break down plastic waste", "Broadly protective influenza vaccines",
               "Machine learning for protein design"],
    "Everything": ["How does the lysosomal channel TMEM175 contribute to Parkinson's disease?",
                   "Nipah virus fusion protein", "CAR T cells for lupus"]}
SCOPE_NOTES = {
    "Papers": "",
    "Structures": "PDB entries and EMDB maps, one result per study. Species, method and resolution in your question are used.",
    "Proteins": "Curated protein descriptions from UniProt, one result per protein, and therapeutic antibodies from ChEMBL.",
    "Patents": "Biomedical patents and applications, one result per invention. Abstracts are available up to 2012; "
               "later ones are found by title, field and the genes and diseases they name.",
    "Datasets": "Gene expression and other functional genomics studies in NCBI GEO.",
    "Grants": "NIH, European Commission, UKRI and Swiss National Science Foundation.",
    "Everything": ""}

SCOPE_OF_LINK = {s.lower(): s for s in SCOPES}          # ?in=structures


def available_scopes(stats: dict) -> dict:
    """SCOPES with only the databases the backend holds; all of them while it does not answer."""
    loaded = set(stats.get("sources") or {})
    if not loaded:
        return SCOPES
    found = {name: [s for s in members if s in loaded] for name, members in SCOPES.items()}
    return {name: members for name, members in found.items() if members}


def _kinds(stats: dict) -> str:
    """'papers, preprints, … and datasets': what the loaded databases hold."""
    loaded = set(stats.get("sources") or {}) or set(SCOPES["Everything"])
    kinds = [("papers", {"PubMed", "OpenAlex"}), ("preprints", {"BioRxiv", "MedRxiv", "arXiv", "Preprints"}),
             ("clinical trials", {"ClinicalTrials"}), ("grants", {"Grants"}), ("structures", {"Structures"}),
             ("proteins", {"Proteins"}), ("patents", {"Patents"}), ("datasets", {"GEO"})]
    names = [name for name, sources in kinds if sources & loaded]
    return " and ".join(filter(None, [", ".join(names[:-1]), names[-1]])) if names else "records"


def scope_for(sources) -> str:
    """The "Search in" choice that covers these databases."""
    chosen = set(sources or [])
    return next((name for name, members in SCOPES.items() if chosen <= set(members)), "Everything") if chosen else "Papers"


_NO_CITATIONS = {"arXiv", "ClinicalTrials", "Grants", "Structures", "GEO", "Proteins", "Patents", "External"}   # no Crossref DOI to count citations for
_SERVER_NAMES = {"biorxiv": "bioRxiv", "medrxiv": "medRxiv"}

def _authors_short(authors: str, keep: int = 6) -> str:
    text = textclean.clean(authors)
    # "Oh, S.; Lee, C.-H.": the commas are inside the names
    names = [a.strip() for a in re.split(r"\s*;\s*" if ";" in text else r"\s*,\s*(?=[A-Z])", text) if a.strip()]
    if not names or names == ["N/A"]:
        return ""
    text = ", ".join(names[:keep]) + (", et al" if len(names) > keep else "")
    return text.rstrip(".") + "."


def _row_url(row):
    url = row.get("url")
    return url if isinstance(url, str) and url else paper_links.primary_link(row)


def generate_bibtex(df: pd.DataFrame) -> str:
    """Generates a BibTeX string from a results DataFrame."""
    entries = []
    for idx, row in df.iterrows():
        authors = str(row.get("authors", "Unknown")).replace(";", " and")
        authors = authors.replace("[", "").replace("]", "").replace("'", "")
        year = paper_links.year_of(row) or "n.d."
        first_author = re.sub(r"\W+", "", authors.split(" ")[0].split(",")[0].strip()) or "Anon"
        title = str(row.get("title", "No Title"))
        title_words = re.sub(r"[^\w\s]", "", title).split()
        first_word = title_words[0] if title_words else "Untitled"
        key = f"{first_author}{year}{first_word}_{idx}"

        source = str(row.get("source", "")).lower()
        journal = str(row.get("journal", ""))
        if journal.lower() in ("nan", "", "n/a"):
            journal = source.capitalize()

        if source in ("clinicaltrials", "grants", "structures", "geo"):
            url = _row_url(row) or ""
            entries.append(f"@misc{{{key},\n  author = {{{authors}}},\n  title = {{{title}}},\n"
                           f"  howpublished = {{{journal}, {row.get('registry_id') or row.get('nct_id') or row.get('grant_id') or ''}}},\n"
                           f"  year = {{{year}}},\n  url = {{{url}}},\n}}\n")
            continue

        entry = f"@article{{{key},\n"
        entry += f"  author = {{{authors}}},\n"
        entry += f"  title = {{{title}}},\n"
        entry += f"  journal = {{{journal}}},\n"
        entry += f"  year = {{{year}}},\n"
        clean = paper_links.linkable_doi(row.get("doi"))
        if clean:
            entry += f"  doi = {{{clean}}},\n"
            entry += f"  url = {{https://doi.org/{clean}}},\n"
        entry += "}\n"
        entries.append(entry)
    return "\n".join(entries)


def generate_ris(df: pd.DataFrame) -> str:
    """RIS export (Zotero, EndNote, Mendeley)."""
    records = []
    for _, row in df.iterrows():
        source = str(row.get("source", ""))
        ris_type = {"BioRxiv": "UNPB", "MedRxiv": "UNPB", "arXiv": "UNPB", "Preprints": "UNPB",
                    "ClinicalTrials": "GEN", "Grants": "GRANT", "Structures": "DATA", "GEO": "DATA",
                    "Proteins": "DATA", "Patents": "PAT"}.get(source, "JOUR")
        lines = [f"TY  - {ris_type}"]
        lines.append(f"TI  - {row.get('title', '')}")
        for author in re.split(r"\s*;\s*", str(row.get("authors") or "")):
            if author and author != "N/A":
                lines.append(f"AU  - {author}")
        journal = str(row.get("journal") or "")
        if journal and journal.lower() not in ("nan", "none", "n/a"):
            lines.append(f"JO  - {journal}")
        year = paper_links.year_of(row)
        if year:
            lines.append(f"PY  - {year}")
        if row.get("date"):
            lines.append(f"DA  - {str(row['date']).replace('-', '/')}")
        doi = paper_links.linkable_doi(row.get("doi"))
        if doi:
            lines.append(f"DO  - {doi}")
        url = _row_url(row)
        if url:
            lines.append(f"UR  - {url}")
        abstract = str(row.get("abstract") or "")
        if abstract and abstract.lower() not in ("nan", "n/a"):
            lines.append(f"AB  - {abstract}")
        lines.append("ER  - ")
        records.append("\n".join(lines))
    return "\n\n".join(records) + "\n"


def results_csv(df: pd.DataFrame) -> str:
    out = df.copy()
    out["url"] = [_row_url(row) for _, row in out.iterrows()]
    if "labels" in out.columns:
        out["labels"] = out["labels"].map(lambda v: "; ".join(v) if isinstance(v, list) else v)
    cols = [c for c in ("rank", "title", "authors", "journal", "date", "source", "doi", "pmid",
                        "url", "labels", "citations", "score", "abstract") if c in out.columns]
    return out[cols].to_csv(index=False)
