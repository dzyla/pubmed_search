"""
Record types a reader can ask for ("granted patents", "RNA-seq data", "reviews"), decided from
a record's own fields, the same ones its labels are made of (paper_links.badges).
"""
import re

import paper_links

_OPEN = {"BioRxiv", "MedRxiv", "arXiv", "Preprints", "Structures", "GEO", "Proteins"}


def _labels(*wanted):
    return lambda row: not set(wanted).isdisjoint(paper_links.badges(row))


def _data(pattern):
    return lambda row: re.search(pattern, str(row.get("data_type") or ""), re.IGNORECASE) is not None


def _funder(name):
    return lambda row: str(row.get("journal") or "").startswith(name)


CHOICES = {
    "review": _labels("Review", "Systematic review", "Meta-analysis"),
    "trial": _labels("Clinical trial", "RCT"),
    "free": lambda row: row.get("source") in _OPEN or str(row.get("pmcid") or "").startswith("PMC"),
    "granted": _labels("Granted"),
    "application": _labels("Application"),
    "expression-seq": _data(r"expression profiling by high throughput seq"),
    "expression-array": _data(r"expression profiling by array"),
    "binding": _data(r"genome binding"),
    "methylation": _data(r"methylation"),
    "noncoding": _data(r"non-coding rna"),
    "antibody": lambda row: str(row.get("protein_id") or "").startswith("CHEMBL"),
    "structure": lambda row: bool(str(row.get("pdb_ids") or "").strip(" ;[]")) and str(row.get("pdb_ids")) not in ("None", "nan"),
    "nih": _funder("NIH"), "nsf": _funder("NSF"), "eu": _funder("European Commission"),
    "ukri": _funder("UKRI"), "snsf": _funder("SNSF"),
}
# the only databases that can hold a type (others need not be read), and the columns the types are read from
_WHERE = {"review": {"PubMed", "OpenAlex"}, "trial": {"PubMed", "OpenAlex"}, "granted": {"Patents"}, "application": {"Patents"},
          **dict.fromkeys(("expression-seq", "expression-array", "binding", "methylation", "noncoding"), {"GEO"}),
          **dict.fromkeys(("antibody", "structure"), {"Proteins"}),
          **dict.fromkeys(("nih", "nsf", "eu", "ukri", "snsf"), {"Grants"})}
COLUMNS = ["type", "pub_type", "pmid", "pmcid", "patent_id", "patent_numbers", "geo_id", "data_type", "n_samples",
           "protein_id", "pdb_ids", "journal"]
_SAMPLES = re.compile(r"^samples:(\d{1,5})$")


def known(choice: str) -> bool:
    return choice in CHOICES or _SAMPLES.match(choice) is not None


def meets(row: dict, only) -> bool:
    """True if the record meets every choice; 'samples:20' means at least 20 samples."""
    for choice in only:
        m = _SAMPLES.match(choice)
        if m:
            n = str(row.get("n_samples") or "").split(".")[0]
            if not (n.isdigit() and int(n) >= int(m[1])):
                return False
        elif not CHOICES[choice](row):
            return False
    return True


def sources(only):
    """Databases that can meet every choice; None if any can."""
    found = None
    for choice in only:
        where = {"GEO"} if _SAMPLES.match(choice) else _WHERE.get(choice)
        if where:
            found = where if found is None else found & where
    return found
