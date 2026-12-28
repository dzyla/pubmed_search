"""
Biomedical patents -> Manuscript Search (source "Patents"), one row per invention.

- SureChEMBL bulk data (CC BY 4.0, a new snapshot every two weeks): 47M publications of WIPO,
  USPTO, EPO, JPO and CNIPA with title, owner, classification and patent family, and the genes,
  diseases and mechanisms found in their claims and abstracts. No abstracts.
- Europe PMC (patents from the EPO): abstracts, but only up to 2012.

Publications of one family are the same invention filed in several countries or stages; they
become one row. Kept are families classified as biomedical (BIOMEDICAL) with an English title
and a member at the USPTO, the EPO or WIPO.

    python patents_update.py --abstracts   # once: Europe PMC abstracts into the local cache (~hours)
    python patents_update.py               # new SureChEMBL snapshot -> rows
"""
import argparse
import collections
import itertools
import os
import re
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mss_env  # noqa: E402
import source_files as sf  # noqa: E402
import textclean  # noqa: E402

SURECHEMBL = "https://ftp.ebi.ac.uk/pub/databases/chembl/SureChEMBL/bulk_data/latest/"
EUROPEPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
COLUMNS = ["family_id", "patent_id", "title", "abstract", "authors", "journal", "date", "patent_numbers", "patent_topics", "doi"]
OFFICES = ("US", "EP", "WO")
# Classification (CPC/IPC) prefix -> how the field is described in the text
BIOMEDICAL = {
    "C07K16": "antibodies", "C07K14": "proteins and peptides from animals, humans or microbes", "C07K": "peptides and proteins",
    "A61K39": "vaccines and immunotherapy", "A61K38": "peptide and protein medicines", "A61K48": "gene therapy",
    "A61K35": "cell and tissue therapy", "A61K47": "drug delivery and conjugates", "A61K49": "diagnostic imaging agents",
    "A61K51": "radioactive medicines", "A61K9": "pharmaceutical formulations", "A61K31": "small-molecule medicines",
    "A61P": "therapeutic activity", "C12N15": "genetic engineering", "C12N5": "cell culture", "C12N7": "viruses",
    "C12N9": "enzymes", "C12N1": "microorganisms", "C12N": "cells and enzymes",
    "C12Q": "nucleic acid and enzyme assays", "G01N33/5": "biological and immunological assays",
    "G01N33/6": "protein analysis", "C40B": "combinatorial libraries", "G16B": "bioinformatics",
    "A01K67": "animal models", "C12P21": "protein production"}
# Of A61K, only what the list names: the rest is mostly cosmetics and dentistry
_FIELD = re.compile("|".join(sorted((re.escape(k) for k in BIOMEDICAL), key=len, reverse=True)))
_CODE = "^(?:" + "|".join(sorted((re.escape(k) for k in BIOMEDICAL), key=len, reverse=True)) + ")"
ENTITY_FIELDS = (2, 3, 4)                 # claims, abstract, title: what the invention is about
ENTITY_TYPES = {1: "Genes and proteins", 2: "Diseases", 3: "Mechanisms"}
MAX_NUMBERS = 40
TOPICS_KEPT, COMMON_TOPIC = 8, 0.02       # per type; a name in more than 2% of the inventions says little
REFRESH_DAYS = 28                         # each snapshot is a 7 GB download


# ---------------------------------------------------------------------------
# Europe PMC abstracts
# ---------------------------------------------------------------------------

def abstracts_db(path=None) -> sqlite3.Connection:
    path = path or sf.cache_dir("europepmc_patents", "abstracts.sqlite")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    db = sqlite3.connect(path, timeout=300, check_same_thread=False)
    db.execute("CREATE TABLE IF NOT EXISTS abstract (id TEXT PRIMARY KEY, title TEXT, text TEXT) WITHOUT ROWID")
    db.execute("CREATE TABLE IF NOT EXISTS part (query TEXT PRIMARY KEY, next TEXT, done INTEGER)")
    return db


def fetch_abstracts(workers: int = 6):
    """All English patent abstracts of Europe PMC, by year and first letters of the number; resumable."""
    import threading
    db, lock, ua = abstracts_db(), threading.Lock(), mss_env.user_agent()
    offices = ["US", "EP", "WO"]
    parts = [f"SRC:PAT AND HAS_ABSTRACT:Y AND PUB_YEAR:{y} AND EXT_ID:{o}*" for y in range(2013, 1969, -1) for o in offices]
    finished = {q for q, d in db.execute("SELECT query, done FROM part") if d}
    counts = {"new": 0}

    def one(query):
        row = db.execute("SELECT next FROM part WHERE query = ?", (query,)).fetchone()
        cursor = row[0] if row else "*"
        while True:
            r = sf.request("GET", EUROPEPMC, ua, params={"query": query, "format": "json", "resultType": "core",
                                                        "pageSize": 1000, "cursorMark": cursor}).json()
            got = [(x["id"], x.get("title", ""), x["abstractText"]) for x in r["resultList"]["result"] if x.get("abstractText")]
            after = r.get("nextCursorMark")
            last = not r["resultList"]["result"] or not after or after == cursor
            with lock, db:
                db.executemany("INSERT OR REPLACE INTO abstract VALUES (?, ?, ?)", got)
                db.execute("INSERT OR REPLACE INTO part VALUES (?, ?, ?)", (query, after or cursor, int(last)))
                counts["new"] += len(got)
                if counts["new"] // 50_000 != (counts["new"] - len(got)) // 50_000:
                    print(f"  {counts['new']:,} abstracts", flush=True)
            if last:
                return
            cursor = after

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, [p for p in parts if p not in finished]))
    print(f"Europe PMC: {counts['new']:,} abstracts read, {db.execute('SELECT count(*) FROM abstract').fetchone()[0]:,} stored", flush=True)


# ---------------------------------------------------------------------------
# SureChEMBL
# ---------------------------------------------------------------------------

def biomedical(batch: pa.RecordBatch) -> np.ndarray:
    """Mask of the publications with a biomedical CPC or IPC code."""
    mask = np.zeros(len(batch), dtype=bool)
    for name in ("cpc", "ipcr", "ipc"):
        col = batch.column(name)
        codes = pc.replace_substring_regex(col.flatten(), r"\s+", "")
        hit = pc.fill_null(pc.match_substring_regex(codes, _CODE), False).to_numpy(zero_copy_only=False)
        rows = pc.list_parent_indices(col).to_numpy()
        mask[rows[hit]] = True
    return mask


def publications(path: str) -> pd.DataFrame:
    """The biomedical publications of the snapshot."""
    cols = ["id", "patent_number", "country", "publication_date", "family_id", "cpc", "ipcr", "ipc", "assignee", "title"]
    keep, seen, f = [], 0, pq.ParquetFile(path)
    offices = pa.array(OFFICES)
    for batch in f.iter_batches(batch_size=200_000, columns=cols):
        seen += len(batch)
        batch = batch.filter(pc.is_in(batch.column("country").cast(pa.string()), offices))
        if not len(batch):
            continue
        m = biomedical(batch)
        if m.any():
            keep.append(batch.filter(pa.array(m)))
        if seen % 10_000_000 < 200_000 and m.any():
            print(f"  {seen:,} publications read, {sum(map(len, keep)):,} biomedical", flush=True)
    return pa.Table.from_batches(keep).to_pandas()


def entities(path_locations: str, path_entities: str, ids: np.ndarray) -> dict:
    """publication id -> {type: [names]} from the claims, abstract and title, most frequent first."""
    f, parts, wanted = pq.ParquetFile(path_locations), [], np.sort(ids)
    names = f.schema_arrow.names
    patent, entity, field = (next(c for c in names if k in c) for k in ("patent", "entity", "field"))
    count = next(c for c in names if c not in (patent, entity, field, "id"))
    for b in f.iter_batches(batch_size=2_000_000, columns=[patent, entity, field, count]):
        p = b.column(patent).to_numpy()
        at = np.minimum(np.searchsorted(wanted, p), len(wanted) - 1)
        m = (wanted[at] == p) & np.isin(b.column(field).to_numpy(), ENTITY_FIELDS)
        if m.any():
            parts.append(pd.DataFrame({"p": p[m], "e": b.column(entity).to_numpy()[m], "n": b.column(count).to_numpy()[m]}))
    if not parts:
        return {}
    known = pq.read_table(path_entities, columns=["id", "type_id", "corrected_text"]).to_pandas()
    known = known[known["type_id"].isin(ENTITY_TYPES)]
    known["name"] = known["corrected_text"].astype(str).str.lower()
    d = pd.concat(parts).merge(known[["id", "type_id", "name"]], left_on="e", right_on="id")
    d = d[d["name"].str.len() > 2].groupby(["p", "type_id", "name"], as_index=False)["n"].sum()
    d = d[d.groupby(["type_id", "name"])["p"].transform("size") <= max(50, COMMON_TOPIC * len(wanted))]
    d = d.sort_values(["p", "type_id", "n"], ascending=[True, True, False]).groupby(["p", "type_id"]).head(TOPICS_KEPT)
    out = collections.defaultdict(dict)
    for (p, t), g in d.groupby(["p", "type_id"])["name"]:
        out[p][t] = list(g)
    return out


def english(title: str) -> bool:
    return bool(title) and sum(c.isascii() for c in title) > 0.9 * len(title) and len(re.findall(r"[A-Za-z]{2,}", title)) > 0


_SPELLING = {w.lower(): w for w in """CRISPR mRNA siRNA shRNA miRNA tRNA sgRNA gRNA cDNA DNA RNA PCR HIV RSV HPV HBV HCV CMV EBV AAV
    SARS COVID HER2 PD-1 PD-L1 CTLA-4 VEGF EGFR TNF GLP-1 CAR-T T-cell B-cell NK-cell IgG IgE IgA IgM scFv""".split()}
_SPELLED = re.compile(r"(?<![A-Za-z0-9])(" + "|".join(sorted(map(re.escape, _SPELLING), key=len, reverse=True)) + r")(?=s?(?![a-z0-9]))", re.IGNORECASE)


def spelled(title: str) -> str:
    """Usual spelling of common abbreviations: 'Crispr' and 'MRNA' come from titles written in capitals."""
    return _SPELLED.sub(lambda m: _SPELLING[m[1].lower()], title)


def sentence_case(title: str) -> str:
    """'STABILIZED RSV F ANTIBODIES' -> 'Stabilized RSV F antibodies' (short words are often abbreviations)."""
    letters = [c for c in title if c.isalpha()]
    if not letters or sum(c.isupper() for c in letters) < 0.8 * len(letters) or len(title) < 12:
        return title
    small = set("""and the for of in to a an or with by on from as its use uses used at via new same that thereof cell gene
        drug acid stem skin bone lung kit chip oral high low long time body food milk oil salt test than into using type""".split())
    words = [w if re.search(r"\d", w) else w.lower() if len(w.strip("(),.;:")) > 4 or w.lower().strip("(),.;:") in small else w
             for w in title.split()]
    text = " ".join(words)
    return text[:1].upper() + text[1:]


_FORM = re.compile(r"\b(?:inc|llc|ltd|corp|co|gmbh|ag|sa|bv|nv|plc|the|limited|corporation|company|of|and)\b|[^a-z0-9]")


_SMALL = {"OF", "THE", "AND", "FOR", "DE", "LA", "DU", "DER", "DES", "ET"}
_LEGAL = {"INC": "Inc", "INC.": "Inc.", "LTD": "Ltd", "LTD.": "Ltd.", "CO": "Co", "CO.": "Co."}


def _name_case(word: str, first: bool) -> str:
    if word in _LEGAL:
        return _LEGAL[word]
    if word in _SMALL:
        return word.capitalize() if first else word.lower()
    return word.title() if word.isupper() and len(word) > 3 else word


def owner(names) -> list:
    """Owners without country codes and without the second spelling of the same name
    ("Synaffix B.V." and "SYNAFFIX BV"; "The Regents of the University of California" and "UNIV CALIFORNIA")."""
    out, seen = [], []
    for n in names if names is not None else []:
        n = re.sub(r"\s*\([A-Z]{2}\)$", "", sf.clean(n)).strip(" ,;")
        words = {w[:4] for w in re.findall(r"[a-z0-9]+", _FORM.sub(" ", n.lower()).replace("university", "univ")) if len(w) > 1}
        if words and not any(words <= s or s <= words for s in seen):
            seen.append(words)
            out.append(" ".join(_name_case(w, i == 0) for i, w in enumerate(n.split())))
    return out


def main_publication(family: list):
    """The publication shown: a granted US or European patent if there is one, else the newest application."""
    titled = [p for p in family if english(p["title"])]
    return max(titled, key=lambda p: (bool(re.search(r"-B\d?$", p["patent_number"])), OFFICES[::-1].index(p["country"]),
                                      str(p["publication_date"]))) if titled else None


def inventions(pubs: pd.DataFrame) -> list:
    """[(publications of one family, the one shown)], without families lacking an English title."""
    records = pubs.sort_values("family_id").to_dict("records")
    families = [list(g) for _, g in itertools.groupby(records, key=lambda p: p["family_id"])]
    return [(f, m) for f in families if (m := main_publication(f))]


def row_of(family: list, abstracts: dict, topics) -> dict:
    """family: publications (dicts) of one invention, any order."""
    family = sorted(family, key=lambda p: (str(p["publication_date"]), p["patent_number"]))
    main = main_publication(family)
    if main is None:
        return None
    with_text = [abstracts[k] for p in family if (k := "".join(p["patent_number"].split("-")[:2])) in abstracts]
    text = textclean.clean(max(with_text, key=len)).replace("\n", " ") if with_text else ""
    codes = {re.sub(r"\s+", "", c) for p in family for col in ("cpc", "ipcr", "ipc") for c in (p[col] if p[col] is not None else [])}
    fields = collections.Counter(BIOMEDICAL[m[0]] for c in codes if (m := _FIELD.match(c)))
    fields = [f for f, _ in fields.most_common(5)]
    owners = owner(next((p["assignee"] for p in reversed(family) if p["assignee"] is not None and len(p["assignee"])), []))
    facts = [f"Field: {', '.join(fields)}." if fields else ""]
    facts += [f"{ENTITY_TYPES[t]}: {', '.join(names)}." for t, names in sorted((topics or {}).items()) if names]
    numbers = [p["patent_number"] for p in family]
    return {"family_id": str(main["family_id"]), "patent_id": main["patent_number"], "title": spelled(sentence_case(sf.clean(main["title"]))),
            "abstract": " ".join(x for x in [text] + facts if x), "authors": "; ".join(owners[:4]), "journal": "Patent",
            "date": str(family[0]["publication_date"])[:10], "patent_numbers": "; ".join(numbers[:MAX_NUMBERS]),
            "patent_topics": ", ".join(fields), "doi": ""}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default=mss_env.data_root())
    ap.add_argument("--abstracts", action="store_true", help="only fetch the Europe PMC abstracts")
    ap.add_argument("--force", action="store_true", help="read the newest snapshot even if the last one is recent")
    args = ap.parse_args()
    if args.abstracts:
        return fetch_abstracts()
    state = sf.read_state(args.base, "patents")
    if not args.force and state.get("last_run") and (
            date.today() - date.fromisoformat(state["last_run"])).days < REFRESH_DAYS:
        print(f"Last snapshot read on {state['last_run']}; the next one is due after {REFRESH_DAYS} days.")
        return
    files = {n: sf.download(SURECHEMBL + n + ".parquet", sf.cache_dir("surechembl", n + ".parquet"), mss_env.user_agent())
             for n in ("patents", "biomedical_entities", "biomedical_locations")}
    pubs = publications(files["patents"])
    families = inventions(pubs)
    print(f"{len(pubs):,} publications, {len(families):,} inventions", flush=True)
    if len(families) < 500_000:
        raise RuntimeError("Far fewer inventions than expected; the source has probably changed its format.")
    topics = entities(files["biomedical_locations"], files["biomedical_entities"], np.array([m["id"] for _, m in families]))
    db = abstracts_db()
    abstracts = dict(db.execute("SELECT id, text FROM abstract WHERE length(text) > 60"))
    print(f"{len(topics):,} with topics; {len(abstracts):,} abstracts at hand", flush=True)
    rows = pd.DataFrame([row_of(f, abstracts, topics.get(m["id"])) for f, m in families], columns=COLUMNS)
    counts = sf.sync_rows(rows, "family_id", os.path.join(args.base, "patents_df"),
                          os.path.join(args.base, "patents_embed"), "patents", remove_missing=True)
    sf.write_state(args.base, "patents", {"last_run": date.today().isoformat()})
    print(f"Done: {counts}; {len(rows):,} inventions.", flush=True)


if __name__ == "__main__":
    main()
