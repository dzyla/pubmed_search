"""
PDB entries and EMDB maps -> Manuscript Search (source "Structures").

One row per paper, not per entry: structures of one study share an abstract, and a
fragment screen would otherwise fill a results page. Entries are grouped by
  1. the PubMed id, else the DOI, of their primary citation;
  2. for unpublished entries: the PDB deposition group (G_100xxxx), else an identical
     citation title;
  3. otherwise an entry stands alone.
EMDB maps join the group of their fitted PDB model or their citation; the rest are rows
of their own.

The searchable text ("abstract") describes the structures (method, resolution, entry
titles, proteins with gene and organism, ligands), then the paper's abstract, then the
UniProt function of the proteins. PubMed abstracts missing at RCSB (map-only studies)
come from the local PubMed files.

    python structures_update.py            # weekly; the first run downloads everything (~40 min)
    python structures_update.py --no-fetch # rebuild from the local cache

Sources: wwPDB via RCSB PDB (CC0), EMDB (CC0), UniProt (CC BY 4.0).
"""
import argparse
import collections
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mss_env  # noqa: E402
import source_files as sf  # noqa: E402
import structures_fetch as fetch  # noqa: E402

LOOKBACK_DAYS = 14
COLUMNS = ["record_id", "structure_id", "title", "abstract", "authors", "journal", "date", "pdb_ids", "emdb_ids",
           "method", "resolution", "organism", "ligands", "citation_doi", "citation_pmid", "doi", "antibody_organism"]
METHODS = {"X-RAY DIFFRACTION": "X-ray", "ELECTRON MICROSCOPY": "Cryo-EM", "SOLUTION NMR": "NMR",
           "SOLID-STATE NMR": "NMR", "ELECTRON CRYSTALLOGRAPHY": "Electron crystallography",
           "NEUTRON DIFFRACTION": "Neutron diffraction", "FIBER DIFFRACTION": "Fiber diffraction",
           "POWDER DIFFRACTION": "Powder diffraction", "SOLUTION SCATTERING": "Solution scattering"}
METHOD_WORDS = {"X-ray": "X-ray crystal structure", "Cryo-EM": "Cryo-EM structure", "NMR": "NMR structure"}
# EMDB methods; everything there is electron microscopy.
EMDB_METHODS = {"electronCrystallography": "Electron crystallography"}
# Buffer, salt and cryoprotectant molecules that say nothing about the study.
ADDITIVES = set("HOH DOD SO4 PO4 GOL EDO PEG PG4 PGE 1PE P6G 2PE PE4 CL NA K ACT ACY FMT DMS MPD MRD TRS EPE MES "
                "IOD BR NO3 NH4 CIT FLC BME DTT IPA EOH MLI TLA SCN AZI UNX UNL IMD BCT CO3 PEU OXL BU3 PGO CAC".split())
# Chains of antibodies, to find "mouse antibody bound to …"; other proteins also have heavy and light chains.
ANTIBODY = re.compile(r"\bfabs?\b|antibod|nanobod|sybod|\bv[hl]h?h?\b|\bscfv|\bfv\b|\bmabs?\b|immunoglobulin|\bigg|"
                      r"(heavy|light|kappa|lambda)[ -]chain", re.IGNORECASE)
NOT_ANTIBODY = re.compile(r"myosin|clathrin|dynein|kinesin|ferritin|toxin|factor|coagulation|mhc|receptor|hydrogenase|"
                          r"thrombin|cathepsin|plasmin|c4b|complement", re.IGNORECASE)
NO_JOURNAL = ("to be published", "")


def first(*values) -> str:
    return next((v for v in map(sf.clean, values) if v), "")


def sentence(text: str) -> str:
    return text if not text or text[-1] in ".!?" else text + "."


def calm(name: str) -> str:
    """'SERUM ALBUMIN' -> 'Serum albumin'; mixed case and short symbols stay."""
    if len(name) <= 6 or name != name.upper():
        return name
    name = re.sub(r"(?<![\w-])[A-Z]{4,}(?![\w-]*\d)", lambda m: m.group(0).lower(), name)
    return name[:1].upper() + name[1:]


def pdb_entry(e: dict) -> dict:
    """RCSB GraphQL record -> flat entry."""
    cit = e.get("rcsb_primary_citation") or {}
    info = e.get("rcsb_entry_info") or {}
    group = (e.get("pdbx_deposit_group") or [{}])[0] or {}
    proteins, functions = [], []
    for p in e.get("polymer_entities") or []:
        uni = p.get("uniprots") or []
        org = (p.get("rcsb_entity_source_organism") or [{}])[0] or {}
        genes = [g.get("value") for g in org.get("rcsb_gene_name") or [] if g and g.get("value")]
        name = first((p.get("rcsb_polymer_entity") or {}).get("pdbx_description"))
        if name:
            proteins.append((calm(name), sf.clean(genes[0]) if genes else "", sf.clean(org.get("ncbi_scientific_name"))))
        for u in uni:
            f = ((u or {}).get("rcsb_uniprot_protein") or {}).get("function") or {}
            if f.get("details"):
                functions.append(sf.clean(f["details"]))
    ligands = []
    for n in e.get("nonpolymer_entities") or []:
        c = ((n or {}).get("nonpolymer_comp") or {}).get("chem_comp") or {}
        if c.get("id") and c["id"] not in ADDITIVES:
            ligands.append((c["id"], sf.clean(c.get("name"))))
    res = [r for r in info.get("resolution_combined") or [] if r]
    methods = [METHODS.get(x["method"], x["method"].capitalize()) for x in e.get("exptl") or [] if x.get("method")]
    acc = e.get("rcsb_accession_info") or {}
    authors = cit.get("rcsb_authors") or [a["name"] for a in e.get("audit_author") or [] if a.get("name")]
    return {"id": e["rcsb_id"], "kind": "pdb", "title": sf.clean((e.get("struct") or {}).get("title")),
            "keywords": sf.clean((e.get("struct_keywords") or {}).get("text")),
            "date": (acc.get("initial_release_date") or "")[:10], "methods": methods or [""],
            "resolution": min(res) if res else None, "proteins": proteins, "functions": functions, "ligands": ligands,
            "cit_title": sf.clean(cit.get("title")), "journal": sf.clean(cit.get("journal_abbrev")),
            "doi": sf.clean(cit.get("pdbx_database_id_DOI")).lower(),
            "pmid": str(cit.get("pdbx_database_id_PubMed") or ""), "authors": [sf.clean(a) for a in authors],
            "paper": sf.clean((e.get("pubmed") or {}).get("rcsb_pubmed_abstract_text")),
            "group": sf.clean(group.get("group_id")), "maps": (e.get("rcsb_entry_container_identifiers") or {}).get("emdb_ids") or []}


def emdb_entry(r: dict) -> dict:
    """EMDB search row (CSV) -> flat entry."""
    split = lambda v: [x.strip() for x in re.split(r",(?=\S)", v or "") if x.strip()]   # noqa: E731
    title = sf.clean(r.get("title"))
    organisms = split(r.get("natural_source_organism"))
    organism = organisms[0] if len(set(organisms)) == 1 else ""
    names = [n for n in dict.fromkeys(split(r.get("sample_name"))) if n.lower() != title.lower()]
    try:
        res = float(r.get("resolution") or 0) or None
    except ValueError:
        res = None
    doi = re.sub(r"^doi:", "", sf.clean(r.get("xref_DOI")).lower())
    pmid = sf.clean(r.get("xref_PUBMED")).split(".")[0]
    return {"id": r["emdb_id"], "kind": "emdb", "title": title, "keywords": "", "date": (r.get("release_date") or "")[:10],
            "methods": [EMDB_METHODS.get(r.get("structure_determination_method"), "Cryo-EM")], "resolution": res,
            "proteins": [(calm(n), "", organism) for n in names], "functions": [], "ligands": [],
            "cit_title": sf.clean(r.get("primary_citation_title")), "journal": sf.clean(r.get("journal")),
            "doi": doi if doi.startswith("10.") else "", "pmid": pmid if pmid.isdigit() else "",
            "authors": split(r.get("author")), "paper": "", "group": "",
            "models": [x.strip().upper() for x in re.split(r"[,\s]+", r.get("fitted_pdbs") or "") if x.strip()]}


def title_key(text: str) -> str:
    key = re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()
    return key if len(key) >= 30 else ""


def group_key(e: dict) -> str:
    if e["pmid"]:
        return "pmid:" + e["pmid"]
    if e["doi"]:
        return "doi:" + e["doi"]
    if e["group"]:
        return "group:" + e["group"]
    if e["cit_title"] and title_key(e["cit_title"]) and e["authors"]:
        return f"title:{title_key(e['cit_title'])[:150]}|{e['authors'][0].lower()}"
    return f"{e['kind']}:{e['id']}"


def group_entries(pdb: list, emdb: list) -> dict:
    """group key -> entries (PDB first). A DOI-only entry joins the PubMed group of the same DOI."""
    by_doi = {e["doi"]: "pmid:" + e["pmid"] for e in pdb + emdb if e["doi"] and e["pmid"]}
    key_of, groups = {}, collections.defaultdict(list)
    for e in pdb:
        key = key_of[e["id"]] = by_doi.get(e["doi"]) if not e["pmid"] and e["doi"] in by_doi else group_key(e)
        groups[key].append(e)
    map_to_model = {m: e["id"] for e in pdb for m in e["maps"]}
    for e in emdb:
        model = next((m for m in e["models"] if m in key_of), None) or map_to_model.get(e["id"])
        key = key_of[model] if model else (by_doi.get(e["doi"]) if not e["pmid"] and e["doi"] in by_doi else group_key(e))
        groups[key].append(e)
    return groups


def listing(items: list, keep: int, sep: str = "; ") -> str:
    items = list(dict.fromkeys(i for i in items if i))
    return sep.join(items[:keep]) + (f" and {len(items) - keep} more" if len(items) > keep else "")


def group_row(key: str, entries: list, papers: dict) -> dict:
    entries = sorted(entries, key=lambda e: (e["kind"] != "pdb", e["date"], e["id"]))
    lead = entries[0]
    pdb = [e for e in entries if e["kind"] == "pdb"]
    cited = next((e for e in entries if e["pmid"] or e["doi"]), None)
    cit = cited or next((e for e in entries if e["cit_title"]), lead)
    published = cited is not None
    record = papers.get(cit["pmid"], {})          # the paper in PubMed, for studies RCSB has no abstract of
    title = first(cit["cit_title"] if published or len(entries) > 1 else "", lead["title"], cit["cit_title"], lead["id"])
    methods = [m for m, _ in collections.Counter(m for e in entries for m in e["methods"] if m).most_common()]
    res = [e["resolution"] for e in entries if e["resolution"]]
    # Proteins and ligands seen in most entries first
    prot = collections.Counter(p for e in (pdb or entries) for p in dict.fromkeys(e["proteins"]))
    lig = collections.Counter(x for e in entries for x in dict.fromkeys(e["ligands"]))
    organisms = [o for o, _ in collections.Counter(p[2] for p in prot.elements() if p[2]).most_common()]

    hosts = [o for (n, _, o) in prot if o and ANTIBODY.search(n) and not NOT_ANTIBODY.search(n)]

    kind = listing([METHOD_WORDS.get(m, m + " structure") for m in methods], 3, ", ") or "Structure"
    span = "" if not res else (f" at {min(res):.1f} Å" if max(res) - min(res) < 0.05 else f" at {min(res):.1f}-{max(res):.1f} Å")
    count = f" ({len(entries)} entries)" if len(entries) > 1 else ""
    parts = [f"{kind}{span}{count}."]
    titles = [e["title"] for e in entries if title_key(e["title"]) != title_key(title) or not title_key(title)]
    titles = [t for t in titles if t != title]
    if titles:
        parts.append(sentence(listing(titles, 3)))
    if prot:
        named = [n + (f" ({', '.join(x for x in (g if g.lower() != n.lower() else '', o) if x)})" if g or o else "")
                 for (n, g, o), _ in prot.most_common()]
        parts.append(sentence("Contains: " + listing(named, 6)))
    if lig:
        parts.append(sentence("Ligands: " + listing([f"{n} ({i})" if n and n != i else i for (i, n), _ in lig.most_common()], 6)))
    paper = next((e["paper"] for e in entries if e["paper"]), "") or record.get("abstract", "")
    if paper:
        parts.append(sentence(paper))
    elif lead["keywords"]:
        parts.append(sentence("Keywords: " + lead["keywords"]))
    functions = list(dict.fromkeys(f for e in pdb for f in e["functions"]))[:2]
    if functions:
        parts.append(sentence("Function: " + " ".join(sentence(f[:400].rsplit(" ", 1)[0] if len(f) > 400 else f) for f in functions)))
    authors, journal = cit["authors"] or lead["authors"], cit["journal"]
    if not pdb and record.get("authors"):         # EMDB lists authors in no particular order
        authors, journal = record["authors"].split("; "), record["journal"] or journal
    ids = [e["id"] for e in entries]
    maps = dict.fromkeys([i for i in ids if i.startswith("EMD-")] + [m for e in pdb for m in e["maps"]])
    return {"record_id": key, "structure_id": lead["id"], "title": title, "abstract": " ".join(parts),
            "authors": "; ".join(authors), "journal": "" if journal.lower() in NO_JOURNAL else journal,
            "date": min((e["date"] for e in entries if e["date"]), default=""),
            "pdb_ids": "; ".join(e["id"] for e in pdb), "emdb_ids": "; ".join(maps),
            "method": "; ".join(methods), "resolution": round(min(res), 2) if res else None,
            "organism": listing(organisms, 5), "ligands": "; ".join(i for (i, _), _ in lig.most_common(40)),
            "citation_doi": cit["doi"], "citation_pmid": cit["pmid"], "doi": "",
            "antibody_organism": "; ".join(dict.fromkeys(hosts))}


def pubmed_papers(pmids: list, base: str) -> dict:
    """PMID -> {abstract, authors, journal} from the locally indexed PubMed files (newest version of each record)."""
    from aux_index import AuxIndex
    from data_handler import read_parquet_rows
    from identifiers import id_key, token_hash
    index = AuxIndex(os.path.join(base, "aux_index"), "PubMed")
    if not pmids or not index.refresh():
        return {}
    found, stems, rows = index.paper_rows([token_hash(id_key("pmid", p)) for p in pmids])
    by_file = collections.defaultdict(list)
    for p, ok, s, r in zip(pmids, found, stems, rows):
        if ok:
            by_file[int(s)].append((p, int(r)))
    def read(item):
        s, wanted = item
        path = os.path.join(base, mss_env.pubmed_dir("parquet_files"), index.stems[s] + ".parquet")
        if not os.path.exists(path):
            return {}
        got, _ = read_parquet_rows(path, [r for _, r in wanted], ["abstract", "authors", "journal"])
        return {p: {"abstract": sf.clean(a), "authors": sf.clean(w), "journal": sf.clean(j)}
                for (p, _), a, w, j in zip(wanted, got["abstract"], got["authors"], got["journal"])}
    out = {}
    with ThreadPoolExecutor(8) as pool:
        for part in pool.map(read, by_file.items()):
            out.update(part)
    return out


def cached_papers(pmids: list, base: str) -> dict:
    """pubmed_papers, remembering the papers already looked up."""
    cache = sf.Cache(sf.cache_dir("structures", "papers.sqlite"))
    known = {r["pmid"]: r for r in cache}
    fresh = pubmed_papers([p for p in pmids if p not in known], base)
    cache.put({p: {"pmid": p, **r} for p, r in fresh.items() if r["abstract"]})
    return {**known, **fresh}


def build(pdb: list, emdb: list, base: str) -> pd.DataFrame:
    groups = group_entries(pdb, emdb)
    missing = sorted({e["pmid"] for g in groups.values() if not any(e["paper"] for e in g) for e in g if e["pmid"]})
    papers = cached_papers(missing, base)
    print(f"{len(pdb):,} PDB entries + {len(emdb):,} EMDB maps -> {len(groups):,} rows; "
          f"{sum(bool(papers.get(p, {}).get("abstract")) for p in missing):,} of {len(missing):,} missing abstracts found in PubMed", flush=True)
    return pd.DataFrame([group_row(k, g, papers) for k, g in groups.items()], columns=COLUMNS)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default=mss_env.data_root())
    ap.add_argument("--pubmed-base", default=mss_env.data_root(), help="where the PubMed files and aux index are")
    ap.add_argument("--fetch-only", action="store_true")
    ap.add_argument("--no-fetch", action="store_true", help="rebuild from the local cache")
    args = ap.parse_args()
    started, last = date.today(), sf.read_state(args.base, "structures").get("last_run")
    print(f"=== PDB/EMDB structures ({'last run ' + last if last else 'first run'}) ===", flush=True)
    cache = sf.Cache(sf.cache_dir("structures", "pdb.sqlite"))
    emdb_path = sf.cache_dir("structures", "emdb.json")
    if not args.no_fetch:
        since = (date.fromisoformat(last) - timedelta(days=LOOKBACK_DAYS)).isoformat() if last else None
        fetch.update_pdb(cache, mss_env.user_agent(), since)
    if not args.no_fetch or not os.path.exists(emdb_path):
        maps = fetch.fetch_emdb(mss_env.user_agent())
        with open(emdb_path + ".tmp", "w") as f:
            json.dump(maps, f)
        os.replace(emdb_path + ".tmp", emdb_path)
    if args.fetch_only:
        return
    with open(emdb_path) as f:
        emdb = [emdb_entry(r) for r in json.load(f)]
    rows = build([pdb_entry(e) for e in cache], emdb, args.pubmed_base)
    counts = sf.sync_rows(rows, "record_id", os.path.join(args.base, "structures_df"),
                          os.path.join(args.base, "structures_embed"), "structures", remove_missing=True)
    sf.write_state(args.base, "structures", {"last_run": started.isoformat(),
                                             "finished": datetime.now().isoformat(timespec="seconds")})
    print(f"Done: {counts}; {len(rows):,} studies indexed.", flush=True)


if __name__ == "__main__":
    main()
