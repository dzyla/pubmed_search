"""
Proteins -> Manuscript Search (source "Proteins"): what a protein does, in words.

- UniProtKB/Swiss-Prot (CC BY 4.0): the curated description of each protein (function, subunits,
  location, disease). Entries with the same name and the same function text (one protein in many
  species, or several strains of one species) become one row, shown under its best-studied member.
- ChEMBL (CC BY-SA 3.0): antibodies and antibody-drug conjugates used or tested as medicines,
  with target, highest trial phase and diseases.

    python proteins_update.py                    # downloads only what changed
    python proteins_update.py --feeds antibodies
"""
import argparse
import collections
import gzip
import os
import re
import sys
from datetime import datetime

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mss_env  # noqa: E402
import source_files as sf  # noqa: E402

UNIPROT = ("https://ftp.uniprot.org/pub/databases/uniprot/current_release/knowledgebase/complete/"
           "uniprot_sprot.dat.gz")
CHEMBL = "https://www.ebi.ac.uk/chembl/api/data/"
COLUMNS = ["row_id", "protein_id", "title", "abstract", "authors", "journal", "date", "organism", "gene", "pdb_ids",
           "pmids", "accessions", "doi"]
# In this order: the embedding model reads about the first 400 words
TOPICS = {"FUNCTION": "", "CATALYTIC ACTIVITY": "Catalyses: ", "DISEASE": "Disease: ", "SUBUNIT": "Subunits: ",
          "SUBCELLULAR LOCATION": "Location: ", "TISSUE SPECIFICITY": "Tissues: ", "DOMAIN": "Domains: ",
          "PHARMACEUTICAL": "Medicine: ", "BIOTECHNOLOGY": "Biotechnology: ", "SIMILARITY": ""}
MAX_TOPIC, MAX_PDB, MAX_PMIDS = 1500, 40, 10
INFECTION = "(Microbial infection)"
_EVIDENCE = re.compile(r"\s*\{ECO:[^{}]*\}")
_CITED = re.compile(r"\s*\((?:PubMed:\d+(?:, )?|Ref\.\d+(?:, )?|By similarity|Probable|Potential)+\)")


# ---------------------------------------------------------------------------
# UniProt flat file
# ---------------------------------------------------------------------------

def tidy(text: str) -> str:
    text = _CITED.sub("", _EVIDENCE.sub("", " ".join(text.split())))
    return re.sub(r"\.\.(?!\.)", ".", re.sub(r"\s+([.,;])", r"\1", text)).strip()


def join_lines(lines: list) -> str:
    """Wrapped lines as one; a line ending in a hyphen continues its word ("renin-" "angiotensin")."""
    text = "\n".join(x.strip() for x in lines)
    return re.sub(r"(?<=\w)-\n(?!(?:and|or|to)\b)", "-", text).replace("\n", " ")


def parse_entry(lines: list) -> dict:
    """One Swiss-Prot entry (its lines without the final '//')."""
    e = {"acc": "", "name": "", "gene": "", "organism": "", "date": "", "pdb": [], "pmids": [], "topics": {},
         "infection": ""}
    organism, topic, comments, part = [], None, collections.defaultdict(list), False
    for line in lines:
        code, value = line[:2], line[5:]
        if code == "AC" and not e["acc"]:
            e["acc"] = value.split(";")[0].strip()
        elif code == "DT" and not e["date"]:
            e["date"] = datetime.strptime(value[:11].title(), "%d-%b-%Y").strftime("%Y-%m-%d")
        elif code == "DE":
            part = part or value.startswith(("Contains:", "Includes:"))
            m = re.match(r"(?:RecName|SubName): Full=([^;]+)", value)
            if m and not e["name"] and not part:
                e["name"] = tidy(m[1])
        elif code == "GN" and not e["gene"]:
            m = re.match(r"(?:Name|OrderedLocusNames|ORFNames)=([^;,{]+)", value)
            e["gene"] = tidy(m[1]) if m else ""
        elif code == "OS":
            organism.append(value)
        elif code == "RX":
            m = re.search(r"PubMed=(\d+)", value)
            if m:
                e["pmids"].append(m[1])
        elif code == "CC":
            if value.startswith("-!- "):
                topic, _, rest = value[4:].partition(":")
                comments[topic].append([rest])
            elif value.startswith("---"):
                topic = None
            elif topic:
                comments[topic][-1].append(value)
        elif code == "DR" and value.startswith("PDB; "):
            e["pdb"].append(value.split(";")[1].strip())
    e["organism"] = re.sub(r"\s*\((?:strain|isolate)[^()]*(?:\([^()]*\)[^()]*)*\)", "", " ".join(organism).rstrip("."))
    e["organism"] = re.sub(r"(\([^()]*\)).*", r"\1", e["organism"])         # one common name is enough
    for t in TOPICS:
        texts = [join_lines(p) for p in comments.get(t, [])]
        if t == "CATALYTIC ACTIVITY":
            texts = [m[1] for x in texts if (m := re.search(r"Reaction=(.*?);(?: |$)", x))]
        elif t == "SUBCELLULAR LOCATION":
            texts = [re.sub(r"\s*Note=.*", "", x) for x in texts]
        text = " ".join(x if x.endswith((".", "!", "?")) else x + "." for x in map(tidy, texts) if x)
        if t == "FUNCTION" and len(texts) > 1:
            # What a host protein does for a microbe: a sentence at the end of a long text, lost in its vector
            e["infection"] = " ".join(tidy(x.replace(INFECTION, "", 1)) for x in texts if x.strip().startswith(INFECTION))
        if text:
            e["topics"][t] = text if len(text) <= MAX_TOPIC else text[:MAX_TOPIC].rsplit(" ", 1)[0] + " …"
    return e


def read_uniprot(path: str):
    entry = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.startswith("//"):
                yield parse_entry(entry)
                entry = []
            elif not line.startswith(("  ", "FT", "SQ")):
                entry.append(line.rstrip("\n"))


def short_organism(name: str) -> str:
    """'Homo sapiens (Human)' -> 'Human'; 'Measles virus (MeV)' -> 'Measles virus'."""
    m = re.match(r"([^()]+?)\s*\(([^()]+)\)", name)
    return m[2] if m and re.fullmatch(r"[A-Z][a-z' -]{2,30}", m[2]) else (m[1] if m else name)


def _studied(e) -> tuple:
    return bool(e["pdb"]), e["organism"].startswith("Homo sapiens"), len(e["pdb"]), len(e["pmids"]), e["acc"]


def protein_rows(entries) -> pd.DataFrame:
    groups = collections.defaultdict(list)
    for e in entries:
        if not e["topics"]:
            continue                             # "Putative uncharacterized protein": nothing to find
        function = e["topics"].get("FUNCTION", "")
        same = (e["name"].lower(), function.lower()) if function else (e["acc"],)
        groups[same].append(e)
    # Strains of one species (viruses above all) differ in a few words of the function text
    species = collections.defaultdict(list)
    for key, members in groups.items():
        e = max(members, key=_studied)
        species[(key[0], e["gene"].lower(), re.sub(r"\s*\(.*", "", e["organism"])) if len(key) > 1 else key] += members
    rows = []
    for members in species.values():
        members.sort(key=_studied, reverse=True)
        e = members[0]
        others = list(dict.fromkeys(short_organism(m["organism"]) for m in members[1:]))
        others = [o for o in others if o != short_organism(e["organism"])]
        text = [TOPICS[t] + v for t, v in e["topics"].items()]
        if others:
            text.append(f"The same protein is described in {len(others):,} other organism{'s' if len(others) > 1 else ''}"
                        f"{', such as ' if len(others) > 5 else ': '}{', '.join(others[:5])}.")
        pdb = list(dict.fromkeys(p for m in members for p in m["pdb"]))
        row = {"row_id": e["acc"], "protein_id": e["acc"], "title": f"{e['name']}{' (' + e['gene'] + ')' if e['gene'] else ''}, {e['organism']}",
                     "abstract": sf.clean(" ".join(text)),
                     "authors": "", "journal": "UniProt", "date": e["date"], "organism": e["organism"],
                     "gene": e["gene"], "pdb_ids": "; ".join(pdb[:MAX_PDB]), "pmids": "; ".join(e["pmids"][:MAX_PMIDS]),
                     "accessions": "; ".join(m["acc"] for m in members), "doi": ""}
        rows.append(row)
        role = next((m["infection"] for m in members if m["infection"]), "")
        if role:             # a second row; the search shows a protein once
            rows.append({**row, "row_id": e["acc"] + "#infection", "abstract": sf.clean("Role in infection: " + role[:MAX_TOPIC])})
    return pd.DataFrame(rows, columns=COLUMNS)


# ---------------------------------------------------------------------------
# ChEMBL antibodies
# ---------------------------------------------------------------------------

PHASES = {4: "approved medicine", 3: "tested in phase 3 trials", 2: "tested in phase 2 trials", 1: "tested in phase 1 trials"}


def chembl(resource: str, key: str, **params) -> list:
    out, offset = [], 0
    while True:
        r = sf.request("GET", CHEMBL + resource + ".json", mss_env.user_agent(),
                       params={**params, "limit": 1000, "offset": offset}).json()
        out += r[key]
        offset += 1000
        if offset >= r["page_meta"]["total_count"]:
            return out


def chembl_for(resource, key, field, ids, **params) -> list:
    ids = sorted(ids)
    return [x for i in range(0, len(ids), 50) for x in chembl(resource, key, **{field + "__in": ",".join(ids[i:i + 50])}, **params)]


def antibody_row(mol: dict, mechanisms: list, indications: list, targets: dict):
    names = list(dict.fromkeys(s["molecule_synonym"] for s in mol.get("molecule_synonyms") or []))
    name = (mol.get("pref_name") or (names[0] if names else "")).capitalize()
    if not name:
        return None
    phase = int(float(mol.get("max_phase") or 0))
    kind = "antibody-drug conjugate" if "conjugate" in mol["molecule_type"].lower() else "antibody"
    against = list(dict.fromkeys(targets[m["target_chembl_id"]] for m in mechanisms if m.get("target_chembl_id") in targets))
    actions = list(dict.fromkeys(m["mechanism_of_action"] for m in mechanisms if m.get("mechanism_of_action")))
    best = collections.defaultdict(list)
    for i in indications:
        term = i.get("efo_term") or i.get("mesh_heading")
        if term and term not in best[int(float(i.get("max_phase_for_ind") or 0))]:
            best[int(float(i.get("max_phase_for_ind") or 0))].append(term)
    other = [n for n in names if n.lower() != name.lower()][:12]
    year = mol.get("first_approval")
    text = [f"{name} is a therapeutic {kind}{' against ' + ', '.join(against) if against else ''}"
            f"{', ' + PHASES[phase] if phase in PHASES else ''}{f' since {year}' if year and phase == 4 else ''}.",
            f"Mechanism: {'; '.join(actions)}." if actions else "",
            f"Approved for: {', '.join(best[4][:15])}." if best[4] else ""]
    trials = [t for p in (3, 2, 1) for t in best[p] if t not in best[4]][:20]
    text += [f"Tested in trials for: {', '.join(trials)}." if trials else "",
             f"Also known as {', '.join(other)}." if other else ""]
    title = f"{name}, therapeutic {kind}{' against ' + ', '.join(against[:3]) if against else ''}"
    return {"row_id": mol["molecule_chembl_id"], "protein_id": mol["molecule_chembl_id"], "title": title, "abstract": sf.clean(" ".join(t for t in text if t)),
            "authors": "", "journal": "ChEMBL", "date": f"{year}-01-01" if year else "", "organism": "", "gene": "",
            "pdb_ids": "", "pmids": "", "accessions": "; ".join([mol["molecule_chembl_id"], *names][:15]), "doi": ""}


def antibody_rows() -> pd.DataFrame:
    fields = "molecule_chembl_id,pref_name,molecule_type,molecule_synonyms,max_phase,first_approval,molecule_hierarchy"
    mols = [m for kind in ("Antibody", "Antibody drug conjugate")
            for m in chembl("molecule", "molecules", molecule_type=kind, only=fields)]
    ids = {m["molecule_chembl_id"] for m in mols}
    print(f"ChEMBL: {len(ids):,} antibodies and conjugates", flush=True)
    by_mol = {"m": collections.defaultdict(list), "i": collections.defaultdict(list)}
    mech = chembl_for("mechanism", "mechanisms", "molecule_chembl_id", ids)
    for m in mech:
        by_mol["m"][m["molecule_chembl_id"]].append(m)
    for i in chembl_for("drug_indication", "drug_indications", "molecule_chembl_id", ids):
        by_mol["i"][i["molecule_chembl_id"]].append(i)
    targets = {t["target_chembl_id"]: t["pref_name"] for t in chembl_for(
        "target", "targets", "target_chembl_id", {m["target_chembl_id"] for m in mech if m.get("target_chembl_id")},
        only="target_chembl_id,pref_name")}
    rows = [antibody_row(m, by_mol["m"][m["molecule_chembl_id"]], by_mol["i"][m["molecule_chembl_id"]], targets) for m in mols]
    return pd.DataFrame([r for r in rows if r], columns=COLUMNS)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default=mss_env.data_root())
    ap.add_argument("--feeds", nargs="*", default=["uniprot", "antibodies"], choices=["uniprot", "antibodies"])
    args = ap.parse_args()
    state = sf.read_state(args.base, "proteins")
    for feed in args.feeds:
        print(f"=== {feed} ===", flush=True)
        rows = protein_rows(read_uniprot(sf.download(
            UNIPROT, sf.cache_dir("uniprot", "uniprot_sprot.dat.gz"), mss_env.user_agent()))) if feed == "uniprot" else antibody_rows()
        if len(rows) < (100_000 if feed == "uniprot" else 800):
            raise RuntimeError(f"{feed}: only {len(rows):,} rows; the source has probably changed its format.")
        counts = sf.sync_rows(rows, "row_id", os.path.join(args.base, "proteins_df"),
                              os.path.join(args.base, "proteins_embed"), feed, remove_missing=True)
        state[feed] = datetime.now().isoformat(timespec="seconds")
        sf.write_state(args.base, "proteins", state)
        print(f"Done: {counts}; {len(rows):,} rows.", flush=True)


if __name__ == "__main__":
    main()
