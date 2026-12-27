"""
Structures search vs RCSB PDB's own full-text search, on questions as people type them.

Each question has relevance rules: every pattern must occur in the study's text (title,
entry titles, molecules, abstract). Both systems are judged with the same rules on the
same local records; RCSB entries are grouped into studies first, so neither is favoured
by many entries of one paper. Needs a running backend with the Structures source.

    MSS_INTERNAL_KEY=dev python eval/structures_vs_rcsb.py --base <folder with structures_df> [--url http://127.0.0.1:8080]
"""
import argparse
import glob
import os
import re
import time

import pandas as pd
import requests

RCSB = "https://search.rcsb.org/rcsbsearch/v2/query"
# (question, the keywords an expert would type instead, rules)
QUESTIONS = [
    ("how does the coronavirus spike attach to its human receptor", "coronavirus spike ACE2", [r"spike|receptor.binding domain", r"ACE2|angiotensin.converting"]),
    ("antibody that blocks measles virus fusion protein", "measles fusion antibody", [r"measles", r"fusion", r"antibod|\bfab\b|\bmab"]),
    ("painkiller bound to opioid receptor", "opioid receptor agonist", [r"opioid receptor"]),
    ("cancer drug locking KRAS G12C in the inactive state", "KRAS G12C inhibitor", [r"k-?ras", r"G12C"]),
    ("bacterial pump that throws antibiotics out of the cell", "multidrug efflux pump", [r"efflux|multidrug", r"antibiotic|drug|resistan"]),
    ("CRISPR enzyme cutting DNA with its guide RNA", "Cas9 guide RNA DNA", [r"cas9|cas12|cpf1|crispr", r"\bDNA\b"]),
    ("ribosome stalled by an antibiotic", "ribosome antibiotic", [r"ribosom", r"antibiotic|macrolide|mycin|cycline"]),
    ("amyloid fibrils from Alzheimer's disease brain tissue", "Alzheimer tau filament", [r"alzheimer", r"tau|amyloid|filament|fibril"]),
    ("lysosomal potassium channel linked to Parkinson's disease", "TMEM175", [r"TMEM175"]),
    ("capsaicin heat sensing channel", "TRPV1 capsaicin", [r"TRPV1|capsaicin|vanilloid"]),
    ("insulin bound to its receptor", "insulin receptor", [r"insulin receptor"]),
    ("weight loss peptide hormone receptor with G protein", "GLP-1 receptor", [r"GLP-?1|glucagon-like|GIP\b", r"receptor"]),
    ("how HIV protease becomes resistant to inhibitors", "HIV protease resistance", [r"HIV", r"protease", r"resistan"]),
    ("HIV capsid with a long acting inhibitor", "HIV capsid lenacapavir", [r"HIV", r"capsid", r"lenacapavir|GS-CA1|inhibitor|PF74"]),
    ("proteasome degrading a ubiquitinated substrate", "proteasome substrate", [r"proteasome", r"substrate|ubiquitin"]),
    ("designed miniprotein binders to a virus", "de novo miniprotein spike", [r"design|de novo", r"miniprotein|minibinder|mini-?binder|de novo", r"vir|spike|hemagglutinin"]),
    ("nucleosome remodeling by a motor protein", "nucleosome remodeling", [r"nucleosome", r"remodel"]),
    ("enzyme that breaks down plastic bottles", "PETase", [r"PET(ase)?\b|polyethylene terephthalate|terephthalate"]),
    ("nitrogen fixing enzyme with metal cluster", "nitrogenase", [r"nitrogenase"]),
    ("light harvesting complex in plants", "photosystem light harvesting", [r"photosystem|light.harvesting"]),
    ("cystic fibrosis channel with corrector drugs", "CFTR corrector", [r"CFTR|cystic fibrosis transmembrane"]),
    ("broadly neutralizing antibody against influenza stem", "influenza hemagglutinin stem antibody", [r"influenza|hemagglutinin", r"stem|stalk", r"antibod|\bfab\b"]),
    ("PROTAC ternary complex with E3 ligase", "PROTAC ternary complex", [r"PROTAC|degrader", r"ligase|cereblon|VHL|von hippel"]),
    ("mitochondrial ATP synthase rotation states", "ATP synthase rotary state", [r"ATP synthase|ATPase", r"rotat|rotor|state"]),
]


def rcsb_ids(question: str, rows: int = 100) -> list:
    body = {"query": {"type": "terminal", "service": "full_text", "parameters": {"value": question}}, "return_type": "entry",
            "request_options": {"paginate": {"start": 0, "rows": rows}, "sort": [{"sort_by": "score", "direction": "desc"}]}}
    r = requests.post(RCSB, json=body, timeout=30)
    if r.status_code == 204:
        return []
    r.raise_for_status()
    return [x["identifier"] for x in r.json()["result_set"]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--keywords", action="store_true", help="ask with expert keywords instead of the question")
    ap.add_argument("--show", action="store_true", help="print the first three titles of both")
    args = ap.parse_args()
    df = pd.concat([pd.read_parquet(p, columns=["structure_id", "title", "abstract", "pdb_ids", "emdb_ids"])
                    for p in glob.glob(os.path.join(args.base, "structures_df", "*.parquet"))], ignore_index=True)
    text = (df["title"] + " " + df["abstract"]).tolist()
    study = {i: k for k, (p, m) in enumerate(zip(df["pdb_ids"], df["emdb_ids"])) for i in f"{p}; {m}".split("; ") if i}
    totals = []
    for question, keywords, rules in QUESTIONS:
        question = keywords if args.keywords else question
        good = lambda k: all(re.search(p, text[k], re.IGNORECASE) for p in rules)       # noqa: E731
        r = requests.post(args.url + "/v1/search", timeout=90, headers={"X-API-Key": os.environ.get("MSS_INTERNAL_KEY", "")},
                          json={"query": question, "top_k": 10, "sources": ["Structures"], "high_quality_only": False})
        r.raise_for_status()
        ours = [study[p["registry_id"]] for p in r.json()["results"]]
        theirs = list(dict.fromkeys(study[i] for i in rcsb_ids(question) if i in study))[:10]
        a, b = sum(map(good, ours)), sum(map(good, theirs))
        totals.append((a, b, bool(ours) and good(ours[0]), bool(theirs) and good(theirs[0])))
        print(f"{a:3d} {b:3d}   {question}", flush=True)
        if args.show:
            for name, ks in (("ours", ours), ("rcsb", theirs)):
                print("".join(f"          {name}: {'+' if good(k) else '-'} {df['title'][k][:110]}\n" for k in ks[:3]), end="")
        time.sleep(0.3)
    n = len(totals)
    print(f"\nRelevant studies in the top 10: ours {sum(t[0] for t in totals) / n:.1f}, RCSB {sum(t[1] for t in totals) / n:.1f}"
          f"\nFirst result relevant:          ours {sum(t[2] for t in totals)}/{n}, RCSB {sum(t[3] for t in totals)}/{n}")


if __name__ == "__main__":
    main()
