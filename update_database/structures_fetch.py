"""
Downloads the metadata behind the "Structures" source: PDB entries (RCSB GraphQL) and
EMDB maps (EMDB search API). Raw records are kept in a local cache (SQLite) outside the
data tree, so weekly runs only fetch entries that are new or were revised.

PDB data are CC0 (wwPDB); EMDB data are CC0 (EMBL-EBI).
"""
import csv
import io
import time
from concurrent.futures import ThreadPoolExecutor

from source_files import Cache, request

GRAPHQL = "https://data.rcsb.org/graphql"
HOLDINGS = "https://data.rcsb.org/rest/v1/holdings/current/entry_ids"
SEARCH = "https://search.rcsb.org/rcsbsearch/v2/query"
EMDB = "https://www.ebi.ac.uk/emdb/api/search/{query}"
EMDB_FACET = 'https://www.ebi.ac.uk/emdb/api/facet/current_status:"REL"?field=current_status'
BATCH, WORKERS = 200, 3
QUERY = """query($ids:[String!]!){entries(entry_ids:$ids){rcsb_id struct{title} struct_keywords{pdbx_keywords text}
rcsb_accession_info{initial_release_date revision_date} exptl{method}
rcsb_entry_info{resolution_combined} pdbx_deposit_group{group_id group_title}
rcsb_primary_citation{title journal_abbrev year pdbx_database_id_DOI pdbx_database_id_PubMed rcsb_authors}
pubmed{rcsb_pubmed_abstract_text} audit_author{name} rcsb_entry_container_identifiers{emdb_ids}
polymer_entities{rcsb_polymer_entity{pdbx_description} rcsb_entity_source_organism{ncbi_scientific_name rcsb_gene_name{value}}
uniprots{rcsb_id rcsb_uniprot_protein{name{value} function{details}}}}
nonpolymer_entities{nonpolymer_comp{chem_comp{id name}}}}}"""
EMDB_FIELDS = ("emdb_id,title,resolution,structure_determination_method,sample_name,natural_source_organism,release_date,"
               "author,primary_citation_title,journal,xref_DOI,xref_PUBMED,fitted_pdbs")


def revised_since(since: str, user_agent: str) -> set:
    """PDB ids whose latest revision is on or after `since` (YYYY-MM-DD)."""
    query = {"query": {"type": "terminal", "service": "text", "parameters": {
                "attribute": "rcsb_accession_info.revision_date", "operator": "greater_or_equal", "value": since}},
             "return_type": "entry", "request_options": {"return_all_hits": True}}
    r = request("POST", SEARCH, user_agent, json=query)
    return {hit["identifier"] for hit in r.json().get("result_set", [])} if r.status_code == 200 else set()


def update_pdb(cache: Cache, user_agent: str, since: str = None, limit: int = None) -> int:
    """Brings the cache up to date; returns the number of entries fetched."""
    current = set(request("GET", HOLDINGS, user_agent).json())
    have = cache.ids()
    if len(current) < 0.9 * len(have):
        raise RuntimeError(f"RCSB lists only {len(current):,} entries, {len(have):,} cached; not updating.")
    cache.drop(have - current)
    todo = sorted((current - have) | (revised_since(since, user_agent) & current if since else set()))[:limit]
    print(f"PDB: {len(current):,} entries, {len(todo):,} to fetch", flush=True)

    def fetch(ids):
        data = request("POST", GRAPHQL, user_agent, json={"query": QUERY, "variables": {"ids": ids}}).json()
        if not (data.get("data") or {}).get("entries"):
            raise RuntimeError(f"RCSB GraphQL: {str(data.get('errors'))[:300]}")
        return {e["rcsb_id"]: e for e in data["data"]["entries"] if e}

    done, t0 = 0, time.time()
    with ThreadPoolExecutor(WORKERS) as pool:
        for records in pool.map(fetch, [todo[i:i + BATCH] for i in range(0, len(todo), BATCH)]):
            cache.put(records)
            done += len(records)
            if done % 10_000 < BATCH:
                print(f"  {done:,} fetched ({done / (time.time() - t0):.0f}/s)", flush=True)
    return done


def fetch_emdb(user_agent: str, rows: int = 1000, workers: int = 3) -> list:
    """All released EMDB maps as dicts (EMDB_FIELDS)."""
    def read(page):                 # pages count from 1; the API silently ignores "start"
        r = request("GET", EMDB.format(query='current_status:"REL"'), user_agent, timeout=90,
                    params={"rows": rows, "page": page, "fl": EMDB_FIELDS, "wt": "csv"})
        return list(csv.DictReader(io.StringIO(r.content.decode("utf-8"))))
    facet = request("GET", EMDB_FACET, user_agent, timeout=90).json()["current_status"]
    total = sum(facet.values())
    with ThreadPoolExecutor(workers) as pool:
        maps = {r["emdb_id"]: r for part in pool.map(read, range(1, total // rows + 2)) for r in part}
    if len(maps) < 0.98 * total:
        raise RuntimeError(f"EMDB returned {len(maps):,} of {total:,} maps; try again later.")
    blank = [f for f in EMDB_FIELDS.split(",") if not any(r.get(f) for r in maps.values())]
    if blank:                       # the API answers unknown field names with empty columns
        raise RuntimeError(f"EMDB fields {', '.join(blank)} are empty for every map; were they renamed?")
    return list(maps.values())
