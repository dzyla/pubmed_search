"""Structures (PDB/EMDB), GEO, other funders and EU trials: parsing, grouping, storage, links and search filters."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path[:0] = [ROOT, os.path.join(ROOT, "update_database")]
import citations  # noqa: E402
import ctis_update as ctis  # noqa: E402
import funders_update as fu  # noqa: E402
import geo_update as geo  # noqa: E402
import paper_links as pl  # noqa: E402
import search_logic  # noqa: E402
import source_files as sf  # noqa: E402
import structures_update as su  # noqa: E402


def pdb(pid, pmid=None, doi=None, title="Structure of X", res=2.0, method="X-RAY DIFFRACTION", maps=None, group=None,
        cit_title="", abstract=None, ligands=(), protein="Fusion glycoprotein F0", function=None):
    return su.pdb_entry({
        "rcsb_id": pid, "struct": {"title": title}, "struct_keywords": {"text": "VIRAL PROTEIN"},
        "rcsb_accession_info": {"initial_release_date": "2024-04-23T00:00:00Z"}, "exptl": [{"method": method}],
        "rcsb_entry_info": {"resolution_combined": [res] if res else None},
        "pdbx_deposit_group": [{"group_id": group}] if group else None,
        "rcsb_primary_citation": {"title": cit_title, "journal_abbrev": "Science", "pdbx_database_id_DOI": doi,
                                  "pdbx_database_id_PubMed": pmid, "rcsb_authors": ["Doe, J.", "Roe, R."]},
        "pubmed": {"rcsb_pubmed_abstract_text": abstract} if abstract else None, "audit_author": [{"name": "Doe, J."}],
        "rcsb_entry_container_identifiers": {"emdb_ids": maps},
        "polymer_entities": [{"rcsb_polymer_entity": {"pdbx_description": protein},
                              "rcsb_entity_source_organism": [{"ncbi_scientific_name": "Measles virus", "rcsb_gene_name": [{"value": "F"}]}],
                              "uniprots": [{"rcsb_uniprot_protein": {"function": {"details": function}}}] if function else None}],
        "nonpolymer_entities": [{"nonpolymer_comp": {"chem_comp": {"id": i, "name": n}}} for i, n in ligands]})


def emdb(eid, models="", pmid="", doi="", title="A map", res="3.2"):
    return su.emdb_entry({"emdb_id": eid, "title": title, "resolution": res, "structure_determination_method": "singleParticle",
                          "sample_name": "Ribosome,Protein,with comma-free name", "natural_source_organism": "Homo sapiens,Homo sapiens",
                          "release_date": "2025-01-02T00:00:00Z", "xref_PUBMED": pmid,
                          "xref_DOI": doi, "fitted_pdbs": models})


def test_entries_are_grouped_by_paper():
    groups = su.group_entries(
        [pdb("1AAA", 11), pdb("1AAB", 11), pdb("2BBB", doi="10.1/B"), pdb("3CCC"), pdb("3CCD"),
         pdb("4AAA", group="G_1002001"), pdb("4AAB", group="G_1002001"), pdb("5AAA", 55, "10.1/five"), pdb("5AAB", doi="10.1/FIVE")],
        [emdb("EMD-1", models="1aaa"), emdb("EMD-2", pmid="11"), emdb("EMD-3"), emdb("EMD-4", doi="10.1/five")])
    ids = {k: [e["id"] for e in v] for k, v in groups.items()}
    assert ids["pmid:11"] == ["1AAA", "1AAB", "EMD-1", "EMD-2"]
    assert ids["doi:10.1/b"] == ["2BBB"] and ids["pdb:3CCC"] == ["3CCC"] and ids["pdb:3CCD"] == ["3CCD"]
    assert ids["group:G_1002001"] == ["4AAA", "4AAB"] and ids["emdb:EMD-3"] == ["EMD-3"]
    assert ids["pmid:55"] == ["5AAA", "5AAB", "EMD-4"]


def test_structure_row_text_and_metadata():
    a = pdb("8ABC", 11, "10.1/x", "Prefusion F bound to Fab 77", 2.8, "ELECTRON MICROSCOPY", ["EMD-9"], cit_title="A neutralizing antibody prevents fusion",
            abstract="Measles virus enters cells", ligands=[("NAG", "N-acetylglucosamine"), ("SO4", "SULFATE ION")], function="Fuses membranes")
    b = pdb("8ABD", 11, "10.1/x", "Prefusion F alone", 2.31)
    row = su.group_row("pmid:11", [b, a], {})
    assert row["title"] == "A neutralizing antibody prevents fusion"
    assert row["pdb_ids"] == "8ABC; 8ABD" and row["emdb_ids"] == "EMD-9" and row["structure_id"] == "8ABC"
    assert row["resolution"] == 2.31 and set(row["method"].split("; ")) == {"Cryo-EM", "X-ray"}
    text = row["abstract"]
    for part in ("2.3-2.8 Å (2 entries)", "Prefusion F bound to Fab 77", "Measles virus)", "N-acetylglucosamine (NAG)",
                 "Measles virus enters cells.", "Function: Fuses membranes."):
        assert part in text
    assert "SULFATE" not in text and "SO4" not in row["ligands"]
    assert row["doi"] == "" and row["citation_doi"] == "10.1/x"       # the paper's DOI must not make it a duplicate of the paper


def test_abstract_of_a_map_only_study_comes_from_pubmed():
    row = su.group_row("pmid:7", [emdb("EMD-7", pmid="7")], {"7": {"abstract": "From PubMed.", "authors": "A First; B Second", "journal": "Nature"}})
    assert row["authors"] == "A First; B Second" and row["journal"] == "Nature"
    assert "From PubMed." in row["abstract"] and row["method"] == "Cryo-EM" and row["pdb_ids"] == ""


def test_calm_names():
    assert su.calm("SERUM ALBUMIN") == "Serum albumin"
    assert su.calm("CYTOCHROME P450 2C9") == "Cytochrome P450 2C9" and su.calm("INTERLEUKIN-2") == "INTERLEUKIN-2"
    assert su.calm("KRAS") == "KRAS" and su.calm("Spike glycoprotein") == "Spike glycoprotein"


def test_emdb_download_reads_every_page_and_notices_missing_ones(monkeypatch):
    import structures_fetch as fe

    class R:
        fill = ",x"

        def __init__(self, ids):
            self.content = (fe.EMDB_FIELDS + "\n" + "".join(f"EMD-{i}" + self.fill * fe.EMDB_FIELDS.count(",") + "\n" for i in ids)).encode()

        def json(self):
            return {"current_status": {"rel": 25}}
    monkeypatch.setattr(fe, "request", lambda m, u, a, params=None, **k: R(range(10 * (params["page"] - 1), min(25, 10 * params["page"])) if params else []))
    assert len(fe.fetch_emdb("ua", rows=10)) == 25
    monkeypatch.setattr(R, "fill", ",")                      # renamed fields come back empty
    with pytest.raises(RuntimeError, match="empty"):
        fe.fetch_emdb("ua", rows=10)
    monkeypatch.setattr(R, "fill", ",x")
    monkeypatch.setattr(fe, "request", lambda m, u, a, params=None, **k: R(range(10)))      # the same page every time
    with pytest.raises(RuntimeError):
        fe.fetch_emdb("ua", rows=10)


# --- storage -----------------------------------------------------------------

def fake_embed(df):
    return np.array([[len(t) % 256, len(a) % 256] * 24 for t, a in zip(df["title"], df["abstract"])], dtype=np.uint8)


def test_sync_rows_adds_updates_removes_and_stays_aligned(tmp_path):
    d, e = str(tmp_path / "df"), str(tmp_path / "emb")
    frame = lambda items: pd.DataFrame([{"id": i, "title": t, "abstract": a, "n": n} for i, t, a, n in items])  # noqa: E731
    base = [(f"r{i}", "t" * (i + 1), "a", 1.0) for i in range(20)]
    sync = lambda rows, **kw: sf.sync_rows(frame(rows), "id", d, e, "x", embed_fn=fake_embed, **kw)            # noqa: E731
    assert sync(base) == {"new": 20, "updated": 0, "reembedded": 0, "removed": 0}
    assert sync(base) == {"new": 0, "updated": 0, "reembedded": 0, "removed": 0}
    changed = [("r0", "new title here", "a", 1.0), ("r1", "tt", "a", 2.0)] + base[2:19] + [("r99", "t" * 50, "a", 1.0)]
    assert sync(changed, remove_missing=True) == {"new": 1, "updated": 2, "reembedded": 1, "removed": 1}
    seen = {}
    for f in os.listdir(d):
        df, bits = pd.read_parquet(os.path.join(d, f)), np.load(os.path.join(e, f[:-8] + ".npy"))
        assert len(df) == len(bits) and (fake_embed(df) == bits).all()
        seen.update(zip(df["id"], df["title"]))
    assert seen == {i: t for i, t, _, _ in changed}
    with pytest.raises(RuntimeError):                  # a broken download must not empty the index
        sync(base[:3], remove_missing=True)
    assert sf.sync_rows(frame(base[:1]), "id", d, e, "other", embed_fn=fake_embed)["new"] == 1     # feeds are separate


# --- feeds -------------------------------------------------------------------

def test_geo_rows():
    rec = {"accession": "GSE1", "title": "Hearts", "summary": "RNA from hearts.", "taxon": "Mus musculus",
           "gdstype": "Expression profiling by array", "n_samples": 6, "pdat": "2015/02/01", "pubmedids": ["12", "13"]}
    row = geo.to_row(rec)
    assert row["date"] == "2015-02-01" and row["pmids"] == "12; 13"
    assert row["abstract"] == "RNA from hearts. Organism: Mus musculus. Data type: Expression profiling by array. 6 samples."
    assert geo.to_row({**rec, "summary": "This SuperSeries is composed of the SubSeries listed below."}) is None


def test_geo_oversized_pages_are_split_and_read_as_xml(monkeypatch, tmp_path):
    class R:
        def __init__(self, body):
            self.text, self.content, self.body = str(body), body if isinstance(body, bytes) else b"", body

        def json(self):
            return self.body
    xml = (b'<eSummaryResult><DocSum><Id>2</Id><Item Name="Accession">GSE2</Item><Item Name="entryType">GSE</Item><Item Name="title">Big</Item>'
           b'<Item Name="n_samples">90000</Item><Item Name="PubMedIds"><Item Name="int">9</Item></Item></DocSum></eSummaryResult>')

    def request(method, url, ua, params):
        if "esearch" in url:
            return R({"esearchresult": {"count": "4", "querykey": "1", "webenv": "w"}})
        if "retmode" not in params:
            return R(xml)
        ids = range(params["retstart"], min(4, params["retstart"] + params["retmax"]))
        if 2 in ids:
            return R({"eutilsresult": {"ERROR": "Input XML size is 6 bytes, and cannot be transformed to JSON."}})
        return R({"result": {"uids": list(ids), **{i: {"accession": f"GSE{i}", "entrytype": "GSE", "title": "t"} for i in ids}}})
    monkeypatch.setattr(sf, "request", request)
    monkeypatch.setattr(geo, "GAP_S", 0)
    cache = sf.Cache(str(tmp_path / "g.sqlite"))
    assert geo.fetch(cache) == 4 and cache.ids() == {"GSE0", "GSE1", "GSE2", "GSE3"}
    big = next(r for r in cache if r["accession"] == "GSE2")
    assert geo.to_row(big)["n_samples"] == 90000 and geo.to_row(big)["pmids"] == "9"


def test_funder_rows():
    text = "An objective that is long enough to be kept as a searchable abstract."
    eu = fu.eu_row({"id": "101", "acronym": "ABC", "title": "Cells", "objective": text, "startDate": "2022-09-01", "endDate": "",
                    "frameworkProgramme": "HORIZON", "fundingScheme": "HORIZON-ERC", "ecMaxContribution": "2073781,25"}, {"name": "ETH", "country": "CH"})
    assert eu["title"] == "Cells (ABC)" and eu["total_cost"] == 2073781.25 and eu["date"] == "2022-09-01"
    nsf = fu.nsf_row({"id": "77", "title": "T", "abstractText": text, "date": "08/09/2010", "dirAbbr": "BIO"})
    assert nsf["date"] == "2010-08-09" and nsf["journal"] == "NSF (BIO)"
    uk = fu.ukri_row({"awardListItem": {"id": "u", "projectTitle": "T", "grantRefNumber": "BB/1", "fundingOrgName": "BBSRC",
                                        "uiPath": "/p/u", "startDate": "2015-09-01T00:00:00Z"}, "projectAdditionalData": {"abstractText": text}})
    assert uk["grant_id"] == "UKRI BB/1" and pl.build_links(uk) == [("UKRI", "https://gtr.ukri.org/p/u")]
    assert fu.ukri_row({"awardListItem": {"id": "u", "projectTitle": "T", "grantRefNumber": "UKRI7860"},
                        "projectAdditionalData": {"abstractText": text}})["grant_id"] == "UKRI7860"
    assert fu.eu_row({"id": "1", "title": "T", "objective": "short"}, {}) is None
    ch = fu.snsf_row({"GrantNumber": "124361", "Title": "Topologie", "TitleEnglish": "Topology", "Abstract": "", "LaySummary_En": f"<p>{text}</p>",
                      "FundingInstrumentReporting": "Project funding", "EffectiveGrantStartDate": "2009-04-01T00:00:00Z", "AmountGrantedAllSets": "190288.00"})
    assert ch["title"] == "Topology" and ch["abstract"] == text and ch["date"] == "2009-04-01" and ch["total_cost"] == 190288
    assert "SNSF 124361" in citations.format_citation({**ch, "source": "Grants"}, "Vancouver")
    assert set(eu) == set(nsf) == set(uk) == set(ch) == set(fu.COLUMNS)


def test_nsf_windows_are_split_at_the_api_cap(monkeypatch, tmp_path):
    from datetime import date

    class R:
        def __init__(self, p):
            self.p = p

        def json(self):
            whole = self.p["dateStart"] == "01/01/2020" and self.p["dateEnd"] == "01/31/2020"
            total = 10_000 if whole else 150
            n = min(100, max(0, total - self.p["offset"]))
            tag = self.p["dateStart"]
            return {"response": {"metadata": {"totalCount": total}, "award": [{"id": f"{tag}-{self.p['offset'] + i}"} for i in range(n)]}}
    monkeypatch.setattr(sf, "request", lambda m, u, a, params: R(params))
    cache = sf.Cache(str(tmp_path / "n.sqlite"))
    assert fu.nsf_window(cache, date(2020, 1, 1), date(2020, 1, 31)) == 300
    assert len(cache.ids()) == 300


def test_ctis_rows():
    assert ctis.phase("Phase I and Phase II (Integrated)- Other") == "Phase 1/Phase 2"
    assert ctis.phase("Therapeutic confirmatory  (Phase III)") == "Phase 3"
    row = ctis.to_row({"ctNumber": "2023-509723-41-00", "conditions": "ALL", "product": "CART", "sponsor": "Hospital",
                       "trialPhase": "Phase I", "lastUpdated": "24/12/2026", "resultsFirstReceived": "No"},
                      {"title": "CAR T cells", "objective": "Safety", "status": "Ongoing, recruiting", "decision": "2024-05-07T10:42:36", "ncts": []})
    assert row["date"] == "2024-05-07" and row["last_update"] == "2026-12-24" and row["trial_status"] == "Recruiting"
    row["source"] = "ClinicalTrials"
    assert pl.build_links(row)[0] == ("EU Clinical Trials", "https://euclinicaltrials.eu/ctis-public/view/2023-509723-41-00")
    assert pl.badges(row) == ["Phase 1", "Recruiting"]


# --- results -----------------------------------------------------------------

STRUCTURE = {"source": "Structures", "structure_id": "8ABC", "pdb_ids": "8ABC; 8ABD", "emdb_ids": "EMD-9", "method": "Cryo-EM",
             "resolution": 2.31, "citation_doi": "10.1/x", "citation_pmid": "11", "doi": "", "score": 0.8,
             "title": "A neutralizing antibody prevents membrane fusion", "authors": "Doe, J.; Roe, R.", "journal": "Science", "date": "2024-04-23"}


def test_author_line():
    import ui_components as ui
    assert ui._authors_short("Oh, S.; Lee, C.-H.; Van Der Berg, A.B.; Roe, R.", keep=3) == "Oh, S., Lee, C.-H., Van Der Berg, A.B., et al."
    assert ui._authors_short("Jane Doe, Max Roe") == "Jane Doe, Max Roe."


def test_structure_links_labels_citation():
    links = dict(pl.build_links(STRUCTURE))
    assert links["8ABC"] == "https://www.rcsb.org/structure/8ABC" and links["EMD-9"] == "https://www.ebi.ac.uk/emdb/EMD-9"
    assert links["Paper"] == "https://doi.org/10.1/x"
    assert pl.build_links({**STRUCTURE, "matched_terms": ["8abd"]})[0][0] == "8ABD"
    assert pl.badges(STRUCTURE) == ["Cryo-EM", "best 2.3 Å", "2 structures"]
    assert "PDB/EMDB 8ABC, 8ABD, EMD-9" in citations.format_citation(STRUCTURE, "Vancouver")
    assert pl.badges({**STRUCTURE, "pdb_ids": "8ABC", "resolution": float("nan")}) == ["Cryo-EM"]


def test_structures_and_datasets_are_not_merged_with_papers():
    rows, seen = [], {}
    title = STRUCTURE["title"]
    for r in ({"source": "BioRxiv", "doi": "10.1101/1", "title": title, "score": 0.9}, STRUCTURE,
              {"source": "GEO", "geo_id": "GSE1", "doi": "", "title": title, "score": 0.7},
              {"source": "PubMed", "doi": "10.1/x", "pmid": "11", "title": title, "score": 0.6}):
        search_logic._add_or_merge(rows, seen, dict(r))
    assert [r["source"] for r in rows] == ["PubMed", "Structures", "GEO"]     # preprint + article merged, nothing else


def test_structure_filter(tmp_path):
    pd.DataFrame({"method": ["X-ray", "Cryo-EM; X-ray", "NMR", "Cryo-EM"], "resolution": [1.5, 3.0, None, 3.5]}).to_parquet(tmp_path / "s.parquet")
    s = search_logic.ChunkedSearcher.__new__(search_logic.ChunkedSearcher)
    s._structure_columns, s.data_folder, s.combined_data_file = {}, str(tmp_path), None
    s._rows_by_stem = lambda gids: {"s": (np.arange(len(gids)), np.asarray(gids))}
    assert s.structures_match([0, 1, 2, 3], "Cryo-EM").tolist() == [False, True, False, True]
    assert s.structures_match([3, 2, 1, 0], None, 3.0).tolist() == [False, False, True, True]
    assert s.structures_match([0, 1], "X-ray", 2).tolist() == [True, False]


def test_search_in_choice_covers_saved_databases():
    import config_loader
    import ui_components as ui
    assert ui.scope_for(["Structures"]) == "Structures" and ui.scope_for(["GEO"]) == "Datasets"
    assert ui.scope_for(["PubMed", "ClinicalTrials"]) == "Papers" == ui.scope_for([])
    assert ui.scope_for(["PubMed", "Grants"]) == "Everything"
    assert set(ui.SCOPES["Everything"]) == set(config_loader.SOURCE_NAMES)
    assert set(ui.PAPER_SOURCES) == set(config_loader.DEFAULT_SOURCES)


def test_facts_are_read_from_a_structure_question():
    from structure_query import parse
    f = parse("mouse neutralizing antibody bound to HIV envelope better than 3.5 A")
    assert f.max_resolution == 3.5 and f.preferences == (("antibody", "mouse"),) and "3.5" not in f.text
    assert parse("human mediator complex at 4 Å resolution").preferences == (("organism", "human"),)
    f = parse("e coli pilus structure high res")
    assert f.max_resolution is None and f.preferences == (("organism", "E. coli"), ("resolution", 3.0))
    assert parse("human ACE2 bound to alpaca nanobody, cryo-EM").preferences == (
        ("organism", "human"), ("antibody", "alpaca"), ("method", "Cryo-EM"))
    for plain in ("human immunodeficiency virus capsid", "kinase with 4 A loop", "adenosine A 2 a receptor", "interleukin 2 a chain",
                  "residues within 4 Å of heme"):
        assert parse(plain).preferences == () and parse(plain).max_resolution is None, plain
    assert parse("human " * 200).preferences == ()                     # a pasted abstract is not a question


def test_antibody_species_and_preferences(tmp_path):
    a = pdb("8ABC", 11, protein="Fab 77 heavy chain")
    a["proteins"] = [("Fab 77 heavy chain", "", "Mus musculus"), ("Myosin light chain", "", "Gallus gallus"), ("Fusion protein", "", "Measles virus")]
    assert su.group_row("pmid:11", [a], {})["antibody_organism"] == "Mus musculus"
    pd.DataFrame({"method": ["X-ray", "Cryo-EM", "NMR"], "resolution": [1.5, 8.0, None], "organism": ["Mus musculus; Measles virus", "Homo sapiens", ""],
                  "antibody_organism": ["Mus musculus", "", ""]}).to_parquet(tmp_path / "s.parquet")
    s = search_logic.ChunkedSearcher.__new__(search_logic.ChunkedSearcher)
    s._structure_facts, s.data_folder, s.combined_data_file = {}, str(tmp_path), None
    s._rows_by_stem = lambda gids: {"s": (np.arange(len(gids)), np.asarray(gids))}
    assert s.structures_preferred([2, 1, 0], (("antibody", "mouse"), ("resolution", 3.0))).tolist() == [0, 0, 2]
    assert s.structures_preferred([0, 1, 2], (("organism", "human"), ("method", "Cryo-EM"))).tolist() == [0, 2, 0]


def test_every_module_lists_the_same_sources_in_the_same_order():
    """The lists are zipped with the configs: a missing name would silently switch a source off."""
    import typing

    import config_loader
    import mcp_server
    import search_api
    import search_logic
    names = config_loader.SOURCE_NAMES
    assert len(names) == len(config_loader.SOURCE_KEYS)
    assert tuple(names) == tuple(mcp_server.SOURCES) == tuple(search_logic._SOURCE_NAMES)
    assert set(names) == set(typing.get_args(search_api.SourceName))


def test_record_types():
    import record_filter as rf
    assert rf.meets({"source": "Patents", "patent_id": "US-1-B2", "patent_numbers": "US-1-A1; US-1-B2"}, ["granted"])
    assert not rf.meets({"source": "Patents", "patent_id": "US-1-A1", "patent_numbers": "US-1-A1"}, ["granted"])
    geo = {"source": "GEO", "geo_id": "GSE1", "data_type": "Expression profiling by high throughput sequencing", "n_samples": 24}
    assert rf.meets(geo, ["expression-seq", "samples:20"]) and not rf.meets(geo, ["samples:25"]) and not rf.meets(geo, ["binding"])
    assert rf.meets({"journal": "UKRI (BBSRC)"}, ["ukri"]) and rf.meets({"protein_id": "CHEMBL1"}, ["antibody"])
    assert rf.meets({"protein_id": "P1", "pdb_ids": "1ABC"}, ["structure"]) and not rf.meets({"protein_id": "P1", "pdb_ids": None}, ["structure"])
    assert rf.meets({"source": "PubMed", "pmcid": "PMC1"}, ["free"]) and not rf.meets({"source": "PubMed"}, ["free"])
    assert rf.known("samples:5") and not rf.known("samples:x") and not rf.known("__import__")
    assert rf.sources(["review", "free"]) == {"PubMed", "OpenAlex"} and rf.sources(["free"]) is None and rf.sources(["samples:3"]) == {"GEO"}
    assert set(rf._WHERE) | {"free"} == set(rf.CHOICES)


def test_type_screening_keeps_order_and_reads_only_as_far_as_needed():
    class Fake:
        read = 0

        def fetch_rows(self, cands, columns=None):
            Fake.read += len(cands)
            return pd.DataFrame([{"corpus_id": c["corpus_id"], "patent_id": "US-1", "patent_numbers": "US-1-B2" if c["corpus_id"] % 2 else "US-1-A1"} for c in reversed(cands)])
    cands = [{"source": "Patents", "corpus_id": i, "score": 1 - i / 1e4} for i in range(3000)] + [{"source": "GEO", "corpus_id": 1, "score": 0}]
    got = next(search_logic._screen_by_type(cands, ("granted",), {"Patents": Fake()}, None))
    assert [c["corpus_id"] for c in got[:3]] == [1, 3, 5] and len(got) == 300 and Fake.read == 600


def test_antibody_species_is_required_when_chosen(tmp_path, monkeypatch):
    class Fake:
        data_problem = None

        def find_candidates_raw(self, *a, **k):
            return [{"corpus_id": i, "score": 0.9 - i / 100} for i in range(4)]

        def structures_preferred(self, gids, prefs):
            assert prefs == (("antibody", "mouse"),)
            return np.array([g % 2 for g in gids])

        def fetch_rows(self, cands, columns=None):
            return pd.DataFrame([{**c, "title": f"Study {c['corpus_id']}", "abstract": "x" * 90, "structure_id": str(c["corpus_id"])} for c in cands])
    monkeypatch.setattr(search_logic, "get_or_create_searcher", lambda cfg: Fake())
    i = search_logic._SOURCE_NAMES.index("Structures")
    configs = [{"source_name": "Structures", "chunk_dir": "x"} if k == i else None for k in range(len(search_logic._SOURCE_NAMES))]
    out = search_logic._run_search(np.zeros(48, np.uint8), configs, 10, None, None, True, None, "q", None, (None, None, (), (("antibody", "mouse"),)))
    assert sorted(out["title"]) == ["Study 1", "Study 3"]


def test_all_publication_types_are_kept():
    import xml.etree.ElementTree as ET
    import pubmed_download_parquet as pdp
    xml = "<A><PublicationTypeList>{}</PublicationTypeList></A>"
    many = xml.format("".join(f"<PublicationType UI='D'>{t}</PublicationType>" for t in ("Journal Article", "Review", "Retracted Publication")))
    assert pdp.publication_types(ET.fromstring(many)) == "Journal Article; Review; Retracted Publication"
    assert pdp.publication_types(ET.fromstring(xml.format(""))) is None
