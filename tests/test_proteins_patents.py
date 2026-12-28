"""Proteins (UniProt, ChEMBL antibodies) and patents (SureChEMBL, Europe PMC)."""
import datetime
import os
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "update_database"))
import paper_links  # noqa: E402
import patents_update as pat  # noqa: E402
import proteins_update as prot  # noqa: E402

ENTRY = """ID   FUS_MEASE               Reviewed;         550 AA.
AC   P69353; P08300;
DT   21-JUL-1986, integrated into UniProtKB/Swiss-Prot.
DE   RecName: Full=Fusion glycoprotein F0 {ECO:0000255};
DE   Contains:
DE     RecName: Full=Fusion glycoprotein F2;
GN   Name=F {ECO:1};
OS   Measles virus (strain Edmonston) (MeV).
RX   PubMed=123; DOI=10.1/x;
CC   -!- FUNCTION: Fuses viral and cell membranes (PubMed:123, PubMed:456). Acts at
CC       neutral pH. {ECO:0000250}.
CC   -!- CATALYTIC ACTIVITY:
CC       Reaction=A + B = C; Xref=Rhea:RHEA:1;
CC   -!- SUBUNIT: Homotrimer.
CC   ---------------------------------------------------------------------------
CC   Copyrighted by the UniProt Consortium
DR   PDB; 8UT2; EM; 2.70 A; A=1-550.""".split("\n")


def test_uniprot_entry():
    e = prot.parse_entry(ENTRY)
    assert (e["acc"], e["name"], e["gene"], e["organism"], e["date"]) == (
        "P69353", "Fusion glycoprotein F0", "F", "Measles virus (MeV)", "1986-07-21")
    assert e["pdb"] == ["8UT2"] and e["pmids"] == ["123"]
    assert e["topics"] == {"FUNCTION": "Fuses viral and cell membranes. Acts at neutral pH.",
                           "CATALYTIC ACTIVITY": "A + B = C.", "SUBUNIT": "Homotrimer."}


def entry(acc, organism, function="Makes ATP.", pdb=(), gene="atpB"):
    return {"acc": acc, "name": "ATP synthase", "gene": gene, "organism": organism, "date": "2000-01-01",
            "pdb": list(pdb), "pmids": [], "infection": "", "topics": {"FUNCTION": function} if function else {}}


def test_one_row_per_protein_shown_by_its_best_studied_member():
    rows = prot.protein_rows([
        entry("A1", "Bacillus subtilis"), entry("A2", "Escherichia coli", pdb=["1ABC"]),
        entry("A3", "Escherichia coli", "Makes ATP, slightly different text."),       # another strain
        entry("A4", "Homo sapiens (Human)", "Something else."),
        entry("A5", "Homo sapiens (Human)", "Something else.", gene="ATP2"),          # same text: same row
        entry("A6", "Virus x", ""), entry("A7", "Virus x", "")])                      # nothing known: left out
    assert sorted(rows["accessions"]) == ["A2; A3; A1", "A5; A4"]
    top = rows[rows["protein_id"] == "A2"].iloc[0]
    assert top["title"] == "ATP synthase (atpB), Escherichia coli" and top["pdb_ids"] == "1ABC"
    assert "described in 1 other organism: Bacillus subtilis." in top["abstract"]


def test_antibody_row():
    mol = {"molecule_chembl_id": "CHEMBL1", "pref_name": "TEZEPELUMAB", "molecule_type": "Antibody", "max_phase": "4.0",
           "first_approval": 2021, "molecule_synonyms": [{"molecule_synonym": "AMG-157"}]}
    row = prot.antibody_row(mol, [{"target_chembl_id": "T1", "mechanism_of_action": "TSLP inhibitor"}],
                            [{"efo_term": "asthma", "max_phase_for_ind": "4.0"}, {"efo_term": "urticaria", "max_phase_for_ind": "2.0"}],
                            {"T1": "Thymic stromal lymphopoietin"})
    assert row["title"] == "Tezepelumab, therapeutic antibody against Thymic stromal lymphopoietin"
    for part in ("approved medicine since 2021", "Approved for: asthma.", "Tested in trials for: urticaria.", "AMG-157"):
        assert part in row["abstract"]
    links = paper_links.build_links({**row, "source": "Proteins"})
    assert links == [("ChEMBL", "https://www.ebi.ac.uk/chembl/explore/compound/CHEMBL1")]


def publication(i, number, title="STABILIZED RSV F PROTEINS", cpc=("C07K14/135",), family=9, day=1, owner=("NIH (US)", "NIH")):
    return {"id": i, "patent_number": number, "country": number[:2], "publication_date": datetime.date(2015, 1, day),
            "family_id": family, "cpc": list(cpc), "ipcr": [], "ipc": [], "assignee": list(owner), "title": title}


def test_patent_filter_keeps_biomedical_publications_of_the_three_offices(tmp_path):
    rows = [publication(1, "US-1-A1"), publication(2, "US-2-A1", cpc=["A61K8/02"]), publication(3, "CN-3-A"),
            publication(4, "EP-4-B1", cpc=["H01L21/00", "C12N 15/09"]), publication(5, "WO-5-A1", cpc=[])]
    pq.write_table(pa.Table.from_pylist(rows, pa.schema(
        [("id", pa.int64()), ("patent_number", pa.large_string()), ("country", pa.large_string()),
         ("publication_date", pa.date32()), ("family_id", pa.int64()),
         *[(c, pa.list_(pa.string())) for c in ("cpc", "ipcr", "ipc", "assignee")], ("title", pa.string())])),
        tmp_path / "p.parquet")
    assert pat.publications(str(tmp_path / "p.parquet"))["patent_number"].tolist() == ["US-1-A1", "EP-4-B1"]


def test_one_row_per_invention():
    family = [publication(2, "US-20150001-A1", day=9), publication(1, "WO-2015001-A1", day=2), publication(3, "US-900-B2", day=20)]
    row = pat.row_of(family, {"WO2015001": "The invention relates to RSV F."}, {1: ["rsv f"], 2: ["pneumonia"]})
    assert (row["patent_id"], row["date"], row["authors"]) == ("US-900-B2", "2015-01-02", "NIH")
    assert row["title"] == "Stabilized RSV F proteins"
    assert row["abstract"] == ("The invention relates to RSV F. Field: proteins and peptides from animals, humans or microbes. "
                               "Genes and proteins: rsv f. Diseases: pneumonia.")
    assert paper_links.badges({**row, "source": "Patents"}) == ["Granted", "3 filings"]
    assert paper_links.build_links({**row, "source": "Patents"})[0] == (
        "Google Patents", "https://patents.google.com/patent/US900B2/en")
    assert pat.row_of([publication(1, "EP-1-A1", title="抗体")], {}, None) is None


def test_topics_come_from_claims_and_skip_common_names(tmp_path, monkeypatch):
    monkeypatch.setattr(pat, "COMMON_TOPIC", 0.5)
    ids = np.arange(200)
    loc = [(i, 1, 2, 5) for i in ids] + [(3, 2, 2, 7), (3, 3, 1, 9), (3, 4, 3, 1), (999, 2, 2, 1)]
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(loc, columns=["patent_id", "entity_id", "field_id", "frequency"])), tmp_path / "l")
    pq.write_table(pa.Table.from_pandas(pd.DataFrame({"id": [1, 2, 3, 4], "type_id": [1, 1, 2, 2],
                   "corrected_text": ["PROTEIN", "TNF", "SEPSIS", "ASTHMA"]})), tmp_path / "e")
    got = pat.entities(str(tmp_path / "l"), str(tmp_path / "e"), ids)
    assert dict(got) == {3: {1: ["tnf"], 2: ["asthma"]}}          # not the common one, not the description's


@pytest.mark.parametrize("raw, shown", [("ANTI-CD40 ANTIBODIES AND USES THEREOF", "ANTI-CD40 antibodies and uses thereof"),
                                        ("PI-3 kinase inhibitor prodrugs", "PI-3 kinase inhibitor prodrugs")])
def test_capital_titles(raw, shown):
    assert pat.sentence_case(raw) == shown


def test_role_in_infection_is_a_row_of_its_own():
    lines = ["ID   X", "AC   Q1;", "DE   RecName: Full=X;", "OS   Homo sapiens (Human).", "CC   -!- FUNCTION: Controls the renin-",
             "CC       angiotensin system. " + "Regulates T cells. " * 100,
             "CC   -!- FUNCTION: (Microbial infection) Acts as a receptor for measles",
             "CC       virus. {ECO:0000269|PubMed:1}.", "CC   -!- FUNCTION: [Isoform 2]: Does nothing."]
    rows = prot.protein_rows([prot.parse_entry(lines)])
    assert rows["row_id"].tolist() == ["Q1", "Q1#infection"] and set(rows["protein_id"]) == {"Q1"}
    assert rows["abstract"][0].startswith("Controls the renin-angiotensin system.")
    assert rows["abstract"][1] == "Role in infection: Acts as a receptor for measles virus."


def test_named_gene_comes_first():
    import search_logic as sl
    assert sl._genes_named("SLAMF1") == {"slamf1"} and sl._genes_named("egfr") == {"egfr"}
    assert sl._genes_named("human receptor for IL-6 and EGFR") == {"il6", "egfr"}
    df = pd.DataFrame({"source": ["Proteins"] * 3 + ["PubMed"], "gene": ["SH2D1A", "Slamf1", "SLAMF1", None],
                       "organism": ["Homo sapiens (Human)", "Mus musculus", "Homo sapiens (Human)", None], "score": [1.0] * 4})
    got = sl._boost_named_genes(df, {"slamf1"})["score"].round(2).tolist()
    assert got == [1.0, 1.06, 1.08, 1.0]


def test_download_in_pieces_continues_and_checks(tmp_path, monkeypatch):
    import requests
    import source_files as sf
    data, asked, state = bytes(range(256)) * 10, [], {"heads": 0, "broken": True}

    class Answer:
        status_code, headers = 206, {"Last-Modified": "x", "Content-Length": str(len(data))}
        content = b""

        def raise_for_status(self):
            pass

    def head(url, **kw):
        state["heads"] += 1
        if state["heads"] == 1:
            raise requests.ConnectTimeout("busy")
        return Answer()

    def get(url, headers, **kw):
        a, b = map(int, headers["Range"][6:].split("-"))
        if a == 2000 and state["broken"]:
            raise requests.ConnectionError("cut")
        asked.append(a)
        answer = Answer()
        answer.content = data[a:b + 1]
        return answer

    monkeypatch.setattr(sf.requests, "head", head)
    monkeypatch.setattr(sf.requests, "get", get)
    monkeypatch.setattr(sf.time, "sleep", lambda s: None)
    path = str(tmp_path / "d" / "f")
    with pytest.raises(RuntimeError):
        sf.download("u", path, "ua", piece=1000)
    assert not os.path.exists(path)
    state["broken"] = False
    sf.download("u", path, "ua", piece=1000)
    with open(path, "rb") as f:
        assert f.read() == data
    assert sorted(asked) == [0, 1000, 2000]            # nothing fetched twice
    sf.download("u", path, "ua", piece=1000)
    assert len(asked) == 3


def test_page_offers_only_what_the_backend_holds():
    import ui_components as ui
    stats = {"sources": {"PubMed": {}, "BioRxiv": {}, "Proteins": {}}}
    scopes = ui.available_scopes(stats)
    assert list(scopes) == ["Papers", "Proteins", "Everything"]
    assert scopes["Everything"] == ["PubMed", "BioRxiv", "Proteins"]
    assert ui._kinds(stats) == "papers, preprints and proteins"
    assert ui._kinds({"sources": {"Proteins": {}}}) == "proteins"
    assert ui.available_scopes({}) == ui.SCOPES


def test_publications_are_grouped_into_inventions():
    pubs = pd.DataFrame([publication(1, "US-1-A1", family=5), publication(2, "EP-2-A1", family=7),
                         publication(3, "US-1-B2", family=5), publication(4, "WO-4-A1", title="抗体", family=8)])
    got = pat.inventions(pubs)
    assert [([p["id"] for p in f], m["patent_number"]) for f, m in got] == [([1, 3], "US-1-B2"), ([2], "EP-2-A1")]


def test_owner_names():
    assert pat.owner(["THE REGENTS OF THE UNIVERSITY OF CALIFORNIA (US)", "UNIV CALIFORNIA (US)"]) == [
        "The Regents of the University of California"]
    assert pat.owner(["Synaffix B.V.", "SYNAFFIX BV (NL)", "GENENTECH INC"]) == ["Synaffix B.V.", "Genentech Inc"]
    assert pat.owner(["RELÓGIO, Angela", "ANGELA RELÓGIO"]) == ["Relógio, Angela"]


def test_common_abbreviations_are_spelled_as_usual():
    assert pat.spelled("Crispr editing and MRNA delivery to b-cells with aav") == "CRISPR editing and mRNA delivery to B-cells with AAV"
    assert pat.spelled("Dnase treatment") == "Dnase treatment"
