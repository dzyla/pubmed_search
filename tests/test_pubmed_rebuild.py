"""Preparing and switching to a new yearly PubMed release (pubmed_rebuild.py, remap_pubmed.py, alerts)."""
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

REPO = os.path.join(os.path.dirname(__file__), "..")
sys.path[:0] = [os.path.join(REPO, "update_database"), os.path.join(REPO, "map")]
import mss_env  # noqa: E402
import pubmed_rebuild as pr  # noqa: E402

README = "The complete baseline consists of files pubmed27n0001.xml through pubmed27n0003.xml."


def names(*numbers):
    return [f"pubmed27n{i:04d}.xml.gz" for i in numbers]


def test_release_setting_names_the_folders(monkeypatch):
    monkeypatch.setenv("MSS_PUBMED_RELEASE", "27")
    assert mss_env.pubmed_dir("update_embed") == "pubmed27_update_embed"


def test_waits_until_the_baseline_is_complete():
    assert pr.baseline_problem(names(1, 2, 3), README, "27") == ""
    assert "not offer" in pr.baseline_problem([], README, "27")
    assert "gaps" in pr.baseline_problem(names(1, 3), README, "27")
    assert "announces 3" in pr.baseline_problem(names(1, 2), README, "27")
    assert "README" in pr.baseline_problem(names(1, 2, 3), README.replace("27n", "26n"), "27")


PUBMED_XML = """<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID Version="1">7</PMID><Article>
<ArticleTitle>CD4<sup>+</sup> cells and CO<sub>2</sub></ArticleTitle><Abstract>
<AbstractText Label="UNLABELLED">TNF-α rose (p &lt;0.05) at 10<sup>-3</sup>\u2009M in age &gt;65.</AbstractText>
<AbstractText Label="RESULTS">Done.</AbstractText></Abstract>
<AuthorList><Author><LastName>Monzón</LastName><ForeName>Ana</ForeName></Author></AuthorList>
</Article></MedlineCitation></PubmedArticle></PubmedArticleSet>"""


@pytest.mark.parametrize("year, title, abstract, author", [
    ("27", "CD4+ cells and CO2", "TNF-α rose (p <0.05) at 10⁻³ M in age >65.\nRESULTS: Done.", "Ana Monzón"),
    ("26", "CD4 + cells and CO 2", "UNLABELLED: TNF- rose (p 65.\nRESULTS: Done.", "Ana Monzn")])
def test_text_is_read_completely_from_2027_only(tmp_path, monkeypatch, year, title, abstract, author):
    import importlib

    import pubmed_download_parquet as pdp
    monkeypatch.setenv("MSS_PUBMED_RELEASE", year)
    importlib.reload(pdp)
    (tmp_path / "a.xml").write_text(PUBMED_XML, encoding="utf8")
    row = pdp.efficient_process_xml_file(str(tmp_path / "a.xml")).iloc[0]
    assert (row.title, row.abstract, row.authors) == (title, abstract, author)


def release(root, year, files):
    """files: {number: pmids}; codes and vectors carry the PMID so rows can be told apart."""
    d = pr.folders(str(root), year)
    for p in d.values():
        os.makedirs(p, exist_ok=True)
    for n, pmids in files.items():
        stem = f"pubmed{year}n{n:04d}"
        pd.DataFrame({"pmid": [str(p) for p in pmids], "doi": "", "title": "t", "abstract": "a"}).to_parquet(
            os.path.join(d["df"], stem + ".parquet"))
        np.save(os.path.join(d["embed"], stem + ".npy"),
                np.stack([np.random.default_rng(p).integers(0, 256, 48, dtype=np.uint8) for p in pmids]))
        np.save(os.path.join(d["int8"], stem + ".npy"), np.zeros((len(pmids), 384), np.int8))
    return d


@pytest.fixture
def built(tmp_path, monkeypatch):
    """A live 2026 release and a finished 2027 build in which paper 3 is gone and 4 moved."""
    live, work = tmp_path / "live", tmp_path / "work"
    monkeypatch.setenv("MSS_DATA_ROOT", str(live))
    monkeypatch.setenv("MSS_PUBMED_RELEASE", "26")
    release(live, "26", {1: [1, 2, 3], 2: [4, 5]})
    dirs = release(work, "27", {1: [4, 1], 2: [2, 5]})
    subprocess.run([sys.executable, os.path.join(REPO, "update_database", "build_aux_indexes.py"), "--sources",
                    "PubMed", "--base", str(work), "--workers", "1"], check=True, capture_output=True,
                   env=dict(os.environ, MSS_PUBMED_RELEASE="27"))
    return live, work, dirs


FILES = [("baseline/", n) for n in names(1, 2)]


def test_copy_needs_a_verified_build_and_leaves_live_files_alone(built, monkeypatch):
    live, work, dirs = built
    with pytest.raises(SystemExit, match="not verified"):
        pr.copy(str(work), dirs, "27", str(live))
    with pytest.raises(SystemExit):                       # 4 of 5 live papers found: too few
        pr.verify(str(work), dirs, FILES, "27", False)
    monkeypatch.setattr(pr, "MIN_PMIDS_FOUND", 0.75)
    pr.verify(str(work), dirs, FILES, "27", False)
    before = sorted(os.listdir(live / "pubmed26_update_embed"))
    pr.copy(str(work), dirs, "27", str(live))
    assert sorted(os.listdir(live / "pubmed26_update_embed")) == before
    assert not (live / "aux_index").exists()              # moves only during the switch
    queue = json.loads((live / "pubmed27_update_coordination" / "task_queue.json").read_text())
    assert queue["pending"] == [] and all(os.path.exists(p) for p in queue["completed"])
    with pytest.raises(SystemExit, match="in use"):
        pr.copy(str(work), dirs, "26", str(live))


def test_verify_finds_a_damaged_file(built, monkeypatch, capsys):
    _, work, dirs = built
    monkeypatch.setattr(pr, "MIN_PMIDS_FOUND", 0.5)
    np.save(os.path.join(dirs["int8"], "pubmed27n0002.npy"), np.zeros((1, 384), np.int8))
    with pytest.raises(SystemExit):
        pr.verify(str(work), dirs, FILES, "27", False)
    assert "pubmed27n0002: parquet 2, codes 2, int8 1" in capsys.readouterr().out


def test_map_follows_the_papers(built, tmp_path):
    from aux_index import AuxIndex
    from remap_pubmed import remap
    live, work, dirs = built
    m = tmp_path / "map"
    os.makedirs(m / "tiles")
    np.save(m / "ref_codes.npy", np.zeros((4, 48), np.uint8))
    np.save(m / "ref_xy.npy", np.arange(8, dtype=np.float32).reshape(4, 2))
    np.save(m / "ref_file.npy", np.array([0, 1, 1, 2], np.int32))          # arXiv; papers 1 and 3; paper 4
    np.save(m / "ref_row.npy", np.array([7, 0, 2, 0], np.int32))
    (m / "stems.json").write_text(json.dumps([["arXiv", "a"], ["PubMed", "pubmed26n0001"], ["PubMed", "pubmed26n0002"]]))
    (m / "labels.json").write_text("{}")
    (m / "meta.json").write_text(json.dumps({"world": 1}))
    index = AuxIndex(str(work / "aux_index"), "PubMed")
    assert index.refresh()
    out = tmp_path / "new"
    assert remap(str(m), str(live / "pubmed26_parquet_files"), dirs["embed"], index, str(out)) == (3, 2)
    stems = json.loads((out / "stems.json").read_text())
    got = [(stems[f][1], int(r)) for f, r in zip(np.load(out / "ref_file.npy"), np.load(out / "ref_row.npy"))]
    assert got == [("a", 7), ("pubmed27n0001", 1), ("pubmed27n0001", 0)]
    assert np.load(out / "ref_xy.npy").tolist() == [[0, 1], [2, 3], [6, 7]]
    assert (np.load(out / "ref_codes.npy")[2] == np.load(os.path.join(dirs["embed"], "pubmed27n0001.npy"))[0]).all()
    assert (out / "tiles").is_dir() and (out / "zzz_complete.json").exists()
