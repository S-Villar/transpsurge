from pathlib import Path

from transpai.explorer import search_transp_archive, summarize_file_types


def test_search_transp_archive(tmp_path: Path) -> None:
    shot = 123456
    run_id = "H56"
    subdir = tmp_path / "00"
    subdir.mkdir()

    (subdir / f"{shot}{run_id}.CDF").write_text("dummy")
    (subdir / f"{shot}{run_id}.TR.DAT").write_text("dummy")

    results = search_transp_archive(shot, base_path=str(tmp_path))
    assert run_id in results
    assert "CDF" in results[run_id]["files"]
    assert "TR.DAT" in results[run_id]["files"]


def test_summarize_file_types(tmp_path: Path) -> None:
    shot = 123456
    run_id = "H56"
    subdir = tmp_path / "00"
    subdir.mkdir()

    (subdir / f"{shot}{run_id}.CDF").write_text("dummy")
    (subdir / f"{shot}{run_id}.INF").write_text("dummy")

    results = search_transp_archive(shot, base_path=str(tmp_path))
    summary = summarize_file_types(results)
    assert summary["CDF"] == 1
    assert summary["INF"] == 1
