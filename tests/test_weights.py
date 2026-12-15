"""Check the published catalog and the downloader without requiring network access."""

import hashlib
import io
import re
import zipfile
from collections import Counter
from dataclasses import replace

import pytest

from single_probe import weights


def digest(data):
    return hashlib.sha256(data).hexdigest()


def test_catalog_matches_archived_experiments():
    rows = weights.catalog()
    assets = weights.assets()
    assert len(rows) == len({r.filename for r in rows}) == 910
    assert len({r.experiment for r in rows}) == 158
    assert len({r.sha256 for r in rows}) == len(rows)
    assert {r.asset for r in rows} == set(assets)
    assert sum(a.endswith(".zip") for a in assets) == 17
    assert sum(a.endswith(".pt") for a in assets) == 3
    assert Counter(r.target for r in rows) == {"cst": 803, "p1": 6, "q1": 6, "q2": 15, "four": 80}
    for r in rows:
        assert re.fullmatch(r"[a-z][a-z0-9_]*_[0-9]+\.pt", r.filename)
        assert re.fullmatch(r"[a-z0-9_.-]+", r.asset)
        assert re.fullmatch(r"[0-9a-f]{64}", r.sha256)
        assert re.fullmatch(r"[0-9a-f]{64}", assets[r.asset]["sha256"])
        assert assets[r.asset]["bytes"] > 0
        if r.asset.endswith(".pt"):
            assert r.asset == r.filename
            assert assets[r.asset]["sha256"] == r.sha256
    assert [r.seed for r in weights.select("linear_geo", all_seeds=True)] == [41, 42, 43]
    assert weights.select("affine")[0].seed == 0
    assert weights.select("n2900_lin_cycle")[0].seed == 44
    assert [r.seed for r in weights.select("odd", [48, 43, 48])] == [48, 43]


def test_selection_errors():
    with pytest.raises(ValueError, match="Unknown experiment"):
        weights.select("../unknown")
    with pytest.raises(ValueError, match="Available seeds"):
        weights.select("linear_geo", [41, 99])
    with pytest.raises(ValueError, match="Choose"):
        weights.select("linear_geo", [41], all_seeds=True)


def mock_catalog(monkeypatch, data, rows):
    name = rows[0].asset
    record = {"bytes": len(data), "sha256": digest(data)}
    monkeypatch.setattr(weights, "assets", lambda: {name: record})
    monkeypatch.setattr(weights, "catalog", lambda: rows)


@pytest.mark.parametrize("hardlinks", [True, False])
def test_direct_and_cached_files(monkeypatch, tmp_path, hardlinks):
    def unsupported(*args):
        raise OSError("Hard links unavailable")

    if not hardlinks:
        monkeypatch.setattr(weights.os, "link", unsupported)
    data = b"first fit"
    row = weights.Checkpoint(
        "linear_geo", 41, "linear_geo", "cst", "linear_geo_41.pt", digest(data)
    )
    mock_catalog(monkeypatch, data, [row])
    requests = []

    def download(url, timeout):
        requests.append(url)
        return io.BytesIO(data)

    monkeypatch.setattr(weights.urllib.request, "urlopen", download)
    path = tmp_path / row.filename
    assert weights.fetch(out=tmp_path) == [path]
    assert path.read_bytes() == data
    assert weights.fetch(out=tmp_path) == [path]
    path.write_bytes(b"local fit")
    with pytest.raises(FileExistsError, match="Refusing"):
        weights.fetch(out=tmp_path)
    assert path.read_bytes() == b"local fit"
    assert requests == [weights.BASE_URL + row.asset]


def test_verified_subset_from_local_archive(monkeypatch, tmp_path):
    name = "weights-patches.zip"
    first = weights.Checkpoint("q2_matrix", 41, "matrix", "q2", name, digest(b"first"))
    second = replace(first, seed=42, sha256=digest(b"second"))
    third = replace(first, seed=43, sha256=digest(b"third"))
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        archive.writestr(first.filename, b"first")
        archive.writestr(second.filename, b"second")
        archive.writestr(third.filename, b"third")
        archive.writestr("../unrelated.txt", b"ignore")
    payload = data.getvalue()
    mock_catalog(monkeypatch, payload, [first, second, third])
    out = tmp_path / "out"
    (tmp_path / name).write_bytes(payload)
    result = weights.fetch("q2_matrix", [42, 41], source=tmp_path, out=out)
    assert [p.read_bytes() for p in result] == [b"second", b"first"]
    assert not (out / third.filename).exists()
    assert not (tmp_path / "unrelated.txt").exists()
    mock_catalog(monkeypatch, payload, [replace(third, sha256=digest(b"different"))])
    with pytest.raises(ValueError, match="Checkpoint failed"):
        weights.fetch("q2_matrix", [43], source=tmp_path, out=out)
    assert not (out / third.filename).exists()
    (tmp_path / name).write_bytes(payload + b"unexpected")
    with pytest.raises(ValueError, match="Release asset failed"):
        weights.fetch("q2_matrix", [43], source=tmp_path, out=out)
    assert not (out / third.filename).exists()
