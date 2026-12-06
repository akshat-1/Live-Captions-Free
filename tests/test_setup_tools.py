"""lcf.download (retries, resume, checksums), the pinned model manifest, and lcf-doctor. No internet:
a local HTTP server stands in for the download sites."""
from __future__ import annotations

import hashlib
import http.server
import json
import threading
from pathlib import Path

import pytest

from lcf import doctor
from lcf.cli import models as M
from lcf.download import DownloadError, download

DATA = bytes(range(256)) * 4096          # 1 MiB
SHA = hashlib.sha256(DATA).hexdigest()


class Handler(http.server.BaseHTTPRequestHandler):
    fail_first = 0                       # this many requests answer 503 first
    seen: list = []

    def log_message(self, *a):
        pass

    def do_GET(self):
        Handler.seen.append(self.headers.get("Range"))
        if Handler.fail_first > 0:
            Handler.fail_first -= 1
            self.send_error(503)
            return
        start = 0
        rng = self.headers.get("Range")
        if rng:
            start = int(rng.split("=")[1].split("-")[0])
            self.send_response(206)
        else:
            self.send_response(200)
        body = DATA[start:]
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture()
def server():
    Handler.fail_first, Handler.seen = 0, []
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}/f.bin"
    httpd.shutdown()


def test_download_verifies_size_and_checksum(server, tmp_path):
    dst = download(server, tmp_path / "f.bin", len(DATA), SHA)
    assert dst.read_bytes() == DATA and not (tmp_path / "f.bin.part").exists()


def test_download_resumes_a_partial_file(server, tmp_path):
    (tmp_path / "f.bin.part").write_bytes(DATA[:300_000])
    download(server, tmp_path / "f.bin", len(DATA), SHA)
    assert Handler.seen == ["bytes=300000-"]
    assert (tmp_path / "f.bin").read_bytes() == DATA


def test_download_retries_server_errors(server, tmp_path, monkeypatch):
    monkeypatch.setattr("lcf.download.time.sleep", lambda s: None)
    Handler.fail_first = 2
    download(server, tmp_path / "f.bin", len(DATA), SHA, retries=3)
    assert (tmp_path / "f.bin").read_bytes() == DATA


def test_a_corrupt_download_is_rejected_and_not_kept(server, tmp_path, monkeypatch):
    monkeypatch.setattr("lcf.download.time.sleep", lambda s: None)
    with pytest.raises(DownloadError, match="checksum"):
        download(server, tmp_path / "f.bin", len(DATA), "0" * 64, retries=2)
    assert list(tmp_path.iterdir()) == []


def test_manifest_pins_every_model_file():
    m = M.manifest()
    assert {"nemotron-160ms-int8", "nemotron-160ms-fp32", "sortformer", "silero", "speaker-emb"} <= set(m)
    for files in m.values():
        for f in files:
            assert f["size"] > 0 and len(f["sha256"]) == 64
            assert "/resolve/main/" not in f["url"]          # a fixed revision, not a moving branch


def test_verify_finds_missing_wrong_size_and_corrupt_files(tmp_path, monkeypatch):
    blob = b"x" * 10
    fake = {"demo": [{"url": "u", "path": "a.bin", "size": 10, "sha256": hashlib.sha256(blob).hexdigest()},
                     {"url": "u", "path": "b.bin", "size": 3, "sha256": "0" * 64}]}
    monkeypatch.setattr(M, "manifest", lambda: fake)
    (tmp_path / "demo").mkdir()
    (tmp_path / "demo" / "a.bin").write_bytes(blob)
    assert M.verify(tmp_path) == ["demo/b.bin: missing"]
    (tmp_path / "demo" / "b.bin").write_bytes(b"xy")
    assert M.verify(tmp_path) == ["demo/b.bin: wrong size"]
    (tmp_path / "demo" / "b.bin").write_bytes(b"xyz")
    assert M.verify(tmp_path) == ["demo/b.bin: checksum mismatch"]
    assert M.verify(tmp_path, full=False) == []


def test_doctor_preflight_runs_and_reports_json(capsys):
    rc = doctor.main(["--stage", "preflight", "--no-network", "--json"])
    out = json.loads(capsys.readouterr().out)
    names = {c["check"] for c in out["checks"]}
    assert {"Operating system", "Python", "Processor", "Memory", "GPU", "Disk space"} <= names
    assert all(c["status"] in ("ok", "warn", "fail", "info") for c in out["checks"])
    assert rc == (1 if any(c["status"] == "fail" for c in out["checks"]) else 0)


def test_doctor_preflight_needs_only_the_standard_library():
    import ast
    import sys
    src = Path(doctor.__file__).read_text()
    top = [n for n in ast.parse(src).body if isinstance(n, (ast.Import, ast.ImportFrom))]
    mods = {(a.name if isinstance(n, ast.Import) else n.module).split(".")[0] for n in top for a in n.names}
    assert mods <= set(sys.stdlib_module_names) | {"__future__"}, mods


@pytest.mark.parametrize("minor", [11, 12, 13, 14])
def test_doctor_accepts_python_3_11_to_3_14(monkeypatch, minor):
    r = doctor.Report()
    monkeypatch.setattr(doctor.sys, "version_info", (3, minor, 1, "final", 0))
    doctor.check_python(r)
    assert r.items[0]["status"] == "ok"


@pytest.mark.parametrize("minor, why", [(10, "3.11 to 3.14"), (15, "newer than the app supports")])
def test_doctor_fails_on_an_unsupported_python(monkeypatch, minor, why):
    r = doctor.Report()
    monkeypatch.setattr(doctor.sys, "version_info", (3, minor, 0, "final", 0))
    doctor.check_python(r)
    assert r.items[0]["status"] == "fail" and r.failed
    assert why in r.items[0]["fix"]


def test_disk_check_measures_the_folder_the_environment_goes_to(monkeypatch, tmp_path):
    monkeypatch.setenv("LCF_VENV", str(tmp_path / "env"))
    monkeypatch.setenv("LCF_MODELS_DIR", str(tmp_path / "models"))
    r = doctor.Report()
    doctor.check_disk(r, gpu=False, need_env=True)
    assert len(r.items) == 1 and str(tmp_path) in r.items[0]["detail"]
