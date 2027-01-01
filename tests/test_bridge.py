import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from learning import bridge
from learning.session import Session, Store


def make_store(tmp_path, game="piano", method="supervised", characters=2, gens=1):
    store = Store(tmp_path)
    s = Session.start(store, method, characters, gens, seed=1, game=game)
    while not s.finished:
        s.advance()
    return store


def test_publish_writes_a_snapshot_of_saved_runs(tmp_path):
    store = make_store(tmp_path)
    path = bridge.publish(store)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["schemaVersion"] == bridge.SCHEMA_VERSION
    assert data["source"] == "results/training.db"
    assert len(data["runs"]) == 1
    run = data["runs"][0]
    assert run["game"] == "piano" and run["method"] == "supervised"
    assert run["gameTitle"] == "피아노" and run["methodTitle"] == "지도학습"
    assert run["gen"] == 1 and run["targetGens"] == 1
    assert run["isRate"] is True and 0.0 <= run["score"] <= 1.0
    assert isinstance(run["practice"], int)


def test_2048_rows_are_marked_as_scores_not_rates(tmp_path):
    store = make_store(tmp_path, game="2048", method="random")
    data = bridge.collect(store)
    run = data["runs"][0]
    assert run["isRate"] is False
    assert run["scoreName"] == "평균 점수"


def test_missing_scores_are_exported_as_null_not_zero(tmp_path):
    store = make_store(tmp_path)
    store.db.execute("UPDATE records SET eval_problems=0, eval_exact=0")
    store.db.commit()
    run = bridge.collect(store)["runs"][0]
    assert run["score"] is None
    assert run["best"] is None


def test_publish_leaves_no_temp_files(tmp_path):
    store = make_store(tmp_path)
    bridge.publish(store)
    names = sorted(p.name for p in (tmp_path / "results").iterdir())
    assert bridge.FILE_NAME in names
    assert not [n for n in names if n.endswith(".tmp")]


@pytest.mark.parametrize("url", [
    "http://example.com", "https://127.0.0.1:3000", "http://127.0.0.1:3000/path",
    "file:///etc/passwd", "ftp://127.0.0.1", "not a url",
    "http://user@127.0.0.1:3000", "http://user:pw@127.0.0.1:3000", "http://127.0.0.1:3000/?x=1", "http://127.0.0.1:3000/#top",
])
def test_only_local_http_offis_addresses_are_accepted(url):
    with pytest.raises(ValueError):
        bridge.local_offis_url(url)


def test_blank_offis_address_means_no_connection_attempt():
    assert bridge.local_offis_url(None) is None
    assert bridge.local_offis_url("") is None
    assert bridge.local_offis_url("http://localhost:3000/") == "http://localhost:3000"


class _Status(BaseHTTPRequestHandler):
    payload = b'{"configured": true, "provider": "openai", "model": "m"}'

    def do_GET(self):
        if self.path == "/api/offis/status":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(self.payload)
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, *args):
        pass


def test_offis_status_reads_only_the_public_status_fields(tmp_path):
    store = make_store(tmp_path)
    server = HTTPServer(("127.0.0.1", 0), _Status)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_port}"
        result = bridge.offis_status(url)
    finally:
        server.shutdown()
        server.server_close()
    assert result == {"reachable": True, "configured": True, "provider": "openai", "model": "m"}


def test_offis_status_reports_unreachable_instead_of_raising():
    result = bridge.offis_status("http://127.0.0.1:1", timeout=0.5)
    assert result["reachable"] is False
    assert "error" in result
