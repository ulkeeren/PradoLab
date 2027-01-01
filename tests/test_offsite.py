"""scripts/offsite.py against a small B2 of our own on this computer."""
import base64
import hashlib
import importlib.util
import json
import os
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

spec = importlib.util.spec_from_file_location("offsite", os.path.join(os.path.dirname(__file__), "..", "scripts", "offsite.py"))
offsite = importlib.util.module_from_spec(spec)
spec.loader.exec_module(offsite)


class B2(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def answer(self, body, code=200):
        body = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        s, url = self.server, urllib.parse.urlparse(self.path)
        q, me = dict(urllib.parse.parse_qsl(url.query)), f"http://127.0.0.1:{self.server.server_port}"
        call = url.path.rsplit("/", 1)[1]
        if call == "b2_authorize_account":
            if self.headers["Authorization"] != "Basic " + base64.b64encode(b"id:secret").decode():
                return self.answer({"code": "bad_auth_token", "message": "no"}, 401)
            return self.answer({"accountId": "a", "authorizationToken": "T", "apiInfo": {"storageApi": {
                "apiUrl": me, "s3ApiUrl": me, "allowed": {"buckets": s.buckets}}}})
        if "b2api" not in url.path:  # the S3 address
            host = self.headers["Host"]
            assert self.headers["Authorization"].startswith(f"AWS4-HMAC-SHA256 Credential=id/{self.headers['x-amz-date'][:8]}/{host.split('.')[1]}/s3/")
            if s.drop:  # the line goes, with nothing sent or in the middle of it
                if s.drop.pop() == "middle":
                    self.send_response(200)
                    self.send_header("Content-Length", "1000000")
                    self.end_headers()
                    self.wfile.write(b"half")
                self.close_connection = True
                return None
            return self.answer(s.files[urllib.parse.unquote(url.path).removeprefix("/n/")][0])
        assert self.headers["Authorization"] == "T"
        if call == "b2_get_upload_url":
            s.addresses += 1
            return self.answer({"uploadUrl": f"{me}/up/{s.addresses}", "authorizationToken": f"U{s.addresses}"})
        names = [n for n in sorted(s.files) if n >= q.get("startFileName", "")]  # two a page
        self.answer({"files": [{"fileName": n, "fileId": n, "contentLength": len(s.files[n][0]), "contentSha1": hashlib.sha1(s.files[n][0]).hexdigest(),
                                "fileInfo": {"src_last_modified_millis": s.files[n][1]}} for n in names[:2]], "nextFileName": names[2] if names[2:] else None})

    def do_POST(self):
        s, data = self.server, self.rfile.read(int(self.headers["Content-Length"]))
        if self.path.endswith("b2_list_buckets"):
            return self.answer({"buckets": [{"bucketType": s.kind, "lifecycleRules": s.rules}]})
        assert self.headers["Authorization"] == "U" + self.path.rsplit("/", 1)[1]
        if s.trouble:
            code = s.trouble.pop(0)
            return self.answer({"code": "trouble", "message": "said so"}, code)
        assert hashlib.sha1(data).hexdigest() == self.headers["X-Bz-Content-Sha1"]
        s.files[urllib.parse.unquote(self.headers["X-Bz-File-Name"])] = data, self.headers["X-Bz-Info-src_last_modified_millis"]
        self.answer({})


@pytest.fixture
def world(tmp_path):
    server = ThreadingHTTPServer(("127.0.0.1", 0), B2)
    server.files, server.trouble, server.drop, server.addresses, server.kind = {}, [], [], 0, "allPrivate"
    server.buckets, server.rules = [{"id": "b", "name": "n"}], [{"fileNamePrefix": "", "daysFromHidingToDeleting": 7}]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    copy, key = tmp_path / "copy", tmp_path / "key.json"
    (copy / "book" / "sym=币安").mkdir(parents=True)
    (copy / "book" / "sym=币安" / "a b.parquet").write_bytes(b"book" * 1000)
    (copy / "fills.jsonl").write_text("1\n")
    (copy / "news.db").write_bytes(b"db 1")
    (copy / "half.part").write_bytes(b"x")
    (copy / "offsite.log").write_text("mine")
    key.write_text('\ufeff{"keyID": "id", "applicationKey": "secret "}', encoding="utf-8")  # as Notepad may save it
    yield server, copy, lambda **k: offsite.Bucket(key, f"http://127.0.0.1:{server.server_port}", waits=(0, 0), **k)
    server.shutdown()
    server.server_close()


def test_sends_once_then_what_changed_and_brings_it_back(world, tmp_path):
    server, copy, bucket = world
    assert offsite.run(copy, bucket()) == (0, "3 files sent (0 MB), 0 already there")
    assert sorted(server.files) == ["book/sym=币安/a b.parquet", "fills.jsonl", "news.db"]
    assert offsite.run(copy, bucket())[1].startswith("0 files sent")
    t = os.path.getmtime(copy / "news.db")
    (copy / "news.db").write_bytes(b"db 2")  # same size, same time
    os.utime(copy / "news.db", (t, t))
    (copy / "fills.jsonl").write_text("1\n2\n")
    code, text = offsite.check(copy, bucket())
    assert code == 1 and "1 equal" in text and "2 different" in text and "3 read back" in text
    assert offsite.run(copy, bucket())[1].startswith("2 files sent")
    assert offsite.check(copy, bucket())[0] == 0
    (tmp_path / "new").mkdir()
    server.drop = ["start", "middle"]
    assert offsite.restore(tmp_path / "new", bucket()) == (0, "3 files restored") and not server.drop
    for name, path in offsite.local(copy).items():
        back = tmp_path / "new" / name
        assert back.read_bytes() == open(path, "rb").read() and abs(os.path.getmtime(back) - os.path.getmtime(path)) < 0.01
    with pytest.raises(offsite.Refused, match="not empty"):
        offsite.restore(tmp_path / "new", bucket())


def test_tries_again_with_a_new_address_and_stops_when_that_cannot_help(world):
    server, copy, bucket = world
    server.trouble = [503, 401]
    assert offsite.run(copy, bucket())[0] == 0 and server.addresses == 3 and len(server.files) == 3
    (copy / "fills.jsonl").write_text("1\n2\n")
    server.trouble = [503] * 3
    code, text = offsite.run(copy, bucket())
    assert code == 1 and "1 FAILED, the first: fills.jsonl: 503 trouble" in text
    server.trouble = [403]
    code, text = offsite.run(copy, bucket())
    assert code == 1 and "STOPPED at fills.jsonl: 403" in text and server.trouble == []


def test_refuses_a_public_bucket_a_wide_key_and_an_empty_key_file(world, tmp_path):
    server, copy, bucket = world
    server.rules = []
    assert "KEEPS EVERY OLD VERSION" in offsite.run(copy, bucket())[1]
    server.kind = "allPublic"
    with pytest.raises(offsite.Refused, match="public"):
        bucket()
    for server.buckets in ([], None, [{"id": "b"}, {"id": "c"}]):
        with pytest.raises(offsite.Refused, match="one bucket"):
            bucket()
    (tmp_path / "empty.json").write_text('{"keyID": "", "applicationKey": ""}')
    with pytest.raises(offsite.Refused, match="not filled in"):
        offsite.Bucket(tmp_path / "empty.json")


def test_restore_stays_in_its_folder(world, tmp_path):
    server, _, bucket = world
    server.files["../out.txt"] = b"x", "1"
    (tmp_path / "new").mkdir()
    with pytest.raises(offsite.Refused, match="outside"):
        offsite.restore(tmp_path / "new", bucket())
    assert not (tmp_path / "out.txt").exists()


def test_sends_slowly(world, tmp_path):
    _, copy, bucket = world
    with open(copy / "book" / "sym=币安" / "a b.parquet", "rb") as f:
        slow, start = offsite.Slowly(f, 20000), offsite.time.monotonic()
        while slow.read(500):
            pass
    assert 0.18 < offsite.time.monotonic() - start < 0.6  # 4,000 bytes at 20,000 a second
