"""Sends the daily copy on to a private Backblaze B2 bucket: backup.py's copy is in the same house (TG-114). Standard library only.

    python scripts/offsite.py C:\\Users\\me\\tgdata-yedek C:\\Users\\me\\tgdata-b2.json                sends what is new or changed
    python scripts/offsite.py C:\\Users\\me\\tgdata-yedek C:\\Users\\me\\tgdata-b2.json --check        compares the bucket with the copy, reads 20 files back
    python scripts/offsite.py D:\\empty C:\\Users\\me\\tgdata-b2.json --restore                       brings everything back into an empty folder

The key file is {"keyID": "...", "applicationKey": "..."}, written by its owner, outside the copy; nothing prints it. The key must be made for one
bucket only, and the bucket must be private: otherwise nothing is sent. What the bucket holds is asked of the bucket every time, so there is no list
here that could go wrong. Nothing is deleted there; B2 keeps the older version of a changed file as long as the bucket's lifecycle rule says.
It sends RATE bytes a second at most, evenly, so that the recorder on the same line does not notice. One line a run in offsite.log in the copy.
"""
import argparse
import base64
import hashlib
import hmac
import http.client
import json
import os
import random
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

API = "https://api.backblazeb2.com"
RATE = 1e6  # bytes a second
WAITS = (1, 4, 15, 60)  # seconds before each new attempt
SKIP = (".part", "offsite.log")


class Refused(Exception):
    """Trying again would not help."""


class Slowly:
    """A file that is read at RATE; a stall is not made up for with a burst."""
    def __init__(self, f, rate: float):
        self.f, self.rate, self.next = f, rate, 0.0

    def read(self, n: int = -1) -> bytes:
        data, now = self.f.read(n), time.monotonic()
        self.next = max(self.next, now) + len(data) / self.rate
        time.sleep(max(self.next - now, 0))
        return data


class Bucket:
    def __init__(self, key_file, api: str = API, rate: float = RATE, waits=WAITS):
        self.rate, self.waits, self.to = rate, waits, None
        with open(key_file, encoding="utf-8-sig") as f:
            key = json.load(f)
        if not key.get("keyID") or not key.get("applicationKey"):
            raise Refused(f"{key_file} is not filled in yet")
        self.key = key["keyID"].strip(), key["applicationKey"].strip()
        a = self.call(api + "/b2api/v4/b2_authorize_account", "Basic " + base64.b64encode(":".join(self.key).encode()).decode())
        storage = a["apiInfo"]["storageApi"]
        buckets = storage["allowed"].get("buckets") or []
        if len(buckets) != 1:
            raise Refused("the key must be made for one bucket only")
        self.token, self.api, self.id = a["authorizationToken"], storage["apiUrl"] + "/b2api/v4/", buckets[0]["id"]
        self.s3, self.name = storage["s3ApiUrl"], buckets[0]["name"]
        asked = json.dumps({"accountId": a["accountId"], "bucketId": self.id}).encode()
        bucket = self.call(self.api + "b2_list_buckets", self.token, asked)["buckets"][0]
        if bucket["bucketType"] != "allPrivate":
            raise Refused("the bucket is public")
        self.keeps = min((r["daysFromHidingToDeleting"] for r in bucket["lifecycleRules"]
                          if r.get("daysFromHidingToDeleting") and not r["fileNamePrefix"]), default=None)

    def call(self, url: str, token: str, data=None, headers=None, fresh=None) -> dict:
        """The answer. `fresh` gives (url, token, data) anew for every attempt: an upload needs another address after a failure."""
        for wait in (*self.waits, None):
            try:
                if fresh:
                    url, token, data = fresh()
                request = urllib.request.Request(url, data, {"Authorization": token, **(headers or {})})
                with urllib.request.urlopen(request, timeout=120) as r:
                    return json.load(r)
            except urllib.error.HTTPError as e:
                try:
                    why = json.load(e)
                except ValueError:
                    why = {}
                why, after = f"{e.code} {why.get('code', '')}: {why.get('message', '')}", e.headers.get("Retry-After", "")
                if e.code == 403 or not (fresh and e.code == 401 or e.code in (408, 429) or e.code >= 500):
                    raise Refused(why) from None
                wait = max(wait, min(int(after), 300)) if wait is not None and after.isdigit() else wait
            except (OSError, http.client.HTTPException) as e:
                why = str(e)
            self.to = None
            if wait is None:
                raise OSError(why)
            time.sleep(wait)

    def files(self) -> dict:
        """{name: (size, sha1, the source's time in ms)} of the newest version of every file."""
        out, start = {}, ""
        while start is not None:
            q = urllib.parse.urlencode({"bucketId": self.id, "maxFileCount": 10000, **({"startFileName": start} if start else {})})
            page = self.call(self.api + "b2_list_file_names?" + q, self.token)
            for f in page["files"]:
                when = int((f.get("fileInfo") or {}).get("src_last_modified_millis", 0))
                out[f["fileName"]] = f["contentLength"], f["contentSha1"], when
            start = page["nextFileName"]
        return out

    def send(self, path: str, name: str, sha1: str):
        size, when = os.path.getsize(path), int(os.path.getmtime(path) * 1000)
        with open(path, "rb") as f:
            def fresh():
                if not self.to:
                    self.to = self.call(f"{self.api}b2_get_upload_url?bucketId={self.id}", self.token)
                f.seek(0)
                return self.to["uploadUrl"], self.to["authorizationToken"], Slowly(f, self.rate)
            self.call("", "", headers={"X-Bz-File-Name": urllib.parse.quote(name), "Content-Type": "application/octet-stream", "Content-Length": str(size),
                                       "X-Bz-Content-Sha1": sha1, "X-Bz-Info-src_last_modified_millis": str(when)}, fresh=fresh)

    def signed(self, name: str) -> urllib.request.Request:
        """A download through B2's S3 address (AWS signature 4): its own download address, f003, cannot be reached from the
        home line (1 January 2027: the connection is reset), this one can."""
        host, path = self.s3.split("//")[1], urllib.parse.quote(f"/{self.name}/{name}")
        now, empty = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()), hashlib.sha256(b"").hexdigest()
        scope, fields = f"{now[:8]}/{host.split('.')[1]}/s3/aws4_request", "host;x-amz-content-sha256;x-amz-date"
        asked = f"GET\n{path}\n\nhost:{host}\nx-amz-content-sha256:{empty}\nx-amz-date:{now}\n\n{fields}\n{empty}"
        mark = ("AWS4" + self.key[1]).encode()
        for part in (*scope.split("/"), f"AWS4-HMAC-SHA256\n{now}\n{scope}\n{hashlib.sha256(asked.encode()).hexdigest()}"):
            mark = hmac.digest(mark, part.encode(), "sha256")
        return urllib.request.Request(self.s3 + path, headers={"x-amz-date": now, "x-amz-content-sha256": empty, "Authorization":
                                      f"AWS4-HMAC-SHA256 Credential={self.key[0]}/{scope}, SignedHeaders={fields}, Signature={mark.hex()}"})

    def fetch(self, name: str, sha1: str) -> bytes:
        for wait in (*self.waits, None):
            try:
                request = self.signed(name)
                with urllib.request.urlopen(request, timeout=120) as r:
                    data = r.read()
                if hashlib.sha1(data).hexdigest() == sha1:
                    return data
                why = "it came back different"
            except (OSError, http.client.HTTPException) as e:
                why = e
            if wait is None:
                raise OSError(why)
            time.sleep(wait)


def sha1_of(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha1").hexdigest()


def local(folder):
    """{name in the bucket: path}"""
    return {os.path.relpath(p, folder).replace(os.sep, "/"): p for where, _, names in os.walk(folder)
            for p in (os.path.join(where, n) for n in names) if not p.endswith(SKIP)}


def run(folder, bucket) -> tuple[int, str]:
    there, sent, size, same, failed, stop = bucket.files(), 0, 0, 0, [], ""
    for name, path in sorted(local(folder).items()):
        try:
            n, sha1, when = there.get(name, (-1, "", 0))
            # a database can change without its time changing
            if n == os.path.getsize(path) and abs(when - os.path.getmtime(path) * 1000) < 2 and not path.endswith(".db"):
                same += 1
                continue
            now = sha1_of(path)
            if now == sha1:
                same += 1
                continue
            bucket.send(path, name, now)
            sent, size = sent + 1, size + os.path.getsize(path)
        except Refused as e:
            stop = f", STOPPED at {name}: {e}"
            break
        except OSError as e:
            failed.append(f"{name}: {e}")
            if len(failed) == 5:
                stop = ", STOPPED after 5 failures"
                break
    text = f"{sent} files sent ({size / 1e6:.0f} MB), {same} already there"
    text += f", {len(failed)} FAILED, the first: {failed[0]}" if failed else ""
    text += "" if bucket.keeps else ", the bucket KEEPS EVERY OLD VERSION: set its lifecycle"
    return int(bool(failed or stop)), text + stop


def check(folder, bucket, n: int = 20) -> tuple[int, str]:
    there, here = bucket.files(), local(folder)
    missing = [name for name in here if name not in there]
    wrong = [name for name, path in here.items() if name in there and sha1_of(path) != there[name][1]]
    back = random.sample(sorted(there), min(n, len(there)))
    for name in back:
        bucket.fetch(name, there[name][1])
    text = f"checked: {len(here) - len(missing) - len(wrong)} equal, {len(missing)} not there {missing[:3]}, {len(wrong)} different {wrong[:3]}"
    return int(bool(missing or wrong)), f"{text}; {len(there)} files with {sum(f[0] for f in there.values()) / 1e9:.1f} GB in the bucket, {len(back)} read back"


def restore(folder, bucket) -> tuple[int, str]:
    if os.listdir(folder):
        raise Refused(f"{folder} is not empty")
    there, root = bucket.files(), os.path.realpath(folder)
    for name, (_, sha1, when) in there.items():
        path = os.path.realpath(os.path.join(root, name))
        if os.path.commonpath((root, path)) != root:
            raise Refused(f"{name} would be written outside {folder}")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(bucket.fetch(name, sha1))
        os.utime(path, (when / 1000, when / 1000))
    return 0, f"{len(there)} files restored"


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("folder")
    a.add_argument("key")
    a.add_argument("--check", action="store_true")
    a.add_argument("--restore", action="store_true")
    a = a.parse_args()
    folder, start = os.path.realpath(a.folder), time.time()
    if os.path.realpath(a.key).startswith(folder + os.sep):
        sys.exit("the key file must not be in the folder that is sent")
    os.makedirs(folder, exist_ok=True)
    try:
        code, text = (check if a.check else restore if a.restore else run)(folder, Bucket(a.key))
    except (Refused, OSError, ValueError) as e:
        code, text = 1, f"{type(e).__name__}: {e}"
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {'ok' if code == 0 else 'PROBLEM'}: {text}, {time.time() - start:.0f} s"
    if not a.restore:
        with open(os.path.join(folder, "offsite.log"), "a", encoding="utf-8") as f:
            f.write(line + "\n")
    if sys.stdout:  # none under pythonw
        print(line)
    sys.exit(code)


if __name__ == "__main__":
    main()
