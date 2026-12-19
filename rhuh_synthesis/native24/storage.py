"""Drive seal chains written through the Drive API (contract §6.4; user rule: outputs by folder ID, server MD5,
requests spaced 0.5 s apart, quota refusals waited out — ``drive_api._request``).

One phase folder holds three kinds of objects, all with unique names and never renamed, overwritten or deleted:

  part-<sha256>-<uuid8>.bin           at most ``part_bytes`` of one file; its server MD5 must equal the local MD5
  index-<sha256>-<uuid8>.json         the snapshot: identity, revision, parent index digest, files -> parts
  seal-<rev:08d>-<sha256>-<uuid8>.ok  zero bytes, written last; names the index of revision ``rev``

A snapshot is visible only through its seal. Revisions run 1, 2, ... without gaps; each index names the previous
one as parent, so two writers show up as two seals of one revision or a parent that is not the head (FORK: stop,
never guess). Parts that are already on Drive with the same SHA-256 and MD5 are reused. A commit scans before and
after writing its index and after its seal. The transport is pluggable: ``GoogleTransport`` (the API in the
notebook kernel, one thread) and ``MemoryTransport`` (CPU tests, including duplicates, lag and failures).
"""
from __future__ import annotations

import hashlib
import io
import json
import re
import time
import uuid
from pathlib import Path

PART = re.compile(r"part-([0-9a-f]{64})-([0-9a-f]{8})\.bin")
INDEX = re.compile(r"index-([0-9a-f]{64})-([0-9a-f]{8})\.json")
SEAL = re.compile(r"seal-(\d{8})-([0-9a-f]{64})-([0-9a-f]{8})\.ok")
FOLDER = "application/vnd.google-apps.folder"
SHORTCUT = "application/vnd.google-apps.shortcut"


class StoreError(RuntimeError):
    """A Drive state that must not be guessed: fork, damage, missing sync or a foreign object."""


class Pending(StoreError):
    """Visible seal but data still syncing (retry later, bounded)."""


def require(test, message, kind=StoreError):
    if not test:
        raise kind(message)


def _hashes(stream, length, chunk=1 << 24):
    sha, md5, left = hashlib.sha256(), hashlib.md5(), length
    while left > 0:
        block = stream.read(min(chunk, left))
        require(block, "Unexpected end of file while hashing")
        sha.update(block)
        md5.update(block)
        left -= len(block)
    return sha.hexdigest(), md5.hexdigest()


class Window(io.RawIOBase):
    """A read-only, seekable view of ``length`` bytes of a local file from ``offset`` (one part's upload body)."""

    def __init__(self, path, offset, length):
        super().__init__()
        self._file = open(path, "rb")  # noqa: SIM115 - the window owns the file until close()
        self._offset, self._length, self._pos = int(offset), int(length), 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self._pos

    def seek(self, pos, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self._pos, io.SEEK_END: self._length}[whence]
        self._pos = max(0, min(self._length, base + pos))
        return self._pos

    def readinto(self, buffer):
        n = min(len(buffer), self._length - self._pos)
        if n <= 0:
            return 0
        self._file.seek(self._offset + self._pos)
        data = self._file.read(n)
        buffer[:len(data)] = data
        self._pos += len(data)
        return len(data)

    def close(self):
        if not self.closed:
            self._file.close()
        super().close()


# ------------------------------------------------------------------------------------------ transports ----

class MemoryTransport:
    """In-memory Drive for CPU tests. Items: {id, name, mimeType, md5Checksum, size, parent, data, createdTime}."""

    def __init__(self):
        self.items, self._next, self.calls, self.clock = {}, 0, [], 1000.0
        self.root = "root"  # the Drive API's alias of My Drive, as ``resolve`` uses it
        self.items["root"] = {"id": "root", "name": "My Drive", "mimeType": FOLDER, "parent": None, "data": b"",
                              "md5Checksum": None, "size": 0, "createdTime": self.clock, "target": None}
        self.fail_next = []  # names of operations to fail once (e.g. "upload:index")
        self.hidden = set()  # ids not yet visible in listings (sync lag)
        self.quota = None  # {"limit": bytes or None, "usage": bytes} as about.storageQuota reports it

    def _add(self, name, parent, mime, data=b"", target=None):
        self._next += 1
        self.clock += 1
        fid = f"id{self._next}"
        self.items[fid] = {"id": fid, "name": name, "mimeType": mime, "parent": parent, "data": bytes(data),
                           "md5Checksum": hashlib.md5(data).hexdigest() if mime not in (FOLDER, SHORTCUT) else None,
                           "size": len(data), "createdTime": self.clock, "target": target}
        return fid

    def _maybe_fail(self, op):
        if op in self.fail_next:
            self.fail_next.remove(op)
            raise OSError(f"simulated failure: {op}")

    def list(self, folder):
        self.calls.append(("list", folder))
        return [{k: v for k, v in i.items() if k != "data"} for i in self.items.values()
                if i["parent"] == folder and i["id"] not in self.hidden]

    def create_folder(self, parent, name):
        self.calls.append(("folder", name))
        return self._add(name, parent, FOLDER)

    def shortcut(self, parent, name, target):
        return self._add(name, parent, SHORTCUT, target=target)

    def upload(self, folder, name, stream, length):
        kind = name.split("-", 1)[0]
        self._maybe_fail(f"upload:{kind}")
        self.calls.append(("upload", name))
        data = stream.read(length) if length else b""
        fid = self._add(name, folder, "application/octet-stream", data)
        return {"id": fid, "md5Checksum": self.items[fid]["md5Checksum"], "size": len(data)}

    def read(self, file_id):
        self._maybe_fail("read")
        self.calls.append(("read", file_id))
        return self.items[file_id]["data"]

    def download(self, file_id, stream):
        stream.write(self.read(file_id))

    def storage_quota(self):
        self.calls.append(("about", "storageQuota"))
        return dict(self.quota) if self.quota is not None else {"limit": None, "usage": None}


class GoogleTransport:
    """The Drive API through ``drive_api`` (pacing, quota waits, quiet client retries). Kernel thread only."""

    FIELDS = "nextPageToken, files(id,name,mimeType,md5Checksum,size,createdTime,modifiedTime,shortcutDetails)"

    def __init__(self, api, chunk=256 << 20):
        from .. import drive_api as D

        self.api, self.D, self.chunk = api, D, int(chunk)

    def list(self, folder):
        D, out, token = self.D, [], None
        while True:
            request = self.api.files().list(q=f"'{folder}' in parents and trashed = false", pageSize=1000,
                                            pageToken=token, includeItemsFromAllDrives=True,
                                            supportsAllDrives=True, fields=self.FIELDS)
            page = D._request(D._quiet(request.execute), "folder listing")
            for item in page.get("files", []):
                item["size"] = int(item["size"]) if item.get("size") is not None else None
                details = item.get("shortcutDetails") or {}
                item["target"] = details.get("targetId")
                item["targetMimeType"] = details.get("targetMimeType")
                out.append(item)
            token = page.get("nextPageToken")
            if not token:
                return out

    def create_folder(self, parent, name):
        return self.D._create_folder(self.api, name, parent)

    def upload(self, folder, name, stream, length):
        from googleapiclient.http import MediaIoBaseUpload

        D = self.D
        media = MediaIoBaseUpload(stream, mimetype="application/octet-stream", chunksize=self.chunk,
                                  resumable=length > D.SMALL)
        request = self.api.files().create(body={"name": name, "parents": [folder]}, media_body=media,
                                          fields="id,md5Checksum,size", supportsAllDrives=True)
        if length > D.SMALL:
            response = None
            while response is None:  # resumable session: resending a piece is safe
                _, response = D._request(D._quiet(request.next_chunk), f"upload {name}")
        else:  # one request with an unknown outcome is never resent; the next scan reconciles by name and MD5
            response = D._request(D._quiet(request.execute), f"upload {name}", repeatable=False)
        if not response.get("md5Checksum"):
            response.update(D._request(D._quiet(self.api.files().get(
                fileId=response["id"], fields="md5Checksum,size", supportsAllDrives=True).execute), "MD5 check"))
        response["size"] = int(response.get("size") or length)
        return response

    def read(self, file_id):
        buffer = io.BytesIO()
        self.download(file_id, buffer)
        return buffer.getvalue()

    def download(self, file_id, stream):
        from googleapiclient.http import MediaIoBaseDownload

        D = self.D
        request = self.api.files().get_media(fileId=file_id, supportsAllDrives=True)
        downloader = MediaIoBaseDownload(stream, request, chunksize=self.chunk)
        done = False
        while not done:
            _, done = D._request(D._quiet(downloader.next_chunk), "download")

    def storage_quota(self):
        """``about.storageQuota`` in bytes (limit None for an account without a limit). Only the quota fields are
        requested, never the account's address."""
        D = self.D
        about = D._request(D._quiet(self.api.about().get(fields="storageQuota(limit,usage)").execute),
                           "storage quota")
        q = about.get("storageQuota") or {}
        return {k: None if q.get(k) is None else int(q[k]) for k in ("limit", "usage")}


# --------------------------------------------------------------------------------------------- folders ----

def resolve(transport, names, root="root", *, create_last=0):
    """Folder ID at ``names`` through shortcuts. Same-named candidates are refused (never "newest wins");
    ``create_last`` creates up to that many missing trailing folders (a new run only)."""
    current = root
    for depth, name in enumerate(names):
        options = []
        for item in transport.list(current):
            if item["name"] != name:
                continue
            if item["mimeType"] == FOLDER:
                options.append(item["id"])
            elif item["mimeType"] == SHORTCUT and item.get("targetMimeType", FOLDER) == FOLDER and item.get("target"):
                options.append(item["target"])
        options = sorted(set(options))
        require(len(options) <= 1, f"{len(options)} folders or shortcuts named {name!r} under {'/'.join(names[:depth])}"
                ": resolve the duplicate on Drive first")
        if options:
            current = options[0]
        elif depth >= len(names) - create_last:
            current = transport.create_folder(current, name)
        else:
            return None
    return current


# ----------------------------------------------------------------------------------------------- store ----

class ApiStore:
    """One phase folder: scan, commit (publish local files as a new sealed snapshot), fetch."""

    def __init__(self, transport, folder_id, identity, *, part_bytes=1 << 30, say=print, wait=time.sleep,
                 settle=(5, 10, 20, 40, 80)):
        self.t, self.folder, self.identity = transport, folder_id, dict(identity)
        self.part_bytes = int(part_bytes)
        self.say, self.wait, self.settle = say, wait, tuple(settle)
        self._indexes = {}  # digest -> verified record (session cache: only new indexes are downloaded)

    # -- reading ------------------------------------------------------------------------------------------
    def scan(self):
        """(revision, head digest, files, items by name). Raises on fork/damage; Pending on lagging data."""
        items = {}
        for item in self.t.list(self.folder):
            name = item["name"]
            require(name not in items, f"Two Drive objects named {name}: compare digests, keep the older, stop")
            require(item["mimeType"] not in (FOLDER, SHORTCUT), f"Unexpected folder {name} in a phase folder")
            require(PART.fullmatch(name) or INDEX.fullmatch(name) or SEAL.fullmatch(name),
                    f"Unexpected Drive name {name} in a sealed phase folder")
            items[name] = item
        seals = {}
        for name, item in items.items():
            if hit := SEAL.fullmatch(name):
                rev = int(hit[1])
                require(rev not in seals, f"Two seals for revision {rev}: two writers (FORK); stop")
                require(not item.get("size"), f"Seal {name} is not empty")
                seals[rev] = (hit[2], hit[3])
        parent, files = None, {}
        for i, rev in enumerate(sorted(seals), 1):
            require(i == rev, f"Seal {i} is missing before {rev}: wait for Drive sync", Pending)
            digest, nonce = seals[rev]
            name = f"index-{digest}-{nonce}.json"
            require(name in items, f"Sealed index {name} not visible yet: wait for Drive sync", Pending)
            record = self._indexes.get(digest)
            if record is None:
                data = self.t.read(items[name]["id"])
                require(hashlib.sha256(data).hexdigest() == digest, f"Index {name} differs from its name")
                record = json.loads(data)
                self._indexes[digest] = record
            require(record.get("version") == 1 and record.get("identity") == self.identity,
                    "A sealed snapshot of another run, arm or phase is in this folder")
            require(record["revision"] == rev and record["parent"] == parent,
                    f"Revision {rev} does not continue revision {rev - 1}: FORK; stop")
            parent, files = digest, record["files"]
        for rel, entry in files.items():
            for p in entry["parts"]:
                require(p["name"] in items, f"Part of {rel} not visible yet: wait for Drive sync", Pending)
                require(items[p["name"]].get("md5Checksum") == p["md5"], f"Part of {rel} has another server MD5")
        return len(seals), parent, files, items

    def head(self):
        return self.scan()[:3]

    def settled(self):
        """``scan`` that waits out a lagging listing a bounded number of times, then reports what is missing."""
        for delay in (*self.settle, None):
            try:
                return self.scan()
            except Pending as error:
                if delay is None:
                    raise Pending(f"{error} (still missing after {sum(self.settle)} s)") from error
                self.say(f"Drive sync: {error}; scanning again in {delay} s")
                self.wait(delay)
        raise AssertionError("unreachable")

    def fetch(self, rel, dest, files=None, items=None):
        """Download one sealed file to ``dest`` (local), verifying every part and the whole SHA-256."""
        if files is None:
            _, _, files, items = self.scan()
        require(rel in files, f"{rel} is not in the sealed snapshot")
        entry = files[rel]
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(f".{dest.name}.download")
        with open(tmp, "wb") as stream:
            for p in entry["parts"]:
                start = stream.tell()
                self.t.download(items[p["name"]]["id"], stream)
                require(stream.tell() - start == p["size"], f"Part of {rel} has the wrong size")
        with open(tmp, "rb") as stream:
            sha, _ = _hashes(stream, entry["size"])
        require(sha == entry["sha256"], f"{rel} differs from its sealed SHA-256 after download")
        tmp.replace(dest)
        return dest

    def read_json(self, rel, files=None, items=None):
        if files is None:
            _, _, files, items = self.scan()
        entry = files[rel]
        data = b"".join(self.t.read(items[p["name"]]["id"]) for p in entry["parts"])
        require(hashlib.sha256(data).hexdigest() == entry["sha256"], f"{rel} differs from its sealed SHA-256")
        return json.loads(data)

    # -- writing ------------------------------------------------------------------------------------------
    def _parts_of(self, path, items):
        size = Path(path).stat().st_size
        parts, offset = [], 0
        while offset < size or (size == 0 and not parts):
            length = min(self.part_bytes, size - offset)
            with Window(path, offset, length) as w:
                sha, md5 = _hashes(w, length)
            existing = [i for n, i in items.items() if PART.fullmatch(n) and PART.fullmatch(n)[1] == sha
                        and i.get("md5Checksum") == md5]
            if existing:
                name = existing[0]["name"]
            else:
                name = f"part-{sha}-{uuid.uuid4().hex[:8]}.bin"
                with Window(path, offset, length) as w:
                    response = self.t.upload(self.folder, name, w, length)
                require(response.get("md5Checksum") == md5, f"Server MD5 of {name} differs from the local MD5")
                items[name] = {"name": name, "id": response["id"], "md5Checksum": md5, "size": length}
            parts.append({"name": name, "sha256": sha, "md5": md5, "size": length, "offset": offset})
            offset += length
            if size == 0:
                break
        return parts

    def commit(self, files, *, note=None, session=None):
        """Publish ``files`` {relative name: local path} on top of the head; returns the new (rev, digest)."""
        rev, parent, current, items = self.settled()
        merged = dict(current)
        for rel, path in sorted(files.items()):
            require(not rel.startswith("/") and ".." not in Path(rel).parts, f"Unsafe name {rel}")
            path = Path(path)
            size = path.stat().st_size
            with open(path, "rb") as stream:
                sha, _ = _hashes(stream, size)
            old = merged.get(rel)
            if old is not None:
                require(old["sha256"] == sha, f"{rel} already sealed with another SHA-256; use a new name")
                continue
            self.say(f"Drive upload {rel} ({size / 2**30:.2f} GiB)")
            merged[rel] = {"size": size, "sha256": sha, "parts": self._parts_of(path, items)}
        if merged == current and rev:
            return rev, parent
        record = {"version": 1, "identity": self.identity, "revision": rev + 1, "parent": parent, "files": merged,
                  "note": note, "session": session}
        data = json.dumps(record, sort_keys=True, separators=(",", ":")).encode()
        digest = hashlib.sha256(data).hexdigest()
        nonce = uuid.uuid4().hex[:8]
        response = self.t.upload(self.folder, f"index-{digest}-{nonce}.json", io.BytesIO(data), len(data))
        require(response.get("md5Checksum") == hashlib.md5(data).hexdigest(), "Index MD5 differs on Drive")
        again, head, _, _ = self.settled()
        require((again, head) == (rev, parent), "Another writer sealed this phase during the upload (FORK); stop")
        self.t.upload(self.folder, f"seal-{rev + 1:08d}-{digest}-{nonce}.ok", io.BytesIO(b""), 0)
        final, top, _, _ = self.settled()
        require((final, top) == (rev + 1, digest), "The new seal is not the unique head after writing (FORK); stop")
        self._indexes[digest] = record
        return rev + 1, digest
