"""Run outputs on Drive through the Drive API: written by folder ID and confirmed by server MD5.

Stage 5 run r1 wrote through the mounted Drive and a shortcut to a shared folder. Five
folders named ``stage5`` appeared and the run path stopped resolving. A mounted path
also cannot prove that a file reached Drive. These rules follow the user's write block
from another project, tested there on the same kind of setup:

1. Local first. The local file is the original. It goes to a folder addressed by ID, and
   the MD5 reported by the server must match.
2. Files are looked up by folder ID through the API, never through the mounted path.
3. Folders are never created through the mount. A missing one is created once through
   the API.
4. A failed upload never stops a run: ``sync`` reports it and a later call retries.
5. At the end, ``confirm`` is True only when the server reports the local MD5 of every file.
6. Few requests, spaced out. Every request starts at least ``SPACING`` s after the previous
   one. A request that Drive refuses for its per-minute request quota (403
   rateLimitExceeded / userRateLimitExceeded, or 429) was not carried out: it is sent
   again after growing waits (``QUOTA_WAITS``, then 64 s each, at most ``QUOTA_PATIENCE`` s
   in all), never in a quick burst. A server error or a dropped connection is retried a
   few times only when a repeat is safe: never for a folder create or a one-request file
   create, whose outcome ``sync`` reconciles by listing. Files up to ``SMALL`` go up in one
   request; larger uploads and all downloads move in ``CHUNK`` pieces.

Session-scoped inventories avoid repeated listings. ``sync(paths=...)`` publishes
only a changed group plus pending failures; final confirmation refreshes metadata.
The legacy explicit ``preflight`` probe does not query account storage capacity.
Reading input exports through the mount stays allowed; these rules are for run outputs.
"""

import errno
import functools
import hashlib
import io
import json
import os
import random
import shutil
import ssl
import time
from itertools import chain
from pathlib import Path

FOLDER = "application/vnd.google-apps.folder"
SHORTCUT = "application/vnd.google-apps.shortcut"
CHUNK = 256 << 20  # bytes per request of a large upload or of any download (1 GiB: 4 requests)
SMALL = 5 << 20  # files up to this size go up in one request
RETRIES = 3  # repeats after a server error or a dropped connection, only where a repeat is safe
SPACING = 0.5  # seconds between the starts of two Drive requests of this process: at most 120 a minute
QUOTA_WAITS = (4, 8, 16, 32, 64)  # seconds before resending a quota-refused request; the last value repeats
QUOTA_PATIENCE = 600  # seconds of waiting for one refused request before its error is raised
QUOTA_REASONS = frozenset({"rateLimitExceeded", "userRateLimitExceeded"})
_DROPPED = frozenset({"WSAETIMEDOUT", "ETIMEDOUT", "EPIPE", "ECONNABORTED", "ECONNREFUSED", "ECONNRESET"})
_FILE_FIELDS = "nextPageToken, files(id,name,mimeType,md5Checksum,modifiedTime,shortcutDetails)"
_sleep, _clock = time.sleep, time.monotonic
_last_request = {"start": None}
_jitter = random.Random()  # own generator: Drive timing never touches the seeded global ``random`` state


def file_md5(path):
    digest = hashlib.md5()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _pace():
    """Start a request no sooner than ``SPACING`` s after the start of the previous one."""
    last = _last_request["start"]
    if last is not None:
        wait = last + SPACING - _clock()
        if wait > 0:
            _sleep(wait)
    _last_request["start"] = _clock()


def _status(error):
    return getattr(getattr(error, "resp", None), "status", None)


def _reasons(error):
    """The ``reason`` fields of a Drive error response (``error_details`` first, then the raw body)."""
    found = set()
    details = getattr(error, "error_details", None)
    if isinstance(details, list):
        found |= {item.get("reason") for item in details if isinstance(item, dict)}
    try:
        data = json.loads(getattr(error, "content", b"").decode("utf-8"))
        found |= {item.get("reason") for item in data["error"].get("errors", []) if isinstance(item, dict)}
    except (AttributeError, KeyError, TypeError, ValueError):
        pass
    return found


def _quota_refusal(error):
    """Did Drive refuse the request for its request-rate quota? Then it was not carried out."""
    status = _status(error)
    return status == 429 or (status == 403 and bool(_reasons(error) & QUOTA_REASONS))


def _transient(error):
    """A server error (5xx) or a dropped connection: the cases the Google client itself retries."""
    status = _status(error)
    if status is not None:
        return status >= 500
    if isinstance(error, (ssl.SSLError, TimeoutError, ConnectionError)):
        return True
    if isinstance(error, OSError):
        return errno.errorcode.get(error.errno) in _DROPPED
    return type(error).__name__ == "ServerNotFoundError"


def _request(send, what, *, repeatable=True):
    """Send one Drive request (rule 6) and return its result.

    ``send`` makes the request without the client's own quick retries. A quota refusal is
    sent again after ``QUOTA_WAITS`` until ``QUOTA_PATIENCE`` s of waiting have passed. A
    server error or a dropped connection is sent again ``RETRIES`` times, only when
    ``repeatable``. Any other error is raised at once.
    """
    waited, refusals, failures = 0.0, 0, 0
    while True:
        _pace()
        try:
            return send()
        except Exception as error:
            if _quota_refusal(error):
                wait = QUOTA_WAITS[min(refusals, len(QUOTA_WAITS) - 1)] + _jitter.random()
                if waited + wait > QUOTA_PATIENCE:
                    raise
                refusals += 1
                waited += wait
                print(f"Drive refused a request ({what}) for its per-minute request quota; same request again "
                      f"in {wait:.0f} s ({waited:.0f} of at most {QUOTA_PATIENCE} s of waiting)")
                _sleep(wait)
            elif repeatable and failures < RETRIES and _transient(error):
                failures += 1
                _sleep(2 ** failures + _jitter.random())
            else:
                raise


def _quiet(request_method):
    """The client call without its own quick retries (``_request`` decides about repeats)."""
    return functools.partial(request_method, num_retries=0)


def _in_pieces(media):
    """Resumable media goes up in ``next_chunk`` pieces; one-request media through ``execute``."""
    resumable = getattr(media, "resumable", None)
    return resumable() if callable(resumable) else True


def _media(path):
    from googleapiclient.http import MediaFileUpload

    return MediaFileUpload(str(path), resumable=Path(path).stat().st_size > SMALL, chunksize=CHUNK)


def _download(api, file_id, path):
    from googleapiclient.http import MediaIoBaseDownload

    request = api.files().get_media(fileId=file_id, supportsAllDrives=True)
    with io.FileIO(path, "wb") as stream:
        downloader = MediaIoBaseDownload(stream, request, chunksize=CHUNK)
        done = False
        while not done:  # a failed piece leaves the progress unchanged: resending it is safe
            _, done = _request(_quiet(downloader.next_chunk), "download")


def _quoted(text):
    return text.replace("\\", "\\\\").replace("'", "\\'")


def _newest(items):
    return max(items, key=lambda item: item.get("modifiedTime", ""))


def children(api, parent, name=None, folders_only=False):
    """Items directly inside folder ID ``parent``, asked from the server."""
    query = [f"'{parent}' in parents", "trashed = false"]
    if name is not None:
        query.append(f"name = '{_quoted(name)}'")
    if folders_only:
        query.append(f"mimeType = '{FOLDER}'")
    found, token = [], None
    while True:
        request = api.files().list(q=" and ".join(query), pageSize=1000, pageToken=token,
                                   includeItemsFromAllDrives=True, supportsAllDrives=True, fields=_FILE_FIELDS)
        page = _request(_quiet(request.execute), "folder listing")
        found += page.get("files", [])
        token = page.get("nextPageToken")
        if not token:
            return found


class DriveInventory:
    """Complete directory metadata, shared only within one authenticated session."""

    def __init__(self, api):
        self.api = api
        self._children = {}
        self._errors = {}
        self.created = set()
        self._shared_roots = {}

    def reset_errors(self):
        self._errors.clear()

    def children(self, parent, *, refresh=False):
        if refresh:
            self.invalidate(parent)
        if parent in self._errors:
            raise self._errors[parent]
        if parent not in self._children:
            try:
                self._children[parent] = children(self.api, parent)
            except Exception as error:
                self._errors[parent] = error
                raise
        return [dict(item) for item in self._children[parent]]

    def remember(self, parent, item):
        # A single response must not masquerade as a complete folder inventory.
        if parent in self._children:
            self._children[parent] = [old for old in self._children[parent] if old["id"] != item["id"]]
            self._children[parent].append(dict(item))

    def new_folder(self, parent, name, folder_id):
        self.remember(parent, {"id": folder_id, "name": name, "mimeType": FOLDER})
        self._children[folder_id] = []
        self.created.add(folder_id)

    def invalidate(self, parent):
        self._children.pop(parent, None)
        self._errors.pop(parent, None)

    def failed(self, parent, error):
        self.invalidate(parent)
        self._errors[parent] = error

    def forget(self, parent, file_id):
        if parent in self._children:
            self._children[parent] = [item for item in self._children[parent] if item["id"] != file_id]
        self.invalidate(file_id)


def follow_path(api, names, root="root", *, inventory=None):
    """Folder ID at ``names`` from ``root``, through shortcuts; None if absent.

    Among same-named folders the most recently modified wins. If the first name is not
    in MyDrive, a folder shared with this account is looked up by name.
    """
    current = root
    for depth, name in enumerate(names):
        options = []
        items = (inventory.children(current) if inventory is not None else children(api, current, name))
        for item in items:
            if item["name"] != name:
                continue
            details = item.get("shortcutDetails") or {}
            if item["mimeType"] == FOLDER:
                options.append((item.get("modifiedTime", ""), item["id"]))
            elif item["mimeType"] == SHORTCUT and details.get("targetMimeType") == FOLDER:
                options.append((item.get("modifiedTime", ""), details["targetId"]))
        if not options and depth == 0 and root == "root":
            cached = inventory._shared_roots.get(name) if inventory is not None else None
            if cached is None:
                cached, token = [], None
                while True:
                    request = api.files().list(q=f"name = '{_quoted(name)}' and mimeType = '{FOLDER}' and trashed = false",
                                               pageSize=1000, pageToken=token,
                                               includeItemsFromAllDrives=True, supportsAllDrives=True,
                                               fields=_FILE_FIELDS)
                    page = _request(_quiet(request.execute), "shared folder search")
                    cached += page.get("files", [])
                    token = page.get("nextPageToken")
                    if not token:
                        break
                if inventory is not None:
                    inventory._shared_roots[name] = cached
            options = [(item.get("modifiedTime", ""), item["id"]) for item in cached]
        if not options:
            return None
        current = max(options)[1]
    return current


def _create_folder(api, name, parent):
    # Resent only after a quota refusal (not carried out): a repeat after an unknown outcome could
    # leave a second folder with this name.
    request = api.files().create(body={"name": name, "mimeType": FOLDER, "parents": [parent]}, fields="id",
                                 supportsAllDrives=True)
    return _request(_quiet(request.execute), "folder create", repeatable=False)["id"]


def _one_folder(api, parent, name, create, *, inventory=None):
    """ID of folder ``name`` in ``parent``. Same-named folders: warn and use the newest. Missing: create or None."""
    found = (children(api, parent, name, folders_only=True) if inventory is None else
             [item for item in inventory.children(parent) if item["name"] == name and item["mimeType"] == FOLDER])
    if found:
        if len(found) > 1:
            print(f"Warning: {len(found)} folders named {name!r} on Drive; using the most recently modified")
        return _newest(found)["id"]
    if not create:
        return None
    try:
        folder_id = _create_folder(api, name, parent)
    except Exception as error:
        # A timed-out create may have succeeded. Reconcile on the next group,
        # rather than repeat a create for every file in this group.
        if inventory is not None:
            inventory.failed(parent, error)
        raise
    if inventory is not None:
        inventory.new_folder(parent, name, folder_id)
    return folder_id


class DriveRun:
    """One run folder addressed by ID, mirroring a local folder that holds the originals."""

    def __init__(self, api, folder_id, local, *, inventory=None, last=()):
        """``last`` names run files (relative POSIX paths, e.g. a run's journal) that a sync sends only after every
        other file of that sync is confirmed on the server: a journal that records units as complete never reaches
        Drive before their files. Empty (the default) keeps the plain order."""
        self.api, self.folder_id, self.local = api, folder_id, Path(local).resolve()
        self.inventory = inventory if inventory is not None else DriveInventory(api)
        if self.inventory.api is not api:
            raise ValueError("A Drive inventory cannot be shared across API/account sessions")
        self._folders = {}
        self._digests = {}
        self._pending = set()
        self.last = frozenset(Path(name).as_posix() for name in last)

    @classmethod
    def open(cls, api, base_names, run_names, local, *, expect_in_base=(), create=False, inventory=None, last=()):
        """Find the run folder below ``base_names``.

        ``create=True`` starts a new run: missing folders are created through the API and
        a run folder that already has content is refused. ``create=False`` needs the
        folder to exist. ``expect_in_base`` names folders that prove the base is the right one.
        ``last``: see ``__init__``.
        """
        inventory = inventory if inventory is not None else DriveInventory(api)
        if inventory.api is not api:
            raise ValueError("A Drive inventory cannot be shared across API/account sessions")
        inventory.reset_errors()
        previously_created = set(inventory.created)
        base = follow_path(api, base_names, inventory=inventory)
        if base is None:
            raise FileNotFoundError(f"{'/'.join(base_names)} not found through the Drive API with this account")
        present = {item["name"] for item in inventory.children(base) if item["mimeType"] == FOLDER}
        absent = [name for name in expect_in_base if name not in present]
        if absent:
            raise ValueError(f"{'/'.join(base_names)} lacks {absent}: this is not the expected folder")
        current = base
        for name in run_names:
            current = _one_folder(api, current, name, create, inventory=inventory)
            if current is None:
                raise FileNotFoundError(f"{'/'.join(run_names)} not found on Drive: part 1 must finish first")
        created_now = current in inventory.created and current not in previously_created
        if create and inventory.children(current, refresh=not created_now):
            raise FileExistsError(f"{'/'.join(run_names)} already has files on Drive: choose a new RUN_TAG")
        return cls(api, current, local, inventory=inventory, last=last)

    def _folder(self, relative_dir, *, create):
        current, prefix = self.folder_id, ()
        for part in Path(relative_dir).parts:
            prefix += (part,)
            if prefix not in self._folders:
                found = _one_folder(self.api, current, part, create, inventory=self.inventory)
                if found is None:
                    return None
                self._folders[prefix] = found
            current = self._folders[prefix]
        return current

    def _digest(self, path):
        stat = path.stat()
        key = (str(path), stat.st_size, stat.st_mtime_ns)
        if key not in self._digests:
            self._digests[key] = file_md5(path)
        return self._digests[key]

    def _upload(self, path, name, folder, existing_id):
        files = self.api.files()
        fields = "id,name,mimeType,md5Checksum,modifiedTime"
        media = _media(path)
        if existing_id:
            request = files.update(fileId=existing_id, media_body=media, fields=fields, supportsAllDrives=True)
        else:
            request = files.create(body={"name": name, "parents": [folder]}, media_body=media,
                                   fields=fields, supportsAllDrives=True)
        if _in_pieces(media):
            # The upload session resumes after an error: resending a piece is safe.
            response = None
            while response is None:
                _, response = _request(_quiet(request.next_chunk), f"upload {name}")
        else:
            # One request. A create with an unknown outcome is not resent; ``sync`` lists the folder
            # again and finds the file by name and MD5, so no duplicate is made.
            response = _request(_quiet(request.execute), f"upload {name}", repeatable=bool(existing_id))
        server = response.get("md5Checksum") or _request(_quiet(files.get(
            fileId=response["id"], fields="md5Checksum", supportsAllDrives=True).execute), "MD5 check").get("md5Checksum")
        local = self._digest(path)
        if server != local:
            raise ValueError(f"server MD5 {server} differs from local {local}")
        return {**response, "name": name, "mimeType": response.get("mimeType", "application/octet-stream"),
                "md5Checksum": server}

    def _local_files(self):
        return sorted(p for p in self.local.rglob("*") if p.is_file() and ".partial" not in p.name)

    def sync(self, paths=None):
        """Upload local files the server lacks or holds with another MD5. Never raises (rule 4).

        ``paths`` is a changed group (absolute or relative to ``local``); None keeps
        the full local scan API. Pending failures join the next group automatically.
        Successful upload responses populate the session inventory. A changed log
        keeps its ID. The files named in ``last`` go after all others and only when
        none of the others failed; otherwise they wait (reported as failed, pending).
        Returns ``{"uploaded", "kept", "failed": {file: reason}}``.
        """
        uploaded, kept, failed = 0, 0, {}
        self.inventory.reset_errors()
        deferred_folders = set()
        quota_refused = False  # set when Drive kept refusing for QUOTA_PATIENCE s: the rest waits, unsent
        selected = set()
        for original in chain(tuple(self._pending), self._local_files() if paths is None else paths):
            candidate = Path(original)
            candidate = candidate if candidate.is_absolute() else self.local / candidate
            path = candidate.resolve()
            if not path.is_relative_to(self.local):
                failed[str(original)] = "ValueError: refusing upload outside the local output root"
                self._pending.discard(candidate)
            elif ".partial" not in path.name:
                selected.add(path)
        ordered = sorted(selected, key=lambda p: (p.relative_to(self.local).as_posix() in self.last, p))
        for path in ordered:
            relative = path.relative_to(self.local)
            folder, upload_started = None, False
            if relative.as_posix() in self.last and failed:
                failed[relative.as_posix()] = "Deferred: sent only after every other file of this sync is on Drive"
                self._pending.add(path)
                continue
            try:
                if quota_refused:
                    raise OSError("Deferred: Drive kept refusing requests for its per-minute quota; "
                                  "retried on the next sync")
                if not path.is_file():
                    raise FileNotFoundError(f"Local output is not a regular file: {relative}")
                folder = self._folder(relative.parent, create=True)
                if folder in deferred_folders:
                    raise OSError("Folder upload deferred after an earlier failure; retry on the next sync")
                same = [item for item in self.inventory.children(folder) if item["name"] == relative.name]
                if any(item.get("md5Checksum") == self._digest(path) for item in same):
                    kept += 1
                    self._pending.discard(path)
                    continue
                upload_started = True
                response = self._upload(path, relative.name, folder, _newest(same)["id"] if same else None)
                self.inventory.remember(folder, response)
                uploaded += 1
                self._pending.discard(path)
            except Exception as error:  # noqa: BLE001 - a Drive problem must not stop a run
                failed[relative.as_posix()] = f"{type(error).__name__}: {str(error)[:160]}"
                self._pending.add(path)
                quota_refused = quota_refused or _quota_refusal(error)
                # An upload may have reached Drive before its response failed.
                # Reconcile by name/MD5 on the next call rather than create a duplicate.
                if upload_started and folder is not None:
                    self.inventory.invalidate(folder)
                    deferred_folders.add(folder)
        return {"uploaded": uploaded, "kept": kept, "failed": failed}

    def confirm(self, *, rounds=3):
        """End of a run: True only when a full pass finds every local MD5 on the server (rule 5)."""
        if rounds < 1:
            raise ValueError("Confirmation requires at least one round")
        report = None
        for number in range(1, rounds + 1):
            # Fresh inventory once per directory/page, then authoritative upload
            # response MD5s may repair missing/changed files without a second read.
            for folder in {self.folder_id, *self._folders.values()}:
                self.inventory.invalidate(folder)
            self._folders.clear()
            report = self.sync()
            print(f"Drive check {number}: {report['kept']} confirmed by server MD5, {report['uploaded']} uploaded, "
                  f"{len(report['failed'])} failed")
            if not report["failed"]:
                return True
            if number < rounds:
                time.sleep(min(30, 2 ** number))
        if report["failed"]:
            print(f"Not on Drive yet, originals are in {self.local}. Download them before closing this session:")
            print("from google.colab import files")
            for name, reason in report["failed"].items():
                print(f"files.download({str(self.local / name)!r})  # {reason}")
        return False

    def has(self, relative):
        """Does a file exist in the run folder, by the server's listing?"""
        self.inventory.reset_errors()
        relative = Path(relative)
        folder = self._folder(relative.parent, create=False)
        return folder is not None and any(item["name"] == relative.name for item in self.inventory.children(folder))

    def fetch(self, relative):
        """Local path of a run file; downloaded by ID and checked by MD5 unless already here."""
        self.inventory.reset_errors()
        relative = Path(relative)
        local = self.local / relative
        folder = self._folder(relative.parent, create=False)
        found = [] if folder is None else [i for i in self.inventory.children(folder)
                                          if i["name"] == relative.name and i.get("md5Checksum")]
        if not found:
            raise FileNotFoundError(f"{relative.as_posix()} is not in this run folder on Drive")
        item = _newest(found)
        if local.exists() and self._digest(local) == item["md5Checksum"]:
            return local
        local.parent.mkdir(parents=True, exist_ok=True)
        partial = local.with_name(local.name + ".partial")
        problem, attempts = None, 0
        for attempt in range(3):
            attempts = attempt + 1
            try:
                _download(self.api, item["id"], partial)
                if file_md5(partial) == item["md5Checksum"]:
                    os.replace(partial, local)
                    return local
                problem = "the downloaded file has another MD5"
            except Exception as error:  # noqa: BLE001 - retried, then raised below
                problem = error
            if partial.exists():
                partial.unlink()
            if _quota_refusal(problem):
                break  # the request already waited QUOTA_PATIENCE s for the quota
            _sleep(3 * attempts)
        raise OSError(f"Could not download {relative.as_posix()} after {attempts} attempt(s): {problem}")

    def trash(self, relative):
        """Move one run file to Drive's trash by ID (EXP-2026-029 resume-checkpoint rotation; recoverable from the
        trash). Only a plain file inside this run folder, never a folder; every same-named file of that folder (a fresh
        listing) is trashed. The caller trashes a file only after its successor is confirmed by server MD5. Returns the
        number of files trashed (0 when the server lists none)."""
        self.inventory.reset_errors()
        relative = Path(relative)
        if relative.is_absolute() or ".." in relative.parts or not relative.name:
            raise ValueError("trash takes a file path relative to the run folder")
        folder = self._folder(relative.parent, create=False)
        if folder is None:
            return 0
        found = [item for item in self.inventory.children(folder, refresh=True)
                 if item["name"] == relative.name and item["mimeType"] != FOLDER]
        for item in found:
            _request(_quiet(self.api.files().update(fileId=item["id"], body={"trashed": True},
                                                    supportsAllDrives=True).execute), f"trash {relative.name}")
            self.inventory.forget(folder, item["id"])
        return len(found)

    def fetch_folder(self, relative_dir):
        """Download every file of a run subfolder not yet here; returns how many it holds, 0 if absent."""
        folder = self._folder(relative_dir, create=False)
        if folder is None:
            return 0
        names = sorted({item["name"] for item in self.inventory.children(folder) if item["mimeType"] != FOLDER})
        for name in names:
            self.fetch(Path(relative_dir) / name)
        return len(names)

    def preflight(self):
        """Stop before GPU time if this account cannot use this folder.

        Checks the permission, then does a real create, update, listing, download and
        removal in a temporary subfolder. Raises on any failure. Returns
        ``{"account", "free_gib"}`` for older notebooks. Storage capacity is never
        queried; ``free_gib`` is always None. TEXT3D does not call this legacy probe.
        """
        account, free_gib = "authenticated account", None
        rights = _request(_quiet(self.api.files().get(fileId=self.folder_id, fields="capabilities(canAddChildren)",
                                                      supportsAllDrives=True).execute),
                          "permission check").get("capabilities") or {}
        if not rights.get("canAddChildren"):
            raise PermissionError(f"{account} cannot add files to this run folder: it needs edit permission")
        workspace = self.local / "_preflight"
        workspace.mkdir(parents=True, exist_ok=True)
        try:
            folder = self._folder("_preflight", create=True)
            path = workspace / "check.txt"
            path.write_text("preflight write", encoding="utf-8")
            response = self._upload(path, path.name, folder, None)
            self.inventory.remember(folder, response)
            created = [item for item in self.inventory.children(folder) if item["name"] == path.name]
            if len(created) != 1:
                raise OSError(f"Expected 1 test file on Drive, the server lists {len(created)}")
            path.write_text("preflight update, another size", encoding="utf-8")
            response = self._upload(path, path.name, folder, created[0]["id"])
            self.inventory.remember(folder, response)
            expected = self._digest(path)
            path.unlink()
            if file_md5(self.fetch("_preflight/check.txt")) != expected:
                raise OSError("The test file read back from Drive differs")
            _request(_quiet(self.api.files().update(fileId=folder, body={"trashed": True},
                                                    supportsAllDrives=True).execute), "preflight cleanup")
            self._folders.pop(("_preflight",), None)
            self.inventory.forget(self.folder_id, folder)
        finally:
            shutil.rmtree(workspace, ignore_errors=True)
        return {"account": account, "free_gib": free_gib}
