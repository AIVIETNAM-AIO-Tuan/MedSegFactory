"""In-place twin backup: every file of another account gets a copy owned by this account at the same path (2026-11-30).

A file or folder belongs to the account that created it, and it disappears with that account. The Colab runs of this
project (EXP-2026-007, -008, -010, ...) were written by an account other than the one that owns ``RHUH-GBM``, and
``stage5_runs/r2`` is already gone (the Drive inventory of 2026-11-30). Adapted from the researcher's twin backup of
another project, with these rules:

- Durable means owned by the account running this. Each root (``RHUH-GBM``, ``LUMIERE_derived``) must be owned by it,
  else the run stops before doing anything.
- The tree is walked from each root. Same-named folders at one path are read together (every owner). For each such
  path there is one durable folder: the folder itself when this account owns it, else a twin with the same name next to
  it, owned by this account. Each file (by name and MD5) must have a durable copy in that folder. A missing one is
  copied server side (MD5 checked, the original modification time kept); nothing is downloaded.
- A twin folder carries ``TWIN_MARK`` as its description, and only a marked twin gets its modification time set one
  second before the newest same-named folder. ``drive_api`` follows the
  most recently modified of same-named folders, so notebooks keep reading and writing the originals; if those
  disappear, the twins are the only ones left and are used.
- Nothing of another account is moved, changed or deleted, and nothing of this account is moved: a file this account
  owns inside another account's folder is copied too, so the twin tree is complete.
- Three passes: a plan (read only; it stops if the space is short), the work, and a read-only recheck that counts
  what is still missing and any twin newer than its original.

Printed paths have patient IDs masked; no Drive ID or email address is printed.
"""
import re
import time
from datetime import datetime, timedelta, timezone

from .drive_api import FOLDER, RETRIES, SHORTCUT, follow_path

FIELDS = "nextPageToken, files(id,name,mimeType,md5Checksum,size,modifiedTime,ownedByMe,description)"
SKIP = r"_preflight"  # file or folder names never copied: DriveRun.preflight's scratch folder
TWIN_MARK = "Twin backup (rhuh_synthesis.drive_twin_backup): copies owned by this account of the same-named folder beside it"
_ID = re.compile(r"RHUH-\d{4}|Patient-\d{3}|PatientID_\d+")


def masked(text):
    return _ID.sub("<id>", str(text))


def second_before(modified):
    """An RFC 3339 Drive time (``2026-11-30T10:00:00.000Z``) one second earlier, in the same format, so that string
    comparison orders it as ``drive_api`` does."""
    pattern = "%Y-%m-%dT%H:%M:%S.%f%z" if "." in modified else "%Y-%m-%dT%H:%M:%S%z"
    moment = datetime.strptime(modified.replace("Z", "+0000"), pattern) - timedelta(seconds=1)
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def _inside(api, parent):
    found, token = [], None
    while True:
        page = api.files().list(q=f"'{parent}' in parents and trashed = false", pageSize=1000, pageToken=token,
                                includeItemsFromAllDrives=True, supportsAllDrives=True,
                                fields=FIELDS).execute(num_retries=RETRIES)
        for item in page.get("files", []):
            item["_parent"] = parent
            found.append(item)
        token = page.get("nextPageToken")
        if not token:
            return found


class _Pass:
    def __init__(self, api, act, skip, say):
        self.api, self.act, self.skip, self.say = api, act, re.compile(skip), say
        self.count = dict(create=0, copy=0, bytes=0, present=0, dated=0, date_failed=0, shortcuts=0)
        self.errors, self.twins, self.by_top, self.top = [], [], {}, None
        self.planned, self.done, self.started, self.last = 0, 0, time.time(), time.time()

    def add(self, key, value=1):
        self.count[key] += value
        row = self.by_top.setdefault(self.top, dict(create=0, copy=0, bytes=0, present=0))
        if key in row:
            row[key] += value

    def tick(self):
        self.done += 1
        if self.act and time.time() - self.last > 60:
            self.last = time.time()
            self.say(f"  ... {self.done:,} / {self.planned:,} steps | copied {self.count['bytes'] / 2**30:.2f} GB | "
                     f"{(time.time() - self.started) / 60:.1f} min")

    def error(self, path, name, problem):
        self.errors.append(masked(f"{'/'.join(path + (name,))}: {type(problem).__name__} {str(problem)[:150]}"))


def _set_time(api, item_id, modified):
    reply = api.files().update(fileId=item_id, body={"modifiedTime": modified}, fields="id,modifiedTime",
                               supportsAllDrives=True).execute(num_retries=RETRIES)
    return reply.get("modifiedTime") == modified


def _copy(api, source, target_id):
    """Server-side copy with the original modification time; a copy whose MD5 differs is trashed (it is ours)."""
    reply = api.files().copy(fileId=source["id"], body={"name": source["name"], "parents": [target_id],
                                                        "modifiedTime": source["modifiedTime"]},
                             fields="id,md5Checksum,size,modifiedTime", supportsAllDrives=True).execute(num_retries=RETRIES)
    if source.get("md5Checksum") and reply.get("md5Checksum") != source["md5Checksum"]:
        api.files().update(fileId=reply["id"], body={"trashed": True}, fields="id",
                           supportsAllDrives=True).execute(num_retries=RETRIES)
        raise ValueError("the copy's MD5 differs from the original (being rewritten?): copy removed, the next run retries")
    return reply


def _sync(p, path, group, target):
    """``group``: every folder at logical ``path`` (all owners); ``target``: the durable folder of this path, or None
    when it does not exist yet (only while planning)."""
    api, target_id = p.api, (target or {}).get("id")
    children = [child for folder in group for child in _inside(api, folder["id"])]
    files = [c for c in children if c["mimeType"] not in (FOLDER, SHORTCUT) and not p.skip.fullmatch(c["name"])]
    p.add("shortcuts", sum(c["mimeType"] == SHORTCUT for c in children))
    by_key = {}
    for item in files:
        by_key.setdefault((item["name"], item.get("md5Checksum")), []).append(item)
    for (name, _), items in sorted(by_key.items(), key=lambda kv: (kv[0][0], kv[0][1] or "")):
        try:
            if any(i["_parent"] == target_id and i.get("ownedByMe") for i in items):
                p.add("present")
                continue
            source = max(items, key=lambda i: i["modifiedTime"])
            if p.act:
                _copy(api, source, target_id)
            p.add("copy")
            p.add("bytes", int(source.get("size") or 0))
            p.tick()
        except Exception as problem:  # noqa: BLE001 - recorded and reported, the walk goes on
            p.error(path, name, problem)
    folders = {}
    for child in children:
        if child["mimeType"] == FOLDER and not p.skip.fullmatch(child["name"]):
            folders.setdefault(child["name"], []).append(child)
    for name, same in sorted(folders.items()):
        if len(path) == 2:  # the plan is summed per folder two levels below a root (RHUH-GBM/synthesis/EXP-...)
            p.top = "/".join(path + (name,))
        try:
            mine = [c for c in same if c["_parent"] == target_id and c.get("ownedByMe")]
            # an original this account owns comes first; else its marked twin
            durable = min(mine, key=lambda c: (c.get("description") == TWIN_MARK, c["modifiedTime"])) if mine else None
            if durable is None:
                if p.act:
                    durable = api.files().create(body={"name": name, "mimeType": FOLDER, "parents": [target_id],
                                                       "description": TWIN_MARK},
                                                 fields="id,name,modifiedTime,ownedByMe,description",
                                                 supportsAllDrives=True).execute(num_retries=RETRIES)
                    durable["_parent"] = target_id
                p.add("create")
                p.tick()
            group_next = same if durable is None or any(c["id"] == durable["id"] for c in same) else same + [durable]
            _sync(p, path + (name,), group_next, durable)
            others = [c["modifiedTime"] for c in same if durable is None or c["id"] != durable["id"]]
            if durable is not None and others and durable.get("description") == TWIN_MARK:
                p.twins.append((path + (name,), durable["id"], others))
                if p.act:
                    now = api.files().get(fileId=durable["id"], fields="modifiedTime",
                                          supportsAllDrives=True).execute(num_retries=RETRIES)["modifiedTime"]
                    if now >= max(others):
                        p.add("dated" if _set_time(api, durable["id"], second_before(max(others))) else "date_failed")
        except Exception as problem:  # noqa: BLE001
            p.error(path, name, problem)
        if len(path) == 2:
            p.top = None


def _roots(api, roots):
    """``{root name: folder item}`` for the roots this account can see; refuses a root it does not own."""
    out = {}
    for names in roots:
        folder_id = follow_path(api, names)
        if folder_id is None:
            continue
        item = api.files().get(fileId=folder_id, fields="id,name,modifiedTime,ownedByMe",
                               supportsAllDrives=True).execute(num_retries=RETRIES)
        out["/".join(names)] = dict(item, _parent=None)
    return out


def twin_backup(api, roots, *, plan_only=False, skip=SKIP, say=print):
    """One run: ownership of the roots, the plan (read only), the space check, the work unless ``plan_only``, and the
    recheck. Returns the counts."""
    found = _roots(api, roots)
    say("ownership: " + " | ".join(f"{name}: {'this account' if item.get('ownedByMe') else 'ANOTHER account'}"
                                   for name, item in found.items())
        + ("" if len(found) == len(roots) else f" | not found: {[ '/'.join(r) for r in roots if '/'.join(r) not in found]}"))
    foreign = [name for name, item in found.items() if not item.get("ownedByMe")]
    assert found, "No root folder is visible to this account: stop and report"
    assert not foreign, (f"{foreign} belong to another account: twins inside them would disappear with it. Run this with "
                         "the account that owns them; stop and report if it does")

    def one_pass(act, planned=0):
        p = _Pass(api, act, skip, say)
        p.planned = planned
        for item in found.values():
            _sync(p, (item["name"],), [item], item)
        return p

    plan = one_pass(False)
    quota = (api.about().get(fields="storageQuota").execute(num_retries=RETRIES).get("storageQuota") or {})
    free = int(quota["limit"]) - int(quota.get("usage") or 0) if quota.get("limit") else None
    need = plan.count["bytes"]
    say(f"PLAN: create {plan.count['create']:,} twin folders | copy {plan.count['copy']:,} files, {need / 2**30:.2f} GB | "
        f"already durable {plan.count['present']:,} files | shortcuts skipped {plan.count['shortcuts']} | free "
        + ("unlimited" if free is None else f"{free / 2**30:.2f} GB"))
    for top, row in sorted(plan.by_top.items(), key=lambda kv: str(kv[0])):
        if row["create"] or row["copy"]:
            say(masked(f"  {top or '(files at a root)'}: create {row['create']} | copy {row['copy']} files "
                       f"{row['bytes'] / 2**30:.2f} GB | already durable {row['present']}"))
    for line in plan.errors[:20]:
        say("  !! " + line)
    out = {"plan": plan.count, "plan_errors": plan.errors, "free_bytes": free}
    if plan_only:
        say("=> PLAN_ONLY = True: nothing done. Set PLAN_ONLY = False and run this cell again to back up.")
        return out
    assert free is None or need <= free, "Not enough free space on this account: nothing was done. Free space and rerun"
    work = one_pass(True, plan.count["create"] + plan.count["copy"])
    say(f"DONE: created {work.count['create']:,} folders | copied {work.count['copy']:,} files, "
        f"{work.count['bytes'] / 2**30:.2f} GB | twin times set {work.count['dated']:,} (failed {work.count['date_failed']}) "
        f"| errors {len(work.errors)} | {(time.time() - work.started) / 60:.1f} min")
    for line in work.errors[:30]:
        say("  !! " + line)
    again = one_pass(False)
    missing = again.count["create"] + again.count["copy"]
    newer = sum(1 for _, twin_id, others in again.twins
                if api.files().get(fileId=twin_id, fields="modifiedTime",
                                   supportsAllDrives=True).execute(num_retries=RETRIES)["modifiedTime"] >= max(others))
    complete = not missing and not newer and not work.errors
    say(f"=> RECHECK: still missing {missing} (folders {again.count['create']}, files {again.count['copy']}) | twin folders "
        f"{len(again.twins)}, newer than their original {newer}"
        + (" -> COMPLETE: every file has a copy owned by this account at the same path; notebooks still use the originals"
           if complete else " -> NOT COMPLETE: run this cell again; if it stays, send the output"))
    out.update(done=work.count, errors=work.errors, missing=missing, twins=len(again.twins), twins_newer=newer,
               complete=complete)
    return out


__all__ = ["SKIP", "TWIN_MARK", "masked", "second_before", "twin_backup"]
