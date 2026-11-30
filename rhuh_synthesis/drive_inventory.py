"""Inventory of the project's files on Drive, after the researcher lost some runs (2026-11-30).

Read only: nothing on Drive is written, moved, restored or deleted. For each expected item (``ITEMS``) it reports:

- whether its folder resolves through the Drive API (shortcuts followed), and same-named duplicates on its path, since
  a newer empty folder can hide an older full one;
- its file count and size, and how many files this account owns (files created by another account disappear with
  that account);
- whether each write-once record (``X.json`` beside ``X.json.sha256``) matches its sidecar, and whether the digests
  the cards recorded are among them;
- on request, whether a weight file matches the SHA-256 in its training record;
- for export folders, counts against the frozen split, never names.

A trash search lists lost run folders and files that can still be restored by hand. ``plan`` turns the findings into
ordered actions: restore from the trash, re-upload a laptop backup, re-run, or nothing (history). No patient ID,
email address or export file name is printed.
"""
import hashlib
import json
import tempfile
from pathlib import Path

from . import drive_api
from .drive_api import FOLDER, RETRIES, SHORTCUT, _quoted

FIELDS = "nextPageToken, files(id,name,mimeType,md5Checksum,size,modifiedTime,ownedByMe,shortcutDetails)"
RHUH = ("RHUH-GBM", "synthesis")
ROLES = ("input", "later", "history")
LAPTOP = "laptop backup under data/RHUH-GBM/"

# role "input": read by session 0 or E4; "later": by part 1's session 3; "history": results already in the cards.
ITEMS = [
    {"key": "rhuh_split", "base": RHUH, "path": ("EXP-2026-001", "split"), "role": "input",
     "required": ["split.json"], "laptop": LAPTOP + "synthesis/EXP-2026-001/split/"},
    {"key": "rhuh_policy", "base": RHUH, "path": ("EXP-2026-001", "registration_policy"), "role": "input",
     "required": ["acceptance_policy_v1.json"], "laptop": LAPTOP + "synthesis/EXP-2026-001/registration_policy/"},
    {"key": "rhuh_manifest", "base": RHUH, "path": ("EXP-2026-001", "manifest"), "role": "input",
     "required": ["case_manifest.json"], "laptop": LAPTOP + "synthesis/EXP-2026-001/manifest/"},
    {"key": "rhuh_exports", "base": RHUH, "path": ("EXP-2026-001", "export_v1"), "role": "input", "special": "rhuh_exports",
     "laptop": LAPTOP + "synthesis/EXP-2026-001/export_v1/ (train, train_r2, val)"},
    {"key": "rhuh_release", "base": ("RHUH-GBM",), "path": ("PKG - RHUH-GBM-nii-v1", "RHUH-GBM_nii_v1"), "role": "input",
     "special": "rhuh_release", "expected_nifti": 720, "laptop": LAPTOP + "PKG - RHUH-GBM-nii-v1/"},
    {"key": "E0_r2", "base": RHUH, "path": ("EXP-2026-001", "stage5_runs", "r2"), "role": "input",
     "required": ["record.json"], "digests": ["69d05aff6862"], "weights_record": "record.json",
     "laptop": LAPTOP + "synthesis/EXP-2026-001/stage5/stage5_runs/r2/ (record and weights)"},
    {"key": "K1_r1", "base": RHUH, "path": ("EXP-2026-010", "train", "K1_r1"), "role": "input",
     "required": ["record.json"], "digests": ["365501817fb0"], "weights_record": "record.json", "expected_files": 4},
    {"key": "test_r1", "base": RHUH, "path": ("EXP-2026-010", "test", "test_r1"), "role": "input",
     "required": ["k1_test_record.json"], "digests": ["560967d23cf7"], "expected_files": 2},
    {"key": "lumiere_r2", "base": (), "path": ("LUMIERE_derived", "EXP-2026-005", "r2"), "role": "input",
     "required": ["outputs/run.json", "outputs/split.json", "outputs/registration_qc.csv", "outputs/summary.json"],
     "special": "lumiere_exports"},
    {"key": "lumiere_raw", "base": (), "path": ("LUMIERE",), "role": "input", "special": "lumiere_raw"},
    {"key": "eval_E0_r1", "base": RHUH, "path": ("EXP-2026-007", "eval", "eval_E0_r1"), "role": "later",
     "required": ["e_eval_record.json"], "expected_files": 32},
    {"key": "eval_E0s_r1", "base": RHUH, "path": ("EXP-2026-007", "eval", "eval_E0s_r1"), "role": "later",
     "required": ["e_eval_record.json"], "digests": ["1e584fd88df4"], "expected_files": 32},
    {"key": "E0s_r1", "base": RHUH, "path": ("EXP-2026-007", "train", "E0s_r1"), "role": "later",
     "required": ["record.json"], "digests": ["49d478e0dc03"], "weights_record": "record.json", "expected_files": 4},
    {"key": "E3m_r1", "base": RHUH, "path": ("EXP-2026-007", "train", "E3m_r1"), "role": "history",
     "required": ["record.json"], "digests": ["1e0d41faace2"], "weights_record": "record.json", "expected_files": 4},
    {"key": "eval_E3m_r1", "base": RHUH, "path": ("EXP-2026-007", "eval", "eval_E3m_r1"), "role": "history",
     "required": ["e_eval_record.json"], "digests": ["9f952fbd9409"], "expected_files": 32},
    {"key": "eval_K1_r1", "base": RHUH, "path": ("EXP-2026-010", "eval", "eval_K1_r1"), "role": "history",
     "required": ["e_eval_record.json", "k1_decision.json"], "digests": ["cef850bfe128", "8debb1195bd2"],
     "expected_files": 55},
    {"key": "d2_r3", "base": RHUH, "path": ("EXP-2026-008", "d2", "d2_r3"), "role": "history",
     "required": ["d2_record.json"], "digests": ["af4a4e60151c"], "expected_files": 40},
    {"key": "d2_r2", "base": RHUH, "path": ("EXP-2026-008", "d2", "d2_r2"), "role": "history",
     "required": ["d2_record.json"], "digests": ["3d36cbeb6f70"], "expected_files": 40},
    {"key": "c4_lumiere_v1", "base": (), "path": ("LUMIERE_derived", "EXP-2026-008", "c4_lumiere_v1"), "role": "history",
     "digests": ["8c3fca26ae17"]},
    {"key": "c4_lumiere_regions_v1", "base": (), "path": ("LUMIERE_derived", "EXP-2026-008", "c4_lumiere_regions_v1"),
     "role": "history", "digests": ["f8f7e3377cfb"]},
    {"key": "c4_lumiere_signals_v1", "base": (), "path": ("LUMIERE_derived", "EXP-2026-008", "c4_lumiere_signals_v1"),
     "role": "history", "digests": ["c6712903cabc"]},
    {"key": "c4_lumiere_wall_v1", "base": (), "path": ("LUMIERE_derived", "EXP-2026-008", "c4_lumiere_wall_v1"),
     "role": "history", "digests": ["dafbe0bf0a88"]},
    {"key": "c4_lumiere_level_v1", "base": (), "path": ("LUMIERE_derived", "EXP-2026-008", "c4_lumiere_level_v1"),
     "role": "history", "digests": ["1b4b7ba6a689"]},
    {"key": "lumiere_r1", "base": (), "path": ("LUMIERE_derived", "EXP-2026-005", "r1"), "role": "history"},
    {"key": "stage4", "base": RHUH, "path": ("EXP-2026-001", "stage4"), "role": "history",
     "laptop": LAPTOP + "synthesis/EXP-2026-001/stage4/ (r1 to r4)"},
    {"key": "text_control_captions", "base": RHUH, "path": ("EXP-2026-001", "text_control_captions"), "role": "history",
     "laptop": LAPTOP + "synthesis/EXP-2026-001/text_control_captions/r1/"},
]

# What to do when an item is lost (restoring from the trash comes first whenever the trash holds it).
IF_LOST = {
    "rhuh_split": "re-upload the laptop backup (no re-run)",
    "rhuh_policy": "re-upload the laptop backup (no re-run)",
    "rhuh_manifest": "re-upload the laptop backup (no re-run)",
    "rhuh_exports": "re-upload the laptop backup of export_v1 (no re-run)",
    "rhuh_release": "re-upload the laptop copy of the processed release (no re-run)",
    "E0_r2": "re-upload the laptop backup of r2's record and weights (no re-run)",
    "K1_r1": "retrain K1 (RHUH_GBM_Colab_k1_train.ipynb, new tag K1_r2), then rerun its primary test before session 0",
    "test_r1": ("session 0's replay needs it: rerun the K1 test (RHUH_GBM_Colab_k1_test.ipynb, new tag), or rebuild "
                "arm B's reference from the laptop's saved test output (needs the researcher's approval)"),
    "lumiere_r2": "rerun the LUMIERE export (LUMIERE_Colab_export_r2.ipynb, CPU, new tag); needs the raw LUMIERE data",
    "lumiere_raw": "needed only to re-export LUMIERE: download the release again from Figshare",
    "eval_E0_r1": "needed only by part 1's session 3: rerun E0's E-eval then",
    "eval_E0s_r1": "needed only by part 1's session 3: rerun E0s's E-eval then (it needs E0s_r1's weights)",
    "E0s_r1": "needed only to rerun E0s's E-eval: retrain E0s then",
}
HISTORY = "no rerun: the result is recorded in its card"
TRASH_NAMES = ("K1_r1", "test_r1", "eval_K1_r1", "eval_E0_r1", "eval_E0s_r1", "eval_E3m_r1", "E0s_r1", "E3m_r1",
               "d2_r1", "d2_r2", "d2_r3", "stage5_runs", "export_v1", "LUMIERE_derived", "EXP-2026-005", "EXP-2026-007",
               "EXP-2026-008", "EXP-2026-010", "c4_lumiere_v1", "c4_lumiere_regions_v1", "c4_lumiere_signals_v1",
               "c4_lumiere_wall_v1", "c4_lumiere_level_v1", "unet_step001000.pt", "k1_test_record.json",
               "e_eval_record.json")


# ------------------------------------------------------------------------------------------------ Drive ----

def listing(api, query):
    """Every item matching a Drive query, page by page."""
    found, token = [], None
    while True:
        page = api.files().list(q=query, pageSize=1000, pageToken=token, includeItemsFromAllDrives=True,
                                supportsAllDrives=True, fields=FIELDS).execute(num_retries=RETRIES)
        found += page.get("files", [])
        token = page.get("nextPageToken")
        if not token:
            return found


def inside(api, parent):
    return listing(api, f"'{parent}' in parents and trashed = false")


def _folder_target(item):
    details = item.get("shortcutDetails") or {}
    if item["mimeType"] == FOLDER:
        return item["id"]
    if item["mimeType"] == SHORTCUT and details.get("targetMimeType") == FOLDER:
        return details["targetId"]
    return None


def resolve(api, names, root="root"):
    """``(folder ID or None, duplicates)`` at ``names`` from ``root``, through folder shortcuts.

    Like ``drive_api.follow_path``: the most recently modified of same-named folders wins, and a first name absent
    from MyDrive is looked up among folders shared with this account. ``duplicates`` lists ``(depth, name, count)``
    wherever more than one candidate exists.
    """
    current, duplicates = root, []
    for depth, name in enumerate(names):
        items = listing(api, f"'{current}' in parents and name = '{_quoted(name)}' and trashed = false")
        options = [(item.get("modifiedTime", ""), _folder_target(item)) for item in items if _folder_target(item)]
        if not options and depth == 0 and root == "root":
            shared = listing(api, f"name = '{_quoted(name)}' and mimeType = '{FOLDER}' and trashed = false")
            options = [(item.get("modifiedTime", ""), item["id"]) for item in shared]
        if not options:
            return None, duplicates
        if len(options) > 1:
            duplicates.append((depth, name, len(options)))
        current = max(options)[1]
    return current, duplicates


def walk(api, folder, *, max_depth=6, prefix=""):
    """Files under ``folder`` as ``{relative path: item}``; folder shortcuts inside are not followed."""
    out = {}
    for item in inside(api, folder):
        path = f"{prefix}{item['name']}"
        if item["mimeType"] == FOLDER:
            if max_depth > 0:
                out.update(walk(api, item["id"], max_depth=max_depth - 1, prefix=path + "/"))
        else:
            out[path] = item
    return out


def fetch_bytes(api, file_id, tmp_dir=None):
    """The content of one (small) file, downloaded by ID."""
    with tempfile.TemporaryDirectory(dir=tmp_dir) as folder:
        path = Path(folder) / "file"
        drive_api._download(api, file_id, path)  # by attribute, so tests can replace it
        return path.read_bytes()


def sha256_on_drive(api, file_id, tmp_dir=None):
    """SHA-256 of a (large) file, downloaded by ID to a temporary file that is then removed."""
    with tempfile.TemporaryDirectory(dir=tmp_dir) as folder:
        path = Path(folder) / "file"
        drive_api._download(api, file_id, path)  # by attribute, so tests can replace it
        digest = hashlib.sha256()
        with open(path, "rb") as stream:
            for block in iter(lambda: stream.read(1 << 22), b""):
                digest.update(block)
        return digest.hexdigest()


# --------------------------------------------------------------------------------------------- checks ----

def check_records(api, files, tmp_dir=None):
    """Each ``X.json`` beside ``X.json.sha256``: ``{path: {"ok", "sha256"}}``. The sidecar holds the digest of the
    canonical text that ``manifest.write_once_json`` wrote, which is the file's content."""
    out = {}
    for path, item in sorted(files.items()):
        sidecar = files.get(path + ".sha256")
        if not path.endswith(".json") or sidecar is None:
            continue
        digest = hashlib.sha256(fetch_bytes(api, item["id"], tmp_dir)).hexdigest()
        stated = fetch_bytes(api, sidecar["id"], tmp_dir).decode("utf-8").split()[0]
        out[path] = {"ok": digest == stated, "sha256": digest}
    return out


def check_weights(api, files, record_path, *, verify, tmp_dir=None):
    """The weight file named in a training record: present, its size, and (if ``verify``) its SHA-256."""
    if record_path not in files:
        return {"status": "no record"}
    record = json.loads(fetch_bytes(api, files[record_path]["id"], tmp_dir))
    weights = record.get("weights") or {}
    name = weights.get("file")
    folder = record_path.rsplit("/", 1)[0] + "/" if "/" in record_path else ""
    item = files.get(folder + name) if name else None
    if item is None:
        return {"status": "missing", "expected_sha256": (weights.get("sha256") or "")[:12]}
    out = {"status": "present", "gib": round(int(item.get("size", 0)) / 2**30, 3),
           "expected_sha256": (weights.get("sha256") or "")[:12]}
    if verify:
        digest = sha256_on_drive(api, item["id"], tmp_dir)
        out.update(status="verified" if digest == weights.get("sha256") else "MISMATCH", sha256=digest[:12])
    return out


def rhuh_export_counts(api, export_folder, split, policy, tmp_dir=None):
    """Accepted training members with an export in ``train`` or ``train_r2``, and validation exports and their
    accepted sidecars, as counts. No name is returned."""
    from .e_series import rhuh_training_members

    members = set(rhuh_training_members(split, policy))
    files = walk(api, export_folder, max_depth=1)
    train = {Path(p).stem for p in files if p.split("/")[0] in ("train", "train_r2") and p.endswith(".npz")}
    val_patients = set(split["roles"]["val"]["patients"])
    val = {Path(p).stem: item for p, item in files.items() if p.startswith("val/") and p.endswith(".npz")}
    accepted = 0
    for stem in val:
        sidecar = files.get(f"val/{stem}.json")
        if sidecar is not None and json.loads(fetch_bytes(api, sidecar["id"], tmp_dir)).get("acceptance") == "accept":
            accepted += 1
    return {"training_members": len(members), "training_exports_found": len(members & train),
            "validation_patients": len(val_patients), "validation_exports_found": len(set(val) & val_patients),
            "validation_accepted": accepted}


def lumiere_export_counts(api, files, tmp_dir=None):
    """r2's training and development exports and the development sidecars marked accepted, as counts."""
    counts = {}
    for role in ("train", "development"):
        stems = [Path(p).stem for p in files if p.startswith(f"outputs/export/{role}/") and p.endswith(".npz")]
        counts[f"{role}_exports"] = len(stems)
        if role == "development":
            accepted = 0
            for stem in stems:
                sidecar = files.get(f"outputs/export/development/{stem}.json")
                if sidecar is not None and json.loads(fetch_bytes(api, sidecar["id"], tmp_dir)).get("acceptance") == "accept":
                    accepted += 1
            counts["development_accepted"] = accepted
    return counts


def release_counts(api, folder):
    """Patient folders and NIfTI files of the processed RHUH release (two levels below each patient)."""
    patients = [item for item in inside(api, folder) if item["mimeType"] == FOLDER]
    nifti = sum(sum(path.endswith(".nii.gz") for path in walk(api, item["id"], max_depth=2)) for item in patients)
    return {"patient_folders": len(patients), "nifti_files": nifti}


def lumiere_raw_counts(api, folder):
    imaging, _ = resolve(api, ("MRI_data_and_auto_segmentation", "Imaging"), root=folder)
    remask, _ = resolve(api, ("re-mask images",), root=folder)
    count = lambda f: None if f is None else sum(item["mimeType"] == FOLDER for item in inside(api, f))
    return {"imaging_patient_folders": count(imaging), "remask_patient_folders": count(remask)}


def check_item(api, item, bases, *, verify_weights, tmp_dir=None, context=None):
    """The findings for one item of ``ITEMS``. ``bases`` maps a base tuple to its folder ID (or None)."""
    base_id = bases.get(item["base"])
    out = {"key": item["key"], "role": item["role"], "path": "/".join(item["base"] + item["path"])}
    if base_id is None:
        return dict(out, status="BASE NOT FOUND")
    folder, duplicates = resolve(api, item["path"], root=base_id)
    out["duplicates"] = [f"{name} x{count}" for _, name, count in duplicates]
    if folder is None:
        return dict(out, status="MISSING")
    special = item.get("special")
    if special == "rhuh_release":
        out["counts"] = release_counts(api, folder)
        complete = out["counts"]["nifti_files"] >= item["expected_nifti"]
        return dict(out, status="OK" if complete else "INCOMPLETE")
    if special == "lumiere_raw":
        out["counts"] = lumiere_raw_counts(api, folder)
        complete = out["counts"]["imaging_patient_folders"] is not None
        return dict(out, status="OK" if complete else "INCOMPLETE")
    if special == "rhuh_exports":
        ctx = context or {}
        if "split" not in ctx or "policy" not in ctx:
            return dict(out, status="UNCHECKED", reason="the split or the policy is missing")
        counts = rhuh_export_counts(api, folder, ctx["split"], ctx["policy"], tmp_dir)
        out["counts"] = counts
        complete = (counts["training_exports_found"] == counts["training_members"]
                    and counts["validation_exports_found"] == counts["validation_patients"])
        return dict(out, status="OK" if complete else "INCOMPLETE")
    files = walk(api, folder)
    out["files"] = len(files)
    out["gib"] = round(sum(int(f.get("size", 0)) for f in files.values()) / 2**30, 3)
    out["owned_by_this_account"] = sum(bool(f.get("ownedByMe")) for f in files.values())
    records = check_records(api, files, tmp_dir)
    out["records_ok"] = sum(r["ok"] for r in records.values())
    out["records_bad"] = sorted(p for p, r in records.items() if not r["ok"])
    found = {r["sha256"][:12] for r in records.values() if r["ok"]}
    out["known_digests_found"] = [d for d in item.get("digests", []) if d in found]
    out["known_digests_missing"] = [d for d in item.get("digests", []) if d not in found]
    out["required_missing"] = [name for name in item.get("required", []) if name not in files]
    if item.get("weights_record"):
        out["weights"] = check_weights(api, files, item["weights_record"], verify=verify_weights, tmp_dir=tmp_dir)
    if special == "lumiere_exports":
        out["counts"] = lumiere_export_counts(api, files, tmp_dir)
    expected = item.get("expected_files")
    problems = (out["records_bad"] or out["known_digests_missing"] or out["required_missing"]
                or (expected is not None and out["files"] < expected)
                or out.get("weights", {}).get("status") in ("missing", "MISMATCH", "no record"))
    out["status"] = "OK" if not problems else ("EMPTY" if not files else "INCOMPLETE")
    return out


def trash_search(api, names=TRASH_NAMES):
    """Trashed items with the project's distinctive names: ``{name: {"count", "newest", "owned_by_this_account"}}``."""
    out = {}
    for name in names:
        items = listing(api, f"name = '{_quoted(name)}' and trashed = true")
        if items:
            out[name] = {"count": len(items), "newest": max(i.get("modifiedTime", "") for i in items),
                         "owned_by_this_account": sum(bool(i.get("ownedByMe")) for i in items)}
    return out


# ----------------------------------------------------------------------------------------------- report ----

def problems_of(row):
    """What is wrong with a partly present item, in a few words (no file or patient name beyond record names)."""
    parts = []
    if row.get("required_missing"):
        parts.append(f"missing {row['required_missing']}")
    if row.get("records_bad"):
        parts.append(f"{len(row['records_bad'])} record(s) differ from their .sha256")
    if row.get("known_digests_missing"):
        parts.append(f"recorded digest(s) {row['known_digests_missing']} not found")
    if row.get("weights", {}).get("status") in ("missing", "MISMATCH", "no record"):
        parts.append(f"weights {row['weights']['status']}")
    if row.get("counts"):
        parts.append(", ".join(f"{k} {v}" for k, v in row["counts"].items()))
    if row.get("reason"):
        parts.append(row["reason"])
    return "; ".join(parts) or f"{row.get('files')} files"


def plan(results, trash):
    """Ordered actions for every item that is not OK. Restoring from the trash comes first when the trash holds an
    item's folder name; then laptop re-uploads; then reruns of inputs; then later needs; history needs nothing.
    A partly present item names what is wrong before the action, since a rerun may not be needed."""
    order = {"input": 0, "later": 1, "history": 2}
    actions = []
    for row in sorted(results, key=lambda r: order[r["role"]]):
        if row["status"] == "OK":
            continue
        name = row["path"].rsplit("/", 1)[-1]
        if name in trash:
            action = f"restore '{name}' from Drive's trash first, then rerun this inventory"
        elif row["status"] == "UNCHECKED":
            action = f"not checked ({row.get('reason')}): rerun this inventory once they are back"
        elif row["role"] == "history":
            action = HISTORY
        else:
            action = IF_LOST.get(row["key"], "check by hand")
            if row["status"] == "INCOMPLETE":
                action = f"partly there ({problems_of(row)}); if the rest cannot be recovered: {action}"
        actions.append({"key": row["key"], "role": row["role"], "status": row["status"], "action": action})
    return actions


def table(results):
    """One line per item, without names of files or patients."""
    lines = [f"{'item':24s} {'role':8s} {'status':15s} {'files':>6s} {'GiB':>8s}  details"]
    for r in results:
        details = []
        if r.get("counts"):
            details.append(", ".join(f"{k} {v}" for k, v in r["counts"].items()))
        if r.get("weights"):
            details.append(f"weights {r['weights']['status']}")
        if r.get("required_missing"):
            details.append(f"required missing {r['required_missing']}")
        if r.get("known_digests_missing"):
            details.append(f"recorded digests not found {r['known_digests_missing']}")
        if r.get("records_bad"):
            details.append(f"records not matching their sidecar {len(r['records_bad'])}")
        if r.get("duplicates"):
            details.append(f"same-named folders: {r['duplicates']}")
        files = r.get("files", "")
        gib = r.get("gib", "")
        lines.append(f"{r['key']:24s} {r['role']:8s} {r['status']:15s} {files!s:>6s} {gib!s:>8s}  {'; '.join(details)}")
    return "\n".join(lines)


def run_inventory(api, *, verify_weights=True, tmp_dir=None, progress=None):
    """Every check of the inventory: ``(results, trash, plan)``."""
    say = progress or (lambda *_: None)
    bases = {}
    for item in ITEMS:
        if item["base"] not in bases:
            bases[item["base"]] = resolve(api, item["base"])[0] if item["base"] else "root"
    context = {}
    results = []
    for item in ITEMS:
        row = check_item(api, item, bases, verify_weights=verify_weights and item["role"] != "history",
                         tmp_dir=tmp_dir, context=context)
        if item["key"] in ("rhuh_split", "rhuh_policy") and row["status"] == "OK":
            folder, _ = resolve(api, item["path"], root=bases[item["base"]])
            files = walk(api, folder, max_depth=0)
            name = item["required"][0]
            context["split" if item["key"] == "rhuh_split" else "policy"] = json.loads(
                fetch_bytes(api, files[name]["id"], tmp_dir))
        results.append(row)
        say(f"{item['key']}: {row['status']}")
    trash = trash_search(api)
    return results, trash, plan(results, trash)


__all__ = ["IF_LOST", "ITEMS", "TRASH_NAMES", "check_item", "check_records", "check_weights", "fetch_bytes",
           "lumiere_export_counts", "plan", "release_counts", "resolve", "rhuh_export_counts", "run_inventory",
           "sha256_on_drive", "table", "trash_search", "walk"]
