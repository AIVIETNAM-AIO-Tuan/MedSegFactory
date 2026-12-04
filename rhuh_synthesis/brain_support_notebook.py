"""Standard-library notebook orchestration; scientific work stays in the CLI."""

import importlib
import json
import re
import time
from pathlib import Path


def assert_clone_imports(repo_root):
    """Refuse cached imports from another checkout in a reused notebook kernel."""
    root = Path(repo_root).resolve()
    for name in ("rhuh_synthesis", "rhuh_synthesis.brain_support_notebook", "rhuh_synthesis.brain_support_colab"):
        module = importlib.import_module(name)
        path = Path(module.__file__).resolve()
        if not path.is_relative_to(root):
            raise RuntimeError("Imports resolve outside the pinned clone; restart this runtime: " + name)
    return True


def _safe_component(name):
    if not name or name in (".", "..") or any(char in name for char in ("/", "\\", ":", "\0")):
        raise ValueError("Unsafe remote run artifact name")
    return name


def restore_run(drive_run):
    """Fetch all run descendants through DriveRun, preserving conflicting locals."""
    from .drive_api import FOLDER, children, file_md5

    count = 0
    pending = [(drive_run.folder_id, Path())]
    while pending:
        folder_id, relative = pending.pop()
        names = set()
        for item in children(drive_run.api, folder_id):
            name = _safe_component(item["name"])
            if name in names:
                raise ValueError("Ambiguous duplicate artifacts in the Drive run: " + name)
            names.add(name)
            child = relative / name
            if item["mimeType"] == FOLDER:
                pending.append((item["id"], child))
                continue
            if not item.get("md5Checksum"):
                raise ValueError("Remote artifact has no verifiable server MD5: " + name)
            local = drive_run.local / child
            if local.exists() and file_md5(local) != item["md5Checksum"]:
                raise FileExistsError("Unsynced local artifact differs from Drive; preserve this runtime: " + child.as_posix())
            drive_run.fetch(child)
            count += 1
    return count


def open_output_run(api, local_run, *, base_names, run_names, create_new, commit, source_mode,
                    expect_in_base=("synthesis",)):
    """Create explicitly or restore a run, then confirm its context through Drive."""
    from .drive_api import DriveRun

    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("A full pinned Git commit is required")
    if source_mode not in ("export", "original"):
        raise ValueError("Explicit source mode is required")
    for name in (*base_names, *run_names): _safe_component(name)
    local = Path(local_run).resolve()
    mount = Path("/content/drive").resolve()
    if local == mount or local.is_relative_to(mount):
        raise ValueError("Run outputs must be local, outside the mounted Drive")
    if create_new and local.exists() and any(local.iterdir()):
        raise FileExistsError("Local RUN_TAG already holds artifacts; resume explicitly or choose a new RUN_TAG")
    run = DriveRun.open(api, base_names, run_names, local, expect_in_base=expect_in_base, create=create_new)
    context = {"schema": 1, "git_commit": commit, "source_mode": source_mode,
               "base_names": list(base_names), "run_names": list(run_names)}
    local.mkdir(parents=True, exist_ok=True)
    path = local / "notebook_run.json"
    if not create_new:
        restored = restore_run(run)
        print(f"Restored/verified {restored} run artifacts from Drive by MD5", flush=True)
        if not path.exists():
            raise FileNotFoundError("Existing run lacks its notebook context; do not adopt a different run")
    payload = json.dumps(context, indent=2, sort_keys=True)+"\n"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != context:
        raise ValueError("Existing run code/source-mode context differs; use a new RUN_TAG")
    if not path.exists():
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(payload)
    run.preflight()
    if not run.confirm():
        raise RuntimeError("Drive has not confirmed the run context; preserve local outputs and retry sync")
    return run


def run_phase_and_sync(drive_run, python, repo_root, phase, dataset_root, source_mode="export", *,
                       nifti_root=None, native_root=None, sync_seconds=120.):
    """Stream the isolated phase and back up outputs even if that phase fails."""
    from .brain_support_colab import launch_phase

    last_sync = time.monotonic()

    def emit(message):
        nonlocal last_sync
        print(message, flush=True)
        if time.monotonic()-last_sync >= sync_seconds:
            result = drive_run.sync()
            print(f"Drive sync: {result['uploaded']} uploaded, {len(result['failed'])} pending", flush=True)
            last_sync = time.monotonic()

    try:
        code = launch_phase(python, repo_root, phase, dataset_root, drive_run.local, source_mode,
                            nifti_root=nifti_root, native_root=native_root, say=emit)
    except BaseException:
        try:
            drive_run.sync()
            drive_run.confirm()
        except Exception as error:  # noqa: BLE001 - preserve the original CLI failure
            print("Drive backup also needs retry: " + str(error), flush=True)
        raise
    drive_run.sync()
    if not drive_run.confirm():
        raise RuntimeError("Some outputs lack server MD5 confirmation; keep the runtime open and retry sync")
    return code
