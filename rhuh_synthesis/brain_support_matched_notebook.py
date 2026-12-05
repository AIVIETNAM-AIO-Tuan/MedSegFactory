"""Standard-library orchestration for the saved-support matched-plane review.

Patient arrays are read only by the isolated scientific CLI. This module manages
its subprocess, output backup and presentation of already-saved review figures.
"""

import json
import subprocess
import time
from pathlib import Path


def assert_clone_imports(repo_root):
    """Reject a notebook kernel holding this helper from another checkout."""
    from .brain_support_notebook import assert_clone_imports as check_base

    check_base(repo_root)
    if not Path(__file__).resolve().is_relative_to(Path(repo_root).resolve()):
        raise RuntimeError("Matched-plane helper resolves outside the pinned clone; restart runtime")
    return True


def _validate_paths(drive_run, source_run):
    source, output = Path(source_run).resolve(), Path(drive_run.local).resolve()
    if source == output or source.is_relative_to(output) or output.is_relative_to(source):
        raise ValueError("Saved support input and new review output must be separate directories")
    identity = json.loads((source / "identity_private.json").read_text(encoding="utf-8"))
    context = json.loads((output / "notebook_run.json").read_text(encoding="utf-8"))
    if identity.get("source_mode") != context.get("source_mode"):
        raise ValueError("SOURCE_MODE differs from the saved support run; choose its recorded mode")
    return source, output


def run_and_sync(drive_run, python, repo_root, source_run, *, config_path=None, sync_seconds=120.):
    """Launch the review and confirm its separate output run by server MD5.

    Source-run artifacts are never uploaded or rewritten. If the CLI fails, back
    up the new run's failure records before propagating the original exception.
    """
    from .brain_support_colab import _environment

    # Keep the venv executable path: resolving its symlink would launch the base
    # interpreter and silently bypass the isolated scientific packages on Linux.
    repo, executable = Path(repo_root).resolve(), Path(python).absolute()
    if not repo.is_dir() or not executable.is_file():
        raise FileNotFoundError("Pinned clone or isolated Python backend is unavailable")
    if sync_seconds <= 0:
        raise ValueError("sync_seconds must be positive")
    process = None
    try:
        source, output = _validate_paths(drive_run, source_run)
        command = [str(executable), "-m", "rhuh_synthesis.brain_support_matched",
                   "--source-run", str(source), "--output", str(output)]
        if config_path is not None:
            command.extend(["--config", str(Path(config_path).resolve())])
        process = subprocess.Popen(command, cwd=repo, env=_environment(executable),
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            encoding="utf-8", errors="replace", bufsize=1)
        last_sync = time.monotonic()
        for line in process.stdout:
            print(line.rstrip(), flush=True)
            if time.monotonic() - last_sync >= sync_seconds:
                result = drive_run.sync()
                print(f"Drive sync: {result['uploaded']} uploaded, {len(result['failed'])} pending", flush=True)
                last_sync = time.monotonic()
        code = process.wait()
        if code:
            raise subprocess.CalledProcessError(code, command)
    except BaseException:
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        try:
            drive_run.sync()
            drive_run.confirm()
        except Exception as error:  # noqa: BLE001 - keep the original scientific failure
            print("Drive backup also needs retry: " + str(error), flush=True)
        raise
    finally:
        if process is not None and process.stdout is not None:
            process.stdout.close()
    drive_run.sync()
    if not drive_run.confirm():
        raise RuntimeError("Some review outputs lack server MD5 confirmation; preserve runtime and retry sync")
    return code


def drive_folder_url(drive_run):
    """Exact output location; folder IDs avoid same-name/shortcut ambiguity."""
    from urllib.parse import quote

    folder_id = str(drive_run.folder_id)
    if not folder_id or any(char in folder_id for char in ("/", "\\", "\0")):
        raise ValueError("Invalid Drive output folder ID")
    return "https://drive.google.com/drive/folders/" + quote(folder_id, safe="")


def display_summary(output_dir, *, drive_run=None):
    """Show the saved review narrative; no MRI, metric or split logic lives here."""
    from IPython.display import Markdown, display

    root = Path(output_dir).resolve()
    report = json.loads((root / "report.json").read_text(encoding="utf-8"))
    narrative = root / "REPORT_vi.md"
    if narrative.is_file():
        display(Markdown(narrative.read_text(encoding="utf-8")))
    if drive_run is not None:
        display(Markdown("[Mở đúng folder kết quả trên Drive](" + drive_folder_url(drive_run) + ")"))
    print("Saved reports:", root, flush=True)
    print("Đọc PNG ngay trong cell xem ca; tải gói HTML/ZIP bằng cell delivery bên dưới.", flush=True)
    return report


def export_and_sync(source_run, delivery_run):
    """Package saved figures into an independent Drive run, without MRI reads."""
    from .brain_support_delivery import export_review_package

    try:
        record = export_review_package(source_run, delivery_run.local)
    except BaseException:
        try:
            delivery_run.sync()
            delivery_run.confirm()
        except Exception as error:  # noqa: BLE001 - preserve the original packaging failure
            print("Delivery backup also needs retry: " + str(error), flush=True)
        raise
    delivery_run.sync()
    if not delivery_run.confirm():
        raise RuntimeError("Delivery lacks server MD5 confirmation; keep runtime and retry sync")
    print("Exact delivery folder:", drive_folder_url(delivery_run), flush=True)
    return record


def download_delivery(delivery_dir, *, artifact="images.zip"):
    """Explicit Colab download of the portable ZIP or embedded HTML."""
    if artifact not in ("images.zip", "gallery_standalone.html"):
        raise ValueError("Choose images.zip or gallery_standalone.html")
    from google.colab import files

    root = Path(delivery_dir).resolve()
    path = root / artifact
    if not path.is_file():
        raise FileNotFoundError("Build the portable delivery before downloading")
    files.download(str(path))
    return str(path)


def case_figure_paths(output_dir, case):
    """Find only the selected case's saved PNGs, refusing path traversal."""
    from .brain_support_notebook import _safe_component

    _safe_component(case)
    root = Path(output_dir).resolve()
    folder = (root / "cases" / case).resolve()
    if not folder.is_relative_to(root) or not folder.is_dir():
        raise FileNotFoundError("No saved review case: " + case)
    paths = []
    for name in ("matched_mri.png", "matched_labels.png"):
        path = (folder / name).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Figure resolves outside the review run")
        if path.is_file():
            paths.append(path)
    return paths


def display_case(output_dir, case="T01"):
    """Display saved plain-MRI and label/exclusion views for one case."""
    from IPython.display import Image, display

    paths = case_figure_paths(output_dir, case)
    if not paths:
        print(f"{case}: no completed figures; inspect its record.json and report.json", flush=True)
    for path in paths:
        display(Image(filename=str(path)))
    return [str(path) for path in paths]
