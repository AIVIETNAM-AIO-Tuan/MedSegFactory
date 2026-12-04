"""Standard-library-only bootstrap for the support/ROI Colab notebook.

Scientific code runs in an isolated CPU environment, outside Colab's notebook
kernel. This helper neither clones/checks out Git nor manages patient outputs.
"""

import hashlib
import json
import os
import re
import subprocess
import sys
import venv
from pathlib import Path


def _environment(python=None):
    environment = os.environ.copy()
    # Inherited notebook paths must not inject its scientific packages.
    for key in ("PYTHONPATH", "PYTHONHOME"):
        environment.pop(key, None)
    environment["PYTHONUNBUFFERED"] = "1"
    if python is not None:
        environment["VIRTUAL_ENV"] = str(python.parent.parent)
        environment["PATH"] = str(python.parent) + os.pathsep + environment.get("PATH", "")
    return environment


def _requirements(path):
    if not path.is_file():
        raise FileNotFoundError(f"Pinned CPU requirements are missing: {path}")
    text = path.read_text(encoding="utf-8")
    requirements = [line.strip() for line in text.splitlines() if line.strip() and not line.lstrip().startswith("#")]
    if not requirements or any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*==[A-Za-z0-9_.+!-]+", item)
                               for item in requirements):
        raise ValueError("CPU requirements must contain only exact package==version pins")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def setup_backend(repo_root, backend_dir):
    """Create an isolated no-pip venv; install exact pins via base pip --python.

    Returns its Python executable as a Path. An unchanged managed environment
    can be retried/reused. Changed requirements/base Python need a fresh backend
    directory; unrelated directories and the clone itself are never overwritten.
    No apt, ensurepip, Torch, model download or hardware selection is invoked.
    """
    if sys.version_info < (3, 12):
        raise RuntimeError("The support/ROI backend requires Python >=3.12")
    repo, backend = Path(repo_root).resolve(), Path(backend_dir).resolve()
    if not repo.is_dir():
        raise NotADirectoryError(repo)
    if backend == repo or backend in repo.parents:
        raise ValueError("The backend must be separate from the repository and its ancestors")
    requirements = repo / "requirements-support-roi.txt"
    digest = _requirements(requirements)
    marker = backend / ".support_roi_backend.json"
    identity = {"requirements_sha256": digest, "base_python_version": list(sys.version_info[:2]),
                "system_site_packages": False}
    if backend.exists() and (not backend.is_dir() or any(backend.iterdir())):
        if not marker.is_file():
            raise FileExistsError("Backend directory is not managed by this helper; choose a fresh directory")
        previous = json.loads(marker.read_text(encoding="utf-8"))
        if any(previous.get(key) != value for key, value in identity.items()):
            raise FileExistsError("Backend pins/Python changed; choose a fresh backend directory")
    backend.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps(dict(identity, status="PREPARING"), indent=2) + "\n", encoding="utf-8")
    venv.EnvBuilder(with_pip=False, system_site_packages=False, clear=False).create(backend)
    python = backend / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.is_file():
        raise RuntimeError("The no-pip backend did not create a Python executable")
    cfg = (backend / "pyvenv.cfg").read_text(encoding="utf-8").lower()
    if "include-system-site-packages = false" not in cfg:
        raise RuntimeError("Backend unexpectedly exposes system site-packages")
    command = [sys.executable, "-m", "pip", "--python", str(python), "install", "-r", str(requirements)]
    subprocess.run(command, cwd=repo, env=_environment(), check=True)
    marker.write_text(json.dumps(dict(identity, status="READY"), indent=2) + "\n", encoding="utf-8")
    return python


def launch_phase(python, repo_root, phase, dataset_root, output_dir, source_mode="export", *,
                 nifti_root=None, native_root=None, say=None):
    """Stream one isolated CLI phase; return 0 or raise with its exit code.

    The pilot/DriveRun own immutable outputs. Existing phase folders are neither
    removed nor bypassed here. A callback/interruption terminates the child.
    """
    if phase not in ("preflight", "support", "native", "report"):
        raise ValueError("Phase must be preflight, support, native or report")
    if source_mode not in ("export", "original"):
        raise ValueError("source_mode must be export or original")
    python, repo = Path(python).resolve(), Path(repo_root).resolve()
    if not python.is_file():
        raise FileNotFoundError(f"Backend Python is missing: {python}")
    if not repo.is_dir():
        raise NotADirectoryError(repo)
    command = [str(python), "-u", "-m", "rhuh_synthesis.brain_support_pilot", "--phase", phase,
               "--dataset-root", str(Path(dataset_root).resolve()), "--output", str(Path(output_dir).resolve()),
               "--source-mode", source_mode]
    for flag, value in (("--nifti-root", nifti_root), ("--native-root", native_root)):
        if value is not None:
            command.extend((flag, str(Path(value).resolve())))
    emit = (lambda message: print(message, flush=True)) if say is None else say
    emit(f"Starting support/ROI phase '{phase}' in the isolated CPU backend")
    process = subprocess.Popen(command, cwd=repo, env=_environment(python), stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, bufsize=1)
    try:
        if process.stdout is None:
            raise RuntimeError("Child stdout is unavailable")
        for line in process.stdout:
            emit(line.rstrip("\r\n"))
        code = process.wait()
    except BaseException:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        raise
    finally:
        if process.stdout is not None:
            process.stdout.close()
    emit(f"Phase '{phase}' exited with code {code}")
    if code:
        raise subprocess.CalledProcessError(code, command)
    return code
