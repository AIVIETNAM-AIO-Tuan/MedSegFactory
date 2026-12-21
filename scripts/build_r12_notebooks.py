"""Build the R1 (EXP-2026-043) and R2 (EXP-2026-044) Colab notebooks with one shared, SHA-checked code bundle.

Usage: python build_r12_notebooks.py <main repo> <out dir> [--tree <new dir>]

Bundle (deterministic zip, LF only, no tests):
  * the 62 B6/B7 files of the pushed fork commit f9d376c (EXP031-035 dependencies + native24), read with git show;
  * the EXP041 package (9 k1r041 modules + EXP-2026-041.json) taken from notebooks/RHUH_GBM_Colab_K1r_041_HYBRID16
    .ipynb, checked against its embedded SHA-256 and the EXP041 digest 113443…;
  * rhuh_synthesis/b8_condition.py (the B8 wall prior, card EXP043 §3.3);
  * the new r12/r043/r044 packages, configs EXP-2026-043/044.json and the two CLIs from <main repo>.
The notebooks clone the fork, check out the pin dedb42a and extract the bundle on top (a file the pin already holds
must have the same bytes). --tree builds the same tree locally (git clone --shared of <main repo>) plus the r12/r043/
r044 tests from <main repo>/tests, for CPU testing.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path

PIN = "dedb42af23f4e9fef10b8b89a8be8fb58e465381"
B67_COMMIT = "f9d376c"
B67_DIRS = ("rhuh_synthesis", "configs", "scripts")
B67_SKIP = ("scripts/build_native24_notebooks.py",)
EXP041_NB = "notebooks/RHUH_GBM_Colab_K1r_041_HYBRID16.ipynb"
EXP041_DIGEST = "113443566b8b5e3af5c294283fd38983d430abbf28a0d727b472873a1808e226"
EXP041_MODULES = ("base", "data", "model", "sample", "train", "output", "eval", "store", "run")
EXTRA = ("rhuh_synthesis/b8_condition.py",)
NEW_DIRS = ("rhuh_synthesis/r12", "rhuh_synthesis/r043", "rhuh_synthesis/r044")
NEW_FILES = ("configs/experiments/EXP-2026-043.json", "configs/experiments/EXP-2026-044.json",
             "scripts/run_r1_043.py", "scripts/run_r2_044.py")
OWN_TESTS = ("test_r12_*.py", "test_r043_*.py", "test_r044_*.py")
DATE = (2026, 12, 21, 0, 0, 0)


def _git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True).stdout


def b67_files(repo):
    names = _git(repo, "diff", "--name-only", PIN, B67_COMMIT, "--", *B67_DIRS).decode().split()
    out = {}
    for name in names:
        if name in B67_SKIP:
            continue
        out[name] = _git(repo, "show", f"{B67_COMMIT}:{name}")
    assert len(out) == 62, f"expected the 62 B6/B7 files, found {len(out)}"
    return out


def exp041_files(repo):
    nb = json.loads((repo / EXP041_NB).read_text(encoding="utf-8"))
    src = "".join(nb["cells"][2]["source"])
    data = re.search(r'base64\.b64decode\("([A-Za-z0-9+/=]+)"', src).group(1)
    want = re.search(r'!= "([0-9a-f]{64})"', src).group(1)
    blob = base64.b64decode(data, validate=True)
    assert hashlib.sha256(blob).hexdigest() == want, "EXP041 notebook bundle differs from its own SHA-256"
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        files = {n: z.read(n) for n in z.namelist()}
    expected = [f"rhuh_synthesis/k1r041_{m}.py" for m in EXP041_MODULES] + ["configs/experiments/EXP-2026-041.json"]
    assert list(files) == expected, "EXP041 bundle file list differs"
    cfg = json.loads(files["configs/experiments/EXP-2026-041.json"])
    code = {Path(n).name: hashlib.sha256(files[n]).hexdigest() for n in expected[:-1]}
    digest = hashlib.sha256(json.dumps([cfg, code], sort_keys=True, allow_nan=False).encode()).hexdigest()
    assert digest == EXP041_DIGEST, f"EXP041 package digest {digest[:12]} differs from {EXP041_DIGEST[:12]}"
    return files


def new_files(repo, partial=False):
    out = {}
    for d in NEW_DIRS:
        for p in sorted((repo / d).glob("*.py")):
            out[p.relative_to(repo).as_posix()] = p.read_bytes()
    for rel in (*EXTRA, *NEW_FILES):
        if partial and not (repo / rel).is_file():
            print(f"--partial: {rel} is missing (development tree only; never for a notebook)")
            continue
        out[rel] = (repo / rel).read_bytes()
    return out


def bundle(repo, partial=False):
    parts = {"b67": b67_files(repo), "exp041": exp041_files(repo), "new": new_files(repo, partial)}
    files = {}
    for group in parts.values():
        for name, data in group.items():
            assert name not in files or files[name] == data, f"{name} appears twice with other bytes"
            files[name] = data
    for name, data in files.items():
        assert b"\r\n" not in data, f"{name} has CRLF"
        assert not name.startswith("tests/") and Path(name).suffix in (".py", ".json"), name
        assert name.split("/")[0] in ("configs", "rhuh_synthesis", "scripts"), name
        assert not re.search(rb"RHUH-\d+", data, re.IGNORECASE) or name.endswith(".py"), name
        if name.endswith(".py"):
            compile(data, name, "exec")
        else:
            json.loads(data)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for name in sorted(files):
            info = zipfile.ZipInfo(name, date_time=DATE)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            info.create_system = 3
            z.writestr(info, files[name])
    blob = buf.getvalue()
    manifest = {n: hashlib.sha256(files[n]).hexdigest() for n in sorted(files)}
    groups = {k: sorted(v) for k, v in parts.items()}
    return blob, manifest, groups


def tree(repo, blob, target):
    """Pinned checkout + bundle + own tests (refuses an existing folder)."""
    import shutil

    target = Path(target)
    if target.exists():
        raise SystemExit(f"{target} exists: choose a new folder")
    git = ["git", "-c", "core.autocrlf=false", "-c", "advice.detachedHead=false"]
    subprocess.run(git + ["clone", "--quiet", "--shared", "--no-checkout", str(repo), str(target)], check=True)
    subprocess.run(["git", "-C", str(target), "config", "core.autocrlf", "false"], check=True)
    subprocess.run(git + ["-C", str(target), "checkout", "--quiet", "--detach", PIN], check=True)
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        for name in z.namelist():
            data, path = z.read(name), target / name
            if path.exists() and path.read_bytes() != data:
                raise SystemExit(f"{name}: the pinned commit holds other bytes")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
    tests = target / "tests"
    tests.mkdir(exist_ok=True)
    own = sorted({p for pattern in OWN_TESTS for p in (repo / "tests").glob(pattern)})
    for p in own:
        shutil.copy2(p, tests / p.name)
    conftest = repo / "tests" / "conftest_r12.py"
    if conftest.is_file():
        shutil.copy2(conftest, tests / "conftest.py")
    print(f"tree {target}: pin {PIN[:12]} + bundle, {len(own)} own tests")


def main():
    args = sys.argv[1:]
    target = None
    partial = "--partial" in args
    if partial:
        args.remove("--partial")
    if "--tree" in args:
        i = args.index("--tree")
        target = args.pop(i + 1)
        args.pop(i)
    repo, out = Path(args[0]), Path(args[1])
    out.mkdir(parents=True, exist_ok=True)
    blob, manifest, groups = bundle(repo, partial)
    sha = hashlib.sha256(blob).hexdigest()
    (out / "r12_bundle_manifest.json").write_text(json.dumps({"sha256": sha, "bytes": len(blob), "files": manifest,
                                                              "groups": groups}, indent=1) + "\n",
                                                  encoding="utf-8", newline="\n")
    try:
        from build_r12_cells import notebooks
    except ImportError:
        notebooks = None
    if notebooks is not None and not partial:
        for name, nb in notebooks(blob, manifest).items():
            text = json.dumps(nb, ensure_ascii=False, indent=1) + "\n"
            (out / name).write_text(text, encoding="utf-8", newline="\n")
            print(name, len(text), "bytes")
    print("bundle", sha, len(blob), "bytes,", len(manifest), "files")
    if target is not None:
        tree(repo, blob, target)


if __name__ == "__main__":
    main()
