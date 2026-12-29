from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import json
import shutil
import subprocess
from email.parser import BytesParser
import zipfile
from pathlib import Path


EXPECTED_DEFAULT = {
    "win32-x64", "win32-arm64",
    "linux-x64", "linux-arm64",
    "darwin-x64", "darwin-arm64",
}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def record_digest(data: bytes) -> str:
    return base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify the complete DEEPBOM Python wheel matrix.")
    parser.add_argument("directory", type=Path)
    parser.add_argument("--expected", default=",".join(sorted(EXPECTED_DEFAULT)))
    parser.add_argument("--require-clean", action="store_true")
    parser.add_argument("--output", type=Path, help="Copy the verified common wheel for publication")
    parser.add_argument("--manifest", type=Path, help="Write verified wheel hashes for the conversation Skill release lock")
    args = parser.parse_args()

    expected = {value.strip() for value in args.expected.split(",") if value.strip()}
    wheels = sorted(args.directory.rglob("deepbom-*.whl"))
    if not wheels:
        raise SystemExit("No DEEPBOM wheels were found.")
    package_version = json.loads(Path("package.json").read_text(encoding="utf-8"))["version"]
    source_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    observed = {}
    canonical = None
    runtime = None
    for wheel in wheels:
        with zipfile.ZipFile(wheel) as archive:
            if len(archive.namelist()) != len(set(archive.namelist())):
                raise ValueError(f"{wheel.name}: duplicate archive members")
            manifest = json.loads(archive.read("deepbom/_engine/manifest.json"), object_pairs_hook=unique_object)
            if manifest.get("schema") != "deepbom.python_engine.v2" or manifest.get("version") != package_version:
                raise ValueError(f"{wheel.name}: engine schema/version mismatch")
            if manifest.get("source", {}).get("git_commit") != source_commit:
                raise ValueError(f"{wheel.name}: source commit differs from the tested release")
            if args.require_clean and manifest.get("source", {}).get("git_state") != "clean":
                raise ValueError(f"{wheel.name}: dirty source state is not publishable")
            if not wheel.name.endswith("-py3-none-any.whl") or wheel.stat().st_size > 6 * 1024 * 1024:
                raise ValueError(f"{wheel.name}: expected a common code wheel below 6 MiB")
            if any(name.endswith(("/deepbom-core", "/deepbom-core.exe", "/node", "/node.exe")) for name in archive.namelist()):
                raise ValueError("A standalone runtime must not be duplicated in the common wheel")
            for field in ("entrypoint", "tflite_wasm", "gguf_lineage_wasm", "self_test", "capture_helper", "runtime_lock"):
                validate_artifact(archive, manifest[field], "deepbom/_engine/")
            runtime = json.loads(archive.read("deepbom/_engine/runtime.json"), object_pairs_hook=unique_object)
            reviewed = json.loads(Path("config/python-runtime.v1.json").read_text())
            if runtime != reviewed:
                raise ValueError("The packaged runtime dependency differs from its reviewed pin")
            meta = BytesParser().parsebytes(archive.read(next(n for n in archive.namelist() if n.endswith(".dist-info/METADATA"))))
            dependency = f"{runtime['distribution']}=={runtime['version']}"
            if dependency not in meta.get_all("Requires-Dist", []):
                raise ValueError("pip would not automatically install the pinned runtime")
            wheel_meta = archive.read(next(n for n in archive.namelist() if n.endswith(".dist-info/WHEEL"))).decode()
            if "Root-Is-Purelib: true" not in wheel_meta or "Tag: py3-none-any" not in wheel_meta:
                raise ValueError("The Python adapter must use a platform-independent wheel tag")
            validate_record(archive, wheel.name)
            # Zip timestamps can differ between runners; every installed member
            # must be byte-identical before selecting one wheel for publication.
            contents = {n: sha256(archive.read(n)) for n in archive.namelist()}
            if canonical is not None and contents != canonical:
                raise ValueError("Common wheel content differs across platform builders")
            canonical = contents
            parent = wheel.parent.name.removeprefix("deepbom-wheel-").replace("windows-", "win32-").replace("macos-", "darwin-")
            identity = parent if parent in EXPECTED_DEFAULT else next(iter(expected)) if len(expected) == 1 else None
            if identity is None or identity in observed:
                raise ValueError(f"Missing or duplicate platform build evidence for {wheel}")
            observed[identity] = wheel.name
    if set(observed) != expected:
        raise ValueError(f"wheel matrix mismatch: expected {sorted(expected)}, observed {sorted(observed)}")
    # Select the same runner deterministically; never overwrite divergent files.
    selected = next((w for w in wheels if w.parent.name == "deepbom-wheel-linux-x64"), wheels[0])
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
        shutil.copy2(selected, args.output / selected.name)
    if args.manifest:
        args.manifest.write_text(json.dumps({
            "version": package_version, "distribution": "universal",
            "verified_platforms": sorted(observed),
            "runtime_dependency": runtime,
            "wheels": [{"filename": selected.name, "size": selected.stat().st_size, "sha256": sha256(selected.read_bytes())}],
        }, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "pass", "version": package_version, "publish_wheels": 1, "verified_builds": observed}, indent=2))


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def validate_artifact(archive: zipfile.ZipFile, record: dict, prefix: str) -> None:
    relative = str(record.get("path", "")).replace("\\", "/")
    name = f"{prefix}{relative}"
    if name not in archive.namelist():
        raise ValueError(f"wheel is missing manifest artifact {name}")
    data = archive.read(name)
    if len(data) != record.get("byte_length") or sha256(data) != record.get("sha256"):
        raise ValueError(f"wheel artifact does not match manifest: {name}")


def validate_record(archive: zipfile.ZipFile, filename: str) -> None:
    record_names = [name for name in archive.namelist() if name.endswith(".dist-info/RECORD")]
    if len(record_names) != 1:
        raise ValueError(f"{filename}: expected exactly one RECORD")
    rows = list(csv.reader(io.StringIO(archive.read(record_names[0]).decode("utf-8"))))
    by_name = {row[0]: row for row in rows}
    for name in archive.namelist():
        row = by_name.get(name)
        if not row:
            raise ValueError(f"{filename}: RECORD omits {name}")
        if name == record_names[0]:
            continue
        data = archive.read(name)
        if row[1] != f"sha256={record_digest(data)}" or row[2] != str(len(data)):
            raise ValueError(f"{filename}: RECORD mismatch for {name}")


if __name__ == "__main__":
    main()
