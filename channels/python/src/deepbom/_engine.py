"""Resolve and verify the packaged DEEPBOM engine.

This module deliberately contains no CLI entry-point code.  Keeping engine
verification separate lets the importable facade reuse it without importing
``deepbom.__main__`` before ``python -m deepbom`` executes that module.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
from importlib import metadata
from pathlib import Path
from typing import Optional

from . import __version__


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _strict_json(path: Path, *, expected_type=dict, label="engine manifest"):
    def reject_duplicates(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key {key!r}")
            result[key] = value
        return result

    with path.open("r", encoding="utf-8") as stream:
        document = json.load(stream, object_pairs_hook=reject_duplicates)
    if not isinstance(document, expected_type):
        kind = "array" if expected_type is list else "object"
        raise ValueError(f"{label} must be a JSON {kind}")
    return document


def _runtime_identity() -> tuple[str, str]:
    system = {"win32": "win32", "linux": "linux", "darwin": "darwin"}.get(sys.platform)
    machine = platform.machine().lower()
    architecture = {
        "amd64": "x64", "x86_64": "x64", "arm64": "arm64", "aarch64": "arm64"
    }.get(machine)
    if not system or not architecture:
        raise RuntimeError(f"Unsupported Python platform: {sys.platform}/{machine or 'unknown'}")
    return system, architecture


def _engine_argv(engine, arguments):
    """Shared argv contract for the CLI, Python facade and managed sessions."""
    prefix = engine if isinstance(engine, tuple) else (engine,)
    return [*map(str, prefix), *map(str, arguments)]


def _artifact(root, record, relative, label):
    if not isinstance(record, dict) or record.get("path") != relative:
        raise RuntimeError(f"The packaged DEEPBOM {label} identity is invalid.")
    artifact = root / relative
    if not artifact.is_file() or artifact.stat().st_size != record.get("byte_length"):
        raise RuntimeError(f"The packaged DEEPBOM {label} size does not match its manifest.")
    if _sha256(artifact) != record.get("sha256"):
        raise RuntimeError(f"The packaged DEEPBOM {label} failed its SHA-256 check.")
    return artifact


def _dependency_runtime(lock):
    # Locate distribution data without importing third-party executable code or
    # selecting an unrelated Node from PATH. Only reviewed binary bytes execute.
    if lock.get("schema") != "deepbom.python_runtime.v1" or lock.get("distribution") != "nodejs-wheel-binaries":
        raise RuntimeError("The packaged Python runtime dependency contract is invalid.")
    try:
        distribution = metadata.distribution(lock["distribution"])
    except metadata.PackageNotFoundError as error:
        raise RuntimeError("The required runtime is missing. Reinstall with python -m pip install --upgrade --force-reinstall deepbom; do not use --no-deps.") from error
    if distribution.version != lock.get("version"):
        raise RuntimeError(f"The runtime dependency must be {lock['distribution']}=={lock.get('version')}, found {distribution.version}.")
    wheel = distribution.read_text("WHEEL") or ""
    tags = {line[5:].strip() for line in wheel.splitlines() if line.startswith("Tag: ")}
    records = [item for item in lock.get("wheels", []) if item.get("tag") in tags]
    if len(records) != 1:
        raise RuntimeError("The installed runtime wheel is not in the reviewed platform matrix.")
    if (records[0].get("platform"), records[0].get("arch")) != _runtime_identity():
        raise RuntimeError("The installed runtime wheel targets a different operating system or architecture.")
    record = records[0]["executable"]
    relative = "nodejs_wheel/node.exe" if os.name == "nt" else "nodejs_wheel/bin/node"
    if record.get("path") != relative:
        raise RuntimeError("The runtime dependency executable path is invalid.")
    executable = Path(distribution.locate_file(relative))
    if not executable.is_file() or executable.stat().st_size != record.get("byte_length") or _sha256(executable) != record.get("sha256"):
        raise RuntimeError("The installed runtime executable failed its reviewed SHA-256 check.")
    return executable


def _verified_engine():
    override = os.environ.get("DEEPBOM_ENGINE", "").strip()
    if override:
        candidate = Path(override).expanduser().resolve()
        expected = os.environ.get("DEEPBOM_ENGINE_SHA256", "").strip().lower()
        if len(expected) != 64 or any(char not in "0123456789abcdef" for char in expected):
            raise RuntimeError("DEEPBOM_ENGINE requires a 64-character DEEPBOM_ENGINE_SHA256 binding.")
        if not candidate.is_file() or _sha256(candidate) != expected:
            raise RuntimeError("The supplied DEEPBOM engine does not match DEEPBOM_ENGINE_SHA256.")
        asset_root = Path(os.environ.get("DEEPBOM_RUNTIME_ASSET_DIR", candidate.parent / "pkg")).expanduser().resolve()
        return candidate, asset_root

    engine_root = Path(__file__).resolve().parent / "_engine"
    try:
        manifest = _strict_json(engine_root / "manifest.json")
    except (OSError, ValueError) as error:
        raise RuntimeError(f"The packaged DEEPBOM engine manifest is invalid: {error}") from error
    version_contract = manifest.get("version_contract")
    if (manifest.get("schema") != "deepbom.python_engine.v2"
        or not isinstance(version_contract, dict)
        or version_contract.get("python_version") != __version__):
        raise RuntimeError("The packaged DEEPBOM engine manifest has an incompatible schema or version.")
    _runtime_identity()
    cli = _artifact(engine_root, manifest.get("entrypoint"), "bin/deepbom.mjs", "CLI")
    wasm = _artifact(engine_root, manifest.get("tflite_wasm"), "pkg/tflite_wasm_audit_bg.wasm", "TFLite WASM")
    _artifact(engine_root, manifest.get("gguf_lineage_wasm"), "pkg/gguf_lineage.wasm", "GGUF encoder")
    _artifact(engine_root, manifest.get("self_test"), "bin/deepbom-self-test.onnx", "self-test probe")
    _artifact(engine_root, manifest.get("capture_helper"), "bin/capture-activation-evidence.py", "capture helper")
    runtime_lock = _artifact(engine_root, manifest.get("runtime_lock"), "runtime.json", "runtime lock")
    runtime = _dependency_runtime(_strict_json(runtime_lock, label="runtime lock"))
    return (runtime, "--", cli), wasm.parent
