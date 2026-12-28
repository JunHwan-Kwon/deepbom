"""Run the integrity-pinned bundled CLI. No package installation or network access."""
import base64
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tarfile
import tempfile


def main():
    root = Path(__file__).resolve().parent.parent
    manifest = json.loads((root / "engine.json").read_text(encoding="utf-8"))
    archive = PurePosixPath(manifest["archive"])
    if archive.is_absolute() or ".." in archive.parts or archive.parts[0] != "vendor":
        raise ValueError("Invalid bundled engine path")
    data = (root / archive).read_bytes()
    integrity = "sha512-" + base64.b64encode(hashlib.sha512(data).digest()).decode()
    if len(data) != manifest["size"] or integrity != manifest["integrity"]:
        raise ValueError("Bundled engine integrity failed; obtain a fresh Skill from deepbom.org")
    node = shutil.which("node")
    if not node:
        raise ValueError("Node.js 20+ is unavailable. See SKILL.md for the explicit Python fallback; no download was attempted")
    env = {k: v for k, v in os.environ.items() if k not in ("NODE_OPTIONS", "NODE_PATH")}
    version = subprocess.check_output([node, "--version"], text=True, env=env).strip()
    if int(version.lstrip("v").split(".")[0]) < manifest["node_minimum"]:
        raise ValueError("Node.js 20+ is required; no download was attempted")
    if sys.argv[1:] == ["--engine-info"]:
        print(json.dumps({**manifest, "node_version": version, "execution": "bundled-offline"}, indent=2))
        return 0
    with tempfile.TemporaryDirectory(prefix="deepbom-engine-") as directory:
        # Extract fresh verified bytes each time: never execute a mutable shared cache.
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as bundle:
            members = bundle.getmembers()
            if sum(m.size for m in members) != manifest["unpacked_size"] or manifest["unpacked_size"] > 30 * 1024 * 1024:
                raise ValueError("Bundled engine expanded size differs from its manifest")
            seen = set()
            for member in members:
                name = PurePosixPath(member.name)
                if not member.isfile() or name.is_absolute() or ".." in name.parts or name.parts[0] != "package" or name in seen:
                    raise ValueError("Invalid bundled engine member")
                seen.add(name)
                target = Path(directory) / name
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("xb") as destination, bundle.extractfile(member) as source:
                    shutil.copyfileobj(source, destination)
        package = Path(directory) / "package"
        metadata = json.loads((package / "package.json").read_text(encoding="utf-8"))
        if metadata["name"] != manifest["name"] or metadata["version"] != manifest["version"] or metadata.get("dependencies"):
            raise ValueError("Bundled package identity or dependency contract differs")
        return subprocess.run([node, str(package / "bin/deepbom.mjs"), *sys.argv[1:]], env=env).returncode


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, tarfile.TarError, subprocess.SubprocessError) as error:
        print("DEEPBOM setup: " + str(error), file=sys.stderr)
        sys.exit(70)
