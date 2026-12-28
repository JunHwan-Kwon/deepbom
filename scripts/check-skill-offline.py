"""Exercise the shipped offline engine and its receipt interpretation, without pip/npm."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parent.parent
skill = root / "skills/deepbom-model-evidence"
launcher = skill / "scripts/deepbom.py"
reference, candidate = [skill / f"examples/{name}.onnx" for name in ("fp32", "int8")]

with tempfile.TemporaryDirectory(prefix="deepbom-skill-test-") as temporary:
    out = Path(temporary)
    def run(*args, code=0, env=None):
        result = subprocess.run([sys.executable, str(launcher), *map(str, args)], text=True, capture_output=True, env=env)
        assert result.returncode == code, (args, result.returncode, result.stderr, result.stdout[:500])
        return result
    info = json.loads(run("--engine-info").stdout)
    assert info["version"] == json.loads((skill / "engine.json").read_text())["version"] and info["execution"] == "bundled-offline"
    (out / "installation.json").write_text(json.dumps(info))
    run("self-test", "--compact")
    for kind in ("envelope", "cyclonedx", "spdx", "spdx-3.0.1"):
        run("audit", reference, "--output-format", kind, "-o", out / f"{kind}.json")
        json.loads((out / f"{kind}.json").read_text())
    run("verify", reference, "--bom", out / "cyclonedx.json", "--compact", "-o", out / "verified.json")
    run("verify", candidate, "--bom", out / "cyclonedx.json", "--compact", code=2)
    run("contract", "capture", reference, "-o", out / "contract.json")
    run("verify", reference, "--contract", out / "contract.json", "--compact")
    run("model-summary", reference, "--format", "markdown", "-o", out / "summary.md")
    assert (out / "summary.md").stat().st_size > 0
    run("diff", reference, candidate, "--compact", "-o", out / "diff.json")
    receipts = []
    for method, status, code in (("nearest_even", "consistent", 0), ("nearest_even_fp32", "consistent", 0), ("symmetric_int8_range", "incomplete", 3)):
        receipt = out / f"{method}.json"
        run("lineage", reference, candidate, "--lineage-method", method, "--compact", "-o", receipt, code=code)
        data = json.loads(receipt.read_text())
        assert data["status"] == status
        receipts.append(receipt)
    reason = "reference_range_scale_does_not_round_to_serialized_scale"
    assert reason in receipts[-1].read_text()
    subprocess.run([sys.executable, str(skill / "scripts/review.py"), "--output", str(out / "review.md"), *map(str, receipts)], check=True, capture_output=True)
    assert reason in (out / "review.md").read_text()
    assert "Tensor reasons (count)" in (out / "review.md").read_text()
    assert "Evidence engine DEEPBOM: " + info["version"] in (out / "review.md").read_text()
    run("contract", "capture", candidate, "-o", out / "candidate-contract.json")
    subprocess.run([sys.executable, str(skill / "scripts/compare_interfaces.py"), str(out / "contract.json"), str(out / "candidate-contract.json"), "--output", str(out / "interfaces.json")], check=True)
    interface_diff = json.loads((out / "interfaces.json").read_text())
    assert interface_diff["status"] == "same_recorded_interface" and not interface_diff["same_artifact"]
    assert interface_diff["paired_ports"] == 2
    changed = json.loads((out / "candidate-contract.json").read_text())
    changed["parameters"][0]["dtype"] = "INT8"
    changed["parameters"].pop()
    (out / "changed-contract.json").write_text(json.dumps(changed))
    subprocess.run([sys.executable, str(skill / "scripts/compare_interfaces.py"), str(out / "contract.json"), str(out / "changed-contract.json"), "--output", str(out / "changed-interfaces.json")], check=True)
    changed_diff = json.loads((out / "changed-interfaces.json").read_text())
    assert changed_diff["status"] == "recorded_interface_changes"
    assert changed_diff["ports"][0]["differences"][0]["field"] == "dtype"
    assert any(p["status"] == "reference_only" for p in changed_diff["ports"])
    for name in ("contract", "candidate-contract"):
        partial = json.loads((out / f"{name}.json").read_text())
        partial["parameters"][0]["quantization"]["scale_values_complete"] = False
        (out / f"{name}-partial.json").write_text(json.dumps(partial))
    subprocess.run([sys.executable, str(skill / "scripts/compare_interfaces.py"), str(out / "contract-partial.json"), str(out / "candidate-contract-partial.json"), "--output", str(out / "partial-interfaces.json")], check=True)
    assert json.loads((out / "partial-interfaces.json").read_text())["status"] == "incomplete_recorded_interface"
    run("--version", code=70, env={**os.environ, "PATH": str(out)})
    copy = out / "tampered"
    shutil.copytree(skill, copy)
    archive = copy / "vendor/deepbom.tgz"
    archive.write_bytes(archive.read_bytes() + b"tamper")
    result = subprocess.run([sys.executable, str(copy / "scripts/deepbom.py"), "--version"], text=True, capture_output=True)
    assert result.returncode == 70 and "integrity failed" in result.stderr
print("Offline Skill passed: exports, BOM agreement/rejection, contract, summary, diff, three procedures, review reasons, missing Node and tamper rejection.")
