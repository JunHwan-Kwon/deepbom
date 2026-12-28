"""Compare separately captured artifact interfaces; do not change their file bindings."""
import argparse
import json
from pathlib import Path
import re


def capture(path):
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if value.get("schema") != "deepbom.artifact_derived_interface_baseline.v1" or not re.fullmatch(r"[a-f0-9]{64}", value.get("artifact_sha256", "")):
        raise ValueError("Expected an artifact-derived interface capture with its file hash")
    ports = {}
    for row in value["parameters"]:
        key = (row["direction"], row["ordinal"])
        if key[0] not in ("input", "output") or type(key[1]) is not int or key[1] < 0 or key in ports:
            raise ValueError("Invalid or duplicate interface port")
        ports[key] = row
    return value, ports


def compare(left, right):
    a, ap = capture(left)
    b, bp = capture(right)
    rows = []
    fields = ["tensor_name", "dtype", "shape", "shape_signature", "source_data_to_tensor_preprocessing_status"]
    quant = ["status", "scheme", "granularity", "parameterization", "scales", "zero_points", "axis", "block_size", "affine_mapping_status", "symmetry_classification", "scale_count", "zero_point_count", "scale_values_complete", "zero_point_values_complete", "quantized_dimension", "axis_source", "axis_applicable", "quantized_dimension_role", "scale_tensor_shape", "zero_point_tensor_shape", "value_vector_shape_basis", "cardinality_status", "cardinality_reason", "scalar_real_code_domain"]
    for key in sorted(ap.keys() | bp.keys()):
        x, y = ap.get(key), bp.get(key)
        differences = []
        if x and y:
            for field in fields:
                if x.get(field) != y.get(field):
                    differences.append({"field": field, "reference": x.get(field), "candidate": y.get(field)})
            for field in quant:
                u, v = x.get("quantization", {}).get(field), y.get("quantization", {}).get(field)
                if u != v:
                    differences.append({"field": "quantization." + field, "reference": u, "candidate": v})
        rows.append({"direction": key[0], "ordinal": key[1], "reference": x, "candidate": y,
                     "status": "changed" if differences else "incomplete_recorded_fields" if x and y and any((p.get("quantization") or {}).get(k) is False for p in (x, y) for k in ("scale_values_complete", "zero_point_values_complete")) else "same_recorded_fields" if x and y else "reference_only" if x else "candidate_only", "differences": differences})
    return {"schema": "deepbom.interface_capture_diff.v1", "reference_sha256": a["artifact_sha256"],
            "candidate_sha256": b["artifact_sha256"], "same_artifact": a["artifact_sha256"] == b["artifact_sha256"],
            "status": "same_recorded_interface" if rows and all(r["status"] == "same_recorded_fields" for r in rows) else "incomplete_recorded_interface" if rows and all(r["status"] in ("same_recorded_fields", "incomplete_recorded_fields") for r in rows) else "recorded_interface_changes" if rows else "not_assessed",
            "paired_ports": len(ap.keys() & bp.keys()), "ports": rows,
            "boundary": "Port-ordinal comparison of two recorded captures, not contract verification or runtime compatibility. Unknown dimensions remain unknown. File identities are preserved; input preprocessing and numerical behavior are not established."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference")
    parser.add_argument("candidate")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = compare(args.reference, args.candidate)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(result["status"])
