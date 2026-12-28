"""Write a factual Markdown table from explicit DEEPBOM numerical receipts."""
from collections import Counter
import argparse
import datetime
import html
from urllib.parse import quote
import json
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("receipts", nargs="+")
parser.add_argument("--output", required=True)
parser.add_argument("--installation", help="Engine installation receipt; defaults to installation.json beside the review")
args = parser.parse_args()
installation_path = Path(args.installation) if args.installation else Path(args.output).parent / "installation.json"
installation = json.loads(installation_path.read_text()) if installation_path.exists() else {}
engine_version = installation.get("version") if installation.get("name") == "deepbom" else None
if not engine_version:
    engine_version = next((item.get("metadata", {}).get("version") for item in installation.get("install", []) if item.get("metadata", {}).get("name", "").lower() == "deepbom"), None)
versions = set()
rows = []
identity = None
for filename in args.receipts:
    r = json.loads(Path(filename).read_text(encoding="utf-8"))
    if r.get("schema") != "deepbom.weight_lineage.v1":
        raise SystemExit("Not a numerical lineage receipt: " + filename)
    pair = (r["baseline"]["sha256"], r["candidate"]["sha256"])
    if identity is not None and identity != pair:
        raise SystemExit("Receipts belong to different directional file pairs")
    identity = pair
    producer = r.get("analyzer") or r.get("producer") or {}
    version = producer.get("semantic_version") or producer.get("version") or engine_version
    versions.add(str(version) if version else "not recorded; retain the engine installation receipt")
    c = r["coverage"]
    values = [r["hypothesis"]["method"], r["status"], *[c[k] for k in
              ("matched", "out_of_bound", "unmatched", "not_assessed", "compared_values")],
              len(c["unmatched_baseline"]), len(c["other_tensor_scopes"]),
              "; ".join(f"{reason} ({count})" for reason, count in sorted(Counter(
                  t["reason"] for t in r.get("tensors", []) if t.get("reason")).items())) or "None recorded"]
    rows.append("| " + " | ".join(html.escape(str(v)).replace("|", "&#124;").replace("\n", " ") for v in values) + " |")
text = "\n".join([
    "# DEEPBOM model evidence review", "",
    "Generated (UTC): " + datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "Evidence engine DEEPBOM: " + "; ".join(sorted(versions)), "",
    "Reference SHA-256: " + identity[0], "Candidate SHA-256: " + identity[1], "",
    "| Procedure | Receipt status | Matched tensors | Different | Unmatched | Unassessed | Compared values | Reference gaps | Other scopes | Tensor reasons (count) |",
    "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |", *rows, "",
    "Agreement is conditional on the named procedure and assessed scope. Reference gaps and other scopes remain separate.",
    "No inference, accuracy test, historical ancestry verification or regulatory approval is established.",
    "Retain all original receipts, numerical exceptions, process exits and the installation receipt alongside this summary.", "",
    *["- [Receipt " + str(i+1) + "](" + quote(str(Path(f).resolve().relative_to(Path(args.output).resolve().parent))) + ")"
      if Path(f).resolve().parent == Path(args.output).resolve().parent else "- Receipt " + str(i+1) + ": " + html.escape(Path(f).name)
      for i,f in enumerate(args.receipts)], ""
])
out = Path(args.output)
out.parent.mkdir(parents=True, exist_ok=True)
with out.open("x", encoding="utf-8") as f:
    f.write(text)
print(out)
