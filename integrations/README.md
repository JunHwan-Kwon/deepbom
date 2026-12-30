# DeepBOM integration kit

These adapters expose DeepBOM's artifact-evidence contract without claiming
endorsement, adoption, or conformance by another project or organization.

- `bom-authoring/`: neutral evidence input for any authoring pipeline
- `model-store/`: explicit-manifest local batch audit
- `pipeline/`: callback-based evidence attachment for Python pipelines
- `pre-commit/`: local defect gate for staged artifact files
- `oci/`: unsigned, digest-bound evidence predicate

Named third-party connectors, marketplace listings, and namespace reservations
remain outside this repository until their owners accept the integration. The
generic adapters are the technical seam for such future work; they do not make
those relationships current facts.


## Model-change evidence in CI

The local `deepbom-audit` action accepts optional `reference` and `change-policy` inputs. It retains `comparison.json` and `review.zip` before returning a blocking or pending gate status. Its outputs expose the technical decision and file paths. It does not post comments or publish evidence. Attach those local files using your organization's approved artifact retention step, including on a failed check.

```bash
node integrations/pipeline/compare-release.mjs --reference reference.onnx --candidate deployment.onnx --policy allowed-change.json --output-dir .deepbom/change
```

Use a new output directory, an independently approved policy, and pinned engine/runtime versions. The helper preserves the CLI's pass (0), block (2) and pending (3) gate outcomes. An execution error supplies no acceptance. Store the same files as MLflow/W&B run artifacts or alongside a Hugging Face revision using your authenticated registry workflow; the adapter does not claim a registry endorsement, identity authentication or automatic upload.
