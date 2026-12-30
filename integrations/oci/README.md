# DeepBOM OCI evidence attachment

`build-attestation-predicate.mjs` creates an unsigned in-toto statement whose
subject is the audited model artifact and whose predicate is bound to the
validated DeepBOM evidence envelope. The script never signs, uploads, or pushes
anything. Signing and registry attachment belong in an explicitly authorized
release environment.

```bash
deepbom audit model.onnx --format envelope --output evidence.json
node integrations/oci/build-attestation-predicate.mjs --evidence evidence.json --output predicate.intoto.jsonl
```

The predicate states the evidence boundary and excludes runtime, quality,
safety, and regulatory claims. Registry-specific commands are intentionally not
embedded in the core adapter.


## Organization signing with Cosign

DEEPBOM does not hold user signing keys. Pin an organization-approved Cosign release, trusted roots and signer policy. Public Sigstore signing may disclose the signer identity and attestation content to transparency services; use your approved infrastructure for confidential records. These commands are examples to run in that environment, not actions performed by the adapter.

Prepare a predicate (not a nested in-toto statement) after checking the actual model bytes:

```bash
node integrations/oci/build-attestation-predicate.mjs --evidence evidence.json --artifact model.onnx --format predicate --output evidence.predicate.json
cosign attest-blob --type https://deepbom.org/attestations/artifact-evidence/v1 --predicate evidence.predicate.json --bundle model.sigstore.json model.onnx
cosign verify-blob-attestation --type https://deepbom.org/attestations/artifact-evidence/v1 --bundle model.sigstore.json --certificate-identity "$EXPECTED_SIGNER" --certificate-oidc-issuer "$EXPECTED_ISSUER" model.onnx
```

For organization-managed keys, use Cosign's `--key` and corresponding verification public key under your key policy. The maintainer's release key must never sign user records. Retain the Sigstore bundle, original evidence and model identity. Signature verification authenticates the selected signer and signed content; it does not validate the model's safety or truth of all assertions.

A review ZIP can instead be signed as bytes with `cosign sign-blob --bundle review.sigstore.json review.zip` and checked with `cosign verify-blob` using the expected identity and issuer. For OCI attachment, use `cosign attest --type https://deepbom.org/attestations/artifact-evidence/v1 --predicate evidence.predicate.json "$IMAGE_AT_DIGEST"`. That command signs the OCI digest as subject; the predicate's model-file hash is a separate assertion and must be checked against the actual packaged model. Never imply those two identities are interchangeable.

References: [Sigstore signing](https://docs.sigstore.dev/cosign/signing/other_types/), [signature verification](https://docs.sigstore.dev/cosign/verifying/verify/), [bundle and DSSE format](https://docs.sigstore.dev/about/bundle/). A real keyless or organization-key signing run is part of the adopting organization's validation; no successful signing run is claimed by this preparation adapter.
