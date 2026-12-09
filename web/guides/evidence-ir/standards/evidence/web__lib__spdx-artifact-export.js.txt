import {SPDX_LICENSE_LIST_VERSION} from './spdx-license-identifiers.js';
import {artifactSourceInfo} from './artifact-source-info.js';
import { artifactLicenseDeclaration } from "./spdx-license-declaration.js";
import { buildSpdx30ArtifactDocument } from "./spdx-30-artifact-export.js";
import { validateArtifactEvidenceEnvelope } from "./artifact-evidence-envelope.js";
import { ANALYZER_SEMANTIC_VERSION } from "./app-config.js";
import { canonicalJson } from "./report-utils.js";
import { sha256TextHex } from "./sha256-sync.js";

export function spdxFilePurposePackage({id, name, sha256, licenseComments}) {
  if (!/^SPDXRef-[A-Za-z0-9.-]+$/.test(id) || typeof name !== "string" || !name || !/^[a-f0-9]{64}$/.test(sha256)) throw new Error("SPDX file-purpose package requires a valid identifier, filename and SHA-256.");
  return {SPDXID:id,name,packageFileName:name,primaryPackagePurpose:"FILE",downloadLocation:"NOASSERTION",filesAnalyzed:false,checksums:[{algorithm:"SHA256",checksumValue:sha256}],licenseConcluded:"NOASSERTION",licenseDeclared:"NOASSERTION",copyrightText:"NOASSERTION",...(licenseComments?{licenseComments}:{})};
}

// SPDX 2.3 FILE-purpose packages: file-level license scanning is not performed.
// These preserve the measured SHA-256 without inventing the SHA-1 required by
// SPDX File records, an SPDX 3 AI profile, or runtime software dependencies.
export function buildSpdxArtifactDocument(envelope, { generatedAt = new Date().toISOString(), version = "2.3", aiPackageDeclaration = null } = {}) {
  if (version === "3.0.1") return buildSpdx30ArtifactDocument(envelope, {generatedAt, aiPackageDeclaration});
  if (version !== "2.3") throw new Error(`Unsupported SPDX version: ${version}. Select 2.3 or 3.0.1.`);
  const validation = validateArtifactEvidenceEnvelope(envelope);
  if (!validation.valid || !/^[a-f0-9]{64}$/.test(envelope.identity.sha256 || "")) {
    throw new Error("SPDX export requires a valid evidence envelope and artifact SHA-256.");
  }
  const created = new Date(generatedAt).toISOString().replace(/\.\d{3}Z$/, "Z");
  const creator = `Tool: DEEPBOM-${ANALYZER_SEMANTIC_VERSION}`;
  const identity = envelope.identity;
  const license = artifactLicenseDeclaration(envelope);
  const boundary = "Inventory of the selected serialized model artifact and verified external files only. Software dependencies, training data, runtime placement, model quality, and license conclusions are not inferred. Static findings are DEEPBOM annotations, not SPDX AI-profile fields.";
  const packages = [{ path: identity.filename, sha256: identity.sha256 }, ...(envelope.external_files || [])]
    .map((file, index) => spdxFilePurposePackage({
      id: index === 0 ? "SPDXRef-Artifact" : `SPDXRef-File-${sha256TextHex(file.path)}`,
      name: file.path,
      sha256: file.sha256,
      licenseComments: "DEEPBOM static artifact inspection does not determine the file's license or copyright.",
    }));
  packages[0].licenseDeclared = license.expression;
  if(envelope.metadata?.model_version)packages[0].versionInfo=envelope.metadata.model_version;
  if(envelope.metadata?.description)packages[0].description=envelope.metadata.description;
  const sourceInfo=artifactSourceInfo(envelope);if(sourceInfo)packages[0].sourceInfo=sourceInfo;
  packages[0].licenseComments = "License declaration copied from selected artifact metadata; licenseConcluded remains NOASSERTION. The complete source declaration is preserved in the evidence envelope.";
  const document = {
    spdxVersion: "SPDX-2.3",
    dataLicense: "CC0-1.0",
    SPDXID: "SPDXRef-DOCUMENT",
    name: `DEEPBOM artifact inventory: ${identity.filename}`,
    creationInfo: { created, creators: [creator], licenseListVersion: SPDX_LICENSE_LIST_VERSION.split(".").slice(0, 2).join(".") },
    documentDescribes: ["SPDXRef-Artifact"],
    packages,
    ...(license.extracted ? {hasExtractedLicensingInfos:[license.extracted]} : {}),
    relationships: packages.slice(1).map((file) => ({
      spdxElementId: "SPDXRef-Artifact",
      relationshipType: "DEPENDS_ON",
      relatedSpdxElement: file.SPDXID,
      comment: "Verified serialized external-file dependency; not an inferred runtime software dependency.",
    })),
    annotations: [{
      annotationDate: created,
      annotationType: "OTHER",
      annotator: creator,
      comment: canonicalJson({
        schema: "deepbom.spdx_artifact_annotation.v1",
        identity,
        evidence_envelope: envelope,
        license_declaration: license,
        evidence_envelope_sha256: envelope.envelope_sha256,
        graph: envelope.graph,
        findings: envelope.findings,
        evidence_boundary: envelope.evidence_boundary,
      }),
    }],
    comment: boundary,
  };
  return {
    ...document,
    documentNamespace: `https://deepbom.org/spdx/${sha256TextHex(canonicalJson(document))}`,
  };
}
