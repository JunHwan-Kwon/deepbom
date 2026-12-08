import {artifactSourceInfo} from './artifact-source-info.js';
import { validateArtifactEvidenceEnvelope } from './artifact-evidence-envelope.js';
import { ANALYZER_SEMANTIC_VERSION } from './app-config.js';
import { canonicalJson } from './report-utils.js';
import { sha256TextHex } from './sha256-sync.js';
import { artifactLicenseDeclaration } from './spdx-license-declaration.js';
import { SPDX_LICENSE_LIST_VERSION } from './spdx-license-identifiers.js';

export const SPDX_30_CONTEXT = 'https://spdx.org/rdf/3.0.1/spdx-context.jsonld';
const NO_LICENSE = 'https://spdx.org/rdf/3.0.1/terms/ExpandedLicensing/NoAssertionLicense';
const NONE_LICENSE = 'https://spdx.org/rdf/3.0.1/terms/ExpandedLicensing/NoneLicense';
const DATE = /^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$/;
const boundary = 'Selected serialized model artifact and verified external files. Embedded claims are observed declarations, not verified training history, license conclusions, runtime placement or measured model quality.';

function checkAiDeclaration(value) {
  if (value == null) return null;
  if (typeof value !== 'object' || !value.source?.trim() || !DATE.test(value.releaseTime || '')
    || !Number.isFinite(Date.parse(value.releaseTime)) || new Date(value.releaseTime).toISOString().replace('.000Z','Z') !== value.releaseTime
    || !value.packageVersion?.trim() || !value.suppliedBy?.name?.trim()
    || !['Person','Organization','SoftwareAgent'].includes(value.suppliedBy.type)
    || !/^https?:\/\/[^\s]+$/.test(value.downloadLocation || '')) {
    throw new Error('SPDX AI package declaration requires a source, valid releaseTime, packageVersion, typed supplier and absolute downloadLocation; unknown values are not fabricated.');
  }
  return value;
}

// Core + Software + SimpleLicensing JSON-LD. AI is opt-in only with the
// additional mandatory fields required by the human-readable AI profile.
// These cardinalities are missing from the published JSON Schema/TTL, so they
// are checked here and in the independent validation script as well.
export function buildSpdx30ArtifactDocument(envelope, {generatedAt = new Date().toISOString(), aiPackageDeclaration = null} = {}) {
  if (!validateArtifactEvidenceEnvelope(envelope).valid || !/^[a-f0-9]{64}$/.test(envelope?.identity?.sha256 || '')) throw new Error('SPDX export requires a valid evidence envelope and artifact SHA-256.');
  const ai = checkAiDeclaration(aiPackageDeclaration);
  const created = new Date(generatedAt).toISOString().replace(/\.\d{3}Z$/, 'Z');
  const base = `https://deepbom.org/spdx/3.0.1/${sha256TextHex(canonicalJson({envelope:envelope.envelope_sha256, created, tool:ANALYZER_SEMANTIC_VERSION, ai}))}`;
  const id = name => `${base}/${name}`;
  const creationInfo = '_:creation';
  const graph = [{type:'CreationInfo', '@id':creationInfo, specVersion:'3.0.1', created, createdBy:[id('creator')]},
    {type:'SoftwareAgent', spdxId:id('creator'), name:`DEEPBOM-${ANALYZER_SEMANTIC_VERSION}`, creationInfo}];
  const element = (name, type, properties) => {const row={type,spdxId:id(name),creationInfo,...properties};graph.push(row);return row.spdxId;};
  const licenseExpression = (name, expression) => element(name,'simplelicensing_LicenseExpression',{
    simplelicensing_licenseExpression:expression, simplelicensing_licenseListVersion:SPDX_LICENSE_LIST_VERSION,
  });
  const dataLicense = licenseExpression('data-license','CC0-1.0');
  const license = artifactLicenseDeclaration(envelope);
  const customText = license.extracted ? element('declared-license-text','simplelicensing_SimpleLicensingText', {
    simplelicensing_licenseText:license.original, comment:'Observed metadata declaration; not a legal conclusion or verified complete license text.',
  }) : null;
  const declaredLicense = license.expression === 'NOASSERTION' ? NO_LICENSE : license.expression === 'NONE' ? NONE_LICENSE
    : licenseExpression('declared-license',license.expression);
  // SimpleLicensingText is an Element, not AnyLicenseInfo. Point license
  // relationships to a LicenseExpression and bind its LicenseRef to the text.
  if (customText) graph.find(row=>row.spdxId===declaredLicense).simplelicensing_customIdToUri = [
    {type:'DictionaryEntry',key:license.expression,value:customText},
  ];
  const supplier = ai ? element('supplier',ai.suppliedBy.type,{name:ai.suppliedBy.name, comment:`Declared supplier; source: ${ai.source}`}) : null;
  const artifact = element('artifact',ai ? 'ai_AIPackage' : 'software_Package', {
    name:envelope.identity.filename,
    ...(artifactSourceInfo(envelope)?{software_sourceInfo:artifactSourceInfo(envelope)}:{}),
    software_primaryPurpose:'model',
    verifiedUsing:[{type:'Hash',algorithm:'sha256',hashValue:envelope.identity.sha256}],
    ...(envelope.metadata?.description ? {description:envelope.metadata.description} : {}),
    ...(envelope.metadata?.model_version ? {software_packageVersion:envelope.metadata.model_version} : {}),
    ...(ai ? {releaseTime:ai.releaseTime,suppliedBy:supplier,software_downloadLocation:ai.downloadLocation,software_packageVersion:ai.packageVersion} : {}),
    comment:boundary,
  });
  function relationship(name, from, relationshipType, to, comment) {
    return element(name,'Relationship',{from,relationshipType,to:[to],completeness:'noAssertion',...(comment?{comment}:{})});
  }
  relationship('declared-license-relation',artifact,'hasDeclaredLicense',declaredLicense,'Source artifact metadata declaration; no license compliance is inferred.');
  relationship('concluded-license-relation',artifact,'hasConcludedLicense',NO_LICENSE);
  for (const [index,file] of (envelope.external_files || []).entries()) {
    const fileId=element(`external-${index}`,'software_File',{name:file.path,software_primaryPurpose:'file',verifiedUsing:[{type:'Hash',algorithm:'sha256',hashValue:file.sha256}]});
    relationship(`dependency-${index}`,artifact,'dependsOn',fileId,'Verified serialized external-file dependency; not an inferred runtime software dependency.');
    relationship(`external-declared-${index}`,fileId,'hasDeclaredLicense',NO_LICENSE);
    relationship(`external-concluded-${index}`,fileId,'hasConcludedLicense',NO_LICENSE);
  }
  const serialized = envelope.format_extensions?.onnx?.serialized_declarations;
  if (ai && serialized?.training_info?.length) {
    graph.find(row=>row.spdxId===artifact).ai_informationAboutTraining = canonicalJson({source:'ModelProto.training_info', status:'serialized_declaration_only', training_info:serialized.training_info});
  }
  element('evidence','Annotation',{subject:artifact,annotationType:'other',contentType:'application/json',statement:canonicalJson({
    schema:'deepbom.spdx_artifact_annotation.v1', evidence_envelope_sha256:envelope.envelope_sha256,evidence_envelope:envelope,
    license_declaration:license,
    ai_profile:ai ? {status:'declared_required_fields_present',declaration:ai} : {status:'not_asserted_missing_release_supplier_download_declaration',artifact_type:'software_Package',evidence_preserved:true},
    evidence_boundary:boundary,
  })});
  element('document','SpdxDocument',{name:`DEEPBOM artifact inventory: ${envelope.identity.filename}`,dataLicense,
    profileConformance:['core','software','simpleLicensing',...(ai?['ai']:[])],rootElement:[artifact],
    element:graph.filter(row=>row.spdxId).map(row=>row.spdxId),comment:boundary});
  return {'@context':SPDX_30_CONTEXT,'@graph':graph};
}
