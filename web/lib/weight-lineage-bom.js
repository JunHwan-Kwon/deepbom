import {validateLineagePolicyResult} from './lineage-policy.js';
import {getArtifactIrContext} from './artifact-ir-context.js';
import {buildArtifactEvidenceEnvelope} from './artifact-evidence-envelope.js';
import {buildMlBomDocument} from './report-mlbom.js';
import {buildSpdxArtifactDocument} from './spdx-artifact-export.js';
import {buildBomVariant} from './bom-variants.js';
import {validateWeightLineage} from './weight-lineage.js';
export async function weightLineageBom(receipt,analysis,{format='cyclonedx',variant='extended',byteLength=null,policy=null}={}) {
  validateWeightLineage(receipt);
  if(policy)validateLineagePolicyResult(receipt,policy);
  if(!['cyclonedx','spdx','spdx-3.0.1'].includes(format))throw Error('Unsupported lineage BOM format.');
  if(analysis.model_sha256!==receipt.candidate.sha256)throw Error('Lineage BOM candidate digest mismatch.');
  const context=getArtifactIrContext(analysis,{filename:receipt.candidate.filename,format:analysis.format,sha256:receipt.candidate.sha256,size:byteLength});
  const view=context.primary_view,envelope=buildArtifactEvidenceEnvelope(view,{hash:receipt.candidate.sha256,filename:receipt.candidate.filename,fileSizeBytes:byteLength});
  const bom=format==='cyclonedx'?buildMlBomDocument(view,{hash:receipt.candidate.sha256,fileSizeBytes:byteLength,artifactIr:context.artifact_ir})
    :buildSpdxArtifactDocument(envelope,{version:format==='spdx'?'2.3':'3.0.1',generatedAt:new Date().toISOString()});
  return buildBomVariant(bom,{variant,analysis:{...analysis,weight_lineage:receipt,...(policy?{weight_lineage_policy:policy}:{})},evidence:{weight_lineage:receipt,...(policy?{weight_lineage_policy:policy}:{}),envelope,artifact_ir:context.artifact_ir,model_ir:context.model_ir}});
}
