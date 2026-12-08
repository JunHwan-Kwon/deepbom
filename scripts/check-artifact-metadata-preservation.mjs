import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import {analyzeOnnxModel} from '../web/onnx.js';
import {parseMetadataModel} from '../web/lib/metadata-model-adapters.js';
import {readSafeSourceArtifactFile} from '../web/lib/safe-source-artifacts.js';
import {buildArtifactEvidenceEnvelope} from '../web/lib/artifact-evidence-envelope.js';
import {buildPublicCycloneDx17ArtifactContract} from '../web/lib/public-cyclonedx-export.js';
import {buildDeploymentContractDocuments} from '../web/lib/report-export-contracts.js';
import {buildSpdxArtifactDocument} from '../web/lib/spdx-artifact-export.js';
import {sha256BytesHex} from '../web/lib/sha256-sync.js';
import {assertCycloneDx17} from './cyclonedx-17-schema.mjs';
import {assertSpdx23} from './spdx-23-schema.mjs';
import {assertSpdx30} from './spdx-30-schema.mjs';
const root=new URL('./fixtures/artifact-metadata/',import.meta.url);
const opts={generatedAt:'2026-12-07T00:00:00Z'};
function evidence(bom) {return (bom.declarations?.evidence||[]).flatMap(e=>(e.data||[]).map(row=>{const a=row.contents?.attachment;return a?.encoding==='base64'?JSON.parse(Buffer.from(a.content,'base64').toString()):a;}));}
let assertions=0;
for(const [filename,format,markers] of [
  ['observable.onnx','onnx',['audit_metadata_value_729','audit_training_graph_729','audit_node_doc_729','audit_model_doc_729']],
  ['configuration_only.onnx','onnx',['audit_device_config_729','audit_device_729']],
  ['observable.safetensors','safetensors',['audit_safe_extra_729','audit_author_729']],
  ['observable.gguf','gguf',['audit_gguf_extra_729']],
  ['observable.h5','hdf5',['audit_hdf5_producer_729','audit_group_source_729','audit_kernel_semantics_729']],
]) {
 const bytes=new Uint8Array(await fs.readFile(new URL(filename,root)));
 const analysis=format==='onnx'?analyzeOnnxModel(bytes,filename):format==='hdf5'?(await readSafeSourceArtifactFile(new File([bytes],filename),format,filename)).analysis:parseMetadataModel(bytes,filename,bytes.length,format);
 const options={...opts,hash:sha256BytesHex(bytes),fileSizeBytes:bytes.length};analysis.model_sha256=options.hash;
 const envelope=buildArtifactEvidenceEnvelope(analysis,options);
 const cdx=buildPublicCycloneDx17ArtifactContract(analysis,options),spdx=buildSpdxArtifactDocument(envelope,opts),spdx3=buildSpdxArtifactDocument(envelope,{...opts,version:'3.0.1'});
 const pack=buildDeploymentContractDocuments(analysis,options);
 assertCycloneDx17(cdx);assertSpdx23(spdx);assertSpdx30(spdx3);assertCycloneDx17(pack.documents.cyclonedx_evidence);
 for(const [name,document] of Object.entries({analysis,envelope,cdx:evidence(cdx),spdx,spdx3,pack:pack.documents})) for(const marker of markers) {assert(JSON.stringify(document).includes(marker),`${filename} ${name} lost ${marker}`);assertions++;}
 assert.deepEqual(JSON.parse(spdx.annotations[0].comment).evidence_envelope,envelope);
 assert.deepEqual(JSON.parse(spdx3['@graph'].find(row=>row.type==='Annotation').statement).evidence_envelope,envelope);
 if(['gguf','safetensors'].includes(format)) assert.equal(spdx.packages[0].licenseDeclared,'MIT');
 if(format==='hdf5') assert.equal(envelope.format_extensions.hdf5_objects.attributes.status,'complete');
}
const base=analyzeOnnxModel(await fs.readFile(new URL('base.onnx',root)),'base.onnx');
const trained=analyzeOnnxModel(await fs.readFile(new URL('training_only.onnx',root)),'training_only.onnx');
assert.equal(trained.total_macs,base.total_macs,'Training graph must not change inference cost');
assert.equal(trained.operator_count,base.operator_count);
assert.equal(trained.onnx_serialized_declarations.training_info.length,1);
console.log(`Eight artifact evidence gaps: ${assertions} cross-export preservation assertions, real HDF5 attributes, separate training scope and declared license mapping passed.`);
// Complete GGUF arrays (formerly eight samples only), exact 64-bit metadata and
// JSON-safe special floats must survive the common envelope unchanged.
const parts=[];const u32=n=>{const b=Buffer.alloc(4);b.writeUInt32LE(n);parts.push(b);};const u64=n=>{const b=Buffer.alloc(8);b.writeBigUInt64LE(BigInt(n));parts.push(b);};const str=s=>{const b=Buffer.from(s);u64(b.length);parts.push(b);};
parts.push(Buffer.from('GGUF'));u32(3);u64(0);u64(4);
str('audit.array');u32(9);u32(8);u64(16);for(let i=0;i<16;i++)str(`value-${i}`);
str('audit.uint64');u32(10);u64(18446744073709551615n);
str('audit.infinity');u32(12);const inf=Buffer.alloc(8);inf.writeDoubleLE(Infinity);parts.push(inf);
str('audit.negative_zero');u32(12);const neg=Buffer.alloc(8);neg.writeDoubleLE(-0);parts.push(neg);
const header=Buffer.concat(parts), padded=Buffer.concat([header,Buffer.alloc((32-header.length%32)%32)]);
const gguf=parseMetadataModel(padded,'metadata.gguf',padded.length,'gguf');
const fields=Object.fromEntries(gguf.metadata_presence.metadata_properties.map(r=>[r.key,r.value]));
assert.equal(fields['audit.array'].values[15],'value-15');assert.equal(fields['audit.array'].values.length,16);
assert.equal(fields['audit.uint64'].decimal,'18446744073709551615');assert.equal(fields['audit.infinity'].text,'Infinity');assert.equal(fields['audit.negative_zero'].text,'-0');
const envelope=buildArtifactEvidenceEnvelope(gguf,{hash:sha256BytesHex(padded)});const doc=buildSpdxArtifactDocument(envelope,{...opts,version:'3.0.1'});assertSpdx30(doc);assert(JSON.stringify(doc).includes('18446744073709551615'));
console.log('GGUF metadata arrays, exact unsigned 64-bit integers, infinity and signed zero preserved.');
