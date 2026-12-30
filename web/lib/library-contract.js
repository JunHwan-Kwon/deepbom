import {parseHuggingFaceInput,hfSafePath} from './huggingface-input.js';
import {canonicalJson} from './report-utils.js';
import {sha256TextHex} from './sha256-sync.js';
export const LIBRARY_SCHEMA='deepbom.library_submission.v1';
export const LIBRARY_LIMIT=512*1024;
export const LIBRARY_CHANNELS=['web','cli','chatgpt','claude','claude-code','github-action','mcp-local'];
const hash=/^[a-f0-9]{64}$/;
function keys(v,allowed){if(!v||typeof v!=='object'||Array.isArray(v)||Object.keys(v).some(k=>!allowed.includes(k)))throw Error('Unexpected library fields. Model bytes, tokens and conversations are not accepted.');}
export function librarySource(source){
 keys(source,['repository','revision','path','size','sha256']);
 const p=parseHuggingFaceInput(source.repository);
 if(source.repository.length>256||p.repository!==source.repository||p.file||!/^[a-f0-9]{40}$/.test(source.revision)||!Number.isSafeInteger(source.size)||source.size<=0||!hash.test(source.sha256))throw Error('Use a public repository, immutable revision, exact size and full SHA-256.');
 hfSafePath(source.path);if(!/\.(safetensors|gguf|onnx|tflite|mlmodel|pte)$/i.test(source.path))throw Error('Public library accepts ONNX, TFLite, GGUF, SafeTensors, Core ML and ExecuTorch. Pickle-based files are not accepted.');
 return structuredClone(source);
}
export function libraryEvidence(envelope){
 if(envelope?.schema!=='deepbom.artifact_evidence_envelope.v1'||!hash.test(envelope?.identity?.sha256)||!hash.test(envelope.envelope_sha256))throw Error('Select an artifact evidence envelope exported by DEEPBOM.');
 const body={...envelope};delete body.envelope_sha256;
 if(sha256TextHex(canonicalJson(body))!==envelope.envelope_sha256)throw Error('The evidence content digest does not match.');
 // Publish a small allowlisted projection, never arbitrary raw model strings or payloads.
 const factCount=v=>Number.isSafeInteger(v)&&v>=0?v:null;
 const inventory={artifact_sha256:envelope.identity.sha256,format:String(envelope.identity.format).slice(0,32),byte_length:factCount(envelope.identity.byte_length),operator_count:factCount(envelope.graph?.operator_count),tensor_count:factCount(envelope.graph?.tensor_count),interface_parameter_count:factCount(envelope.interfaces?.parameter_count)};
 return {schema:'deepbom.public_inventory_summary.v1',...inventory,inventory_sha256:sha256TextHex(canonicalJson(inventory)),source_envelope_sha256:envelope.envelope_sha256};
}
export function validateLibrarySubmission(body){
 keys(body,['schema','source','evidence','analyzer','channel','contributor','consent']);
 if(body.schema!==LIBRARY_SCHEMA||body.consent!==true||!LIBRARY_CHANNELS.includes(body.channel))throw Error('Explicit public-library consent and a supported submission channel are required.');
 const source=librarySource(body.source);keys(body.analyzer,['version','bundle_sha256']);
 if(!/^\d+\.\d+\.\d+(?:[-+][a-zA-Z0-9.-]+)?$/.test(body.analyzer.version)||!hash.test(body.analyzer.bundle_sha256))throw Error('Record the analyzer version and full bundle digest.');
 keys(body.evidence,['schema','artifact_sha256','format','byte_length','source_envelope_sha256','inventory_sha256','operator_count','tensor_count','interface_parameter_count']);
 if(body.evidence.schema!=='deepbom.public_inventory_summary.v1'||body.evidence.artifact_sha256!==source.sha256||body.evidence.byte_length!==source.size||!hash.test(body.evidence.source_envelope_sha256)||typeof body.evidence.format!=='string'||body.evidence.format.length>32)throw Error('The supplied evidence must bind the exact public file hash and size.');
 if(typeof body.contributor!=='string'||body.contributor.length>80||/[\x00-\x1f\x7f]/.test(body.contributor))throw Error('Use an optional public contributor name of at most 80 characters.');
 const projection={artifact_sha256:body.evidence.artifact_sha256,format:body.evidence.format,byte_length:body.evidence.byte_length};for(const key of ['operator_count','tensor_count','interface_parameter_count']){const value=body.evidence[key];if(value!==null&&(!Number.isSafeInteger(value)||value<0))throw Error('Inventory counts must be nonnegative integers or null.');projection[key]=value;}if(sha256TextHex(canonicalJson(projection))!==body.evidence.inventory_sha256)throw Error('Inventory digest mismatch.');
 const normalized={schema:body.schema,source,evidence:structuredClone(body.evidence),analyzer:structuredClone(body.analyzer),channel:body.channel,contributor:body.contributor,consent:true};
 return {...normalized,submission_sha256:sha256TextHex(canonicalJson(normalized))};
}
