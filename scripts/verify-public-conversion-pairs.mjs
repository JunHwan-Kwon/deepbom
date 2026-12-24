// Offline replay: download only the pinned public artifacts in the manifest,
// place them in --cache-dir, and retain immutable, hash-bound receipts.
import {readFile,writeFile,mkdir} from 'node:fs/promises';
import {gzipSync} from 'node:zlib';
import {createHash} from 'node:crypto';
import {resolve} from 'node:path';
import {readMetadataModelFile} from '../web/lib/metadata-model-adapters.js';
import {analyzeOnnxModel} from '../web/onnx.js';
import {verifyWeightLineage,validateWeightLineage} from '../web/lib/weight-lineage.js';
const args=process.argv.slice(2),get=(k,f)=>args.includes(k)?args[args.indexOf(k)+1]:f;
const cache=get('--cache-dir',null),out=get('--output-dir',null);if(!cache||!out)throw Error('Use --cache-dir DIR --output-dir NEW_DIR. No models are downloaded or executed.');
const manifestPath=get('--manifest','config/model-search-pairs.v1.json'),manifest=JSON.parse(await readFile(manifestPath)),sha=b=>createHash('sha256').update(b).digest('hex'),records=[];
const producers=await Promise.all(['scripts/verify-public-conversion-pairs.mjs','web/onnx.js','web/lib/weight-lineage.js','web/lib/onnx-lineage-contracts.js','web/lib/onnx-lineage-transforms.js','web/lib/weight-similarity.js','web/lib/model-search-graph.js',manifestPath].map(async path=>({path,sha256:sha(await readFile(path))})));
await mkdir(out,{recursive:true});
for(const pair of manifest.pairs){
 const read=async endpoint=>{const bytes=await readFile(resolve(cache,endpoint.local_name));if(sha(bytes)!==endpoint.artifact_sha256)throw Error('Pinned input digest mismatch: '+endpoint.local_name);return bytes;};
 const analyze=async(bytes,endpoint)=>endpoint.path.endsWith('.onnx')?analyzeOnnxModel(bytes,endpoint.path):(await readMetadataModelFile(new File([bytes],endpoint.path),'gguf',{scanMode:'structure'})).analysis;
 const [a,b]=await Promise.all([read(pair.parent),read(pair.child)]),aa=await analyze(a,pair.parent),bb=await analyze(b,pair.child);
 for(const method of pair.methods||manifest.methods){
  const receipt=validateWeightLineage(await verifyWeightLineage({baselineSource:a,candidateSource:b,baselineAnalysis:aa,candidateAnalysis:bb,foldBatchNorm:pair.fold_batchnorm,method}));
  const raw=Buffer.from(JSON.stringify(receipt)+'\n'),bytes=gzipSync(raw,{level:9}),file=`${pair.id}-${method}-${receipt.receipt_sha256}.json.gz`;
  await writeFile(resolve(out,file),bytes,{flag:'wx'});
  const {tensors,...summary}=receipt;
  records.push({id:pair.id,method,file,sha256:sha(bytes),decoded_sha256:sha(raw),receipt_sha256:receipt.receipt_sha256,status:receipt.status,method_version:receipt.method_version,parent:pair.parent,child:pair.child,relation_basis:pair.relation_basis,coverage:receipt.coverage,parameter_coverage:receipt.parameter_coverage});
  console.log(JSON.stringify({pair:pair.id,method,status:receipt.status,parameter_coverage:receipt.parameter_coverage,compared_values:receipt.coverage.compared_values}));
 }
}
await writeFile(resolve(out,'index.json'),JSON.stringify({schema:'deepbom.public_conversion_pair_index.v1',producers,pairs:records,boundary:'Observed conformance to explicitly selected arithmetic contracts, not a finding of model misconduct or historical ancestry. Original quantizer intermediate precision is not preserved in these files.'},null,2)+'\n',{flag:'wx'});
