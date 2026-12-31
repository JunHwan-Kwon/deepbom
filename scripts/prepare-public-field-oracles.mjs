import {readFile,mkdir,writeFile} from 'node:fs/promises';
import {resolve,dirname} from 'node:path';
import {ensurePublicArtifactFiles,publicMultiformatCacheDir,readPublicMultiformatCorpus} from './public-multiformat-corpus-lib.mjs';
import {ensureCorpusModel,corpusCacheDir,corpusModelUrl} from './public-model-corpus-lib.mjs';
const output=process.argv[2];if(!output)throw Error('Provide a new inventory JSON path.');
const rows=[],manifest=await readPublicMultiformatCorpus();
for(const a of manifest.artifacts){
 const files=await ensurePublicArtifactFiles(publicMultiformatCacheDir(),a);
 const source=files.find(f=>f.role==='model')||files.find(f=>/\.(onnx|safetensors|gguf|mlmodel|mlpackage|zip)$/i.test(f.path))||files[0];
 rows.push({id:a.id,format:a.format,path:resolve(source.filename),sha256:source.sha256,size:source.size_bytes,source:a.source,files:files.map(f=>({path:resolve(f.filename),sha256:f.sha256,size:f.size_bytes}))});
}
for(const a of JSON.parse(await readFile('corpus/public-tflite-corpus.v1.json','utf8')).models){
 const file=await ensureCorpusModel(a,corpusCacheDir());rows.push({id:a.id,format:'tflite',path:resolve(file.filename),sha256:a.sha256,size:a.size_bytes,source:{url:corpusModelUrl(a)}});
}
await mkdir(dirname(resolve(output)),{recursive:true});await writeFile(output,JSON.stringify({schema:'deepbom.public_field_oracle_inventory.v1',artifacts:rows},null,2)+'\n',{flag:'wx'});
console.log(`Prepared ${rows.length} hash-bound public artifact records.`);
