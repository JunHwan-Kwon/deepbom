import {readFile,writeFile,mkdir} from 'node:fs/promises';
import {dirname} from 'node:path';
import {gzipSync} from 'node:zlib';
import {sha256} from './major-model-evidence-lib.mjs';
export async function writeImmutable(path,bytes){
 await mkdir(dirname(path),{recursive:true});
 try{await writeFile(path,bytes,{flag:'wx'});}catch(e){if(e.code!=='EEXIST'||!Buffer.from(await readFile(path)).equals(Buffer.from(bytes)))throw e;}
}
export async function writeSearchProfile(profile,descriptor,root,{observationPath}={}){
 const {id,repository,revision,artifact_sha256}=profile.identity;
 const raw=Buffer.from(JSON.stringify(profile)),compressed=gzipSync(raw,{level:9}),file=`profiles/${id}-${sha256(raw).slice(0,16)}.json.gz`;
 await writeImmutable(`${root}/${file}`,compressed);
 const row={id,repository,revision,...(artifact_sha256?{artifact_sha256}:{}),format:descriptor.format,license:descriptor.license,task:descriptor.task||null,
  hub:{observed_at:descriptor.observed_at,source_url:descriptor.metadata_url||descriptor.source_url,source_sha256:descriptor.source_sha256||null,downloads:descriptor.downloads??null,likes:descriptor.likes??null,base_models:descriptor.base_models||[],base_model_relation:descriptor.base_model_relation||'base_model'},
  profile:{file,sha256:sha256(compressed),decoded_sha256:sha256(raw),bytes:compressed.length,decoded_bytes:raw.length},
  evidence:{bom_directory:null,...(observationPath?{observation_path:observationPath}:{source_descriptor:descriptor,artifact_sha256}),payload_status:profile.scope.payload_status,completed_payload_files:profile.scope.completed_payload_files,planned_payload_files:profile.scope.planned_payload_files},
  source_url:descriptor.source_url,license_url:descriptor.license_url};
 const record=`records/${id}-${sha256(Buffer.from(JSON.stringify(row))).slice(0,16)}.json`;
 await writeImmutable(`${root}/${record}`,JSON.stringify(row)+'\n');return {record,file,id};
}
