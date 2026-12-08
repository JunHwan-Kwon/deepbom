import {mkdir,readFile,writeFile,copyFile} from 'node:fs/promises';
import path from 'node:path';
import {createZipBlob} from '../web/lib/zip.js';
export async function buildAibomSkill(root,dist){
 const names=['SKILL.md','assets/SOURCES.md','references/field-map.md','scripts/manifest.mjs','LICENSE','NOTICE'];
 const files=[];
 for(const name of names){
  const data=await readFile(path.join(root,'skills/deepbom-aibom',name));
  const dest=path.join(dist,'skills/deepbom-aibom',name);await mkdir(path.dirname(dest),{recursive:true});
  await copyFile(path.join(root,'skills/deepbom-aibom',name),dest);files.push({name:'deepbom-aibom/'+name,data});
 }
 const blob=createZipBlob(files,{timestamp:new Date('2026-12-07T00:00:00Z')});
 await writeFile(path.join(dist,'skills/deepbom-aibom.zip'),Buffer.from(await blob.arrayBuffer()));
}
