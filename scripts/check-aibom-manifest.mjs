import assert from 'node:assert/strict';
import {mkdtemp,writeFile,rm,symlink} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import path from 'node:path';
import {spawnSync} from 'node:child_process';
import {createManifest,verifyManifest} from '../skills/deepbom-aibom/scripts/manifest.mjs';
const root=await mkdtemp(path.join(tmpdir(),'deepbom-manifest-'));let passed=0;
try{
 await writeFile(root+'/model.bin',Buffer.from([0,1,2,3]));await writeFile(root+'/bom.json','{}');
 const manifest=await createManifest(root,['model.bin','bom.json']);assert.deepEqual(manifest.files.map(f=>f.path),['bom.json','model.bin']);assert.equal((await verifyManifest(root,manifest)).status,'pass');passed++;
 await writeFile(root+'/model.bin',Buffer.from([0,1,2,4]));const tampered=await verifyManifest(root,manifest);assert.equal(tampered.status,'fail');assert.equal(tampered.signature_verified,false);passed++;
 await rm(root+'/model.bin');assert.equal((await verifyManifest(root,manifest)).files[1].status,'unavailable');passed++;
 await assert.rejects(createManifest(root,['../escape']));await assert.rejects(createManifest(root,['bom.json','bom.json']));passed++;
 await symlink('/etc/passwd',root+'/outside');await assert.rejects(createManifest(root,['outside']),/escapes root/);passed++;
 const duplicated={...manifest,files:[manifest.files[0],manifest.files[0]]};await assert.rejects(verifyManifest(root,duplicated),/duplicate/);passed++;
 const script=path.resolve('skills/deepbom-aibom/scripts/manifest.mjs');
 const args=[script,'create','--root',root,'--out',root+'/manifest.json','bom.json'];
 assert.equal(spawnSync(process.execPath,args).status,0);assert.notEqual(spawnSync(process.execPath,args).status,0);passed++;
 assert.equal(spawnSync(process.execPath,[script,'verify','--root',root,'--manifest',root+'/manifest.json']).status,0);
 await writeFile(root+'/bom.json','{"changed":true}');assert.notEqual(spawnSync(process.execPath,[script,'verify','--root',root,'--manifest',root+'/manifest.json']).status,0);passed++;
 console.log('AI BOM manifest: '+passed+' checks passed; tamper, missing files, escape paths and overwrite rejected.');
}finally{await rm(root,{recursive:true,force:true});}
