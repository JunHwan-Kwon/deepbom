import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {createHash} from 'node:crypto';
import AdmZip from 'adm-zip';

const sha=bytes=>createHash('sha256').update(bytes).digest('hex');
export function checkBomDistribution(){
 const license=readFileSync('channels/LICENSE');
 for(const [archive,prefix] of [
  ['dist/skills/deepbom-aibom.zip','deepbom-aibom/'],
  ['dist/guides/reference/aibom-authoring/example.zip',''],
 ]){
  const zip=new AdmZip(archive),entries=zip.getEntries().filter(e=>!e.isDirectory);
  assert.deepEqual(zip.readFile(prefix+'LICENSE'),license,archive+': missing or changed license');
  assert.match(zip.readAsText(prefix+'NOTICE'),/Copyright 2026 Jun-Hwan Kwon/);
  assert.match(zip.readAsText(prefix+'NOTICE'),/Apache-2.0/);
  if(!prefix){
   const manifest=JSON.parse(zip.readAsText('release.manifest.json'));
   assert.deepEqual(entries.map(e=>e.entryName).sort(),[...manifest.files.map(f=>f.path),'release.manifest.json'].sort(),'Every delivered example file must be hash-bound');
   for(const file of manifest.files)assert.equal(sha(zip.readFile(file.path)),file.sha256,file.path);
  }
 }
 assert.deepEqual(readFileSync('dist/web/NOTICE.txt'),readFileSync('web/NOTICE.txt'),'Deployed third-party notices drifted');
 console.log('BOM distribution: archive licenses, full example manifest and deployed notices passed.');
}
