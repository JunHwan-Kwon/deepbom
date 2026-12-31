import assert from 'node:assert/strict';
import {readFile,mkdtemp,writeFile,rm} from 'node:fs/promises';
import {join} from 'node:path';
import {tmpdir} from 'node:os';
import AdmZip from 'adm-zip';
import {audit} from '../sdk/index.mjs';
import {message,stringField,bytesField} from './onnx-proto-fixture.mjs';
import {disclosureCategories,createDisclosureReview} from '../web/lib/release-disclosure.js';
import {buildReviewerRecord} from '../web/lib/reviewer-evidence.js';
import {reviewBundle} from '../web/lib/reviewer-exports.js';
import {wordSourceAliases} from '../web/lib/reviewer-docx.js';
import {canonicalJson} from '../web/lib/report-utils.js';
import {sha256TextHex} from '../web/lib/sha256-sync.js';
import {initializeNumericalWasm} from '../web/lib/numerical-wasm.js';
await initializeNumericalWasm();
const secrets=['/home/reviewer/training/run','researcher@example.invalid','training-node.local','/data/hospital_A/patients/2025-03/','hf_'+'A1b2C3d4'.repeat(5)];
for(const path of ['/srv/models/private','/root/training','/scratch/user/run','/nfs/research/model','/unusual/root/model','C:\\data\\training\\model','D:/scratch/model','\\\\server\\share\\model'])assert(disclosureCategories(path).includes('Local path'));
for(const token of ['ghp_'+'a'.repeat(36),'github_pat_'+'A1'.repeat(30),'AKIA'+'A'.repeat(16),'sk-'+'a'.repeat(32),'xoxb-'+'a'.repeat(20),'eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ0ZXN0In0.c2lnbmF0dXJlMTIz','-----BEGIN PRIVATE KEY-----','q1W2e3R4t5Y6u7I8o9P0aAsSdDfFgGhH'])assert(disclosureCategories(token).includes('Credential-like string'));
for(const text of ['Ordinary model description','Conv_123_weights','a'.repeat(64),'https://example.org/models/test'])assert(!disclosureCategories(text).some(c=>c!=='URL'));
const bounded=createDisclosureReview({maxString:16,maxNodes:3});bounded.scan({sha256:'a'.repeat(64)},['x'.repeat(50),'hello'],'/metadata');assert(bounded.result().scan_limited);
const dir=await mkdtemp(join(tmpdir(),'deepbom-disclosure-'));
try{
 const bytes=message([await readFile('web/samples/mnist-8.onnx'),stringField(6,secrets.slice(0,3).join(' ')),...secrets.slice(3).map((v,i)=>bytesField(14,message([stringField(1,'review_field_'+i),stringField(2,v)])))]);
 const filename=join(dir,'mnist-disclosure.onnx');await writeFile(filename,bytes);
 const envelope=await audit(filename),before=canonicalJson(envelope),record=buildReviewerRecord([{name:'mnist-envelope.json',document:envelope}]);
 const categories=new Set(record.disclosure_review.candidates.map(c=>c.category));for(const c of ['Local path','Email-like string','Internal-host-like string','Credential-like string'])assert(categories.has(c));
 for(const value of secrets.slice(3))assert(record.disclosure_review.candidates.some(c=>c.value_sha256===sha256TextHex(value)));
 assert(!record.disclosure_review.candidates.some(c=>c.source.json_pointer.includes('excluded_json_pointers')),'IR locations were scanned as model metadata');
 const zip=new AdmZip(Buffer.from(await(await reviewBundle(record,[envelope])).arrayBuffer()));
 for(const entry of zip.getEntries()){
  if(/\.(csv|html)$/.test(entry.entryName))for(const secret of secrets)assert(!entry.getData().toString().includes(secret),entry.entryName+' leaked a value');
  if(/\.(docx|xlsx)$/.test(entry.entryName))for(const part of new AdmZip(entry.getData()).getEntries())for(const secret of secrets)assert(!part.getData().toString().includes(secret),entry.entryName+' leaked a value');
 }
 assert.equal(canonicalJson(envelope),before,'source evidence changed');
 const aliases=wordSourceAliases(record);assert.equal(aliases[0].sha256,sha256TextHex(before));
 const doc=new AdmZip(zip.readFile('review.docx')),xml=doc.readAsText('word/document.xml'),styles=doc.readAsText('word/styles.xml');
 for(const expected of ['w:val="Heading1"','TOC','w:tblHeader','w:tblBorders','w:shd','S1:/','Statement of applicability'])assert(xml.includes(expected),expected);
 assert(styles.includes('w:outlineLvl'));assert(xml.includes(aliases[0].sha256));assert(zip.readAsText('review.json').includes('canonical_complete_document'));
 console.log('Disclosure: real MNIST metadata, extended paths and credential families, bounds, ordinary controls, internal-path exclusion, all human export redaction, original-source identity and Word navigation/aliases passed.');
}finally{await rm(dir,{recursive:true,force:true});}
