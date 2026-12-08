import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {createHash} from 'node:crypto';
import {gunzipSync} from 'node:zlib';
import {embeddedEvidence} from '../web/lib/bom-variants.js';
const base='evidence/models/observations/2026-12-08-expanded',sha=b=>createHash('sha256').update(b).digest('hex');
const catalog=JSON.parse(await readFile(`${base}/catalog.json`));
const source=JSON.parse(gunzipSync(await readFile('evidence/models/runs/2026-12-08-meta-access/evidence.json.gz')));
const variants=JSON.parse(await readFile('evidence/models/variants/2026-12-08-full-analysis/catalog.json'));
let tensors=0,declarations=0;
for(const row of catalog.models){
 const bytes=await readFile(`${base}/${row.file}`),raw=gunzipSync(bytes);assert.equal(sha(bytes),row.sha256);assert.equal(sha(raw),row.decoded_sha256);
 const data=JSON.parse(raw),old=source.rows.find(m=>m.repository===row.repository),variant=variants.models.find(m=>m.repository===row.repository);
 assert.equal(data.revision,old.revision);assert.equal(data.observed_structure.tensor_count,old.files.reduce((n,f)=>n+f.tensor_count,0));
 assert.equal(data.observed_structure.name_groups.reduce((n,g)=>n+g.tensor_count,0),row.tensor_count);
 assert.equal(data.observed_structure.dtype_inventory.reduce((n,g)=>n+g.tensor_count,0),row.tensor_count);
 assert.equal(data.observed_structure.storage_bytes_decimal,String(data.observed_structure.name_groups.reduce((n,g)=>n+BigInt(g.storage_bytes_decimal),0n)));
 assert.deepEqual(data.artifacts.map(a=>[a.path,a.header_sha256]).sort(),old.files.map(f=>[f.path,f.header_sha256]).sort());
 const original=embeddedEvidence(JSON.parse(await readFile(variant.downloads.extended['cyclonedx-1.7'].path)));
 const model=original.blocks.find(b=>b.name==='model');const compressed=Buffer.from(model.content,'base64');assert.equal(sha(compressed),model.compressed_sha256);
 const decoded=gunzipSync(compressed);assert.equal(sha(decoded),model.sha256);
 assert.deepEqual(data.configuration_documents,JSON.parse(decoded).metadata,'Every original configuration document is retained');
 assert.equal(data.quantization.observed_quantization.status,'recorded');
 tensors+=row.tensor_count;declarations+=row.raw_quantization_declarations;
}
assert.equal(catalog.models.length,source.rows.length);
console.log(`${catalog.models.length} model observations: ${tensors} tensors and ${declarations} unfiltered quantization declarations conserved; original configs and artifact identities match.`);
