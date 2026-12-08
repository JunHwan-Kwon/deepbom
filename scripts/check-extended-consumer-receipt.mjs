import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {createHash} from 'node:crypto';
const receipt=JSON.parse(await readFile('evidence/models/variants/2026-12-08-full-analysis/validation-cyclonedx-cli.json','utf8'));
const catalog=JSON.parse(await readFile('evidence/models/variants/2026-12-08-full-analysis/catalog.json','utf8'));
const expected=catalog.models.flatMap(m=>['standard','extended'].map(v=>m.downloads[v]['cyclonedx-1.7'].path)).sort();
assert.equal(receipt.passed,expected.length);assert.deepEqual(receipt.documents.map(d=>d.path).sort(),expected);
for(const row of receipt.documents){assert.equal(row.status,'pass');assert.equal(createHash('sha256').update(await readFile(row.path)).digest('hex'),row.sha256);}
console.log(`${expected.length} published CycloneDX BOMs exactly match the independent CLI validation receipt`);
