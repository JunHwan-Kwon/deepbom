import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {createHash} from 'node:crypto';
import {validateStandardBom} from '../web/lib/bom-input.js';
import {enrichLibraryBom} from './library-bom-metadata.mjs';
const rows=JSON.parse(await readFile('web/data/discovery.json')).entries.filter(r=>r.kind==='model');
let declared=0,suppliers=0;
for(const row of rows){
 assert(row.bom?.startsWith('/search/data/boms/'),row.id);
 const bytes=await readFile('web'+row.bom),bom=JSON.parse(bytes),component=bom.metadata.component;
 assert(row.bom.includes(createHash('sha256').update(bytes).digest('hex')));
 validateStandardBom(bom,'cyclonedx-1.7');
 assert.match(bom.serialNumber,/^urn:uuid:[a-f0-9-]{36}$/);
 assert(Number.isFinite(Date.parse(bom.metadata.timestamp)));
 assert(bom.metadata.tools.components.some(t=>t.name==='DEEPBOM library metadata exporter'&&t.version));
 if(row.license&&!['NOASSERTION','unknown'].includes(row.license)){assert(component.licenses?.length,row.id);declared++;}
 if(row.artifact_sha256)assert(component.hashes.some(h=>h.alg==='SHA-256'&&h.content===row.artifact_sha256));
 if(component.supplier){suppliers++;assert(component.publisher);assert(component.properties.some(p=>p.name==='deepbom:supplier_basis'));}
 const source=row.bom_source.startsWith('/')?'web'+row.bom_source:row.bom_source.replace('https://raw.githubusercontent.com/JunHwan-Kwon/deepbom/main/','');
 const original=JSON.parse(await readFile(source));
 assert.deepEqual(bom.components,original.components,'No inferred dependencies or tensor evidence');
 assert.deepEqual(bom.dependencies,original.dependencies);
 assert.deepEqual(bom.compositions,original.compositions);
}
const original={bomFormat:'CycloneDX',specVersion:'1.7',version:1,metadata:{component:{type:'machine-learning-model',name:'unknown'}}};
const unknown=enrichLibraryBom(original,{title:'Unknown/model',revision:'a'.repeat(64)},{sourceSha256:'0'.repeat(64),sourceUrl:'https://example.org/source.json'});
assert(!unknown.metadata.component.licenses);assert(!unknown.metadata.component.supplier);assert(!unknown.metadata.component.purl);
assert(!original.serialNumber,'Projection does not mutate archived source');
console.log(`${rows.length} library BOMs: schema, immutable-source preservation, native metadata; ${declared} declared licenses, ${suppliers} repository-owner suppliers.`);
