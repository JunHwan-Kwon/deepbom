import assert from 'node:assert/strict';
import {spawnSync} from 'node:child_process';
import {readFile,writeFile} from 'node:fs/promises';
const cli=process.argv[2]||process.env.CYCLONEDX_CLI;
if(!cli)throw Error('Provide a pinned CycloneDX CLI 0.33.1 executable path. Run check-bom-integration.mjs first.');
const dir='.local-validation/bom-integration-20261207',records=[];
for(const version of ['1.4','1.5','1.6','1.7']){
 const file=dir+'/merged-'+version+'.cdx.json';
 const run=spawnSync(cli,['validate','--input-file',file,'--input-version','v1_7','--fail-on-errors'],{encoding:'utf8'});
 assert.equal(run.status,0,run.stdout+run.stderr);records.push({input_version:version,validation:'passed'});
}
const original=dir+'/merged-1.6.cdx.json',destination=dir+'/consumer-roundtrip.cdx.json';
const run=spawnSync(cli,['convert','--input-file',original,'--output-file',destination,'--output-version','v1_7','--output-format','json'],{encoding:'utf8'});
assert.equal(run.status,0,run.stderr);
const source=JSON.parse(await readFile(original,'utf8')),roundtrip=JSON.parse(await readFile(destination,'utf8'));
const a=source.components.find(c=>c.type==='machine-learning-model'),b=roundtrip.components.find(c=>c['bom-ref']===a['bom-ref']);
for(const key of ['name','type','hashes','properties'])assert.deepEqual(b[key],a[key],key);
assert.deepEqual(source.dependencies,roundtrip.dependencies);
function normalize(value){if(Array.isArray(value))return value.map(normalize);if(value&&typeof value==='object')return Object.fromEntries(Object.entries(value).map(([k,v])=>[k,normalize(v)]));return typeof value==='string'&&/^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.000)?Z$/.test(value)?new Date(value).toISOString():value;}
assert.deepEqual(normalize(source.declarations),normalize(roundtrip.declarations));
assert.deepEqual(a.evidence.identity,Array.isArray(b.evidence.identity)?b.evidence.identity:[b.evidence.identity]);
const {properties,...nativeCard}=a.modelCard;
assert.deepEqual(b.modelCard,nativeCard,'Only the independently observed nested properties omission is accepted');
assert(properties.length>0,'Fixture must exercise the consumer omission');
for(const property of properties)assert(b.properties.some(p=>p.name===property.name&&p.value===property.value),'Mirrored model-card property must survive');
const embedded=JSON.parse(b.properties.find(p=>p.name==='deepbom:integration:sourceBom').value);
const originalSource=JSON.parse(await readFile(dir+'/tested-model.cdx.json','utf8'));
assert.deepEqual(embedded,originalSource);
assert.deepEqual(embedded.metadata.component.modelCard,originalSource.metadata.component.modelCard,'Original context is still recoverable');
await writeFile(dir+'/official-consumer-validation.json',JSON.stringify({tool:'CycloneDX CLI',version:'0.33.1',records,round_trip:{identity:'preserved',properties:'preserved',evidence:'preserved',dependencies:'preserved',model_card_native_fields:'preserved',consumer_omission:'modelCard.properties',normalizations:['timestamp lexical form','singleton evidence.identity array to object','optional $schema omitted'],omitted_properties_preserved_in:['component.properties','deepbom:integration:sourceBom']}},null,2));
console.log('Official CycloneDX CLI: four versions validated; model-card extension omission compensated by preserved component properties and original source BOM.');
