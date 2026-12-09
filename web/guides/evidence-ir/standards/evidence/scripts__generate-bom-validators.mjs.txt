import {readFile,writeFile,mkdir} from 'node:fs/promises';
import {createHash} from 'node:crypto';
import Ajv from 'ajv';
import Ajv2020 from 'ajv/dist/2020.js';
import addFormats from 'ajv-formats';
import addDraft2019Formats from 'ajv-formats-draft2019';
import {_} from 'ajv/dist/compile/codegen/index.js';
import standalone from 'ajv/dist/standalone/index.js';
import {build} from 'esbuild';
import {writeBomDistributionNotices} from './bom-distribution-notices.mjs';
const distributionMetafiles=[];
const specs=[...['1.4','1.5','1.6','1.7'].map(v=>['cyclonedx-'+v,'reference/cyclonedx/'+v,'bom-'+v+'.schema.json']),['spdx-2.3','reference/spdx/2.3','spdx-schema.json'],['spdx-3.0.1','reference/spdx/3.0.1','spdx-json-schema.json']];
const sha=b=>createHash('sha256').update(b).digest('hex');
for(const [id,dir,main] of specs){
 const lock=JSON.parse(await readFile(`${dir}/schema-lock.json`,'utf8'));
 const ajv=new (id==='spdx-3.0.1'?Ajv2020:Ajv)({strict:false,allErrors:false,code:{source:true,esm:true},inlineRefs:false,validateFormats:true});
 addFormats(ajv);if(id.startsWith('cyclonedx-'))addDraft2019Formats(ajv);
 const schemas={};for(const [file,pin]of Object.entries(lock.files||{[main]:lock.sha256})){
  const b=await readFile(`${dir}/${file}`);if(sha(b)!==(typeof pin==='string'?pin:pin.sha256))throw Error(`Schema pin changed: ${file}`);
  if(file.endsWith('.json'))schemas[file]=JSON.parse(b);
 }
 for(const [file,schema]of Object.entries(schemas))if(file!==main)ajv.addSchema(schema);
 if(id.startsWith('cyclonedx-'))ajv.opts.code.formats=_`Object.assign({}, require('ajv-formats/dist/formats').fullFormats, require('ajv-formats-draft2019/formats'))`;
 const code=standalone(ajv,ajv.compile(schemas[main]));
 const result=await build({stdin:{contents:code,resolveDir:process.cwd()},bundle:true,platform:'browser',format:'esm',minify:true,write:false,metafile:true});
 distributionMetafiles.push(result.metafile);
 if(Object.values(result.metafile.outputs).some(o=>o.imports.length))throw Error('Runtime dependency in standalone validator');
 const output='// Generated from pinned official schemas by scripts/generate-bom-validators.mjs.\n'+result.outputFiles[0].text;
 const target=`web/lib/bom-validators/${id}.js`;await mkdir('web/lib/bom-validators',{recursive:true});
 if(process.argv.includes('--check')){if(await readFile(target,'utf8')!==output)throw Error(`Stale validator: ${target}`);}else await writeFile(target,output);
 console.log(`${id}: ${Buffer.byteLength(output)} bytes`);
}
const rules=await readFile('reference/spdx/3.0.1/class-cardinalities.json');
if(sha(rules)!==(await readFile('reference/spdx/3.0.1/class-cardinalities.sha256','utf8')).trim())throw Error('Cardinality pin changed');
const source=JSON.parse(rules),classes=Object.fromEntries(Object.entries(source.classes).map(([key,v])=>[key,Object.fromEntries(Object.entries(v.fields).map(([field,r])=>[field,{min:r.min,max:r.max}]))]));
const code=`// Generated from the pinned human-readable SPDX 3.0.1 class tables.\nexport const SPDX_CLASS_CARDINALITIES=${JSON.stringify(classes)};\n`;
const target='web/lib/bom-validators/spdx-cardinalities.js';if(process.argv.includes('--check')){if(await readFile(target,'utf8')!==code)throw Error('Stale normative rules');}else await writeFile(target,code);
// Reference-only grammar: follows schema composition without shipping another full schema.
const cdx=JSON.parse(await readFile('reference/cyclonedx/1.7/bom-1.7.schema.json'));
function grammar(s){
 if(!s||typeof s!=='object')return {};
 if(s.$ref==='#/definitions/refLinkType')return {link:true};
 const out={};if(s.$ref?.startsWith('#/definitions/'))out.ref=s.$ref.slice(14);
 if(s.properties)out.properties=Object.fromEntries(Object.entries(s.properties).map(([k,v])=>[k,grammar(v)]));
 if(s.items&&!Array.isArray(s.items))out.items=grammar(s.items);
 const branches=['allOf','anyOf','oneOf'].flatMap(k=>s[k]||[]);if(branches.length)out.branches=branches.map(grammar);
 return out;
}
const refGrammar={root:grammar(cdx),definitions:Object.fromEntries(Object.entries(cdx.definitions).map(([k,v])=>[k,grammar(v)]))};
const refCode=`// Generated reference grammar from the pinned CycloneDX 1.7 schema.\nexport const CDX_REFERENCE_GRAMMAR=${JSON.stringify(refGrammar)};\n`;
const refTarget='web/lib/bom-validators/cdx-references.js';if(process.argv.includes('--check')){if(await readFile(refTarget,'utf8')!==refCode)throw Error('Stale reference grammar');}else await writeFile(refTarget,refCode);
await writeBomDistributionNotices(distributionMetafiles,{check:process.argv.includes('--check')});

// Rewrite RDF references only; never literal publisher text or evidence JSON.
const context=JSON.parse(await readFile('reference/spdx/3.0.1/spdx-context.jsonld','utf8'))['@context'];
const identityTerms=Object.entries(context).filter(([,v])=>v==='@id'||v&&typeof v==='object'&&['@id','@vocab'].includes(v['@type'])&&!v['@context']).map(([k])=>k);
const identityCode=`// Generated from the pinned SPDX 3.0.1 JSON-LD context.\nexport const SPDX_IDENTITY_TERMS=${JSON.stringify(identityTerms)};\n`;
const identityTarget='web/lib/bom-validators/spdx-identity-terms.js';
if(process.argv.includes('--check')){if(await readFile(identityTarget,'utf8')!==identityCode)throw Error('Stale SPDX identity terms');}else await writeFile(identityTarget,identityCode);
