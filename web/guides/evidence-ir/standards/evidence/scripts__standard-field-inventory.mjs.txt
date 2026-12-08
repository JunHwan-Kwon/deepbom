// Finite field inventory: each JSON Schema property declaration, plus SPDX 3 class inheritance.
import assert from 'node:assert/strict';
import {spdx23FieldSections} from '../config/spdx-23-field-sections.mjs';
import {readFileSync} from 'node:fs';
import {createHash} from 'node:crypto';
export const digest = value => createHash('sha256').update(value).digest('hex');
export const escapePointer = value => String(value).replaceAll('~','~0').replaceAll('/','~1');
const decodePointer = value => value.replaceAll('~1','/').replaceAll('~0','~');
export const versions = [
  {id:'spdx-3.0.1',standard:'SPDX',version:'3.0.1',specification:'https://spdx.github.io/spdx-spec/v3.0.1/',directory:'reference/spdx/3.0.1',main:'spdx-json-schema.json'},
  {id:'spdx-2.3',standard:'SPDX',version:'2.3',specification:'https://spdx.github.io/spdx-spec/v2.3/',directory:'reference/spdx/2.3',main:'spdx-schema.json'},
  {id:'cyclonedx-1.7',standard:'CycloneDX',version:'1.7',specification:'https://cyclonedx.org/docs/1.7/json/',directory:'reference/cyclonedx/1.7',main:'bom-1.7.schema.json'},
];
export function loadStandard(version) {
  const lock=JSON.parse(readFileSync(`${version.directory}/schema-lock.json`));
  const schemas=new Map(), sources=[];
  for (const filename of Object.keys(lock.files || {[version.main]:lock.sha256})) {
    const bytes=readFileSync(`${version.directory}/${filename}`), pin=lock.files?.[filename] || lock.sha256;
    assert.equal(digest(bytes),typeof pin==='string'?pin:pin.sha256,`Official source changed: ${filename}`);
    const url=pin.url || lock.source || `${lock.source_base_url}${filename}`;
    sources.push({file:filename,sha256:digest(bytes),url});
    if(filename.endsWith('.json')) schemas.set(filename,JSON.parse(bytes));
  }
  function resolve(ref,file) {
    const [external,fragment='']=ref.split('#');const target=external || file;
    assert(schemas.has(target),`Unresolved schema file: ${target}`);
    let node=schemas.get(target);
    for(const part of fragment.split('/').slice(1)) node=node?.[decodePointer(part)];
    assert(node!==undefined,`Unresolved schema pointer: ${ref}`);
    return {node,file:target,pointer:`#${fragment}`};
  }
  const declarations=[];
  function walk(node,file,pointer,conditions=[]) {
    if(!node || typeof node!=='object') return;
    if(node.$ref) resolve(node.$ref,file);
    if(node.properties) for(const [name,schema] of Object.entries(node.properties)) {
      declarations.push({id:`${file}${pointer}/properties/${escapePointer(name)}`,file,pointer:`${pointer}/properties/${escapePointer(name)}`,name,node:schema,required:node.required?.includes(name)||false,conditions:[...conditions,...(['if','dependentRequired','dependencies'].some(k=>k in node)?[`${pointer} (conditional object rules)`]:[])]});
    }
    for(const [key,value] of Object.entries(node)) {
      // Annotation text, enum data and examples are not schemas.
      if(['enum','const','default','examples','meta:enum'].includes(key)) continue;
      if(Array.isArray(value)) value.forEach((item,i)=>walk(item,file,`${pointer}/${key}/${i}`,['oneOf','anyOf'].includes(key)?[...conditions,`${pointer}/${key}/${i}`]:conditions));
      else if(value && typeof value==='object') walk(value,file,`${pointer}/${escapePointer(key)}`,['then','else','if'].includes(key)?[...conditions,`${pointer}/${key}`]:conditions);
    }
  }
  for(const [file,schema] of schemas) walk(schema,file,'#');
  const byId=new Map(declarations.map(d=>[d.id,d]));
  function constraints(node,file,seen=new Set()) {
    if(!node || typeof node!=='object') return {};
    const result={};
    if(node.$ref) {
      const ref=resolve(node.$ref,file), key=ref.file+ref.pointer;
      result.ref=key;
      if(!seen.has(key)) Object.assign(result,constraints(ref.node,ref.file,new Set([...seen,key])));
    }
    for(const key of ['type','format','pattern','minimum','maximum','exclusiveMinimum','exclusiveMaximum','minItems','maxItems','uniqueItems','minLength','maxLength','const','deprecated','additionalProperties','unevaluatedProperties']) {
      if(key in node && typeof node[key]!=='object') result[key]=node[key];
    }
    if(node.enum) {result.enumCount=node.enum.length; if(node.enum.length<=50) result.enum=node.enum;}
    for(const key of ['anyOf','oneOf','allOf']) if(node[key]) result[key]=node[key].map(n=>constraints(n,file,new Set(seen)));
    if(node.items) result.items=constraints(node.items,file,new Set(seen));
    return result;
  }
  function row(declaration) {
    const parts=declaration.pointer.slice(2).split('/').map(decodePointer);
    const label=parts.filter(p=>!['properties','definitions','$defs','items'].includes(p)).join('.').replace(/\.([0-9]+)(?=\.|$)/g,'[$1]');
    return {id:declaration.id,path:label || declaration.name,group:parts[0]==='definitions'?parts[1]:(parts[1]||'Document'),name:declaration.name,origins:[declaration.id],required:declaration.required,conditions:declaration.conditions,constraints:constraints(declaration.node,declaration.file)};
  }
  let fields;
  if(version.id!=='spdx-3.0.1') fields=declarations.map(row);
  else {
    const file=version.main, schema=schemas.get(file), used=new Set();fields=[];
    function collect(node,pointer,acc,required,seen=new Set()) {
      if(node.$ref) {
        const ref=resolve(node.$ref,file);
        if(!seen.has(ref.pointer)) collect(ref.node,ref.pointer,acc,required,new Set([...seen,ref.pointer]));
      }
      for(const name of node.required||[]) required.add(name);
      for(const name of Object.keys(node.properties||{})) {
        const id=`${file}${pointer}/properties/${escapePointer(name)}`;
        if(!acc.has(name)) acc.set(name,[]);
        acc.get(name).push(id);
      }
      (node.allOf||[]).forEach((child,i)=>collect(child,`${pointer}/allOf/${i}`,acc,required,seen));
    }
    for(const [className,definition] of Object.entries(schema.$defs)) {
      if(definition.if?.properties?.type?.const!==className || !definition.then) continue;
      const acc=new Map(), required=new Set();collect(definition.then,`#/$defs/${className}/then`,acc,required);
      const discriminator=`${file}#/$defs/${className}/if/properties/type`;
      if(acc.has('type')) acc.get('type').push(discriminator);
      for(const [name,origins] of acc) {
        origins.forEach(id=>used.add(id));
        const origin=origins.find(id=>id.includes('_props/'))||origins[0];
        const declaration=byId.get(origin);assert(declaration,origin);
        const base=row(declaration);
        const profile=className.includes('_')?className.split('_')[0]:'Core';
        fields.push({...base,id:`${className}.${name}`,path:`${className}.${name}`,group:className,profile,origins:[...new Set(origins)],required:required.has(name),conditions:[],className});
      }
    }
    for(const declaration of declarations) if(!used.has(declaration.id)) fields.push({...row(declaration),group:'JSON-LD serialization',profile:'Serialization'});
  }
  if(version.id==='spdx-2.3') {
    const bytes=readFileSync(`${version.directory}/field-metadata.json`);
    assert.equal(digest(bytes),readFileSync(`${version.directory}/field-metadata.sha256`,'utf8').trim(),'SPDX 2.3 normative metadata pin changed');
    const metadata=JSON.parse(bytes);
    sources.push({file:'field-metadata.json',sha256:digest(bytes),url:`https://github.com/spdx/spdx-spec/tree/${metadata.revision}/chapters`});
    for(const chapter of Object.values(metadata.chapters)) for(const rule of chapter.fields) {
      const path=spdx23FieldSections[rule.section];if(!path)continue;
      for(const field of fields.filter(f=>f.path===path||(path.startsWith('annotations.')&&f.path.endsWith(`.${path}`)))) {
        (field.normativeRules ||= []).push({section:rule.section,required:rule.required,cardinality:rule.cardinality,specification:rule.specification});
        if(/conditional|\bif\b/i.test(rule.cardinality+' '+rule.required))field.conditions.push(`SPDX §${rule.section}: ${rule.cardinality}`);
        if(rule.required==='Yes'&&!/^0\.\./.test(rule.cardinality))field.required=true;
      }
    }
  }
  if(version.id==='spdx-3.0.1') {
    const bytes=readFileSync(`${version.directory}/class-cardinalities.json`);
    assert.equal(digest(bytes),readFileSync(`${version.directory}/class-cardinalities.sha256`,'utf8').trim(),'Normative cardinality pin changed');
    const normative=JSON.parse(bytes);
    sources.push({file:'class-cardinalities.json',sha256:digest(bytes),url:version.specification,method:normative.method});
    for(const [className,table] of Object.entries(normative.classes)) for(const [name,rule] of Object.entries(table.fields)) {
      const field=fields.find(f=>f.id===`${className}.${name}`);
      assert(field,`Normative field absent from JSON Schema inventory: ${className}.${name}`);
      field.normative={...rule,classSpecification:table.url,sourceSha256:table.html_sha256};
      if(rule.min>0&&!field.required)field.normativeOverride=true;
      field.required=rule.min>0;
    }
    for(const field of fields) if(field.className&&!normative.classes[field.className]) field.profile='Serialization vocabulary wrapper';
  }
  fields.sort((a,b)=>a.path.localeCompare(b.path,'en')||a.id.localeCompare(b.id,'en'));
  assert.equal(new Set(fields.flatMap(f=>f.origins)).size,declarations.length,'Each official property declaration must be accounted for');
  return {version,schemas,sources,fields,declarations,byId,resolve};
}

// Trace fields actually emitted by the exporter back to schema declarations.
// Full official-schema validation happens before this structural trace; this is NOT a validator.
export function traceFields(standard,document) {
  const found=new Map();
  const record=(id,path)=>{if(!found.has(id))found.set(id,new Set());found.get(id).add(path);};
  if(standard.version.id==='spdx-3.0.1') {
    record(`${standard.version.main}#/properties/@context`,'$.@context');
    record(`${standard.version.main}#/then/properties/@graph`,'$.@graph');
    function walk(value,path) {
      if(Array.isArray(value)) {value.forEach(v=>walk(v,`${path}[*]`));return;}
      if(!value || typeof value!=='object') return;
      const here=value.type?`${path}[type=${value.type}]`:path;
      for(const [key,child] of Object.entries(value)) {
        if(value.type) record(`${value.type}.${key}`,`${here}.${key}`);
        walk(child,`${here}.${key}`);
      }
    }
    walk(document['@graph'],'$.@graph');return found;
  }
  function matches(value,node,file,seen=new Set()) {
    if(!node || typeof node!=='object') return node!==false;
    if(node.$ref) {
      const ref=standard.resolve(node.$ref,file),key=ref.file+ref.pointer;
      if(!seen.has(key)&&!matches(value,ref.node,ref.file,new Set([...seen,key]))) return false;
    }
    if(node.const!==undefined && value!==node.const) return false;
    if(node.enum && !node.enum.includes(value)) return false;
    const type=Array.isArray(value)?'array':value===null?'null':typeof value;
    if(node.type && !(Array.isArray(node.type)?node.type:[node.type]).some(t=>t===type||(t==='integer'&&Number.isInteger(value))))return false;
    if(node.required?.some(k=>!value || !(k in Object(value)))) return false;
    if(node.allOf?.some(n=>!matches(value,n,file,seen))) return false;
    for(const key of ['anyOf','oneOf']) if(node[key]&&!node[key].some(n=>matches(value,n,file,seen))) return false;
    return true;
  }
  function visit(value,node,file,pointer,path,chain=new Set()) {
    if(!node || typeof node!=='object') return;
    const key=file+pointer+' '+path;if(chain.has(key))return;
    const next=new Set([...chain,key]);
    if(node.$ref) {const ref=standard.resolve(node.$ref,file);visit(value,ref.node,ref.file,ref.pointer,path,next);}
    if(value && typeof value==='object'&&!Array.isArray(value)) for(const [name,child] of Object.entries(node.properties||{})) if(Object.hasOwn(value,name)) {
      const target=`${pointer}/properties/${escapePointer(name)}`;
      record(file+target,`${path}.${name}`);visit(value[name],child,file,target,`${path}.${name}`,next);
    }
    if(Array.isArray(value)&&node.items) value.forEach(child=>visit(child,node.items,file,`${pointer}/items`,`${path}[*]`,next));
    for(const keyword of ['allOf','anyOf','oneOf']) (node[keyword]||[]).forEach((child,i)=>{if(keyword==='allOf'||matches(value,child,file))visit(value,child,file,`${pointer}/${keyword}/${i}`,path,next);});
    if(node.if) {const key=matches(value,node.if,file)?'then':'else';if(node[key])visit(value,node[key],file,`${pointer}/${key}`,path,next);}
  }
  visit(document,standard.schemas.get(standard.version.main),standard.version.main,'#','$');return found;
}
