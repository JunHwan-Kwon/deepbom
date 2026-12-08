import {isSpdxLicenseExpression} from './spdx-license-declaration.js';
import {CDX_REFERENCE_GRAMMAR as cdxGrammar} from './bom-validators/cdx-references.js';
import {SPDX_CLASS_CARDINALITIES} from './bom-validators/spdx-cardinalities.js';
const noLicense=/^https:\/\/spdx.org\/rdf\/3.0.1\/terms\/ExpandedLicensing\/(NoAssertion|None)License$/;
const fail=message=>{throw Error(`BOM semantic validation: ${message}`);};
export function validateBomSemantics(document,standard) {
 if(standard==='spdx-3.0.1')return spdx3(document);
 if(standard==='spdx-2.3')return spdx2(document);
 const ids=new Set(), references=[];
 function walk(value){if(!value||typeof value!=='object')return;if(Array.isArray(value)){value.forEach(walk);return;}
  if(value['bom-ref']){if(ids.has(value['bom-ref']))fail(`duplicate bom-ref ${value['bom-ref']}`);ids.add(value['bom-ref']);}
  for(const [key,child]of Object.entries(value)){if(key==='dependencies')for(const dep of child){references.push(dep.ref,...(dep.dependsOn||[]),...(dep.provides||[]));}walk(child);}
 }
 walk(document);
 function refs(value,rule,depth=0){
  if(!rule||depth>128)return;
  if(rule.link&&typeof value==='string')references.push(value);
  if(rule.ref)refs(value,cdxGrammar.definitions[rule.ref],depth+1);
  if(rule.items&&Array.isArray(value))for(const item of value)refs(item,rule.items,depth+1);
  if(value&&typeof value==='object'&&!Array.isArray(value))for(const [key,child]of Object.entries(rule.properties||{}))if(Object.hasOwn(value,key))refs(value[key],child,depth+1);
  for(const branch of rule.branches||[])refs(value,branch,depth+1);
 }
 refs(document,cdxGrammar.root);
 for(const ref of references)if(!ids.has(ref)&&!ref.startsWith('urn:cdx:'))fail(`unresolved BOM reference ${ref}`);
}
function licenseExpression(value,custom,external=new Set(),allowUnknown=false){
 if(allowUnknown&&['NONE','NOASSERTION'].includes(value))return;
 if(typeof value!=='string')fail('license expression must be a string');
 const mapped=value.replace(/(?:DocumentRef-[A-Za-z0-9.-]+:)?LicenseRef-[A-Za-z0-9.-]+/g,id=>{
  if(id.startsWith('DocumentRef-')?external.has(id.split(':')[0]):custom.has(id))return 'MIT';
  fail(`unresolved license reference ${id}`);
 });
 if(!isSpdxLicenseExpression(mapped))fail(`invalid or unknown SPDX license expression: ${value}`);
}
function spdx2(doc){
 const elements=[{SPDXID:doc.SPDXID},...(doc.packages||[]),...(doc.files||[]),...(doc.snippets||[])],ids=new Set();
 for(const el of elements){if(ids.has(el.SPDXID))fail(`duplicate SPDXID ${el.SPDXID}`);ids.add(el.SPDXID);}
 const external=new Set((doc.externalDocumentRefs||[]).map(r=>r.externalDocumentId));
 const custom=new Set((doc.hasExtractedLicensingInfos||[]).map(r=>r.licenseId));
 for(const el of [...(doc.packages||[]),...(doc.files||[]),...(doc.snippets||[])])for(const key of ['licenseDeclared','licenseConcluded','licenseInfoFromFiles','licenseInfoInFiles','licenseInfoInSnippets'])for(const v of el[key]===undefined?[]:Array.isArray(el[key])?el[key]:[el[key]])licenseExpression(v,custom,external,true);
 const resolves=id=>ids.has(id)||['NONE','NOASSERTION'].includes(id)||(/^DocumentRef-[^:]+:SPDXRef-/.test(id)&&external.has(id.split(':')[0]));
 for(const id of doc.documentDescribes||[])if(!resolves(id))fail(`unresolved described element ${id}`);
 for(const rel of doc.relationships||[])for(const id of [rel.spdxElementId,rel.relatedSpdxElement])if(!resolves(id))fail(`unresolved relationship ${id}`);
 for(const file of doc.files||[]){if(!file.checksums?.some(h=>h.algorithm==='SHA1'))fail(`SPDX File ${file.SPDXID} requires SHA1`);for(const id of file.fileDependencies||[])if(!resolves(id))fail(`unresolved file dependency ${id}`);}
 for(const pkg of doc.packages||[]){
  if(pkg.filesAnalyzed===false&&(pkg.packageVerificationCode||pkg.licenseInfoFromFiles))fail('filesAnalyzed=false excludes verification code and licenseInfoFromFiles');
  if(pkg.filesAnalyzed!==false&&(!pkg.packageVerificationCode||!pkg.licenseInfoFromFiles?.length))fail('analyzed package requires verification code and licenseInfoFromFiles');
  for(const id of pkg.hasFiles||[])if(!(doc.files||[]).some(f=>f.SPDXID===id))fail(`unresolved package file ${id}`);
 }
 for(const sn of doc.snippets||[]){if(!(doc.files||[]).some(f=>f.SPDXID===sn.snippetFromFile))fail('snippet must resolve to an SPDX File');for(const r of sn.ranges||[])for(const end of [r.startPointer,r.endPointer])if(!resolves(end.reference))fail('unresolved snippet pointer');}
}
function spdx3(doc){
 const graph=doc['@graph'],ids=new Map();
 function normative(value){if(!value||typeof value!=='object')return;if(Array.isArray(value)){value.forEach(normative);return;}const rules=SPDX_CLASS_CARDINALITIES[value.type];if(rules)for(const [key,{min,max}]of Object.entries(rules)){const v=value[key],count=v===undefined||v===null?0:Array.isArray(v)?v.length:1;if(count<min||(max!=='*'&&count>Number(max)))fail(`${value.type}.${key} requires ${min}..${max} values`);}Object.values(value).forEach(normative);}
 normative(graph);
 for(const row of graph){const id=row.spdxId||row['@id'];if(!id||ids.has(id))fail(`missing/duplicate graph identity ${id}`);ids.set(id,row);}
 const docs=graph.filter(r=>r.type==='SpdxDocument');if(docs.length!==1)fail('exactly one SpdxDocument is required');
 const external=new Set((docs[0].externalMap||[]).map(x=>x.externalSpdxId));
 const resolves=id=>ids.has(id)||external.has(id)||noLicense.test(id);
 const licenseTypes=new Set(['simplelicensing_LicenseExpression','expandedlicensing_ListedLicense','expandedlicensing_CustomLicense','expandedlicensing_ConjunctiveLicenseSet','expandedlicensing_DisjunctiveLicenseSet','expandedlicensing_OrLaterOperator','expandedlicensing_WithAdditionOperator']);
 for(const row of graph){
  const rules=SPDX_CLASS_CARDINALITIES[row.type];if(!rules)fail(`unsupported graph class ${row.type}`);
  for(const [key,{min,max}]of Object.entries(rules)){
   const value=row[key],count=value===undefined||value===null?0:Array.isArray(value)?value.length:1;
   if(count<min||(max!=='*'&&count>Number(max)))fail(`${row.type}.${key} requires ${min}..${max} values`);
  }
  if(row.creationInfo&&ids.get(row.creationInfo)?.type!=='CreationInfo')fail('creationInfo must resolve to CreationInfo');
  if(row.type==='CreationInfo'){
   if(row.specVersion!=='3.0.1')fail('creation specVersion must be 3.0.1');
   for(const id of row.createdBy||[])if(!['Agent','Person','Organization','SoftwareAgent'].includes(ids.get(id)?.type))fail('createdBy must resolve to an agent');
  }
  for(const key of ['suppliedBy','originatedBy'])for(const id of row[key]===undefined?[]:Array.isArray(row[key])?row[key]:[row[key]])if(!['Agent','Person','Organization','SoftwareAgent'].includes(ids.get(id)?.type))fail(`${key} must resolve to an agent`);
  for(const key of ['element','rootElement'])for(const id of row[key]||[])if(!resolves(id))fail(`unresolved ${key}: ${id}`);
  if(row.type==='Annotation'&&!resolves(row.subject))fail('unresolved annotation subject');
  if(row.type.endsWith('Relationship')){
   for(const id of [row.from,...row.to])if(!resolves(id))fail(`unresolved relationship ${id}`);
   if(['hasDeclaredLicense','hasConcludedLicense'].includes(row.relationshipType))for(const id of row.to)if(!noLicense.test(id)&&!licenseTypes.has(ids.get(id)?.type))fail('license relationship target must be AnyLicenseInfo');
  }
  if(row.type==='ai_AIPackage')for(const type of ['hasDeclaredLicense','hasConcludedLicense']){
   const rels=graph.filter(r=>r.type==='Relationship'&&r.from===row.spdxId&&r.relationshipType===type);
   if(rels.length!==1||rels[0].to.length!==1)fail(`AI Package requires exactly one ${type} target`);
  }
  if(row.type==='simplelicensing_LicenseExpression')licenseExpression(row.simplelicensing_licenseExpression,new Set((row.simplelicensing_customIdToUri||[]).map(x=>x.key)));
  if(row.type==='simplelicensing_LicenseExpression')for(const entry of row.simplelicensing_customIdToUri||[])if(!resolves(entry.value))fail('unresolved custom license mapping');
 }
}
