import {reviewReleaseManifest,reviewScopePlan,reviewLogFingerprints,reviewInventoryBom,reviewThreatInputs} from '../web/lib/reviewer-deliverables.js';
import {createReadStream} from 'node:fs';
import {createHash} from 'node:crypto';
import {readFile,stat} from 'node:fs/promises';
import path from 'node:path';
import {parseStrictJson} from '../web/lib/metadata-model-adapters.js';
import {initializeNumericalWasm} from '../web/lib/numerical-wasm.js';
import {buildReviewerRecord,reviewDeclarationsTemplate,attachReviewerFileChecks} from '../web/lib/reviewer-evidence.js';
import {reviewerHtml,reviewTables,reviewCsv,reviewXlsx,reviewDocx,reviewBundle} from '../web/lib/reviewer-exports.js';
import {linkReceipts,validateReceiptChain} from '../web/lib/receipt-chain.js';
import {writeOutputAtomically,assertOutputPreservesInputs} from './deepbom-automation.mjs';
export async function runReviewerCommand(argv){
 if(argv.includes('--help')||!argv.length){process.stdout.write('Usage: deepbom review evidence.json [more.json] --format json|html|csv|xlsx|docx|bundle|cyclonedx|release-manifest|scope-plan|log-fingerprints|threat-inputs --output FILE\n       deepbom review --declarations-template --output declarations.json\n       deepbom receipts receipt1.json receipt2.json --output chain.json\n       deepbom receipts --previous chain.json next-receipt.json --output continued.json\nUse --format csv --table inventory|intake|risk_inputs|soa|evidence_gaps (or another named workbook table).\nUse --artifact FILE (repeatable) to compare full local file hashes. Source digest checks do not authenticate a publisher or repeat an analysis. Inputs stay on this machine.\n');return;}
 const chain=argv[0]==='--chain';if(chain)argv=argv.slice(1);
 const opts={format:'json'},inputs=[],artifacts=[],seen=new Set();
 for(let i=0;i<argv.length;i++){
  const arg=argv[i];if(['--format','--output','--declarations','--previous','--table'].includes(arg)){
   if(!argv[i+1]||argv[i+1].startsWith('--'))throw Error('Missing option value.');const key=arg.slice(2);if(seen.has(key))throw Error('Duplicate option.');seen.add(key);opts[key]=argv[++i];
  }else if(arg==='--artifact'){if(!argv[i+1]||argv[i+1].startsWith('--'))throw Error('Missing original file.');artifacts.push(argv[++i]);}
  else if(arg==='--declarations-template')opts.template=true;
  else if(arg==='--no-clobber')opts.noClobber=true;
  else if(arg.startsWith('-'))throw Error('Unknown review option.');else inputs.push(arg);
 }
 if(!['json','html','csv','xlsx','docx','bundle','cyclonedx','release-manifest','scope-plan','log-fingerprints','threat-inputs'].includes(opts.format))throw Error('Unsupported review output.');
 if(opts.table&&(opts.format!=='csv'||chain||opts.template))throw Error('--table requires a CSV review output.');
 if(chain&&(opts.format!=='json'||opts.declarations||opts.template||artifacts.length))throw Error('Receipt chains emit JSON and preserve source receipts.');
 if(!chain&&opts.previous)throw Error('--previous applies to receipts only.');
 if(opts.template&&(inputs.length||artifacts.length||opts.declarations||opts.format!=='json'))throw Error('A declarations template requires JSON output and no evidence, artifact or annotation input.');
 if(inputs.length>64||artifacts.length>64)throw Error('At most 64 inputs per invocation.');
 const protectedInputs=[...inputs,...artifacts,opts.declarations,opts.previous].filter(Boolean);
 if(opts.output)await assertOutputPreservesInputs(opts.output,protectedInputs);
 let total=0;const read=async p=>{const size=(await stat(p)).size;total+=size;if(size>16*1024*1024||total>64*1024*1024)throw Error('Evidence limit: 16 MiB per file, 64 MiB total.');return parseStrictJson(await readFile(p,'utf8'));};
 await initializeNumericalWasm();let result,record,docs;
 if(opts.template)result=JSON.stringify(reviewDeclarationsTemplate(),null,2)+'\n';
 else{
  docs=[];for(const p of inputs)docs.push({name:path.basename(p),document:await read(p)});
  if(chain){const previous=opts.previous?validateReceiptChain(await read(opts.previous)):null;record=linkReceipts(docs.map(d=>d.document),{previous});result=JSON.stringify(record,null,2)+'\n';if(record.status==='broken')process.exitCode=2;}
  else{
   record=buildReviewerRecord(docs,{declaration:opts.declarations?await read(opts.declarations):undefined});
   if(artifacts.length){const checks=[];for(const file of artifacts){if(!(await stat(file)).isFile())throw Error('Original artifact must be a regular file.');const h=createHash('sha256');let bytes=0;for await(const chunk of createReadStream(file)){h.update(chunk);bytes+=chunk.length;}checks.push({filename:path.basename(file),bytes,sha256:h.digest('hex')});}record=attachReviewerFileChecks(record,checks);}
   if(opts.table&&!Object.hasOwn(reviewTables(record),opts.table))throw Error('Unknown review table. Choose a named table from the Excel workbook.');
   const projection={cyclonedx:reviewInventoryBom,'release-manifest':reviewReleaseManifest,'scope-plan':reviewScopePlan,'log-fingerprints':reviewLogFingerprints,'threat-inputs':reviewThreatInputs}[opts.format];
   result=projection?JSON.stringify(projection(record),null,2)+'\n':opts.format==='json'?JSON.stringify(record,null,2)+'\n':opts.format==='html'?reviewerHtml(record):opts.format==='csv'?reviewCsv(reviewTables(record)[opts.table??'inventory']):opts.format==='xlsx'?reviewXlsx(record):opts.format==='docx'?reviewDocx(record):await reviewBundle(record,docs);
  }
 }
 if(result instanceof Blob)result=new Uint8Array(await result.arrayBuffer());
 if(opts.output)await writeOutputAtomically(opts.output,result,{noClobber:opts.noClobber,protectedInputs});
 else if(typeof result==='string')process.stdout.write(result);else throw Error('Binary review output requires --output.');
}
