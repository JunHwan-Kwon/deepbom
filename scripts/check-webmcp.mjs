import assert from 'node:assert/strict';
import {browserToolManager,registerBrowserTools} from '../web/lib/webmcp.js';
import {boundBrowserResult,evidencePage,publishBrowserWorkspace,requestBrowserWorkspace} from '../web/lib/browser-workspace.js';
import {buildLineageChatSummary,lineageReasons} from '../web/lib/lineage-chat-summary.js';
const manager={registerTool:()=>{}};
assert.equal(browserToolManager({isSecureContext:false,toolManager:manager}),null);
assert.equal(browserToolManager({isSecureContext:true}),null);
assert.deepEqual(browserToolManager({isSecureContext:true,toolManager:manager}),{manager,draft:true});
assert.deepEqual(browserToolManager({isSecureContext:true,document:{modelContext:manager}}),{manager,draft:false});
assert.deepEqual(browserToolManager({isSecureContext:true,navigator:{modelContext:manager}}),{manager,draft:false});
for(const draft of [false,true]){
 const tools=new Map(), controller=new AbortController();let allow=true,reads=0,runs=0;
 const target={draft,manager:{async registerTool(t,{signal}){tools.set(t.name,t);signal.addEventListener('abort',()=>tools.delete(t.name),{once:true});}}};
 const adapter=async()=>({state:()=>({phase:'ready'}),read:input=>{reads++;return input;},run:()=>{runs++;return {status:'started'};}});
 await registerBrowserTools({target,adapter,enabled:()=>allow,signal:controller.signal});
 assert.equal(tools.size,3);
 const read=tools.get('deepbom_read_evidence');
 assert.equal((draft?read.naturalLanguageProperties:read).inputSchema.additionalProperties,false);
 assert.deepEqual(await read.execute({section:'findings'}),{section:'findings',offset:0,limit:20});
 for(const invalid of [{section:'findings',path:'/secret'},{section:'weights'},{section:'findings',limit:41},{section:'findings',offset:-1},null,[]])await assert.rejects(()=>read.execute(invalid));
 assert.equal(reads,1);
 await assert.rejects(()=>tools.get('deepbom_analyze_selected').execute({url:'https://example.com'}));assert.equal(runs,0);
 assert.deepEqual(await tools.get('deepbom_analyze_selected').execute(),{status:'started'});assert.equal(runs,1);
 const canceled=new AbortController();canceled.abort();await assert.rejects(()=>read.execute({section:'summary'},{signal:canceled.signal}),{name:'AbortError'});
 allow=false;await assert.rejects(()=>read.execute({section:'summary'}),/Enable/);
 controller.abort();assert.equal(tools.size,0);await assert.rejects(()=>read.execute({section:'summary'}),{name:'AbortError'});
}
// Revocation while a lazy analyzer import is pending must not expose data or run it.
let release,readCount=0;const gate=new Promise(resolve=>release=resolve), captured=[], c=new AbortController();let enabled=true;
await registerBrowserTools({target:{manager:{registerTool:t=>captured.push(t)}},enabled:()=>enabled,signal:c.signal,adapter:async()=>{await gate;return {read:()=>++readCount};}});
const delayed=captured[2].execute({section:'summary'});enabled=false;release();await assert.rejects(()=>delayed,/Enable/);assert.equal(readCount,0);
// A failed registration cleans its own legacy registrations, never other tools.
const removed=[];let registrations=0;
await assert.rejects(()=>registerBrowserTools({target:{manager:{registerTool(){if(++registrations===2)throw Error('failure');},unregisterTool:n=>removed.push(n)}},enabled:()=>true,signal:new AbortController().signal,adapter:()=>({})}),/failure/);
assert.deepEqual(removed,['deepbom_workspace_state']);
assert.throws(()=>boundBrowserResult({text:'a'.repeat(65536)}),/64 KiB/);
assert.deepEqual(evidencePage([1,2,3],1,1),{total_rows:3,offset:1,next_offset:2,rows:[2]});
const doc=new EventTarget();publishBrowserWorkspace({read:()=>({status:'complete'})},doc);
assert.deepEqual(await requestBrowserWorkspace(doc,'read',{}),{status:'complete'});
await assert.rejects(()=>requestBrowserWorkspace(new EventTarget(),'read',{}),/still loading/);
const receipt={receipt_sha256:'r',baseline:{sha256:'b'},candidate:{sha256:'c'},hypothesis:{method:'symmetric_int8_range'},status:'incomplete',coverage:{not_assessed:2},tensors:[{reason:'reference_range_scale_does_not_round_to_serialized_scale'},{reason:'reference_range_scale_does_not_round_to_serialized_scale'},{status:'match'}],interpretation_boundary:'No accuracy claim'};
const reasons=lineageReasons(receipt);assert.equal(reasons[0].count,2);
const summary=buildLineageChatSummary({receipt,summary:{arithmetic:'Incomplete',values:{assessed:'0'},numerical:{},coverage:{complete:false}},procedures:[{outcome:'incomplete',tensor_reasons:reasons}]});
assert.equal(summary.status,'incomplete');assert.deepEqual(summary.tensor_reasons,reasons);assert.equal(summary.procedures[0].tensor_reasons[0].count,2);
assert.equal(summary.boundary,receipt.interpretation_boundary);
console.log('WebMCP: API variants, opt-in, revocation, input bounds, cancellation, registration cleanup, shared receipt reasons and bounded IR projections passed.');
