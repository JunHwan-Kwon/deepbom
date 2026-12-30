import {writeFile,readFile} from 'node:fs/promises';
import {syntheticScenario} from '../examples/evidence-workflow/synthetic.mjs';
import {runEvidenceWorkflow} from '../web/lib/evidence-workflow.js';
import {buildNativeEvidence} from '../web/lib/native-evidence.js';
import {buildNativeOptimizationReport} from '../web/lib/native-optimization-report.js';
const save=async(name,value)=>{const path=`web/samples/${name}-report-example.json`,bytes=JSON.stringify(value,null,2)+'\n';if(process.argv.includes('--check')){if(await readFile(path,'utf8')!==bytes)throw Error('Stale report example: '+path);}else await writeFile(path,bytes);};
const scenario=syntheticScenario();
await save('evidence',runEvidenceWorkflow(scenario.request,{files:scenario.files}));
// Synthetic module records demonstrate the reader. No optimizer execution is claimed.
const input={schema:'deepbom.native_evidence_input.v1',definition:{framework:{name:'pytorch',version:'synthetic',backend:'torch'},nodes:[{id:'activation',kind:'torch.nn.modules.activation.ReLU',config:{inplace:false},state_refs:[],mode:'eval'}],relationships:[],inputs:{},scope:'module_tree',limitations:['Synthetic report-reader example; no model was executed or optimized.']},tensors:[],capture:null,options:{max_values:0,advanced:false}};
const before=await buildNativeEvidence(input);
input.definition.nodes[0].config.inplace=true;
const after=await buildNativeEvidence(input),probe={status:'not_requested',inputs:[],outputs:[],invocations:[]};
await save('optimization',buildNativeOptimizationReport({baseline:before,candidate:after,transformations:[],validation:{candidate_status:'synthetic_configuration_change',scope:'Reader demonstration only; no runtime, numerical equivalence or optimization benefit is claimed.'},context:{version:1,objective:'structure',target:'synthetic example',selection:'explicit_rules',user_rationale:'Illustrate a recorded field change in the report reader.',probes:{baseline:probe,candidate:probe}}}));
