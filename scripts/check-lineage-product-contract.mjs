import assert from 'node:assert/strict';
import {analyzeOnnxModel} from '../web/onnx.js';
import {verifyWeightLineage,validateWeightLineage} from '../web/lib/weight-lineage.js';
import {summarizeWeightLineage} from '../web/lib/weight-lineage-summary.js';
import {onnxTransformContext} from '../web/lib/onnx-lineage-transforms.js';
import {canonicalJson} from '../web/lib/report-utils.js';
import {sha256TextHex} from '../web/lib/sha256-sync.js';
import {model,node,tensor,valueInfo,float32} from './onnx-proto-fixture.mjs';

const sources = new Map([
  ['w',{name:'w',dtype:'FLOAT32',shape:[1,2],values:[1,2]}],
  ['bad_axes',{name:'bad_axes',dtype:'FLOAT32',shape:[1],values:[0]}],
  ['axes',{name:'axes',dtype:'INT64',shape:[1],values:[0]}]
]);
const decode = async source => source ? {values:source.values} : {reason:'missing'};
const op = (name, input_names, output_names, index=0) => ({name,input_names,output_names,index,domain:'',onnx_imported_opset:14,onnx_attributes:[]});
async function view(axes) {
  const analysis = {ops:[op('Squeeze',['w',...axes],['out']),op('Identity',['out'],['y'],1)],outputs:[]};
  return (await onnxTransformContext(analysis,sources,decode)).views.get('out');
}
assert.deepEqual((await view([])).source.shape,[2]);
assert.deepEqual((await view(['axes'])).source.shape,[2]);
assert.equal(await view(['bad_axes']),undefined,'FLOAT32 axes must not be accepted as INT64');
assert.equal(await view(['missing_axes']),undefined,'unavailable explicit axes must not become omitted axes');

const badLegacy={...op('Squeeze',['w'],['out']),onnx_imported_opset:12,onnx_attributes:[{name:'axes',float_value:0}]};
const legacyView=await onnxTransformContext({ops:[badLegacy,op('Identity',['out'],['y'],1)],outputs:[]},sources,decode);
assert.equal(legacyView.views.get('out'),undefined,'malformed legacy axes must not become omitted axes');

// Shape-control folding must preserve dtype; integer-valued floats are not INT64.
async function gathered(dataType,indexType) {
 const data={name:'shape_data',dtype:dataType,shape:[2],values:[2,3]};
 const index={name:'indices',dtype:indexType,shape:[1],values:[0]};
 const map=new Map([[data.name,data],[index.name,index]]);
 const analysis={ops:[op('Gather',[data.name,index.name],['gathered']),op('Identity',['gathered'],['y'],1)],outputs:[]};
 return (await onnxTransformContext(analysis,map,decode)).views.get('gathered');
}
assert.equal((await gathered('INT64','INT64')).source.dtype,'INT64');
assert.equal(await gathered('FLOAT32','INT64'),undefined,'FLOAT32 data cannot become an INT64 shape expression');
assert.equal(await gathered('INT64','FLOAT32'),undefined,'FLOAT32 indices cannot be interpreted as integer indices');

const make = (type, values, scale=null) => model(
  scale == null ? [node('Identity','identity',['w'],['y'])] : [node('DequantizeLinear','dequant',['w_quantized','scale','zero'],['y'])],
  scale == null ? [tensor('w',1,[values.length],float32(values))] : [tensor('w_quantized',3,[values.length],new Uint8Array(values)),tensor('scale',1,[],float32([scale])),tensor('zero',3,[],new Uint8Array([0]))],
  [],[valueInfo('y',1,[values.length])],14);
const a=make(1,[256]), b=make(3,[127],1);
const clipping=await verifyWeightLineage({baselineSource:a,candidateSource:b,baselineAnalysis:analyzeOnnxModel(a,'a.onnx'),candidateAnalysis:analyzeOnnxModel(b,'b.onnx'),method:'nearest_even_fp32'});
validateWeightLineage(clipping);
assert.equal(clipping.status,'consistent','explicit FP32 code comparison is separate from clipping policy');
const clipped=summarizeWeightLineage(clipping);
assert.equal(clipped.numerical.clipped_values,'1');
assert.equal(clipped.numerical.status,'review_required');
assert.equal(clipped.values.assessed,'1');

function rehash(receipt){const {receipt_sha256,...body}=receipt;return {...body,receipt_sha256:sha256TextHex(canonicalJson(body))};}
for(const edit of [
  r=>delete r.tensors[0].baseline,
  r=>delete r.tensors[0].nonfinite_count,
  r=>delete r.tensors[0].rounding_mismatch_count,
  r=>{r.tensors[0].compared_value_count=1;},
  r=>delete r.hypothesis.fold_batchnorm,
  r=>delete r.coverage.excluded_quantization_parameters,
  r=>{r.tensors[0].shape=[-1];},
  r=>{r.tensors[0].status='out_of_bound';r.tensors[0].half_step_exceeded_count='0';r.coverage.matched=0;r.coverage.out_of_bound=1;r.status='mismatch';}
]){const changed=structuredClone(clipping);edit(changed);assert.throws(()=>validateWeightLineage(rehash(changed)));}
const unknown=structuredClone(clipping);unknown.tensors[0].status='not_assessed';unknown.coverage.matched=0;unknown.coverage.not_assessed=1;unknown.status='incomplete';
assert.equal(summarizeWeightLineage(unknown).values.assessed,'0','observed QAT values cannot count as verified');
assert.equal(summarizeWeightLineage(unknown).values.observed,'1');
const large=structuredClone(unknown);large.tensors[0].shape=[9007199254740991,2];
assert.equal(summarizeWeightLineage(large).values.candidate,'18014398509481982');
console.log(JSON.stringify({status:'passed',checks:['explicit axes, shape-control dtype and missing source','reproduction separated from clipping','assessed versus observed value coverage','8 malformed receipt controls','large cardinalities retained exactly']}));
