// Bind only unresolved dimensions. Symbol bindings also apply to matching outputs.
export function driftDimensions(analysis) {
 return (analysis?.inputs||[]).flatMap(t=>(t.shape||[]).flatMap((value,axis)=>Number.isSafeInteger(value)&&value>=0?[]:[{name:t.name,axis,parameter:t.type_proto?.shapeDimensions?.[axis]?.parameter||null}]));
}
export function bindDriftDimensions(analysis,bindings=[]) {
 const bind=t=>{const shape=[...(t.shape||[])],applied=[];
  for(let axis=0;axis<shape.length;axis++){
   if(Number.isSafeInteger(shape[axis])&&shape[axis]>=0)continue;
   const parameter=t.type_proto?.shapeDimensions?.[axis]?.parameter||null;
   const b=bindings.find(b=>parameter?b.parameter===parameter:b.name===t.name&&b.axis===axis);
   if(!b)continue;if(!Number.isSafeInteger(b.value)||b.value<1)throw Error('Input dimensions must be positive whole numbers.');
   shape[axis]=b.value;applied.push({axis,parameter,value:b.value,source_shape:[...t.shape]});
  }
  return applied.length?{...t,shape,dimension_bindings:[...(t.dimension_bindings||[t.shape_binding].filter(Boolean)),...applied],...(applied[0].axis===0?{shape_binding:applied[0]}:{})}:t;
 };
 return {...analysis,inputs:analysis.inputs?.map(bind),outputs:analysis.outputs?.map(bind)};
}
