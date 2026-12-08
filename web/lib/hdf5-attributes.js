import { float16ToNumber } from './scalar-numeric.js';
const MAX_ATTRIBUTES = 20_000, MAX_ELEMENTS = 65_536, MAX_BYTES = 16 * 1024 * 1024;
const decoder = new TextDecoder('utf-8', {fatal:true});
function scalar(value) {
  if (typeof value === 'bigint') return {representation:'integer_decimal', value:value.toString()};
  if (!Number.isFinite(value) || Object.is(value,-0)) return {representation:'float_text', value:Object.is(value,-0)?'-0':String(value)};
  return value;
}

// Read once, check H5Aread's return code (the high-level value getter ignores it),
// and reclaim variable-length memory even on budget or decoding failures.
function attributeValue(object, name, meta, module, state) {
  const count = meta.total_size, size = meta.size;
  if (meta.shape == null) return {status:'complete', value:null, value_kind:'null_dataspace'};
  const isEnum = meta.type === 8 && meta.enum_type?.type === 0 && size <= 2;
  if (!Number.isSafeInteger(count) || count < 0 || count > MAX_ELEMENTS || !Number.isSafeInteger(size) || size < 1
    || count * size > MAX_BYTES - state.bytes) return {status:'not_assessed_budget'};
  if ((!isEnum && ![0,1,3].includes(meta.type)) || (meta.vlen && meta.type !== 3)) return {status:'not_assessed_datatype'};
  if (meta.type !== 3 && ![1,2,4,8].includes(size)) return {status:'not_assessed_datatype'};
  if (meta.type === 1 && ![2,4,8].includes(size)) return {status:'not_assessed_datatype'};
  if (meta.shape == null) return {status:'complete', value:null, value_kind:'null_dataspace'};
  const length = count * size, ptr = module._malloc(Math.max(length,1));
  if (!ptr) throw new Error('HDF5 attribute allocation failed');
  let read = false;
  try {
    module.HEAPU8.fill(0,ptr,ptr+length);
    if (module.get_attribute_data(object.file_id,object.path,name,BigInt(ptr)) < 0) return {status:'not_assessed_read_failed'};
    read = true;
    const values = [], view = new DataView(module.HEAPU8.buffer);
    let decodedBytes = length;
    for (let i=0;i<count;i++) {
      const offset = ptr+i*size;
      if (meta.type === 3) {
        const start = meta.vlen ? view.getUint32(offset,true) : offset;
        let end = start;
        const limit = meta.vlen ? Math.min(module.HEAPU8.length,start + MAX_BYTES-state.bytes-decodedBytes) : start+size;
        while (end < limit && module.HEAPU8[end] !== 0) end++;
        if (meta.vlen && (end >= limit || start >= module.HEAPU8.length)) return {status:'not_assessed_budget'};
        if (meta.vlen) decodedBytes += end-start;
        values.push(decoder.decode(module.HEAPU8.subarray(start,end)));
      } else if (meta.type === 1) {
        values.push(scalar(size === 2 ? float16ToNumber(view.getUint16(offset,true)) : size === 4 ? view.getFloat32(offset,true) : view.getFloat64(offset,true)));
      } else {
        const method = `get${meta.signed?'Int':'Uint'}${size*8}`;
        values.push(scalar(size === 8 ? view[meta.signed?'getBigInt64':'getBigUint64'](offset,true) : view[method](offset,true)));
      }
    }
    state.bytes += decodedBytes;
    return {status:'complete', ...(isEnum ? {enum_members:meta.enum_type.members, value_kind:'enum_integer_code'} : {}), value:meta.shape.length === 0 ? values[0] : values};
  } finally {
    if (read && meta.vlen) module.reclaim_vlen_memory(object.file_id,object.path,name,BigInt(ptr));
    module._free(ptr);
  }
}

export function readHdf5Attributes(object, module, state) {
  const names = module.get_attribute_names(object.file_id,object.path).sort();
  state.count += names.length;
  if (state.count > MAX_ATTRIBUTES) throw new Error('HDF5 attribute count exceeds bounded inventory limit');
  for (const name of names) {
    const row = {path:object.path, name, evidence_class:'OBSERVED'};
    try {
      const meta = module.get_attribute_metadata(object.file_id,object.path,name);
      Object.assign(row,{datatype_class:meta.type, element_size:meta.size, signed:meta.signed, variable_length:meta.vlen, shape:meta.shape, byte_order:meta.littleEndian?'little':'big'});
      Object.assign(row, attributeValue(object,name,meta,module,state));
    } catch (error) { row.status='not_assessed_read_or_decode_error'; row.reason=String(error.message || error); }
    if (row.status !== 'complete') state.partial = true;
    state.entries.push(row);
  }
}
