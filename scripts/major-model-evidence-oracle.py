"""Independent integer-only SafeTensors size oracle; does not import DEEPBOM."""
import json, math, struct, sys
BITS = {'BOOL':8,'U8':8,'I8':8,'I16':16,'U16':16,'I32':32,'U32':32,'I64':64,'U64':64,
        'F16':16,'BF16':16,'F32':32,'F64':64,'F8_E4M3':8,'F8_E5M2':8,
        'F8_E4M3FNUZ':8,'F8_E5M2FNUZ':8,'F8_E8M0':8,'F4':4,'F6_E2M3':6,'F6_E3M2':6,'C64':64}
def unique(pairs):
    out={}
    for key,value in pairs:
        if key in out: raise ValueError('Duplicate header key: '+key)
        out[key]=value
    return out
request=json.load(sys.stdin); results=[]
for item in request:
    raw=bytes.fromhex(item['header_hex']); length=struct.unpack('<Q',raw[:8])[0]
    if len(raw)!=length+8: raise ValueError('Incomplete header')
    header=json.loads(raw[8:],object_pairs_hook=unique); rows=[]; elements=0; payload=0
    for name,tensor in header.items():
        if name=='__metadata__': continue
        if not all(type(x) is int and x>=0 for x in tensor['shape']): raise ValueError('Invalid dimensions')
        count=math.prod(tensor['shape']); bits=count*BITS[tensor['dtype']]
        if bits%8: raise ValueError('Unaligned bit length')
        start,end=tensor['data_offsets']
        if end-start != bits//8: raise ValueError('Tensor cardinality mismatch: '+name)
        rows.append((start,end,name,str(count),str(bits//8))); elements+=count;payload+=bits//8
    cursor=0
    for start,end,*_ in sorted(rows):
        if start != cursor: raise ValueError('Gap or overlap')
        cursor=end
    if cursor != item['file_size']-8-length: raise ValueError('Payload extent mismatch')
    results.append({'tensor_count':len(rows),'serialized_elements_decimal':str(elements),'tensor_bytes_decimal':str(payload),
                    'tensors':{r[2]:{'elements':r[3],'bytes':r[4]}for r in rows}})
json.dump(results,sys.stdout)
