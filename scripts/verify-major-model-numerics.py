"""Independent NumPy bit classification of fully downloaded SafeTensors payloads."""
import json,sys,pathlib,struct,collections
import numpy as np
root=pathlib.Path(sys.argv[1] if len(sys.argv)>1 else '.local-validation/major-model-evidence-20261208')
evidence=json.loads((root/'evidence.json').read_text());results=[]
formats={'F16':('<u2',0x7c00,0x7fff),'BF16':('<u2',0x7f80,0x7fff),
         'F32':('<u4',0x7f800000,0x7fffffff),'F64':('<u8',0x7ff0000000000000,0x7fffffffffffffff)}
for model in evidence['rows']:
 for file in model['files']:
  if file['format']!='safetensors' or not file['verified_file_sha256']:continue
  source=root/'cache/full'/file['verified_file_sha256']
  with source.open('rb')as f:
   length=struct.unpack('<Q',f.read(8))[0];header=json.loads(f.read(length))
  nonfinite=0;values=0;unsupported=[]
  for name,t in header.items():
   if name=='__metadata__':continue
   dt=t['dtype'];start,end=t['data_offsets'];start+=length+8;end+=length+8
   if dt in formats:dtype,exponent,magnitude=formats[dt]
   elif dt.startswith('F8_') or dt=='F4':dtype='<u1'
   elif dt in ['BOOL','U8','I8','I16','U16','I32','U32','I64','U64']:dtype='<u'+str({'BOOL':8,'U8':8,'I8':8,'I16':16,'U16':16,'I32':32,'U32':32,'I64':64,'U64':64}[dt]//8)
   else:unsupported.append(dt);continue
   itemsize=np.dtype(dtype).itemsize
   with source.open('rb')as f:
    f.seek(start)
    while f.tell()<end:
     raw=f.read(min(16*1024*1024,end-f.tell()));array=np.frombuffer(raw,dtype=dtype);values+=len(array)*(2 if dt=='F4'else 1)
     if dt in formats:nonfinite+=int(np.count_nonzero((array&exponent)==exponent))
     elif dt=='F8_E4M3':nonfinite+=int(np.count_nonzero((array&0x7f)==0x7f))
     elif dt=='F8_E5M2':nonfinite+=int(np.count_nonzero((array&0x7c)==0x7c))
     elif dt in ['F8_E4M3FNUZ','F8_E5M2FNUZ']:nonfinite+=int(np.count_nonzero(array==0x80))
     elif dt=='F8_E8M0':nonfinite+=int(np.count_nonzero(array==0xff))
  measured=file['numerical_integrity'];status='not_assessed_dtype'if unsupported else 'passed'
  if not unsupported and (measured['decoded_value_count']!=values or measured['nonfinite_value_count']!=nonfinite):status='mismatch'
  results.append({'repository':model['repository'],'path':file['path'],'sha256':file['verified_file_sha256'],'status':status,
                  'independent_value_count':values,'independent_nonfinite_count':nonfinite,'deepbom_value_count':measured['decoded_value_count'],
                  'deepbom_nonfinite_count':measured['nonfinite_value_count'],'unsupported_dtypes':sorted(set(unsupported))})
  print(model['repository'],file['path'],status,values,nonfinite,flush=True)
result={'schema':'deepbom.independent_payload_numerics.v1','method':'NumPy integer bit masks over every byte of each selected complete SafeTensors file; no DEEPBOM imports, model construction or execution.',
        'numpy_version':np.__version__,'file_count':len(results),'status_counts':dict(collections.Counter(r['status']for r in results)),'rows':results}
(root/'independent-numerics.json').write_text(json.dumps(result,indent=2)+'\n')
if any(r['status']=='mismatch'for r in results):sys.exit(1)
