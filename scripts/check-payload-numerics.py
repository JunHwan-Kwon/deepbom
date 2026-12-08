"""Independent fixtures for scalar bit layouts, statistics, streaming and corrupt headers."""
import gzip,hashlib,io,json,pathlib,struct,tempfile,types
import numpy as np
from payload_numerics import Statistics,decode,bit_nonfinite
from importlib.machinery import SourceFileLoader
scanner=SourceFileLoader('payload_scanner',str(pathlib.Path(__file__).with_name('scan-model-payloads.py'))).load_module()
for dtype in ['F16','BF16']:
 raw=np.arange(65536,dtype='<u2').tobytes();v=decode(raw,dtype)
 assert int(np.count_nonzero(~np.isfinite(v)))==bit_nonfinite(raw,dtype)
 assert decode(struct.pack('<H',0x3c00 if dtype=='F16'else 0x3f80),dtype)[0]==1
for dtype in ['F8_E4M3','F8_E5M2','F8_E4M3FNUZ','F8_E5M2FNUZ','F8_E8M0']:
 raw=bytes(range(256));v=decode(raw,dtype);assert int(np.count_nonzero(~np.isfinite(v)))==bit_nonfinite(raw,dtype)
 assert len(v)==256
assert np.array_equal(decode(bytes([0x21,0xf8]),'F4'),[.5,1,-0.,-6])
s=Statistics();s.add(np.array([1.,-1.,0.,-0.,float('nan'),float('inf'),-float('inf')]))
r=s.result();assert r['nonfinite_value_count']==3 and r['negative_zero_value_count']==1 and r['zero_value_count']==2
assert r['arithmetic_mean_finite']==0 and abs(r['l2_norm_finite']-2**.5)<1e-14
s=Statistics();s.add(np.array([2**64-1,2**64-2],dtype=np.uint64));assert s.result()['maximum_finite']==str(2**64-1)
s=Statistics();s.add(np.array([1e308,-1e308],dtype=np.float64));assert s.result()['arithmetic_mean_finite']==0 and s.result()['rms_finite']==1e308
s=Statistics();s.add(np.array([1,0,2],dtype=np.uint8),'BOOL');assert s.result()['invalid_encoding_value_count']==1
class Memory:
 def __init__(self,b):self.f=io.BytesIO(b);self.size=len(b)
 def read(self,n):return self.f.read(n)
def container(header,payload):
 b=json.dumps(header,separators=(',',':')).encode();return struct.pack('<Q',len(b))+b+payload
payload=np.array([1.,-2.,0.,float('nan')],dtype='<f4').tobytes()
header={'w':{'dtype':'F32','shape':[4],'data_offsets':[0,16]},'empty':{'dtype':'F32','shape':[0],'data_offsets':[16,16]}}
raw=container(header,payload);t,base,sha,_=scanner.safetensors_header(Memory(raw));assert len(t)==2 and base+16==len(raw)
for bad in [container({'w':{'dtype':'F32','shape':[5],'data_offsets':[0,16]}},payload),container({'w':{'dtype':'F32','shape':[4],'data_offsets':[1,17]}},b'x'+payload)]:
 try:scanner.safetensors_header(Memory(bad));raise AssertionError('bad input accepted')
 except ValueError:pass
try:scanner.strict_json('{"a":1,"a":2}');raise AssertionError('duplicate accepted')
except ValueError:pass
with tempfile.TemporaryDirectory()as tmp:
 root=pathlib.Path(tmp);cache=root/'cache';(cache/'full').mkdir(parents=True);sha=hashlib.sha256(raw).hexdigest();(cache/'full'/sha).write_bytes(raw)
 model={'repository':'test/model','revision':'a'*40};file={'path':'model.safetensors','size_bytes':len(raw),'upstream_sha256':sha}
 args=types.SimpleNamespace(output=root/'out',chunk_mib=1)
 r=scanner.scan_file((model,file),args,None,[cache],'test-producer');assert r['status']=='complete';assert r['bytes_read']==len(raw)
 assert r['tensors'][0]['numerical_statistics']['nan_value_count']==1
 # A local cached file with the right size but altered bytes must never get a verified receipt.
 (cache/'full'/sha).write_bytes(raw[:-1]+bytes([raw[-1]^1]));args.output=root/'bad'
 r=scanner.scan_file((model,file),args,None,[cache],'test-producer');assert r['status']=='failed'
print('All scalar encodings, exact counts/extrema, overflow-safe moments, complete streaming and corruption rejection passed.')
