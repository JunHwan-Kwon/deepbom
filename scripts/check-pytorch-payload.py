import io,pathlib,pickletools,struct,sys,zipfile,tempfile,hashlib
from importlib.machinery import SourceFileLoader
m=SourceFileLoader('torch_static',str(pathlib.Path(__file__).with_name('scan-pytorch-payload.py'))).load_module()
# Handwritten protocol 2 declaration; no torch and no pickle execution.
def string(s):b=s.encode();return b'X'+struct.pack('<I',len(b))+b
def declaration(shape=2,offset=0):
 return b'\x80\x02}'+string('weight')+b'ctorch._utils\n_rebuild_tensor_v2\n(('+string('storage')+b'ctorch\nFloatStorage\n'+string('0')+string('cpu')+b'K\x02tQK'+bytes([offset])+b'K'+bytes([shape])+b'\x85K\x01\x85\x89ccollections\nOrderedDict\n)RtRs.'
root,state=m.declarations(declaration());assert root['weight']['shape']==[2]
for bad in [b'\x80\x02cos\nsystem\n'+string('echo forbidden')+b'\x85R.',b'\x80\x02cbuiltins\neval\n)R.']:
 try:m.declarations(bad);raise AssertionError('Executable GLOBAL accepted')
 except ValueError:pass
with tempfile.TemporaryDirectory()as tmp:
 p=pathlib.Path(tmp)/'weights.bin'
 def make(meta):
  with zipfile.ZipFile(p,'w')as z:z.writestr('archive/data.pkl',meta);z.writestr('archive/data/0',struct.pack('<ff',1.,-2.));z.writestr('archive/byteorder','little')
  return hashlib.sha256(p.read_bytes()).hexdigest()
 r=m.scan(p,make(declaration()));assert r['tensor_count']==1 and r['tensors'][0]['numerical_statistics']['arithmetic_mean_finite']==-.5
 try:m.scan(p,make(declaration(offset=1)));raise AssertionError('Out of bounds storage accepted')
 except ValueError:pass
assert m.dense([2,3],[1,2]);assert not m.dense([2,3],[1,4])
print('Static checkpoint declarations, dangerous-global rejection, exact values, storage bounds and dense transpose detection passed.')
