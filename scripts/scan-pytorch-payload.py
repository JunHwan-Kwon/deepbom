#!/usr/bin/env python3
"""Inspect a torch.save ZIP state_dict without unpickling or executing globals.
A bounded pickle opcode interpreter recognizes literal containers, typed storage
references and tensor rebuild declarations only. No torch/pickle.load/import hooks.
"""
import argparse,collections,gzip,hashlib,json,math,pathlib,pickletools,struct,zipfile
from payload_numerics import BITS,decode,Statistics

STORAGE={'FloatStorage':'F32','HalfStorage':'F16','BFloat16Storage':'BF16','DoubleStorage':'F64','LongStorage':'I64','IntStorage':'I32','ShortStorage':'I16','CharStorage':'I8','ByteStorage':'U8','BoolStorage':'BOOL'}
MARK=object()
def declarations(raw):
 if len(raw)>64*1024**2:raise ValueError('Pickle declaration exceeds bounded 64 MiB limit')
 stack=[];memo={};states=[]
 def popmark():
  at=len(stack)-1
  while at>=0 and stack[at]is not MARK:at-=1
  if at<0:raise ValueError('Missing MARK')
  values=stack[at+1:];del stack[at:];return values
 def put(target,values):
  if not isinstance(target,dict)or len(values)%2:raise ValueError('Invalid dictionary operands')
  for k,v in zip(values[::2],values[1::2]):
   if not isinstance(k,(str,int)):raise ValueError('Nonliteral dictionary key')
   if k in target:raise ValueError('Duplicate dictionary key')
   target[k]=v
 for steps,(op,arg,pos)in enumerate(pickletools.genops(raw)):
  if steps>5_000_000 or len(stack)>1_000_000 or len(memo)>2_000_000:raise ValueError('Opcode resource limit')
  name=op.name
  if name in ('PROTO','FRAME'):continue
  if name=='MARK':stack.append(MARK)
  elif name=='NONE':stack.append(None)
  elif name=='NEWTRUE':stack.append(True)
  elif name=='NEWFALSE':stack.append(False)
  elif name in ('BININT','BININT1','BININT2','INT','LONG','LONG1','LONG4','FLOAT','BINFLOAT','BINUNICODE','SHORT_BINUNICODE','UNICODE','BINUNICODE8','BINBYTES','SHORT_BINBYTES'):stack.append(arg)
  elif name=='EMPTY_DICT':stack.append({})
  elif name=='EMPTY_LIST':stack.append([])
  elif name=='EMPTY_TUPLE':stack.append(())
  elif name in ('TUPLE','LIST','DICT'):
   v=popmark()
   if name=='DICT':d={};put(d,v);stack.append(d)
   else:stack.append(tuple(v)if name=='TUPLE'else v)
  elif name in ('TUPLE1','TUPLE2','TUPLE3'):
   n=int(name[-1]);v=tuple(stack[-n:]);del stack[-n:];stack.append(v)
  elif name=='SETITEM':v=stack.pop();k=stack.pop();put(stack[-1],[k,v])
  elif name=='SETITEMS':v=popmark();put(stack[-1],v)
  elif name=='APPEND':v=stack.pop();stack[-1].append(v)
  elif name=='APPENDS':v=popmark();stack[-1].extend(v)
  elif name in ('BINPUT','LONG_BINPUT','PUT'):memo[int(arg)]=stack[-1]
  elif name=='MEMOIZE':memo[len(memo)]=stack[-1]
  elif name in ('BINGET','LONG_BINGET','GET'):stack.append(memo[int(arg)])
  elif name=='GLOBAL':
   module,symbol=arg.split(' ',1)
   allowed=(module=='collections'and symbol=='OrderedDict')or(module=='torch'and symbol in STORAGE)or(module=='torch._utils'and symbol in ('_rebuild_tensor','_rebuild_tensor_v2'))
   if not allowed:raise ValueError('Unsupported global declaration: '+module+'.'+symbol)
   stack.append(('global',module,symbol))
  elif name=='BINPERSID':
   v=stack.pop()
   if not isinstance(v,tuple)or len(v)!=5 or v[0]!='storage' or v[1][:2]!=('global','torch')or v[1][2]not in STORAGE:raise ValueError('Unsupported persistent storage declaration')
   if type(v[4])is not int or v[4]<0 or not isinstance(v[2],str)or not v[2].isdigit():raise ValueError('Invalid storage identity')
   stack.append({'storage_key':v[2],'dtype':STORAGE[v[1][2]],'storage_elements':v[4],'device_declaration':v[3]})
  elif name=='REDUCE':
   args=stack.pop();fn=stack.pop()
   if fn==('global','collections','OrderedDict'):
    if args:raise ValueError('OrderedDict constructor arguments unsupported')
    stack.append({})
   elif fn in [('global','torch._utils','_rebuild_tensor'),('global','torch._utils','_rebuild_tensor_v2')]:
    if not isinstance(args,tuple)or len(args)<4 or not isinstance(args[0],dict)or 'storage_key'not in args[0]:raise ValueError('Malformed tensor rebuild declaration')
    storage,offset,shape,stride=args[:4]
    if type(offset)is not int or offset<0 or not isinstance(shape,tuple)or not isinstance(stride,tuple)or len(shape)!=len(stride)or any(type(x)is not int or x<0 for x in shape+stride):raise ValueError('Invalid shape/stride')
    stack.append({'tensor_descriptor':True,**storage,'storage_offset':offset,'shape':list(shape),'stride':list(stride)})
   else:raise ValueError('Unsupported REDUCE; no callable is executed')
  elif name=='BUILD':
   state=stack.pop()
   if not isinstance(stack[-1],dict)or not isinstance(state,dict):raise ValueError('Unsupported BUILD state')
   states.append(state) # Preserve state as data; never assign attributes or invoke __setstate__.
  elif name=='STOP':
   if len(stack)!=1 or pos+1!=len(raw):raise ValueError('Invalid final opcode stack')
   return stack[0],states
  else:raise ValueError('Unsupported pickle opcode '+name)
 raise ValueError('Missing STOP')

def dense(shape,stride):
 expected=1
 for step,n in sorted((s,n)for n,s in zip(shape,stride)if n>1):
  if step!=expected:return False
  expected*=n
 return True

def scan(file,expected):
 sha=hashlib.sha256()
 with file.open('rb')as f:
  while chunk:=f.read(16*1024**2):sha.update(chunk)
 if sha.hexdigest()!=expected:raise ValueError('Complete checkpoint hash mismatch')
 with zipfile.ZipFile(file)as z:
  names=z.namelist()
  if len(set(names))!=len(names):raise ValueError('Duplicate ZIP member')
  pkls=[n for n in names if n.endswith('/data.pkl')]
  if len(pkls)!=1:raise ValueError('Expected one state dictionary declaration')
  entry=z.getinfo(pkls[0])
  if entry.file_size>64*1024**2:raise ValueError('Oversized pickle declaration')
  root,states=declarations(z.read(entry));prefix=pkls[0][:-len('data.pkl')];byteorder=z.read(prefix+'byteorder').decode()if prefix+'byteorder'in names else 'little'
  if byteorder!='little':raise ValueError('Big-endian storage requires explicit conversion')
  records=[];storage_checks={};seen=set()
  def walk(obj,path=''):
   if not isinstance(obj,dict):return
   if obj.get('tensor_descriptor')is True:records.append(dict(obj,name=path));return
   if id(obj)in seen:return
   seen.add(id(obj))
   for k,v in obj.items():walk(v,str(k)if not path else path+'.'+str(k))
  walk(root)
  for t in records:
   member=prefix+'data/'+t['storage_key'];width=BITS[t['dtype']]//8;info=z.getinfo(member)
   if info.file_size!=t['storage_elements']*width:raise ValueError('Storage byte cardinality mismatch')
   if member not in storage_checks:
    h=hashlib.sha256();n=0
    with z.open(member)as f:
     while raw:=f.read(4*1024**2):h.update(raw);n+=len(raw)
    storage_checks[member]={'bytes':n,'sha256':h.hexdigest(),'crc32':f'{info.CRC:08x}'}
   count=math.prod(t['shape']);end=t['storage_offset']+(0 if count==0 else 1+sum((n-1)*s for n,s in zip(t['shape'],t['stride'])))
   if end>t['storage_elements']:raise ValueError('Tensor view exceeds storage')
   if not dense(t['shape'],t['stride']):t['status']='not_assessed_non_dense_view';continue
   size=count*width;stats=Statistics();h=hashlib.sha256()
   with z.open(member)as f:
    f.seek(t['storage_offset']*width);remaining=size
    while remaining:
     raw=f.read(min(remaining,4*1024**2));remaining-=len(raw)
     if not raw:raise ValueError('Truncated tensor payload')
     h.update(raw);stats.add(decode(raw,t['dtype']),t['dtype'])
   t.update(status='all_values_scanned',numerical_statistics=stats.result(),storage_range_sha256=h.hexdigest(),byte_length=size)
  return {'schema':'deepbom.pytorch_state_dictionary_payload.v1','verified_file_sha256':expected,'size_bytes':file.stat().st_size,'tensor_count':len(records),'tensors':records,'storage_members':storage_checks,'pickle_state_declarations':states,
   'status':'all_tensor_values_scanned'if all(t['status']=='all_values_scanned'for t in records)else 'partial','pickle_execution':False,'model_execution':False,
   'boundary':'Literal storage and tensor rebuild declarations are interpreted without executing globals or unpickling. Every complete file and referenced storage hash is verified. Shared storage and dense transposed views are retained; non-dense views are explicit.'}
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('file',type=pathlib.Path);p.add_argument('--sha256',required=True);p.add_argument('--output',type=pathlib.Path,required=True);a=p.parse_args();r=scan(a.file,a.sha256)
 r['producer']={str(q):hashlib.sha256(q.read_bytes()).hexdigest()for q in [pathlib.Path(__file__),pathlib.Path(__file__).with_name('payload_numerics.py')]};a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_bytes(gzip.compress(json.dumps(r,separators=(',',':'),allow_nan=False).encode(),mtime=0));print(r['status'],r['tensor_count'],'tensors',r['size_bytes'],'bytes')
