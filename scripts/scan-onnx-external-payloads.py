#!/usr/bin/env python3
"""Full external ONNX tensor statistics without loading the entire sidecar into memory."""
import argparse,gzip,hashlib,json,math,pathlib,sys,time
from importlib.machinery import SourceFileLoader
from payload_numerics import BITS
scanner=SourceFileLoader('payload_scanner',str(pathlib.Path(__file__).with_name('scan-model-payloads.py'))).load_module()
p=argparse.ArgumentParser();p.add_argument('--plan',type=pathlib.Path,required=True);p.add_argument('--output',type=pathlib.Path,required=True);a=p.parse_args();plan=json.loads(a.plan.read_text());a.output.mkdir(parents=True,exist_ok=True)
producer={str(q):scanner.digest(q.read_bytes())for q in [pathlib.Path(__file__),pathlib.Path('scripts/payload_numerics.py'),pathlib.Path('scripts/scan-model-payloads.py'),pathlib.Path('scripts/prepare-onnx-payload-plan.mjs')]}
for model in plan['models']:
 for f in model['files']:
  stream=scanner.Stream(model,f,scanner.token(),[pathlib.Path(c)for c in plan['cache_paths']],64*1024**2,lambda n:None);records=[];gaps=0
  try:
   for t in sorted(f['tensors'],key=lambda t:(t['data_offset'],t['byte_length'])):
    elements=math.prod(t['shape'])
    if elements*BITS[t['dtype']]!=t['byte_length']*8:raise ValueError('External tensor cardinality mismatch')
    if t['data_offset']<stream.position:raise ValueError('Overlapping external tensor ranges require explicit alias handling')
    gap=t['data_offset']-stream.position;stream.skip(gap);gaps+=gap
    records.append(scanner.scan_tensor(stream,dict(t,elements=elements),'safetensors'))
   gap=stream.size-stream.position;stream.skip(gap);gaps+=gap
   sha=stream.sha.hexdigest()
   if sha!=f['upstream_sha256']:raise ValueError('External file hash mismatch')
   result={'schema':'deepbom.onnx_external_payload.v1','repository':model['repository'],'revision':model['revision'],'graph_file':model['file'],'graph_sha256':model['graph_sha256'],
    'path':f['path'],'verified_file_sha256':sha,'bytes_read':stream.position,'tensor_count':len(records),'tensors':records,'unassigned_bytes':gaps,
    'status':'all_declared_external_values_scanned','producer':producer,'completed_at':scanner.now(),'model_execution':False}
   key=scanner.digest((model['repository']+'/'+f['path']).encode());scanner.atomic(a.output/(key+'.json.gz'),gzip.compress(scanner.json_bytes(result),mtime=0))
   print(model['repository'],len(records),'tensors',stream.position,'verified bytes',flush=True)
  finally:stream.close()
