#!/usr/bin/env python3
"""Build a pinned full-scan plan without changing previously published receipts."""
import argparse,gzip,hashlib,json,pathlib,base64
p=argparse.ArgumentParser();p.add_argument('--snapshot',default='2026-12-08-meta-access');p.add_argument('--output',type=pathlib.Path,default=pathlib.Path('.local-validation/full-payload-20261208/plan.json'));a=p.parse_args()
root=pathlib.Path(__file__).resolve().parent.parent;run=root/'evidence/models/runs'/a.snapshot
receipt=json.loads(gzip.decompress((run/'evidence.json.gz').read_bytes()));manifest=json.loads(gzip.decompress((run/'manifest.json.gz').read_bytes()))['models']
models=manifest['models'];old={r['repository']:r for r in receipt['rows']};cache=root/'.local-validation/major-model-evidence-20261208'
caches=[cache/'cache',*[cache/p/'cache'for p in ['access-recheck-20261208','approved-gated','header-pass']]]
full=root/'.local-validation/model-bom-extended-20261208/full';layouts={}
for m in models:
 r=old[m['repository']]
 if not any(f['format']=='gguf'for f in r['files']):continue
 slug=m['repository'].replace('/','--')+'-'+hashlib.sha256(m['repository'].encode()).hexdigest()[:8]
 # Public Extended BOMs contain the complete bound structure analyses; no private cache is required.
 bom_path=root/'evidence/models/variants/2026-12-08-full-analysis'/slug/'cyclonedx-1.7.extended.json'
 document=json.loads(bom_path.read_text());payload=json.loads(next(p['value']for p in document['properties']if p['name']=='deepbom:extendedEvidence'))
 for block in payload['blocks']:
  if not block['name'].startswith('artifact-'):continue
  compressed=base64.b64decode(block['content'],validate=True)
  if hashlib.sha256(compressed).hexdigest()!=block['compressed_sha256']:raise ValueError('Compressed evidence hash mismatch')
  raw=gzip.decompress(compressed)
  if len(raw)!=block['byte_length']or hashlib.sha256(raw).hexdigest()!=block['sha256']:raise ValueError('Evidence hash mismatch')
  value=json.loads(raw);x=value['structure_analysis']
  if x['format']=='gguf':
   layouts[(m['repository'],value['path'])]={'tensor_data_offset':x['gguf']['tensor_data_offset'],'endianness':x['gguf']['endianness'],'header_bytes':value['recorded_receipt']['header_bytes'],
    'metadata':x['gguf'],'tensors':[{k:t[k]for k in ['name','dtype','shape','data_offset','byte_length']}for t in x['tensors']]}

plans=[]
for m in models:
 r=old[m['repository']];files=[]
 if r['files']:
  for f in r['files']:
   d={k:f[k]for k in ['path','size_bytes','upstream_sha256','header_sha256']}
   if f['format']=='gguf':d['gguf_layout']=layouts[(m['repository'],f['path'])]
   files.append(d)
 else:
  available=[f for f in m['files']if f['path'].endswith('.safetensors')]
  if not available:available=[f for f in m['files']if f['path'].endswith('.gguf')]
  files=[dict(f)for f in available]
 plans.append({'repository':m['repository'],'revision':m['revision'],'files':files,'prior_status':r['status']})
plan={'schema':'deepbom.full_payload_plan.v1','source_snapshot':a.snapshot,'cache_paths':[str(p.relative_to(root))for p in caches],'models':plans,
 'scope':'Every selected weight file from the pinned source snapshot, plus available pinned weights for models previously blocked by access. No model-size or total-transfer cutoff.'}
a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(plan,separators=(',',':'))+'\n')
print('Models',len(plans),'files',sum(len(m['files'])for m in plans),'bytes',sum(f['size_bytes']for m in plans for f in m['files']))
