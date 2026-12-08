#!/usr/bin/env python3
"""Build a small website index; detailed evidence remains in the public repository."""
import argparse,json,pathlib
p=argparse.ArgumentParser();p.add_argument('--checkpoint',default='2026-12-08-progress-01');a=p.parse_args()
base=pathlib.Path('evidence/models/payload-checks')/a.checkpoint;c=json.loads((base/'catalog.json').read_text());obs_base=pathlib.Path('evidence/models/observations/2026-12-08-expanded');o=json.loads((obs_base/'catalog.json').read_text());raw='https://raw.githubusercontent.com/JunHwan-Kwon/deepbom/main/'
bom_path=base/'boms/catalog.json';boms=json.loads(bom_path.read_text()) if bom_path.exists() else {'models':[]}
rows=[]
for m in o['models']:
 payload=next(r for r in c['models']if r['repository']==m['repository'])
 rows.append({'repository':m['repository'],'revision':m['revision'],'structure_status':m['structure_status'],'quantization_status':m['quantization_semantic_status'],
 'raw_quantization_declarations':m['raw_quantization_declarations'],'observations_url':raw+str(obs_base/m['file']),
 'payload_status':payload['status'],'completed_files':payload['completed_files'],'planned_files':payload['planned_files'],'verified_bytes':payload['verified_bytes'],
 'payload_files':[{'path':f['path'],'url':raw+str(base/f['file']),'sha256':f['sha256']}for f in payload['files']],
 'supplemental':[r for r in c.get('supplemental',[])if r.get('repository')==m['repository']],
 'bom_directory':next((str(pathlib.Path(r['downloads']['standard']['cyclonedx-1.7']['path']).parent)for r in boms['models']if r['repository']==m['repository']),None)})
output={'schema':'deepbom.model_inspection_index.v1','checkpoint':a.checkpoint,'captured_at':c['captured_at'],'models':rows,'observations_catalog_url':raw+str(obs_base/'catalog.json'),'payload_catalog_url':raw+str(base/'catalog.json')}
pathlib.Path('web/evaluate/models/inspection-progress.json').write_text(json.dumps(output,separators=(',',':'))+'\n')
print('Website inspection index:',len(rows),'models')
