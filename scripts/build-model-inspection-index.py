#!/usr/bin/env python3
"""Build a small website index; detailed evidence remains in the public repository."""
import argparse,json,pathlib
p=argparse.ArgumentParser();p.add_argument('--checkpoint',default='2026-12-09-progress-02');p.add_argument('--check',action='store_true');a=p.parse_args()
base=pathlib.Path('evidence/models/payload-checks')/a.checkpoint;c=json.loads((base/'catalog.json').read_text());obs_base=pathlib.Path('evidence/models/observations/2026-12-08-expanded');o=json.loads((obs_base/'catalog.json').read_text());raw='https://raw.githubusercontent.com/JunHwan-Kwon/deepbom/main/'
bom_path=base/'boms/catalog.json';boms=json.loads(bom_path.read_text()) if bom_path.exists() else {'models':[]}
summary=json.loads(pathlib.Path('corpus/major-model-evidence-2026-12-08/summary.json').read_text());originals={(m['repository'],m['revision']):m for m in summary['models']}
rows=[]
for m in o['models']:
 payload=next(r for r in c['models']if r['repository']==m['repository']and r['revision']==m['revision'])
 original=originals[(m['repository'],m['revision'])];supplemental=[r for r in c.get('supplemental',[])if r.get('repository')==m['repository']]
 has_analysis=original['status']in('full_file_verified','structure_verified','selected_artifacts_verified')or payload['completed_files']>0 or bool(supplemental)
 if not has_analysis:continue
 listed_status='full_file_verified'if payload['status']=='complete'else 'selected_artifacts_verified'if supplemental else original['status']
 rows.append({'repository':m['repository'],'revision':m['revision'],'listed_status':listed_status,'structure_status':m['structure_status'],'quantization_status':m['quantization_semantic_status'],
 'raw_quantization_declarations':m['raw_quantization_declarations'],'observations_url':raw+str(obs_base/m['file']),
 'payload_status':payload['status'],'completed_files':payload['completed_files'],'planned_files':payload['planned_files'],'verified_bytes':payload['verified_bytes'],
 'payload_files':[{'path':f['path'],'url':raw+str(base/f['file']),'sha256':f['sha256']}for f in payload['files']],
 'supplemental':supplemental,
 'bom_directory':next((str(pathlib.Path(r['downloads']['standard']['cyclonedx-1.7']['path']).parent)for r in boms['models']if r['repository']==m['repository']),None)})
output={'schema':'deepbom.model_inspection_index.v1','checkpoint':a.checkpoint,'captured_at':c['captured_at'],'models':rows,'observations_catalog_url':raw+str(obs_base/'catalog.json'),'payload_catalog_url':raw+str(base/'catalog.json')}
path=pathlib.Path('web/evaluate/models/inspection-progress.json');encoded=json.dumps(output,separators=(',',':'))+'\n'
if a.check:assert path.read_text()==encoded,'Current model listing is stale; regenerate the inspection index'
else:path.write_text(encoded)
print('Website inspection index:',len(rows),'models')
