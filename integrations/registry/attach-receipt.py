#!/usr/bin/env python3
"""Explicit attachment to an existing registry run/repository; no model uploads."""
import argparse, hashlib, json, pathlib, tempfile
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('receipt',type=pathlib.Path)
p.add_argument('--provider',choices=['mlflow','wandb','huggingface'],required=True)
p.add_argument('--target',required=True,help='MLflow run ID, W&B entity/project/run, or HF repository')
p.add_argument('--commit',action='store_true',help='Actually attach; default prints a preview only')
a=p.parse_args()
if a.receipt.stat().st_size>16*1024*1024: p.error('receipt exceeds 16 MiB')
raw=a.receipt.read_bytes()
if len(raw)>16*1024*1024: p.error('receipt exceeds 16 MiB')
doc=json.loads(raw)
if doc.get('schema') not in ['deepbom.weight_lineage.v1','deepbom.receipt_chain.v1','deepbom.artifact_diff.v1','deepbom.artifact_graph_diff.v1','deepbom.comparison_session.v1']: p.error('choose a supported DEEPBOM comparison or receipt; validate it with deepbom review before attachment')
digest=hashlib.sha256(raw).hexdigest();name='deepbom/'+digest+'.json'
print(json.dumps({'provider':a.provider,'target':a.target,'artifact_path':('receipt.json' if a.provider=='wandb' else name),'file_sha256':digest,'bytes':len(raw),'mode':'attach' if a.commit else 'preview','boundary':'File digest, not publisher authentication or a quality verdict'}))
if not a.commit: raise SystemExit(0)
with tempfile.TemporaryDirectory(prefix='deepbom-receipt-') as directory:
 snapshot=pathlib.Path(directory)/(digest+'.json');snapshot.write_bytes(raw)
 if a.provider=='mlflow':
  from mlflow.tracking import MlflowClient
  client=MlflowClient();client.log_artifact(a.target,str(snapshot),artifact_path='deepbom');client.set_tag(a.target,'deepbom.receipt_file_sha256',digest)
 elif a.provider=='wandb':
  import wandb
  entity,project,run_id=a.target.split('/')
  with wandb.init(entity=entity,project=project,id=run_id,resume='must',job_type='evidence-attachment') as run:
   artifact=wandb.Artifact('deepbom-receipt-'+digest[:16],type='model-change-evidence',metadata={'file_sha256':digest});artifact.add_file(str(snapshot),name='receipt.json');run.log_artifact(artifact)
 else:
  from huggingface_hub import HfApi
  HfApi().upload_file(path_or_fileobj=str(snapshot),path_in_repo=name,repo_id=a.target,commit_message='Attach hash-bound DEEPBOM change evidence')
