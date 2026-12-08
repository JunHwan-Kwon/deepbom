#!/usr/bin/env python3
"""Read all pinned weight bytes with bounded memory and checkpoint each complete file.
Requires numpy and requests. Optional GGUF decoder: pinned upstream gguf-py.
Never loads pickle, imports repository code, executes models or redistributes weights.
"""
import argparse,collections,concurrent.futures,gzip,hashlib,json,math,os,pathlib,re,struct,sys,threading,time,urllib.parse
import numpy as np
import requests
from payload_numerics import BITS,decode,bit_nonfinite,Statistics

ROOT=pathlib.Path(__file__).resolve().parent.parent

def strict_json(raw):
    def pairs(rows):
        out={}
        for k,v in rows:
            if k in out:raise ValueError('Duplicate JSON key')
            out[k]=v
        return out
    return json.loads(raw,object_pairs_hook=pairs,parse_constant=lambda v:(_ for _ in ()).throw(ValueError('Nonfinite JSON')))
def digest(b):return hashlib.sha256(b).hexdigest()
def json_bytes(obj):return json.dumps(obj,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()
def atomic(path,data):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+'.partial');tmp.write_bytes(data);os.replace(tmp,path)
def now():return time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
def token():
    value=os.environ.get('HF_TOKEN') or os.environ.get('HUGGING_FACE_HUB_TOKEN')
    if value:return value.strip()
    home=pathlib.Path(os.environ.get('HF_HOME',str(pathlib.Path(os.environ.get('XDG_CACHE_HOME',str(pathlib.Path.home()/'.cache')))/'huggingface')))
    p=pathlib.Path(os.environ.get('HF_TOKEN_PATH',str(home/'token')))
    return p.read_text().strip() if p.exists() else None

def url_for(model,file):
    if not re.fullmatch(r'[^/\s]+/[^/\s]+',model['repository']) or not re.fullmatch('[a-f0-9]{40}',model['revision']):raise ValueError('Invalid pinned repository identity')
    if not file['path'] or any(p in ('','..','.') for p in file['path'].split('/')) or '\\' in file['path']:raise ValueError('Unsafe artifact path')
    return 'https://huggingface.co/'+model['repository']+'/resolve/'+model['revision']+'/'+urllib.parse.quote(file['path'],safe='/')

class Stream:
    def __init__(self,model,file,auth,cache_paths,chunk_bytes,progress):
        self.file=file;self.url=url_for(model,file);self.auth=auth;self.size=file['size_bytes'];self.position=0
        self.buffer=b'';self.at=0;self.sha=hashlib.sha256();self.chunk_bytes=chunk_bytes;self.progress=progress;self.http=requests.Session();self.local=None
        for root in cache_paths:
            p=root/'full'/str(file.get('upstream_sha256'))
            if p.is_file() and p.stat().st_size==self.size:self.local=p.open('rb');break
    def fetch(self,start,end):
        if self.local:
            self.local.seek(start);b=self.local.read(end-start)
            if len(b)!=end-start:raise ValueError('Truncated cached file')
            return b
        for attempt in range(6):
            try:
                headers={'Range':f'bytes={start}-{end-1}','Accept-Encoding':'identity','User-Agent':'DEEPBOM-full-payload-evidence/1'}
                if self.auth:headers['Authorization']='Bearer '+self.auth
                # requests strips Authorization on cross-host redirects. Receipts never contain signed URLs or headers.
                with self.http.get(self.url+f'?download=true&deepbom_full_range={start}-{end}',headers=headers,stream=True,timeout=(30,120))as response:
                    if response.status_code in (401,403):raise PermissionError(f'Hub access HTTP {response.status_code}')
                    if response.status_code!=206 or response.headers.get('Content-Range')!=f'bytes {start}-{end-1}/{self.size}':raise ValueError(f'Unconfirmed range HTTP {response.status_code}')
                    parts=[];n=0
                    for b in response.iter_content(1024*1024):
                        n+=len(b)
                        if n>end-start:raise ValueError('Response exceeds pinned range')
                        parts.append(b)
                    raw=b''.join(parts)
                    if len(raw)!=end-start:raise ValueError('Truncated remote range')
                    return raw
            except PermissionError:raise
            except (requests.RequestException,ValueError):
                if attempt==5:raise RuntimeError('Range transfer failed after retries') from None
                time.sleep(min(2**attempt,30))
    def read(self,n):
        if n<0 or self.position+n>self.size:raise ValueError('Read exceeds pinned size')
        pieces=[]
        while n:
            if self.at==len(self.buffer):
                self.buffer=self.fetch(self.position,min(self.size,self.position+self.chunk_bytes));self.at=0
            take=min(n,len(self.buffer)-self.at);piece=self.buffer[self.at:self.at+take];self.sha.update(piece)
            pieces.append(piece);self.at+=take;self.position+=take;n-=take;self.progress(self.position)
        return b''.join(pieces)
    def skip(self,n):
        while n:self.read(min(n,self.chunk_bytes));n-=min(n,self.chunk_bytes)
    def close(self):
        self.http.close()
        if self.local:self.local.close()

def safetensors_header(stream):
    prefix=stream.read(8);length=struct.unpack('<Q',prefix)[0]
    if length>100_000_000 or length>stream.size-8:raise ValueError('Invalid SafeTensors header size')
    raw=stream.read(length);header=strict_json(raw);tensors=[]
    if not isinstance(header,dict):raise ValueError('Header must be object')
    meta=header.get('__metadata__',{})
    if not isinstance(meta,dict) or any(not isinstance(v,str)for v in meta.values()):raise ValueError('Invalid metadata')
    for name,t in header.items():
        if name=='__metadata__':continue
        if not isinstance(t,dict) or t.get('dtype')not in BITS:raise ValueError('Unknown or malformed dtype descriptor')
        shape=t.get('shape');off=t.get('data_offsets')
        if not isinstance(shape,list)or any(type(n)is not int or n<0 for n in shape):raise ValueError('Invalid tensor shape')
        if not isinstance(off,list)or len(off)!=2 or any(type(n)is not int or n<0 for n in off)or off[1]<off[0]:raise ValueError('Invalid tensor offsets')
        elements=math.prod(shape);bits=elements*BITS[t['dtype']]
        if bits%8 or bits//8!=off[1]-off[0]:raise ValueError('Tensor byte cardinality mismatch')
        tensors.append({'name':name,'dtype':t['dtype'],'shape':shape,'data_offset':off[0],'byte_length':off[1]-off[0],'elements':elements})
    tensors.sort(key=lambda t:(t['data_offset'],t['byte_length'],t['name']));cursor=0
    for t in tensors:
        if t['data_offset']!=cursor:raise ValueError('Tensor gap or overlap')
        cursor+=t['byte_length']
    if cursor!=stream.size-8-length:raise ValueError('Incomplete payload coverage')
    return tensors,length+8,digest(prefix+raw),header

def scan_tensor(stream,t,fmt,gguf=None):
    stats=Statistics();imag=Statistics()if t['dtype']=='C64' else None;sha=hashlib.sha256();remaining=t['byte_length'];observed_bits=0;crosscheck=True
    if fmt=='gguf' and t['dtype']not in BITS:
        qt=gguf[1][t['dtype']];unit=gguf[2][qt][1]
    else:unit=max(1,BITS[t['dtype']]//8)
    chunk=max(unit,(4*1024*1024)//unit*unit);unsupported=False
    while remaining:
        raw=stream.read(min(remaining,chunk));remaining-=len(raw);sha.update(raw)
        if fmt=='gguf' and t['dtype']not in BITS:
            values=gguf[0](np.frombuffer(raw,dtype=np.uint8),qt);oracle=None
        else:values=decode(raw,t['dtype']);oracle=bit_nonfinite(raw,t['dtype'])
        if values is None:unsupported=True;continue
        if imag:
            stats.add(values.real);imag.add(values.imag);crosscheck=False
        else:stats.add(values,t['dtype'])
        if oracle is None:crosscheck=False
        else:observed_bits+=oracle
    result=stats.result()
    if not unsupported and result['value_count']!=t['elements']:raise ValueError('Decoded cardinality mismatch')
    if crosscheck and observed_bits!=result['nonfinite_value_count']:raise ValueError('Independent bit-classification mismatch')
    return {**t,'serialized_elements_decimal':str(t['elements']),'payload_sha256':sha.hexdigest(),
            'status':'bytes_verified_decoder_unavailable'if unsupported else 'all_values_scanned',
            'numerical_statistics':None if unsupported else result,'imaginary_component_statistics':imag.result()if imag else None,
            'bit_classification_crosscheck':'passed'if crosscheck and not unsupported else 'not_applicable',
            'interpretation':'Stored codes/scalars; companion scale application is not implied.'if fmt=='safetensors'else 'Source-pinned GGUF block dequantization or scalar decoding.'}

def scan_file(job,args,auth,caches,producer):
    model,file=job;key=digest(json_bytes([model['repository'],model['revision'],file['path']]))
    out=args.output/'files'/f'{key}.json.gz';state=args.output/'progress'/f'{key}.json';started=now();last=[0]
    if out.exists():
        old=json.loads(gzip.decompress(out.read_bytes()))
        if old.get('producer_sha256')==producer and old.get('verified_file_sha256')==file.get('upstream_sha256') and old.get('status') in ('complete','complete_with_unassessed_values'):return old
    def progress(n):
        if time.monotonic()-last[0]>10:
            last[0]=time.monotonic();atomic(state,json_bytes({'repository':model['repository'],'path':file['path'],'bytes_read':n,'total_bytes':file['size_bytes'],'status':'running','updated_at':now()}))
    stream=None
    try:
        stream=Stream(model,file,auth,caches,args.chunk_mib*1024**2,progress)
        fmt='safetensors' if file['path'].endswith('.safetensors') else 'gguf';gguf=None
        if fmt=='safetensors':tensors,base,header_sha,header=safetensors_header(stream)
        else:
            layout=file['gguf_layout'];base=layout['tensor_data_offset'];header=layout['metadata'];header_sha=digest(stream.fetch(0,layout['header_bytes']))
            if header_sha!=file['header_sha256']:raise ValueError('GGUF header differs from bound analysis')
            if layout['endianness']!='little':raise ValueError('GGUF big endian requires explicit byte swapping')
            from gguf.quants import dequantize
            from gguf.constants import GGMLQuantizationType,GGML_QUANT_SIZES
            gguf=(dequantize,GGMLQuantizationType,GGML_QUANT_SIZES)
            tensors=[dict(t,elements=math.prod(t['shape']))for t in layout['tensors']];tensors.sort(key=lambda t:t['data_offset'])
        if file.get('header_sha256') and header_sha!=file['header_sha256']:raise ValueError('Header differs from previously inspected artifact')
        records=[]
        for t in tensors:
            at=base+t['data_offset']
            if at<stream.position:raise ValueError('Overlapping tensor range')
            stream.skip(at-stream.position);records.append(scan_tensor(stream,t,fmt,gguf))
        stream.skip(stream.size-stream.position);actual=stream.sha.hexdigest()
        if actual!=file.get('upstream_sha256'):raise ValueError('Complete file SHA-256 differs from pinned upstream identity')
        result={'schema':'deepbom.full_payload_file.v1','repository':model['repository'],'revision':model['revision'],'path':file['path'],
                'format':fmt,'size_bytes':stream.size,'bytes_read':stream.position,'verified_file_sha256':actual,'header_sha256':header_sha,
                'header':header,'tensor_count':len(records),'tensors':records,'producer_sha256':producer,'started_at':started,'completed_at':now(),
                'status':'complete'if all(t['status']=='all_values_scanned'for t in records)else 'complete_with_unassessed_values',
                'model_execution':False,'scope':'Every byte hashed; every supported stored scalar/block decoded without sampling. This does not establish task accuracy, training provenance or correctness of learned weights.'}
        atomic(out,gzip.compress(json_bytes(result),mtime=0));atomic(state,json_bytes({k:result[k]for k in ['repository','path','size_bytes','bytes_read','status','completed_at']}))
        print(model['repository'],file['path'],result['status'],stream.size,flush=True);return result
    except Exception as error:
        # Sanitize transport errors: signed CDN URLs and bearer credentials must never enter evidence.
        detail=str(error) if isinstance(error,(ValueError,PermissionError)) else type(error).__name__
        detail=re.sub(r'https?://\S+','[redacted-url]',detail)
        if auth:detail=detail.replace(auth,'[redacted-credential]')
        result={'repository':model['repository'],'revision':model['revision'],'path':file['path'],'status':'access_restricted'if isinstance(error,PermissionError)else 'failed','reason':detail,'bytes_read':stream.position if stream else 0,'size_bytes':file['size_bytes'],'completed_at':now()}
        atomic(state,json_bytes(result));print(model['repository'],file['path'],result['status'],detail,flush=True);return result
    finally:
        if stream:stream.close()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--plan',type=pathlib.Path,required=True);p.add_argument('--output',type=pathlib.Path,required=True)
    p.add_argument('--workers',type=int,default=4);p.add_argument('--chunk-mib',type=int,default=64);p.add_argument('--repository');p.add_argument('--max-files',type=int)
    p.add_argument('--gguf-source',type=pathlib.Path,default=ROOT/'.local-validation/full-payload-sources');args=p.parse_args()
    if not 1<=args.workers<=16 or not 1<=args.chunk_mib<=128:p.error('workers must be 1..16 and chunk-mib 1..128')
    plan=json.loads(args.plan.read_text());caches=[pathlib.Path(c)for c in plan['cache_paths']];auth=token();sys.path.insert(0,str(args.gguf_source.resolve()))
    producer_files=[pathlib.Path(__file__),pathlib.Path(__file__).with_name('payload_numerics.py')]
    if (args.gguf_source/'sources.json').exists():
        src=json.loads((args.gguf_source/'sources.json').read_text())
        for row in src['files']:
            q=args.gguf_source/'gguf'/row['path']
            if digest(q.read_bytes())!=row['sha256']:raise ValueError('Upstream decoder source hash mismatch')
            producer_files.append(q)
    producer={str(q.relative_to(ROOT)):digest(q.read_bytes())for q in producer_files};producer_sha=digest(json_bytes(producer))
    args.output.mkdir(parents=True,exist_ok=True);atomic(args.output/'producer.json',json_bytes({'sha256':producer_sha,'files':producer,'numpy':np.__version__,'plan_sha256':digest(args.plan.read_bytes())}))
    jobs=[(m,f)for m in plan['models']if not args.repository or m['repository']==args.repository for f in m['files']]
    jobs.sort(key=lambda job:(sum(f['size_bytes']for f in job[0]['files']),job[0]['repository'],job[1]['path']))
    if args.max_files:jobs=jobs[:args.max_files]
    print('Full scan',len(jobs),'files',sum(f['size_bytes']for m,f in jobs),'bytes; no per-model size cutoff',flush=True)
    rows=[]
    def summary():
        result={'schema':'deepbom.full_payload_progress.v1','updated_at':now(),'planned_files':len(jobs),'planned_bytes':sum(f['size_bytes']for m,f in jobs),
                'completed_files':sum(r['status'] in ('complete','complete_with_unassessed_values')for r in rows),'status_counts':dict(collections.Counter(r['status']for r in rows)),
                'verified_bytes':sum(r['size_bytes']for r in rows if r['status']in('complete','complete_with_unassessed_values')),'models_with_no_weight_files':[m['repository']for m in plan['models']if not m['files']],
                'producer_sha256':producer_sha,'files':[{k:v for k,v in r.items()if k not in ('header','tensors')}for r in rows]}
        atomic(args.output/'summary.json',json_bytes(result))
    summary()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers)as pool:
        futures=[pool.submit(scan_file,job,args,auth,caches,producer_sha)for job in jobs]
        for future in concurrent.futures.as_completed(futures):rows.append(future.result());summary()
    return 1 if any(r['status']not in ('complete','complete_with_unassessed_values')for r in rows) else 0
if __name__=='__main__':sys.exit(main())
