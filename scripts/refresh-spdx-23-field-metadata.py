"""Pin SPDX 2.3 field tables from the same official revision as its JSON Schema."""
import concurrent.futures
import hashlib
import json
import re
from pathlib import Path
from urllib.request import urlopen
root=Path(__file__).resolve().parent.parent
folder=root/'reference/spdx/2.3'
revision=json.loads((folder/'schema-lock.json').read_text())['revision']
chapters=['document-creation-information','package-information','file-information','snippet-information','other-licensing-information-detected','relationships-between-SPDX-elements','annotations','review-information-deprecated']
def fetch(chapter):
    raw=urlopen(f'https://raw.githubusercontent.com/spdx/spdx-spec/{revision}/chapters/{chapter}.md',timeout=30).read()
    text=raw.decode(); fields=[]
    for match in re.finditer(r'^## (\d+\.\d+) (.+?)(?=^## |\Z)',text,re.M|re.S):
        block=match.group(2)
        required=re.search(r'^\| Required \| (.*?)\|',block,re.M)
        cardinality=re.search(r'^\| Cardinality \| (.*?)\|',block,re.M)
        if not required or not cardinality:continue
        rdf=re.search(r'RDF: (?:Property|Properties) [`"]spdx:(\w+)',block)
        fields.append({'section':match.group(1),'title':block.splitlines()[0].split(' <a')[0],
                       'rdfProperty':rdf.group(1) if rdf else None,'required':required.group(1).strip(),'cardinality':cardinality.group(1).strip(),
                       'specification':f'https://github.com/spdx/spdx-spec/blob/{revision}/chapters/{chapter}.md#L{text[:match.start()].count(chr(10))+1}'})
    return chapter,{'sha256':hashlib.sha256(raw).hexdigest(),'fields':fields}
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool: data=dict(pool.map(fetch,chapters))
encoded=(json.dumps({'version':'2.3','revision':revision,'chapters':data},indent=2)+'\n').encode()
(folder/'field-metadata.json').write_bytes(encoded)
(folder/'field-metadata.sha256').write_text(hashlib.sha256(encoded).hexdigest()+'\n')
print('Pinned normative metadata:',sum(len(v['fields']) for v in data.values()))
