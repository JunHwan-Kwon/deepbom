"""Independent h5py producer oracle for bounded HDF5 attribute extraction."""
from pathlib import Path
import tempfile
import subprocess
import h5py
import numpy as np
with tempfile.TemporaryDirectory(prefix='deepbom-hdf5-attributes-') as directory:
    path = Path(directory) / 'attributes.h5'
    with h5py.File(path, 'w', libver='latest', track_order=True) as f:
        f.attrs['integer'] = np.array([-(2**63),2**63-1],dtype='>i8')
        f.attrs['unsigned'] = np.array([2**64-1],dtype='u8')
        f.attrs['float'] = np.array([float('nan'),float('inf'),-0.0],dtype='>f8')
        f.attrs['boolean'] = True
        f.attrs['text'] = np.array(['alpha','한글'],dtype=h5py.string_dtype())
        f.attrs['null'] = h5py.Empty('f')
        f.attrs['too_many_elements'] = np.zeros(65537,dtype='u1')
        f.attrs['too_much_text'] = 'a' * (16 * 1024 * 1024)
        f.attrs['compound'] = np.array([(3,4.)],dtype=[('count','i4'),('score','f8')])
        group=f.create_group('weights');group.attrs['source']='group declaration'
        dataset=group.create_dataset('kernel',data=np.array([1.,2.],dtype='f4'));dataset.attrs['role']='dataset declaration'
        f['alias']=dataset;f['cycle']=f;f['soft']=h5py.SoftLink('/weights')
    script=r'''
    import assert from 'node:assert/strict';import fs from 'node:fs/promises';
    import {inspectHdf5Objects} from './web/lib/hdf5-source.js';
    const inventory=await inspectHdf5Objects(new Uint8Array(await fs.readFile(process.argv[1])));
    const rows=inventory.attributes.entries;const root=Object.fromEntries(rows.filter(r=>r.path==='/').map(r=>[r.name,r]));
    assert.equal(root.integer.status,'complete');assert.deepEqual(root.integer.value.map(v=>v.value),['-9223372036854775808','9223372036854775807']);
    assert.equal(root.unsigned.value[0].value,'18446744073709551615');
    assert.deepEqual(root.float.value.map(v=>v.value),['NaN','Infinity','-0']);
    assert.equal(root.boolean.value,1);assert.deepEqual(root.boolean.enum_members,{FALSE:0,TRUE:1});
    assert.deepEqual(root.text.value,['alpha','한글']);assert.equal(root.null.value,null);
    assert.equal(root.too_many_elements.status,'not_assessed_budget');assert.equal(root.too_much_text.status,'not_assessed_budget');
    assert.equal(root.compound.status,'not_assessed_datatype');assert.equal(inventory.attributes.status,'partial');
    assert.equal(rows.filter(r=>r.name==='role').length,1,'Hard-link attributes must not duplicate');
    assert(rows.some(r=>r.name==='source'&&r.value==='group declaration'));assert(inventory.excluded.some(r=>r.path==='/soft'));
    console.log('HDF5 attributes: h5py oracle passed exact BE int64/uint64, nonfinite/signed zero, enum, Unicode, null, groups/datasets, aliases and explicit resource/datatype omissions.');
    '''
    subprocess.run(['node','--input-type=module','-e',script,str(path)],check=True)
