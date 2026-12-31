"""Independent static field comparisons for every entry in the pinned public corpus.
No model execution. Unsupported fields stay explicit gaps, never successful checks.
"""
import argparse, collections, hashlib, importlib.metadata, json, pathlib, subprocess, sys, zipfile, tempfile
from datetime import datetime, timezone


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    with open(path, 'rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inventory', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--cli', default='bin/deepbom.mjs')
    args = parser.parse_args()
    output = pathlib.Path(args.output)
    if output.exists():
        parser.error('Retain earlier execution records; output already exists.')
    inventory = json.loads(pathlib.Path(args.inventory).read_text())
    if inventory['schema'] != 'deepbom.public_field_oracle_inventory.v1':
        parser.error('Wrong inventory contract.')
    records = []
    runner_sha256=file_sha(__file__)
    manifests={p:file_sha(p) for p in ['corpus/public-multiformat-corpus.v1.json','corpus/public-tflite-corpus.v1.json']}
    versions = {p: importlib.metadata.version(p) for p in ['onnx', 'safetensors', 'numpy', 'gguf', 'ai-edge-litert', 'coremltools']}
    version = json.loads(pathlib.Path('package.json').read_text())['version']
    for item in inventory['artifacts']:
        file = pathlib.Path(item['path']); source_file=file; temporary=None
        row = dict(id=item['id'], format=item['format'], sha256=item['sha256'], source=item['source'], checks=[], not_assessed=[])
        records.append(row)
        def check(name, pointer, expected, actual):
            # Full arrays are reproducible from source; digests keep the release report small.
            encode = lambda v: json.dumps(v, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()
            row['checks'].append(dict(field=name, source_pointer=pointer, status='pass' if expected == actual else 'mismatch', expected_sha256=sha(encode(expected)), observed_sha256=sha(encode(actual))))
        try:
            if file_sha(file) != item['sha256'] or file.stat().st_size != item['size']:
                raise ValueError('Source byte identity does not match the pinned manifest.')
            if item['format']=='coreml' and zipfile.is_zipfile(file):
                with zipfile.ZipFile(file) as archive:
                    members=[entry for entry in archive.infolist() if entry.filename.endswith('.mlmodel') and not entry.filename.startswith('__MACOSX/')]
                    if len(members)!=1 or members[0].file_size>64*1024*1024:
                        raise ValueError('Archive requires one bounded model protobuf component.')
                    temporary=tempfile.TemporaryDirectory(prefix='deepbom-coreml-oracle-')
                    file=pathlib.Path(temporary.name)/'model.mlmodel';file.write_bytes(archive.read(members[0]))
                    row['analysis_input']={'kind':'archive_model_protobuf_only','member':members[0].filename,'sha256':file_sha(file),'size':file.stat().st_size}
                    row['not_assessed'].append('Archive weight blobs and package-wide identity; component bytes are bound to the original archive digest')
            process = subprocess.run(['node', args.cli, 'audit', str(file), '--section', 'artifact_ir', '--compact'], capture_output=True, text=True, timeout=300)
            if process.returncode:
                raise ValueError('CLI audit failed: ' + process.stderr[:500])
            ir = json.loads(process.stdout)['sections']['artifact_ir']
            row['artifact_ir_sha256'] = ir['artifact_ir_sha256']
            check('file_sha256', '/artifact/sha256', file_sha(file), ir['artifact']['sha256'])
            check('file_bytes', '/artifact/byte_length/decimal', str(file.stat().st_size), ir['artifact']['byte_length']['decimal'])
            storage, graph = ir['storage_topology']['objects'], ir['graph']
            values = {v['id']: v for v in graph['values']}
            if item['format'] == 'onnx':
                import onnx
                model = onnx.load(file, load_external_data=False)
                dtype = lambda n: {'FLOAT': 'FLOAT32', 'DOUBLE': 'FLOAT64'}.get(onnx.TensorProto.DataType.Name(n), onnx.TensorProto.DataType.Name(n))
                primary = graph['primary_scope_ref']
                check('primary_ordered_operators', '/graph/operators', [[n.domain or 'ai.onnx', n.op_type] for n in model.graph.node], [[n['domain'] or 'ai.onnx', n['op_type']] for n in graph['operators'] if n['scope_ref'] == primary])
                primary_values = {v['name']: v for v in graph['values'] if v['scope_ref'] == primary}
                observed = [primary_values[t.name] for t in model.graph.initializer if t.name in primary_values]
                check('primary_initializer_names_shapes_dtypes', '/graph/values', sorted([[t.name, dtype(t.data_type), list(t.dims)] for t in model.graph.initializer]), sorted([[t['name'], t['dtype'], t['shape']] for t in observed]))
                for side in ['input', 'output']:
                    ports = getattr(model.graph, side)
                    if all(p.type.HasField('tensor_type') and all(d.HasField('dim_value') for d in p.type.tensor_type.shape.dim) for p in ports):
                        check(side + '_contract', '/graph/' + side + 's', [[p.name, dtype(p.type.tensor_type.elem_type), [d.dim_value for d in p.type.tensor_type.shape.dim]] for p in ports], [[values[r]['name'], values[r]['dtype'], values[r]['shape']] for r in graph[side + 's']])
                    else:
                        row['not_assessed'].append(side + ': symbolic/non-tensor interface field comparison')
                row['not_assessed'] += ['Nested graphs, tensor payloads, external data contents, quantization parameters']
                row['oracle'] = 'onnx'
            elif item['format'] == 'safetensors':
                from safetensors import safe_open
                with safe_open(file, framework='numpy') as model:
                    check('tensor_names_shapes_dtypes', '/storage_topology/objects', sorted([[n, model.get_slice(n).get_dtype(), model.get_slice(n).get_shape()] for n in model.keys()]), sorted([[s['name'], s['dtype'], s['shape']] for s in storage]))
                row['not_assessed'] += ['Tensor payloads and architecture inferred from sidecars; this record covers the selected physical shard']
                row['oracle'] = 'safetensors'
            elif item['format'] == 'gguf':
                from gguf import GGUFReader
                model = GGUFReader(str(file))
                check('tensor_names_shapes_encodings', '/storage_topology/objects', sorted([[t.name, t.tensor_type.name, t.shape.tolist()] for t in model.tensors]), sorted([[s['name'], s['dtype'], s['shape']] for s in storage]))
                check('tensor_byte_lengths', '/storage_topology/objects', sorted([[t.name, str(t.n_bytes)] for t in model.tensors]), sorted([[s['name'], s['serialized_byte_length']['decimal']] for s in storage]))
                check('tensor_payload_hashes', '/storage_topology/objects', sorted([[t.name, sha(t.data.tobytes())] for t in model.tensors]), sorted([[s['name'], s['payload_sha256']] for s in storage]))
                row['not_assessed'] += ['Dequantized numerical values, architecture interpretation, executable graph']
                row['oracle'] = 'gguf'
            elif item['format'] == 'tflite':
                from ai_edge_litert import schema_py_generated as schema
                model = schema.Model.GetRootAsModel(file.read_bytes(), 0)
                type_names = {v: k for k, v in vars(schema.TensorType).items() if isinstance(v, int)}
                decode = lambda s: s.decode('utf-8', errors='replace') if s else ''
                scopes = {s['id']: s['native_index'] for s in graph['scopes']}
                expected = []
                for i in range(model.SubgraphsLength()):
                    g = model.Subgraphs(i)
                    for j in range(g.TensorsLength()):
                        t = g.Tensors(j)
                        expected.append([i, j, decode(t.Name()), type_names[t.Type()], [t.ShapeSignature(k) for k in range(t.ShapeSignatureLength())] if t.ShapeSignatureLength() else [t.Shape(k) for k in range(t.ShapeLength())]])
                check('all_subgraph_tensor_names_effective_shapes_dtypes', '/graph/values', sorted(expected), sorted([[scopes[v['scope_ref']], v['native_index'], v['name'], v['dtype'], v['shape']] for v in graph['values']]))
                check('all_subgraph_operator_count', '/graph/operators', sum(model.Subgraphs(i).OperatorsLength() for i in range(model.SubgraphsLength())), len(graph['operators']))
                row['not_assessed'] += ['Allocated shape differs from effective dynamic shape: shape_signature takes precedence. Tensor payloads, sparsity, quantization scales and zero points, runtime execution not compared']
                row['oracle'] = 'ai-edge-litert.schema_py_generated'
            elif item['format'] == 'coreml':
                from coremltools.proto import Model_pb2
                model = Model_pb2.Model()
                if zipfile.is_zipfile(file):
                    with zipfile.ZipFile(file) as z:
                        names = [n for n in z.namelist() if n.endswith('.mlmodel')]
                        if len(names) != 1:
                            raise ValueError('Package requires a unique model protobuf entry.')
                        model.ParseFromString(z.read(names[0]))
                else:
                    model.ParseFromString(file.read_bytes())
                interface=model.description
                function_name=None; computed=set()
                if model.WhichOneof('Type')=='mlProgram':
                    names=list(model.mlProgram.functions)
                    function_name=model.description.defaultFunctionName or ('main' if 'main' in names else names[0])
                    function=model.mlProgram.functions[function_name]
                    block=function.block_specializations[function.opset]
                    computed={value.name for op in block.operations for value in op.outputs}
                    declared=next((f for f in model.description.functions if f.name==function_name),None)
                    if declared is not None: interface=declared
                    row['not_assessed'].append('MIL computed values have a function-name namespace in Artifact IR; this field comparison applies that declared normalization, without asserting public feature semantics')
                for side in ['input', 'output']:
                    expected=[(function_name+'/'+p.name if function_name and side=='output' and p.name in computed else p.name) for p in getattr(interface, side)]
                    check(side + '_canonical_names', '/graph/' + side + 's', expected, [values[r]['name'] for r in graph[side + 's']])
                row['not_assessed'] += ['Weight encodings, internal MIL/neural-network graphs, flexible shape bounds and runtime execution']
                row['oracle'] = 'coremltools.proto'
            if file_sha(source_file) != item['sha256']:
                raise ValueError('Source changed during comparison.')
            row['status'] = 'mismatch' if any(c['status'] == 'mismatch' for c in row['checks']) else 'assessed'
        except Exception as error:
            row['status'] = 'error'
            row['not_assessed'].append(str(error)[:700])
            if item['format']=='gguf' and isinstance(error,ValueError) and 'Quantized tensor row size' in str(error):
                rejection=subprocess.run(['node',args.cli,'audit',str(file),'--output-format','envelope','--compact'],capture_output=True,text=True,timeout=300)
                envelope=json.loads(rejection.stdout) if rejection.returncode==0 else {}
                check('invalid_row_cardinality_reported','/findings',True,any(f['id']=='EA-GGF-0001' for f in envelope.get('findings',[])))
                row['oracle']='gguf';row['status']='assessed_invalid_input' if row['checks'][-1]['status']=='pass' else 'mismatch'
                row['not_assessed'].append('Official gguf-py rejects this malformed public input. Only file identity and the independently confirmed invalid-storage finding are checked; no tensor-field agreement is claimed.')
        finally:
            if temporary: temporary.cleanup()
        print(item['id'] + ': ' + row['status'], flush=True)
    formats = {}
    for fmt in ['onnx', 'tflite', 'gguf', 'safetensors', 'coreml', 'executorch']:
        selected = [r for r in records if r['format'] == fmt]
        formats[fmt] = dict(artifacts=len(selected), assessed=sum(r['status'] == 'assessed' for r in selected), invalid_inputs=sum(r['status']=='assessed_invalid_input' for r in selected), checks=sum(len(r['checks']) for r in selected), mismatches=sum(c['status'] == 'mismatch' for r in selected for c in r['checks']), errors=sum(r['status'] == 'error' for r in selected))
    report = dict(schema='deepbom.public_field_oracle_execution.v1', generated_at=datetime.now(timezone.utc).isoformat(), analyzer_version=version, runner_sha256=runner_sha256, manifest_sha256=manifests, inventory_sha256=file_sha(args.inventory), oracle_versions=versions, formats=formats, records=records, not_assessed_formats=[f for f, r in formats.items() if not r['checks']], boundary='Field-level static comparisons on all pinned public corpus records. Path records may share bytes. Each row declares unassessed fields; zero mismatches does not establish runtime behavior, clinical performance, tool qualification or correctness outside these fields. ExecuTorch has no independent public-corpus oracle in this execution.')
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x') as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False)
        stream.write('\n')
    print(json.dumps(formats, indent=2))
    return int(any(r['status'] not in ['assessed','assessed_invalid_input'] for r in records))

if __name__ == '__main__':
    sys.exit(main())
