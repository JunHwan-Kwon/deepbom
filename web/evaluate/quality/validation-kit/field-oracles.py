"""Offline, bounded field comparisons on the kit's hash-pinned authored fixtures."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from datetime import datetime, timezone


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cli', help='Absolute path to a checked-out deepbom.mjs; otherwise use installed deepbom')
    parser.add_argument('--output', required=True, help='New JSON output file; never overwrites')
    args = parser.parse_args()
    kit = Path(__file__).resolve().parent
    output = Path(args.output).resolve()
    if output.exists():
        parser.error('Output already exists; retain the earlier execution record.')
    import onnx
    import safetensors
    command = ['node', str(Path(args.cli).resolve())] if args.cli else ['deepbom']
    expected = json.loads((kit / 'expected.json').read_text())
    rows = []

    def call(*arguments):
        result = subprocess.run(command + list(arguments), capture_output=True, text=True, timeout=120, cwd=kit)
        if result.returncode:
            raise RuntimeError('DEEPBOM rejected the fixture: ' + result.stderr[:2000])
        return json.loads(result.stdout)

    self_test = call('self-test', '--json')
    if self_test['status'] != 'pass':
        raise RuntimeError('Installation self-test did not pass.')
    for name, approved_digest in expected['fixtures'].items():
        if Path(name).suffix not in ('.onnx', '.safetensors'):
            continue
        file = kit / name
        raw = file.read_bytes()
        if len(raw) > 2 * 1024 * 1024 or digest(raw) != approved_digest:
            raise RuntimeError('Fixture size or identity mismatch: ' + name)
        selection = call('audit', str(file), '--section', 'artifact_ir', '--compact')
        ir = selection['sections']['artifact_ir']
        checks = []

        def check(field, pointer, reference, observed):
            checks.append(dict(field=field, source_pointer=pointer, expected=reference, observed=observed,
                               status='pass' if reference == observed else 'mismatch'))

        check('file_sha256', '/artifact/sha256', digest(raw), ir['artifact']['sha256'])
        check('file_bytes', '/artifact/byte_length/decimal', str(len(raw)), ir['artifact']['byte_length']['decimal'])
        storage = ir['storage_topology']['objects']
        if file.suffix == '.onnx':
            # These authored fixtures have no external data or nested graphs. Do not infer external coverage.
            model = onnx.load(file, load_external_data=False)
            if any(t.external_data for t in model.graph.initializer):
                raise RuntimeError('This fixture oracle does not resolve external tensor data.')
            dtype = lambda n: {'FLOAT': 'FLOAT32', 'DOUBLE': 'FLOAT64'}.get(onnx.TensorProto.DataType.Name(n), onnx.TensorProto.DataType.Name(n))
            reference = sorted([[t.name, dtype(t.data_type), list(t.dims)] for t in model.graph.initializer])
            check('initializer_names_shapes_dtypes', '/storage_topology/objects', reference,
                  sorted([[t['name'], t['dtype'], t['shape']] for t in storage]))
            operators = ir['graph']['operators']
            check('ordered_operators', '/graph/operators', [[n.domain or 'ai.onnx', n.op_type] for n in model.graph.node],
                  [[n['domain'] or 'ai.onnx', n['op_type']] for n in operators])
            values = {v['id']: v for v in ir['graph']['values']}
            for side in ('input', 'output'):
                reference = []
                for port in getattr(model.graph, side):
                    tensor = port.type.tensor_type
                    if not port.type.HasField('tensor_type') or any(not d.HasField('dim_value') for d in tensor.shape.dim):
                        raise RuntimeError('This fixture oracle requires fixed tensor interfaces.')
                    reference.append([port.name, dtype(tensor.elem_type), [d.dim_value for d in tensor.shape.dim]])
                observed = [[values[ref]['name'], values[ref]['dtype'], values[ref]['shape']] for ref in ir['graph'][side + 's']]
                check(side + '_contract', '/graph/' + side + 's', reference, observed)
            oracle = {'name': 'onnx', 'version': onnx.__version__}
            gaps = ['ONNX tensor payload hashes', 'quantization parameters', 'symbolic/non-tensor interfaces', 'nested graphs and external data']
        else:
            with safetensors.safe_open(file, framework='numpy') as handle:
                reference = sorted([[name, handle.get_slice(name).get_dtype(), handle.get_slice(name).get_shape()] for name in handle.keys()])
                check('tensor_names_shapes_dtypes', '/storage_topology/objects', reference,
                      sorted([[t['name'], t['dtype'], t['shape']] for t in storage]))
                check('tensor_payload_hashes', '/storage_topology/objects',
                      sorted([[name, digest(handle.get_tensor(name).tobytes(order='C'))] for name in handle.keys()]),
                      sorted([[t['name'], t['payload_sha256']] for t in storage]))
            oracle = {'name': 'safetensors', 'version': safetensors.__version__}
            gaps = ['quantization parameters', 'shards', 'encodings absent from these fixtures']
        if digest(file.read_bytes()) != approved_digest:
            raise RuntimeError('Fixture changed during comparison: ' + name)
        rows.append(dict(fixture=name, sha256=approved_digest, artifact_ir_sha256=ir['artifact_ir_sha256'],
                         oracle=oracle, checks=checks, not_assessed=gaps))
    count = sum(len(row['checks']) for row in rows)
    mismatches = sum(check['status'] != 'pass' for row in rows for check in row['checks'])
    report = dict(schema='deepbom.field_oracle_execution.v1', generated_at=datetime.now(timezone.utc).isoformat(),
                  engine=self_test, python=platform.python_version(), platform=sys.platform,
                  packages={name: importlib.metadata.version(name) for name in ('onnx', 'safetensors', 'numpy', 'protobuf', 'ml_dtypes')},
                  runner_sha256=digest(Path(__file__).read_bytes()), fixture_manifest_sha256=digest((kit / 'expected.json').read_bytes()),
                  source_cli_sha256=digest(Path(args.cli).read_bytes()) if args.cli else None,
                  summary=dict(artifacts=len(rows), checks=count, mismatches=mismatches), records=rows,
                  not_assessed_formats=['TFLite', 'GGUF', 'Core ML', 'ExecuTorch'],
                  boundary='Authored-fixture field comparisons in this recorded environment only. Not a full public-corpus sweep, parser validation certificate, inference test or organization approval.')
    with output.open('x') as stream:
        json.dump(report, stream, indent=2)
        stream.write('\n')
    print(json.dumps(report['summary']))
    return 1 if mismatches else 0


if __name__ == '__main__':
    raise SystemExit(main())
