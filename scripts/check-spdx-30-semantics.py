"""Validate generated SPDX 3.0.1 JSON-LD against the pinned official OWL/SHACL.
Run in a venv with pyshacl==0.30.1. No network dereferencing is performed.
"""
import hashlib
import json
from pathlib import Path
import sys
from rdflib import Graph, Namespace, RDF, RDFS
from pyshacl import validate
root = Path(__file__).resolve().parents[1] / 'reference/spdx/3.0.1'
lock = json.loads((root / 'schema-lock.json').read_text())
for name, pin in lock['files'].items():
    assert hashlib.sha256((root / name).read_bytes()).hexdigest() == pin['sha256'], name
context = json.loads((root / 'spdx-context.jsonld').read_text())['@context']
model = Graph().parse(root / 'spdx-model.ttl', format='turtle')
core = Namespace('https://spdx.org/rdf/3.0.1/terms/Core/')
ai = Namespace('https://spdx.org/rdf/3.0.1/terms/AI/')
software = Namespace('https://spdx.org/rdf/3.0.1/terms/Software/')
for filename in sys.argv[1:]:
    data = json.loads(Path(filename).read_text())
    assert data['@context'] == 'https://spdx.org/rdf/3.0.1/spdx-context.jsonld'
    data['@context'] = context
    graph = Graph().parse(data=json.dumps(data), format='json-ld')
    graph += model
    # Context is substituted locally without changing its terms. Ontology
    # supplies built-in license individuals, class inheritance and enums.
    conforms, _, report = validate(graph, shacl_graph=model, ont_graph=model, inference='none', advanced=True)
    assert conforms, report
    for subject in graph.subjects(RDF.type, ai.AIPackage):
        # Published RDF/schema omit AI external-cardinality updates from the
        # normative profile text. Enforce them independently of those artifacts.
        for predicate in [core.name,core.releaseTime,core.suppliedBy,software.downloadLocation,software.packageVersion,software.primaryPurpose]:
            assert len(list(graph.objects(subject,predicate))) == 1, str(predicate)
        for relation in ['hasDeclaredLicense','hasConcludedLicense']:
            matches=[node for node in graph.subjects(core['from'],subject) if (node,core.relationshipType,core['RelationshipType/'+relation]) in graph]
            assert len(matches)==1, relation
            targets=list(graph.objects(matches[0],core.to))
            assert len(targets)==1, relation
            any_license=Namespace('https://spdx.org/rdf/3.0.1/terms/SimpleLicensing/').AnyLicenseInfo
            assert any(any_license in set(graph.transitive_objects(type_,RDFS.subClassOf)) for type_ in graph.objects(targets[0],RDF.type)), 'AI license target must be AnyLicenseInfo'
    print(f'SPDX 3.0.1 OWL/SHACL + AI cardinalities passed: {filename}')
assert len(sys.argv)>1, 'Supply one or more generated SPDX 3.0.1 documents.'
