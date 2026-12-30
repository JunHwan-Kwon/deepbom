# Evidence IR compatibility catalog

Catalog **0.58.70** · draft. Generated from [one mapping definition](../../../config/evidence-compatibility.mjs); do not edit this table.

Core input-to-IR crosswalk and principal evidence exports. Field groups are navigation aids, not an exhaustive native-format field inventory or a claim of round-trip equivalence. Auxiliary CLI commands and runtime-specific profile fields are outside this catalog.

Implementation and regression-check references are traceability links, not test execution receipts or external certification. Artifact-specific coverage is reported in the resulting IR.

[Browse and search on DEEPBOM](https://deepbom.org/guides/evidence-ir/compatibility/) · [Version index](index.json) · [Version policy and review](../COMPATIBILITY.md)

## Input schemas → common IR → output schemas

Mapping status describes an implementation path. It is not a per-artifact pass result. Source and destination paths are grouped selectors; this is not an executable transformation specification.

Field selectors, interpretation boundaries, implementation paths and checks are retained in the [versioned JSON](0.58.70.json) and the interactive catalog above.

| Mapping | From → to | Status |
| --- | --- | --- |
| tflite-artifact | TFLite → Artifact IR | conditional |
| tflite-weight | TFLite → Weight IR | conditional |
| onnx-artifact | ONNX → Artifact IR | conditional |
| onnx-weight | ONNX → Weight IR | conditional |
| gguf-artifact | GGUF → Artifact IR | conditional |
| gguf-weight | GGUF → Weight IR | conditional |
| safetensors-artifact | SafeTensors → Artifact IR | conditional |
| safetensors-weight | SafeTensors → Weight IR | conditional |
| coreml-artifact | Core ML → Artifact IR | preview |
| coreml-weight | Core ML → Weight IR | conditional |
| executorch-artifact | ExecuTorch → Artifact IR | preview |
| executorch-weight | ExecuTorch → Weight IR | conditional |
| graphdef-artifact | TensorFlow GraphDef → Artifact IR | preview |
| savedmodel-artifact | TensorFlow SavedModel → Artifact IR | preview |
| hdf5-artifact | HDF5 → Artifact IR | preview |
| keras-artifact | Keras archive → Artifact IR | preview |
| pt2-artifact | PyTorch PT2 → Artifact IR | preview |
| pytorch_checkpoint-artifact | PyTorch checkpoint → Artifact IR | preview |
| model-structure-project | Model IR → Structure IDE project | conditional |
| artifact-model | Artifact IR → Model IR | implemented |
| model-source-hierarchy | Model IR → Model source hierarchy | conditional |
| onnx-source-annotations | ONNX → Model source hierarchy | conditional |
| hierarchy-view-query | Model source hierarchy → Source hierarchy view and query | conditional |
| model-weight-binding | Model IR → Weight IR | implemented |
| capture-activation | Activation capture → Activation IR | conditional |
| model-activation-binding | Model IR → Activation IR | implemented |
| metadata-provenance | Metadata & lineage → Provenance IR | conditional |
| omop-provenance | OMOP metadata → Provenance IR | conditional |
| files-provenance | Supporting files & BOM references → Provenance IR | conditional |
| model-provenance-binding | Model IR → Provenance IR | implemented |
| runtime-artifact | Runtime placement evidence → Artifact IR | conditional |
| conversion-artifact | Conversion receipt → Artifact IR | conditional |
| onnx-weight-lineage | ONNX → Paired model weight conversion evidence | conditional |
| tflite-weight-lineage | TFLite → Paired model weight conversion evidence | conditional |
| safetensors-weight-lineage | SafeTensors → Paired model weight conversion evidence | conditional |
| gguf-weight-lineage | GGUF → Paired model weight conversion evidence | conditional |
| weight-lineage-envelope | Paired model weight conversion evidence → Evidence envelope | conditional |
| artifact-json | Artifact IR → Artifact IR JSON | implemented |
| model-json | Model IR → Model IR JSON | implemented |
| weight-json | Weight IR → Weight IR JSON | implemented |
| activation-json | Activation IR → Activation IR JSON | implemented |
| provenance-json | Provenance IR → Provenance IR JSON | implemented |
| weight-conversation-query | Weight IR → Conversation weight query and plot | conditional |
| weight-numerical-details | Weight IR → Numerical detail | conditional |
| activation-numerical-details | Activation IR → Numerical detail | conditional |
| model-numerical-details | Model IR → Numerical detail | conditional |
| analysis-json | Analysis & finding ledgers → Full analysis JSON | implemented |
| analysis-json-compact | Analysis & finding ledgers → Compact analysis JSON | implemented |
| analysis-envelope | Analysis & finding ledgers → Evidence envelope | implemented |
| analysis-summary | Analysis & finding ledgers → Audit summary | implemented |
| analysis-cyclonedx | Analysis & finding ledgers → CycloneDX | implemented |
| analysis-sarif | Analysis & finding ledgers → SARIF | implemented |
| artifact-envelope | Artifact IR → Evidence envelope | conditional |
| provenance-cyclonedx | Provenance IR → CycloneDX | conditional |
| envelope-spdx | Evidence envelope → SPDX 2.3 | implemented |
| envelope-spdx-3.0.1 | Evidence envelope → SPDX 3.0.1 | implemented |
| onnx-serialized-metadata-envelope | ONNX → Evidence envelope | conditional |
| gguf-serialized-metadata-envelope | GGUF → Evidence envelope | conditional |
| safetensors-serialized-metadata-envelope | SafeTensors → Evidence envelope | conditional |
| hdf5-serialized-metadata-envelope | HDF5 → Evidence envelope | conditional |
| keras-serialized-metadata-envelope | Keras archive → Evidence envelope | conditional |
| model-summary | Model IR → Model summary | conditional |
| model-visualization | Model IR → Model visualization | conditional |
| provenance-tea | Provenance IR → TEA exchange | proposed |
| native-state-snapshot | Local PyTorch / TensorFlow model → Model State Snapshot | preview |
| snapshot-native-model | Model State Snapshot → Model IR · native state | preview |
| native-state-weight | Local PyTorch / TensorFlow model → Weight IR · native state | preview |
| native-capture-activation | Training observations → Activation IR · native state | preview |
| observations-training | Training observations → Training IR | preview |
| native-model-deepboard | Model IR · native state → DeepBoard and logger projections | preview |
| native-weight-deepboard | Weight IR · native state → DeepBoard and logger projections | preview |
| native-activation-deepboard | Activation IR · native state → DeepBoard and logger projections | preview |
| training-deepboard | Training IR → DeepBoard and logger projections | preview |
| native-model-optimization-report | Model IR · native state → Native optimization report | preview |
| native-state-optimization-report | Model State Snapshot → Native optimization report | preview |
| optimization-report-diff | Native optimization report → Optimization report diff | preview |
| development-analysis | Native optimization report → Development inspection, correspondence and bounded queries | preview |
| optimization-report-access | Native optimization report → Saved optimization report access | preview |
| weight-advanced-analysis | Weight IR → Advanced weight analysis | conditional |
| model-operator-weight-view | Model IR → Explorer weight evidence | conditional |
| weight-operator-weight-view | Weight IR → Explorer weight evidence | conditional |
| weight-analysis-operator-weight-view | Advanced weight analysis → Explorer weight evidence | conditional |
| builtin-quality-metric | Explicit prediction / target samples → Metric calculation configuration | preview |
| quality-observation-evaluation | Metric calculation configuration → External evaluation record | preview |
| managed-training-analysis | Training IR → Managed analysis result bindings | preview |
| managed-analysis-projection | Managed analysis result bindings → DeepBoard and logger projections | preview |
| native-snapshot-snapshot-ir | Model State Snapshot → Snapshot IR | conditional |
| workflow-request-snapshot-ir | Evidence workflow request → Snapshot IR | conditional |
| input-state-manifest-snapshot-ir | Dataset or configuration manifest → Snapshot IR | conditional |
| snapshot-ir-typed-provenance | Snapshot IR → Typed Provenance IR | conditional |
| input-omop-snapshot-typed-provenance | OMOP dataset snapshot connection → Typed Provenance IR | conditional |
| workflow-request-evaluation-protocol | Evidence workflow request → Evaluation protocol | conditional |
| workflow-request-evaluation-record | Evidence workflow request → External evaluation record | conditional |
| evaluation-protocol-change-review | Evaluation protocol → Model change review | conditional |
| evaluation-record-change-review | External evaluation record → Model change review | conditional |
| workflow-request-deployment-context | Evidence workflow request → Deployment declarations | conditional |
| snapshot-ir-workflow-result | Snapshot IR → Evidence workflow result | conditional |
| typed-provenance-workflow-result | Typed Provenance IR → Evidence workflow result | conditional |
| change-review-workflow-result | Model change review → Evidence workflow result | conditional |
| deployment-context-workflow-result | Deployment declarations → Evidence workflow result | conditional |
| training-workflow-result | Training IR → Evidence workflow result | conditional |
| native-model-workflow-result | Model IR · native state → Evidence workflow result | conditional |
| native-weight-workflow-result | Weight IR · native state → Evidence workflow result | conditional |
| native-activation-workflow-result | Activation IR · native state → Evidence workflow result | conditional |
| workflow-channels | Evidence workflow request → Evidence workflow result | conditional |
| workflow-standard-projection | Evidence workflow result → CycloneDX | conditional |
| workflow-spdx-projection | Evidence workflow result → SPDX 2.3 | conditional |
| workflow-report | Evidence workflow result → Evidence review HTML / PDF | conditional |
| workflow-loggers | Evidence workflow result → DeepBoard and logger projections | conditional |
| bom-input-cyclonedx | BOM declaration input → CycloneDX | conditional |
| bom-input-spdx | BOM declaration input → SPDX 2.3 | conditional |
| bom-input-spdx-3.0.1 | BOM declaration input → SPDX 3.0.1 | conditional |
| product-bom-integration | Product CycloneDX BOM → CycloneDX | conditional |
| analysis-bom-variants-output-cyclonedx | Analysis & finding ledgers → CycloneDX | implemented |
| analysis-bom-variants-output-spdx | Analysis & finding ledgers → SPDX 2.3 | implemented |
| analysis-bom-variants-output-spdx-3.0.1 | Analysis & finding ledgers → SPDX 3.0.1 | implemented |
| safetensors-observed-structure | SafeTensors → Analysis & finding ledgers | implemented |
| complete-payload-observations | Supporting files & BOM references → Analysis & finding ledgers | conditional |
| artifact-review-record | Artifact IR → Technical review record | conditional |
| output-envelope-review-record | Evidence envelope → Technical review record | conditional |
| weight-lineage-review-record | Paired model weight conversion evidence → Technical review record | conditional |
| output-cyclonedx-review-record | CycloneDX → Technical review record | conditional |
| output-spdx-review-record | SPDX 2.3 → Technical review record | conditional |
| output-spdx-3.0.1-review-record | SPDX 3.0.1 → Technical review record | conditional |
| weight-lineage-receipt-chain | Paired model weight conversion evidence → Ordered receipt continuity | conditional |
| declared-review-context | Organization review context → Technical review record | conditional |

## Schema inventory

| Endpoint | Kind | Contract | Schema |
| --- | --- | --- | --- |
| Artifact IR | ir | deepbom.artifact_ir.v2 | [JSON Schema](https://deepbom.org/schemas/deepbom-artifact-ir-v2.schema.json) |
| Model IR | ir | deepbom.model_ir.v1 | [JSON Schema](https://deepbom.org/schemas/deepbom-model-ir-v1.schema.json) |
| Weight IR | ir | deepbom.weight_ir.v1 | [JSON Schema](https://deepbom.org/schemas/deepbom-numerical-ir-v1.schema.json#/$defs/weight_ir) |
| Activation IR | ir | deepbom.activation_ir.v1 | [JSON Schema](https://deepbom.org/schemas/deepbom-numerical-ir-v1.schema.json#/$defs/activation_ir) |
| Provenance IR | ir | deepbom.provenance_ir.v1 | [JSON Schema](https://deepbom.org/schemas/deepbom-provenance-ir-v1.schema.json) |
| TFLite | input | Model / SubGraph / Tensor / Buffer | Native contract / no standalone JSON Schema |
| ONNX | input | ModelProto.graph / NodeProto / ValueInfoProto / TensorProto | Native contract / no standalone JSON Schema |
| GGUF | input | Header / metadata key-values / tensor directory / GGML blocks | Native contract / no standalone JSON Schema |
| SafeTensors | input | JSON header / dtype / shape / data_offsets / shard index | Native contract / no standalone JSON Schema |
| Core ML | input | Model description / NeuralNetwork / ML Program / package manifest | Native contract / no standalone JSON Schema |
| ExecuTorch | input | ET12 plans / EValues / instructions / segments / FT01 | Native contract / no standalone JSON Schema |
| TensorFlow GraphDef | input | GraphDef.node / inputs / Placeholder / Const | Native contract / no standalone JSON Schema |
| TensorFlow SavedModel | input | Selected MetaGraph / functions / signatures / bounded TensorBundle variables | Native contract / no standalone JSON Schema |
| HDF5 | input | Bounded object, link and fixed numeric dataset inventory | Native contract / no standalone JSON Schema |
| Keras archive | input | config.json / Sequential order / keras_history | Native contract / no standalone JSON Schema |
| PyTorch PT2 | input | First models/*.json ExportedProgram dependencies | Native contract / no standalone JSON Schema |
| PyTorch checkpoint | input | Archive members / pickle opcode inventory | Native contract / no standalone JSON Schema |
| Activation capture | input | deepbom.activation_capture.v1 | [JSON Schema](https://deepbom.org/schemas/deepbom-numerical-ir-v1.schema.json#/$defs/activation_capture) |
| Metadata & lineage | input | deepbom.provenance_input.v1 | [JSON Schema](https://deepbom.org/schemas/deepbom-provenance-ir-v1.schema.json#/$defs/generic_input) |
| OMOP metadata | input | deepbom.omop_metadata_input.v1 | [JSON Schema](https://deepbom.org/schemas/deepbom-provenance-ir-v1.schema.json#/$defs/omop_input) |
| Supporting files & BOM references | input | Provided files + declared BOM identifiers | Native contract / no standalone JSON Schema |
| Runtime placement evidence | input | Format-specific imported runtime evidence | Native contract / no standalone JSON Schema |
| Conversion receipt | input | deepbom.conversion_receipt.v1 | Native contract / no standalone JSON Schema |
| Analysis & finding ledgers | context | Format-specific analysis + normalized findings | Native contract / no standalone JSON Schema |
| Structure IDE project | output | deepbom.structure_project.v1 | Native contract / no standalone JSON Schema |
| Model source hierarchy | context | deepbom.model_hierarchy.v1 | [JSON Schema](https://deepbom.org/schemas/deepbom-model-hierarchy-v1.schema.json#/$defs/hierarchy) |
| Source hierarchy view and query | output | deepbom.model_hierarchy_view.v1 / deepbom.model_hierarchy_query.v1 | [JSON Schema](https://deepbom.org/schemas/deepbom-model-hierarchy-v1.schema.json) |
| Paired model weight conversion evidence | ir | deepbom.weight_lineage.v1 | [JSON Schema](https://deepbom.org/schemas/deepbom-weight-lineage-v1.schema.json) |
| Artifact IR JSON | output | deepbom.artifact_ir.v2 | [JSON Schema](https://deepbom.org/schemas/deepbom-artifact-ir-v2.schema.json) |
| Model IR JSON | output | deepbom.model_ir.v1 | [JSON Schema](https://deepbom.org/schemas/deepbom-model-ir-v1.schema.json) |
| Weight IR JSON | output | deepbom.weight_ir.v1 | [JSON Schema](https://deepbom.org/schemas/deepbom-numerical-ir-v1.schema.json#/$defs/weight_ir) |
| Activation IR JSON | output | deepbom.activation_ir.v1 | [JSON Schema](https://deepbom.org/schemas/deepbom-numerical-ir-v1.schema.json#/$defs/activation_ir) |
| Provenance IR JSON | output | deepbom.provenance_ir.v1 | [JSON Schema](https://deepbom.org/schemas/deepbom-provenance-ir-v1.schema.json) |
| Conversation weight query and plot | output | deepbom.evidence_query_result.v1 / SVG | Native contract / no standalone JSON Schema |
| Audit summary | output | deepbom.review_summary.v1 | Native contract / no standalone JSON Schema |
| Full analysis JSON | output | format_specific_complete_evidence | Native contract / no standalone JSON Schema |
| Compact analysis JSON | output | format_specific_complete_evidence | Native contract / no standalone JSON Schema |
| Evidence envelope | output | deepbom.artifact_evidence_envelope.v1 | Native contract / no standalone JSON Schema |
| CycloneDX | output | CycloneDX 1.7 | Native contract / no standalone JSON Schema |
| SPDX 2.3 | output | SPDX-2.3 | Native contract / no standalone JSON Schema |
| SPDX 3.0.1 | output | SPDX-3.0.1 | Native contract / no standalone JSON Schema |
| SARIF | output | SARIF 2.1.0 | Native contract / no standalone JSON Schema |
| Numerical detail | output | deepbom.numerical_details.v1 | [JSON Schema](https://deepbom.org/schemas/deepbom-numerical-details-v1.schema.json) |
| Model summary | output | deepbom.model_summary.v1 | Native contract / no standalone JSON Schema |
| Model visualization | output | deepbom.model_ir_visualization_manifest.v1 | Native contract / no standalone JSON Schema |
| TEA exchange | output | Transparency Exchange API | Native contract / no standalone JSON Schema |
| Local PyTorch / TensorFlow model | input | deepbom.native_evidence_input.v1 | [JSON Schema](https://deepbom.org/schemas/deepbom-native-evidence-v1.schema.json#/$defs/input) |
| Model State Snapshot | context | deepbom.model_state_snapshot.v1 | [JSON Schema](https://deepbom.org/schemas/deepbom-native-evidence-v1.schema.json#/$defs/snapshot) |
| Model IR · native state | ir | deepbom.model_ir.v2 | [JSON Schema](https://deepbom.org/schemas/deepbom-native-evidence-v1.schema.json#/$defs/model) |
| Weight IR · native state | ir | deepbom.weight_ir.v2 | [JSON Schema](https://deepbom.org/schemas/deepbom-native-evidence-v1.schema.json#/$defs/weight) |
| Activation IR · native state | ir | deepbom.activation_ir.v2 | [JSON Schema](https://deepbom.org/schemas/deepbom-native-evidence-v1.schema.json#/$defs/activation) |
| Training IR | ir | deepbom.training_ir.v1 | [JSON Schema](https://deepbom.org/schemas/deepbom-native-evidence-v1.schema.json#/$defs/training) |
| Training observations | input | deepbom.training_input.v1 | [JSON Schema](https://deepbom.org/schemas/deepbom-native-evidence-v1.schema.json#/$defs/training_input) |
| DeepBoard and logger projections | output | Native evidence exports | Native contract / no standalone JSON Schema |
| Native optimization report | output | deepbom.optimization_report.v1 | [JSON Schema](https://deepbom.org/schemas/deepbom-optimization-report-v1.schema.json) |
| Optimization report diff | output | deepbom.optimization_diff.v1 | [JSON Schema](https://deepbom.org/schemas/deepbom-optimization-diff-v1.schema.json) |
| Saved optimization report access | output | deepbom.optimization_report_query.v1 / deepbom.optimization_report_export.v1 | [JSON Schema](https://deepbom.org/schemas/deepbom-optimization-report-access-v1.schema.json) |
| Development inspection, correspondence and bounded queries | output | deepbom.native_inspection.v1 / deepbom.analysis_facts.v1 / deepbom.optimization_report_query.v2 / deepbom.transformation_correspondence.v1 / deepbom.mapped_model_comparison.v1 | [JSON Schema](https://deepbom.org/schemas/deepbom-development-analysis-v1.schema.json) |
| Advanced weight analysis | context | deepbom.weight_analysis.v1 | [JSON Schema](https://deepbom.org/schemas/deepbom-weight-analysis-v1.schema.json) |
| Explorer weight evidence | output | Model/Weight IR consumer projection | Native contract / no standalone JSON Schema |
| Snapshot IR | ir | deepbom.snapshot_ir.v1 | [JSON Schema](https://deepbom.org/schemas/deepbom-evidence-workflow-v1.schema.json#/$defs/snapshot) |
| Typed Provenance IR | ir | deepbom.provenance_ir.v2 | [JSON Schema](https://deepbom.org/schemas/deepbom-evidence-workflow-v1.schema.json#/$defs/provenance) |
| Evidence workflow request | input | deepbom.evidence_workflow_request.v1 | [JSON Schema](https://deepbom.org/schemas/deepbom-evidence-workflow-v1.schema.json#/$defs/request) |
| OMOP dataset snapshot connection | input | deepbom.omop_snapshot_input.v1 | [JSON Schema](https://deepbom.org/schemas/deepbom-evidence-workflow-v1.schema.json#/$defs/omop_input) |
| Dataset or configuration manifest | input | deepbom.dataset_release_input.v1 / deepbom.configuration_input.v1 | [JSON Schema](https://deepbom.org/schemas/deepbom-evidence-workflow-v1.schema.json#/$defs/manifest) |
| Evidence workflow result | output | deepbom.evidence_workflow_result.v1 | [JSON Schema](https://deepbom.org/schemas/deepbom-evidence-workflow-v1.schema.json#/$defs/result) |
| Evaluation protocol | context | deepbom.evaluation_protocol.v1 | [JSON Schema](https://deepbom.org/schemas/deepbom-evidence-workflow-v1.schema.json#/$defs/protocol) |
| External evaluation record | context | deepbom.evaluation_record.v1 | [JSON Schema](https://deepbom.org/schemas/deepbom-evidence-workflow-v1.schema.json#/$defs/evaluation) |
| Model change review | context | deepbom.change_review.v1 | [JSON Schema](https://deepbom.org/schemas/deepbom-evidence-workflow-v1.schema.json#/$defs/review) |
| Deployment declarations | context | deepbom.deployment_context.v1 | [JSON Schema](https://deepbom.org/schemas/deepbom-evidence-workflow-v1.schema.json#/$defs/deployment) |
| Explicit prediction / target samples | input | Native dense tensor transport | Native contract / no standalone JSON Schema |
| Metric calculation configuration | context | deepbom.metric_configuration.v1 / deepbom.metric_configuration.v2 | [JSON Schema](https://deepbom.org/schemas/deepbom-development-analysis-v1.schema.json) |
| Managed analysis result bindings | context | deepbom.analysis_bindings.v1 | Native contract / no standalone JSON Schema |
| Evidence review HTML / PDF | output | deepbom.evidence_report_view.v1 | Native contract / no standalone JSON Schema |
| BOM declaration input | input | deepbom.bom_input.v1 | [JSON Schema](https://deepbom.org/schemas/deepbom-bom-input-v1.schema.json) |
| Product CycloneDX BOM | input | CycloneDX JSON 1.4 / 1.5 / 1.6 / 1.7 | Native contract / no standalone JSON Schema |
| Technical review record | output | deepbom.reviewer_record.v1 | [JSON Schema](https://deepbom.org/schemas/deepbom-reviewer-record-v1.schema.json) |
| Ordered receipt continuity | output | deepbom.receipt_chain.v1 | [JSON Schema](https://deepbom.org/schemas/deepbom-receipt-chain-v1.schema.json) |
| Organization review context | input | deepbom.review_declarations.v2 | [JSON Schema](https://deepbom.org/schemas/deepbom-review-declarations-v2.schema.json) |
