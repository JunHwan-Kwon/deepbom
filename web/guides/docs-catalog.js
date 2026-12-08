// One ordered catalog for static navigation, section search and sitemap coverage.
export const DOCUMENTATION_GROUPS = [
  ['start', 'Start here'], ['contracts', 'Evidence & contracts'], ['standards', 'BOM standards'],
  ['interfaces', 'CLI & integrations'], ['workflows', 'Practical guides'], ['validation', 'Validation & versions'],
];
const page = (path, title, group, description, keywords = '') => ({ path: `/guides/${path}`, title, group, description, keywords });
export const DOCUMENTATION_PAGES = [
  page('', 'Documentation', 'start', 'Choose a reading path, inspect evidence, or look up a contract.', '문서 가이드 시작 독스'),
  page('reference/formats/', 'Formats & extraction', 'start', 'What each artifact exposes, package closure and explicit extraction limits.', '형식 지원 추출 모델 파일 metadata 메타데이터'),
  page('evidence-ir/', 'Evidence IR overview', 'contracts', 'The common evidence family, representations and source boundaries.', '에비던스 구조 아키텍처'),
  page('reference/model-ir/', 'Model IR contract', 'contracts', 'Identity, evidence classes, graph, storage and completeness.', '모델 그래프 텐서 근거'),
  page('reference/calculations/', 'Calculations & unknowns', 'contracts', 'Exact counts, MACs, logical bytes, quantization and unavailable values.', '계산 연산량 정확도 양자화 메모리'),
  page('numerical-evidence/', 'Weights & activations', 'contracts', 'Optional numerical evidence, distributions, comparisons and execution captures.', '가중치 활성화 수치 통계'),
  page('reference/provenance/', 'Provenance & identity', 'contracts', 'Declarations, hash-bound files, lineage and external evidence.', '출처 계보 학습 데이터'),
  page('reference/exports/', 'Export contracts', 'standards', 'CycloneDX 1.7, SPDX 2.3 and SPDX 3.0.1 output scope and limitations.', 'BOM 내보내기 표준'),
  page('reference/aibom-authoring/', 'AI BOM authoring skill', 'standards', 'Combine artifact observations and publisher sources, validate the BOM and prepare a manifest for signing.', 'AI BOM skill authoring source profile signing manifest 스킬 출처 서명'),
  page('reference/bom-integration/', 'BOM tool integration', 'standards', 'Merge model evidence into a product BOM, download files through MCP and connect to Dependency-Track.', 'BOM 병합 통합 다운로드 MCP Dependency-Track Syft'),
  page('reference/bom-input/', 'BOM declaration input', 'standards', 'Import native publisher, supplier, dataset and license declarations with artifact identity and source preservation.', 'import input BOM 선언 입력'),
  page('evidence-ir/standards/', 'Standard field support', 'standards', 'Select a standard version and inspect every cataloged field, output path and executed example.', '명세 항목 필드 지원 체크 버전'),
  page('evidence-ir/compatibility/', 'IR compatibility explorer', 'standards', 'Versioned input schemas, common IR and output mappings.', '호환성 카탈로그 매핑'),
  page('cli/', 'CLI Handbook', 'interfaces', 'Eleven chapters from installation and audit to batch, CI and local MCP.', '명령 설치 사용법'),
  page('cli/reference/', 'CLI command reference', 'interfaces', 'Command and option help generated from the executable.', '옵션 명령어 API'),
  page('reference/sdk/', 'SDK & agent interfaces', 'interfaces', 'Node, Python and local/remote AI connections with explicit execution boundaries.', '개발 통합 MCP 에이전트'),
  page('inspect-onnx-quantization/', 'Inspect ONNX quantization', 'workflows', 'Read serialized quantization contracts without executing the model.', 'ONNX 양자화'),
  page('inspect-gguf-tensor-encodings/', 'Read GGUF encodings', 'workflows', 'Inspect mixed tensor encodings and serialized storage.', 'GGUF 정밀도 저장'),
  page('compare-model-artifacts/', 'Compare two artifacts', 'workflows', 'Review baseline/candidate differences with explicit comparison coverage.', '비교 변경 배포'),
  page('omop-metadata/', 'Connect OMOP metadata', 'workflows', 'Connect data, cohorts and model lineage without inferring clinical validity.', '의료 출처 데이터'),
  page('jetson-orin-optimization/', 'Jetson & external evaluations', 'workflows', 'Connect CUDA/Jetson candidates with external MLflow evaluation evidence.', '최적화 측정'),
  page('reference/conformance/', 'Validation & reproducibility', 'validation', 'Separate structural, semantic and evidence checks; retain reproducible identities.', '검증 오류 버그 재현'),
  page('reference/versions/', 'Versions & document scope', 'validation', 'Distinguish the web build, package, IR method, compatibility catalog and standard versions.', '버전 변경 이력'),
];
