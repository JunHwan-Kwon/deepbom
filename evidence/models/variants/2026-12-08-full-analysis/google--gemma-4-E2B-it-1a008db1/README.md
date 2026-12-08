# google/gemma-4-E2B-it: Standard and Extended BOMs

Revision: `4adf15748de9e1a0097b6274cee9c15836c41c37`. Inspection status: **structure_verified**.

Standard uses native fields. Extended adds all recorded analysis JSON in standards-permitted properties or annotations. Inspection scope is unchanged; unavailable inputs and unperformed checks remain explicit. Original weights are not embedded.

| Format | Standard | Extended (complete analysis included) |
| --- | --- | --- |
| cyclonedx-1.7 | [Download JSON](https://raw.githubusercontent.com/JunHwan-Kwon/deepbom/main/evidence/models/variants/2026-12-08-full-analysis/google--gemma-4-E2B-it-1a008db1/cyclonedx-1.7.standard.json) | [Download JSON](https://raw.githubusercontent.com/JunHwan-Kwon/deepbom/main/evidence/models/variants/2026-12-08-full-analysis/google--gemma-4-E2B-it-1a008db1/cyclonedx-1.7.extended.json) |
| spdx-2.3 | [Download JSON](https://raw.githubusercontent.com/JunHwan-Kwon/deepbom/main/evidence/models/variants/2026-12-08-full-analysis/google--gemma-4-E2B-it-1a008db1/spdx-2.3.standard.json) | [Download JSON](https://raw.githubusercontent.com/JunHwan-Kwon/deepbom/main/evidence/models/variants/2026-12-08-full-analysis/google--gemma-4-E2B-it-1a008db1/spdx-2.3.extended.json) |
| spdx-3.0.1 | [Download JSON](https://raw.githubusercontent.com/JunHwan-Kwon/deepbom/main/evidence/models/variants/2026-12-08-full-analysis/google--gemma-4-E2B-it-1a008db1/spdx-3.0.1.standard.json) | [Download JSON](https://raw.githubusercontent.com/JunHwan-Kwon/deepbom/main/evidence/models/variants/2026-12-08-full-analysis/google--gemma-4-E2B-it-1a008db1/spdx-3.0.1.extended.json) |

Extended contains complete per-artifact structure results, per-tensor records, payload scan results where performed, full configuration declarations, architecture/quantization contracts, independent checks and supplemental graph analysis. Missing or unsupported inspections are recorded, not fabricated.

[Block hashes and recovery provenance](analysis-index.json) · [Original receipt](https://raw.githubusercontent.com/JunHwan-Kwon/deepbom/main/evidence/models/boms/2026-12-08-meta-access/google--gemma-4-E2B-it-1a008db1/evidence.json)

Recover every block without DEEPBOM or network access:

```sh
python3 scripts/extract-extended-bom.py evidence/models/variants/2026-12-08-full-analysis/google--gemma-4-E2B-it-1a008db1/cyclonedx-1.7.extended.json --output extracted-analysis
```

SPDX 3.0.1 retains Core, Software and SimpleLicensing. An AI profile is not claimed without its required declarations. See [format documentation](../../../../../docs/BOM_VARIANTS.md).
