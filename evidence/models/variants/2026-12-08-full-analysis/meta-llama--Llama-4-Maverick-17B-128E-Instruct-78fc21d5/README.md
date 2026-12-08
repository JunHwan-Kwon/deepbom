# meta-llama/Llama-4-Maverick-17B-128E-Instruct: Standard and Extended BOMs

Revision: `73d14711bcc77c16df3470856949c3764056b617`. Inspection status: **structure_verified**.

Standard uses native fields. Extended adds all recorded analysis JSON in standards-permitted properties or annotations. Inspection scope is unchanged; unavailable inputs and unperformed checks remain explicit. Original weights are not embedded.

| Format | Standard | Extended (complete analysis included) |
| --- | --- | --- |
| cyclonedx-1.7 | [Download JSON](https://raw.githubusercontent.com/JunHwan-Kwon/deepbom/main/evidence/models/variants/2026-12-08-full-analysis/meta-llama--Llama-4-Maverick-17B-128E-Instruct-78fc21d5/cyclonedx-1.7.standard.json) | [Download JSON](https://raw.githubusercontent.com/JunHwan-Kwon/deepbom/main/evidence/models/variants/2026-12-08-full-analysis/meta-llama--Llama-4-Maverick-17B-128E-Instruct-78fc21d5/cyclonedx-1.7.extended.json) |
| spdx-2.3 | [Download JSON](https://raw.githubusercontent.com/JunHwan-Kwon/deepbom/main/evidence/models/variants/2026-12-08-full-analysis/meta-llama--Llama-4-Maverick-17B-128E-Instruct-78fc21d5/spdx-2.3.standard.json) | [Download JSON](https://raw.githubusercontent.com/JunHwan-Kwon/deepbom/main/evidence/models/variants/2026-12-08-full-analysis/meta-llama--Llama-4-Maverick-17B-128E-Instruct-78fc21d5/spdx-2.3.extended.json) |
| spdx-3.0.1 | [Download JSON](https://raw.githubusercontent.com/JunHwan-Kwon/deepbom/main/evidence/models/variants/2026-12-08-full-analysis/meta-llama--Llama-4-Maverick-17B-128E-Instruct-78fc21d5/spdx-3.0.1.standard.json) | [Download JSON](https://raw.githubusercontent.com/JunHwan-Kwon/deepbom/main/evidence/models/variants/2026-12-08-full-analysis/meta-llama--Llama-4-Maverick-17B-128E-Instruct-78fc21d5/spdx-3.0.1.extended.json) |

Extended contains complete per-artifact structure results, per-tensor records, payload scan results where performed, full configuration declarations, architecture/quantization contracts, independent checks and supplemental graph analysis. Missing or unsupported inspections are recorded, not fabricated.

[Block hashes and recovery provenance](analysis-index.json) · [Original receipt](https://raw.githubusercontent.com/JunHwan-Kwon/deepbom/main/evidence/models/boms/2026-12-08-meta-access/meta-llama--Llama-4-Maverick-17B-128E-Instruct-78fc21d5/evidence.json)

Recover every block without DEEPBOM or network access:

```sh
python3 scripts/extract-extended-bom.py evidence/models/variants/2026-12-08-full-analysis/meta-llama--Llama-4-Maverick-17B-128E-Instruct-78fc21d5/cyclonedx-1.7.extended.json --output extracted-analysis
```

SPDX 3.0.1 retains Core, Software and SimpleLicensing. An AI profile is not claimed without its required declarations. See [format documentation](../../../../../docs/BOM_VARIANTS.md).
