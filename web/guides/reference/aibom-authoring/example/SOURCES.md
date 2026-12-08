# Synthetic AI BOM source profile

This is a test fixture, not an IBM, NVIDIA, Hugging Face or clinical model release.

- Organization: Fixture supplier
- Artifact: observable.onnx
- Artifact SHA-256: 8ce06154387986eca0983e7d9fa69501b7cc5b8bfa72c4ee33e33038a2994140
- Standard: CycloneDX 1.7
- Declaration source: urn:deepbom:example:aibom-authoring:sources
- Publisher declaration: declaration.json
- Product inventory: software.cdx.json
- Relationship: inventory; no product-to-model runtime dependency asserted

The synthetic publisher declares the model task as classification and references
a fixture dataset. These claims only exercise native field input and preservation.
Training provenance, measured quality, safety and license conclusions are not
established by this demonstration. No signature is produced.

## Fixture supplier

Name: Fixture supplier. URL: https://example.invalid.

## Fixture dataset

The declared data component has bom-ref fixture-data, name Declared dataset,
and dataset entry named Fixture data at https://example.invalid/data.

## Fixture limitation

Technical limitation: Fixture declaration only.

## Fixture dependency declaration

This synthetic publisher explicitly declares a model-to-fixture-data dependency.
It is a test relationship, not a dependency inferred from training provenance.
The separate software product includes the model as inventory only.

```deepbom-bom-input
{
  "schema": "deepbom.bom_input.v1",
  "standard": "cyclonedx-1.7",
  "artifact_sha256": "8ce06154387986eca0983e7d9fa69501b7cc5b8bfa72c4ee33e33038a2994140",
  "artifact_set_sha256": "846c0e4fa85bfe642c5e5ee04dd2495eb7dc83afa19ee514bf9b15a9c454977d",
  "source": {
    "name": "Synthetic fixture publisher declaration",
    "uri": "urn:deepbom:example:aibom-authoring:sources"
  },
  "subject": {
    "supplier": {
      "name": "Fixture supplier",
      "url": [
        "https://example.invalid"
      ]
    },
    "modelCard": {
      "modelParameters": {
        "task": "classification",
        "datasets": [
          {
            "ref": "fixture-data"
          }
        ]
      },
      "considerations": {
        "technicalLimitations": [
          "Fixture declaration only"
        ]
      }
    }
  },
  "document": {
    "components": [
      {
        "type": "data",
        "bom-ref": "fixture-data",
        "name": "Declared dataset",
        "data": [
          {
            "type": "dataset",
            "name": "Fixture data",
            "contents": {
              "url": "https://example.invalid/data"
            }
          }
        ]
      }
    ],
    "dependencies": [
      {
        "ref": "urn:deepbom:subject",
        "dependsOn": [
          "fixture-data"
        ]
      }
    ]
  },
  "authoring": {
    "claim_sources": [
      {
        "input_pointer": "/subject/supplier",
        "source": "SOURCES.md#source-profile",
        "revision_or_sha256": "b87c8e4d662c8465ebc1c8863d7bb252c4a2e46f6e0fe80c56e00f78b75c905d",
        "locator": "Fixture supplier",
        "claim": "Fixture supplier is the synthetic publisher; its declared URL is https://example.invalid",
        "status": "DECLARED_UNVERIFIED"
      },
      {
        "input_pointer": "/subject/modelCard/modelParameters/task",
        "source": "SOURCES.md#source-profile",
        "revision_or_sha256": "b87c8e4d662c8465ebc1c8863d7bb252c4a2e46f6e0fe80c56e00f78b75c905d",
        "locator": "Synthetic publisher declaration",
        "claim": "classification",
        "status": "DECLARED_UNVERIFIED"
      },
      {
        "input_pointer": "/subject/modelCard/modelParameters/datasets",
        "source": "SOURCES.md#source-profile",
        "revision_or_sha256": "b87c8e4d662c8465ebc1c8863d7bb252c4a2e46f6e0fe80c56e00f78b75c905d",
        "locator": "Synthetic publisher declaration",
        "claim": "Fixture dataset reference; not independently established training provenance",
        "status": "DECLARED_UNVERIFIED"
      },
      {
        "input_pointer": "/subject/modelCard/considerations/technicalLimitations",
        "source": "SOURCES.md#source-profile",
        "revision_or_sha256": "b87c8e4d662c8465ebc1c8863d7bb252c4a2e46f6e0fe80c56e00f78b75c905d",
        "locator": "Fixture limitation",
        "claim": "Fixture declaration only",
        "status": "DECLARED_UNVERIFIED"
      },
      {
        "input_pointer": "/document/components",
        "source": "SOURCES.md#source-profile",
        "revision_or_sha256": "b87c8e4d662c8465ebc1c8863d7bb252c4a2e46f6e0fe80c56e00f78b75c905d",
        "locator": "Fixture dataset",
        "claim": "Declared dataset, bom-ref fixture-data, with Fixture data at https://example.invalid/data",
        "status": "DECLARED_UNVERIFIED"
      },
      {
        "input_pointer": "/document/dependencies",
        "source": "SOURCES.md#source-profile",
        "revision_or_sha256": "b87c8e4d662c8465ebc1c8863d7bb252c4a2e46f6e0fe80c56e00f78b75c905d",
        "locator": "Fixture dependency declaration",
        "claim": "Explicit synthetic model-to-fixture-data dependency; not inferred from a training dataset reference",
        "status": "DECLARED_UNVERIFIED"
      }
    ],
    "unresolved": [
      {
        "claim": "training provenance",
        "reason": "No real training records supplied"
      },
      {
        "claim": "measured model quality or safety",
        "reason": "The model is not executed"
      }
    ]
  }
}
```
