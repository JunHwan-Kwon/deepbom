# Intended use definition — organization template

Document ID / revision:
Owner / reviewer / approval record:
Process and decision supported:
Permitted artifact formats, maximum sizes and origins:
Approved DEEPBOM release, package digest, runtime and OS:
Selected procedures, policies and target rulepacks:
Expected outputs and downstream consumers:
Consequences of incorrect, incomplete or stale evidence:
Risk controls and independent review:
Acceptance cases and expected values (approved before execution):
Explicit exclusions (clinical accuracy, runtime performance, historical ancestry, etc.):
Revalidation triggers and change-control process:

## Starting statements by intended use

Select and adapt a statement; approval remains with the organization.

| Mode | Intended-use statement | Acceptance to define |
| --- | --- | --- |
| Engineering reference | Provide static model-file facts for a human engineering review. | Installation identity, supported fields, limitations and consequences of incorrect advice. |
| Controlled design evidence | Prepare identified, source-located model and change records for a controlled design file. | Representative field-oracle agreement, retained source records, review and retention controls. |
| Supplier intake | Record supplied model identities and declared supplier/license/revision for intake review. | Independently approved file identity, provenance conflicts, supplier qualification and human disposition. |
| Automated scope gate | Evaluate declared model-change scope and route block/pending/error results before release authorization. | Positive, negative, missing-evidence and wrong-identity cases; fail-closed integration; pinned installation. |

All modes exclude measured clinical accuracy, runtime safety, legal change/UDI decisions and automatic release approval. Reference use is not automatically low risk. Set validation effort from the process and consequences of failure, not device class alone.
