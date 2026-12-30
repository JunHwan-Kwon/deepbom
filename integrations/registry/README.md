# Attach evidence beside an existing model registry

First validate the original record locally with `deepbom review receipt.json --output review.json`. Review its coverage, policy and unassessed fields. These helpers do not infer training history or approve deployment.

Install only the client for your registry (`mlflow`, `wandb` or `huggingface_hub`). The helper uses that client's existing authenticated configuration; credentials must never be included in the receipt. No optional registry library becomes a core DEEPBOM dependency.

```sh
python integrations/registry/attach-receipt.py receipt.json --provider mlflow --target RUN_ID
# Inspect the exact file digest and destination, then explicitly attach:
python integrations/registry/attach-receipt.py receipt.json --provider mlflow --target RUN_ID --commit
```

For W&B use `--provider wandb --target ENTITY/PROJECT/RUN_ID`. For Hugging Face use `--provider huggingface --target OWNER/REPOSITORY`. HF attachment creates a new repository revision, not a mutation of the old model revision. Preserve the old immutable revision in the receipt. The file SHA-256 is the byte digest of the uploaded JSON, distinct from the canonical receipt digest.

Only evidence JSON is uploaded. It may still disclose model names, structures and hashes: review it before attaching. The caller is responsible for repository permissions, retention and removal. A public library submission is a separate explicit action at https://deepbom.org/request/.
