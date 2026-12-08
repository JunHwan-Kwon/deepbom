# Approved-access follow-up: five additional models inspected

Selection observed: **2026-12-08**. Inspection records through **2026-12-08T03:53:38.615Z**. Analyzer versions: **2.6.3, 2.6.4**.

[All recorded snapshots](../../README.md) · [Pinned source commit](https://github.com/JunHwan-Kwon/deepbom/commit/e4ce4c1765d954f96b7a219b21aa1ff4130c8f11)

This snapshot covers **79 repositories from 19 publishers**. It records 22 whole-file checks, 50 structure-only checks, 2 selected-artifact checks, 1 input limits and 4 access restrictions.

**1,073 tensor files / 1,949,557 serialized tensors**. Supplemental CLI artifacts: 9. Independent payload checks: 23. These counts describe files and stored tensors, not verified active or trainable parameters.

## Scope and limits

- Structure checks cover tensor headers, shape/dtype cardinality, byte offsets and shard-index bindings. SafeTensors calculations are compared with a separate integer implementation.
- Whole-file checks additionally verify file SHA-256 and scan payload values; the independent numerical checks cover the recorded complete SafeTensors files.
- Structure-only results do not validate full payload hashes or weight values. Unknown architecture projections, failed inputs and access restrictions remain visible.
- No model execution, accuracy, latency, training provenance, safety, clinical validity or publisher endorsement is established. Model weights and credentials are not included.

## Downloads

[Summary JSON](summary.json) · [Complete receipts](evidence.json.gz) · [Pinned inputs](manifest.json.gz) · [Example BOMs](bom-examples.zip) · [SHA-256 checksums](checksums.json) · [Snapshot metadata](run.json)

The ZIP contains separate artifact BOM examples for CycloneDX 1.7, SPDX 2.3 and SPDX 3.0.1. Schema validation is separate from field completeness and provenance verification. Each receipt retains its actual analyzer source hashes.

## Changes from the previous snapshot

[Previous snapshot](../2026-12-08-initial/README.md). 5 model entries changed; unchanged models are carried forward, not counted as new inspections.

| Model | Previous scope | Current scope |
| --- | --- | --- |
| google/medgemma-2-E4B-it | Access restricted | Structure only |
| google/medgemma-2-26B-A4B-it | Access restricted | Structure only |
| black-forest-labs/flux-3-image-klein | Access restricted | Structure only |
| stabilityai/stable-diffusion-3.5-medium | Access restricted | Structure only |
| CohereLabs/tiny-aya-global | Access restricted | Structure only |

## Model results

| Official model and pinned revision | Check scope | Tensor files | Serialized tensors | Architecture projection | Limits |
| --- | --- | ---: | ---: | --- | --- |
| [allenai/DR-Tulu2-4B](https://huggingface.co/allenai/DR-Tulu2-4B/tree/bde87918a2252548660c1ed7cdb46bc87fc341d9) | Structure only | 2 | 723 | not_assessed_unregistered_architecture | See scope above |
| [allenai/Molmo3-8B](https://huggingface.co/allenai/Molmo3-8B/tree/b00d957bc9516a4483c7ee83d63718c25a53c108) | Structure only | 8 | 733 | not_assessed_unregistered_architecture | See scope above |
| [allenai/OLMo-2-0425-1B](https://huggingface.co/allenai/OLMo-2-0425-1B/tree/a1847dff35000b4271fa70afc5db10fd29fedbdf) | Structure only | 2 | 179 | assessed | See scope above |
| [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3/tree/5617a9f61b028005a4858fdac845db406aefb181) | Input limit | 0 | — | Not assessed | onnx/model.onnx: input_limit. deepbom: ONNX external data file model.onnx_data exceeds 536870912 bytes. |
| [BAAI/bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3/tree/953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e) | Structure only | 1 | 393 | not_assessed_unregistered_architecture | See scope above |
| [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5/tree/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a) | Whole file + payload | 1 | 200 | not_assessed_unregistered_architecture | See scope above |
| [black-forest-labs/flux-3-image-klein](https://huggingface.co/black-forest-labs/flux-3-image-klein/tree/3b767ff9b5261d71645e2ec49d87d298d955238d) | Structure only | 9 | 3,479 | not_assessed_no_single_config_bound_model | See scope above |
| [black-forest-labs/FLUX.2-klein-4b-fp8](https://huggingface.co/black-forest-labs/FLUX.2-klein-4b-fp8/tree/5b4408e59397a4a37ccb46afe426d8ed86379441) | Structure only | 1 | 309 | not_assessed_no_single_config_bound_model | See scope above |
| [CohereLabs/cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0/tree/48365bd792a8542f8a833ee468c261106a9dc80d) | Structure only | 2 | 2,259 | not_assessed_no_single_config_bound_model | See scope above |
| [CohereLabs/cohere-transcribe-2.0-nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano/tree/5c711e69110b7a9759876fe2e1ad4d831ab7bdc8) | Whole file + payload | 2 | 1,155 | not_assessed_no_single_config_bound_model | See scope above |
| [CohereLabs/tiny-aya-global](https://huggingface.co/CohereLabs/tiny-aya-global/tree/4694bd755a1e47bc65376ea9bc8d822d6911f4c1) | Structure only | 2 | 290 | assessed | See scope above |
| [deepseek-ai/DeepSeek-OCR](https://huggingface.co/deepseek-ai/DeepSeek-OCR/tree/9f30c71f441d010e5429c532364a86705536c53a) | Structure only | 1 | 2,710 | not_assessed_unregistered_architecture | See scope above |
| [deepseek-ai/DeepSeek-V4-Pro-0813](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro-0813/tree/72e1d3230f6c080a530b0a1d46f8eb4602340597) | Structure only | 66 | 149,782 | not_assessed_unregistered_architecture | See scope above |
| [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/08c8657f02291e11b6f6b63e0e16014f8e748518) | Structure only | 48 | 96,085 | not_assessed_unregistered_architecture | See scope above |
| [google/embeddinggemma-2](https://huggingface.co/google/embeddinggemma-2/tree/f9972ac22e696a105c482202646979e33e4b5a1e) | Whole file + payload | 1 | 1,376 | not_assessed_unregistered_architecture | See scope above |
| [google/gemma-4-12B-it](https://huggingface.co/google/gemma-4-12B-it/tree/43c9d014b231474fa7212dbb48a762566c2b255d) | Structure only | 1 | 677 | not_assessed_unregistered_architecture | See scope above |
| [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it/tree/4d7ae4984b7db7de8f8457170b3f1a419ee76d52) | Structure only | 2 | 1,013 | not_assessed_unregistered_architecture | See scope above |
| [google/gemma-4-31B-it](https://huggingface.co/google/gemma-4-31B-it/tree/842da3794eaa0b77d5f08bae87a17459d91ff475) | Structure only | 2 | 1,188 | not_assessed_unregistered_architecture | See scope above |
| [google/gemma-4-E2B-it](https://huggingface.co/google/gemma-4-E2B-it/tree/4adf15748de9e1a0097b6274cee9c15836c41c37) | Structure only | 1 | 2,011 | not_assessed_unregistered_architecture | See scope above |
| [google/gemma-4-E4B-it](https://huggingface.co/google/gemma-4-E4B-it/tree/4ecc2ba63bcac23ba4a767fc87025b1450f84c9c) | Structure only | 1 | 2,130 | not_assessed_unregistered_architecture | See scope above |
| [google/gemma-4-E4B-it-qat-q4_0-gguf](https://huggingface.co/google/gemma-4-E4B-it-qat-q4_0-gguf/tree/4b4a2c1d584be7264f87aac328a1bc739ce81b6c) | Structure only | 2 | 2,077 | not_assessed_no_single_config_bound_model | See scope above |
| [google/medgemma-2-26B-A4B-it](https://huggingface.co/google/medgemma-2-26B-A4B-it/tree/7b3cfd24a9016d61812993108993b225c840f38e) | Structure only | 2 | 1,013 | not_assessed_unregistered_architecture | See scope above |
| [google/medgemma-2-E4B-it](https://huggingface.co/google/medgemma-2-E4B-it/tree/394ee9f08c07a240872abc64a7b63e0bb8cbc13b) | Structure only | 1 | 2,130 | not_assessed_unregistered_architecture | See scope above |
| [google/timesfm-3.0-pytorch](https://huggingface.co/google/timesfm-3.0-pytorch/tree/297aa8f81ab7e152fa70c00de64e2da596d50572) | Whole file + payload | 1 | 445 | not_assessed_unregistered_architecture | See scope above |
| [HuggingFaceTB/nanowhale-100m-base](https://huggingface.co/HuggingFaceTB/nanowhale-100m-base/tree/8ea74cc04bebfe7feeec74b29018884eec0265d3) | Whole file + payload | 1 | 270 | not_assessed_unregistered_architecture | See scope above |
| [HuggingFaceTB/SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac) | Whole file + payload | 1 | 272 | assessed | onnx/model_int8.onnx: input_limit. deepbom: ONNX decoded initializer elements exceed safety limit 100000000. |
| [HuggingFaceTB/SmolLM3-3B](https://huggingface.co/HuggingFaceTB/SmolLM3-3B/tree/a07cc9a04f16550a088caea529712d1d335b0ac1) | Structure only | 2 | 326 | assessed | See scope above |
| [HuggingFaceTB/SmolVLM2-500M-Video-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct/tree/4cde9d208e19519c36917aa170fffc7e381aa0ad) | Whole file + payload | 1 | 489 | not_assessed_unregistered_architecture | See scope above |
| [meta-llama/Llama-3.2-1B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct/tree/9213176726f574b556790deb65791e0c5aa438b6) | Access restricted | 0 | — | Not assessed | Hugging Face access restricted: HTTP 403 |
| [meta-llama/Llama-4-Maverick-17B-128E-Instruct](https://huggingface.co/meta-llama/Llama-4-Maverick-17B-128E-Instruct/tree/73d14711bcc77c16df3470856949c3764056b617) | Access restricted | 0 | — | Not assessed | Hugging Face access restricted: HTTP 403 |
| [meta-llama/Llama-4-Scout-17B-16E-Instruct](https://huggingface.co/meta-llama/Llama-4-Scout-17B-16E-Instruct/tree/92f3b1597a195b523d8d9e5700e57e4fbb8f20d3) | Access restricted | 0 | — | Not assessed | Hugging Face access restricted: HTTP 403 |
| [meta-llama/Llama-Prompt-Guard-2-22M](https://huggingface.co/meta-llama/Llama-Prompt-Guard-2-22M/tree/11614a155199674a0a95e6602d6ab0417b790ed0) | Access restricted | 0 | — | Not assessed | Hugging Face access restricted: HTTP 403 |
| [microsoft/Phi-4-mini-instruct](https://huggingface.co/microsoft/Phi-4-mini-instruct/tree/cfbefacb99257ffa30c83adab238a50856ac3083) | Structure only | 2 | 194 | assessed | See scope above |
| [microsoft/Phi-4-reasoning-vision-15B](https://huggingface.co/microsoft/Phi-4-reasoning-vision-15B/tree/c3e4fac79ddace21976ced56fbf1564b8bd8c89f) | Structure only | 7 | 695 | not_assessed_unregistered_architecture | See scope above |
| [microsoft/Sico-GUI-0.8B](https://huggingface.co/microsoft/Sico-GUI-0.8B/tree/47fd0a531fb595765c3aac35f39eda6fa68201db) | Whole file + payload | 1 | 473 | not_assessed_unregistered_architecture | See scope above |
| [microsoft/Sico-GUI-2B](https://huggingface.co/microsoft/Sico-GUI-2B/tree/6eb7330c22c38265627c6021bb6ce4d84358edee) | Structure only | 1 | 617 | not_assessed_unregistered_architecture | See scope above |
| [MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3/tree/12253298adb81e36757eabebb81d2ba1c0cc70cc) | Structure only | 104 | 10,604 | not_assessed_no_single_config_bound_model | See scope above |
| [MiniMaxAI/MiniMax-H3-Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/tree/8ced60068623def5b74b4d10558117cb61d6482d) | Structure only | 41 | 3,162 | not_assessed_no_single_config_bound_model | See scope above |
| [MiniMaxAI/MiniMax-M3.1-Flash](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/tree/ce7f4df87d2e05262f5775f373dac4772f134041) | Structure only | 48 | 89,632 | not_assessed_unregistered_architecture | See scope above |
| [mistralai/Mistral-Large-4-1T-A52B](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/tree/6c0166e17ab8a3d504ff1553804abec9fb0993dc) | Structure only | 54 | 56,563 | not_assessed_unregistered_architecture | See scope above |
| [mistralai/Mistral-Large-4-1T-A52B-NVFP4](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B-NVFP4/tree/b8897f6fc5e86fadd6ebd0bddf08fe99591790db) | Structure only | 32 | 111,091 | not_assessed_no_single_config_bound_model | See scope above |
| [mistralai/Mistral-Multimodal-Embed-1B](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B/tree/bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff) | Structure only | 1 | 418 | not_assessed_unregistered_architecture | See scope above |
| [mistralai/Timestral-123M](https://huggingface.co/mistralai/Timestral-123M/tree/5a147287addda85f6acd8da3fb8858fe9af7e8f7) | Whole file + payload | 1 | 171 | not_assessed_unregistered_architecture | See scope above |
| [mistralai/Timestral-5M](https://huggingface.co/mistralai/Timestral-5M/tree/bdd20cfc15a3fea0e4cb5ccef37f8d3ca7aa335f) | Whole file + payload | 1 | 75 | not_assessed_unregistered_architecture | See scope above |
| [mistralai/Voxtral-Mini-4B-Realtime-2602](https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602/tree/2769294da9567371363522aac9bbcfdd19447add) | Structure only | 2 | 1,422 | not_assessed_no_single_config_bound_model | See scope above |
| [moonshotai/Kimi-K3](https://huggingface.co/moonshotai/Kimi-K3/tree/0352df43ab9ad7b90c37b473adbcdda2d4a7a66b) | Structure only | 96 | 497,220 | not_assessed_unregistered_architecture | Index exceeds installed bundle limit |
| [moonshotai/Kimi-K3.1-Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/tree/80aff651e9b2d2f5b9f70f92a0a7a77054418e16) | Structure only | 96 | 497,340 | not_assessed_unregistered_architecture | Index exceeds installed bundle limit |
| [nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-2GB](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-2GB/tree/2d9e14bfc11f514814d65fd3c1f7126ded6cc524) | Structure only | 1 | 601 | not_assessed_no_single_config_bound_model | See scope above |
| [nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16/tree/a72c56a64fbff24246ca8ffb44e7e445c1d08631) | Structure only | 2 | 2,011 | not_assessed_unregistered_architecture | See scope above |
| [nvidia/NVIDIA-Nemotron-Parse-2.0](https://huggingface.co/nvidia/NVIDIA-Nemotron-Parse-2.0/tree/4e021c03edc92e715d5d788921a927d0cbb4b4d1) | Structure only | 1 | 666 | not_assessed_unregistered_architecture | See scope above |
| [nvidia/Qwen3.6-35B-A3B-NVFP4](https://huggingface.co/nvidia/Qwen3.6-35B-A3B-NVFP4/tree/1355db6a052410cfd62085d94b58866fd0f2c3c5) | Structure only | 3 | 124,468 | not_assessed_unregistered_architecture | See scope above |
| [openai/clip-vit-base-patch32](https://huggingface.co/openai/clip-vit-base-patch32/tree/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268) | Selected CLI artifacts | 0 | — | Not assessed | See scope above |
| [openai/gpt-oss-120b](https://huggingface.co/openai/gpt-oss-120b/tree/b5c939de8f754692c1647ca79fbf85e8c1e70f8a) | Structure only | 15 | 687 | not_assessed_unregistered_architecture | See scope above |
| [openai/gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b/tree/6cee5e81ee83917806bbde320786a8fb61efebee) | Structure only | 3 | 459 | not_assessed_unregistered_architecture | See scope above |
| [openai/privacy-filter](https://huggingface.co/openai/privacy-filter/tree/7ffa9a043d54d1be65afb281eddf0ffbe629385b) | Structure only | 2 | 247 | not_assessed_no_single_config_bound_model | See scope above |
| [openai/whisper-base](https://huggingface.co/openai/whisper-base/tree/e37978b90ca9030d5170a5c07aadb050351a65bb) | Whole file + payload | 1 | 245 | not_assessed_unregistered_architecture | See scope above |
| [openai/whisper-large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo/tree/41f01f3fe87f28c78e2fbf8b568835947dd65ed9) | Whole file + payload | 1 | 587 | not_assessed_unregistered_architecture | See scope above |
| [Qwen/Qwen-Image-2.1-Turbo](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo/tree/fc13ba1986fcb905854dc8de2f52eee395f49b5b) | Structure only | 4 | 1,285 | not_assessed_no_single_config_bound_model | See scope above |
| [Qwen/Qwen2.5-0.5B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) | Structure only | 9 | 2,619 | not_assessed_no_single_config_bound_model | See scope above |
| [Qwen/Qwen3-ASR-0.6B-hf](https://huggingface.co/Qwen/Qwen3-ASR-0.6B-hf/tree/7f1569a48a89f3e3f4dc3a5c9d28bddd903bc76c) | Whole file + payload | 1 | 611 | not_assessed_unregistered_architecture | See scope above |
| [Qwen/Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/tree/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3) | Whole file + payload | 1 | 310 | partial | See scope above |
| [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17) | Whole file + payload | 1 | 488 | not_assessed_unregistered_architecture | See scope above |
| [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B/tree/15852e8c16360a2fea060d615a32b45270f8a8fc) | Structure only | 1 | 632 | not_assessed_unregistered_architecture | See scope above |
| [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B/tree/37561816e66b5b9153b1b64c10968c18c1e6f4a0) | Structure only | 18 | 1,199 | not_assessed_unregistered_architecture | See scope above |
| [Qwen/Qwen3.8-27B-FP8](https://huggingface.co/Qwen/Qwen3.8-27B-FP8/tree/c3a462cc3d38cf351f3b26cbd763469eeb74ef81) | Structure only | 66 | 1,606 | not_assessed_unregistered_architecture | See scope above |
| [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/e45bb9529f2e6c3f4c2c91984926a3e1619f296d) | Structure only | 33 | 1,466 | not_assessed_unregistered_architecture | See scope above |
| [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/tree/aeea6b313e3ce2b4df043194bcb0aa3a5a25ec9c) | Structure only | 33 | 64,361 | not_assessed_unregistered_architecture | See scope above |
| [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) | Whole file + payload | 1 | 104 | not_assessed_unregistered_architecture | See scope above |
| [sentence-transformers/merged-mpnet-base](https://huggingface.co/sentence-transformers/merged-mpnet-base/tree/7079c9cd09b8f08c55610d1c20452cde52a4714f) | Whole file + payload | 1 | 199 | not_assessed_unregistered_architecture | See scope above |
| [sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2/tree/e8f8c211226b894fcb81acc59f3b34ba3efd5f42) | Whole file + payload | 1 | 200 | not_assessed_unregistered_architecture | See scope above |
| [stabilityai/stable-audio-3-optimized](https://huggingface.co/stabilityai/stable-audio-3-optimized/tree/30cb2644da54bfa63275d1bc7f1fa67fc718680f) | Selected CLI artifacts | 0 | — | Not assessed | See scope above |
| [stabilityai/stable-diffusion-3.5-medium](https://huggingface.co/stabilityai/stable-diffusion-3.5-medium/tree/b940f670f0eda2d07fbb75229e779da1ad11eb80) | Structure only | 15 | 5,081 | not_assessed_no_single_config_bound_model | See scope above |
| [timm/emo_1m.in1k](https://huggingface.co/timm/emo_1m.in1k/tree/6597a22764adf941dfaa44f81448f7019c1e0c13) | Whole file + payload | 1 | 217 | not_assessed_unregistered_architecture | See scope above |
| [timm/emo_6m.in1k](https://huggingface.co/timm/emo_6m.in1k/tree/793a867a2af7fc017c4f1a4f24f31aef05578baf) | Whole file + payload | 1 | 258 | not_assessed_unregistered_architecture | See scope above |
| [timm/resnet18.a1_in1k](https://huggingface.co/timm/resnet18.a1_in1k/tree/491b427b45c94c7fb0e78b5474cc919aff584bbf) | Whole file + payload | 1 | 122 | not_assessed_unregistered_architecture | See scope above |
| [timm/vit_small_patch14_dinov2.lvd142m](https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m/tree/4610ca143709d58a633b6397a74412c2c3842454) | Whole file + payload | 1 | 174 | not_assessed_unregistered_architecture | See scope above |
| [zai-org/GLM-5.3](https://huggingface.co/zai-org/GLM-5.3/tree/ba32f8c19c8738e2c57c71798c601d477a7bf844) | Structure only | 141 | 118,629 | not_assessed_unregistered_architecture | See scope above |
| [zai-org/GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash/tree/46a050bec13002ad29ee795c16e61cf4fa3c4a9c) | Structure only | 62 | 76,108 | not_assessed_unregistered_architecture | See scope above |
| [zai-org/GLM-OCR](https://huggingface.co/zai-org/GLM-OCR/tree/2e85a62840ccac27daa451df36c736c4636b8628) | Structure only | 1 | 526 | not_assessed_unregistered_architecture | See scope above |
