# `loraspec` Public Hugging Face Hub LoRA Ecosystem Audit Report

- **Generated UTC**: `2026-12-03T12:35:28.149041+00:00`
- **Auditor Version**: `loraspec 1.0.0` (NumPy `[spectral]` BLAS/LAPACK CPU path)
- **Total Public PEFT LoRAs Audited**: **31** (hf_community: 8, predibase_lora_land: 23)
- **Total GPU Spend**: **$0.00 / ₹0.00** (100% CPU thin-QR + small-SVD in `191.3s`)
- **Mean Fleet Rank Utilization ($r_{\text{eff}} / r$)**: **`20.9%`**

## 1. Ecosystem & Grade Distribution

| Ecosystem | Adapters | Grades | Mean $r_{\text{eff}}/r$ | `RULE-CONF-003` (Attn-Only) | `RULE-SPEC-002` (Rank Collapse) |
|---|---|---|---|---|---|
| `hf_community` | 8 | A:1, D:4, F:3 | `21.4%` | 4/8 (50.0%) | 2/8 (25.0%) |
| `predibase_lora_land` | 23 | D:23 | `20.7%` | 23/23 (100.0%) | 13/23 (56.5%) |

## 2. Rule Prevalence Across All Audited Public LoRAs

| Rule ID | Meaning | Unique Adapters Affected | % of Ecosystem |
|---|---|---|---|
| `RULE-CONF-003` | Attention-only LoRA (missing MLP `gate/up/down_proj` adaptation) | 27 / 31 | **87.1%** |
| `RULE-SPEC-002` | Severe rank collapse ($r_{\text{eff}}/r < 0.20$) | 15 / 31 | **48.4%** |
| `RULE-SPEC-001` | Dead / near-zero layer norm | 3 / 31 | **9.7%** |
| `RULE-SPEC-003` | Spectral norm spike / top-1 singular value dominance | 2 / 31 | **6.5%** |

- **Headline Ecosystem Findings**: `27/31` (`87.1%`) public LoRAs omit MLP projections (`RULE-CONF-003`), `15/31` (`48.4%`) exhibit severe rank collapse (`RULE-SPEC-002`), and `2/31` (`6.5%`) show singular-value spikes (`RULE-SPEC-003`). Grade totals: `A:1`, `D:27`, `F:3`.

## 3. Multi-Adapter Pairwise Grassmann Collision & `KnOTS` Alignment Cohort

- **Cohort**: `Predibase LoRA Land (Mistral-7B-v0.1 6-Task Fleet)` (`5` adapters sharing `mistralai/Mistral-7B-v0.1`)
- **Fleet Certification Grade**: **`Grade D`** (`MergeRiskScore = 33.69/100.0`)
- **Peak Pairwise Grassmann Chordal Similarity**: **`0.1008`** (`magicoder vs customer_support` on `base_model.model.model.layers.31.self_attn.v_proj`)
- **Pairwise `RULE-SPEC-004` Collisions Flagged**: **`0`** pairs
- **`KnOTS` Joint-SVD Alignment (`knots_ties`, $r_{\text{out}}=16$)**: Retained **`99.06%`** spectral energy, RMSE **`0.000549`**, sign-conflict change **`-76.33%`**
- **Offline HTML Certification Card**: `cards/predibase_lora_land_cohort.html`

## 4. Per-Adapter Pinned Audit Ledger (Sorted by Lowest Rank Utilization)

| Repo ID | Pinned SHA | Base Model | Rank ($r$) | Mean $r_{\text{eff}}$ | Util ($r_{\text{eff}}/r$) | Layers | Grade | Rules |
|---|---|---|---:|---:|---:|---:|---|---|
| `peft-internal-testing/tiny_T5ForSeq2SeqLM-lora` | `d8ad960e23` | `tiny-T5ForConditionalGeneration` | 8 | 0.00 | `0.0%` | 36 | **F** | `RULE-CONF-003`, `RULE-SPEC-001` |
| `peft-internal-testing/tiny-random-OPTForCausalLM-extended-vocab` | `66a878b5c0` | `tiny-random-OPTForCausalLM` | 8 | 0.00 | `0.0%` | 10 | **F** | `RULE-CONF-003`, `RULE-SPEC-001` |
| `ybelkada/opt-350m-lora` | `8b25389244` | `opt-350m` | 16 | 0.00 | `0.0%` | 48 | **F** | `RULE-CONF-003`, `RULE-SPEC-001` |
| `don0ox1/Qwen3-8B-Roleplay-CN-v7` | `a94fb64815` | `Qwen3-8B` | 16 | 1.51 | `9.5%` | 112 | **D** | `RULE-SPEC-002` |
| `predibase/jigsaw` | `acaf3705a7` | `Mistral-7B-v0.1` | 8 | 1.29 | `16.1%` | 64 | **D** | `RULE-CONF-003`, `RULE-SPEC-002` |
| `predibase/glue_sst2` | `19fb298486` | `Mistral-7B-v0.1` | 8 | 1.32 | `16.5%` | 64 | **D** | `RULE-CONF-003`, `RULE-SPEC-002` |
| `predibase/glue_qqp` | `4b86489e83` | `Mistral-7B-v0.1` | 8 | 1.33 | `16.6%` | 64 | **D** | `RULE-CONF-003`, `RULE-SPEC-002` |
| `predibase/glue_qnli` | `84adee8f71` | `Mistral-7B-v0.1` | 8 | 1.39 | `17.3%` | 64 | **D** | `RULE-CONF-003`, `RULE-SPEC-002` |
| `predibase/magicoder` | `58d0eedad9` | `Mistral-7B-v0.1` | 8 | 1.41 | `17.6%` | 64 | **D** | `RULE-CONF-003`, `RULE-SPEC-002` |
| `predibase/hellaswag` | `c284eacd1f` | `Mistral-7B-v0.1` | 8 | 1.45 | `18.1%` | 64 | **D** | `RULE-CONF-003`, `RULE-SPEC-002` |
| `predibase/glue_mnli` | `6b11be569c` | `Mistral-7B-v0.1` | 8 | 1.48 | `18.5%` | 64 | **D** | `RULE-CONF-003`, `RULE-SPEC-002` |
| `predibase/glue_mrpc` | `96901d9de7` | `Mistral-7B-v0.1` | 8 | 1.48 | `18.5%` | 64 | **D** | `RULE-CONF-003`, `RULE-SPEC-002` |
| `predibase/conllpp` | `b9d370f421` | `Mistral-7B-v0.1` | 8 | 1.54 | `19.2%` | 64 | **D** | `RULE-CONF-003`, `RULE-SPEC-002` |
| `predibase/glue_cola` | `2b38f0b606` | `Mistral-7B-v0.1` | 8 | 1.57 | `19.6%` | 64 | **D** | `RULE-CONF-003`, `RULE-SPEC-002` |
| `McGill-NLP/LLM2Vec-Mistral-7B-Instruct-v2-mntp-unsup-simcse` | `2c055a5d77` | `Mistral-7B-Instruct-v0.2` | 16 | 3.14 | `19.6%` | 224 | **D** | `RULE-SPEC-002` |
| `predibase/customer_support` | `9ced8fd8cf` | `Mistral-7B-v0.1` | 8 | 1.59 | `19.9%` | 64 | **D** | `RULE-CONF-003`, `RULE-SPEC-002` |
| `predibase/cnn` | `dec34c493c` | `Mistral-7B-v0.1` | 8 | 1.59 | `19.9%` | 64 | **D** | `RULE-CONF-003`, `RULE-SPEC-002` |
| `predibase/glue_stsb` | `44f8e617c9` | `Mistral-7B-v0.1` | 8 | 1.59 | `19.9%` | 64 | **D** | `RULE-CONF-003`, `RULE-SPEC-002` |
| `predibase/legal` | `081528546e` | `Mistral-7B-v0.1` | 8 | 1.61 | `20.2%` | 64 | **D** | `RULE-CONF-003` |
| `predibase/covid` | `018d9afc9c` | `Mistral-7B-v0.1` | 8 | 1.66 | `20.7%` | 64 | **D** | `RULE-CONF-003` |
| `predibase/e2e_nlg` | `757ae7637d` | `Mistral-7B-v0.1` | 8 | 1.75 | `21.8%` | 64 | **D** | `RULE-CONF-003` |
| `qylu4156/strongreject-15k-v1` | `4bd893d323` | `gemma-2b` | 8 | 1.75 | `21.9%` | 126 | **D** | `RULE-SPEC-003` |
| `predibase/viggo` | `3a45ff0a2b` | `Mistral-7B-v0.1` | 8 | 1.84 | `23.0%` | 64 | **D** | `RULE-CONF-003` |
| `predibase/wikisql` | `7b00681747` | `Mistral-7B-v0.1` | 8 | 1.86 | `23.3%` | 64 | **D** | `RULE-CONF-003` |
| `predibase/dbpedia` | `150202d7bc` | `Mistral-7B-v0.1` | 8 | 1.94 | `24.3%` | 64 | **D** | `RULE-CONF-003`, `RULE-SPEC-003` |
| `predibase/gsm8k` | `d54e59aa31` | `Mistral-7B-v0.1` | 8 | 1.98 | `24.7%` | 64 | **D** | `RULE-CONF-003` |
| `predibase/agnews_explained` | `8efbbefadd` | `Mistral-7B-v0.1` | 8 | 1.99 | `24.9%` | 64 | **D** | `RULE-CONF-003` |
| `predibase/tldr_content_gen` | `a469234cef` | `Mistral-7B-v0.1` | 8 | 2.13 | `26.7%` | 64 | **D** | `RULE-CONF-003` |
| `predibase/drop` | `233fe39f0e` | `Mistral-7B-v0.1` | 8 | 2.36 | `29.5%` | 64 | **D** | `RULE-CONF-003` |
| `llamafactory/tiny-random-Llama-3-lora` | `513b1e6c2e` | `tiny-random-Llama-3` | 8 | 2.92 | `36.5%` | 14 | **A** | — |
| `peft-internal-testing/gpt2-lora-random` | `70e66605fa` | `gpt2` | 8 | 6.72 | `84.0%` | 12 | **D** | `RULE-CONF-003` |

## 5. Methodology & Reproducibility

- Every adapter was downloaded strictly from public Hugging Face Hub repositories at pinned commit SHAs, parsed with `loraspec`'s zero-pickle binary `.safetensors` reader, and audited on CPU via factorized thin-QR + $r \times r$ SVD (`0` dense $d_{\text{out}} \times d_{\text{in}}$ materializations).
- Raw `.safetensors` weights are cached ephemerally in `/tmp` and never committed to Git; only JSON receipts, this Markdown report, and the offline HTML Certification Card are persisted under `results/public_lora_audit/`.
- Reproduce locally at `$0`: `uv run --extra spectral python scripts/run_public_lora_audit.py --out-dir results/public_lora_audit`
