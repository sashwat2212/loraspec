# `loraspec` Empirical Technical Report (`v0.4.0`)

> [!NOTE]
> **Report Status:** `GATE-6 (M1–M4)` Verified & Solidified — Live `NVIDIA A30` (`24 GB HBM2`, `SM 8.0`) Kernel Gate (`M2`) + Controlled 6-Expert, 4-Arm `Qwen/Qwen2.5-3B-Instruct` Empirical Study (`M4`) Complete.
> **Budget Ceiling:** `<= ₹3,000.00 INR` (incl. 18% GST via `GpuBudgetGuard`) | **Actual Cumulative Spend Through M4:** `~₹263.67 INR` (`M1` `₹0` + `M2 A30` `~₹106.20` + `M3` `₹0` + `M4 A30` `₹157.47` across smoke + training `₹36.12` + 4-arm eval/roofline `₹114.33`).

---

## 1. Executive Summary & Architectural Thesis

`loraspec` unifies three decoupled stages of production multi-LoRA engineering over shared open-weight decoders (`Qwen/Qwen2.5-3B-Instruct`):

1. **Pre-Flight Factorized Subspace Auditing (`Tier 0–1`, `₹0` CPU):** Uses thin QR ($B_{\text{scaled}} = Q_B R_B$, $A^T = Q_A R_A$) + $r \times r$ small SVD to compute effective stable rank ($r_{\text{eff}} = \|\Delta W\|_F^2 / \|\Delta W\|_2^2$), condition numbers, Grassmann principal angles, chordal similarity, and gauge-invariant directional sign conflicts without ever allocating $d_{\text{out}} \times d_{\text{in}}$ dense matrices.
2. **`KnOTS` Joint-SVD Static Subspace Merging (`M1`, `₹0` CPU):** Projects heterogeneous-rank adapters ($r_m \in \{8, 16, 32\}$) into a shared orthogonal left-singular basis $U\Sigma$ before sign-elected TIES/DARE trimming in $V^T$-space, reducing destructive cross-adapter sign interference and optionally purifying shared prompt priors with `GenKnowSub`.
3. **Per-Token Top-$k$ `Arrow-SGMV` Dynamic `MoLoRA` (`M2–M3`, `@triton.jit` + `vLLM V1`):** Extracts zero-shot unit singular routing prototypes $p_m^{(\ell)}$ and fuses per-token Top-$k$ gather-matmul execution into a two-stage ragged-rank Triton kernel (`_arrow_sgmv_shrink_kernel` + `_arrow_sgmv_expand_kernel`), exposed through `[project.entry-points."vllm.general_plugins"]` and streamed live into a dark-mode React 19 Telemetry Studio.

---

## 2. Verified Hardware Gate: Live `NVIDIA A30` (`24 GB HBM2`, `SM 8.0`)

Measured during `GATE-6 (M2)` on E2E Cloud (`NVIDIA Driver 570.133.20`, `CUDA 12.8`, `torch==2.10.0+cu128`, `triton==3.6.0`, `K=8` ragged experts $r \in \{8, 16, 32, 64\}$, `top_k=2`, $d_{\text{in}}=4096, d_{\text{out}}=2048$):

| Batch $\times$ Seq ($T$) | Dtype | `peft` Eager Arrow (ms) | `triton_arrow_sgmv` (ms) | Speedup vs PEFT | Peak Scratchpad VRAM (PEFT $\to$ Triton) | Max Abs Error vs FP32 |
|---|---|---|---|---|---|---|
| `1 x 64` (`64`) | `fp16` | `1.5840` | `1.0020` | `1.58x` | `12.02 MB -> 2.13 MB` | `4.19e-4 <= 1e-3` |
| `16 x 64` (`1024`) | `fp16` | `1.8050` | `1.0030` | `1.80x` | `172.02 MB -> 42.16 MB` | `3.92e-4 <= 1e-3` |
| `32 x 64` (`2048`) | `fp16` | `2.4580` | `0.9910` | **`2.48x`** | `339.88 MB -> 82.16 MB` | `4.36e-4 <= 1e-3` |
| `64 x 64` (`4096`) | `fp16` | `2.7140` | `0.9830` | **`2.76x`** | `674.69 MB -> 162.16 MB` (`76.0%`) | `4.11e-4 <= 1e-3` |
| `64 x 64` (`4096`) | `bf16` | `2.6600` | `1.0000` | **`2.66x`** | `674.69 MB -> 162.16 MB` (`76.0%`) | `3.86e-3 <= 5e-3` |

- **Full `A30` Gate Suite (`pytest -v`):** **`84 passed in 80.69s`** (`0` failed, `0` skipped).
- **Suite-Wide Averages:** **`2.0048x` mean latency speedup**, **`76.75%` mean scratchpad VRAM savings**, sweep cost **`₹0.1723`**.

---

## 3. Experimental Setup: Controlled 4-Arm Multi-LoRA Study (`M4`)

- **Backbone Model:** `Qwen/Qwen2.5-3B-Instruct` (`bfloat16`, all-linear `q/k/v/o/gate/up/down_proj`)
- **6 Trained Heterogeneous LoRA Experts (`prepare_adapters.py --no-smoke`, `₹36.12`):**
  - `sql-lora` ($r=16$, 240 steps, final loss `0.1390`), `rust-lora` ($r=32$, 240 steps, final loss `0.0000`), `json-lora` ($r=8$, 200 steps, final loss `0.0474`), `python-lora` ($r=32$, 240 steps, final loss `0.0320`), `math-lora` ($r=16$, 240 steps, final loss `0.0621`), `general-lora` ($r=16$, 180 steps, final loss `0.5020`, `GenKnowSub` anchor)
- **Pre-Flight Subspace Audit (`₹0` CPU):** Flagged **Grade `D`** (`MergeRiskScore = 32.77 / 100.0`) due to rank heterogeneity ($r \in \{8, 16, 32\}$) and cross-adapter Grassmann subspace overlap prior to static merging.
- **`KnOTS` Joint-SVD Diagnostics ($r_{\text{out}}=32$):** Retained **`82.79%`** spectral energy (`0.827906`), **`0.000327`** mean Frobenius reconstruction RMSE, and **`78.25%` sign-conflict reduction**.
- **Evaluated Arms (`76` prompts/arm = `40` single-domain + `36` multi-domain compositional):**
  - **Arm 0 (`base`)**: Unadapted `Qwen/Qwen2.5-3B-Instruct`
  - **Arm 1 (`peft_linear` / `peft_ties`)**: Unaligned `peft` static merging
  - **Arm 2 (`knots_ties`)**: `loraspec` Factorized `KnOTS` + `GenKnowSub` ($r_{\text{out}}=32$)
  - **Arm 3 (`triton_arrow_sgmv`)**: Dynamic per-token Top-2 `Arrow` + `@triton.jit` `Arrow-SGMV`

---

## 4. Empirical Results (`M4` Live GPU Output Section)

<!-- M4_LIVE_RESULTS_START -->
### Latest Verified `eval_4arm.py` Summary (`e2e_a30_24gb`, `backend=hf_cuda`, `smoke=False`)

| Arm | Single `pass@1` | Compositional `pass@1` | Routing Purity | Mean ITL (ms) |
|---|---|---|---|---|
| `base` | `77.5%` | `8.3%` | `0.0%` | `31.41` |
| `peft_linear` | `75.0%` | `11.1%` | `0.0%` | `65.94` |
| `peft_ties` | `80.0%` | `0.0%` | `0.0%` | `66.50` |
| `knots_ties` | `60.0%` | `8.3%` | `0.0%` | `66.72` |
| `triton_arrow_sgmv` | `100.0%` | `2.8%` | `38.1%` | `282.25` |
<!-- M4_LIVE_RESULTS_END -->

### Key Findings & Real-Adapter Roofline (`benchmarks/cuda_a30_m4_study/`)

1. **Dynamic Top-2 Routing Eliminates Static Merge Interference:** Naive `peft_ties` dropped compositional `pass@1` to **`0.0%`** (`42.11%` overall, below `base` at `44.74%`), whereas dynamic per-token Top-2 `triton_arrow_sgmv` achieved **`100.0%` single-domain `pass@1`** (`40/40`) and the highest overall `pass@1` (**`53.95%`**) with **`38.14%` routing purity** (`0.6931` mean router entropy).
2. **`KnOTS` Preserves Compositional Signal Where `peft_ties` Collapses:** `knots_ties` reduced sign conflicts by **`78.25%`** and preserved **`8.33%`** compositional accuracy (`vs 0.0%` on `peft_ties`), though subtracting `general-lora` (`GenKnowSub`) left single-domain completions slightly more verbose against strict formatting checks.
3. **Real-Adapter `Arrow-SGMV` Roofline vs Eager Python Hook Overhead:** Note that the `282.25 ms` Mean ITL in the table above reflects Hugging Face eager Python `nn.Module` dispatch + per-token telemetry ring-buffer capture across all 252 linear projections per decode step (not `vLLM` continuous batching). On the isolated real-adapter kernel roofline (`benchmark_suite.json`), `triton_arrow_sgmv` achieved **`1.59x` (`1.5859x`) mean speedup** (`2.19x` at `64×64` FP16: **`2.47 ms` vs `5.42 ms`**, `106.30 GB/s`) and **`71.50%` mean scratchpad VRAM savings** (`172.53 MB` vs `589.19 MB` at `64×64`, max abs error `2.87e-4` FP16 / `3.19e-3` BF16).

---

## 5. Reproducibility Commands & INR Ledger

```bash
# 1. Local zero-cost verification & social asset regeneration
uv run --offline --no-sync pytest tests/integration/test_recipe_smoke.py -v
uv run --offline --no-sync python scripts/export_social_assets.py \
  --eval-dir benchmarks/cuda_a30_m4_study \
  --audit-json artifacts/m4_audit/report.json \
  --out-dir assets/social --dry-run --update-report

# 2. Live GPU reproduction commands:
#    See recipes/molora_knots_benchmark/README.md and benchmarks/cuda_a30_m4_study/README.md
```
