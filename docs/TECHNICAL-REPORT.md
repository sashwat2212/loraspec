# `loraspec` Empirical Technical Report (`v0.4.0`)

> [!NOTE]
> **Report Status:** Stage A Local Architecture & M2 `NVIDIA A30` Hardware Gate Locked; M4 Live `L4`/`A100` Multi-LoRA Study Ready for Terminal Execution.
> **Budget Ceiling:** `<= ₹3,000.00 INR` (incl. 18% GST via `GpuBudgetGuard`) | **Actual Spend Through M3:** `~₹106.20 INR` (`M1` `₹0` + `M2 A30` `~₹106.20` + `M3` `₹0`).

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

## 3. Experimental Setup: Controlled 4-Arm `L4` & `A100` Study

- **Backbone Model:** `Qwen/Qwen2.5-3B-Instruct` (`bfloat16`, all-linear `q/k/v/o/gate/up/down_proj`)
- **6 Heterogeneous LoRA Experts:** `sql-lora` ($r=16$), `rust-lora` ($r=32$), `json-lora` ($r=8$), `python-lora` ($r=32$), `math-lora` ($r=16$), `general-lora` ($r=16$, `GenKnowSub` anchor)
- **Evaluated Arms:**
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

---

## 5. Reproducibility Commands & INR Ledger

```bash
# 1. Local zero-cost verification
uv run --offline --no-sync pytest tests/integration/test_recipe_smoke.py -v

# 2. Live GPU Session 1 (L4/A30) + Session 2 (A100) manual commands:
#    See recipes/molora_knots_benchmark/README.md
```

