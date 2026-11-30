# `loraspec` — LoRA Subspace Auditor (`KnOTS`) & Per-Token Top-$k$ `MoLoRA` Triton Studio

**Pre-flight Grassmann/SVD subspace collision & rank-collapse auditor, scalable factorized `KnOTS` joint-SVD alignment merger, and custom `@triton.jit` per-token Top-$k$ `Arrow-SGMV` multi-LoRA serving engine.**

`loraspec` bridges the 2026 production gap between **`huggingface/peft`** (static merges and unbatched eager `Arrow` routing) and **`vLLM V1`** (Punica SGMV kernels locked to one static `LoRARequest` per sequence).

---

## Current Status: Stage 6 Complete (`M1–M4` — `v0.4.0`, Verified on `NVIDIA A30`)

This repository contains the complete **`SPEC-GATE`** SDLC specification corpus (`docs/`) and the verified **Stage 5 + Milestones `M1–M4` (`v0.4.0`)** CPU, Triton CUDA, and React 19 Studio suite:

- **Bounds-Safe `.safetensors` & PEFT Inspector (`src/loraspec/inspect/`)**: Zero-`pickle` binary header + IEEE-754 `F32`/`F16`/`BF16` tensor reader with `adapter_config.json` validation and `lora_A`/`lora_B` pairing.
- **Factorized Rank-$r$ QR+SVD & Grassmann Subspace Math (`src/loraspec/core/`)**: Computes singular spectra, effective stable rank $r_{\text{eff}} = \|\Delta W\|_F^2 / \|\Delta W\|_2^2$, spectral norm spikes, and pairwise **Grassmann principal angles**, **chordal similarity**, **geodesic distance**, and **directional sign conflicts** without materializing $O(d_{\text{out}} d_{\text{in}})$ matrices (`atol <= 1e-9`).
- **Scalable Factorized `KnOTS` Joint-SVD Alignment Merger (`src/loraspec/knots/`, `loraspec merge`)**: Conditioned thin-QR + compressed $R_{\text{sum}} \times R_{\text{sum}}$ core-SVD alignment across heterogeneous ranks ($r_m \in \{4..128\}$), supporting `knots_ties`, `knots_dare_ties`, `knots_linear`, factorized **`GenKnowSub`** subtraction (`--gks-adapter`), and PEFT export (`78.25%` sign-conflict reduction & `82.79%` energy retention on 5 `Qwen2.5-3B` experts).
- **Per-Token Top-$k$ `Arrow` Router & `@triton.jit` `Arrow-SGMV` (`src/loraspec/kernels/`, `loraspec bench`)**: Zero-shot unit singular routing prototypes + fused two-stage ragged-rank Triton kernels verified on live `NVIDIA A30` (`2.00x–2.76x` speedup & `71.5%–76.8%` scratchpad VRAM savings vs `peft` eager Arrow; **`100.0%` single-domain `pass@1`** vs `80.0%` `peft_ties` / `77.5%` `base` on the 6-expert `Qwen2.5-3B-Instruct` study).
- **`vLLM V1` Plugin & React 19 Telemetry Studio (`src/loraspec/serving/`, `ui/`, `loraspec serve` / `replay`)**: Zero-patch `vllm.general_plugins` hook (`loraspec_molora`), FastAPI SSE/WebSocket gateway, `DEMO_REPLAY=true` zero-GPU mode, and dark-mode React 19 token-routing Observatory & Arena (`Dockerfile` + `docker-compose.yml`).
- **Zero-CDN HTML Certification Card (`--html`), OASIS SARIF 2.1.0 & GitHub Action (`action.yml`)**: Self-contained `< 250 KB` HTML Certification Cards, planted fault corpus (`100%` recall, `0.0%` FAR), and `< 20s` CPU GitHub Action.

---

## Quickstart

```bash
# Install CLI + spectral/kernels/studio extras (runs 100% on CPU/MPS; add CUDA torch+triton on Linux GPUs)
uv sync --extra spectral --extra kernels --extra studio

# 1. Check Python, CPU/MPS/CUDA backends, and optional extras
uv run loraspec doctor

# 2. Safely inspect a PEFT LoRA adapter directory (zero-pickle)
uv run loraspec inspect ./path/to/adapter

# 3. Audit >= 2 adapters for rank collapse & Grassmann collision -> JSON + SARIF 2.1.0 + HTML
uv run loraspec audit ./adapters/sql_lora ./adapters/rust_lora \
  --out-dir ./artifacts/audit-01 \
  --sarif ./artifacts/audit-01/report.sarif \
  --html ./artifacts/audit-01/report.html \
  --fail-on high

# 4. Align & merge heterogeneous LoRAs via factorized KnOTS joint-SVD
uv run loraspec merge ./adapters/sql_lora ./adapters/rust_lora \
  --method knots_ties \
  --target-rank 16 \
  --out-dir ./artifacts/merged_knots_lora

# 5. Benchmark Arrow-SGMV parity & roofline or launch the zero-GPU Telemetry Studio
uv run loraspec bench --synthetic --smoke
DEMO_REPLAY=true uv run loraspec serve --port 8000
```

### GitHub Actions Gate (`action.yml`)

```yaml
permissions:
  contents: read
  actions: read
  security-events: write

steps:
  - uses: actions/checkout@v4
  - uses: sashwat2212/loraspec@v1
    with:
      paths: "./adapters/sql_lora ./adapters/rust_lora" # or adapter-paths
      fail-on: high
```

See [action/README.md](./action/README.md) for full inputs and outputs.

### Development Checks & Benchmarks

```bash
uv run ruff format --check .
uv run ruff check .
uv run pyright
uv run pytest -v
uv run python benchmarks/planted_collisions/generate_corpus.py --out-dir /tmp/loraspec-corpus --verify
```

---

## Documentation Index (`SPEC-GATE` SDLC Stages 0–6)

| Stage | Document | Description |
|---|---|---|
| Report | [docs/TECHNICAL-REPORT.md](./docs/TECHNICAL-REPORT.md) | Empirical `v0.4.0` report: live `NVIDIA A30` `Arrow-SGMV` roofline & 6-expert 4-arm `Qwen2.5-3B` study |
| Research | [docs/RESEARCH-DOSSIER.md](./docs/RESEARCH-DOSSIER.md) | 2025–2026 LoRA interference, Grassmann geometry, `KnOTS`, `Arrow`, `GenKnowSub` & `vLLM V1` dossier |
| Stage 0 | [docs/00-CHARTER.md](./docs/00-CHARTER.md) | Charter, 4-Gate rename collision process (`loraspec`), **`SPEC-GATE`** 8-Stage SDLC & Unified Grading Rubric, `₹2,000–₹3,000` budget |
| Stage 1 | [docs/01-BRD.md](./docs/01-BRD.md) | Graded Business Requirements (`BRD-REQ-01`–`22`), KPIs (`KPI-ENG/RES/SHW`), risk register & Stakeholder Sign-Off Matrix |
| Stage 2 | [docs/02-FRD-PRD.md](./docs/02-FRD-PRD.md) | Complete PRD (`EPIC-01`–`07`, Graded `FEAT-01`–`22`) & FRD (Graded `FRD-REQ-01`–`36`, CLI/API/Pydantic v2 contracts, Graded `NFR-01`–`08`) |
| Stage 3 | [docs/03-ARCHITECTURE.md](./docs/03-ARCHITECTURE.md) | 5-Plane Architecture (`ARCH-COMP-01`–`12`), sequence diagrams, threat model & `ADR-001`–`009` |
| Stage 4 | [docs/04-DESIGN-SPECTRAL-AUDITOR.md](./docs/04-DESIGN-SPECTRAL-AUDITOR.md) | `SDD-01`: Bounds-safe `.safetensors`, factorized QR+SVD, Grassmann angles & `MergeRiskScore` |
| Stage 4 | [docs/04-DESIGN-KNOTS-MERGER.md](./docs/04-DESIGN-KNOTS-MERGER.md) | `SDD-02`: Memory-safe Gram-QR `KnOTS` alignment, `TIES`/`DARE`, `GenKnowSub` & PEFT export |
| Stage 4 | [docs/04-DESIGN-TRITON-MOLORA.md](./docs/04-DESIGN-TRITON-MOLORA.md) | `SDD-03`: `Arrow` prototype router, `@triton.jit` Top-$k$ `Arrow-SGMV` & PyTorch parity spec |
| Stage 4 | [docs/04-DESIGN-VLLM-STUDIO.md](./docs/04-DESIGN-VLLM-STUDIO.md) | `SDD-04`: `vLLM V1` plugin, FastAPI SSE/WS gateway, `DEMO_REPLAY=true` & React 19 Studio |
| Stage 4 | [docs/04-DESIGN-CLI-CI-BENCHMARKS.md](./docs/04-DESIGN-CLI-CI-BENCHMARKS.md) | `SDD-05`: CLI, SARIF 2.1.0/HTML reports, `action.yml` & L4/A30/A100 4-arm empirical study |
| Stage 5 | [docs/05-IMPLEMENTATION-PLAN.md](./docs/05-IMPLEMENTATION-PLAN.md) | Exhaustive 1-to-1 Bidirectional RTM (`36/36` FRDs, `22/22` Features, exact symbols/tests), file-by-file plan, `GATE-0..7` & INR ledger |

---

## License

Apache License 2.0 — see [LICENSE](./LICENSE).
