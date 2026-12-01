# Changelog

All notable changes to `loraspec` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-12-01 (`GATE-7` Production Release)

### Added
- **Out-of-Tree Wheel Bundling (`_bundled/`)**: Packaged compiled React 19 Studio (`src/loraspec/_bundled/ui_dist/`) and verified replay traces (`loraspec/_bundled/demo_replays/`) directly inside the Hatch wheel so `pip install "loraspec[studio]"` and `uvx "loraspec[studio]" serve` work out-of-tree without a git checkout.
- **Public `DEMO_REPLAY` Filesystem Lock & Adapter Containment**: Added `LORASPEC_PUBLIC_DEMO_LOCK=true` (blocks non-`@replay` server paths on `POST /api/v1/audit` and `POST /api/v1/knots/preview` with HTTP `403`) and `LORASPEC_ALLOWED_ADAPTER_ROOT` (`Path.resolve().is_relative_to(...)` traversal guard).
- **Live GPU Serving & Container Support**: Added `Dockerfile.gpu` (CUDA 12.8 + `cu128` PyTorch + Triton + `[spectral,kernels,studio,study]`), wired `vLLM` worker/model-runner post-load wrapper hooks in `loraspec.serving.vllm_plugin.register()`, and added local PyTorch/HF live generation in `POST /v1/chat/completions` when `DEMO_REPLAY=false`.
- **High-DPI Social Assets & 60fps Studio MP4**: Exported `2400×1350` (`2×`-DPI) Chromium figures (`assets/social/*.png`) and a `60fps` `H.264` (`avc1`) animated token-routing Studio video (`assets/social/molora_arena_60fps.mp4`).
- **Automated Release Pipeline (`.github/workflows/release.yml`)**: Added tag-driven verification, wheel/sdist build + `twine check`, out-of-tree `uvx` smoke testing, PyPI OIDC Trusted Publishing, GitHub Release asset attachment, and floating `v1` Marketplace tag updates.
- **Config & Provenance Enhancements**: Added `a30_rate_inr_per_hr` (`106.20`) and `BudgetConfig.rate_table()` in `loraspec.toml`, `"numpy"` literal support in `ProjectConfig.default_backend`, `LORASPEC_GIT_SHA` provenance fallback in `resolve_git_sha()`, and `rescore_eval_checkpoint()` in `eval_4arm.py`.

### Changed
- **GitHub Action `91x` BLAS Fast-Path (`action.yml`)**: Defaulted `loraspec-package` to `"loraspec[spectral]"` and passed `--with "numpy>=1.26"` to `uvx`, cutting 252-layer LLM adapter audits from `13.5+ min` pure-Python QR+SVD to `< 10s`.
- **React 19 Studio Multi-Layer & Multi-GPU Hardening (`ui/`)**: Aggregated `SubspaceObservatory` pairwise heatmaps by peak `grassmann_chordal_similarity` across 252 layers with an interactive layer filter dropdown, grouped rank-utilization and scree cards per adapter with worst-layer badges (eliminating duplicate React keys and `.flatMap` stack-spread limits), and separated `(hardware_profile, arm_name)` roofline curves in `RooflineAblationView`.
- **Balanced-Brace Study Verifier & Recipe Defaults (`recipes/molora_knots_benchmark/`)**: Replaced greedy `find("{")..rfind("}")` slicing with `extract_balanced_json_objects` (`JSONDecoder.raw_decode`), added ChatML `apply_chat_template` formatting, exact factorized SVD rank-$r$ truncation for `peft_linear`, and tuned defaults (`use_gks: false`, `knots_target_rank: 48`, `molora_temperature: 0.05`, `max_new_tokens: 384`, regularized `rust-lora`).

### Fixed
- Fixed empty `TelemetryRingBuffer` truthiness check (`len == 0`) in `wrap_model_with_molora()` so caller-supplied empty telemetry buffers receive live decode routing frames.
- Fixed CLI `--model`, `--top-k`, and `--temperature` flag plumbing in `loraspec serve` and custom `loraspec.toml` `[budget]` rate table propagation in `loraspec bench`.

---

## [0.4.0] - 2026-11-29 (`GATE-6 [M4]` Controlled 4-Arm Study & Social Exporter)

### Added
- Controlled 6-expert, 4-arm `Qwen/Qwen2.5-3B-Instruct` benchmark recipe (`recipes/molora_knots_benchmark/`) comparing `base`, `peft_linear`/`peft_ties`, factorized `knots_ties`, and dynamic `@triton.jit` `triton_arrow_sgmv` on live `NVIDIA A30` (`24 GB HBM2`).
- Verified empirical receipts under `benchmarks/cuda_a30_m4_study/`, `[study]` optional dependency group, `scripts/export_social_assets.py`, and `docs/TECHNICAL-REPORT.md` (`~₹263.67` cumulative spend `<= ₹3,000` ceiling).

---

## [0.3.0] - 2026-11-28 (`GATE-6 [M3]` `vLLM V1` Plugin, Gateway & React 19 Studio)

### Added
- Zero-patch `[project.entry-points."vllm.general_plugins"]` (`loraspec_molora`), `MoLoRALinearAdapter`, and `TelemetryRingBuffer` (`src/loraspec/serving/vllm_plugin.py`).
- FastAPI REST + OpenAI-compatible SSE (`/v1/chat/completions`) + WebSocket (`/ws/telemetry`) gateway with `DEMO_REPLAY=true` zero-GPU replay engine (`src/loraspec/serving/gateway.py`, `demo_replay.py`).
- Dark-mode React 19 + TypeScript + Vite + Tailwind CSS Telemetry Studio (`ui/`), Playwright Chromium E2E + XSS suite (`ui/tests/studio.spec.ts`), and multi-stage `Dockerfile` + `docker-compose.yml`.

---

## [0.2.0] - 2026-11-27 (`GATE-6 [M2]` `Arrow` Router & `@triton.jit` `Arrow-SGMV` Kernel)

### Added
- Zero-shot unit singular `Arrow` prototype extractor and Top-$k$ cosine router (`src/loraspec/kernels/router.py`).
- Custom two-stage `@triton.jit` ragged-rank `Arrow-SGMV` kernel (`_arrow_sgmv_shrink_kernel` + `_arrow_sgmv_expand_kernel`) verified on live `NVIDIA A30` (`84/84` tests, `2.0048x` mean speedup, `2.76x` at `64×64` FP16, `76.75%` VRAM savings, `atol <= 4.36e-4` FP16 / `<= 3.86e-3` BF16).
- `loraspec bench` parity & roofline harness with `GpuBudgetGuard` enforcement and CPU/MPS reference dispatcher.

---

## [0.1.0] - 2026-11-26 (`GATE-6 [M1]` Factorized `KnOTS`, HTML Card & GitHub Action)

### Added
- Memory-safe factorized Gram-QR + compressed core-SVD `KnOTS` subspace aligner (`knots_ties`, `knots_dare_ties`, `knots_linear`, `GenKnowSub`, and PEFT `.safetensors` export) under `src/loraspec/knots/`.
- Zero-CDN Jinja2 offline HTML Certification Card (`--html`, `< 250 KB`, `autoescape=True`), planted collision benchmark (`100%` recall, `0.0%` FAR), and composite GitHub Action (`action.yml`).

---

## [0.1.0-alpha] - 2026-11-25 (`GATE-5` Walking Skeleton & Core Spectral Auditor)

### Added
- Complete `SPEC-GATE` SDLC specification corpus (`docs/00-CHARTER.md` through `docs/05-IMPLEMENTATION-PLAN.md` and `docs/RESEARCH-DOSSIER.md`).
- Zero-`pickle` bounds-checked `.safetensors` reader, factorized thin-QR/SVD + Grassmann subspace collision auditor (`RULE-CONF-001..004`, `RULE-SPEC-001..004`), deterministic `MergeRiskScore` (`A`–`F`), OASIS SARIF 2.1.0 writer, `GpuBudgetGuard`, and Typer CLI (`doctor`, `inspect`, `audit`, `report`).
