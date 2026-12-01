# Milestone 4 (`M4`) Controlled 4-Arm Multi-LoRA Study Receipts (`NVIDIA A30`)

Verified empirical receipts from `GATE-6 (M4)` executed on E2E Cloud `NVIDIA A30` (`24 GB HBM2`, `SM 8.0`, `CUDA 12.8`, `torch==2.10.0+cu128`, `triton==3.6.0`, `loraspec==0.4.0`):

- **`prepare_manifest.json`**: Training manifest & SHA-256 checksums for all 6 heterogeneous `Qwen/Qwen2.5-3B-Instruct` (`bf16`) domain experts (`sql-lora` $r=16$, `rust-lora` $r=32$, `json-lora` $r=8$, `python-lora` $r=32$, `math-lora` $r=16$, `general-lora` $r=16$ `GenKnowSub` anchor; training GPU cost `₹36.1202`).
- **`audit_report.json`**: Verified 5-task pre-flight `AuditReport` (`Grade D`, `MergeRiskScore = 32.77`, `14` findings across `RULE-CONF-004`, `RULE-SPEC-002` rank collapse on `sql`/`rust`/`python`, and `RULE-SPEC-004` pairwise Grassmann collisions).
- **`ablation_summary.json`**: Pre-flight Grassmann/SVD audit (`Grade D`, `MergeRiskScore = 32.77`), `KnOTS` joint-SVD diagnostics (`82.79%` energy retention, `78.25%` sign-conflict reduction, `0.000327` reconstruction RMSE at $r_{\text{out}}=32$), and 76-prompt-per-arm (`40` single-domain + `36` compositional) balanced-JSON verified results across `base` (`53.95%` overall / `27.78%` compositional), `peft_linear` (`56.58%` overall), `peft_ties` (`44.74%` overall / `5.56%` compositional), `knots_ties` (`40.79%` overall / **`19.44%` compositional — `3.5x` `peft_ties`**), and **`triton_arrow_sgmv` (`100.0%` single-domain / `55.26%` overall `pass@1`, `38.14%` routing purity)** (eval GPU cost `₹114.33`).
- **`benchmark_suite.json`**: Real-adapter `Arrow-SGMV` roofline sweep (`B=1,4,16,32,64`, `seq_len=64`, `fp16` & `bf16`) achieving **`1.5859x` mean speedup** (`2.19x` at `64×64` FP16: `2.4728 ms` vs `5.4153 ms`, `106.30 GB/s`) and **`71.50%` mean scratchpad VRAM savings** (`172.53 MB` vs `589.19 MB` at `64×64`).

*(Raw `.safetensors` adapter weights are excluded from Git via `.gitignore` to keep repository clones lightweight.)*

