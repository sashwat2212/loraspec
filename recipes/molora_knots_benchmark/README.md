# Controlled 4-Arm L4 & A100 Multi-LoRA Empirical Study (`recipes/molora_knots_benchmark/`)

Milestone 4 (`M4`) evaluates six heterogeneous domain LoRAs over `Qwen/Qwen2.5-3B-Instruct` across four controlled arms under `GpuBudgetGuard` (`<= ₹3,000` cumulative ceiling; mandatory `--smoke < ₹10` pre-flight):

- **Arm 0 (`base`)**: Unadapted `Qwen/Qwen2.5-3B-Instruct`
- **Arm 1 (`peft_linear` / `peft_ties`)**: Static unaligned `peft` merges
- **Arm 2 (`knots_ties`)**: `loraspec merge` Factorized `KnOTS` Joint-SVD + `GenKnowSub` ($r_{\text{out}}=32$)
- **Arm 3 (`triton_arrow_sgmv`)**: Per-Token Top-$k$ `Arrow` + `@triton.jit` `Arrow-SGMV` via `loraspec.serving.vllm_plugin`

## 1. Zero-Cost Local Smoke Test (`₹0`)

```bash
uv run pytest tests/integration/test_recipe_smoke.py -v
uv run python recipes/molora_knots_benchmark/prepare_adapters.py --backend mock --smoke --out-dir /tmp/m4_adapters
uv run python recipes/molora_knots_benchmark/eval_4arm.py --backend mock --smoke --adapters-dir /tmp/m4_adapters --out-dir /tmp/m4_eval
uv run python scripts/export_social_assets.py --eval-dir /tmp/m4_eval --out-dir /tmp/m4_social --dry-run
```

## 2. Live GPU Node Bootstrap (`ini`)

Upload workspace from Mac:
```bash
ssh root@<GPU_IP> "mkdir -p /root/loraspec"
COPYFILE_DISABLE=1 tar --no-xattrs \
  --exclude='.git' --exclude='.venv' --exclude='__pycache__' \
  --exclude='.pytest_cache' --exclude='.ruff_cache' --exclude='ui/node_modules' \
  -cf - -C /Users/sashwatsinha/projects/loraspec-worktrees/m4-study-social-report . \
  | ssh -o StrictHostKeyChecking=accept-new root@<GPU_IP> "tar -xf - -C /root/loraspec"
```

Initialize CUDA 12.8 environment on GPU node:
```bash
apt-get update && apt-get install -y tmux curl git
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="/root/.local/bin:/root/.cargo/bin:$PATH"
cd /root/loraspec
uv venv --python 3.12
uv pip install --index-url https://download.pytorch.org/whl/cu128 "torch>=2.6,<2.11" triton
uv pip install -e ".[spectral,kernels,studio,study]"
uv run --no-sync loraspec doctor
```

## 3. Session 1 (`Nvidia-L4` `₹57.82/hr` or `Nvidia-A30` `₹106.20/hr`) — Smoke & Full Training + Eval

```bash
tmux new -s m4
export HW="e2e_l4_24gb"   # use e2e_a30_24gb if running on A30

# Mandatory < ₹10 smoke gate
uv run --no-sync python recipes/molora_knots_benchmark/prepare_adapters.py --backend hf_cuda --smoke --hardware "$HW" --out-dir /tmp/m4_smoke_adapters
uv run --no-sync python recipes/molora_knots_benchmark/eval_4arm.py --backend hf_cuda --smoke --hardware "$HW" --adapters-dir /tmp/m4_smoke_adapters --out-dir /tmp/m4_smoke_eval

# Full checkpointed run (Ctrl+C & --resume safe)
uv run --no-sync python recipes/molora_knots_benchmark/prepare_adapters.py --backend hf_cuda --no-smoke --resume --hardware "$HW" --out-dir /root/loraspec/artifacts/m4_adapters
uv run --no-sync python recipes/molora_knots_benchmark/eval_4arm.py --backend hf_cuda --no-smoke --resume --hardware "$HW" --adapters-dir /root/loraspec/artifacts/m4_adapters --out-dir /root/loraspec/artifacts/m4_l4_eval
```

## 4. Session 2 (`Nvidia-A100` `80 GB`, `₹223.02/hr`) — High-Bandwidth Roofline (~30 mins)

```bash
uv run --no-sync loraspec bench /root/loraspec/artifacts/m4_adapters/*-lora --no-smoke --hardware e2e_a100_80gb --batch-sizes 1,4,16,32,64 --dtypes fp16,bf16 --out-dir /root/loraspec/artifacts/m4_a100_eval/bench
uv run --no-sync python recipes/molora_knots_benchmark/eval_4arm.py --backend hf_cuda --no-smoke --resume --hardware e2e_a100_80gb --arms base,knots_ties,triton_arrow_sgmv --adapters-dir /root/loraspec/artifacts/m4_adapters --out-dir /root/loraspec/artifacts/m4_a100_eval
```
