"""Stage M4 Step 1: Prepare 6 heterogeneous domain LoRA adapters (mock CPU or live CUDA SFT)."""

from __future__ import annotations

import asyncio
import gc
import importlib
import importlib.util
import json
import math
import random
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.console import Console
from rich.table import Table

from loraspec.core.budget import BudgetReservation, GpuBudgetGuard, GpuHardwareProfile
from loraspec.core.errors import ConfigError, LoraspecError, RuntimeExecutionError
from loraspec.core.manifest import build_run_manifest
from loraspec.core.spectral_math import Matrix
from loraspec.inspect.safetensors_reader import load_peft_adapter, write_safetensors
from loraspec.kernels import has_triton_cuda, optional_torch

if __package__ in (None, ""):
    _repo_root = str(Path(__file__).resolve().parents[2])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

from recipes.molora_knots_benchmark.corpora import (  # noqa: E402
    DEFAULT_CONFIG_PATH,
    AdapterStudySpec,
    DomainSample,
    StudyConfig,
    format_instruction_prompt,
    load_domain_corpus,
    load_study_config,
)

app = typer.Typer(
    name="prepare-adapters",
    help="Train or synthesize the 6 heterogeneous domain LoRA experts for Milestone 4.",
    no_args_is_help=False,
)
_CONSOLE = Console()


def resolve_study_hardware(
    hardware: str,
    *,
    backend: str,
) -> GpuHardwareProfile:
    """Resolve `auto` hardware profile without inflating INR spend on local mock runs."""
    if hardware != "auto":
        valid: set[str] = {
            "local_cpu",
            "local_mps",
            "demo_replay",
            "e2e_l4_24gb",
            "e2e_a30_24gb",
            "e2e_a100_80gb",
        }
        if hardware not in valid:
            raise ConfigError(f"Unsupported hardware '{hardware}'. Valid: {sorted(valid)}.")
        return hardware  # type: ignore[return-value]

    if backend == "mock":
        torch_mod = optional_torch()
        if (
            torch_mod is not None
            and hasattr(torch_mod, "backends")
            and hasattr(torch_mod.backends, "mps")
            and bool(torch_mod.backends.mps.is_available())
        ):
            return "local_mps"
        return "local_cpu"

    torch_mod = optional_torch()
    if torch_mod is not None and bool(torch_mod.cuda.is_available()):
        dev_name = str(torch_mod.cuda.get_device_name(0)).upper()
        if "A100" in dev_name:
            return "e2e_a100_80gb"
        if "A30" in dev_name:
            return "e2e_a30_24gb"
        return "e2e_l4_24gb"
    return "local_cpu"


def resolve_prepare_backend(backend: str) -> str:
    """Resolve `mock` vs `hf_cuda` training backend."""
    norm = backend.strip().lower()
    if norm not in {"auto", "mock", "hf_cuda"}:
        raise ConfigError(f"Unsupported backend '{backend}'. Expected auto | mock | hf_cuda.")
    if norm != "auto":
        return norm
    if (
        has_triton_cuda()
        and importlib.util.find_spec("transformers") is not None
        and importlib.util.find_spec("peft") is not None
    ):
        return "hf_cuda"
    return "mock"


def _synthesize_mock_adapter(
    spec: AdapterStudySpec,
    cfg: StudyConfig,
    *,
    domain_idx: int,
    out_dir: Path,
    seed: int,
    smoke: bool = True,
) -> Path:
    """Create deterministic heterogeneous-rank PEFT `.safetensors` on CPU (`₹0`)."""
    adapter_dir = out_dir / spec.adapter_id
    adapter_dir.mkdir(parents=True, exist_ok=True)
    dim = 64
    rng = random.Random(seed + domain_idx * 997)
    mock_layers = (0,) if smoke else (0, 1)
    mock_modules = (
        [m for m in cfg.target_modules if m in {"q_proj", "gate_proj"}] or cfg.target_modules[:2]
        if smoke
        else list(cfg.target_modules)
    )

    peft_cfg: dict[str, Any] = {
        "peft_type": "LORA",
        "base_model_name_or_path": cfg.base_model,
        "r": spec.rank,
        "lora_alpha": float(spec.lora_alpha),
        "lora_dropout": 0.0,
        "use_rslora": False,
        "bias": "none",
        "task_type": "CAUSAL_LM",
        "target_modules": list(mock_modules),
    }
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps(peft_cfg, indent=2) + "\n",
        encoding="utf-8",
    )

    # Disjoint domain slots [0..47], shared task collision [48..55], general [56..63]
    own_base = (domain_idx * 8) % 48
    shared_sign = -1.0 if domain_idx % 2 == 1 else 1.0
    tensors: dict[str, tuple[Matrix, str]] = {}

    for layer_idx in mock_layers:
        for mod_idx, mod_name in enumerate(mock_modules):
            group = "self_attn" if mod_name in {"q_proj", "k_proj", "v_proj", "o_proj"} else "mlp"
            prefix = f"base_model.model.model.layers.{layer_idx}.{group}.{mod_name}"

            a_mat: Matrix = [[0.0] * dim for _ in range(spec.rank)]
            b_mat: Matrix = [[0.0] * spec.rank for _ in range(dim)]

            # Rank-0 encodes the strong orthogonal Arrow prototype direction
            for c_off in range(8):
                col = own_base + c_off
                a_mat[0][col] = 0.88 if c_off == (layer_idx + mod_idx) % 8 else 0.14
            b_mat[own_base + (mod_idx % 8)][0] = 0.95

            # Remaining ranks inject controlled shared conflict + general-knowledge background
            for r_idx in range(1, spec.rank):
                col_own = own_base + (r_idx % 8)
                col_shared = 48 + (r_idx % 8)
                col_gen = 56 + (r_idx % 8)
                decay = 0.65 / math.sqrt(float(r_idx + 1))

                if spec.is_gks_reference:
                    a_mat[r_idx][col_gen] = decay + rng.uniform(-0.02, 0.02)
                    b_mat[col_gen][r_idx] = 0.72 * decay
                else:
                    a_mat[r_idx][col_own] = 0.62 * decay
                    a_mat[r_idx][col_shared] = 0.34 * shared_sign * decay
                    a_mat[r_idx][col_gen] = 0.22 * decay
                    b_mat[col_own][r_idx] = 0.68 * decay
                    b_mat[col_shared][r_idx] = 0.36 * decay
                    b_mat[col_gen][r_idx] = 0.24 * decay

            tensors[f"{prefix}.lora_A.weight"] = (a_mat, "BF16")
            tensors[f"{prefix}.lora_B.weight"] = (b_mat, "BF16")

    write_safetensors(
        adapter_dir / "adapter_model.safetensors",
        tensors,
        metadata={"format": "pt", "loraspec_study": "m4_mock"},
    )
    return adapter_dir


def _train_single_hf_adapter(
    *,
    base_model: Any,
    tokenizer: Any,
    spec: AdapterStudySpec,
    cfg: StudyConfig,
    train_samples: Sequence[DomainSample],
    total_steps: int,
    out_dir: Path,
    seed: int,
) -> tuple[Any, float, float]:
    """Fine-tune one PEFT LoRA adapter on CUDA BF16 and return `(base, loss, vram_mb)`."""
    torch_mod: Any = importlib.import_module("torch")
    peft_mod: Any = importlib.import_module("peft")

    torch_mod.manual_seed(seed)
    random.seed(seed)

    lora_cfg = peft_mod.LoraConfig(
        r=spec.rank,
        lora_alpha=int(spec.lora_alpha),
        target_modules=list(cfg.target_modules),
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
    )
    peft_model = peft_mod.get_peft_model(base_model, lora_cfg)
    peft_model.train()

    # Pre-tokenize dataset once with prompt tokens masked (-100) in labels
    encoded_pairs: list[tuple[Any, Any]] = []
    eos_suffix = str(getattr(tokenizer, "eos_token", None) or "")
    for sample in train_samples:
        prompt_text = format_instruction_prompt(tokenizer, sample.prompt)
        full_text = f"{prompt_text}{sample.completion}{eos_suffix}"
        prompt_ids = tokenizer(prompt_text, add_special_tokens=True)["input_ids"]
        full_ids = tokenizer(
            full_text,
            add_special_tokens=True,
            truncation=True,
            max_length=cfg.max_seq_len,
        )["input_ids"]
        if len(full_ids) <= len(prompt_ids):
            continue
        labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids) :]
        encoded_pairs.append(
            (
                torch_mod.tensor(full_ids, dtype=torch_mod.long),
                torch_mod.tensor(labels, dtype=torch_mod.long),
            )
        )
    if not encoded_pairs:
        raise RuntimeExecutionError(f"Zero valid tokenized SFT samples for '{spec.adapter_id}'.")

    trainable_params = [p for p in peft_model.parameters() if p.requires_grad]
    optimizer = torch_mod.optim.AdamW(trainable_params, lr=spec.learning_rate, weight_decay=0.01)
    torch_mod.cuda.reset_peak_memory_stats()

    last_loss = 0.0
    grad_accum = spec.grad_accum_steps
    for step_idx in range(1, total_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for micro_idx in range(grad_accum):
            pair = encoded_pairs[(step_idx * grad_accum + micro_idx) % len(encoded_pairs)]
            input_ids = pair[0].unsqueeze(0).to("cuda")
            labels = pair[1].unsqueeze(0).to("cuda")
            outputs = peft_model(input_ids=input_ids, labels=labels)
            loss = outputs.loss / float(grad_accum)
            loss.backward()
            step_loss += float(loss.detach().item())
        torch_mod.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        optimizer.step()
        last_loss = step_loss
        if step_idx == 1 or step_idx % 10 == 0 or step_idx == total_steps:
            vram_now = float(torch_mod.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
            _CONSOLE.print(
                f"  [{spec.adapter_id}] step {step_idx}/{total_steps} | "
                f"loss={last_loss:.4f} | peak_vram={vram_now:.1f} MiB"
            )

    peak_vram_mb = float(torch_mod.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
    adapter_dir = out_dir / spec.adapter_id
    adapter_dir.mkdir(parents=True, exist_ok=True)
    peft_model.save_pretrained(str(adapter_dir), safe_serialization=True)

    # Restore clean unwrapped base model before loading the next adapter rank
    restored_base = peft_model.unload()
    del optimizer, peft_model
    gc.collect()
    torch_mod.cuda.empty_cache()
    return restored_base, last_loss, peak_vram_mb


async def async_prepare_domain_adapters(
    *,
    config_path: Path | None = None,
    out_dir: Path = Path("artifacts/m4_adapters"),
    backend: str = "auto",
    smoke: bool = True,
    hardware: str = "auto",
    max_cost_inr: float = 2500.0,
    only_adapters: Sequence[str] | None = None,
    max_steps: int | None = None,
    resume: bool = True,
    use_hf_datasets: bool = True,
    seed: int = 42,
    smoke_cap_inr: float | None = None,
) -> dict[str, Any]:
    """Prepare all 6 heterogeneous domain LoRAs with `GpuBudgetGuard` & checkpoint resume."""
    cfg = load_study_config(config_path)
    resolved_backend = resolve_prepare_backend(backend)
    resolved_hw = resolve_study_hardware(hardware, backend=resolved_backend)

    cap_smoke = smoke_cap_inr if smoke_cap_inr is not None else cfg.budget.smoke_cap_inr
    guard = GpuBudgetGuard(
        max_cost_inr=min(max_cost_inr, cfg.budget.max_cost_inr),
        smoke=smoke,
        smoke_cap_inr=cap_smoke,
    )

    selected_set = (
        {name.strip() for name in only_adapters if name.strip()} if only_adapters else None
    )
    target_specs = [
        spec for spec in cfg.adapters if selected_set is None or spec.adapter_id in selected_set
    ]
    if not target_specs:
        raise ConfigError(f"No matching adapters found for filter {only_adapters!r}.")

    out_dir.mkdir(parents=True, exist_ok=True)
    base_model: Any = None
    tokenizer: Any = None

    adapter_records: list[dict[str, Any]] = []
    adapter_shas: dict[str, str] = {}

    for domain_idx, spec in enumerate(target_specs):
        adapter_dir = out_dir / spec.adapter_id
        if (
            resume
            and (adapter_dir / "adapter_config.json").is_file()
            and (adapter_dir / "adapter_model.safetensors").is_file()
        ):
            try:
                loaded_existing = load_peft_adapter(adapter_dir, adapter_id=spec.adapter_id)
                adapter_shas[spec.adapter_id] = loaded_existing.spec.weights_sha256
                adapter_records.append(
                    {
                        "adapter_id": spec.adapter_id,
                        "domain": spec.domain,
                        "rank": loaded_existing.spec.rank,
                        "status": "resumed",
                        "sha256": loaded_existing.spec.weights_sha256,
                        "path": str(adapter_dir),
                    }
                )
                _CONSOLE.print(
                    f"[cyan][RESUME][/cyan] Skipping completed adapter `{spec.adapter_id}` "
                    f"(r={loaded_existing.spec.rank})."
                )
                continue
            except LoraspecError:
                pass

        effective_steps = (
            10 if smoke else (max_steps if max_steps is not None else spec.train_steps)
        )
        est_seconds = 1.0 if resolved_backend == "mock" else float(effective_steps * 2.0)
        reservation: BudgetReservation = await guard.reserve_or_raise(resolved_hw, est_seconds)
        t0 = time.perf_counter()
        last_loss = 0.0
        peak_vram_mb = 0.0

        try:
            if resolved_backend == "mock":
                _synthesize_mock_adapter(
                    spec,
                    cfg,
                    domain_idx=domain_idx,
                    out_dir=out_dir,
                    seed=seed,
                    smoke=smoke,
                )
            else:
                if base_model is None:
                    torch_mod: Any = importlib.import_module("torch")
                    tf_mod: Any = importlib.import_module("transformers")
                    if not bool(torch_mod.cuda.is_available()):
                        raise RuntimeExecutionError(
                            "backend='hf_cuda' requested without an active CUDA device."
                        )
                    _CONSOLE.print(f"Loading base model `{cfg.base_model}` ({cfg.dtype})...")
                    tokenizer = tf_mod.AutoTokenizer.from_pretrained(cfg.base_model)
                    if tokenizer.pad_token is None:
                        tokenizer.pad_token = tokenizer.eos_token
                    dtype_obj = torch_mod.float16 if cfg.dtype == "fp16" else torch_mod.bfloat16
                    base_model = tf_mod.AutoModelForCausalLM.from_pretrained(
                        cfg.base_model,
                        torch_dtype=dtype_obj,
                        device_map="cuda",
                    )
                train_samples, _ = load_domain_corpus(
                    spec.domain,
                    hf_dataset=spec.hf_dataset,
                    use_hf=use_hf_datasets and not smoke,
                )
                base_model, last_loss, peak_vram_mb = _train_single_hf_adapter(
                    base_model=base_model,
                    tokenizer=tokenizer,
                    spec=spec,
                    cfg=cfg,
                    train_samples=train_samples,
                    total_steps=effective_steps,
                    out_dir=out_dir,
                    seed=seed + domain_idx,
                )
        except Exception:
            await guard.release(reservation)
            raise
        else:
            elapsed = max(time.perf_counter() - t0, 1e-4)
            await guard.reconcile(reservation, elapsed)

        loaded = load_peft_adapter(adapter_dir, adapter_id=spec.adapter_id)
        adapter_shas[spec.adapter_id] = loaded.spec.weights_sha256
        adapter_records.append(
            {
                "adapter_id": spec.adapter_id,
                "domain": spec.domain,
                "rank": loaded.spec.rank,
                "steps": effective_steps,
                "last_loss": round(last_loss, 4),
                "peak_vram_mb": round(peak_vram_mb, 2),
                "status": "trained",
                "sha256": loaded.spec.weights_sha256,
                "path": str(adapter_dir),
            }
        )

    manifest = build_run_manifest(
        adapter_sha256s=adapter_shas,
        root_hint=out_dir,
        rng_seed=seed,
        total_gpu_cost_inr=guard.spent_cost_inr,
        cli_args=[
            "prepare_adapters.py",
            f"--backend={resolved_backend}",
            f"--hardware={resolved_hw}",
            "--smoke" if smoke else "--no-smoke",
        ],
    )
    summary: dict[str, Any] = {
        "experiment_name": cfg.experiment_name,
        "base_model": cfg.base_model,
        "backend": resolved_backend,
        "hardware_profile": resolved_hw,
        "smoke": smoke,
        "adapters": adapter_records,
        "manifest": manifest.model_dump(mode="json"),
    }
    (out_dir / "prepare_manifest.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def prepare_domain_adapters(
    *,
    config_path: Path | None = None,
    out_dir: Path = Path("artifacts/m4_adapters"),
    backend: str = "auto",
    smoke: bool = True,
    hardware: str = "auto",
    max_cost_inr: float = 2500.0,
    only_adapters: Sequence[str] | None = None,
    max_steps: int | None = None,
    resume: bool = True,
    use_hf_datasets: bool = True,
    seed: int = 42,
    smoke_cap_inr: float | None = None,
) -> dict[str, Any]:
    """Synchronous entry point for preparing the 6 M4 domain LoRA experts."""
    return asyncio.run(
        async_prepare_domain_adapters(
            config_path=config_path,
            out_dir=out_dir,
            backend=backend,
            smoke=smoke,
            hardware=hardware,
            max_cost_inr=max_cost_inr,
            only_adapters=only_adapters,
            max_steps=max_steps,
            resume=resume,
            use_hf_datasets=use_hf_datasets,
            seed=seed,
            smoke_cap_inr=smoke_cap_inr,
        )
    )


@app.command()
def main(
    config: Annotated[
        Path, typer.Option("--config", help="Study YAML config path.")
    ] = DEFAULT_CONFIG_PATH,
    out_dir: Annotated[Path, typer.Option("--out-dir", help="Output dir.")] = Path(
        "artifacts/m4_adapters"
    ),
    backend: Annotated[str, typer.Option("--backend", help="auto | mock | hf_cuda")] = "auto",
    smoke: Annotated[
        bool, typer.Option("--smoke/--no-smoke", help="Enforce < ₹10 smoke budget.")
    ] = True,
    hardware: Annotated[str, typer.Option("--hardware", help="Hardware budget profile.")] = "auto",
    max_cost_inr: Annotated[
        float, typer.Option("--max-cost-inr", help="Hard INR ceiling.")
    ] = 2500.0,
    only: Annotated[str | None, typer.Option("--only", help="Comma-separated adapter IDs.")] = None,
    max_steps: Annotated[
        int | None, typer.Option("--max-steps", help="Override steps per adapter.")
    ] = None,
    resume: Annotated[
        bool, typer.Option("--resume/--no-resume", help="Skip completed adapters.")
    ] = True,
    use_hf_datasets: Annotated[
        bool,
        typer.Option(
            "--use-hf-datasets/--offline-corpus",
            help="Fetch HF datasets with bundled fallback.",
        ),
    ] = True,
    seed: Annotated[int, typer.Option("--seed", help="Deterministic RNG seed.")] = 42,
) -> None:
    """Prepare the 6 heterogeneous domain LoRAs for Milestone 4."""
    only_list = [x.strip() for x in only.split(",") if x.strip()] if only else None
    try:
        summary = prepare_domain_adapters(
            config_path=config,
            out_dir=out_dir,
            backend=backend,
            smoke=smoke,
            hardware=hardware,
            max_cost_inr=max_cost_inr,
            only_adapters=only_list,
            max_steps=max_steps,
            resume=resume,
            use_hf_datasets=use_hf_datasets,
            seed=seed,
        )
    except LoraspecError as exc:
        _CONSOLE.print(f"[bold red]Error ({exc.exit_code}):[/bold red] {exc}")
        raise typer.Exit(code=exc.exit_code) from exc

    table = Table(title=f"M4 Prepared Domain LoRAs ({summary['backend']})")
    table.add_column("Adapter")
    table.add_column("Domain")
    table.add_column("Rank", justify="right")
    table.add_column("Status")
    table.add_column("Loss", justify="right")
    table.add_column("SHA-256 (short)")
    for rec in summary["adapters"]:
        table.add_row(
            str(rec["adapter_id"]),
            str(rec["domain"]),
            str(rec["rank"]),
            str(rec["status"]),
            str(rec.get("last_loss", "-")),
            str(rec["sha256"])[:12],
        )
    _CONSOLE.print(table)
    _CONSOLE.print(
        f"Manifest written to {out_dir / 'prepare_manifest.json'} | "
        f"GPU Cost=₹{summary['manifest']['total_gpu_cost_inr']:.4f}"
    )


if __name__ == "__main__":
    app()
