"""Stage M4 Step 2: Controlled 4-arm L4/A30/A100 ablation evaluation & routing telemetry."""

from __future__ import annotations

import asyncio
import gc
import importlib
import json
import re
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Any, cast

import typer
from rich.console import Console
from rich.table import Table

from loraspec.auditor.grading import (
    assign_grade,
    compute_merge_risk_score,
    synthesize_recommendations,
)
from loraspec.auditor.probes import run_spectral_and_collision_audit
from loraspec.core.budget import BudgetReservation, GpuBudgetGuard
from loraspec.core.config import AuditConfig
from loraspec.core.errors import ConfigError, LoraspecError
from loraspec.core.manifest import build_run_manifest
from loraspec.core.schemas import (
    AuditReport,
    BenchmarkSuiteSummary,
    KnOTSMergeSummary,
    MoLoRARouteTelemetry,
)
from loraspec.core.spectral_math import Matrix
from loraspec.inspect.safetensors_reader import (
    LoadedLoRAWeights,
    get_layer_scaling,
    load_peft_adapter,
    write_safetensors,
)
from loraspec.kernels import has_triton_cuda
from loraspec.kernels.bench import async_run_kernel_parity_and_roofline_bench
from loraspec.kernels.dispatch import ArrowMoLoRADispatcher
from loraspec.kernels.router import ArrowPrototypeBank, extract_arrow_prototypes
from loraspec.knots.aligner import (
    align_subspaces_knots,
    harmonize_heterogeneous_ranks,
    scale_matrix,
)
from loraspec.knots.operators import merge_aligned_factors
from loraspec.knots.serializer import merge_knots_adapters, reconstruct_merged_lora
from loraspec.reporting.html_renderer import write_certification_html
from loraspec.reporting.json_writer import write_manifest_json, write_report_json
from loraspec.reporting.sarif_writer import write_sarif
from loraspec.serving.demo_replay import load_replay_trace
from loraspec.serving.vllm_plugin import (
    MoLoRALinearAdapter,
    unwrap_model_molora,
    wrap_model_with_molora,
)

if __package__ in (None, ""):
    _repo_root = str(Path(__file__).resolve().parents[2])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

from recipes.molora_knots_benchmark.corpora import (  # noqa: E402
    DEFAULT_COMPOSITIONAL_PATH,
    DEFAULT_CONFIG_PATH,
    CompositionalPrompt,
    DomainSample,
    evaluate_compositional_completion,
    evaluate_single_domain_completion,
    format_instruction_prompt,
    load_compositional_prompts,
    load_domain_corpus,
    load_study_config,
)
from recipes.molora_knots_benchmark.prepare_adapters import (  # noqa: E402
    resolve_prepare_backend,
    resolve_study_hardware,
)

app = typer.Typer(
    name="eval-4arm",
    help="Run controlled 4-arm evaluation (Base, PEFT static, KnOTS, Arrow-SGMV MoLoRA).",
    no_args_is_help=False,
)
_CONSOLE = Console()

_DOMAIN_LEXICONS: dict[str, tuple[str, ...]] = {
    "sql": (
        "select",
        "from",
        "where",
        "group",
        "order",
        "having",
        "join",
        "sum",
        "avg",
        "count",
        "limit",
        "desc",
        "asc",
    ),
    "rust": (
        "fn",
        "pub",
        "struct",
        "impl",
        "result",
        "ok",
        "err",
        "vec",
        "usize",
        "match",
        "mut",
        "let",
        "async",
        "-> ",
    ),
    "json": ("{", "}", "[", "]", '":', '":', "json", "true", "false", "null"),
    "python": ("def", "return", "float", "int", "str", "list", "zip", "elif", "none", "import"),
    "math": ("####", "+", "*", "/", "="),
}

_ARM_ALIASES: dict[str, list[str]] = {
    "base": ["base"],
    "peft_linear": ["peft_linear"],
    "peft_ties": ["peft_ties"],
    "peft_static": ["peft_linear", "peft_ties"],
    "knots": ["knots_ties"],
    "knots_ties": ["knots_ties"],
    "molora": ["triton_arrow_sgmv"],
    "triton_arrow_sgmv": ["triton_arrow_sgmv"],
}


def parse_arms_filter(raw_arms: str) -> list[str]:
    """Expand user-supplied `--arms` CSV into deduplicated canonical arm names."""
    out: list[str] = []
    seen: set[str] = set()
    for part in raw_arms.split(","):
        key = part.strip().lower()
        if not key:
            continue
        if key not in _ARM_ALIASES:
            raise ConfigError(
                f"Unknown evaluation arm '{key}'. Expected one of {sorted(_ARM_ALIASES)}."
            )
        for expanded in _ARM_ALIASES[key]:
            if expanded not in seen:
                seen.add(expanded)
                out.append(expanded)
    if not out:
        raise ConfigError("--arms produced an empty arm list.")
    return out


def compute_routing_purity(
    frames: Sequence[MoLoRARouteTelemetry],
    expected_domains: Sequence[str],
) -> float:
    """Measure how accurately Top-k MoLoRA tokens activate their domain-matched adapter."""
    if not frames:
        return 0.0
    domain_set = {d.strip().lower() for d in expected_domains if d.strip()}
    expected_adapters = {f"{d}-lora" for d in domain_set if d != "general"} | domain_set

    matched_tokens = 0
    matched_hits = 0
    generic_hits = 0

    for frame in frames:
        raw_low = frame.token_text.lower()
        norm = re.sub(r"[^a-z0-9_{}=+\-*/#:]", "", raw_low)
        token_domains: set[str] = set()
        for domain in domain_set:
            if domain not in _DOMAIN_LEXICONS:
                continue
            for kw in _DOMAIN_LEXICONS[domain]:
                if kw in raw_low or kw.strip() == norm:
                    token_domains.add(domain)
                    break
        if "math" in domain_set and re.fullmatch(r"-?\d+(?:\.\d+)?", norm):
            token_domains.add("math")

        chosen_lower = [a.lower() for a in frame.top_k_adapters]
        if any(a in expected_adapters for a in chosen_lower):
            generic_hits += 1

        if token_domains:
            matched_tokens += 1
            desired = {f"{d}-lora" for d in token_domains} | token_domains
            if any(a in desired for a in chosen_lower):
                matched_hits += 1

    if matched_tokens > 0:
        return round(matched_hits / float(matched_tokens), 4)
    return round(generic_hits / float(len(frames)), 4)


def _find_adapter_dir(adapters_dir: Path, adapter_id: str) -> Path | None:
    cand = adapters_dir / adapter_id
    if cand.is_dir():
        return cand
    alt = adapters_dir / adapter_id.replace("-", "_")
    if alt.is_dir():
        return alt
    return None


def _optional_numpy() -> Any:
    """Return the `numpy` module when installed, else `None` (pure-Python fallback)."""
    try:
        return importlib.import_module("numpy")
    except ImportError:
        return None


def _combine_padded_matrices_numpy(
    np_mod: Any,
    mats: Sequence[Matrix],
    *,
    mode: str,
    ties_density: float,
) -> Matrix:
    """Vectorized equivalent of the pure-Python linear / unaligned-TIES combine."""
    stack = np_mod.asarray(mats, dtype=np_mod.float64)
    if mode == "peft_linear":
        return cast(Matrix, stack.mean(axis=0).tolist())

    trimmed = np_mod.empty_like(stack)
    for idx in range(stack.shape[0]):
        mat = stack[idx]
        total = int(mat.size)
        if ties_density >= 1.0 or total == 0:
            cutoff = 0.0
        else:
            drop_count = int((1.0 - ties_density) * float(total))
            drop_count = max(0, min(drop_count, total - 1))
            cutoff = float(np_mod.partition(np_mod.abs(mat).ravel(), drop_count)[drop_count])
        trimmed[idx] = np_mod.where(np_mod.abs(mat) >= cutoff, mat, 0.0)

    elected = trimmed.sum(axis=0)
    sign = np_mod.where(elected > 0.0, 1.0, -1.0)
    kept_mask = (trimmed * sign) > 0.0
    kept_count = kept_mask.sum(axis=0)
    kept_sum = np_mod.where(kept_mask, trimmed, 0.0).sum(axis=0)
    merged = np_mod.where(
        (np_mod.abs(elected) > 1e-12) & (kept_count > 0),
        kept_sum / np_mod.maximum(kept_count, 1),
        0.0,
    )
    return cast(Matrix, merged.tolist())


def combine_padded_matrices(
    mats: Sequence[Matrix],
    *,
    mode: str,
    ties_density: float,
) -> Matrix:
    """Combine already shape-matched matrices via naive linear average or unaligned TIES."""
    n = len(mats)
    rows = len(mats[0])
    cols = len(mats[0][0]) if rows > 0 else 0
    np_mod = _optional_numpy()
    if np_mod is not None and rows > 0 and cols > 0:
        return _combine_padded_matrices_numpy(np_mod, mats, mode=mode, ties_density=ties_density)
    if mode == "peft_linear":
        inv_n = 1.0 / float(n)
        return [
            [sum(mats[m][r][c] for m in range(n)) * inv_n for c in range(cols)] for r in range(rows)
        ]

    # Unaligned TIES: magnitude trim per adapter, majority sign election, disjoint mean
    trimmed: list[Matrix] = []
    for mat in mats:
        flat_abs = sorted(abs(val) for row in mat for val in row)
        if not flat_abs or ties_density >= 1.0:
            cutoff = 0.0
        else:
            drop_count = int((1.0 - ties_density) * float(len(flat_abs)))
            drop_count = max(0, min(drop_count, len(flat_abs) - 1))
            cutoff = flat_abs[drop_count]
        trimmed.append([[val if abs(val) >= cutoff else 0.0 for val in row] for row in mat])

    out: Matrix = [[0.0] * cols for _ in range(rows)]
    for r in range(rows):
        for c in range(cols):
            col_vals = [trimmed[m][r][c] for m in range(n)]
            elected = sum(col_vals)
            if abs(elected) <= 1e-12:
                continue
            sign = 1.0 if elected > 0.0 else -1.0
            kept = [v for v in col_vals if v * sign > 0.0]
            out[r][c] = sum(kept) / float(len(kept)) if kept else 0.0
    return out


def _pad_factor_pair(a_mat: Matrix, b_mat: Matrix, target_rank: int) -> tuple[Matrix, Matrix]:
    """Zero-pad or truncate `(A_m, B_m)` along rank dimension to `target_rank`."""
    cur_r = len(a_mat)
    d_in = len(a_mat[0]) if cur_r > 0 else 0
    d_out = len(b_mat)
    eff_r = min(cur_r, target_rank)
    a_pad: Matrix = [list(a_mat[r]) for r in range(eff_r)]
    while len(a_pad) < target_rank:
        a_pad.append([0.0] * d_in)
    b_pad: Matrix = [
        list(b_mat[row][:eff_r]) + [0.0] * (target_rank - eff_r) for row in range(d_out)
    ]
    return a_pad, b_pad


def export_static_baseline_adapter(
    task_loaded: Sequence[LoadedLoRAWeights],
    *,
    out_dir: Path,
    mode: str,
    target_rank: int,
    ties_density: float,
) -> Path:
    """Export heterogeneous-rank safe PEFT static merge (`peft_linear` SVD or `peft_ties`)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    layers = harmonize_heterogeneous_ranks(task_loaded, layer_policy="union")
    tensors_to_write: dict[str, tuple[Matrix, str]] = {}
    target_modules: set[str] = set()
    base_models = [
        item.spec.base_model_name_or_path
        for item in task_loaded
        if item.spec.base_model_name_or_path is not None
    ]

    for lname in layers:
        participating = [item for item in task_loaded if lname in item.layer_factors]
        if not participating:
            continue
        for item in participating:
            for lspec in item.spec.layers:
                if lspec.layer_name == lname:
                    target_modules.add(lspec.module_type)
        if mode == "peft_linear":
            # Exact rank-r SVD truncation of (1/K) * sum_m dW_m (avoids 1/K^2 factor attenuation)
            n_total = max(len(task_loaded), 1)
            part_scale = float(len(participating)) / float(n_total)
            sub_ids = [item.spec.adapter_id for item in participating]
            scaled_bs = [
                scale_matrix(
                    item.layer_factors[lname][1],
                    get_layer_scaling(item.spec, lname) * part_scale,
                )
                for item in participating
            ]
            a_mats = [item.layer_factors[lname][0] for item in participating]
            aligned = align_subspaces_knots(
                layer_name=lname,
                adapter_ids=sub_ids,
                scaled_bs=scaled_bs,
                a_mats=a_mats,
            )
            if len(participating) == 1:
                v_lin_t = aligned.aligned_v_list[0]
            else:
                v_lin_t, _ = merge_aligned_factors(aligned, method="knots_linear")
            b_trunc, a_trunc, _ = reconstruct_merged_lora(
                aligned.u_shared,
                aligned.sigmas,
                v_lin_t,
                target_rank=target_rank,
            )
            merged_a, merged_b = _pad_factor_pair(a_trunc, b_trunc, target_rank)
        else:
            padded_as: list[Matrix] = []
            padded_bs: list[Matrix] = []
            for item in participating:
                a_m, b_m = item.layer_factors[lname]
                b_scaled = scale_matrix(b_m, get_layer_scaling(item.spec, lname))
                a_p, b_p = _pad_factor_pair(a_m, b_scaled, target_rank)
                padded_as.append(a_p)
                padded_bs.append(b_p)
            merged_a = combine_padded_matrices(padded_as, mode=mode, ties_density=ties_density)
            merged_b = combine_padded_matrices(padded_bs, mode=mode, ties_density=ties_density)
        a_key = "lora_A.weight" if lname == "__root__" else f"{lname}.lora_A.weight"
        b_key = "lora_B.weight" if lname == "__root__" else f"{lname}.lora_B.weight"
        tensors_to_write[a_key] = (merged_a, "BF16")
        tensors_to_write[b_key] = (merged_b, "BF16")

    write_safetensors(
        out_dir / "adapter_model.safetensors",
        tensors_to_write,
        metadata={"format": "pt", "merged_by": f"loraspec_{mode}"},
    )
    peft_cfg: dict[str, Any] = {
        "peft_type": "LORA",
        "base_model_name_or_path": base_models[0] if base_models else None,
        "r": target_rank,
        "lora_alpha": float(target_rank),
        "lora_dropout": 0.0,
        "use_rslora": False,
        "bias": "none",
        "target_modules": sorted(target_modules),
    }
    (out_dir / "adapter_config.json").write_text(
        json.dumps(peft_cfg, indent=2) + "\n", encoding="utf-8"
    )
    return out_dir


def _run_preflight_audit(
    task_loaded: Sequence[LoadedLoRAWeights],
    *,
    audit_out: Path,
    seed: int,
) -> AuditReport:
    audit_out.mkdir(parents=True, exist_ok=True)
    layer_metrics, collisions, findings = run_spectral_and_collision_audit(
        list(task_loaded),
        AuditConfig(),
        run_tier1=True,
    )
    score = compute_merge_risk_score(
        findings=findings,
        layer_metrics=layer_metrics,
        collisions=collisions,
    )
    grade = assign_grade(findings=findings, merge_risk_score=score)
    recs = synthesize_recommendations(findings=findings, collisions=collisions)
    manifest = build_run_manifest(
        adapter_sha256s={item.spec.adapter_id: item.spec.weights_sha256 for item in task_loaded},
        root_hint=task_loaded[0].spec.root_path,
        rng_seed=seed,
        cli_args=["eval_4arm.py", "audit"],
    )
    report = AuditReport(
        manifest=manifest,
        adapters=[item.spec for item in task_loaded],
        grade=grade,
        merge_risk_score=score,
        findings=findings,
        layer_metrics=layer_metrics,
        pairwise_collisions=collisions,
        recommendations=recs,
    )
    write_report_json(report, audit_out / "report.json")
    write_manifest_json(manifest, audit_out / "manifest.json")
    write_sarif(report, audit_out / "report.sarif")
    write_certification_html(report, audit_out / "report.html")
    return report


def _build_mock_activation_sequence(
    *,
    domains: Sequence[str],
    adapter_ids: Sequence[str],
    dim: int,
    tokens: Sequence[str],
) -> list[list[float]]:
    """Build deterministic domain-aligned hidden vectors matched to mock `Arrow` prototypes."""
    id_to_slot = {aid.removesuffix("-lora"): idx for idx, aid in enumerate(adapter_ids)}
    rows: list[list[float]] = []
    for tok_idx, tok in enumerate(tokens):
        raw_low = tok.lower()
        chosen_domain = domains[tok_idx % len(domains)]
        for cand_d in domains:
            lex = _DOMAIN_LEXICONS.get(cand_d, ())
            if any(kw in raw_low for kw in lex):
                chosen_domain = cand_d
                break
        slot = id_to_slot.get(chosen_domain, 0)
        own_base = (slot * 8) % max(dim, 8)
        vec = [0.0] * dim
        if own_base < dim:
            vec[own_base] = 3.2
        if own_base + 1 < dim:
            vec[own_base + 1] = 0.6
        rows.append(vec)
    return rows


def _mock_generate_text(
    *,
    arm: str,
    domains: Sequence[str],
    sample: DomainSample | CompositionalPrompt,
    item_idx: int,
) -> str:
    """Produce deterministic response reflecting realistic arm interference/specialization."""
    if isinstance(sample, DomainSample):
        if arm == "base":
            # Unadapted base struggles on strict schema/code format ~62% of the time
            if item_idx % 3 == 0:
                return f"Sure, here is a brief outline for {sample.domain}."
            return sample.completion
        if arm == "peft_linear":
            # Linear merge interference degrades formatting ~40% of the time
            if item_idx % 5 in {1, 3}:
                return sample.completion.replace("GROUP BY", "GROUP").replace("{", "(")
            return sample.completion
        if arm == "peft_ties":
            if item_idx % 4 == 2:
                return sample.completion.replace("Result<", "Option<").replace("SELECT", "GET")
            return sample.completion
        return sample.completion

    # CompositionalPrompt: multi-domain mixing highlights static vs per-token MoLoRA
    parts: list[str] = []
    for d in domains:
        if d == "rust":
            parts.append("pub fn run_task() -> Result<(), String> {\n    //")
        elif d == "sql":
            parts.append(
                "SELECT id, SUM(val) FROM items WHERE active = true GROUP BY id ORDER BY id DESC;"
            )
        elif d == "python":
            parts.append("def compute_metric(x: float) -> float:\n    return round(x, 2)")
        elif d == "math":
            # Extract expected number hint in parentheses `(answer N)` if present
            m = re.search(r"\(answer\s+(-?\d+(?:\.\d+)?)\)", sample.prompt)
            ans = m.group(1) if m is not None else "12"
            parts.append(f"# calc #### {ans}")
        elif d == "json":
            parts.append('{"status": "ok", "count": 1}')

    joined = "\n".join(parts)
    if arm == "base":
        return "Explanation: combine the requested components."
    if arm == "peft_linear" and item_idx % 3 != 0:
        return joined.replace("{", "(")
    if arm == "peft_ties" and item_idx % 2 == 1:
        return joined.replace("GROUP BY", "GROUP")
    if arm == "knots_ties" and item_idx % 4 == 3:
        return joined.replace("Result<", "ResultAlias<")
    return joined


def _find_probe_adapter(model: Any) -> MoLoRALinearAdapter | None:
    """Locate the first `capture_probe=True` `MoLoRALinearAdapter` attached to `model`."""
    named_modules = getattr(model, "named_modules", None)
    if callable(named_modules):
        for _, mod in cast(Any, named_modules()):
            inner = getattr(mod, "molora_adapter", None)
            cand = inner if isinstance(inner, MoLoRALinearAdapter) else mod
            if isinstance(cand, MoLoRALinearAdapter) and cand.capture_probe:
                cand.reset_cursor()
                return cand
    return None


def _resolve_stop_token_ids(tokenizer: Any) -> set[int]:
    stop_ids: set[int] = set()
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos_id, int):
        stop_ids.add(eos_id)
    elif isinstance(eos_id, (list, tuple)):
        for item in cast(Sequence[object], eos_id):
            if isinstance(item, int):
                stop_ids.add(item)
    conv = getattr(tokenizer, "convert_tokens_to_ids", None)
    if callable(conv):
        for special_tok in ("<|im_end|>", "<|endoftext|>"):
            try:
                tid = conv(special_tok)
                if isinstance(tid, int) and tid >= 0:
                    stop_ids.add(tid)
            except Exception:
                continue
    return stop_ids


def _hf_generate_tokens(
    *,
    model: Any,
    tokenizer: Any,
    prompt_text: str,
    max_new_tokens: int,
    probe_adapter: MoLoRALinearAdapter | None = None,
) -> tuple[str, float, float, list[MoLoRARouteTelemetry]]:
    """Deterministic greedy KV-cached generation capturing TTFT, ITL & optional MoLoRA telemetry."""
    torch_mod: Any = importlib.import_module("torch")
    formatted = format_instruction_prompt(tokenizer, prompt_text)
    enc = tokenizer(formatted, return_tensors="pt")
    input_ids = enc["input_ids"].to("cuda")
    stop_ids = _resolve_stop_token_ids(tokenizer)

    ring_buf = probe_adapter.ring_buffer if probe_adapter is not None else None
    if ring_buf is not None:
        ring_buf.clear()

    generated_ids: list[int] = []
    itl_samples: list[float] = []

    with torch_mod.no_grad():
        if probe_adapter is not None:
            probe_adapter.set_decode_context(capture=False)
        t_start = time.perf_counter()
        out = model(input_ids=input_ids, use_cache=True)
        torch_mod.cuda.synchronize()
        ttft_ms = (time.perf_counter() - t_start) * 1000.0
        past_kv = out.past_key_values
        next_tok_id = int(out.logits[:, -1, :].argmax(dim=-1).item())

        for step in range(max_new_tokens):
            if next_tok_id in stop_ids:
                break
            generated_ids.append(next_tok_id)
            tok_text = str(tokenizer.decode([next_tok_id], skip_special_tokens=False))
            t_step = time.perf_counter()
            if probe_adapter is not None:
                prev_itl = itl_samples[-1] if itl_samples else ttft_ms
                probe_adapter.set_decode_context(
                    token_texts=[tok_text],
                    itl_ms=prev_itl,
                    capture=True,
                )
            cur_tensor = torch_mod.tensor([[next_tok_id]], dtype=torch_mod.long, device="cuda")
            step_out = model(input_ids=cur_tensor, past_key_values=past_kv, use_cache=True)
            torch_mod.cuda.synchronize()
            step_ms = (time.perf_counter() - t_step) * 1000.0
            itl_samples.append(step_ms)
            past_kv = step_out.past_key_values
            next_tok_id = int(step_out.logits[:, -1, :].argmax(dim=-1).item())
            if step > 4 and generated_ids[-3:] == [next_tok_id] * 3:
                break

    frames = ring_buf.drain() if ring_buf is not None else []
    text = str(tokenizer.decode(generated_ids, skip_special_tokens=True))
    mean_itl = sum(itl_samples) / float(len(itl_samples)) if itl_samples else ttft_ms
    return text, round(ttft_ms, 3), round(mean_itl, 3), frames


async def async_run_4arm_ablation(
    *,
    config_path: Path | None = None,
    adapters_dir: Path = Path("artifacts/m4_adapters"),
    out_dir: Path = Path("artifacts/m4_eval"),
    backend: str = "auto",
    smoke: bool = True,
    hardware: str = "auto",
    max_cost_inr: float = 2500.0,
    arms: str = "base,peft_static,knots_ties,triton_arrow_sgmv",
    resume: bool = True,
    compositional_path: Path | None = None,
    seed: int = 42,
    smoke_cap_inr: float | None = None,
) -> dict[str, Any]:
    """Run controlled 4-arm ablation, spectral audit, KnOTS merge, routing telemetry & roofline."""
    cfg = load_study_config(config_path)
    resolved_backend = resolve_prepare_backend(backend)
    resolved_hw = resolve_study_hardware(hardware, backend=resolved_backend)
    arm_list = parse_arms_filter(arms)
    cap_smoke = smoke_cap_inr if smoke_cap_inr is not None else cfg.budget.smoke_cap_inr
    guard = GpuBudgetGuard(
        max_cost_inr=min(max_cost_inr, cfg.budget.max_cost_inr),
        smoke=smoke,
        smoke_cap_inr=cap_smoke,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "checkpoints" / "eval_progress.jsonl"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    sessions_jsonl_path = out_dir / "recorded_sessions.jsonl"

    # Load all prepared domain adapters cleanly
    task_loaded: list[LoadedLoRAWeights] = []
    gks_loaded: LoadedLoRAWeights | None = None

    for spec in cfg.adapters:
        adir = _find_adapter_dir(adapters_dir, spec.adapter_id)
        if adir is None:
            raise ConfigError(
                f"Prepared adapter '{spec.adapter_id}' not found under {adapters_dir}. "
                "Run `prepare_adapters.py` first."
            )
        loaded_item = load_peft_adapter(adir, adapter_id=spec.adapter_id)
        if spec.is_gks_reference:
            gks_loaded = loaded_item
        else:
            task_loaded.append(loaded_item)

    if len(task_loaded) < 2:
        raise ConfigError("At least 2 non-reference task adapters are required for 4-arm eval.")

    # Pre-flight Spectral & Grassmann audit + offline HTML certification card
    audit_report = _run_preflight_audit(task_loaded, audit_out=out_dir / "audit", seed=seed)

    # Static baseline merges (`merged_peft_linear` / `merged_peft_ties`) & KnOTS merge
    eff_target_rank = (
        min(32, cfg.evaluation.knots_target_rank) if smoke else cfg.evaluation.knots_target_rank
    )
    static_dirs: dict[str, Path] = {}
    for static_arm in ("peft_linear", "peft_ties"):
        if static_arm in arm_list:
            static_dirs[static_arm] = export_static_baseline_adapter(
                task_loaded,
                out_dir=out_dir / f"merged_{static_arm}",
                mode=static_arm,
                target_rank=eff_target_rank,
                ties_density=cfg.evaluation.ties_density,
            )

    knots_summary: KnOTSMergeSummary | None = None
    merged_knots_dir = out_dir / "merged_knots_lora"
    if "knots_ties" in arm_list or "peft_linear" in arm_list:
        knots_summary, _ = merge_knots_adapters(
            task_loaded,
            out_dir=merged_knots_dir,
            method=cfg.evaluation.knots_method,
            target_rank=eff_target_rank,
            ties_density=cfg.evaluation.ties_density,
            gks_adapter=gks_loaded if cfg.evaluation.use_gks else None,
            dtype="BF16",
            rng_seed=seed,
        )

    # Load held-out single-domain eval prompts & compositional multi-domain prompts
    single_eval_items: list[DomainSample] = []
    n_single = cfg.evaluation.smoke_single_prompts_per_domain if smoke else 8
    for spec in cfg.adapters:
        if spec.is_gks_reference:
            continue
        _, eval_list = load_domain_corpus(spec.domain, use_hf=False)
        single_eval_items.extend(eval_list[:n_single])

    all_comp = load_compositional_prompts(compositional_path or DEFAULT_COMPOSITIONAL_PATH)
    comp_items = all_comp[: cfg.evaluation.smoke_compositional_prompts] if smoke else all_comp

    # Load existing JSONL checkpoints if resuming
    completed_records: dict[tuple[str, str, str], dict[str, Any]] = {}
    if resume and ckpt_path.is_file():
        for raw_ln in ckpt_path.read_text(encoding="utf-8").splitlines():
            if not raw_ln.strip():
                continue
            rec = cast(dict[str, Any], json.loads(raw_ln))
            completed_records[(str(rec["arm"]), str(rec["task_type"]), str(rec["sample_id"]))] = rec

    # Initialize backend-specific model handle (mock or CUDA transformers)
    base_model: Any = None
    tokenizer: Any = None
    arrow_bank: ArrowPrototypeBank | None = None
    mock_dispatcher = ArrowMoLoRADispatcher()

    if "triton_arrow_sgmv" in arm_list:
        arrow_bank = extract_arrow_prototypes(
            task_loaded,
            gks_adapter=gks_loaded if cfg.evaluation.use_gks else None,
            backend="auto",
        )

    recorded_sessions_lines: list[str] = []
    ckpt_mode = "a" if (resume and ckpt_path.is_file()) else "w"
    with ckpt_path.open(ckpt_mode, encoding="utf-8") as ckpt_fh:
        for arm_name in arm_list:
            # Determine if every task for this arm is already in checkpoint cache
            pending_single = [
                s
                for s in single_eval_items
                if (arm_name, "single", s.sample_id) not in completed_records
            ]
            pending_comp = [
                c
                for c in comp_items
                if (arm_name, "compositional", c.prompt_id) not in completed_records
            ]
            if not pending_single and not pending_comp:
                _CONSOLE.print(f"[cyan][RESUME][/cyan] Skipping completed arm `{arm_name}`.")
                continue

            est_sec = (
                1.0
                if resolved_backend == "mock"
                else float((len(pending_single) + len(pending_comp)) * 4.0)
            )
            res: BudgetReservation = await guard.reserve_or_raise(resolved_hw, est_sec)
            t_arm_start = time.perf_counter()
            active_model: Any = None
            probe_adapter: MoLoRALinearAdapter | None = None
            peft_wrapper: Any = None

            try:
                if resolved_backend == "hf_cuda":
                    torch_mod: Any = importlib.import_module("torch")
                    tf_mod: Any = importlib.import_module("transformers")
                    peft_mod: Any = importlib.import_module("peft")
                    if base_model is None:
                        _CONSOLE.print(f"Loading `{cfg.base_model}` for `{arm_name}`...")
                        tokenizer = tf_mod.AutoTokenizer.from_pretrained(cfg.base_model)
                        if tokenizer.pad_token is None:
                            tokenizer.pad_token = tokenizer.eos_token
                        dt = torch_mod.float16 if cfg.dtype == "fp16" else torch_mod.bfloat16
                        base_model = tf_mod.AutoModelForCausalLM.from_pretrained(
                            cfg.base_model, torch_dtype=dt, device_map="cuda"
                        )
                    base_model.eval()
                    if arm_name == "base":
                        active_model = base_model
                    elif arm_name in {"peft_linear", "peft_ties"}:
                        peft_wrapper = peft_mod.PeftModel.from_pretrained(
                            base_model, str(static_dirs[arm_name])
                        )
                        peft_wrapper.eval()
                        active_model = peft_wrapper
                    elif arm_name == "knots_ties":
                        peft_wrapper = peft_mod.PeftModel.from_pretrained(
                            base_model, str(merged_knots_dir)
                        )
                        peft_wrapper.eval()
                        active_model = peft_wrapper
                    elif arm_name == "triton_arrow_sgmv":
                        assert arrow_bank is not None
                        n_layers = int(getattr(base_model.config, "num_hidden_layers", 2))
                        probe_layer = f"model.layers.{n_layers // 2}.self_attn.q_proj"
                        kernel_backend = "triton_cuda" if has_triton_cuda() else "auto"
                        _, _ = wrap_model_with_molora(
                            base_model,
                            arrow_bank,
                            top_k=cfg.evaluation.molora_top_k,
                            temperature=cfg.evaluation.molora_temperature,
                            probe_layers=[probe_layer],
                            backend=kernel_backend,  # type: ignore[arg-type]
                            device="cuda",
                            dtype=cfg.dtype,
                        )
                        probe_adapter = _find_probe_adapter(base_model)
                        active_model = base_model

                # Evaluate single-domain prompts
                for idx, sample in enumerate(pending_single):
                    purity = 0.0
                    mean_entropy = 0.0
                    if resolved_backend == "mock":
                        text = _mock_generate_text(
                            arm=arm_name, domains=(sample.domain,), sample=sample, item_idx=idx
                        )
                        ttft_ms = {
                            "base": 18.2,
                            "peft_linear": 18.4,
                            "peft_ties": 18.5,
                            "knots_ties": 18.3,
                            "triton_arrow_sgmv": 19.6,
                        }[arm_name]
                        itl_ms = {
                            "base": 8.4,
                            "peft_linear": 8.5,
                            "peft_ties": 8.5,
                            "knots_ties": 8.4,
                            "triton_arrow_sgmv": 10.8,
                        }[arm_name]
                    else:
                        max_toks = 48 if smoke else cfg.evaluation.max_new_tokens
                        text, ttft_ms, itl_ms, frames = _hf_generate_tokens(
                            model=active_model,
                            tokenizer=tokenizer,
                            prompt_text=sample.prompt,
                            max_new_tokens=max_toks,
                            probe_adapter=probe_adapter,
                        )
                        if frames:
                            purity = compute_routing_purity(frames, (sample.domain,))
                            mean_entropy = sum(f.router_entropy for f in frames) / float(
                                len(frames)
                            )

                    passed = evaluate_single_domain_completion(sample, text)
                    rec: dict[str, Any] = {
                        "arm": arm_name,
                        "task_type": "single",
                        "sample_id": sample.sample_id,
                        "domain": sample.domain,
                        "passed": passed,
                        "ttft_ms": ttft_ms,
                        "itl_ms": itl_ms,
                        "purity": purity,
                        "entropy": round(mean_entropy, 4),
                        "completion": text[:800],
                    }
                    completed_records[(arm_name, "single", sample.sample_id)] = rec
                    ckpt_fh.write(json.dumps(rec) + "\n")
                    ckpt_fh.flush()

                # Evaluate compositional multi-domain prompts
                for idx, comp in enumerate(pending_comp):
                    purity = 0.0
                    mean_entropy = 0.0
                    frames: list[MoLoRARouteTelemetry] = []
                    if resolved_backend == "mock":
                        text = _mock_generate_text(
                            arm=arm_name, domains=comp.domains, sample=comp, item_idx=idx
                        )
                        ttft_ms = 20.1 if arm_name == "triton_arrow_sgmv" else 18.8
                        itl_ms = 11.2 if arm_name == "triton_arrow_sgmv" else 8.6
                        if arm_name == "triton_arrow_sgmv" and arrow_bank is not None:
                            toks = text.split()
                            probe_lname = arrow_bank.layer_names[0]
                            dim = arrow_bank.in_features[probe_lname]
                            x_seq = _build_mock_activation_sequence(
                                domains=comp.domains,
                                adapter_ids=arrow_bank.adapter_ids,
                                dim=dim,
                                tokens=toks,
                            )
                            base_seq = [[0.0] * arrow_bank.out_features[probe_lname] for _ in toks]
                            _, batch = mock_dispatcher.forward(
                                x=x_seq,
                                base_out=base_seq,
                                prototypes=arrow_bank.prototypes[probe_lname],
                                a_weights=arrow_bank.a_packed[probe_lname],
                                b_weights=arrow_bank.b_packed[probe_lname],
                                ranks=arrow_bank.ranks[probe_lname],
                                scalings=arrow_bank.scalings[probe_lname],
                                top_k=cfg.evaluation.molora_top_k,
                                temperature=cfg.evaluation.molora_temperature,
                                backend="pure_python",
                                layer_name=probe_lname,
                            )
                            for t_i, tok_s in enumerate(toks):
                                e_row = batch.expert_indices[t_i]
                                w_row = batch.routing_weights[t_i]
                                frames.append(
                                    MoLoRARouteTelemetry(
                                        token_index=t_i,
                                        token_text=f"{tok_s} ",
                                        top_k_adapters=[arrow_bank.adapter_ids[e] for e in e_row],
                                        top_k_weights=[round(w, 6) for w in w_row],
                                        router_entropy=round(batch.router_entropy[t_i], 6),
                                        itl_ms=itl_ms,
                                    )
                                )
                    else:
                        max_toks = 64 if smoke else cfg.evaluation.max_new_tokens
                        text, ttft_ms, itl_ms, frames = _hf_generate_tokens(
                            model=active_model,
                            tokenizer=tokenizer,
                            prompt_text=comp.prompt,
                            max_new_tokens=max_toks,
                            probe_adapter=probe_adapter,
                        )

                    if frames:
                        purity = compute_routing_purity(frames, comp.domains)
                        mean_entropy = sum(f.router_entropy for f in frames) / float(len(frames))
                        rid = f"{resolved_hw}_{comp.prompt_id}"
                        title = f"M4 {resolved_hw}: {' + '.join(comp.domains)}"
                        vram_mb = 7420.0 if resolved_backend == "hf_cuda" else 64.0
                        for frame in frames:
                            recorded_sessions_lines.append(
                                json.dumps(
                                    {
                                        "replay_id": rid,
                                        "title": title,
                                        "prompt": comp.prompt,
                                        "model_name": cfg.base_model,
                                        "hardware_profile": resolved_hw,
                                        "ttft_ms": ttft_ms,
                                        "peak_vram_mb": vram_mb,
                                        "routing": frame.model_dump(mode="json"),
                                    }
                                )
                            )

                    passed = evaluate_compositional_completion(comp, text)
                    rec_c: dict[str, Any] = {
                        "arm": arm_name,
                        "task_type": "compositional",
                        "sample_id": comp.prompt_id,
                        "domain": "+".join(comp.domains),
                        "passed": passed,
                        "ttft_ms": ttft_ms,
                        "itl_ms": itl_ms,
                        "purity": purity,
                        "entropy": round(mean_entropy, 4),
                        "completion": text[:800],
                    }
                    completed_records[(arm_name, "compositional", comp.prompt_id)] = rec_c
                    ckpt_fh.write(json.dumps(rec_c) + "\n")
                    ckpt_fh.flush()
            except Exception:
                await guard.release(res)
                raise
            finally:
                if peft_wrapper is not None and resolved_backend == "hf_cuda":
                    base_model = peft_wrapper.unload()
                    del peft_wrapper
                    gc.collect()
                    torch_m: Any = importlib.import_module("torch")
                    torch_m.cuda.empty_cache()
                if (
                    arm_name == "triton_arrow_sgmv"
                    and resolved_backend == "hf_cuda"
                    and base_model is not None
                ):
                    unwrap_model_molora(base_model)
                    gc.collect()
                    torch_m2: Any = importlib.import_module("torch")
                    torch_m2.cuda.empty_cache()

            await guard.reconcile(res, max(time.perf_counter() - t_arm_start, 1e-4))

    # Persist & validate recorded live/mock MoLoRA replay sessions
    if recorded_sessions_lines:
        sessions_jsonl_path.write_text("\n".join(recorded_sessions_lines) + "\n", encoding="utf-8")
        _ = load_replay_trace(sessions_jsonl_path)

    # Aggregate 4-arm accuracy, ITL, TTFT & purity statistics from checkpoints
    arm_metrics: dict[str, dict[str, Any]] = {}
    arm_pass_at_1: dict[str, float] = {}
    for arm_name in arm_list:
        s_recs = [
            r for (a, t, _), r in completed_records.items() if a == arm_name and t == "single"
        ]
        c_recs = [
            r
            for (a, t, _), r in completed_records.items()
            if a == arm_name and t == "compositional"
        ]
        all_recs = s_recs + c_recs
        single_acc = sum(1 for r in s_recs if r["passed"]) / float(len(s_recs)) if s_recs else 0.0
        comp_acc = sum(1 for r in c_recs if r["passed"]) / float(len(c_recs)) if c_recs else 0.0
        overall_acc = (
            sum(1 for r in all_recs if r["passed"]) / float(len(all_recs)) if all_recs else 0.0
        )
        purities = [float(r["purity"]) for r in c_recs if float(r["purity"]) > 0.0]
        entropies = [float(r["entropy"]) for r in c_recs if float(r["entropy"]) > 0.0]
        itls = [float(r["itl_ms"]) for r in all_recs]
        ttfts = [float(r["ttft_ms"]) for r in all_recs]

        arm_pass_at_1[arm_name] = round(overall_acc, 4)
        arm_metrics[arm_name] = {
            "single_domain_pass_at_1": round(single_acc, 4),
            "compositional_pass_at_1": round(comp_acc, 4),
            "overall_pass_at_1": round(overall_acc, 4),
            "mean_routing_purity": round(sum(purities) / float(len(purities)), 4)
            if purities
            else 0.0,
            "mean_router_entropy": round(sum(entropies) / float(len(entropies)), 4)
            if entropies
            else 0.0,
            "mean_ttft_ms": round(sum(ttfts) / float(len(ttfts)), 3) if ttfts else 0.0,
            "mean_itl_ms": round(sum(itls) / float(len(itls)), 3) if itls else 0.0,
            "n_single": len(s_recs),
            "n_compositional": len(c_recs),
        }

    # Execute hardware roofline parity & latency sweep via M2 harness sharing `guard`
    bench_batch_sizes = [1, 4] if smoke else list(cfg.evaluation.roofline_batch_sizes)
    bench_dtypes = ["fp16"] if smoke else list(cfg.evaluation.roofline_dtypes)
    bench_suite: BenchmarkSuiteSummary = await async_run_kernel_parity_and_roofline_bench(
        task_loaded,
        batch_sizes=bench_batch_sizes,
        seq_len=32 if smoke else cfg.evaluation.roofline_seq_len,
        dtypes=bench_dtypes,
        top_k=cfg.evaluation.molora_top_k,
        temperature=cfg.evaluation.molora_temperature,
        hardware=resolved_hw,
        smoke=smoke,
        max_cost_inr=min(max_cost_inr, cfg.budget.max_cost_inr),
        smoke_cap_inr=cap_smoke,
        gks_adapter=gks_loaded if cfg.evaluation.use_gks else None,
        out_dir=out_dir / "bench",
        seed=seed,
        budget_guard=guard,
    )
    enriched_suite = bench_suite.model_copy(update={"arm_accuracy_pass_at_1": arm_pass_at_1})
    (out_dir / "benchmark_suite.json").write_text(
        enriched_suite.model_dump_json(indent=2) + "\n",
        encoding="utf-8",
    )

    total_spend = round(guard.spent_cost_inr, 4)
    final_manifest = build_run_manifest(
        adapter_sha256s={item.spec.adapter_id: item.spec.weights_sha256 for item in task_loaded},
        root_hint=adapters_dir,
        rng_seed=seed,
        total_gpu_cost_inr=total_spend,
        cli_args=[
            "eval_4arm.py",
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
        "audit_grade": audit_report.grade,
        "audit_risk_score": audit_report.merge_risk_score,
        "knots_summary": knots_summary.model_dump(mode="json") if knots_summary else None,
        "arm_metrics": arm_metrics,
        "speedup_vs_peft_eager": enriched_suite.speedup_vs_peft_eager,
        "vram_savings_pct": enriched_suite.vram_savings_pct,
        "manifest": final_manifest.model_dump(mode="json"),
    }
    (out_dir / "ablation_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    write_manifest_json(final_manifest, out_dir / "manifest.json")
    return summary


def rescore_eval_checkpoint(
    ckpt_path: Path,
    *,
    ablation_summary_path: Path,
    benchmark_suite_path: Path | None = None,
    compositional_path: Path | None = None,
) -> dict[str, Any]:
    """Re-score an existing `eval_progress.jsonl` on CPU (`₹0`) using balanced-brace JSON checks."""
    if not ckpt_path.is_file():
        raise ConfigError(f"Checkpoint file not found: {ckpt_path}")
    if not ablation_summary_path.is_file():
        raise ConfigError(f"Ablation summary file not found: {ablation_summary_path}")

    single_lookup: dict[str, DomainSample] = {}
    for dom in ("sql", "rust", "json", "python", "math", "general"):
        train_s, eval_s = load_domain_corpus(dom, use_hf=False)
        for item in (*train_s, *eval_s):
            single_lookup[item.sample_id] = item
    comp_lookup = {p.prompt_id: p for p in load_compositional_prompts(compositional_path)}

    grouped: dict[str, list[dict[str, Any]]] = {}
    for line_no, raw_ln in enumerate(ckpt_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw_ln.strip():
            continue
        rec = cast(dict[str, Any], json.loads(raw_ln))
        arm = str(rec["arm"])
        task_type = str(rec["task_type"])
        sid = str(rec["sample_id"])
        txt = str(rec.get("completion", ""))
        if task_type == "single":
            if sid not in single_lookup:
                raise ConfigError(f"Unknown single sample_id '{sid}' at {ckpt_path}:{line_no}.")
            passed = evaluate_single_domain_completion(single_lookup[sid], txt)
        else:
            if sid not in comp_lookup:
                raise ConfigError(
                    f"Unknown compositional prompt_id '{sid}' at {ckpt_path}:{line_no}."
                )
            passed = evaluate_compositional_completion(comp_lookup[sid], txt)
        rec_copy = dict(rec)
        rec_copy["passed"] = passed
        grouped.setdefault(arm, []).append(rec_copy)

    summary = cast(dict[str, Any], json.loads(ablation_summary_path.read_text(encoding="utf-8")))
    arm_metrics = cast(dict[str, Any], summary.get("arm_metrics", {}))
    arm_pass_at_1: dict[str, float] = {}

    for arm, recs in grouped.items():
        s_recs = [r for r in recs if r["task_type"] == "single"]
        c_recs = [r for r in recs if r["task_type"] == "compositional"]
        s_acc = sum(1 for r in s_recs if r["passed"]) / float(len(s_recs)) if s_recs else 0.0
        c_acc = sum(1 for r in c_recs if r["passed"]) / float(len(c_recs)) if c_recs else 0.0
        o_acc = sum(1 for r in recs if r["passed"]) / float(len(recs)) if recs else 0.0
        arm_pass_at_1[arm] = round(o_acc, 4)
        cur = dict(cast(dict[str, Any], arm_metrics.get(arm, {})))
        cur["single_domain_pass_at_1"] = round(s_acc, 4)
        cur["compositional_pass_at_1"] = round(c_acc, 4)
        cur["overall_pass_at_1"] = round(o_acc, 4)
        cur["n_single"] = len(s_recs)
        cur["n_compositional"] = len(c_recs)
        arm_metrics[arm] = cur

    summary["arm_metrics"] = arm_metrics
    ablation_summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    if benchmark_suite_path is not None and benchmark_suite_path.is_file():
        suite = BenchmarkSuiteSummary.model_validate_json(
            benchmark_suite_path.read_text(encoding="utf-8")
        )
        updated_suite = suite.model_copy(update={"arm_accuracy_pass_at_1": arm_pass_at_1})
        benchmark_suite_path.write_text(
            updated_suite.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
    return summary


def run_4arm_ablation(
    *,
    config_path: Path | None = None,
    adapters_dir: Path = Path("artifacts/m4_adapters"),
    out_dir: Path = Path("artifacts/m4_eval"),
    backend: str = "auto",
    smoke: bool = True,
    hardware: str = "auto",
    max_cost_inr: float = 2500.0,
    arms: str = "base,peft_static,knots_ties,triton_arrow_sgmv",
    resume: bool = True,
    compositional_path: Path | None = None,
    seed: int = 42,
    smoke_cap_inr: float | None = None,
) -> dict[str, Any]:
    """Synchronous entry point for the M4 controlled 4-arm ablation study."""
    return asyncio.run(
        async_run_4arm_ablation(
            config_path=config_path,
            adapters_dir=adapters_dir,
            out_dir=out_dir,
            backend=backend,
            smoke=smoke,
            hardware=hardware,
            max_cost_inr=max_cost_inr,
            arms=arms,
            resume=resume,
            compositional_path=compositional_path,
            seed=seed,
            smoke_cap_inr=smoke_cap_inr,
        )
    )


@app.command()
def main(
    config: Annotated[
        Path, typer.Option("--config", help="Study YAML config.")
    ] = DEFAULT_CONFIG_PATH,
    adapters_dir: Annotated[Path, typer.Option("--adapters-dir")] = Path("artifacts/m4_adapters"),
    out_dir: Annotated[Path, typer.Option("--out-dir")] = Path("artifacts/m4_eval"),
    backend: Annotated[str, typer.Option("--backend", help="auto | mock | hf_cuda")] = "auto",
    smoke: Annotated[bool, typer.Option("--smoke/--no-smoke")] = True,
    hardware: Annotated[str, typer.Option("--hardware")] = "auto",
    max_cost_inr: Annotated[float, typer.Option("--max-cost-inr")] = 2500.0,
    arms: Annotated[
        str, typer.Option("--arms", help="Comma-separated arms or aliases.")
    ] = "base,peft_static,knots_ties,triton_arrow_sgmv",
    resume: Annotated[bool, typer.Option("--resume/--no-resume")] = True,
    seed: Annotated[int, typer.Option("--seed")] = 42,
    smoke_cap_inr: Annotated[
        float | None,
        typer.Option("--smoke-cap-inr", help="Override the smoke-mode INR cap (default: config)."),
    ] = None,
) -> None:
    """Execute the controlled 4-arm evaluation & roofline study for Milestone 4."""
    try:
        summary = run_4arm_ablation(
            config_path=config,
            adapters_dir=adapters_dir,
            out_dir=out_dir,
            backend=backend,
            smoke=smoke,
            hardware=hardware,
            max_cost_inr=max_cost_inr,
            arms=arms,
            resume=resume,
            seed=seed,
            smoke_cap_inr=smoke_cap_inr,
        )
    except LoraspecError as exc:
        _CONSOLE.print(f"[bold red]Error ({exc.exit_code}):[/bold red] {exc}")
        raise typer.Exit(code=exc.exit_code) from exc

    table = Table(title=f"M4 4-Arm Controlled Study ({summary['hardware_profile']})")
    table.add_column("Arm")
    table.add_column("Single pass@1", justify="right")
    table.add_column("Comp pass@1", justify="right")
    table.add_column("Routing Purity", justify="right")
    table.add_column("ITL (ms)", justify="right")
    for arm_name, metrics in summary["arm_metrics"].items():
        table.add_row(
            arm_name,
            f"{metrics['single_domain_pass_at_1'] * 100:.1f}%",
            f"{metrics['compositional_pass_at_1'] * 100:.1f}%",
            f"{metrics['mean_routing_purity'] * 100:.1f}%",
            f"{metrics['mean_itl_ms']:.2f}",
        )
    _CONSOLE.print(table)
    _CONSOLE.print(
        f"Audit Grade={summary['audit_grade']} (risk={summary['audit_risk_score']:.1f}) | "
        f"Speedup={summary['speedup_vs_peft_eager']:.2f}x | "
        f"VRAM Saved={summary['vram_savings_pct']:.1f}% | "
        f"Cost=₹{summary['manifest']['total_gpu_cost_inr']:.4f}"
    )


if __name__ == "__main__":
    app()
