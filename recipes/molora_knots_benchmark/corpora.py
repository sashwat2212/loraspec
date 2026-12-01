"""Shared configuration, curated domain corpora, and evaluators for the M4 4-arm study."""

from __future__ import annotations

import contextlib
import importlib
import importlib.util
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import yaml
from pydantic import BaseModel, ConfigDict, Field

from loraspec.core.errors import ConfigError

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "config.yaml"
DEFAULT_COMPOSITIONAL_PATH = Path(__file__).resolve().parent / "prompts_compositional.jsonl"


class AdapterStudySpec(BaseModel):
    """Training and dataset metadata for one heterogeneous LoRA expert."""

    model_config = ConfigDict(extra="forbid")

    adapter_id: str
    domain: Literal["sql", "rust", "json", "python", "math", "general"]
    rank: int = Field(ge=1, le=256)
    lora_alpha: float = Field(gt=0.0)
    learning_rate: float = Field(gt=0.0)
    train_steps: int = Field(ge=1)
    batch_size: int = Field(ge=1, default=2)
    grad_accum_steps: int = Field(ge=1, default=4)
    hf_dataset: str
    is_gks_reference: bool = False


class EvalStudyConfig(BaseModel):
    """Evaluation and benchmark matrix configuration."""

    model_config = ConfigDict(extra="forbid")

    knots_target_rank: int = Field(ge=1, le=256, default=48)
    knots_method: Literal["knots_ties", "knots_dare_ties", "knots_linear"] = "knots_ties"
    ties_density: float = Field(gt=0.0, le=1.0, default=0.50)
    use_gks: bool = False
    molora_top_k: int = Field(ge=1, le=8, default=2)
    molora_temperature: float = Field(gt=0.0, default=0.05)
    max_new_tokens: int = Field(ge=16, le=2048, default=384)
    smoke_single_prompts_per_domain: int = Field(ge=1, default=2)
    smoke_compositional_prompts: int = Field(ge=1, default=3)
    roofline_batch_sizes: list[int] = Field(default_factory=lambda: [1, 4, 16, 32, 64])
    roofline_seq_len: int = Field(ge=8, default=64)
    roofline_dtypes: list[Literal["fp16", "bf16", "fp32"]] = Field(
        default_factory=lambda: ["fp16", "bf16"]
    )


class BudgetStudyConfig(BaseModel):
    """Budget constraints enforced by `GpuBudgetGuard`."""

    model_config = ConfigDict(extra="forbid")

    max_cost_inr: float = Field(ge=0.0, le=3000.0, default=2500.0)
    smoke_cap_inr: float = Field(gt=0.0, le=50.0, default=10.0)


class StudyConfig(BaseModel):
    """Top-level configuration schema loaded from `config.yaml`."""

    model_config = ConfigDict(extra="forbid")

    experiment_name: str
    version: str
    base_model: str
    dtype: Literal["fp16", "bf16", "fp32"] = "bf16"
    max_seq_len: int = Field(ge=64, le=4096, default=512)
    seed: int = 42
    target_modules: list[str]
    adapters: list[AdapterStudySpec]
    evaluation: EvalStudyConfig
    budget: BudgetStudyConfig


@dataclass(frozen=True)
class DomainSample:
    """Single prompt/completion training or held-out evaluation record."""

    sample_id: str
    domain: str
    split: Literal["train", "eval"]
    prompt: str
    completion: str
    required_markers: tuple[str, ...]
    expected_number: float | None = None


@dataclass(frozen=True)
class CompositionalPrompt:
    """Multi-domain compositional prompt with per-domain ground-truth markers."""

    prompt_id: str
    domains: tuple[str, ...]
    prompt: str
    required_markers: dict[str, tuple[str, ...]]


def load_study_config(config_path: Path | None = None) -> StudyConfig:
    """Load and strictly validate `recipes/molora_knots_benchmark/config.yaml`."""
    resolved = config_path or DEFAULT_CONFIG_PATH
    if not resolved.is_file():
        raise ConfigError(f"Study config file not found: {resolved}")
    try:
        raw: object = yaml.safe_load(resolved.read_text(encoding="utf-8"))
        return StudyConfig.model_validate(raw)
    except Exception as exc:
        raise ConfigError(f"Invalid study config '{resolved}': {exc}") from exc


def load_compositional_prompts(path: Path | None = None) -> list[CompositionalPrompt]:
    """Load validated multi-domain prompts from `prompts_compositional.jsonl`."""
    resolved = path or DEFAULT_COMPOSITIONAL_PATH
    if not resolved.is_file():
        raise ConfigError(f"Compositional prompt file not found: {resolved}")

    prompts: list[CompositionalPrompt] = []
    for line_no, raw_line in enumerate(resolved.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            obj: object = json.loads(stripped)
        except ValueError as exc:
            raise ConfigError(f"Malformed JSON in {resolved}:{line_no}: {exc}") from exc
        if not isinstance(obj, dict):
            raise ConfigError(f"Expected JSON object in {resolved}:{line_no}.")
        data = cast(dict[str, Any], obj)
        markers_raw = cast(dict[str, list[str]], data.get("required_markers", {}))
        markers = {k: tuple(str(x) for x in v) for k, v in markers_raw.items()}
        prompts.append(
            CompositionalPrompt(
                prompt_id=str(data["prompt_id"]),
                domains=tuple(str(d) for d in cast(list[Any], data["domains"])),
                prompt=str(data["prompt"]),
                required_markers=markers,
            )
        )
    if not prompts:
        raise ConfigError(f"No compositional prompts found in {resolved}.")
    return prompts


def _build_sql_samples() -> tuple[list[DomainSample], list[DomainSample]]:
    specs = [
        ("orders", "customer_id", "amount", "SUM"),
        ("invoices", "account_id", "net_total", "SUM"),
        ("sessions", "region", "duration_ms", "AVG"),
        ("api_metrics", "route", "p99_ms", "MAX"),
        ("billing", "org_id", "spend_inr", "SUM"),
        ("shipments", "carrier", "weight_kg", "AVG"),
        ("refunds", "merchant_id", "refund_inr", "SUM"),
        ("audits", "grade", "merge_risk_score", "AVG"),
        ("tasks", "owner", "hours_spent", "SUM"),
        ("cohorts", "signup_month", "retained_pct", "AVG"),
        ("telemetry", "adapter_id", "router_entropy", "AVG"),
        ("deployments", "cluster", "replicas", "MAX"),
        ("products", "category", "unit_price", "AVG"),
        ("warehouses", "site_code", "stock_qty", "SUM"),
        ("subscriptions", "plan_tier", "mrr_inr", "SUM"),
        ("incidents", "service", "mttr_min", "AVG"),
        ("tokens", "domain", "throughput_tps", "MAX"),
        ("evaluations", "arm_name", "pass_at_1", "AVG"),
        ("clusters", "zone", "gpu_mem_gb", "SUM"),
        ("webhooks", "endpoint", "retry_count", "MAX"),
        ("contracts", "vendor_id", "fee_inr", "SUM"),
        ("payments", "currency", "settled_amt", "SUM"),
        ("reviews", "reviewer_id", "score", "AVG"),
        ("experiments", "seed", "energy_retained", "AVG"),
        ("users", "country", "login_count", "SUM"),
        ("events", "event_type", "latency_ms", "AVG"),
        ("ledgers", "ledger_id", "balance_inr", "SUM"),
        ("jobs", "queue_name", "wait_sec", "MAX"),
        ("repos", "org_name", "stars", "SUM"),
        ("caches", "shard_id", "hit_rate", "AVG"),
        ("pipelines", "stage", "elapsed_ms", "AVG"),
        ("models", "family", "rank", "MAX"),
    ]
    all_items: list[DomainSample] = []
    for idx, (tbl, grp, val, agg) in enumerate(specs):
        split: Literal["train", "eval"] = "train" if idx < 24 else "eval"
        query = (
            f"SELECT {grp}, {agg}({val}) AS metric_val "
            f"FROM {tbl} "
            f"WHERE {val} IS NOT NULL "
            f"GROUP BY {grp} "
            f"ORDER BY metric_val DESC LIMIT 10;"
        )
        all_items.append(
            DomainSample(
                sample_id=f"sql_{idx:02d}",
                domain="sql",
                split=split,
                prompt=(
                    f"Write a PostgreSQL query over table `{tbl}` computing `{agg}({val})` "
                    f"grouped by `{grp}` sorted descending (top 10)."
                ),
                completion=query,
                required_markers=("SELECT", "FROM", f"{tbl}", "GROUP BY", grp),
            )
        )
    return [s for s in all_items if s.split == "train"], [s for s in all_items if s.split == "eval"]


def _build_rust_samples() -> tuple[list[DomainSample], list[DomainSample]]:
    specs = [
        ("parse_port", "u16", "raw.trim().parse::<u16>().map_err(|e| e.to_string())"),
        (
            "mean_slice",
            "f64",
            (
                'if xs.is_empty() { Err("empty".into()) } '
                "else { Ok(xs.iter().sum::<f64>() / xs.len() as f64) }"
            ),
        ),
        (
            "nonempty_str",
            "String",
            'if s.trim().is_empty() { Err("blank".into()) } else { Ok(s.trim().to_owned()) }',
        ),
        (
            "clamp_ratio",
            "f32",
            'if v.is_finite() { Ok(v.clamp(0.0, 1.0)) } else { Err("nan".into()) }',
        ),
        ("sum_positive", "i64", "Ok(xs.iter().copied().filter(|&x| x > 0).sum())"),
        (
            "first_kv",
            "(&'a str, &'a str)",
            "line.split_once('=').ok_or_else(|| \"missing =\".to_string())",
        ),
        (
            "top_index",
            "usize",
            (
                "xs.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1))"
                '.map(|p| p.0).ok_or_else(|| "empty".into())'
            ),
        ),
        (
            "chunk_count",
            "usize",
            'if size == 0 { Err("zero".into()) } else { Ok(total.div_ceil(size)) }',
        ),
    ]
    all_items: list[DomainSample] = []
    for idx in range(32):
        split: Literal["train", "eval"] = "train" if idx < 24 else "eval"
        fn_base, ret_ty, body = specs[idx % len(specs)]
        fn_name = f"{fn_base}_{idx:02d}"
        if "xs" in body:
            sig = f"pub fn {fn_name}(xs: &[f64]) -> Result<{ret_ty}, String>"
            if ret_ty == "i64":
                sig = f"pub fn {fn_name}(xs: &[i64]) -> Result<{ret_ty}, String>"
        elif "line" in body:
            sig = f"pub fn {fn_name}<'a>(line: &'a str) -> Result<{ret_ty}, String>"
        elif "raw" in body or "s." in body:
            arg = "raw" if "raw" in body else "s"
            sig = f"pub fn {fn_name}({arg}: &str) -> Result<{ret_ty}, String>"
        elif "total" in body:
            sig = f"pub fn {fn_name}(total: usize, size: usize) -> Result<{ret_ty}, String>"
        else:
            sig = f"pub fn {fn_name}(v: f32) -> Result<{ret_ty}, String>"
        code = f"{sig} {{\n    {body}\n}}"
        all_items.append(
            DomainSample(
                sample_id=f"rust_{idx:02d}",
                domain="rust",
                split=split,
                prompt=(
                    f"Write a safe idiomatic Rust function `{fn_name}` "
                    "returning Result<..., String>."
                ),
                completion=code,
                required_markers=("fn ", "Result<", fn_name, "{"),
            )
        )
    return [s for s in all_items if s.split == "train"], [s for s in all_items if s.split == "eval"]


def _build_json_samples() -> tuple[list[DomainSample], list[DomainSample]]:
    domains = ["sql-lora", "rust-lora", "json-lora", "python-lora", "math-lora", "general-lora"]
    all_items: list[DomainSample] = []
    for idx in range(32):
        split: Literal["train", "eval"] = "train" if idx < 24 else "eval"
        adapter = domains[idx % len(domains)]
        rank = 8 * (1 + (idx % 4))
        payload = {
            "record_id": f"rec_{idx:02d}",
            "adapter_id": adapter,
            "rank": rank,
            "healthy": True,
            "latency_ms": round(1.25 + 0.1 * idx, 2),
        }
        raw_json = json.dumps(payload, separators=(",", ":"))
        all_items.append(
            DomainSample(
                sample_id=f"json_{idx:02d}",
                domain="json",
                split=split,
                prompt=(
                    f"Extract record `rec_{idx:02d}` for adapter `{adapter}` with rank `{rank}` "
                    f"and healthy=true strictly as compact valid JSON with keys "
                    f"`record_id`, `adapter_id`, `rank`, and `healthy`."
                ),
                completion=raw_json,
                required_markers=("{", '"adapter_id"', f'"{adapter}"', '"healthy":true'),
            )
        )
    return [s for s in all_items if s.split == "train"], [s for s in all_items if s.split == "eval"]


def _build_python_samples() -> tuple[list[DomainSample], list[DomainSample]]:
    templates = [
        ("moving_avg", "xs: list[float]", "float", "return sum(xs) / len(xs) if xs else 0.0"),
        ("clamp_unit", "v: float", "float", "return max(0.0, min(1.0, float(v)))"),
        (
            "is_palindrome",
            "s: str",
            "bool",
            "cleaned = s.strip().lower()\n    return cleaned == cleaned[::-1]",
        ),
        (
            "dot_product",
            "a: list[float], b: list[float]",
            "float",
            "return sum(x * y for x, y in zip(a, b, strict=True))",
        ),
        (
            "factorial_iter",
            "n: int",
            "int",
            "out = 1\n    for k in range(2, n + 1):\n        out *= k\n    return out",
        ),
        ("dedupe_sorted", "xs: list[int]", "list[int]", "return sorted(set(xs))"),
        (
            "safe_ratio",
            "num: float, den: float",
            "float",
            "return num / den if den != 0.0 else 0.0",
        ),
        (
            "prefix_sums",
            "xs: list[int]",
            "list[int]",
            "acc = 0\n    return [(acc := acc + v) for v in xs]",
        ),
    ]
    all_items: list[DomainSample] = []
    for idx in range(32):
        split: Literal["train", "eval"] = "train" if idx < 24 else "eval"
        fn_base, args, ret_t, body = templates[idx % len(templates)]
        fn_name = f"{fn_base}_{idx:02d}"
        code = f"def {fn_name}({args}) -> {ret_t}:\n    {body}"
        all_items.append(
            DomainSample(
                sample_id=f"python_{idx:02d}",
                domain="python",
                split=split,
                prompt=f"Write a clean typed Python function `{fn_name}({args}) -> {ret_t}`.",
                completion=code,
                required_markers=("def ", fn_name, "return "),
            )
        )
    return [s for s in all_items if s.split == "train"], [s for s in all_items if s.split == "eval"]


def _build_math_samples() -> tuple[list[DomainSample], list[DomainSample]]:
    all_items: list[DomainSample] = []
    for idx in range(32):
        split: Literal["train", "eval"] = "train" if idx < 24 else "eval"
        batches = 4 + idx
        tokens_per_batch = 16 + (idx % 5) * 4
        total_tokens = batches * tokens_per_batch
        dropped = 3 + (idx % 4)
        remaining = total_tokens - dropped
        completion = (
            f"Total tokens = {batches} * {tokens_per_batch} = {total_tokens}. "
            f"After dropping {dropped}, remaining = {total_tokens} - {dropped} = {remaining}.\n"
            f"#### {remaining}"
        )
        all_items.append(
            DomainSample(
                sample_id=f"math_{idx:02d}",
                domain="math",
                split=split,
                prompt=(
                    f"An inference node processes {batches} batches of {tokens_per_batch} tokens "
                    f"each and discards {dropped} EOS tokens. How many non-EOS tokens remain? "
                    f"End your response with `#### <integer>`."
                ),
                completion=completion,
                required_markers=("####", str(remaining)),
                expected_number=float(remaining),
            )
        )
    return [s for s in all_items if s.split == "train"], [s for s in all_items if s.split == "eval"]


def _build_general_samples() -> tuple[list[DomainSample], list[DomainSample]]:
    topics = [
        (
            "spectral pruning",
            "Spectral pruning retains dominant singular directions while discarding tail noise.",
        ),
        (
            "quantization calibration",
            "Calibration batches estimate activation scales to bound rounding error.",
        ),
        (
            "KV cache paging",
            "Paged attention stores KV blocks non-contiguously to avoid internal fragmentation.",
        ),
        (
            "gradient accumulation",
            "Gradient accumulation sums micro-batch gradients before stepping the optimizer.",
        ),
        (
            "cosine learning rate",
            "A cosine decay schedule lowers step size smoothly near convergence.",
        ),
        (
            "continuous batching",
            "Iteration-level scheduling inserts new requests as soon as slots finish.",
        ),
        (
            "residual connections",
            "Residual skip paths preserve gradient norms across deep transformer blocks.",
        ),
        (
            "mixed precision BF16",
            "BFloat16 keeps an 8-bit exponent range while halving activation bandwidth.",
        ),
    ]
    all_items: list[DomainSample] = []
    for idx in range(32):
        split: Literal["train", "eval"] = "train" if idx < 24 else "eval"
        title, summary = topics[idx % len(topics)]
        all_items.append(
            DomainSample(
                sample_id=f"general_{idx:02d}",
                domain="general",
                split=split,
                prompt=(
                    f"In two concise sentences, explain `{title}` "
                    f"for ML systems engineers (#{idx:02d})."
                ),
                completion=summary,
                required_markers=(title.split()[0],),
            )
        )
    return [s for s in all_items if s.split == "train"], [s for s in all_items if s.split == "eval"]


_CORPUS_BUILDERS = {
    "sql": _build_sql_samples,
    "rust": _build_rust_samples,
    "json": _build_json_samples,
    "python": _build_python_samples,
    "math": _build_math_samples,
    "general": _build_general_samples,
}


def load_domain_corpus(
    domain: str,
    *,
    hf_dataset: str | None = None,
    use_hf: bool = False,
    max_hf_train: int = 320,
) -> tuple[list[DomainSample], list[DomainSample]]:
    """Return `(train_samples, eval_samples)` using bundled deterministic corpora + optional HF."""
    if domain not in _CORPUS_BUILDERS:
        raise ConfigError(f"Unsupported corpus domain '{domain}'.")
    train_samples, eval_samples = _CORPUS_BUILDERS[domain]()

    if not use_hf or not hf_dataset or importlib.util.find_spec("datasets") is None:
        return train_samples, eval_samples

    # Attempt optional Hugging Face augmentation; fall back silently on network failure
    try:
        ds_mod: Any = importlib.import_module("datasets")
        hf_train: list[DomainSample] = []
        if hf_dataset == "openai/gsm8k":
            raw_ds = ds_mod.load_dataset("openai/gsm8k", "main", split="train")
        elif hf_dataset == "google-research-datasets/mbpp":
            raw_ds = ds_mod.load_dataset(
                "google-research-datasets/mbpp", "sanitized", split="train"
            )
        else:
            raw_ds = ds_mod.load_dataset(hf_dataset, split="train")
        for idx, row_obj in enumerate(raw_ds):
            if len(hf_train) >= max_hf_train:
                break
            row = cast(dict[str, Any], row_obj)
            prompt_txt = str(
                row.get("question")
                or row.get("instruction")
                or row.get("text")
                or row.get("prompt")
                or ""
            ).strip()
            context_txt = str(row.get("context") or "").strip()
            if context_txt and "schema:" not in prompt_txt.lower():
                prompt_txt = f"Schema: {context_txt}\nQuestion: {prompt_txt}"
            answer_txt = str(
                row.get("answer")
                or row.get("output")
                or row.get("code")
                or row.get("completion")
                or ""
            ).strip()
            if not prompt_txt or not answer_txt:
                continue
            if domain == "rust" and "fn " not in answer_txt and "impl " not in answer_txt:
                continue
            hf_train.append(
                DomainSample(
                    sample_id=f"hf_{domain}_{idx:04d}",
                    domain=domain,
                    split="train",
                    prompt=prompt_txt[:512],
                    completion=answer_txt[:512],
                    required_markers=(),
                )
            )
        if hf_train:
            # Interleave bundled anchors with HF examples for rock-solid domain sharpness
            return train_samples + hf_train, eval_samples
    except Exception:
        pass
    return train_samples, eval_samples


def _reject_non_finite_constant(constant: str) -> object:
    raise ValueError(f"Non-finite JSON constant '{constant}' is invalid.")


def format_instruction_prompt(tokenizer: Any, prompt_text: str) -> str:
    """Format an instruction prompt using ChatML (`apply_chat_template`) with base fallback."""
    if (
        tokenizer is not None
        and callable(getattr(tokenizer, "apply_chat_template", None))
        and getattr(tokenizer, "chat_template", None)
    ):
        with contextlib.suppress(Exception):
            rendered = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt_text}],
                tokenize=False,
                add_generation_prompt=True,
            )
            if isinstance(rendered, str) and rendered.strip():
                return rendered
    return f"### Instruction:\n{prompt_text}\n\n### Response:\n"


def extract_balanced_json_objects(text: str) -> list[dict[str, Any]]:
    """Scan `text` with `JSONDecoder.raw_decode` so preceding `{...}` code blocks never fail."""
    decoder = json.JSONDecoder(parse_constant=_reject_non_finite_constant)
    objects: list[dict[str, Any]] = []
    cursor = 0
    length = len(text)
    while cursor < length:
        brace_idx = text.find("{", cursor)
        if brace_idx < 0:
            break
        try:
            parsed, end_idx = decoder.raw_decode(text, brace_idx)
        except ValueError:
            cursor = brace_idx + 1
            continue
        if isinstance(parsed, dict):
            objects.append(cast(dict[str, Any], parsed))
        cursor = max(brace_idx + 1, end_idx)
    return objects


def _extract_expected_adapter_from_markers(markers: tuple[str, ...]) -> str | None:
    for m in markers:
        cleaned = m.strip().strip('"')
        if cleaned.endswith("-lora"):
            return cleaned
    return None


def _is_valid_json_record_dict(
    candidate: dict[str, Any],
    *,
    expected_adapter: str | None,
) -> bool:
    rec_val = candidate.get("record_id")
    if isinstance(rec_val, bool) or not isinstance(rec_val, (str, int)):
        return False
    adap_val = candidate.get("adapter_id")
    if not isinstance(adap_val, str) or not adap_val.strip():
        return False
    if expected_adapter is not None and adap_val != expected_adapter:
        return False
    rank_val = candidate.get("rank")
    if isinstance(rank_val, bool) or not isinstance(rank_val, int) or rank_val < 1:
        return False
    healthy_val = candidate.get("healthy")
    return isinstance(healthy_val, bool) and healthy_val is True


def evaluate_single_domain_completion(sample: DomainSample, response_text: str) -> bool:
    """Deterministic verifier scoring single-domain task pass/fail."""
    text = response_text.strip()
    if not text:
        return False

    if sample.domain == "json":
        objs = extract_balanced_json_objects(text)
        if not objs:
            return False
        if '"adapter_id"' in sample.required_markers:
            expected_adapter = _extract_expected_adapter_from_markers(sample.required_markers)
            return any(
                _is_valid_json_record_dict(obj, expected_adapter=expected_adapter) for obj in objs
            )
        compact_dump = " ".join(json.dumps(o, separators=(",", ":")) for o in objs)
        return all(marker in text or marker in compact_dump for marker in sample.required_markers)

    if sample.domain == "math" and sample.expected_number is not None:
        match = re.search(r"####\s*(-?\d+(?:\.\d+)?)", text)
        if match is not None:
            return math.isclose(float(match.group(1)), sample.expected_number, abs_tol=1e-4)
        nums = re.findall(r"-?\d+(?:\.\d+)?", text)
        if not nums:
            return False
        return math.isclose(float(nums[-1]), sample.expected_number, abs_tol=1e-4)

    lowered = text.lower()
    return all(marker.lower() in lowered for marker in sample.required_markers)


def evaluate_compositional_completion(prompt: CompositionalPrompt, response_text: str) -> bool:
    """Score compositional multi-domain response requiring every requested domain slice."""
    text = response_text.strip()
    if not text:
        return False
    lowered = text.lower()
    for domain in prompt.domains:
        if domain == "json":
            continue
        markers = prompt.required_markers.get(domain, ())
        for marker in markers:
            if marker.lower() not in lowered:
                return False
    if "json" in prompt.domains:
        objs = [o for o in extract_balanced_json_objects(text) if len(o) > 0]
        if not objs:
            return False
        json_markers = prompt.required_markers.get("json", ())
        if json_markers:
            compact_dump = " ".join(json.dumps(o, separators=(",", ":")) for o in objs)
            if not all(m in text or m in compact_dump for m in json_markers):
                return False
    return True
