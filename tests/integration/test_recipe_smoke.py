"""Integration smoke tests for Milestone 4 4-arm recipe, budget guard, and social exporters."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from recipes.molora_knots_benchmark.eval_4arm import (
    compute_routing_purity,
    parse_arms_filter,
    run_4arm_ablation,
)
from recipes.molora_knots_benchmark.prepare_adapters import prepare_domain_adapters
from scripts.export_social_assets import (
    record_studio_arena_mp4,
    render_roofline_figures,
    update_technical_report,
)

from loraspec.core.errors import EXIT_BUDGET_EXCEEDED, BudgetExceededError
from loraspec.core.schemas import AuditReport, BenchmarkSuiteSummary, MoLoRARouteTelemetry
from loraspec.inspect.safetensors_reader import load_peft_adapter
from loraspec.serving.demo_replay import load_replay_trace


def test_recipe_routing_purity_and_budget_guard_pure_python(tmp_path: Path) -> None:
    """Verify pure-Python M4 routing purity, arm parsing, and BudgetExceededError (exit 3)."""
    frames = [
        MoLoRARouteTelemetry(
            token_index=0,
            token_text="SELECT ",
            top_k_adapters=["sql-lora", "json-lora"],
            top_k_weights=[0.85, 0.15],
            router_entropy=0.42,
            itl_ms=10.0,
        ),
        MoLoRARouteTelemetry(
            token_index=1,
            token_text="pub fn ",
            top_k_adapters=["rust-lora", "sql-lora"],
            top_k_weights=[0.88, 0.12],
            router_entropy=0.37,
            itl_ms=10.0,
        ),
    ]
    assert compute_routing_purity(frames, ("sql", "rust")) == 1.0
    assert parse_arms_filter("base,peft_static,knots,molora") == [
        "base",
        "peft_linear",
        "peft_ties",
        "knots_ties",
        "triton_arrow_sgmv",
    ]

    with pytest.raises(BudgetExceededError) as exc_budget:
        prepare_domain_adapters(
            out_dir=tmp_path / "budget_abort",
            backend="mock",
            smoke=True,
            hardware="e2e_l4_24gb",
            resume=False,
            smoke_cap_inr=0.0001,
        )
    assert exc_budget.value.exit_code == EXIT_BUDGET_EXCEEDED


def test_4arm_recipe_smoke_under_budget_cap(tmp_path: Path) -> None:
    """Verify M4 6-LoRA prep, 4-arm eval, checkpoint resume, purity, and schema outputs."""
    pytest.importorskip("numpy")
    adapters_dir = tmp_path / "m4_adapters"
    eval_dir = tmp_path / "m4_eval"

    prep = prepare_domain_adapters(
        out_dir=adapters_dir,
        backend="mock",
        smoke=True,
        hardware="local_cpu",
        use_hf_datasets=False,
        seed=42,
    )
    assert len(prep["adapters"]) == 6
    expected_ranks = {
        "sql-lora": 16,
        "rust-lora": 32,
        "json-lora": 8,
        "python-lora": 32,
        "math-lora": 16,
        "general-lora": 16,
    }
    for aid, exp_rank in expected_ranks.items():
        loaded = load_peft_adapter(adapters_dir / aid)
        assert loaded.spec.rank == exp_rank

    prep_resume = prepare_domain_adapters(
        out_dir=adapters_dir,
        backend="mock",
        smoke=True,
        hardware="local_cpu",
        resume=True,
    )
    assert all(rec["status"] == "resumed" for rec in prep_resume["adapters"])

    summary = run_4arm_ablation(
        adapters_dir=adapters_dir,
        out_dir=eval_dir,
        backend="mock",
        smoke=True,
        hardware="local_cpu",
        seed=42,
    )
    arm_metrics: dict[str, Any] = summary["arm_metrics"]
    assert set(arm_metrics) == {
        "base",
        "peft_linear",
        "peft_ties",
        "knots_ties",
        "triton_arrow_sgmv",
    }
    assert (
        arm_metrics["knots_ties"]["overall_pass_at_1"]
        >= arm_metrics["peft_linear"]["overall_pass_at_1"]
    )
    assert (
        arm_metrics["triton_arrow_sgmv"]["compositional_pass_at_1"]
        >= arm_metrics["knots_ties"]["compositional_pass_at_1"]
    )
    assert arm_metrics["triton_arrow_sgmv"]["mean_routing_purity"] >= 0.70

    assert load_peft_adapter(eval_dir / "merged_peft_linear").spec.rank == 32
    assert load_peft_adapter(eval_dir / "merged_peft_ties").spec.rank == 32
    assert load_peft_adapter(eval_dir / "merged_knots_lora").spec.rank == 32
    AuditReport.model_validate_json(
        (eval_dir / "audit" / "report.json").read_text(encoding="utf-8")
    )
    assert (eval_dir / "audit" / "report.html").is_file()
    assert (eval_dir / "audit" / "report.sarif").is_file()
    bench = BenchmarkSuiteSummary.model_validate_json(
        (eval_dir / "benchmark_suite.json").read_text(encoding="utf-8")
    )
    assert len(bench.points) > 0
    sessions = load_replay_trace(eval_dir / "recorded_sessions.jsonl")
    assert len(sessions) >= 3

    resumed_summary = run_4arm_ablation(
        adapters_dir=adapters_dir,
        out_dir=eval_dir,
        backend="mock",
        smoke=True,
        hardware="local_cpu",
        resume=True,
        seed=42,
    )
    assert resumed_summary["arm_metrics"] == summary["arm_metrics"]

    report_copy = tmp_path / "TECHNICAL-REPORT.md"
    report_copy.write_text(
        Path("docs/TECHNICAL-REPORT.md").read_text(encoding="utf-8"), encoding="utf-8"
    )
    _ = update_technical_report(report_path=report_copy, eval_dir=eval_dir, a100_dir=eval_dir)
    updated_text = report_copy.read_text(encoding="utf-8")
    assert "`triton_arrow_sgmv`" in updated_text
    assert "`knots_ties`" in updated_text


def test_export_social_assets_dry_run(tmp_path: Path) -> None:
    """Verify 2x SVG/PNG dark-mode exporters & dry-run video manifest in pure Python."""
    social_dir = tmp_path / "social"
    artifacts = render_roofline_figures(out_dir=social_dir, dry_run=True)
    assert len(artifacts) == 8
    for stem in (
        "roofline_l4_a100",
        "peft_stall_vs_triton",
        "four_arm_ablation",
        "grassmann_heatmap",
    ):
        svg = social_dir / f"{stem}.svg"
        png = social_dir / f"{stem}.png"
        assert svg.is_file()
        assert png.is_file()
        svg_text = svg.read_text(encoding="utf-8")
        assert "<svg" in svg_text
        cleaned_svg = svg_text.replace("http://www.w3.org/2000/svg", "")
        assert "http://" not in cleaned_svg and "https://" not in cleaned_svg
        assert png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")

    svg_roof_text = (social_dir / "roofline_l4_a100.svg").read_text(encoding="utf-8")
    assert 'stroke-dasharray="10 6"' in svg_roof_text
    assert 'stroke-dasharray="3 5"' in svg_roof_text
    assert "A30 (solid)" in svg_roof_text

    vid_manifest = record_studio_arena_mp4(
        out_path=social_dir / "molora_arena_60fps.mp4",
        dry_run=True,
    )
    assert vid_manifest["dry_run"] is True
    assert vid_manifest["target_fps"] == 60
    manifest_file = Path(f"{social_dir / 'molora_arena_60fps.mp4'}.manifest.json")
    assert manifest_file.is_file()
    parsed = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert parsed["token_count"] >= 20


def test_static_merge_numpy_matches_pure_python(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("numpy")
    import random

    from recipes.molora_knots_benchmark import eval_4arm

    rng = random.Random(7)
    mats = [[[rng.uniform(-1.0, 1.0) for _ in range(9)] for _ in range(6)] for _ in range(4)]
    for mode in ("peft_linear", "peft_ties"):
        fast = eval_4arm.combine_padded_matrices(mats, mode=mode, ties_density=0.5)
        monkeypatch.setattr(eval_4arm, "_optional_numpy", lambda: None)
        slow = eval_4arm.combine_padded_matrices(mats, mode=mode, ties_density=0.5)
        monkeypatch.undo()
        for row_fast, row_slow in zip(fast, slow, strict=True):
            for val_fast, val_slow in zip(row_fast, row_slow, strict=True):
                assert abs(val_fast - val_slow) < 1e-9


def test_balanced_json_scorer_chatml_and_exact_peft_linear_svd(tmp_path: Path) -> None:
    """Verify balanced-brace JSON scanner, ChatML formatting, and exact SVD peft_linear."""
    from recipes.molora_knots_benchmark.corpora import (
        CompositionalPrompt,
        evaluate_compositional_completion,
        evaluate_single_domain_completion,
        extract_balanced_json_objects,
        format_instruction_prompt,
        load_domain_corpus,
        load_study_config,
    )
    from recipes.molora_knots_benchmark.eval_4arm import (
        export_static_baseline_adapter,
        rescore_eval_checkpoint,
    )

    from loraspec.knots.aligner import matmul_matrices

    # 1. Config defaults match hardened v1.0.0 recipe parameters
    cfg = load_study_config()
    assert cfg.evaluation.use_gks is False
    assert cfg.evaluation.knots_target_rank == 48
    assert cfg.evaluation.molora_temperature == pytest.approx(0.05)
    assert cfg.evaluation.max_new_tokens == 384
    rust_spec = next(a for a in cfg.adapters if a.adapter_id == "rust-lora")
    assert rust_spec.learning_rate == pytest.approx(1.0e-4)
    assert rust_spec.train_steps == 160

    # 2. Balanced-brace JSON scanner handles preceding Rust `{...}` blocks & rejects `{}` formatters
    mixed_code_and_json = (
        "pub fn run() -> Result<(), String> {\n"
        '    let q = "SELECT id FROM t WHERE active = true GROUP BY id";\n'
        '    println!("{}", q);\n'
        "    Ok(())\n"
        "}\n"
        'Output JSON:\n{\n  "record_id" : "rec_24",\n  "adapter_id" : "sql-lora",\n'
        '  "rank" : 8,\n  "healthy" : true\n}\n'
    )
    objs = extract_balanced_json_objects(mixed_code_and_json)
    assert any(o.get("adapter_id") == "sql-lora" for o in objs)

    _, json_eval = load_domain_corpus("json", use_hf=False)
    sample_24 = json_eval[0]
    assert evaluate_single_domain_completion(sample_24, mixed_code_and_json) is True
    # Wrong key ("adapter" instead of "adapter_id") or string bool ("true") is rejected
    assert (
        evaluate_single_domain_completion(
            sample_24, '{"record_id":"rec_24","adapter":"sql-lora","rank":8,"healthy":true}'
        )
        is False
    )
    assert (
        evaluate_single_domain_completion(
            sample_24, '{"record_id":"rec_24","adapter_id":"sql-lora","rank":8,"healthy":"true"}'
        )
        is False
    )

    comp = CompositionalPrompt(
        prompt_id="comp_01",
        domains=("rust", "sql", "json"),
        prompt="test",
        required_markers={
            "rust": ("fn ", "Result<"),
            "sql": ("SELECT", "FROM", "GROUP BY"),
            "json": ("{", '":'),
        },
    )
    assert evaluate_compositional_completion(comp, mixed_code_and_json) is True
    # Rust `println!("{}", q)` alone without real JSON key-value dict must NOT false-pass
    rust_only = (
        'pub fn run() -> Result<(), String> { let q = "SELECT id FROM t GROUP BY id"; '
        'println!("{}", q); Ok(()) }'
    )
    assert evaluate_compositional_completion(comp, rust_only) is False
    comp_strict_json = CompositionalPrompt(
        prompt_id="comp_strict",
        domains=("rust", "sql", "json"),
        prompt="test",
        required_markers={
            "rust": ("fn ", "Result<"),
            "sql": ("SELECT", "FROM", "GROUP BY"),
            "json": ('"missing_key"',),
        },
    )
    assert evaluate_compositional_completion(comp_strict_json, mixed_code_and_json) is False

    # 3. ChatML template formatting with fallback for base/mock tokenizers
    class _ChatTok:
        chat_template = "{% for m in messages %}{{ m.content }}{% endfor %}"

        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            *,
            tokenize: bool = False,
            add_generation_prompt: bool = True,
        ) -> str:
            _ = tokenize, add_generation_prompt
            return f"<|im_start|>user\n{messages[0]['content']}<|im_end|>\n<|im_start|>assistant\n"

    assert "<|im_start|>user\nhello<|im_end|>" in format_instruction_prompt(_ChatTok(), "hello")
    assert "### Instruction:\nhello" in format_instruction_prompt(object(), "hello")

    # 4. Exact SVD rank-r truncation for `peft_linear` (no 1/K^2 factor attenuation)
    prep_dir = tmp_path / "lin_adapters"
    prepare_domain_adapters(
        out_dir=prep_dir,
        backend="mock",
        smoke=True,
        hardware="local_cpu",
        only_adapters=["sql-lora", "math-lora"],
        use_hf_datasets=False,
    )
    a1 = load_peft_adapter(prep_dir / "sql-lora")
    a2 = load_peft_adapter(prep_dir / "math-lora")
    lin_dir = export_static_baseline_adapter(
        [a1, a2], out_dir=tmp_path / "lin_out", mode="peft_linear", target_rank=32, ties_density=0.5
    )
    merged_lin = load_peft_adapter(lin_dir)
    lname = next(iter(merged_lin.layer_factors))
    a_m, b_m = merged_lin.layer_factors[lname]
    dw_merged = matmul_matrices(b_m, a_m)
    a1_l, b1_l = a1.layer_factors[lname]
    a2_l, b2_l = a2.layer_factors[lname]
    dw_exact = [
        [0.5 * (a1.spec.scaling * v1 + a2.spec.scaling * v2) for v1, v2 in zip(r1, r2, strict=True)]
        for r1, r2 in zip(matmul_matrices(b1_l, a1_l), matmul_matrices(b2_l, a2_l), strict=True)
    ]
    max_diff = max(
        abs(x - y)
        for rm, re_row in zip(dw_merged, dw_exact, strict=True)
        for x, y in zip(rm, re_row, strict=True)
    )
    # BF16 storage quantization tolerance (~1e-2) vs 1/K^2=0.25x attenuation bug (~0.5+ error)
    assert max_diff < 2e-2

    # Disjoint target_modules scale `peft_linear` by 1/K (len(task_loaded)), not 1/participating
    from loraspec.inspect.safetensors_reader import LoadedLoRAWeights

    only_layer = next(iter(a1.layer_factors))
    a1_single = LoadedLoRAWeights(
        spec=a1.spec.model_copy(
            update={"layers": [ls for ls in a1.spec.layers if ls.layer_name == only_layer]}
        ),
        layer_factors={only_layer: a1.layer_factors[only_layer]},
    )
    other_layer = next(ln for ln in a2.layer_factors if ln != only_layer)
    a2_disjoint = LoadedLoRAWeights(
        spec=a2.spec.model_copy(
            update={"layers": [ls for ls in a2.spec.layers if ls.layer_name == other_layer]}
        ),
        layer_factors={other_layer: a2.layer_factors[other_layer]},
    )
    disjoint_dir = export_static_baseline_adapter(
        [a1_single, a2_disjoint],
        out_dir=tmp_path / "lin_disjoint",
        mode="peft_linear",
        target_rank=32,
        ties_density=0.5,
    )
    merged_disjoint = load_peft_adapter(disjoint_dir)
    ad_m, bd_m = merged_disjoint.layer_factors[only_layer]
    dw_disjoint = matmul_matrices(bd_m, ad_m)
    dw_half = [[0.5 * a1.spec.scaling * v for v in row] for row in matmul_matrices(b1_l, a1_l)]
    disjoint_diff = max(
        abs(x - y)
        for rm, rh in zip(dw_disjoint, dw_half, strict=True)
        for x, y in zip(rm, rh, strict=True)
    )
    assert disjoint_diff < 2e-2

    # 5. CPU checkpoint re-scoring (`rescore_eval_checkpoint`)
    ckpt_file = tmp_path / "eval_progress.jsonl"
    ckpt_file.write_text(
        json.dumps(
            {
                "arm": "knots_ties",
                "task_type": "compositional",
                "sample_id": "comp_01",
                "domain": "rust+sql+json",
                "passed": False,
                "ttft_ms": 20.0,
                "itl_ms": 10.0,
                "purity": 0.0,
                "entropy": 0.0,
                "completion": mixed_code_and_json,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    sum_file = tmp_path / "ablation_summary.json"
    sum_file.write_text(json.dumps({"arm_metrics": {"knots_ties": {}}}), encoding="utf-8")
    rescored = rescore_eval_checkpoint(ckpt_file, ablation_summary_path=sum_file)
    assert rescored["arm_metrics"]["knots_ties"]["compositional_pass_at_1"] == 1.0
