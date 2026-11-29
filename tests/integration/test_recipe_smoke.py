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
