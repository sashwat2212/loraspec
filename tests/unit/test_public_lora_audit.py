"""Offline unit tests for the $0 public Hugging Face Hub LoRA audit report generator."""

from __future__ import annotations

from scripts.run_public_lora_audit import render_public_audit_markdown


def test_render_public_audit_markdown_summarizes_ecosystem_and_cohort() -> None:
    records = [
        {
            "repo_id": "predibase/magicoder",
            "ecosystem": "predibase_lora_land",
            "pinned_sha": "abcdef1234567890",
            "downloads": 5000,
            "likes": 42,
            "weights_size_mb": 12.5,
            "base_model": "mistralai/Mistral-7B-v0.1",
            "rank": 8,
            "lora_alpha": 16.0,
            "use_rslora": False,
            "use_dora": False,
            "num_layers": 64,
            "target_modules": ["q_proj", "v_proj"],
            "weights_sha256": "0123456789abcdef",
            "mean_effective_rank": 1.4,
            "mean_rank_utilization": 0.175,
            "min_rank_utilization": 0.11,
            "max_spectral_norm": 1.25,
            "grade": "C",
            "merge_risk_score": 28.5,
            "rules_triggered": ["RULE-CONF-003", "RULE-SPEC-002"],
            "num_findings": 2,
        },
        {
            "repo_id": "community/qwen-sql-lora",
            "ecosystem": "hf_community",
            "pinned_sha": "9988776655443322",
            "downloads": 1200,
            "likes": 15,
            "weights_size_mb": 24.0,
            "base_model": "Qwen/Qwen2.5-7B-Instruct",
            "rank": 16,
            "lora_alpha": 32.0,
            "use_rslora": False,
            "use_dora": False,
            "num_layers": 196,
            "target_modules": [
                "down_proj",
                "gate_proj",
                "k_proj",
                "o_proj",
                "q_proj",
                "up_proj",
                "v_proj",
            ],
            "weights_sha256": "fedcba9876543210",
            "mean_effective_rank": 9.6,
            "mean_rank_utilization": 0.60,
            "min_rank_utilization": 0.45,
            "max_spectral_norm": 0.92,
            "grade": "A",
            "merge_risk_score": 0.0,
            "rules_triggered": [],
            "num_findings": 0,
        },
    ]
    cohort = {
        "cohort_name": "Predibase LoRA Land (Mistral-7B-v0.1 6-Task Fleet)",
        "base_model": "mistralai/Mistral-7B-v0.1",
        "num_adapters": 6,
        "adapter_ids": ["magicoder", "gsm8k", "wikisql", "legal", "customer_support", "pubmedqa"],
        "grade": "D",
        "merge_risk_score": 41.2,
        "max_chordal_similarity": 0.6123,
        "max_collision_pair": "magicoder vs gsm8k",
        "max_collision_layer": "model.layers.12.self_attn.q_proj",
        "spec_004_pairs": 7,
        "knots_target_rank": 16,
        "knots_energy_retained": 0.9312,
        "knots_rmse": 0.000412,
        "knots_sign_conflict_reduction_pct": 14.5,
        "html_card_relpath": "cards/predibase_lora_land_cohort.html",
    }

    md = render_public_audit_markdown(
        records=records,
        cohort_summary=cohort,
        generated_utc="2026-12-03T12:00:00+00:00",
        elapsed_seconds=18.4,
    )
    assert "Total Public PEFT LoRAs Audited**: **2**" in md
    assert "`predibase/magicoder`" in md
    assert "`RULE-CONF-003`" in md
    assert "`RULE-SPEC-002`" in md
    assert "Grade D" in md
    assert "0.6123" in md
    assert "cards/predibase_lora_land_cohort.html" in md
