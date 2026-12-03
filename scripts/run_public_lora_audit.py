"""Reproducible $0 CPU public Hugging Face Hub PEFT LoRA ecosystem audit (`loraspec`)."""

from __future__ import annotations

import json
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, cast

import typer
from rich.console import Console
from rich.table import Table

if __package__ in (None, ""):
    _repo_root = str(Path(__file__).resolve().parents[1])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

from loraspec import __version__
from loraspec.auditor.grading import (
    assign_grade,
    compute_merge_risk_score,
    synthesize_recommendations,
)
from loraspec.auditor.probes import run_spectral_and_collision_audit
from loraspec.core.config import AuditConfig
from loraspec.core.manifest import build_run_manifest
from loraspec.core.schemas import AuditReport
from loraspec.inspect.safetensors_reader import LoadedLoRAWeights, load_peft_adapter
from loraspec.knots.serializer import merge_knots_adapters
from loraspec.reporting.html_renderer import write_certification_html

app = typer.Typer(
    name="run-public-lora-audit",
    help="Audit real public Hugging Face Hub PEFT LoRAs at $0 on CPU.",
    no_args_is_help=False,
)
_CONSOLE = Console()

PREDIBASE_LORA_LAND_REPOS: tuple[str, ...] = (
    "predibase/magicoder",
    "predibase/gsm8k",
    "predibase/wikisql",
    "predibase/legal",
    "predibase/customer_support",
    "predibase/pubmedqa",
    "predibase/conllpp",
    "predibase/hellaswag",
    "predibase/agnews_explained",
    "predibase/cnn",
    "predibase/dbpedia",
    "predibase/drop",
    "predibase/e2e_nlg",
    "predibase/glue_cola",
    "predibase/glue_mnli",
    "predibase/glue_mrpc",
    "predibase/glue_qnli",
    "predibase/glue_qqp",
    "predibase/glue_sst2",
    "predibase/glue_stsb",
    "predibase/glue_wnli",
    "predibase/jigsaw",
    "predibase/tldr",
    "predibase/tldr_content_gen",
    "predibase/viggo",
    "predibase/web_nlg",
    "predibase/covid",
    "predibase/conllpp_explained",
    "predibase/dbpedia_explained",
    "predibase/mnli_explained",
)

COHORT_PAIRWISE_IDS: tuple[str, ...] = (
    "predibase/magicoder",
    "predibase/gsm8k",
    "predibase/wikisql",
    "predibase/legal",
    "predibase/customer_support",
    "predibase/pubmedqa",
)


def _http_get_json(url: str, *, timeout: float = 20.0) -> Any:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": f"loraspec-public-audit/{__version__}"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _download_file(url: str, dest: Path, *, max_bytes: int, timeout: float = 60.0) -> int:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(
        url,
        headers={"User-Agent": f"loraspec-public-audit/{__version__}"},
    )
    total = 0
    with urllib.request.urlopen(req, timeout=timeout) as resp, dest.open("wb") as fh:
        while True:
            chunk = resp.read(262_144)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise ValueError(f"Download exceeded cap ({total} > {max_bytes} bytes)")
            fh.write(chunk)
    return total


def discover_community_peft_repos(
    *,
    limit: int = 12,
    exclude: set[str] | None = None,
) -> list[str]:
    """Discover top-downloaded public PEFT repos on Hugging Face Hub."""
    excluded = exclude or set()
    url = "https://huggingface.co/api/models?filter=peft&sort=downloads&direction=-1&limit=60"
    try:
        items = cast(list[dict[str, Any]], _http_get_json(url, timeout=20.0))
    except (OSError, ValueError, urllib.error.URLError):
        return []

    found: list[str] = []
    for item in items:
        repo_id = str(item.get("id", "")).strip()
        if not repo_id or repo_id in excluded or item.get("private") or item.get("gated"):
            continue
        found.append(repo_id)
        if len(found) >= limit:
            break
    return found


def fetch_hf_peft_adapter(
    repo_id: str,
    cache_root: Path,
    *,
    max_safetensors_mb: float = 120.0,
) -> tuple[Path, dict[str, Any]] | None:
    """Fetch `adapter_config.json` & `adapter_model.safetensors` from a public HF Hub repo."""
    encoded = urllib.parse.quote(repo_id, safe="/")
    meta_url = f"https://huggingface.co/api/models/{encoded}"
    try:
        meta = cast(dict[str, Any], _http_get_json(meta_url, timeout=20.0))
    except (OSError, ValueError, urllib.error.URLError):
        return None

    if meta.get("private") or meta.get("gated"):
        return None

    siblings = cast(list[dict[str, Any]], meta.get("siblings", []))
    filenames = {str(s.get("rfilename", "")) for s in siblings}
    if "adapter_config.json" not in filenames or "adapter_model.safetensors" not in filenames:
        return None

    sha = str(meta.get("sha", "unknown"))
    downloads = int(meta.get("downloads", 0) or 0)
    likes = int(meta.get("likes", 0) or 0)
    safe_dir = cache_root / repo_id.replace("/", "__")
    cfg_path = safe_dir / "adapter_config.json"
    weights_path = safe_dir / "adapter_model.safetensors"
    max_bytes = int(max_safetensors_mb * 1024 * 1024)

    if not cfg_path.is_file() or not weights_path.is_file():
        cfg_url = f"https://huggingface.co/{encoded}/resolve/{sha}/adapter_config.json"
        w_url = f"https://huggingface.co/{encoded}/resolve/{sha}/adapter_model.safetensors"
        try:
            _download_file(cfg_url, cfg_path, max_bytes=2 * 1024 * 1024, timeout=30.0)
            size_bytes = _download_file(w_url, weights_path, max_bytes=max_bytes, timeout=90.0)
        except (OSError, ValueError, urllib.error.URLError):
            shutil.rmtree(safe_dir, ignore_errors=True)
            return None
    else:
        size_bytes = weights_path.stat().st_size

    return safe_dir, {
        "repo_id": repo_id,
        "ecosystem": "predibase_lora_land" if repo_id.startswith("predibase/") else "hf_community",
        "pinned_sha": sha,
        "downloads": downloads,
        "likes": likes,
        "weights_size_mb": round(size_bytes / (1024.0 * 1024.0), 2),
    }


def audit_single_adapter_record(
    loaded: LoadedLoRAWeights,
    hub_meta: dict[str, Any],
    *,
    config: AuditConfig | None = None,
) -> dict[str, Any]:
    """Run Tier 0-1 single-adapter spectral & config probes and summarize key metrics."""
    cfg = config or AuditConfig()
    layer_metrics, collisions, findings = run_spectral_and_collision_audit(
        [loaded], cfg, run_tier1=True
    )
    score = compute_merge_risk_score(
        findings=findings, layer_metrics=layer_metrics, collisions=collisions
    )
    grade = assign_grade(findings=findings, merge_risk_score=score)

    utils = [m.rank_utilization for m in layer_metrics]
    sigmas = [m.spectral_norm for m in layer_metrics]
    mean_util = sum(utils) / float(len(utils)) if utils else 0.0
    min_util = min(utils) if utils else 0.0
    max_sigma = max(sigmas) if sigmas else 0.0
    eff_ranks = [m.effective_stable_rank for m in layer_metrics]
    mean_eff_rank = sum(eff_ranks) / float(len(eff_ranks)) if eff_ranks else 0.0

    rule_ids = sorted({f.rule_id for f in findings})
    return {
        **hub_meta,
        "base_model": loaded.spec.base_model_name_or_path or "unknown",
        "rank": loaded.spec.rank,
        "lora_alpha": loaded.spec.lora_alpha,
        "use_rslora": loaded.spec.use_rslora,
        "use_dora": loaded.spec.use_dora,
        "num_layers": len(loaded.layer_factors),
        "target_modules": sorted(loaded.spec.target_modules),
        "weights_sha256": loaded.spec.weights_sha256[:16],
        "mean_effective_rank": round(mean_eff_rank, 2),
        "mean_rank_utilization": round(mean_util, 4),
        "min_rank_utilization": round(min_util, 4),
        "max_spectral_norm": round(max_sigma, 4),
        "grade": grade,
        "merge_risk_score": round(score, 2),
        "rules_triggered": rule_ids,
        "num_findings": len(findings),
    }


def render_public_audit_markdown(
    *,
    records: Sequence[dict[str, Any]],
    cohort_summary: dict[str, Any] | None,
    generated_utc: str,
    elapsed_seconds: float,
) -> str:
    """Render publication-grade `AUDIT_REPORT.md` matching `dasv` KPI-RES-02 format."""
    total = len(records)
    eco_counts = Counter(str(r["ecosystem"]) for r in records)
    grade_counts = Counter(str(r["grade"]) for r in records)
    rule_adapter_counts: Counter[str] = Counter()
    for r in records:
        for rid in cast(list[str], r["rules_triggered"]):
            rule_adapter_counts[rid] += 1

    mean_util_all = (
        sum(float(r["mean_rank_utilization"]) for r in records) / float(total) if total else 0.0
    )
    collapsed = [r for r in records if "RULE-SPEC-002" in cast(list[str], r["rules_triggered"])]
    attn_only = [r for r in records if "RULE-CONF-003" in cast(list[str], r["rules_triggered"])]
    spiked = [r for r in records if "RULE-SPEC-003" in cast(list[str], r["rules_triggered"])]

    mean_util_pct = mean_util_all * 100.0
    eco_summary = ", ".join(f"{k}: {v}" for k, v in sorted(eco_counts.items()))
    lines: list[str] = [
        "# `loraspec` Public Hugging Face Hub LoRA Ecosystem Audit Report",
        "",
        f"- **Generated UTC**: `{generated_utc}`",
        (
            f"- **Auditor Version**: `loraspec {__version__}` "
            "(NumPy `[spectral]` BLAS/LAPACK CPU path)"
        ),
        f"- **Total Public PEFT LoRAs Audited**: **{total}** ({eco_summary})",
        (
            f"- **Total GPU Spend**: **$0.00 / ₹0.00** "
            f"(100% CPU thin-QR + small-SVD in `{elapsed_seconds:.1f}s`)"
        ),
        (
            f"- **Mean Fleet Rank Utilization ($r_{{\\text{{eff}}}} / r$)**: "
            f"**`{mean_util_pct:.1f}%`**"
        ),
        "",
        "## 1. Ecosystem & Grade Distribution",
        "",
        (
            "| Ecosystem | Adapters | Grades | Mean $r_{\\text{eff}}/r$ "
            "| `RULE-CONF-003` (Attn-Only) | `RULE-SPEC-002` (Rank Collapse) |"
        ),
        "|---|---|---|---|---|---|",
    ]

    for eco in sorted(eco_counts):
        sub = [r for r in records if str(r["ecosystem"]) == eco]
        g_dist = Counter(str(r["grade"]) for r in sub)
        g_str = ", ".join(f"{g}:{c}" for g, c in sorted(g_dist.items()))
        mu = sum(float(r["mean_rank_utilization"]) for r in sub) / float(len(sub))
        c_attn = sum(1 for r in sub if "RULE-CONF-003" in cast(list[str], r["rules_triggered"]))
        c_col = sum(1 for r in sub if "RULE-SPEC-002" in cast(list[str], r["rules_triggered"]))
        lines.append(
            f"| `{eco}` | {len(sub)} | {g_str} | `{mu * 100.0:.1f}%` "
            f"| {c_attn}/{len(sub)} ({100.0 * c_attn / len(sub):.1f}%) "
            f"| {c_col}/{len(sub)} ({100.0 * c_col / len(sub):.1f}%) |"
        )

    lines.extend(
        [
            "",
            "## 2. Rule Prevalence Across All Audited Public LoRAs",
            "",
            "| Rule ID | Meaning | Unique Adapters Affected | % of Ecosystem |",
            "|---|---|---|---|",
        ]
    )

    rule_desc = {
        "RULE-CONF-001": "Base model / dtype metadata mismatch or missing base model",
        "RULE-CONF-002": "Missing or invalid `adapter_config.json`",
        "RULE-CONF-003": "Attention-only LoRA (missing MLP `gate/up/down_proj` adaptation)",
        "RULE-CONF-004": "Heterogeneous rank / rsLoRA scaling mix",
        "RULE-SPEC-001": "Dead / near-zero layer norm",
        "RULE-SPEC-002": "Severe rank collapse ($r_{\\text{eff}}/r < 0.20$)",
        "RULE-SPEC-003": "Spectral norm spike / top-1 singular value dominance",
        "RULE-SPEC-004": "High pairwise Grassmann subspace collision",
    }
    for rid, cnt in rule_adapter_counts.most_common():
        pct = 100.0 * float(cnt) / float(max(total, 1))
        lines.append(
            f"| `{rid}` | {rule_desc.get(rid, 'Spectral/config probe')} "
            f"| {cnt} / {total} | **{pct:.1f}%** |"
        )

    if not rule_adapter_counts:
        lines.append("| *(none)* | Zero findings across audited fleet | 0 | 0.0% |")

    denom = max(total, 1)
    attn_pct = 100.0 * len(attn_only) / denom
    col_pct = 100.0 * len(collapsed) / denom
    spike_pct = 100.0 * len(spiked) / denom
    grades_str = ", ".join(f"`{g}:{c}`" for g, c in sorted(grade_counts.items()))
    lines.extend(
        [
            "",
            (
                f"- **Headline Ecosystem Findings**: `{len(attn_only)}/{total}` "
                f"(`{attn_pct:.1f}%`) public LoRAs omit MLP projections (`RULE-CONF-003`), "
                f"`{len(collapsed)}/{total}` (`{col_pct:.1f}%`) exhibit severe rank collapse "
                f"(`RULE-SPEC-002`), and `{len(spiked)}/{total}` (`{spike_pct:.1f}%`) show "
                f"singular-value spikes (`RULE-SPEC-003`). Grade totals: {grades_str}."
            ),
        ]
    )

    if cohort_summary is not None:
        c_name = cohort_summary["cohort_name"]
        c_num = cohort_summary["num_adapters"]
        c_base = cohort_summary["base_model"]
        c_grade = cohort_summary["grade"]
        c_risk = float(cohort_summary["merge_risk_score"])
        c_sim = float(cohort_summary["max_chordal_similarity"])
        c_pair = cohort_summary["max_collision_pair"]
        c_layer = cohort_summary["max_collision_layer"]
        c_spec4 = cohort_summary["spec_004_pairs"]
        c_kr = cohort_summary["knots_target_rank"]
        c_ke = float(cohort_summary["knots_energy_retained"]) * 100.0
        c_krmse = float(cohort_summary["knots_rmse"])
        c_ksc = float(cohort_summary["knots_sign_conflict_reduction_pct"])
        c_card = cohort_summary["html_card_relpath"]
        lines.extend(
            [
                "",
                "## 3. Multi-Adapter Pairwise Grassmann Collision & `KnOTS` Alignment Cohort",
                "",
                f"- **Cohort**: `{c_name}` (`{c_num}` adapters sharing `{c_base}`)",
                (
                    f"- **Fleet Certification Grade**: **`Grade {c_grade}`** "
                    f"(`MergeRiskScore = {c_risk:.2f}/100.0`)"
                ),
                (
                    f"- **Peak Pairwise Grassmann Chordal Similarity**: "
                    f"**`{c_sim:.4f}`** (`{c_pair}` on `{c_layer}`)"
                ),
                f"- **Pairwise `RULE-SPEC-004` Collisions Flagged**: **`{c_spec4}`** pairs",
                (
                    f"- **`KnOTS` Joint-SVD Alignment (`knots_ties`, "
                    f"$r_{{\\text{{out}}}}={c_kr}$)**: Retained **`{c_ke:.2f}%`** spectral "
                    f"energy, RMSE **`{c_krmse:.6f}`**, sign-conflict change **`{c_ksc:+.2f}%`**"
                ),
                f"- **Offline HTML Certification Card**: `{c_card}`",
            ]
        )

    lines.extend(
        [
            "",
            "## 4. Per-Adapter Pinned Audit Ledger (Sorted by Lowest Rank Utilization)",
            "",
            (
                "| Repo ID | Pinned SHA | Base Model | Rank ($r$) | Mean $r_{\\text{eff}}$ "
                "| Util ($r_{\\text{eff}}/r$) | Layers | Grade | Rules |"
            ),
            "|---|---|---|---:|---:|---:|---:|---|---|",
        ]
    )

    sorted_recs = sorted(records, key=lambda item: float(item["mean_rank_utilization"]))
    for r in sorted_recs:
        rules_str = ", ".join(f"`{x}`" for x in cast(list[str], r["rules_triggered"])) or "—"
        base_short = str(r["base_model"]).split("/")[-1]
        lines.append(
            f"| `{r['repo_id']}` | `{str(r['pinned_sha'])[:10]}` | `{base_short}` "
            f"| {r['rank']} | {float(r['mean_effective_rank']):.2f} "
            f"| `{float(r['mean_rank_utilization']) * 100.0:.1f}%` | {r['num_layers']} "
            f"| **{r['grade']}** | {rules_str} |"
        )

    lines.extend(
        [
            "",
            "## 5. Methodology & Reproducibility",
            "",
            (
                "- Every adapter was downloaded strictly from public Hugging Face Hub "
                "repositories at pinned commit SHAs, parsed with `loraspec`'s zero-pickle "
                "binary `.safetensors` reader, and audited on CPU via factorized thin-QR + "
                "$r \\times r$ SVD (`0` dense $d_{\\text{out}} \\times d_{\\text{in}}$ "
                "materializations)."
            ),
            (
                "- Raw `.safetensors` weights are cached ephemerally in `/tmp` and never "
                "committed to Git; only JSON receipts, this Markdown report, and the offline "
                "HTML Certification Card are persisted under `results/public_lora_audit/`."
            ),
            (
                "- Reproduce locally at `$0`: "
                "`uv run --extra spectral python scripts/run_public_lora_audit.py "
                "--out-dir results/public_lora_audit`"
            ),
            "",
        ]
    )
    return "\n".join(lines)


@app.command()
def main(
    out_dir: Annotated[
        Path, typer.Option("--out-dir", help="Output directory for report & HTML card.")
    ] = Path("results/public_lora_audit"),
    cache_dir: Annotated[
        Path, typer.Option("--cache-dir", help="Temporary download cache for .safetensors.")
    ] = Path("/tmp/loraspec-public-hub-audit"),
    max_adapters: Annotated[
        int, typer.Option("--max-adapters", help="Maximum total public LoRAs to audit.")
    ] = 36,
    community_limit: Annotated[
        int, typer.Option("--community-limit", help="Extra top-downloaded community PEFT repos.")
    ] = 10,
    max_safetensors_mb: Annotated[
        float, typer.Option("--max-safetensors-mb", help="Per-adapter .safetensors size cap (MB).")
    ] = 120.0,
    cleanup: Annotated[
        bool, typer.Option("--cleanup/--no-cleanup", help="Delete cached weights after audit.")
    ] = True,
) -> None:
    """Download, audit, and report on real public Hugging Face Hub PEFT LoRAs at $0 CPU."""
    t_start = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cards_dir = out_dir / "cards"
    cards_dir.mkdir(parents=True, exist_ok=True)

    candidates: list[str] = list(PREDIBASE_LORA_LAND_REPOS)
    if community_limit > 0:
        extra = discover_community_peft_repos(
            limit=community_limit * 2,
            exclude=set(candidates),
        )
        candidates.extend(extra)

    records: list[dict[str, Any]] = []
    cohort_loaded: list[LoadedLoRAWeights] = []
    audit_cfg = AuditConfig()

    for repo_id in candidates:
        if len(records) >= max_adapters:
            break
        fetched = fetch_hf_peft_adapter(
            repo_id,
            cache_dir,
            max_safetensors_mb=max_safetensors_mb,
        )
        if fetched is None:
            continue
        adapter_dir, hub_meta = fetched
        try:
            loaded = load_peft_adapter(adapter_dir)
        except Exception as exc:  # noqa: BLE001
            _CONSOLE.print(f"[yellow]Skipping `{repo_id}` (parse error: {exc})[/yellow]")
            continue

        rec = audit_single_adapter_record(loaded, hub_meta, config=audit_cfg)
        records.append(rec)
        _CONSOLE.print(
            f"[green]✓[/green] {len(records):02d}/{max_adapters} `{repo_id}` "
            f"| r={rec['rank']} | util={float(rec['mean_rank_utilization']) * 100.0:.1f}% "
            f"| Grade {rec['grade']} | rules={rec['rules_triggered']}"
        )
        if repo_id in COHORT_PAIRWISE_IDS:
            # Tag adapter_id cleanly with repo suffix for readable Grassmann heatmaps
            short_id = repo_id.split("/")[-1]
            renamed = LoadedLoRAWeights(
                spec=loaded.spec.model_copy(update={"adapter_id": short_id}),
                layer_factors=loaded.layer_factors,
            )
            cohort_loaded.append(renamed)

    cohort_summary: dict[str, Any] | None = None
    if len(cohort_loaded) >= 2:
        _CONSOLE.print(
            f"[cyan]Running pairwise Grassmann & KnOTS cohort audit on {len(cohort_loaded)} "
            "Predibase LoRA Land adapters...[/cyan]"
        )
        l_metrics, collisions, findings = run_spectral_and_collision_audit(
            cohort_loaded, audit_cfg, run_tier1=True
        )
        score = compute_merge_risk_score(
            findings=findings, layer_metrics=l_metrics, collisions=collisions
        )
        grade = assign_grade(findings=findings, merge_risk_score=score)
        recs_policy = synthesize_recommendations(
            findings=findings,
            collisions=collisions,
        )

        # Compute factorized KnOTS merge summary into ephemeral tmp dir
        knots_tmp = cache_dir / "_knots_cohort_tmp"
        knots_rank = max(item.spec.rank for item in cohort_loaded) * 2
        knots_summary, _ = merge_knots_adapters(
            cohort_loaded,
            out_dir=knots_tmp,
            method="knots_ties",
            target_rank=knots_rank,
            ties_density=0.50,
            dtype="BF16",
            rng_seed=42,
        )

        manifest = build_run_manifest(
            adapter_sha256s={
                item.spec.adapter_id: item.spec.weights_sha256 for item in cohort_loaded
            },
            cli_args=["run_public_lora_audit.py", "--cohort=predibase_lora_land"],
            rng_seed=42,
            total_gpu_cost_inr=0.0,
        )
        cohort_report = AuditReport(
            manifest=manifest,
            adapters=[item.spec for item in cohort_loaded],
            layer_metrics=l_metrics,
            pairwise_collisions=collisions,
            findings=findings,
            merge_risk_score=score,
            grade=grade,
            recommendations=recs_policy,
            knots_summary=knots_summary,
        )
        card_path = cards_dir / "predibase_lora_land_cohort.html"
        write_certification_html(cohort_report, card_path)

        max_col = (
            max(collisions, key=lambda c: c.grassmann_chordal_similarity) if collisions else None
        )
        spec_004_pairs = sum(1 for f in findings if f.rule_id == "RULE-SPEC-004")
        cohort_summary = {
            "cohort_name": "Predibase LoRA Land (Mistral-7B-v0.1 6-Task Fleet)",
            "base_model": cohort_loaded[0].spec.base_model_name_or_path
            or "mistralai/Mistral-7B-v0.1",
            "num_adapters": len(cohort_loaded),
            "adapter_ids": [item.spec.adapter_id for item in cohort_loaded],
            "grade": grade,
            "merge_risk_score": round(score, 2),
            "max_chordal_similarity": round(
                max_col.grassmann_chordal_similarity if max_col else 0.0, 4
            ),
            "max_collision_pair": (
                f"{max_col.adapter_a} vs {max_col.adapter_b}" if max_col else "none"
            ),
            "max_collision_layer": max_col.layer_name if max_col else "none",
            "spec_004_pairs": spec_004_pairs,
            "knots_target_rank": knots_rank,
            "knots_energy_retained": round(knots_summary.energy_retained, 6),
            "knots_rmse": round(knots_summary.mean_reconstruction_rmse, 6),
            "knots_sign_conflict_reduction_pct": round(
                knots_summary.sign_conflict_reduction_pct, 2
            ),
            "html_card_relpath": "cards/predibase_lora_land_cohort.html",
        }

    elapsed = time.perf_counter() - t_start
    generated_utc = datetime.now(tz=UTC).isoformat()

    payload = {
        "generated_utc": generated_utc,
        "loraspec_version": __version__,
        "elapsed_seconds": round(elapsed, 2),
        "total_gpu_cost_inr": 0.0,
        "total_adapters": len(records),
        "cohort_summary": cohort_summary,
        "adapters": records,
    }
    (out_dir / "summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    md_text = render_public_audit_markdown(
        records=records,
        cohort_summary=cohort_summary,
        generated_utc=generated_utc,
        elapsed_seconds=elapsed,
    )
    (out_dir / "AUDIT_REPORT.md").write_text(md_text, encoding="utf-8")

    if cleanup:
        shutil.rmtree(cache_dir, ignore_errors=True)

    table = Table(title=f"Public HF Hub LoRA Audit Complete ({len(records)} adapters, $0 CPU)")
    table.add_column("Metric")
    table.add_column("Value")
    table.add_row("Audited Public LoRAs", str(len(records)))
    table.add_row("Elapsed CPU Time", f"{elapsed:.1f}s")
    table.add_row("Output Report", str(out_dir / "AUDIT_REPORT.md"))
    if cohort_summary is not None:
        table.add_row(
            "Predibase Cohort Grade",
            f"Grade {cohort_summary['grade']} (risk={cohort_summary['merge_risk_score']})",
        )
    _CONSOLE.print(table)


if __name__ == "__main__":
    app()
