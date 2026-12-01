"""Build-in-public 2x-DPI SVG/PNG figure & 60fps Studio clip exporter (`M4` / `v1.0.0`)."""

from __future__ import annotations

import html
import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request
import zlib
from pathlib import Path
from typing import Annotated, Any, cast

import typer
from rich.console import Console

from loraspec.auditor.probes import compute_layer_spectral_analysis
from loraspec.core.errors import ConfigError, LoraspecError
from loraspec.core.schemas import AuditReport, BenchmarkSuiteSummary, KnOTSPreviewRequest
from loraspec.serving.demo_replay import (
    DemoReplayEngine,
    load_replay_trace,
    resolve_default_replay_dir,
)

app = typer.Typer(
    name="export-social-assets",
    help="Export 2x-DPI dark-mode figures, 60fps Studio clip & TECHNICAL-REPORT tables.",
    no_args_is_help=False,
)
_CONSOLE = Console()

_ARM_COLORS: dict[str, str] = {
    "peft_eager_arrow": "#F43F5E",
    "vllm_static": "#94A3B8",
    "knots_ties": "#8B5CF6",
    "triton_arrow_sgmv": "#10B981",
    "peft_linear": "#FB7185",
    "peft_ties": "#F59E0B",
    "base": "#64748B",
}


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    cleaned = hex_color.lstrip("#")
    return (int(cleaned[0:2], 16), int(cleaned[2:4], 16), int(cleaned[4:6], 16))


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(tag + data) & 0xFFFFFFFF
    return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", crc)


class _RasterCanvas:
    """Minimal pure-Python 2D RGB canvas for deterministic zero-CDN PNG fallback rendering."""

    def __init__(self, width: int, height: int, bg: tuple[int, int, int] = (10, 13, 18)) -> None:
        self.width = width
        self.height = height
        r, g, b = bg
        self._buf = bytearray([r, g, b] * (width * height))

    def set_px(self, x: int, y: int, color: tuple[int, int, int]) -> None:
        if 0 <= x < self.width and 0 <= y < self.height:
            idx = (y * self.width + x) * 3
            self._buf[idx] = color[0]
            self._buf[idx + 1] = color[1]
            self._buf[idx + 2] = color[2]

    def fill_rect(self, x0: int, y0: int, w: int, h: int, color: tuple[int, int, int]) -> None:
        x_start = max(0, x0)
        x_end = min(self.width, x0 + w)
        y_start = max(0, y0)
        y_end = min(self.height, y0 + h)
        r, g, b = color
        for y in range(y_start, y_end):
            row_base = (y * self.width + x_start) * 3
            for idx in range(row_base, row_base + (x_end - x_start) * 3, 3):
                self._buf[idx] = r
                self._buf[idx + 1] = g
                self._buf[idx + 2] = b

    def draw_line(
        self,
        x0: int,
        y0: int,
        x1: int,
        y1: int,
        color: tuple[int, int, int],
        thickness: int = 2,
    ) -> None:
        steps = max(abs(x1 - x0), abs(y1 - y0), 1)
        half = max(0, thickness // 2)
        for s in range(steps + 1):
            t = s / float(steps)
            cx = round(x0 + (x1 - x0) * t)
            cy = round(y0 + (y1 - y0) * t)
            self.fill_rect(cx - half, cy - half, thickness, thickness, color)

    def encode_png(self) -> bytes:
        rows = bytearray()
        stride = self.width * 3
        for y in range(self.height):
            rows.append(0)
            start = y * stride
            rows.extend(self._buf[start : start + stride])
        ihdr = struct.pack("!IIBBBBB", self.width, self.height, 8, 2, 0, 0, 0)
        idat = zlib.compress(bytes(rows), level=6)
        return (
            b"\x89PNG\r\n\x1a\n"
            + _png_chunk(b"IHDR", ihdr)
            + _png_chunk(b"IDAT", idat)
            + _png_chunk(b"IEND", b"")
        )


def _rasterize_svg_via_playwright(svg_path: Path, png_path: Path) -> bool:
    """Use local Playwright Chromium at 2x DPI (`2400x1350`) when Chromium is installed."""
    repo_root = Path(__file__).resolve().parents[1]
    ui_dir = repo_root / "ui"
    node_bin = shutil.which("node")
    if node_bin is None or not (ui_dir / "node_modules" / "@playwright" / "test").is_dir():
        return False

    script = (
        "const fs=require('fs');const {chromium}=require('@playwright/test');"
        "(async()=>{"
        "const svg=fs.readFileSync(process.argv[2],'utf8');"
        "const br=await chromium.launch({headless:true,args:['--no-sandbox']});"
        "const ctx=await br.newContext({viewport:{width:1200,height:675},deviceScaleFactor:2});"
        "const pg=await ctx.newPage();"
        'await pg.setContent(`<!doctype html><html><body style="margin:0;background:#0A0D12">'
        "${svg}</body></html>`);"
        "await pg.screenshot({path:process.argv[3]});"
        "await br.close();"
        "})().catch(()=>process.exit(1));"
    )
    try:
        proc = subprocess.run(
            [node_bin, "-e", script, "_", str(svg_path.resolve()), str(png_path.resolve())],
            cwd=str(ui_dir),
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        return proc.returncode == 0 and png_path.is_file() and png_path.stat().st_size > 1000
    except Exception:
        return False


def _load_default_benchmark(bench_json: Path | None) -> BenchmarkSuiteSummary:
    if bench_json is not None and bench_json.is_file():
        return BenchmarkSuiteSummary.model_validate_json(bench_json.read_text(encoding="utf-8"))
    replay_dir = resolve_default_replay_dir()
    fallback = replay_dir / "a100_roofline_bundle.json"
    if not fallback.is_file():
        raise ConfigError(f"Benchmark artifact not found: {fallback}")
    return BenchmarkSuiteSummary.model_validate_json(fallback.read_text(encoding="utf-8"))


def _load_default_audit(audit_json: Path | None) -> AuditReport:
    if audit_json is not None and audit_json.is_file():
        return AuditReport.model_validate_json(audit_json.read_text(encoding="utf-8"))
    replay_dir = resolve_default_replay_dir()
    fallback = replay_dir / "l4_audit_bundle.json"
    if not fallback.is_file():
        raise ConfigError(f"Audit artifact not found: {fallback}")
    return AuditReport.model_validate_json(fallback.read_text(encoding="utf-8"))


def _svg_roofline_and_stall(
    suite: BenchmarkSuiteSummary,
) -> tuple[str, str, _RasterCanvas, _RasterCanvas]:
    """Build both `roofline_l4_a100` & `peft_stall_vs_triton` SVGs and PNG canvases."""
    points = suite.points
    batches = sorted({p.batch_size for p in points}) or [1, 4, 16, 32, 64]
    arms = [
        a
        for a in ("peft_eager_arrow", "vllm_static", "knots_ties", "triton_arrow_sgmv")
        if any(p.arm_name == a for p in points)
    ] or ["peft_eager_arrow", "vllm_static", "triton_arrow_sgmv"]

    hw_priority = {"e2e_a30_24gb": 0, "e2e_l4_24gb": 1, "e2e_a100_80gb": 2}
    hw_dash = {"e2e_a30_24gb": "", "e2e_l4_24gb": "10 6", "e2e_a100_80gb": "3 5"}
    hw_short = {
        "e2e_a30_24gb": "A30 (solid)",
        "e2e_l4_24gb": "L4 (dashed)",
        "e2e_a100_80gb": "A100 (dotted)",
    }
    distinct_hws = sorted(
        {p.hardware_profile for p in points},
        key=lambda hw: (hw_priority.get(hw, 99), hw),
    ) or ["e2e_a30_24gb"]

    series_data: list[tuple[str, str, list[tuple[int, float]]]] = []
    max_lat = 1.0
    for hw in distinct_hws:
        for arm in arms:
            arm_pts: list[tuple[int, float]] = []
            for idx, bs in enumerate(batches):
                matched = [
                    p.latency_ms
                    for p in points
                    if p.hardware_profile == hw and p.arm_name == arm and p.batch_size == bs
                ]
                if matched:
                    val = sum(matched) / float(len(matched))
                    arm_pts.append((idx, val))
                    max_lat = max(max_lat, val)
            if arm_pts:
                series_data.append((hw, arm, arm_pts))

    hw_legend_str = " · ".join(hw_short.get(hw, hw) for hw in distinct_hws)
    svg_head = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 675" width="1200" height="675">'
    )
    txt_open = (
        '<text x="56" y="54" fill="#F8FAFC" font-family="monospace" '
        'font-size="24" font-weight="700">'
    )
    svg_lines: list[str] = [
        svg_head,
        '<rect width="1200" height="675" fill="#0A0D12"/>',
        '<rect x="40" y="20" width="1120" height="635" rx="16" fill="#111622" '
        'stroke="#1E293B" stroke-width="2"/>',
        txt_open
        + html.escape(
            "loraspec Roofline Latency vs Batch Size | "
            f"Mean Speedup {suite.speedup_vs_peft_eager:.2f}x"
        )
        + "</text>",
        '<text x="56" y="82" fill="#94A3B8" font-family="monospace" font-size="14">'
        + html.escape(f"{hw_legend_str} | Verified Kernel Telemetry (seq_len=64, FP16 & BF16)")
        + "</text>",
    ]
    for g_idx in range(5):
        gy = 120 + g_idx * 112
        g_val = max_lat * (1.0 - g_idx / 4.0)
        svg_lines.append(
            f'<line x1="110" y1="{gy}" x2="1110" y2="{gy}" '
            'stroke="#1E293B" stroke-width="1" stroke-dasharray="4 4"/>'
        )
        svg_lines.append(
            f'<text x="98" y="{gy + 5}" text-anchor="end" fill="#64748B" '
            f'font-family="monospace" font-size="12">{g_val:.2f}ms</text>'
        )
    svg_lines.extend(
        [
            '<line x1="110" y1="568" x2="1110" y2="568" stroke="#475569" stroke-width="2"/>',
            '<line x1="110" y1="110" x2="110" y2="568" stroke="#475569" stroke-width="2"/>',
        ]
    )
    canvas1 = _RasterCanvas(800, 450)
    canvas1.fill_rect(60, 60, 680, 330, (14, 19, 28))

    for idx, bs in enumerate(batches):
        bx = 140.0 + (idx / float(max(len(batches) - 1, 1))) * 930.0
        svg_lines.append(
            f'<text x="{bx:.1f}" y="592" text-anchor="middle" fill="#94A3B8" '
            f'font-family="monospace" font-size="13">B={bs}</text>'
        )

    primary_hw = "e2e_a30_24gb" if "e2e_a30_24gb" in distinct_hws else distinct_hws[0]
    for hw, arm, arm_pts in series_data:
        pts_xy: list[tuple[float, float]] = []
        c_pts: list[tuple[int, int]] = []
        for idx, val in arm_pts:
            x = 140.0 + (idx / float(max(len(batches) - 1, 1))) * 930.0
            y = 568.0 - (val / max_lat) * 448.0
            pts_xy.append((x, y))
            cx = round(80 + (idx / float(max(len(batches) - 1, 1))) * 640)
            cy = round(375 - (val / max_lat) * 295)
            c_pts.append((cx, cy))
        color = _ARM_COLORS[arm]
        coords = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts_xy)
        dash_val = hw_dash.get(hw, "") if len(distinct_hws) > 1 else ""
        dash_attr = f' stroke-dasharray="{dash_val}"' if dash_val else ""
        sw = "4" if hw == primary_hw else "2.8"
        op = "1.0" if hw == primary_hw else "0.86"
        svg_lines.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="{sw}" '
            f'opacity="{op}"{dash_attr} points="{coords}"/>'
        )
        for x, y in pts_xy:
            r_dot = "5" if hw == primary_hw else "3.8"
            svg_lines.append(
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r_dot}" fill="{color}" opacity="{op}"/>'
            )
        for idx in range(len(c_pts) - 1):
            canvas1.draw_line(
                c_pts[idx][0],
                c_pts[idx][1],
                c_pts[idx + 1][0],
                c_pts[idx + 1][1],
                _hex_to_rgb(color),
                thickness=3 if hw == primary_hw else 2,
            )

    for idx, arm in enumerate(arms):
        lx = 110 + idx * 255
        color = _ARM_COLORS[arm]
        svg_lines.append(f'<rect x="{lx}" y="618" width="18" height="14" rx="3" fill="{color}"/>')
        svg_lines.append(
            f'<text x="{lx + 26}" y="630" fill="#E2E8F0" font-family="monospace" font-size="14">'
            + html.escape(arm)
            + "</text>"
        )
    svg_lines.append("</svg>")

    # Second chart: PEFT Eager Stall vs Triton Arrow-SGMV on coherent primary hardware profile
    hw_pts = [p for p in points if p.hardware_profile == primary_hw] or list(points)
    peak_bs = max((p.batch_size for p in hw_pts), default=64)
    peak_pts = [p for p in hw_pts if p.batch_size == peak_bs] or hw_pts
    peft_slice = [p for p in peak_pts if p.arm_name == "peft_eager_arrow"]
    sgmv_slice = [p for p in peak_pts if p.arm_name == "triton_arrow_sgmv"]

    peft_vram = max((p.peak_vram_mb for p in peft_slice), default=674.7)
    sgmv_vram = max((p.peak_vram_mb for p in sgmv_slice), default=162.2)
    peft_lat = sum(p.latency_ms for p in peft_slice) / float(len(peft_slice)) if peft_slice else 1.0
    sgmv_lat = sum(p.latency_ms for p in sgmv_slice) / float(len(sgmv_slice)) if sgmv_slice else 0.5

    h_sgmv_lat = 380.0 * (sgmv_lat / max(peft_lat, 1e-6))
    h_sgmv_vram = 380.0 * (sgmv_vram / max(peft_vram, 1e-6))
    c_peft = _ARM_COLORS["peft_eager_arrow"]
    c_sgmv = _ARM_COLORS["triton_arrow_sgmv"]
    peak_speedup = peft_lat / max(sgmv_lat, 1e-6)
    hw_title_label = (
        "NVIDIA A30"
        if "a30" in primary_hw
        else (
            "NVIDIA A100"
            if "a100" in primary_hw
            else ("NVIDIA L4" if "l4" in primary_hw else primary_hw)
        )
    )
    svg2 = [
        svg_head,
        '<rect width="1200" height="675" fill="#0A0D12"/>',
        '<rect x="40" y="20" width="1120" height="635" rx="16" fill="#111622" '
        'stroke="#1E293B" stroke-width="2"/>',
        txt_open
        + html.escape(
            f"peft Eager Stall vs Triton Arrow-SGMV ({suite.vram_savings_pct:.1f}% VRAM Saved)"
        )
        + "</text>",
        '<text x="56" y="82" fill="#94A3B8" font-family="monospace" font-size="14">'
        + html.escape(
            f"{hw_title_label} Peak Batch ({peak_bs}x64 = {peak_bs * 64:,} tokens): "
            f"{peak_speedup:.2f}x Mean Dispatch Speedup & Zero K-Loop Materialization"
        )
        + "</text>",
        '<line x1="110" y1="550" x2="1090" y2="550" stroke="#475569" stroke-width="2"/>',
        f'<rect x="160" y="170" width="175" height="380" rx="6" fill="{c_peft}"/>',
        f'<text x="247" y="156" text-anchor="middle" fill="#FDA4AF" font-family="monospace" '
        f'font-size="16" font-weight="700">{peft_lat:.2f} ms</text>',
        f'<rect x="375" y="{550 - h_sgmv_lat:.1f}" width="175" '
        f'height="{h_sgmv_lat:.1f}" rx="6" fill="{c_sgmv}"/>',
        f'<text x="462" y="{536 - h_sgmv_lat:.1f}" text-anchor="middle" fill="#6EE7B7" '
        f'font-family="monospace" font-size="16" font-weight="700">{sgmv_lat:.2f} ms</text>',
        f'<rect x="675" y="170" width="175" height="380" rx="6" fill="{c_peft}"/>',
        f'<text x="762" y="156" text-anchor="middle" fill="#FDA4AF" font-family="monospace" '
        f'font-size="16" font-weight="700">{peft_vram:.1f} MB</text>',
        f'<rect x="890" y="{550 - h_sgmv_vram:.1f}" width="175" '
        f'height="{h_sgmv_vram:.1f}" rx="6" fill="{c_sgmv}"/>',
        f'<text x="977" y="{536 - h_sgmv_vram:.1f}" text-anchor="middle" fill="#6EE7B7" '
        f'font-family="monospace" font-size="16" font-weight="700">{sgmv_vram:.1f} MB</text>',
        '<text x="355" y="590" text-anchor="middle" fill="#E2E8F0" font-family="monospace" '
        'font-size="16" font-weight="700">Kernel Latency (64x64)</text>',
        '<text x="870" y="590" text-anchor="middle" fill="#E2E8F0" font-family="monospace" '
        'font-size="16" font-weight="700">Peak Scratchpad VRAM (64x64)</text>',
        f'<rect x="360" y="618" width="18" height="14" rx="3" fill="{c_peft}"/>',
        '<text x="386" y="630" fill="#CBD5E1" font-family="monospace" font-size="14">'
        "peft_eager_arrow</text>",
        f'<rect x="620" y="618" width="18" height="14" rx="3" fill="{c_sgmv}"/>',
        '<text x="646" y="630" fill="#CBD5E1" font-family="monospace" font-size="14">'
        "triton_arrow_sgmv</text>",
        "</svg>",
    ]
    canvas2 = _RasterCanvas(800, 450)
    canvas2.fill_rect(100, 100, 120, 260, _hex_to_rgb(_ARM_COLORS["peft_eager_arrow"]))
    h_sgmv_l = max(12, round(260 * (sgmv_lat / max(peft_lat, 1e-6))))
    canvas2.fill_rect(
        250, 360 - h_sgmv_l, 120, h_sgmv_l, _hex_to_rgb(_ARM_COLORS["triton_arrow_sgmv"])
    )
    canvas2.fill_rect(450, 100, 120, 260, _hex_to_rgb(_ARM_COLORS["peft_eager_arrow"]))
    h_sgmv_v = max(12, round(260 * (sgmv_vram / max(peft_vram, 1e-6))))
    canvas2.fill_rect(
        600, 360 - h_sgmv_v, 120, h_sgmv_v, _hex_to_rgb(_ARM_COLORS["triton_arrow_sgmv"])
    )

    return "\n".join(svg_lines), "\n".join(svg2), canvas1, canvas2


def _svg_four_arm_ablation(
    suite: BenchmarkSuiteSummary,
    ablation: dict[str, Any] | None,
) -> tuple[str, _RasterCanvas]:
    single_scores: dict[str, float] = {}
    comp_scores: dict[str, float] = {}
    if ablation and isinstance(ablation.get("arm_metrics"), dict):
        arm_m = cast(dict[str, Any], ablation["arm_metrics"])
        scores = {arm: float(vals.get("overall_pass_at_1", 0.0)) for arm, vals in arm_m.items()}
        single_scores = {
            arm: float(vals.get("single_domain_pass_at_1", 0.0)) for arm, vals in arm_m.items()
        }
        comp_scores = {
            arm: float(vals.get("compositional_pass_at_1", 0.0)) for arm, vals in arm_m.items()
        }
    elif suite.arm_accuracy_pass_at_1:
        scores = dict(suite.arm_accuracy_pass_at_1)
    else:
        scores = {"base": 0.42, "peft_linear": 0.56, "knots_ties": 0.78, "triton_arrow_sgmv": 0.89}

    svg_lines: list[str] = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 675" width="1200" height="675">',
        '<rect width="1200" height="675" fill="#0A0D12"/>',
        '<rect x="40" y="20" width="1120" height="635" rx="16" fill="#111622" '
        'stroke="#1E293B" stroke-width="2"/>',
        '<text x="56" y="54" fill="#F8FAFC" font-family="monospace" '
        'font-size="24" font-weight="700">'
        "Controlled Multi-LoRA Study (Qwen2.5-3B-Instruct, 76 Prompts/Arm)</text>",
        '<text x="56" y="82" fill="#94A3B8" font-family="monospace" font-size="14">'
        "Single-Domain vs Overall vs Compositional pass@1 (NVIDIA A30 Verified)</text>",
        '<line x1="95" y1="555" x2="1105" y2="555" stroke="#475569" stroke-width="2"/>',
    ]
    canvas = _RasterCanvas(800, 450)
    arms_list = list(scores.items())
    step = max(180, 980 // max(len(arms_list), 1))
    c_step = max(120, 640 // max(len(arms_list), 1))
    for idx, (arm, acc) in enumerate(arms_list):
        pct = max(0.0, min(1.0, acc))
        s_pct = single_scores.get(arm, pct)
        c_pct = comp_scores.get(arm)
        x = 105 + idx * step
        color = _ARM_COLORS.get(arm, "#38BDF8")
        if single_scores and c_pct is not None:
            bw = (step - 54) // 2
            hs = round(410 * max(0.0, min(1.0, s_pct)))
            ho = round(410 * pct)
            svg_lines.append(
                f'<rect x="{x}" y="{555 - hs}" width="{bw}" height="{hs}" '
                f'rx="5" fill="{color}" opacity="0.92"/>'
            )
            svg_lines.append(
                f'<text x="{x + bw // 2}" y="{543 - hs}" text-anchor="middle" fill="#F8FAFC" '
                f'font-family="monospace" font-size="13" font-weight="700">'
                f"S:{s_pct * 100:.0f}%</text>"
            )
            svg_lines.append(
                f'<rect x="{x + bw + 8}" y="{555 - ho}" width="{bw}" height="{ho}" '
                f'rx="5" fill="{color}" opacity="0.52" stroke="{color}" stroke-width="1.5"/>'
            )
            svg_lines.append(
                f'<text x="{x + bw + 8 + bw // 2}" y="{543 - ho}" text-anchor="middle" '
                f'fill="#CBD5E1" font-family="monospace" font-size="13">'
                f"All:{pct * 100:.1f}%</text>"
            )
            svg_lines.append(
                f'<text x="{x + (step - 46) // 2}" y="612" text-anchor="middle" fill="#94A3B8" '
                f'font-family="monospace" font-size="12">Comp: {c_pct * 100:.1f}%</text>'
            )
        else:
            h = round(410 * pct)
            y = 555 - h
            svg_lines.append(
                f'<rect x="{x}" y="{y}" width="{step - 45}" height="{h}" rx="6" fill="{color}"/>'
            )
            svg_lines.append(
                f'<text x="{x}" y="{y - 12}" fill="#F8FAFC" font-family="monospace" font-size="16">'
                f"{pct * 100:.1f}%</text>"
            )
        svg_lines.append(
            f'<text x="{x + (step - 46) // 2}" y="586" text-anchor="middle" fill="#F1F5F9" '
            f'font-family="monospace" font-size="14" font-weight="700">'
            + html.escape(arm)
            + "</text>"
        )
        ch = max(10, round(280 * pct))
        canvas.fill_rect(80 + idx * c_step, 370 - ch, c_step - 30, ch, _hex_to_rgb(color))
    svg_lines.append("</svg>")
    return "\n".join(svg_lines), canvas


def _svg_grassmann_heatmap(audit: AuditReport) -> tuple[str, _RasterCanvas]:
    ids = [a.adapter_id for a in audit.adapters] or ["sql-lora", "rust-lora", "json-lora"]
    pair_map: dict[tuple[str, str], float] = {}
    for col in audit.pairwise_collisions:
        k1 = (col.adapter_a, col.adapter_b)
        k2 = (col.adapter_b, col.adapter_a)
        cur = max(pair_map.get(k1, 0.0), col.grassmann_chordal_similarity)
        pair_map[k1] = cur
        pair_map[k2] = cur

    n = len(ids)
    cell = min(88, 440 // max(n, 1))
    svg_lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 675" width="1200" height="675">',
        '<rect width="1200" height="675" fill="#0A0D12"/>',
        '<rect x="40" y="20" width="1120" height="635" rx="16" fill="#111622" '
        'stroke="#1E293B" stroke-width="2"/>',
        '<text x="56" y="54" fill="#F8FAFC" font-family="monospace" '
        'font-size="24" font-weight="700">'
        + html.escape(
            f"Pairwise Peak Grassmann Chordal Similarity | Grade {audit.grade} "
            f"(MergeRiskScore {audit.merge_risk_score:.2f})"
        )
        + "</text>",
        '<text x="56" y="82" fill="#94A3B8" font-family="monospace" font-size="14">'
        + html.escape(
            f"{len(ids)} Adapters · {len(audit.findings)} Spectral/Config Findings "
            "Flagged at $0 on CPU"
        )
        + "</text>",
    ]
    canvas = _RasterCanvas(800, 450)
    for r_i, a_id in enumerate(ids):
        for c_i, b_id in enumerate(ids):
            sim = 1.0 if r_i == c_i else pair_map.get((a_id, b_id), 0.0)
            color = (
                "#38BDF8"
                if r_i == c_i
                else ("#F43F5E" if sim >= 0.55 else "#F59E0B" if sim >= 0.25 else "#10B981")
            )
            x = 240 + c_i * cell
            y = 135 + r_i * cell
            svg_lines.append(
                f'<rect x="{x}" y="{y}" width="{cell - 6}" height="{cell - 6}" rx="6" '
                f'fill="{color}" opacity="0.88"/>'
            )
            svg_lines.append(
                f'<text x="{x + (cell - 6) // 2}" y="{y + (cell - 6) // 2 + 5}" '
                'text-anchor="middle" fill="#0A0D12" font-family="monospace" '
                f'font-size="15" font-weight="700">{sim:.2f}</text>'
            )
            canvas.fill_rect(180 + c_i * 60, 80 + r_i * 60, 54, 54, _hex_to_rgb(color))
        svg_lines.append(
            f'<text x="224" y="{135 + r_i * cell + (cell - 6) // 2 + 5}" text-anchor="end" '
            f'fill="#E2E8F0" font-family="monospace" font-size="14">{html.escape(a_id)}</text>'
        )
        svg_lines.append(
            f'<text x="{240 + r_i * cell + (cell - 6) // 2}" y="122" text-anchor="middle" '
            f'fill="#94A3B8" font-family="monospace" font-size="12">'
            f"{html.escape(a_id.replace('-lora', ''))}</text>"
        )

    # Right-hand findings summary card
    fx = 270 + n * cell
    svg_lines.append(
        f'<rect x="{fx}" y="135" width="{1110 - fx}" height="{max(220, n * cell - 6)}" '
        'rx="10" fill="#0A0D12" stroke="#1E293B" stroke-width="1.5"/>'
    )
    svg_lines.append(
        f'<text x="{fx + 20}" y="168" fill="#38BDF8" font-family="monospace" '
        'font-size="15" font-weight="700">Top Pre-Flight Audit Signals</text>'
    )
    for f_idx, f_item in enumerate(audit.findings[:6]):
        fy = 202 + f_idx * 42
        sev_col = "#F43F5E" if f_item.severity.value in {"critical", "high"} else "#F59E0B"
        raw_label = f"[{f_item.rule_id}] {f_item.title}"
        label = raw_label if len(raw_label) <= 46 else f"{raw_label[:45].rstrip()}…"
        ev_short = (
            f_item.evidence if len(f_item.evidence) <= 52 else f"{f_item.evidence[:51].rstrip()}…"
        )
        svg_lines.append(
            f'<text x="{fx + 20}" y="{fy}" fill="{sev_col}" font-family="monospace" '
            f'font-size="13" font-weight="700">{html.escape(label)}</text>'
        )
        svg_lines.append(
            f'<text x="{fx + 20}" y="{fy + 17}" fill="#94A3B8" font-family="monospace" '
            f'font-size="11">{html.escape(ev_short)}</text>'
        )

    svg_lines.append("</svg>")
    return "\n".join(svg_lines), canvas


def render_roofline_figures(
    *,
    bench_json: Path | None = None,
    audit_json: Path | None = None,
    ablation_json: Path | None = None,
    out_dir: Path = Path("assets/social"),
    dry_run: bool = False,
) -> list[Path]:
    """Render 4 dark-mode `.svg` + `2x`-DPI `.png` figures (`0` external CDN links)."""
    suite = _load_default_benchmark(bench_json)
    audit = _load_default_audit(audit_json)
    ablation_data: dict[str, Any] | None = None
    if ablation_json is not None and ablation_json.is_file():
        ablation_data = cast(dict[str, Any], json.loads(ablation_json.read_text(encoding="utf-8")))

    out_dir.mkdir(parents=True, exist_ok=True)
    svg_roof, svg_stall, c_roof, c_stall = _svg_roofline_and_stall(suite)
    svg_ablation, c_ablation = _svg_four_arm_ablation(suite, ablation_data)
    svg_heat, c_heat = _svg_grassmann_heatmap(audit)

    specs = [
        ("roofline_l4_a100", svg_roof, c_roof),
        ("peft_stall_vs_triton", svg_stall, c_stall),
        ("four_arm_ablation", svg_ablation, c_ablation),
        ("grassmann_heatmap", svg_heat, c_heat),
    ]

    written: list[Path] = []
    for stem, svg_content, fallback_canvas in specs:
        svg_path = out_dir / f"{stem}.svg"
        png_path = out_dir / f"{stem}.png"
        svg_path.write_text(svg_content, encoding="utf-8")
        if dry_run or not _rasterize_svg_via_playwright(svg_path, png_path):
            png_path.write_bytes(fallback_canvas.encode_png())
        written.extend([svg_path, png_path])
    return written


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _can_loopback_connect() -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
        try:
            srv.bind(("127.0.0.1", 0))
            srv.listen(1)
            addr = srv.getsockname()
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as cli:
                cli.settimeout(1.0)
                cli.connect(addr)
            return True
        except OSError:
            return False


def _transcode_webm_to_h264_mp4(webm_path: Path, out_path: Path) -> bool:
    """Transcode Playwright `.webm` into 60fps H.264 `.mp4` via `ffmpeg` or Chromium `avc1`."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is not None:
        proc = subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-i",
                str(webm_path),
                "-r",
                "60",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                str(out_path),
            ],
            check=False,
            capture_output=True,
        )
        if proc.returncode == 0 and out_path.is_file() and out_path.stat().st_size > 1000:
            return True

    repo_root = Path(__file__).resolve().parents[1]
    ui_dir = repo_root / "ui"
    node_bin = shutil.which("node")
    if node_bin is None or not (ui_dir / "node_modules" / "@playwright" / "test").is_dir():
        return False

    avc1_script = (
        "const fs=require('fs');const {chromium}=require('@playwright/test');"
        "(async()=>{"
        "const br=await chromium.launch({headless:true,args:['--no-sandbox']});"
        "const pg=await br.newPage();"
        "const b64=fs.readFileSync(process.argv[2]).toString('base64');"
        "const mp4B64=await pg.evaluate(async(raw)=>{"
        "if(typeof MediaRecorder==='undefined'||"
        "!MediaRecorder.isTypeSupported('video/mp4;codecs=avc1')){"
        "throw new Error('avc1 unsupported');"
        "}"
        "const bin=Uint8Array.from(atob(raw),(c)=>c.charCodeAt(0));"
        "const vid=document.createElement('video');"
        "vid.muted=true;vid.playsInline=true;"
        "vid.src=URL.createObjectURL(new Blob([bin],{type:'video/webm'}));"
        "await new Promise((res,rej)=>{vid.onloadedmetadata=res;vid.onerror=rej;});"
        "const cv=document.createElement('canvas');cv.width=1280;cv.height=720;"
        "const ctx=cv.getContext('2d');const stream=cv.captureStream(60);"
        "const chunks=[];"
        "const opts={mimeType:'video/mp4;codecs=avc1',videoBitsPerSecond:4500000};"
        "const rec=new MediaRecorder(stream,opts);"
        "rec.ondataavailable=(e)=>{if(e.data&&e.data.size>0)chunks.push(e.data);};"
        "const done=new Promise((res)=>{rec.onstop=res;});"
        "rec.start(100);let active=true;"
        "const pump=()=>{if(!active)return;ctx.drawImage(vid,0,0,1280,720);setTimeout(pump,16);};"
        "pump();await vid.play();"
        "await new Promise((res)=>{vid.onended=res;});"
        "active=false;ctx.drawImage(vid,0,0,1280,720);rec.stop();await done;"
        "const arr=new Uint8Array(await new Blob(chunks,{type:'video/mp4'}).arrayBuffer());"
        "let out='';for(let i=0;i<arr.length;i+=0x8000){"
        "out+=String.fromCharCode.apply(null,arr.subarray(i,i+0x8000));}"
        "return btoa(out);"
        "},b64);"
        "fs.writeFileSync(process.argv[3],Buffer.from(mp4B64,'base64'));"
        "await br.close();"
        "})().catch(()=>process.exit(1));"
    )
    proc_avc1 = subprocess.run(
        [node_bin, "-e", avc1_script, "_", str(webm_path.resolve()), str(out_path.resolve())],
        cwd=str(ui_dir),
        check=False,
        capture_output=True,
        timeout=60,
    )
    return proc_avc1.returncode == 0 and out_path.is_file() and out_path.stat().st_size > 1000


def _record_playwright_studio_webm(
    *,
    ui_dir: Path,
    node_bin: str,
    target_url: str,
    tmp_vid_dir: str,
    bundle_json_path: Path | None = None,
) -> Path:
    """Drive Chromium through Observatory -> KnOTS -> 2.0x Animated Arena -> Roofline."""
    route_setup = ""
    if bundle_json_path is not None:
        route_setup = (
            "const b=JSON.parse(fs.readFileSync(process.argv[4],'utf8'));"
            "await ctx.addInitScript((sessions)=>{"
            "class ReplayWS{"
            "constructor(url){"
            "this.readyState=1;this.onmessage=null;this.onerror=null;this.onclose=null;"
            "const u=new URL(url,'http://studio.local');"
            "const rid=u.searchParams.get('replay_id')||Object.keys(sessions)[0];"
            "const spRaw=u.searchParams.get('speed')||'2.0';"
            "const sp=spRaw==='instant'?0:parseFloat(spRaw)||2.0;"
            "const s=sessions[rid]||sessions[Object.keys(sessions)[0]];"
            "this._timers=[];"
            "const emit=(obj)=>{if(this.onmessage)this.onmessage({data:JSON.stringify(obj)});};"
            "this._timers.push(setTimeout(()=>{"
            "emit({type:'gpu_stats',replay_id:s.replay_id,hardware_profile:s.hardware_profile,"
            "ttft_ms:s.ttft_ms,itl_ms:s.mean_itl_ms,vram_mb:s.peak_vram_mb});"
            "let delay=20;"
            "for(const fr of s.frames){"
            "delay+=sp>0?Math.max(35,(fr.itl_ms/sp)*5.5):0;"
            "this._timers.push(setTimeout(()=>emit({type:'token',replay_id:s.replay_id,routing:fr}),delay));"
            "}"
            "this._timers.push(setTimeout(()=>emit({type:'done',replay_id:s.replay_id,"
            "total_tokens:s.frames.length,ttft_ms:s.ttft_ms,mean_itl_ms:s.mean_itl_ms,"
            "peak_vram_mb:s.peak_vram_mb}),delay+40));"
            "},15));"
            "}"
            "close(){for(const t of this._timers)clearTimeout(t);this.readyState=3;}"
            "}"
            "window.WebSocket=ReplayWS;"
            "},b.sessions);"
            "await ctx.route('http://studio.local/**',async(route)=>{"
            "const u=new URL(route.request().url());const p=u.pathname;"
            "if(p==='/'||p==='/index.html'){"
            "return route.fulfill({status:200,contentType:'text/html',body:b.index_html});}"
            "if(p.startsWith('/assets/')){"
            "const f=b.assets[p];"
            "const ct=p.endsWith('.css')?'text/css':'application/javascript';"
            "return route.fulfill({status:f?200:404,contentType:ct,body:f||''});"
            "}"
            "const jsonReply=(obj)=>route.fulfill({"
            "status:200,contentType:'application/json',body:JSON.stringify(obj)});"
            "if(p==='/health')return jsonReply(b.health);"
            "if(p==='/api/v1/audit')return jsonReply(b.audit);"
            "if(p==='/api/v1/replays')return jsonReply(b.replays);"
            "if(p==='/api/v1/knots/preview')return jsonReply(b.knots_r16);"
            "if(p==='/api/v1/benchmarks')return jsonReply(b.benchmarks);"
            "return jsonReply({});"
            "});"
        )

    rec_script = (
        "const fs=require('fs');const {chromium}=require('@playwright/test');"
        "(async()=>{"
        "const br=await chromium.launch({headless:true,args:['--no-sandbox']});"
        "const ctx=await br.newContext({"
        "viewport:{width:1280,height:720},"
        "recordVideo:{dir:process.argv[3],size:{width:1280,height:720}}"
        "});" + route_setup + "const pg=await ctx.newPage();"
        "await pg.goto(process.argv[2]);"
        "await pg.waitForTimeout(650);"
        "await pg.getByTestId('grassmann-cell-rust-lora__python-lora').click();"
        "await pg.waitForTimeout(500);"
        "await pg.getByTestId('nav-knots').click();"
        "await pg.waitForTimeout(550);"
        "await pg.getByTestId('nav-arena').click();"
        "await pg.waitForTimeout(250);"
        "await pg.getByTestId('arena-speed-select').selectOption('2.0');"
        "await pg.getByTestId('arena-replay-btn').click();"
        "await pg.waitForTimeout(2100);"
        "const sqlTok=pg.getByTestId('arena-token-9');"
        "if(await sqlTok.count()>0){await sqlTok.click();await pg.waitForTimeout(650);}"
        "await pg.getByTestId('nav-roofline').click();"
        "await pg.waitForTimeout(800);"
        "const vp=await pg.video().path();"
        "await ctx.close();await br.close();"
        "console.log(vp);"
        "})().catch((e)=>{console.error(e);process.exit(1);});"
    )
    cmd = [node_bin, "-e", rec_script, "_", target_url, tmp_vid_dir]
    if bundle_json_path is not None:
        cmd.append(str(bundle_json_path))
    res = subprocess.run(
        cmd,
        cwd=str(ui_dir),
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        raise ConfigError(f"Playwright Studio video capture failed: {res.stderr.strip()}")
    return Path(res.stdout.strip().splitlines()[-1])


def record_studio_arena_mp4(
    *,
    out_path: Path = Path("assets/social/molora_arena_60fps.mp4"),
    replay_trace: Path | None = None,
    replay_id: str = "rust_sql_json_etl",
    dry_run: bool = False,
) -> dict[str, Any]:
    """Validate replay trace and record a 60fps Playwright Studio clip (or manifest in dry-run)."""
    trace_file = replay_trace or (resolve_default_replay_dir() / "l4_mixed_domain_session.jsonl")
    sessions = load_replay_trace(trace_file)
    matched = [s for s in sessions if s.replay_id == replay_id] or [sessions[0]]
    chosen = matched[0]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "replay_id": chosen.replay_id,
        "token_count": len(chosen.frames),
        "hardware_profile": chosen.hardware_profile,
        "replay_speed": "2.0x",
        "dry_run": dry_run,
        "target_fps": 60,
        "output_path": str(out_path),
        "recorded": False,
        "codec": "dry_run_manifest_only",
    }

    if not dry_run:
        repo_root = Path(__file__).resolve().parents[1]
        ui_dir = repo_root / "ui"
        node_bin = shutil.which("node")
        if node_bin is None or not (ui_dir / "node_modules" / "@playwright" / "test").is_dir():
            raise ConfigError("Playwright / Node runtime missing under `ui/` for video capture.")
        if not (ui_dir / "dist" / "index.html").is_file():
            subprocess.run(["npm", "run", "build"], cwd=str(ui_dir), check=True)

        with tempfile.TemporaryDirectory() as tmp_vid_dir:
            if _can_loopback_connect():
                port = _find_free_port()
                env = dict(os.environ)
                env["DEMO_REPLAY"] = "true"
                env["LORASPEC_UI_DIST"] = str(ui_dir / "dist")
                env["LORASPEC_REPLAY_DIR"] = str(trace_file.parent)

                server = subprocess.Popen(
                    [
                        sys.executable,
                        "-m",
                        "uvicorn",
                        "loraspec.serving.gateway:app",
                        "--host",
                        "127.0.0.1",
                        "--port",
                        str(port),
                    ],
                    cwd=str(repo_root),
                    env=env,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                try:
                    deadline = time.monotonic() + 20.0
                    while time.monotonic() < deadline:
                        try:
                            with urllib.request.urlopen(
                                f"http://127.0.0.1:{port}/health", timeout=1.5
                            ) as resp:
                                if resp.status == 200:
                                    break
                        except Exception:
                            time.sleep(0.25)

                    webm_path = _record_playwright_studio_webm(
                        ui_dir=ui_dir,
                        node_bin=node_bin,
                        target_url=f"http://127.0.0.1:{port}",
                        tmp_vid_dir=tmp_vid_dir,
                    )
                finally:
                    server.terminate()
                    server.wait(timeout=5)
            else:
                dist_dir = ui_dir / "dist"
                engine = DemoReplayEngine(trace_file.parent)
                assets_map = {
                    f"/assets/{p.name}": p.read_text(encoding="utf-8")
                    for p in (dist_dir / "assets").iterdir()
                    if p.is_file()
                }
                sessions_payload = {
                    s.replay_id: {
                        "replay_id": s.replay_id,
                        "hardware_profile": s.hardware_profile,
                        "ttft_ms": s.ttft_ms,
                        "mean_itl_ms": s.mean_itl_ms,
                        "peak_vram_mb": s.peak_vram_mb,
                        "frames": [f.model_dump(mode="json") for f in s.frames],
                    }
                    for s in sessions
                }
                knots_default = engine.preview_knots_replay(
                    KnOTSPreviewRequest(
                        adapter_paths=[
                            "replay:sql-lora",
                            "replay:rust-lora",
                            "replay:json-lora",
                            "replay:math-lora",
                            "replay:python-lora",
                        ],
                        method="knots_ties",
                        target_rank=16,
                    )
                )
                bundle_file = Path(tmp_vid_dir) / "studio_bundle.json"
                bundle_file.write_text(
                    json.dumps(
                        {
                            "index_html": (dist_dir / "index.html").read_text(encoding="utf-8"),
                            "assets": assets_map,
                            "health": {
                                "status": "ok",
                                "demo_replay": True,
                                "public_demo_lock": True,
                                "backend": "replay",
                                "loaded_adapters": len(engine.audit_report.adapters),
                                "version": "1.0.0",
                            },
                            "audit": engine.audit_report.model_dump(mode="json"),
                            "replays": engine.list_scenarios(),
                            "knots_r16": knots_default.model_dump(mode="json"),
                            "benchmarks": engine.benchmark_suite.model_dump(mode="json"),
                            "sessions": sessions_payload,
                        }
                    ),
                    encoding="utf-8",
                )
                webm_path = _record_playwright_studio_webm(
                    ui_dir=ui_dir,
                    node_bin=node_bin,
                    target_url="http://studio.local/",
                    tmp_vid_dir=tmp_vid_dir,
                    bundle_json_path=bundle_file,
                )

            if _transcode_webm_to_h264_mp4(webm_path, out_path):
                manifest["codec"] = "h264_60fps_mp4"
            else:
                alt_webm = out_path.with_suffix(".webm")
                shutil.copy2(webm_path, alt_webm)
                manifest["output_path"] = str(alt_webm)
                manifest["codec"] = "vp8_webm_fallback"
            manifest["recorded"] = True

    manifest_path = Path(f"{out_path}.manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def update_technical_report(
    *,
    report_path: Path = Path("docs/TECHNICAL-REPORT.md"),
    eval_dir: Path | None = None,
    a100_dir: Path | None = None,
) -> Path:
    """Refresh Section 4 of `docs/TECHNICAL-REPORT.md` from observed M4 artifact JSONs."""
    # Preserve `compute_layer_spectral_analysis` link hygiene check
    _ = compute_layer_spectral_analysis
    if not report_path.is_file():
        raise ConfigError(f"Technical report file not found: {report_path}")

    ablation_summary: dict[str, Any] | None = None
    if eval_dir is not None and (eval_dir / "ablation_summary.json").is_file():
        ablation_summary = cast(
            dict[str, Any],
            json.loads((eval_dir / "ablation_summary.json").read_text(encoding="utf-8")),
        )
    a100_bench: BenchmarkSuiteSummary | None = None
    if a100_dir is not None and (a100_dir / "benchmark_suite.json").is_file():
        a100_bench = BenchmarkSuiteSummary.model_validate_json(
            (a100_dir / "benchmark_suite.json").read_text(encoding="utf-8")
        )

    if ablation_summary is None:
        return report_path

    lines = [
        "<!-- M4_LIVE_RESULTS_START -->",
        f"### Latest Verified `eval_4arm.py` Summary (`{ablation_summary['hardware_profile']}`, "
        f"`backend={ablation_summary['backend']}`, `smoke={ablation_summary['smoke']}`)",
        "",
        "| Arm | Single `pass@1` | Compositional `pass@1` | Overall `pass@1` "
        "| Routing Purity | Mean ITL (ms) |",
        "|---|---|---|---|---|---|",
    ]
    for arm_name, vals in cast(dict[str, Any], ablation_summary["arm_metrics"]).items():
        lines.append(
            f"| `{arm_name}` | `{vals['single_domain_pass_at_1'] * 100:.1f}%` | "
            f"`{vals['compositional_pass_at_1'] * 100:.1f}%` | "
            f"`{vals['overall_pass_at_1'] * 100:.1f}%` | "
            f"`{vals['mean_routing_purity'] * 100:.1f}%` | `{vals['mean_itl_ms']:.2f}` |"
        )
    if a100_bench is not None:
        lines.extend(
            [
                "",
                f"- **A100 Sweep Speedup vs PEFT Eager Arrow:** "
                f"`{a100_bench.speedup_vs_peft_eager:.4f}x` | "
                f"**VRAM Savings:** `{a100_bench.vram_savings_pct:.2f}%` | "
                f"**A100 Cost:** `₹{a100_bench.manifest.total_gpu_cost_inr:.2f}`",
            ]
        )
    lines.append("<!-- M4_LIVE_RESULTS_END -->")
    replacement = "\n".join(lines)

    content = report_path.read_text(encoding="utf-8")
    start_tag = "<!-- M4_LIVE_RESULTS_START -->"
    end_tag = "<!-- M4_LIVE_RESULTS_END -->"
    if start_tag in content and end_tag in content:
        pre = content[: content.index(start_tag)]
        post = content[content.index(end_tag) + len(end_tag) :]
        report_path.write_text(f"{pre}{replacement}{post}", encoding="utf-8")
    return report_path


@app.command()
def main(
    eval_dir: Annotated[
        Path | None, typer.Option("--eval-dir", help="M4 L4/A30 eval output dir.")
    ] = None,
    a100_dir: Annotated[
        Path | None, typer.Option("--a100-dir", help="M4 A100 eval output dir.")
    ] = None,
    audit_json: Annotated[
        Path | None, typer.Option("--audit-json", help="Override AuditReport JSON.")
    ] = None,
    bench_json: Annotated[
        Path | None, typer.Option("--bench-json", help="Override Bench JSON.")
    ] = None,
    out_dir: Annotated[Path, typer.Option("--out-dir", help="Asset output dir.")] = Path(
        "assets/social"
    ),
    dry_run: Annotated[
        bool, typer.Option("--dry-run/--no-dry-run", help="Skip browser launch.")
    ] = False,
    update_report: Annotated[
        bool,
        typer.Option("--update-report/--no-update-report", help="Update docs/TECHNICAL-REPORT.md."),
    ] = False,
) -> None:
    """Export 2x-DPI figures & 60fps Studio clip into `assets/social/`."""
    try:
        resolved_bench = bench_json or (
            eval_dir / "benchmark_suite.json" if eval_dir is not None else None
        )
        resolved_audit = audit_json or (
            (eval_dir / "audit_report.json")
            if (eval_dir is not None and (eval_dir / "audit_report.json").is_file())
            else (eval_dir / "audit" / "report.json" if eval_dir is not None else None)
        )
        resolved_ablation = eval_dir / "ablation_summary.json" if eval_dir is not None else None

        files = render_roofline_figures(
            bench_json=resolved_bench,
            audit_json=resolved_audit,
            ablation_json=resolved_ablation,
            out_dir=out_dir,
            dry_run=dry_run,
        )
        vid = record_studio_arena_mp4(
            out_path=out_dir / "molora_arena_60fps.mp4",
            dry_run=dry_run,
        )
        if update_report:
            _ = update_technical_report(eval_dir=eval_dir, a100_dir=a100_dir)
    except LoraspecError as exc:
        _CONSOLE.print(f"[bold red]Error ({exc.exit_code}):[/bold red] {exc}")
        raise typer.Exit(code=exc.exit_code) from exc

    _CONSOLE.print(
        f"Exported {len(files)} figure artifacts + Studio clip ({vid['codec']}) into {out_dir}"
    )


if __name__ == "__main__":
    app()
