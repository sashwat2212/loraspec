import React, { useEffect, useMemo, useState } from "react";
import { fetchBenchmarks } from "../api/client";
import type { BenchmarkSuiteSummary } from "../types/telemetry";

const ARM_COLORS: Record<string, string> = {
  peft_eager_arrow: "#F43F5E",
  vllm_static: "#94A3B8",
  base: "#64748B",
  peft_linear: "#FB7185",
  peft_ties: "#F59E0B",
  knots_ties: "#8B5CF6",
  triton_arrow_sgmv: "#10B981",
};

const ARM_LABELS: Record<string, string> = {
  peft_eager_arrow: "PEFT Eager Arrow (K-loop)",
  vllm_static: "vLLM Static Single-LoRA",
  base: "Base Qwen2.5-3B (Unadapted)",
  peft_linear: "PEFT Linear Merge (SVD)",
  peft_ties: "PEFT Unaligned TIES",
  knots_ties: "KnOTS Merged LoRA",
  triton_arrow_sgmv: "Triton Top-k Arrow-SGMV",
};

const HW_PRIORITY: Record<string, number> = {
  e2e_a30_24gb: 0,
  e2e_l4_24gb: 1,
  e2e_a100_80gb: 2,
};

const HW_DASH: Record<string, string | undefined> = {
  e2e_a30_24gb: undefined,
  e2e_l4_24gb: "6 3",
  e2e_a100_80gb: "2 3",
};

const HW_SHORT: Record<string, string> = {
  e2e_a30_24gb: "A30 (solid)",
  e2e_l4_24gb: "L4 (dashed)",
  e2e_a100_80gb: "A100 (dotted)",
};

interface RooflineSeries {
  seriesKey: string;
  hw: string;
  arm: string;
  isPrimaryForArm: boolean;
  pts: Array<{ batch: number; latency: number }>;
}

export const RooflineAblationView: React.FC = () => {
  const [hwFilter, setHwFilter] = useState<"all" | "l4" | "a30" | "a100">("all");
  const [suite, setSuite] = useState<BenchmarkSuiteSummary | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    fetchBenchmarks(hwFilter)
      .then((res) => {
        if (!active) return;
        setSuite(res);
        setErrorMsg(null);
      })
      .catch((err: unknown) => {
        if (!active) return;
        setErrorMsg(err instanceof Error ? err.message : "Failed to load benchmarks.");
      });
    return () => {
      active = false;
    };
  }, [hwFilter]);

  const seriesList: RooflineSeries[] = useMemo(() => {
    if (!suite) return [];
    const grouped = new Map<string, { hw: string; arm: string; byB: Map<number, number[]> }>();
    for (const pt of suite.points) {
      const seriesKey = `${pt.hardware_profile}::${pt.arm_name}`;
      let entry = grouped.get(seriesKey);
      if (!entry) {
        entry = { hw: pt.hardware_profile, arm: pt.arm_name, byB: new Map() };
        grouped.set(seriesKey, entry);
      }
      let lats = entry.byB.get(pt.batch_size);
      if (!lats) {
        lats = [];
        entry.byB.set(pt.batch_size, lats);
      }
      lats.push(pt.latency_ms);
    }

    const sortedEntries = Array.from(grouped.entries()).sort(([, a], [, b]) => {
      const hwDiff = (HW_PRIORITY[a.hw] ?? 99) - (HW_PRIORITY[b.hw] ?? 99);
      if (hwDiff !== 0) return hwDiff;
      return a.arm.localeCompare(b.arm);
    });

    const seenPrimaryArm = new Set<string>();
    return sortedEntries.map(([seriesKey, entry]) => {
      const isPrimaryForArm = !seenPrimaryArm.has(entry.arm);
      seenPrimaryArm.add(entry.arm);
      const pts = Array.from(entry.byB.entries())
        .sort((a, b) => a[0] - b[0])
        .map(([batch, lats]) => ({
          batch,
          latency: lats.reduce((s, v) => s + v, 0) / lats.length,
        }));
      return {
        seriesKey,
        hw: entry.hw,
        arm: entry.arm,
        isPrimaryForArm,
        pts,
      };
    });
  }, [suite]);

  const distinctArms = useMemo(() => {
    const out: string[] = [];
    for (const s of seriesList) {
      if (!out.includes(s.arm)) out.push(s.arm);
    }
    return out;
  }, [seriesList]);

  const distinctHws = useMemo(() => {
    const out: string[] = [];
    for (const s of seriesList) {
      if (!out.includes(s.hw)) out.push(s.hw);
    }
    return out;
  }, [seriesList]);

  const allBatches = useMemo(() => {
    const bset = new Set<number>();
    for (const s of seriesList) {
      for (const p of s.pts) bset.add(p.batch);
    }
    return Array.from(bset).sort((a, b) => a - b);
  }, [seriesList]);

  const maxLat = useMemo(() => {
    let mx = 1.0;
    for (const s of seriesList) {
      for (const p of s.pts) {
        if (p.latency > mx) mx = p.latency;
      }
    }
    return mx;
  }, [seriesList]);

  return (
    <div className="space-y-6">
      {errorMsg && (
        <div
          role="alert"
          className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-200"
        >
          {errorMsg}
        </div>
      )}

      {/* Filter Bar + KPI Banner */}
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-slate-800 bg-[#111622] p-4">
        <div className="flex flex-wrap gap-2 font-mono text-xs">
          {(
            [
              ["all", "All GPUs (L4 + A30 + A100)"],
              ["l4", "L4 (300 GB/s)"],
              ["a30", "A30 Gate (933 GB/s)"],
              ["a100", "A100 (2039 GB/s)"],
            ] as const
          ).map(([id, label]) => (
            <button
              key={id}
              type="button"
              onClick={() => setHwFilter(id)}
              className={`rounded-lg border px-3 py-1.5 transition ${
                hwFilter === id
                  ? "border-cyan-400 bg-cyan-500/20 text-cyan-200"
                  : "border-slate-700 text-slate-400 hover:border-slate-500"
              }`}
            >
              {label}
            </button>
          ))}
        </div>

        {suite && (
          <div className="flex flex-wrap gap-4 font-mono text-xs">
            <span className="text-emerald-400">
              Speedup: <strong>{suite.speedup_vs_peft_eager.toFixed(2)}x</strong>
            </span>
            <span className="text-cyan-300">
              VRAM Saved: <strong>{suite.vram_savings_pct.toFixed(1)}%</strong>
            </span>
            <span className="text-amber-300">
              Ledger Cost: <strong>₹{suite.manifest.total_gpu_cost_inr.toFixed(2)}</strong> / ₹3,000
            </span>
          </div>
        )}
      </div>

      {suite && (
        <>
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
            {/* Latency Scaling SVG Chart */}
            <div className="rounded-xl border border-slate-800 bg-[#111622] p-5 lg:col-span-7">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h2 className="text-sm font-semibold text-slate-100">
                  Multi-LoRA Latency vs Batch Size (B = 1..64, seq_len = 64)
                </h2>
                {distinctHws.length > 1 && (
                  <span className="font-mono text-[11px] text-slate-400">
                    {distinctHws.map((hw) => HW_SHORT[hw] ?? hw).join(" · ")}
                  </span>
                )}
              </div>
              <svg
                data-testid="roofline-latency-svg"
                viewBox="0 0 420 190"
                className="mt-3 h-52 w-full rounded border border-slate-800 bg-[#0A0D12] p-2"
              >
                <line x1="40" y1="160" x2="395" y2="160" stroke="#334155" strokeWidth="1" />
                <line x1="40" y1="18" x2="40" y2="160" stroke="#334155" strokeWidth="1" />
                {seriesList.map((s) => {
                  const color = ARM_COLORS[s.arm] ?? "#38BDF8";
                  const dash = distinctHws.length > 1 ? HW_DASH[s.hw] : undefined;
                  const polyPts = s.pts
                    .map((p, idx) => {
                      const bIdx = allBatches.indexOf(p.batch);
                      const slot = bIdx >= 0 ? bIdx : idx;
                      const denom = Math.max(1, allBatches.length - 1);
                      const x = 50 + slot * (330 / denom);
                      const y = 156 - (p.latency / maxLat) * 130;
                      return `${x.toFixed(1)},${y.toFixed(1)}`;
                    })
                    .join(" ");
                  return (
                    <polyline
                      key={s.seriesKey}
                      data-arm={s.isPrimaryForArm ? s.arm : undefined}
                      data-arm-series={s.arm}
                      data-series={s.seriesKey}
                      data-hw={s.hw}
                      fill="none"
                      stroke={color}
                      strokeWidth={s.isPrimaryForArm ? "2.5" : "1.8"}
                      strokeDasharray={dash}
                      opacity={s.isPrimaryForArm ? 1.0 : 0.78}
                      points={polyPts}
                    />
                  );
                })}
              </svg>
              <div className="mt-3 flex flex-wrap gap-4 font-mono text-xs">
                {distinctArms.map((arm) => (
                  <span key={arm} className="inline-flex items-center gap-1.5 text-slate-300">
                    <span
                      className="inline-block h-2.5 w-2.5 rounded-full"
                      style={{ backgroundColor: ARM_COLORS[arm] ?? "#38BDF8" }}
                    />
                    {ARM_LABELS[arm] ?? arm}
                  </span>
                ))}
              </div>
            </div>

            {/* 4-Arm Accuracy Pass@1 */}
            <div className="rounded-xl border border-slate-800 bg-[#111622] p-5 lg:col-span-5">
              <h2 className="text-sm font-semibold text-slate-100">
                4-Arm Study Overall Quality (pass@1)
              </h2>
              <div className="mt-4 space-y-3 font-mono text-xs">
                {Object.entries(suite.arm_accuracy_pass_at_1).map(([arm, acc]) => (
                  <div key={arm} className="space-y-1">
                    <div className="flex justify-between">
                      <span className="text-slate-200">{ARM_LABELS[arm] ?? arm}</span>
                      <span className="font-bold text-slate-100 tabular-nums">
                        {(acc * 100).toFixed(1)}%
                      </span>
                    </div>
                    <div className="h-2.5 w-full overflow-hidden rounded-full bg-slate-800">
                      <div
                        className="h-full rounded-full bg-gradient-to-r from-cyan-500 to-emerald-400"
                        style={{ width: `${Math.min(100, acc * 100)}%` }}
                      />
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>

          {/* Roofline Detail Table */}
          <div className="rounded-xl border border-slate-800 bg-[#111622] p-5">
            <h2 className="mb-3 text-sm font-semibold text-slate-100">
              Hardware Roofline Telemetry Points
            </h2>
            <div className="max-h-72 overflow-y-auto">
              <table className="w-full text-left font-mono text-xs">
                <thead className="sticky top-0 bg-[#111622] text-slate-400">
                  <tr className="border-b border-slate-800">
                    <th className="py-2 pr-3">Hardware</th>
                    <th className="py-2 pr-3">Arm</th>
                    <th className="py-2 pr-3">Batch</th>
                    <th className="py-2 pr-3">Dtype</th>
                    <th className="py-2 pr-3 text-right">Latency</th>
                    <th className="py-2 pr-3 text-right">HBM GB/s</th>
                    <th className="py-2 pr-3 text-right">VRAM MB</th>
                    <th className="py-2 text-right">Max Err</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {suite.points.map((pt, idx) => (
                    <tr
                      key={`${pt.hardware_profile}-${pt.arm_name}-${pt.batch_size}-${pt.dtype}-${idx}`}
                      className="hover:bg-slate-800/30"
                    >
                      <td className="py-1.5 pr-3 text-slate-300">{pt.hardware_profile}</td>
                      <td className="py-1.5 pr-3 font-medium text-slate-100">{pt.arm_name}</td>
                      <td className="py-1.5 pr-3 tabular-nums text-slate-400">
                        {pt.batch_size}x{pt.seq_len}
                      </td>
                      <td className="py-1.5 pr-3 text-slate-300">{pt.dtype}</td>
                      <td className="py-1.5 pr-3 text-right tabular-nums text-cyan-300">
                        {pt.latency_ms.toFixed(4)} ms
                      </td>
                      <td className="py-1.5 pr-3 text-right tabular-nums text-slate-300">
                        {pt.hbm_bandwidth_gb_s.toFixed(1)}
                      </td>
                      <td className="py-1.5 pr-3 text-right tabular-nums text-slate-300">
                        {pt.peak_vram_mb.toFixed(1)}
                      </td>
                      <td className="py-1.5 text-right tabular-nums text-emerald-300">
                        {pt.max_abs_err_vs_ref.toExponential(2)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}
    </div>
  );
};
