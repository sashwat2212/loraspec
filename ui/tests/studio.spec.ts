import { expect, test } from "@playwright/test";

test("test_observatory_grassmann_cell_drilldown", async ({ page }) => {
  const consoleErrors: string[] = [];
  page.on("pageerror", (err) => consoleErrors.push(err.message));

  await page.goto("/");
  await expect(page.getByTestId("health-badge")).toContainText("DEMO_REPLAY");
  await expect(page.getByTestId("observatory-grade")).toHaveText("C");

  const cell = page.getByTestId("grassmann-cell-rust-lora__python-lora");
  await expect(cell).toContainText("0.62");
  await cell.click();

  const drilldown = page.getByTestId("grassmann-drilldown");
  await expect(drilldown).toContainText("0.6200");
  await expect(drilldown).toContainText("44.0%");
  await expect(drilldown).toContainText("24.6°");
  await expect(drilldown).toContainText("64.5°");
  expect(consoleErrors).toEqual([]);
});

test("test_knots_lab_rank_slider_updates_energy", async ({ page }) => {
  const consoleErrors: string[] = [];
  page.on("pageerror", (err) => consoleErrors.push(err.message));

  await page.goto("/");
  await page.getByTestId("nav-knots").click();

  const slider = page.getByTestId("knots-rank-slider");
  await expect(slider).toBeVisible();
  await slider.fill("4");
  await expect(page.getByTestId("knots-rank-label")).toContainText("r = 4");
  await expect(page.getByText("RULE-KNOTS-001")).toBeVisible();
  const lowEnergyText = await page.getByTestId("knots-energy-value").innerText();
  const lowEnergy = parseFloat(lowEnergyText.replace("%", ""));

  await slider.fill("64");
  await expect(page.getByTestId("knots-rank-label")).toContainText("r = 64");
  const highEnergyText = await page.getByTestId("knots-energy-value").innerText();
  const highEnergy = parseFloat(highEnergyText.replace("%", ""));

  expect(highEnergy).toBeGreaterThan(lowEnergy);
  expect(highEnergy).toBeGreaterThan(95);
  expect(consoleErrors).toEqual([]);
});

test("test_live_arena_token_colors_and_inspector", async ({ page }) => {
  const consoleErrors: string[] = [];
  page.on("pageerror", (err) => consoleErrors.push(err.message));

  await page.goto("/");
  await page.getByTestId("nav-arena").click();
  await page.getByTestId("arena-replay-btn").click();

  const sqlToken = page.getByTestId("arena-token-9");
  await expect(sqlToken).toBeVisible();
  await expect(sqlToken).toHaveAttribute("data-top-adapter", "sql-lora");
  await expect(page.getByTestId("arena-token-0")).toHaveAttribute("data-top-adapter", "rust-lora");
  await expect(page.getByTestId("arena-token-15")).toHaveAttribute("data-top-adapter", "json-lora");

  await sqlToken.click();
  const inspector = page.getByTestId("token-span-inspector");
  await expect(inspector).toContainText("sql-lora");
  await expect(inspector).toContainText("token #9");
  await expect(inspector).toContainText("SELECT user_id");
  expect(consoleErrors).toEqual([]);
});

test("test_arena_xss_script_token_escaped", async ({ page }) => {
  const dialogs: string[] = [];
  page.on("dialog", (d) => {
    dialogs.push(d.message());
    void d.dismiss();
  });

  await page.goto("/");
  await page.getByTestId("nav-arena").click();
  await page.getByTestId("preset-xss_adversarial_probe").click();

  const stream = page.getByTestId("arena-token-stream");
  await expect(stream).toContainText("<script>");
  await expect(stream).toContainText("window.__xss=1;");
  await expect(stream).toContainText("</script>");

  const injectedScripts = await page.locator("#root script").count();
  const xssGlobal = await page.evaluate(
    () => (window as unknown as { __xss?: unknown }).__xss
  );
  expect(injectedScripts).toBe(0);
  expect(xssGlobal).toBeUndefined();
  expect(dialogs).toEqual([]);
});

test("test_roofline_l4_a100_four_arm_charts_render", async ({ page }) => {
  const consoleErrors: string[] = [];
  page.on("pageerror", (err) => consoleErrors.push(err.message));

  await page.goto("/");
  await page.getByTestId("nav-roofline").click();

  const chart = page.getByTestId("roofline-latency-svg");
  await expect(chart).toBeVisible();
  for (const arm of ["peft_eager_arrow", "vllm_static", "knots_ties", "triton_arrow_sgmv"]) {
    await expect(chart.locator(`polyline[data-arm="${arm}"]`)).toHaveCount(1);
  }
  await expect(page.getByText("Speedup:")).toBeVisible();
  await expect(page.getByText("VRAM Saved:")).toBeVisible();
  await expect(page.getByText("Base Qwen2.5-3B (Unadapted)")).toBeVisible();
  await expect(page.getByText("PEFT Linear Merge (SVD)")).toBeVisible();
  await expect(page.getByText("PEFT Unaligned TIES")).toBeVisible();
  expect(consoleErrors).toEqual([]);
});

test("test_observatory_252_layer_fleet_max_chordal_and_multi_gpu_roofline", async ({ page }) => {
  const consoleErrorsAndKeyWarnings: string[] = [];
  page.on("pageerror", (err) => consoleErrorsAndKeyWarnings.push(err.message));
  page.on("console", (msg) => {
    const text = msg.text();
    if (
      msg.type() === "error" ||
      text.includes("Encountered two children with the same key") ||
      text.includes("Maximum call stack")
    ) {
      consoleErrorsAndKeyWarnings.push(text);
    }
  });

  // Synthesize a full 6-adapter x 252-layer Qwen2.5-3B scale AuditReport
  const adapterIds = [
    "sql-lora",
    "rust-lora",
    "json-lora",
    "math-lora",
    "python-lora",
    "general-lora",
  ];
  const modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"];
  const layerNames: string[] = [];
  for (let blk = 0; blk < 36; blk += 1) {
    for (const mod of modules) {
      const grp = mod.endsWith("_proj") && ["q_proj", "k_proj", "v_proj", "o_proj"].includes(mod)
        ? "self_attn"
        : "mlp";
      layerNames.push(`base_model.model.layers.${blk}.${grp}.${mod}`);
    }
  }
  expect(layerNames.length).toBe(252);
  const firstLayer = layerNames[0];
  const lastLayer = layerNames[layerNames.length - 1];

  await page.route("**/api/v1/audit", async (route) => {
    if (route.request().method() !== "GET") {
      await route.continue();
      return;
    }
    const adapters = adapterIds.map((id, idx) => ({
      adapter_id: id,
      adapter_format: "peft_safetensors",
      root_path: `adapters/${id}`,
      weights_path: `adapters/${id}/adapter_model.safetensors`,
      config_path: `adapters/${id}/adapter_config.json`,
      base_model_name_or_path: "Qwen/Qwen2.5-3B-Instruct",
      peft_type: "LORA",
      rank: idx % 2 === 0 ? 16 : 32,
      lora_alpha: idx % 2 === 0 ? 32 : 64,
      scaling: 2.0,
      lora_dropout: 0.0,
      use_rslora: false,
      use_dora: false,
      bias: "none",
      target_modules: modules,
      total_lora_params: 29982720,
      weights_sha256: "a".repeat(64),
    }));

    const layer_metrics = adapterIds.flatMap((id, aIdx) =>
      layerNames.map((ln, lIdx) => ({
        adapter_id: id,
        layer_name: ln,
        module_type: ln.split(".").pop() ?? "q_proj",
        rank: aIdx % 2 === 0 ? 16 : 32,
        singular_values: [2.4 - 0.002 * lIdx, 1.5, 0.9, 0.4, 0.2, 0.1, 0.05, 0.02],
        spectral_norm: 2.4,
        frobenius_norm: 3.1,
        effective_stable_rank: lIdx === 10 ? 2.4 : 11.2,
        rank_utilization: lIdx === 10 ? 0.15 : 0.7,
        top1_energy_ratio: 0.32,
        condition_number: 18.0,
        has_non_finite: false,
      }))
    );

    const pairwise_collisions = [
      {
        adapter_a: "rust-lora",
        adapter_b: "python-lora",
        layer_name: firstLayer,
        active_rank_a: 32,
        active_rank_b: 32,
        principal_angles_deg: [18.2, 31.0, 49.5, 66.0],
        cos_principal_angle_max: 0.95,
        grassmann_chordal_similarity: 0.81,
        grassmann_geodesic_dist: 0.92,
        row_chordal_similarity: 0.64,
        sign_conflict_rate: 0.52,
      },
      {
        adapter_a: "rust-lora",
        adapter_b: "python-lora",
        layer_name: lastLayer,
        active_rank_a: 32,
        active_rank_b: 32,
        principal_angles_deg: [78.0, 82.0, 86.0, 89.0],
        cos_principal_angle_max: 0.21,
        grassmann_chordal_similarity: 0.11,
        grassmann_geodesic_dist: 2.71,
        row_chordal_similarity: 0.08,
        sign_conflict_rate: 0.05,
      },
    ];

    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        schema_version: "1.0.0",
        manifest: {
          run_id: "00000000-0000-0000-0000-000000000252",
          loraspec_version: "1.0.0",
          timestamp_utc: "2026-12-01T00:00:00Z",
          git_sha: "8f8190b",
          host_os: "linux",
          host_arch: "x86_64",
          accelerator_backend: "triton_cuda",
          adapter_sha256s: { "rust-lora": "a".repeat(64) },
          rng_seed: 42,
          total_gpu_cost_inr: 0.0,
          cli_args: ["audit"],
        },
        adapters,
        grade: "D",
        merge_risk_score: 32.77,
        findings: [],
        layer_metrics,
        pairwise_collisions,
        knots_summary: null,
        recommendations: ["use_top_k_molora"],
      }),
    });
  });

  await page.goto("/");
  await expect(page.getByTestId("observatory-grade")).toHaveText("D");

  // Matrix must aggregate by MAX chordal similarity (0.81 at layer 0), NOT overwrite with last layer (0.11)
  const cell = page.getByTestId("grassmann-cell-rust-lora__python-lora");
  await expect(cell).toContainText("0.81");
  await cell.click();
  await expect(page.getByTestId("grassmann-drilldown")).toContainText("0.8100");
  await expect(page.getByTestId("grassmann-drilldown")).toContainText(firstLayer);

  // Layer filter dropdown isolates the final layer cleanly
  await page.getByTestId("observatory-layer-filter").selectOption(lastLayer);
  await expect(cell).toContainText("0.11");

  // Multi-GPU Roofline keeps L4, A30, and A100 curves separate when hwFilter === "all"
  await page.getByTestId("nav-roofline").click();
  const chart = page.getByTestId("roofline-latency-svg");
  await expect(chart.locator('polyline[data-series="e2e_a30_24gb::triton_arrow_sgmv"]')).toHaveCount(
    1
  );
  await expect(chart.locator('polyline[data-series="e2e_l4_24gb::triton_arrow_sgmv"]')).toHaveCount(
    1
  );
  await expect(
    chart.locator('polyline[data-series="e2e_a100_80gb::triton_arrow_sgmv"]')
  ).toHaveCount(1);

  expect(consoleErrorsAndKeyWarnings).toEqual([]);
});

