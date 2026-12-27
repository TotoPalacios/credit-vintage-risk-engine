/* Interactive static showcase for credit-vintage-risk-engine.
 * Loads precomputed verified outputs from data/showcase_snapshot.json
 * and evaluates exact src/economics.py + src/simulator.py pricing equations.
 */

(function () {
  "use strict";

  const PALETTE = {
    crimson: "#DC2626",
    crimsonSoft: "rgba(220, 38, 38, 0.78)",
    silver: "#A1A1AA",
    silverBright: "#E4E4E7",
    silverSoft: "rgba(161, 161, 170, 0.72)",
    silverMuted: "rgba(161, 161, 170, 0.34)",
    emerald: "#22C55E",
    amber: "#F59E0B",
    textPrimary: "#FAFAFA",
    textSecondary: "#D4D4D8",
    textMuted: "#B4B4BC",
    gridHorizontal: "rgba(255, 255, 255, 0.05)",
  };

  let snapshot = null;
  let activePresetId = "baseline_flat";
  let vintageProduct = "Cash Loans";
  let vintageMetric = "cum_30dpd_pct";
  let rollMode = "cash_loans_attrition";
  const charts = {};

  const policyState = {
    pricing_mode: "Flat Market APR",
    base_apr_pct: 32.0,
    cost_of_funds_pct: 8.0,
    opex_pct: 3.0,
    target_margin_pct: 8.0,
    max_apr_cap_pct: 55.0,
    price_elasticity: 4.0,
    adverse_selection: 1.5,
  };

  function fmtPct(val, digits) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return "-";
    const d = digits === undefined ? 2 : digits;
    return Number(val).toFixed(d) + "%";
  }

  function fmtK(val, signed) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return "-";
    const num = Number(val) / 1000.0;
    const prefix = signed && num > 0 ? "+" : num < 0 ? "-" : "";
    return prefix + "$" + Math.abs(num).toFixed(1) + "k";
  }

  function fmtNum(val, digits) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return "-";
    return Number(val).toFixed(digits === undefined ? 2 : digits);
  }

  function destroyChart(key) {
    if (charts[key]) {
      charts[key].destroy();
      delete charts[key];
    }
  }

  function makeVerticalGradient(ctx, topColor, bottomColor) {
    const height = ctx.canvas.clientHeight || 290;
    const grad = ctx.createLinearGradient(0, 0, 0, height);
    grad.addColorStop(0, topColor);
    grad.addColorStop(1, bottomColor);
    return grad;
  }

  /* liquid glass external tooltip for Chart.js */
  function getOrCreateTooltipEl() {
    let el = document.getElementById("lg-chart-tooltip");
    if (!el) {
      el = document.createElement("div");
      el.id = "lg-chart-tooltip";
      el.className = "lg-tooltip";
      el.style.opacity = "0";
      document.body.appendChild(el);
    }
    return el;
  }

  function liquidGlassTooltip(context) {
    const { chart, tooltip } = context;
    const tooltipEl = getOrCreateTooltipEl();

    if (tooltip.opacity === 0) {
      tooltipEl.style.opacity = "0";
      return;
    }

    const titleLines = tooltip.title || [];
    const bodyLines = (tooltip.body || []).map((b) => b.lines);

    let html = "";
    if (titleLines.length) {
      html += '<div class="lg-tooltip-title">' + titleLines.join(" - ") + "</div>";
    }

    bodyLines.forEach((lines, i) => {
      const colors = tooltip.labelColors[i] || {};
      const swatch = colors.borderColor || colors.backgroundColor || PALETTE.silver;
      const raw = lines.join(" ");
      const colonIdx = raw.lastIndexOf(":");
      if (colonIdx !== -1) {
        const label = raw.slice(0, colonIdx).trim();
        const val = raw.slice(colonIdx + 1).trim();
        html +=
          '<div class="lg-tooltip-row">' +
          '<span class="lg-tooltip-label"><span class="lg-tooltip-swatch" style="background:' +
          swatch +
          '"></span>' +
          label +
          "</span>" +
          '<span class="lg-tooltip-val">' +
          val +
          "</span></div>";
      } else {
        html +=
          '<div class="lg-tooltip-row"><span class="lg-tooltip-label">' +
          raw +
          "</span></div>";
      }
    });

    tooltipEl.innerHTML = html;

    const rect = chart.canvas.getBoundingClientRect();
    const tipWidth = tooltipEl.offsetWidth || 180;
    const tipHeight = tooltipEl.offsetHeight || 64;

    let left = rect.left + tooltip.caretX + 14;
    if (left + tipWidth > window.innerWidth - 12) {
      left = rect.left + tooltip.caretX - tipWidth - 14;
    }
    let top = rect.top + tooltip.caretY - tipHeight / 2;
    if (top < 12) top = 12;
    if (top + tipHeight > window.innerHeight - 12) {
      top = window.innerHeight - tipHeight - 12;
    }

    tooltipEl.style.left = left + "px";
    tooltipEl.style.top = top + "px";
    tooltipEl.style.opacity = "1";
  }

  function baseChartOptions(yTitle) {
    return {
      responsive: true,
      maintainAspectRatio: false,
      animation: {
        duration: 380,
        easing: "easeOutQuart",
      },
      interaction: {
        mode: "index",
        intersect: false,
      },
      plugins: {
        legend: {
          labels: {
            color: PALETTE.textSecondary,
            font: { family: "Inter, sans-serif", size: 11.5, weight: "500" },
            usePointStyle: true,
            pointStyle: "circle",
            boxWidth: 7,
            boxHeight: 7,
            padding: 16,
          },
        },
        tooltip: {
          enabled: false,
          external: liquidGlassTooltip,
        },
      },
      scales: {
        x: {
          border: { display: false },
          ticks: {
            color: PALETTE.textMuted,
            font: { family: "Inter, sans-serif", size: 11 },
          },
          grid: {
            display: false,
          },
        },
        y: {
          border: { display: false },
          title: yTitle
            ? {
                display: true,
                text: yTitle,
                color: PALETTE.textMuted,
                font: { family: "Inter, sans-serif", size: 10.5, weight: "500" },
              }
            : undefined,
          ticks: {
            color: PALETTE.textMuted,
            font: { family: "Inter, sans-serif", size: 11 },
          },
          grid: {
            display: true,
            color: PALETTE.gridHorizontal,
          },
        },
      },
    };
  }

  const BAR_RADIUS = { topLeft: 4, topRight: 4, bottomLeft: 0, bottomRight: 0 };

  /* Exact client-side port of src/economics.py + src/simulator.py */
  function evaluateTierPolicy(tier) {
    const cfg = snapshot.meta.config;
    const cal = snapshot.meta.calibration_sample;
    const eadFactor = cal.bounded_ead_pct / 100.0;
    const lgd = cal.bounded_lgd_pct / 100.0;
    const survivalShare = cfg.interest_survival_share;
    const minTakeUp = cfg.min_take_up;

    const amtCredit = tier.avg_loan;
    const pdHat = tier.pred_pd_pct / 100.0;
    const estTermMonths = tier.est_term_months;
    const termYears = estTermMonths / 12.0;
    const avgBalFactor = (estTermMonths + 1.0) / (2.0 * estTermMonths);
    const baseEl = tier.avg_el;

    const cof = policyState.cost_of_funds_pct / 100.0;
    const opex = policyState.opex_pct / 100.0;
    const baseApr = policyState.base_apr_pct / 100.0;
    const targetMargin = policyState.target_margin_pct / 100.0;
    const maxCap = policyState.max_apr_cap_pct / 100.0;
    const elasticity = policyState.price_elasticity;
    const advSel = policyState.adverse_selection;

    const baseSurv = 1.0 - pdHat * (1.0 - survivalShare);
    const baseAnnualElRate = (baseEl / amtCredit) / (termYears * avgBalFactor);
    const breakevenApr = (baseAnnualElRate + cof + opex) / baseSurv;

    let offeredApr = baseApr;
    if (policyState.pricing_mode !== "Flat Market APR") {
      offeredApr = Math.min(maxCap, Math.max(baseApr, breakevenApr + targetMargin));
    }

    const aprPremium = Math.max(0.0, offeredApr - baseApr);
    const takeUpProb = Math.max(minTakeUp, Math.exp(-elasticity * aprPremium));
    const effectivePd = Math.min(1.0, Math.max(0.0, pdHat * (1.0 + advSel * aprPremium)));
    const effEl = pdHat > 0 ? baseEl * (effectivePd / pdHat) : effectivePd * lgd * amtCredit * eadFactor;
    const effSurv = 1.0 - effectivePd * (1.0 - survivalShare);

    const grossInterest = amtCredit * offeredApr * termYears * avgBalFactor * effSurv;
    const fundingAndOpex = amtCredit * (cof + opex) * termYears * avgBalFactor;
    const expectedNetProfit = grossInterest - fundingAndOpex - effEl;

    return {
      tier: tier.risk_decile,
      amt_credit: amtCredit,
      base_pd_pct: tier.pred_pd_pct,
      effective_pd_pct: effectivePd * 100.0,
      breakeven_apr_pct: breakevenApr * 100.0,
      offered_apr_pct: offeredApr * 100.0,
      take_up_pct: takeUpProb * 100.0,
      expected_loss: effEl,
      expected_net_profit: expectedNetProfit,
      funded_expected_profit: expectedNetProfit * takeUpProb,
    };
  }

  function populateHeroMeta() {
    const wh = snapshot.meta.warehouse;
    const ts = snapshot.meta.test_suite;
    const sqlCount = snapshot.sql_warehouse.script_count;

    document.getElementById("meta-tape").textContent = wh.monthly_snapshots_label + " rows";
    document.getElementById("meta-loans").textContent = wh.closed_end_loans.toLocaleString() + " loans";
    document.getElementById("meta-holdout").textContent = wh.holdout_test_borrowers.toLocaleString() + " borrowers";
    document.getElementById("meta-tests").innerHTML =
      '<span class="status-dot status-dot-green"></span>' +
      sqlCount + " SQL / " + ts.total_tests + " pytest";
  }

  function renderPolicyPills() {
    const container = document.getElementById("policy-pills");
    const presets = snapshot.unit_economics.policy_presets;
    container.innerHTML = presets
      .map((p) => {
        const active = p.id === activePresetId ? " active" : "";
        return (
          '<button type="button" class="scenario-btn' +
          active +
          '" data-preset="' +
          p.id +
          '" role="tab" aria-selected="' +
          String(p.id === activePresetId) +
          '">' +
          p.label +
          "</button>"
        );
      })
      .join("");
  }

  function applyPreset(presetId) {
    const preset = snapshot.unit_economics.policy_presets.find((p) => p.id === presetId);
    if (!preset) return;
    activePresetId = preset.id;

    policyState.pricing_mode = preset.pricing_mode;
    policyState.base_apr_pct = preset.base_apr_pct;
    policyState.cost_of_funds_pct = preset.cost_of_funds_pct;
    policyState.opex_pct = preset.opex_pct;
    policyState.target_margin_pct = preset.target_margin_pct;
    policyState.max_apr_cap_pct = preset.max_apr_cap_pct;
    policyState.price_elasticity = preset.price_elasticity;
    policyState.adverse_selection = preset.adverse_selection;

    document.getElementById("policy-hint").textContent = preset.hint;
    syncSliderControls();
    renderPolicyDependent();
  }

  function syncSliderControls() {
    document.getElementById("slider-base-apr").value = policyState.base_apr_pct;
    document.getElementById("slider-cof").value = policyState.cost_of_funds_pct;
    document.getElementById("slider-opex").value = policyState.opex_pct;
    document.getElementById("slider-margin").value = policyState.target_margin_pct;
    document.getElementById("slider-cap").value = policyState.max_apr_cap_pct;
    document.getElementById("slider-elast").value = policyState.price_elasticity;
    document.getElementById("slider-adverse").value = policyState.adverse_selection;

    document.getElementById("val-base-apr").textContent = fmtPct(policyState.base_apr_pct, 1);
    document.getElementById("val-cof").textContent = fmtPct(policyState.cost_of_funds_pct, 1);
    document.getElementById("val-opex").textContent = fmtPct(policyState.opex_pct, 1);
    document.getElementById("val-margin").textContent = fmtPct(policyState.target_margin_pct, 1);
    document.getElementById("val-cap").textContent = fmtPct(policyState.max_apr_cap_pct, 1);
    document.getElementById("val-elast").textContent = fmtNum(policyState.price_elasticity, 1);
    document.getElementById("val-adverse").textContent = fmtNum(policyState.adverse_selection, 2);

    const isFlat = policyState.pricing_mode === "Flat Market APR";
    ["wrap-target-margin", "wrap-max-cap", "wrap-elasticity", "wrap-adverse"].forEach((id) => {
      document.getElementById(id).classList.toggle("disabled", isFlat);
    });
    ["slider-margin", "slider-cap", "slider-elast", "slider-adverse"].forEach((id) => {
      document.getElementById(id).disabled = isFlat;
    });

    document.querySelectorAll("#pricing-mode-toggle button").forEach((btn) => {
      btn.classList.toggle("active", btn.getAttribute("data-pmode") === policyState.pricing_mode);
    });
  }

  function updateKPIs(tierResults) {
    const cap = snapshot.scorecard.metrics_dashboard_capture;
    const latest = snapshot.scorecard.metrics_latest_readme;
    const cal = snapshot.meta.calibration_sample;

    document.getElementById("kpi-auc").textContent =
      fmtNum(cap.roc_auc, 4) + " / " + fmtNum(cap.gini, 4);
    document.getElementById("kpi-ks").textContent = "Test KS: " + fmtNum(cap.ks, 4);

    document.getElementById("kpi-brier").textContent =
      fmtNum(latest.brier_score, 4) + " / " + fmtNum(latest.cal_slope, 2);
    document.getElementById("kpi-cal-int").textContent =
      "Intercept: " + fmtNum(latest.cal_intercept, 4);

    document.getElementById("kpi-ead-lgd").textContent =
      fmtPct(cal.bounded_ead_pct, 1) + " / " + fmtPct(cal.bounded_lgd_pct, 1);
    document.getElementById("kpi-cal-sample").textContent =
      "Raw: " + fmtPct(cal.raw_ead_pct, 1) + " / " + fmtPct(cal.raw_lgd_pct, 1) + " (n=" + cal.defaulted_cash_loans + ")";

    const d1 = tierResults[0];
    const d10 = tierResults[tierResults.length - 1];

    document.getElementById("kpi-d1-apr").textContent =
      fmtPct(d1.breakeven_apr_pct, 1) + " / " + fmtPct(d1.offered_apr_pct, 1);
    document.getElementById("kpi-d1-profit").textContent =
      "Funded Profit: " + fmtK(d1.funded_expected_profit, true) + " / loan";

    document.getElementById("kpi-d10-apr").textContent =
      fmtPct(d10.breakeven_apr_pct, 1) + " / " + fmtPct(d10.offered_apr_pct, 1);

    const d10Profitable = d10.funded_expected_profit >= 0;
    document.getElementById("kpi-d10-status").innerHTML = d10Profitable
      ? '<span class="badge badge-pass"><span class="status-dot status-dot-green"></span>Profitable (' +
        fmtK(d10.funded_expected_profit, true) +
        ")</span>"
      : '<span class="badge badge-fail"><span class="status-dot status-dot-red"></span>Unprofitable (' +
        fmtK(d10.funded_expected_profit, true) +
        ")</span>";
  }

  function renderVintageChart() {
    destroyChart("vintage");
    document.getElementById("vintage-product-label").textContent = vintageProduct;

    const rows = snapshot.vintage.by_tier.filter((r) => r.contract_type === vintageProduct);
    const mobs = Array.from(new Set(rows.map((r) => r.mob))).sort((a, b) => a - b);
    const tiers = ["Low APR Tier", "Mid APR Tier", "High APR Tier"];
    const tierStyles = {
      "Low APR Tier": { color: "rgba(228, 228, 231, 0.62)", width: 2 },
      "Mid APR Tier": { color: PALETTE.silverBright, width: 2.25 },
      "High APR Tier": { color: PALETTE.crimson, width: 2.75 },
    };

    const datasets = tiers.map((tier) => {
      const style = tierStyles[tier];
      return {
        label: tier,
        data: mobs.map((mob) => {
          const match = rows.find((r) => r.pricing_tier === tier && r.mob === mob);
          return match ? match[vintageMetric] : null;
        }),
        borderColor: style.color,
        backgroundColor: style.color,
        borderWidth: style.width,
        tension: 0.25,
        pointRadius: 3.5,
        pointHoverRadius: 6,
      };
    });

    const yLabel =
      vintageMetric === "cum_30dpd_pct"
        ? "Cumulative 30+ DPD Rate (%)"
        : "Cumulative 90+ Default Rate (%)";

    const ctx = document.getElementById("chart-vintage").getContext("2d");
    charts.vintage = new Chart(ctx, {
      type: "line",
      data: {
        labels: mobs.map((m) => "MOB " + m),
        datasets: datasets,
      },
      options: baseChartOptions(yLabel),
    });
  }

  function renderRollRateMatrix() {
    const mat = snapshot.roll_rates[rollMode];
    const table = document.getElementById("table-roll-matrix");
    const sub = document.getElementById("roll-subtitle");

    if (rollMode === "cash_loans_attrition") {
      sub.textContent =
        "Cash Loans (All Tiers) - 8-state attrition-aware Markov matrix from assets/01-credit-vintage-roll-rate-analysis.png.";
    } else {
      sub.textContent =
        "Full Portfolio (" +
        mat.total_transitions.toLocaleString() +
        " monthly transitions) from notebooks/01_eda_validation.ipynb.";
    }

    let html = "<thead><tr><th>Status (t)</th>";
    mat.cols.forEach((c) => {
      html += "<th>" + c + "</th>";
    });
    html += "</tr></thead><tbody>";

    mat.rows.forEach((rowLabel, rIdx) => {
      html += "<tr><td>" + rowLabel + "</td>";
      mat.values[rIdx].forEach((val, cIdx) => {
        const v = Number(val);
        const colName = mat.cols[cIdx];
        const isSevereRoll =
          (colName === "Default 90+" || colName === "DPD 61-90") && v >= 30.0;
        const alpha = Math.min(0.85, Math.max(0.04, (v / 100.0) * 0.85));
        const bg = isSevereRoll
          ? "rgba(220, 38, 38, " + alpha.toFixed(2) + ")"
          : "rgba(228, 228, 231, " + (alpha * 0.36).toFixed(2) + ")";
        const color = v >= 35 ? "#FFFFFF" : v >= 5 ? "#E4E4E7" : "#71717A";
        html +=
          '<td class="heat-cell" style="background:' +
          bg +
          ";color:" +
          color +
          ';">' +
          v.toFixed(1) +
          "%</td>";
      });
      html += "</tr>";
    });

    html += "</tbody>";
    table.innerHTML = html;
  }

  function renderCalibrationChart() {
    destroyChart("calibration");
    const latest = snapshot.scorecard.metrics_latest_readme;
    const baseRate = snapshot.scorecard.scoring_dataset.default_rate_pct;

    const ctx = document.getElementById("chart-calibration").getContext("2d");
    const silverGrad = makeVerticalGradient(ctx, "#F4F4F5", "#D4D4D8");

    charts.calibration = new Chart(ctx, {
      type: "bar",
      data: {
        labels: ["D1 (Lowest Risk)", "Portfolio Avg (Cash)", "D10 (Highest Risk)"],
        datasets: [
          {
            label: "Realized Default Rate (%)",
            data: [latest.d1_actual_default_pct, baseRate, latest.d10_actual_default_pct],
            backgroundColor: silverGrad,
            borderColor: PALETTE.silver,
            borderWidth: 0,
            borderRadius: BAR_RADIUS,
          },
          {
            label: "Scorecard Predicted PD (%)",
            data: [latest.d1_pred_pd_pct, baseRate, latest.d10_pred_pd_pct],
            type: "line",
            borderColor: PALETTE.crimson,
            backgroundColor: PALETTE.crimson,
            borderWidth: 2.5,
            pointRadius: 5,
            pointHoverRadius: 7,
            tension: 0.15,
          },
        ],
      },
      options: baseChartOptions("Default Rate / Predicted PD (%)"),
    });
  }

  function renderScorecardTables() {
    const linkBody = document.getElementById("table-app-linkage");
    linkBody.innerHTML = snapshot.scorecard.application_linkage
      .map((r) => {
        return (
          "<tr>" +
          "<td>" + r.contract_type + "</td>" +
          '<td class="right num">' + r.total_apps.toLocaleString() + "</td>" +
          '<td class="right num">' + fmtPct(r.default_rate_pct, 2) + "</td>" +
          '<td class="right num">' + r.apps_with_prior_history.toLocaleString() + "</td>" +
          '<td class="right num">' + fmtPct(r.default_rate_if_prior_30dpd_pct, 2) + "</td>" +
          "</tr>"
        );
      })
      .join("");

    const gatesBody = document.getElementById("table-scorecard-gates");
    gatesBody.innerHTML = snapshot.scorecard.feature_pipeline.gates
      .map((g) => {
        return "<tr><td>" + g.step + '</td><td class="wrap">' + g.rule + "</td></tr>";
      })
      .join("");
  }

  function renderPolicyDependent() {
    const tiers = snapshot.unit_economics.verified_tiers;
    const results = tiers.map((t) => evaluateTierPolicy(t));

    updateKPIs(results);
    renderAprComparisonChart(results);
    renderProfitElChart(results);
    renderUnitEconTable(results);
  }

  function renderAprComparisonChart(results) {
    destroyChart("aprComp");
    const ctx = document.getElementById("chart-apr-comparison").getContext("2d");
    const crimsonGrad = makeVerticalGradient(ctx, "rgba(239, 68, 68, 0.92)", "#DC2626");
    const silverGrad = makeVerticalGradient(ctx, "#F4F4F5", "#D4D4D8");

    charts.aprComp = new Chart(ctx, {
      type: "bar",
      data: {
        labels: results.map((r) => r.tier),
        datasets: [
          {
            label: "Breakeven APR (%)",
            data: results.map((r) => Number(r.breakeven_apr_pct.toFixed(2))),
            backgroundColor: crimsonGrad,
            borderColor: PALETTE.crimson,
            borderWidth: 0,
            borderRadius: BAR_RADIUS,
          },
          {
            label: "Offered APR (%)",
            data: results.map((r) => Number(r.offered_apr_pct.toFixed(2))),
            backgroundColor: silverGrad,
            borderColor: PALETTE.silver,
            borderWidth: 0,
            borderRadius: BAR_RADIUS,
          },
        ],
      },
      options: baseChartOptions("Annual Percentage Rate (%)"),
    });
  }

  function renderProfitElChart(results) {
    destroyChart("profitEl");
    const ctx = document.getElementById("chart-profit-el").getContext("2d");
    const crimsonGrad = makeVerticalGradient(ctx, "rgba(239, 68, 68, 0.92)", "#DC2626");
    const emeraldGrad = makeVerticalGradient(ctx, "rgba(34, 197, 94, 0.92)", "#16A34A");

    charts.profitEl = new Chart(ctx, {
      type: "bar",
      data: {
        labels: results.map((r) => r.tier),
        datasets: [
          {
            label: "Expected Loss / Loan ($k)",
            data: results.map((r) => Number((r.expected_loss / 1000.0).toFixed(2))),
            backgroundColor: crimsonGrad,
            borderColor: PALETTE.crimson,
            borderWidth: 0,
            borderRadius: BAR_RADIUS,
          },
          {
            label: "Funded Net Profit / Loan ($k)",
            data: results.map((r) => Number((r.funded_expected_profit / 1000.0).toFixed(2))),
            backgroundColor: emeraldGrad,
            borderColor: PALETTE.emerald,
            borderWidth: 0,
            borderRadius: BAR_RADIUS,
          },
        ],
      },
      options: baseChartOptions("Native Currency Units ($k / Loan)"),
    });
  }

  function renderUnitEconTable(results) {
    const tbody = document.getElementById("table-unit-econ");
    tbody.innerHTML = results
      .map((r) => {
        const profitHighlight = r.funded_expected_profit < 0 ? ' class="row-highlight"' : "";
        return (
          "<tr" + profitHighlight + ">" +
          "<td>" + r.tier + "</td>" +
          '<td class="right num">' + fmtK(r.amt_credit, false) + "</td>" +
          '<td class="right num">' + fmtPct(r.base_pd_pct, 2) + "</td>" +
          '<td class="right num">' + fmtPct(r.effective_pd_pct, 2) + "</td>" +
          '<td class="right num">' + fmtPct(r.breakeven_apr_pct, 1) + "</td>" +
          '<td class="right num">' + fmtPct(r.offered_apr_pct, 1) + "</td>" +
          '<td class="right num">' + fmtPct(r.take_up_pct, 1) + "</td>" +
          '<td class="right num">' + fmtK(r.expected_loss, false) + "</td>" +
          '<td class="right num">' + fmtK(r.funded_expected_profit, true) + "</td>" +
          "</tr>"
        );
      })
      .join("");
  }

  function renderWarehouseAndTests() {
    const sqlBody = document.getElementById("table-sql-lineage");
    sqlBody.innerHTML = snapshot.sql_warehouse.scripts
      .map((s) => {
        return (
          "<tr>" +
          '<td class="num"><code>' + s.file + "</code></td>" +
          '<td><span class="badge badge-info">' + s.stage + "</span></td>" +
          '<td class="num">' + s.outputs + "</td>" +
          '<td class="right num">' + s.lines + "</td>" +
          '<td class="wrap">' + s.description + "</td>" +
          "</tr>"
        );
      })
      .join("");

    const cal = snapshot.meta.calibration_sample;
    const cfg = snapshot.meta.config;
    document.getElementById("table-guardrails").innerHTML =
      "<tr>" +
      "<td>Exposure at Default (EAD Factor)</td>" +
      '<td class="right num">' + fmtPct(cal.raw_ead_pct, 2) + "</td>" +
      '<td class="right num">[' + fmtPct(cfg.ead_bounds_pct[0], 0) + ", " + fmtPct(cfg.ead_bounds_pct[1], 0) + "]</td>" +
      '<td class="right num"><strong>' + fmtPct(cal.bounded_ead_pct, 1) + "</strong></td>" +
      "</tr>" +
      "<tr>" +
      "<td>Loss Given Default (LGD)</td>" +
      '<td class="right num">' + fmtPct(cal.raw_lgd_pct, 2) + "</td>" +
      '<td class="right num">[' + fmtPct(cfg.lgd_bounds_pct[0], 0) + ", " + fmtPct(cfg.lgd_bounds_pct[1], 0) + "]</td>" +
      '<td class="right num"><strong>' + fmtPct(cal.bounded_lgd_pct, 1) + "</strong></td>" +
      "</tr>" +
      "<tr>" +
      "<td>Defaulted Cash Loan Sample</td>" +
      '<td class="right num">n = ' + cal.defaulted_cash_loans + "</td>" +
      '<td class="right num">Uniform across D1-D10</td>' +
      '<td class="right num">Bounded</td>' +
      "</tr>";

    const fp = snapshot.scorecard.feature_pipeline;
    const chipsEl = document.getElementById("feature-chips");
    if (chipsEl && fp) {
      const allFeatures = fp.numeric_features.concat(fp.categorical_features);
      chipsEl.innerHTML = allFeatures
        .map((f) => '<span class="badge badge-info" style="text-transform:none;">' + f + "</span>")
        .join("");
    }

    const ts = snapshot.meta.test_suite;
    document.getElementById("test-suite-note").textContent = ts.note;
    document.getElementById("table-tests").innerHTML = ts.tests
      .map((t) => {
        const badgeCls = t.requires_duckdb ? "badge-watch" : "badge-pass";
        const dotCls = t.requires_duckdb ? "status-dot-amber" : "status-dot-green";
        return (
          "<tr>" +
          '<td class="num"><code>' + t.name + "</code></td>" +
          '<td><span class="badge ' + badgeCls + '"><span class="status-dot ' + dotCls + '"></span>' + t.scope + "</span></td>" +
          '<td class="wrap">' + t.description + "</td>" +
          "</tr>"
        );
      })
      .join("");
  }

  function bindControls() {
    document.getElementById("policy-pills").addEventListener("click", function (ev) {
      const btn = ev.target.closest("button[data-preset]");
      if (!btn) return;
      const next = btn.getAttribute("data-preset");
      document.querySelectorAll("#policy-pills button").forEach((b) => {
        const isActive = b === btn;
        b.classList.toggle("active", isActive);
        b.setAttribute("aria-selected", String(isActive));
      });
      applyPreset(next);
    });

    document.getElementById("vintage-product-toggle").addEventListener("click", function (ev) {
      const btn = ev.target.closest("button[data-product]");
      if (!btn) return;
      vintageProduct = btn.getAttribute("data-product");
      this.querySelectorAll("button").forEach((b) => b.classList.toggle("active", b === btn));
      renderVintageChart();
    });

    document.getElementById("vintage-metric-toggle").addEventListener("click", function (ev) {
      const btn = ev.target.closest("button[data-metric]");
      if (!btn) return;
      vintageMetric = btn.getAttribute("data-metric");
      this.querySelectorAll("button").forEach((b) => b.classList.toggle("active", b === btn));
      renderVintageChart();
    });

    document.getElementById("roll-mode-toggle").addEventListener("click", function (ev) {
      const btn = ev.target.closest("button[data-mode]");
      if (!btn) return;
      rollMode = btn.getAttribute("data-mode");
      this.querySelectorAll("button").forEach((b) => b.classList.toggle("active", b === btn));
      renderRollRateMatrix();
    });

    document.getElementById("pricing-mode-toggle").addEventListener("click", function (ev) {
      const btn = ev.target.closest("button[data-pmode]");
      if (!btn) return;
      policyState.pricing_mode = btn.getAttribute("data-pmode");
      document.getElementById("policy-hint").textContent =
        "Custom policy settings active (" + policyState.pricing_mode + ").";
      syncSliderControls();
      renderPolicyDependent();
    });

    const sliderBindings = [
      ["slider-base-apr", "base_apr_pct"],
      ["slider-cof", "cost_of_funds_pct"],
      ["slider-opex", "opex_pct"],
      ["slider-margin", "target_margin_pct"],
      ["slider-cap", "max_apr_cap_pct"],
      ["slider-elast", "price_elasticity"],
      ["slider-adverse", "adverse_selection"],
    ];

    sliderBindings.forEach(([elId, key]) => {
      document.getElementById(elId).addEventListener("input", function (ev) {
        policyState[key] = Number(ev.target.value);
        document.getElementById("policy-hint").textContent =
          "Custom policy settings active (" + policyState.pricing_mode + ").";
        syncSliderControls();
        renderPolicyDependent();
      });
    });
  }

  async function init() {
    const banner = document.getElementById("status-banner");
    try {
      const resp = await fetch("data/showcase_snapshot.json");
      if (!resp.ok) {
        throw new Error("HTTP " + resp.status + " loading data/showcase_snapshot.json");
      }
      snapshot = await resp.json();
      banner.classList.add("hidden");

      populateHeroMeta();
      renderPolicyPills();
      renderVintageChart();
      renderRollRateMatrix();
      renderCalibrationChart();
      renderScorecardTables();
      renderWarehouseAndTests();
      bindControls();
      applyPreset(activePresetId);
    } catch (err) {
      banner.textContent = "Failed to load showcase snapshot: " + String(err);
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();
