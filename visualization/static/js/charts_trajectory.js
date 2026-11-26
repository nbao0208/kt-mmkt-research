/**
 * Interactive SVG Trajectory & Synced Psychometric Dynamics Charts.
 *
 * Renders:
 * 1. Track 1: Overlaid p_hat_t trajectories across ACD-MMKTv3, DKT, DKVMN, and SAKT,
 *    ground-truth outcomes r_t, ACD-beats-all highlight bands, and window boundaries.
 * 2. Track 2: Synced latent ability theta_{u,t} vs. difficulty tilde_mu_{q,t} on logit
 *    scale with green/red Delta_gap shading demonstrating 100% IRT decision faithfulness.
 * 3. Scrollable step sequence ribbon synchronized with the active cursor.
 */

const TrajectoryCharts = (() => {
  const NS = "http://www.w3.org/2000/svg";

  function svgEl(tag, attrs = {}, parent = null) {
    const el = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (v !== null && v !== undefined) el.setAttribute(k, String(v));
    }
    if (parent) parent.appendChild(el);
    return el;
  }

  function stepMatchesFilter(stepObj, filterMode, activeStepObj) {
    if (filterMode === "all") return true;
    if (filterMode === "acd_beats") return Boolean(stepObj.acd_beats_all);
    if (filterMode === "visual") return Boolean(stepObj.has_stem_image);
    if (filterMode === "after_error") {
      // Check previous step outcome via trajectory index
      return Boolean(stepObj._after_error);
    }
    if (filterMode === "same_kc" && activeStepObj) {
      const targetSet = new Set(activeStepObj.leaf_kcs || []);
      return (stepObj.leaf_kcs || []).some((k) => targetSet.has(k));
    }
    return true;
  }

  function render({
    trajectory,
    selectedStep,
    visibleModels,
    stepFilter,
    viewRange,
    onSelectStep,
  }) {
    const probHost = document.getElementById("traj-prob-chart");
    const psychHost = document.getElementById("traj-psych-chart");
    const ribbonHost = document.getElementById("sequence-ribbon");
    if (!probHost || !psychHost || !ribbonHost || !trajectory) return;

    const allSteps = trajectory.steps || [];
    // Annotate _after_error cleanly
    for (let i = 0; i < allSteps.length; i++) {
      allSteps[i]._after_error = i > 0 && allSteps[i - 1].r === 0;
    }

    const activeStepObj = allSteps[selectedStep] || allSteps[0];
    const startIdx = Math.max(0, viewRange[0]);
    const endIdx = Math.min(allSteps.length - 1, viewRange[1]);
    const slice = allSteps.slice(startIdx, endIdx + 1);
    if (slice.length === 0) return;

    const width = Math.max(680, probHost.clientWidth || 920);
    const padL = 46;
    const padR = 16;
    const plotW = width - padL - padR;

    const xForStep = (stepIdx) => {
      if (slice.length === 1) return padL + plotW / 2;
      return padL + ((stepIdx - startIdx) / (slice.length - 1)) * plotW;
    };

    // ---------------------------------------------------------
    // Track 1: Probability Prediction Trajectory
    // ---------------------------------------------------------
    const h1 = 188;
    const padT1 = 14;
    const padB1 = 22;
    const plotH1 = h1 - padT1 - padB1;
    const yProb = (p) => padT1 + (1.0 - p) * plotH1;

    probHost.innerHTML = "";
    const svg1 = svgEl("svg", { viewBox: `0 0 ${width} ${h1}`, height: h1 }, probHost);

    // Horizontal reference grid (0.0, 0.25, 0.50, 0.75, 1.0)
    [0.0, 0.25, 0.5, 0.75, 1.0].forEach((pVal) => {
      const yy = yProb(pVal);
      svgEl("line", {
        x1: padL, x2: width - padR, y1: yy, y2: yy,
        stroke: pVal === 0.5 ? "#94a3b8" : "#e2e8f0",
        "stroke-width": pVal === 0.5 ? 1.2 : 1,
        "stroke-dasharray": pVal === 0.5 ? "4 3" : null,
      }, svg1);
      const lbl = svgEl("text", {
        x: padL - 6, y: yy + 3.5, "text-anchor": "end",
        fill: "#64748b", "font-size": "10", "font-family": "var(--font-mono)",
      }, svg1);
      lbl.textContent = pVal.toFixed(2);
    });

    // Window boundary markers (e.g., step 200, 300...)
    (trajectory.window_boundaries || []).forEach((wb) => {
      if (wb >= startIdx && wb <= endIdx) {
        const xw = xForStep(wb);
        svgEl("line", {
          x1: xw, x2: xw, y1: padT1, y2: padT1 + plotH1,
          stroke: "#cbd5e1", "stroke-dasharray": "3 3", "stroke-width": 1,
        }, svg1);
        const tLbl = svgEl("text", {
          x: xw + 3, y: padT1 + 10, fill: "#64748b", "font-size": "9.5", "font-family": "var(--font-mono)",
        }, svg1);
        tLbl.textContent = `win@${wb}`;
      }
    });

    // Shaded green vertical highlights where ACD beats all 3 baselines
    const colW = Math.max(3, Math.min(14, plotW / Math.max(1, slice.length) * 0.72));
    slice.forEach((st) => {
      if (st.acd_beats_all) {
        const cx = xForStep(st.step);
        svgEl("rect", {
          x: cx - colW / 2, y: padT1, width: colW, height: plotH1,
          fill: "#10b981", "fill-opacity": "0.14", rx: 2,
        }, svg1);
      }
    });

    // Selected step vertical cursor
    if (selectedStep >= startIdx && selectedStep <= endIdx) {
      const xs = xForStep(selectedStep);
      svgEl("line", {
        x1: xs, x2: xs, y1: padT1 - 2, y2: padT1 + plotH1 + 2,
        stroke: "#2563eb", "stroke-width": 1.8, "stroke-opacity": 0.75,
      }, svg1);
    }

    // Draw model prediction lines (baselines first, ACD-MMKTv3 on top)
    ["sakt", "dkvmn", "dkt", "acd_mmkt_v3"].forEach((mKey) => {
      if (!visibleModels.has(mKey)) return;
      const meta = MODEL_META[mKey];
      let dStr = "";
      let penDown = false;
      slice.forEach((st) => {
        const pVal = st.preds[mKey];
        if (pVal === null || pVal === undefined) {
          penDown = false;
          return;
        }
        const px = xForStep(st.step).toFixed(1);
        const py = yProb(pVal).toFixed(1);
        dStr += `${penDown ? "L" : "M"}${px},${py} `;
        penDown = true;
      });
      if (dStr) {
        svgEl("path", {
          d: dStr.trim(),
          fill: "none",
          stroke: meta.color,
          "stroke-width": mKey === "acd_mmkt_v3" ? 2.2 : 1.5,
          "stroke-dasharray": meta.dash || null,
          "stroke-opacity": mKey === "acd_mmkt_v3" ? 0.98 : 0.78,
        }, svg1);
      }
    });

    // Ground truth markers & interactive hit zones
    const markerR = slice.length > 140 ? 2.6 : 3.6;
    slice.forEach((st) => {
      const cx = xForStep(st.step);
      const cyTruth = yProb(st.r === 1 ? 0.98 : 0.02);
      const matches = stepMatchesFilter(st, stepFilter, activeStepObj);
      const isSel = st.step === selectedStep;

      // Ground truth outcome dot at top (1) or bottom (0)
      svgEl("circle", {
        cx, cy: cyTruth, r: isSel ? markerR + 1.5 : markerR,
        fill: st.r === 1 ? "#059669" : "#dc2626",
        "fill-opacity": matches ? 0.9 : 0.2,
        stroke: isSel ? "#0f172a" : "#fff",
        "stroke-width": isSel ? 1.5 : 0.7,
      }, svg1);

      // ACD prediction dot on selected step
      if (isSel && st.preds.acd_mmkt_v3 !== null) {
        svgEl("circle", {
          cx, cy: yProb(st.preds.acd_mmkt_v3), r: 4.5,
          fill: "#2563eb", stroke: "#fff", "stroke-width": 1.6,
        }, svg1);
      }
    });

    // X-axis tick labels
    const tickStep = slice.length <= 30 ? 5 : slice.length <= 100 ? 10 : 25;
    slice.forEach((st, idx) => {
      if (idx === 0 || idx === slice.length - 1 || st.step % tickStep === 0) {
        const xt = xForStep(st.step);
        const tEl = svgEl("text", {
          x: xt, y: h1 - 5, "text-anchor": "middle",
          fill: "#64748b", "font-size": "10", "font-family": "var(--font-mono)",
        }, svg1);
        tEl.textContent = String(st.step);
      }
    });

    // ---------------------------------------------------------
    // Track 2: Psychometric Ability theta vs Difficulty tilde_mu
    // ---------------------------------------------------------
    const h2 = 132;
    const padT2 = 10;
    const padB2 = 20;
    const plotH2 = h2 - padT2 - padB2;

    let minLogit = -2.5;
    let maxLogit = 2.5;
    slice.forEach((st) => {
      minLogit = Math.min(minLogit, st.theta, st.tilde_mu);
      maxLogit = Math.max(maxLogit, st.theta, st.tilde_mu);
    });
    const margin = Math.max(0.4, (maxLogit - minLogit) * 0.12);
    minLogit -= margin;
    maxLogit += margin;
    const yLogit = (val) => padT2 + ((maxLogit - val) / (maxLogit - minLogit)) * plotH2;

    psychHost.innerHTML = "";
    const svg2 = svgEl("svg", { viewBox: `0 0 ${width} ${h2}`, height: h2 }, psychHost);

    // Zero logit reference + min/max grid
    [minLogit + margin, 0, maxLogit - margin].forEach((lv) => {
      const yy = yLogit(lv);
      svgEl("line", {
        x1: padL, x2: width - padR, y1: yy, y2: yy,
        stroke: Math.abs(lv) < 1e-6 ? "#94a3b8" : "#e2e8f0",
        "stroke-dasharray": Math.abs(lv) < 1e-6 ? "4 3" : null,
      }, svg2);
      const lbl = svgEl("text", {
        x: padL - 6, y: yy + 3.5, "text-anchor": "end",
        fill: "#64748b", "font-size": "9.5", "font-family": "var(--font-mono)",
      }, svg2);
      lbl.textContent = lv.toFixed(1);
    });

    // Shaded Delta_gap segments between consecutive steps
    for (let i = 0; i < slice.length - 1; i++) {
      const a = slice[i];
      const b = slice[i + 1];
      const x1 = xForStep(a.step);
      const x2 = xForStep(b.step);
      const gapPos = (a.theta - a.tilde_mu + b.theta - b.tilde_mu) >= 0;
      const pts = `${x1},${yLogit(a.theta)} ${x2},${yLogit(b.theta)} ${x2},${yLogit(b.tilde_mu)} ${x1},${yLogit(a.tilde_mu)}`;
      svgEl("polygon", {
        points: pts,
        fill: gapPos ? "#10b981" : "#ef4444",
        "fill-opacity": "0.14",
      }, svg2);
    }

    // Selected step vertical cursor
    if (selectedStep >= startIdx && selectedStep <= endIdx) {
      const xs = xForStep(selectedStep);
      svgEl("line", {
        x1: xs, x2: xs, y1: padT2, y2: padT2 + plotH2,
        stroke: "#2563eb", "stroke-width": 1.8, "stroke-opacity": 0.75,
      }, svg2);
    }

    // Ability theta and Difficulty tilde_mu lines
    let dTheta = "";
    let dMu = "";
    slice.forEach((st, idx) => {
      const cmd = idx === 0 ? "M" : "L";
      const x = xForStep(st.step).toFixed(1);
      dTheta += `${cmd}${x},${yLogit(st.theta).toFixed(1)} `;
      dMu += `${cmd}${x},${yLogit(st.tilde_mu).toFixed(1)} `;
    });
    svgEl("path", { d: dMu.trim(), fill: "none", stroke: "#dc2626", "stroke-width": 1.6, "stroke-dasharray": "4 2" }, svg2);
    svgEl("path", { d: dTheta.trim(), fill: "none", stroke: "#2563eb", "stroke-width": 2.0 }, svg2);

    if (selectedStep >= startIdx && selectedStep <= endIdx) {
      const st = allSteps[selectedStep];
      const xs = xForStep(selectedStep);
      svgEl("circle", { cx: xs, cy: yLogit(st.theta), r: 4, fill: "#2563eb", stroke: "#fff", "stroke-width": 1.4 }, svg2);
      svgEl("circle", { cx: xs, cy: yLogit(st.tilde_mu), r: 4, fill: "#dc2626", stroke: "#fff", "stroke-width": 1.4 }, svg2);
    }

    // Interactive invisible hit overlay on BOTH SVGs for instant scrubbing & hover tooltip
    const attachHitOverlay = (svg, totalH, plotTop, plotHeight) => {
      const hoverLine = svgEl("line", {
        x1: padL, x2: padL, y1: plotTop, y2: plotTop + plotHeight,
        stroke: "#475569", "stroke-width": 1, "stroke-dasharray": "2 2",
        visibility: "hidden",
      }, svg);

      const rect = svgEl("rect", {
        x: padL, y: 0, width: plotW, height: totalH,
        fill: "transparent", cursor: "pointer",
      }, svg);

      const resolveIndexFromEvent = (ev) => {
        const bounds = svg.getBoundingClientRect();
        const relX = ((ev.clientX - bounds.left) / bounds.width) * width;
        const frac = Math.max(0, Math.min(1, (relX - padL) / Math.max(1, plotW)));
        const localIdx = Math.round(frac * (slice.length - 1));
        return slice[Math.max(0, Math.min(slice.length - 1, localIdx))];
      };

      rect.addEventListener("mousemove", (ev) => {
        const st = resolveIndexFromEvent(ev);
        const cx = xForStep(st.step);
        hoverLine.setAttribute("x1", cx);
        hoverLine.setAttribute("x2", cx);
        hoverLine.setAttribute("visibility", "visible");

        const p = st.preds;
        const winTag = st.acd_beats_all ? `<div style="color:#34d399;font-weight:700;">★ ACD Beats All 3 Baselines</div>` : "";
        const html = `
          <div class="mono" style="font-weight:700;margin-bottom:3px;">Step ${st.step} · Q_${st.q_id} ${st.has_stem_image ? "🖼" : ""}</div>
          <div>Ground Truth: <b>${st.r === 1 ? "Correct (1)" : "Incorrect (0)"}</b></div>
          ${winTag}
          <div style="margin-top:4px;font-family:var(--font-mono);font-size:11px;">
            ACD-MMKTv3: <b>${fmtNum(p.acd_mmkt_v3, 3)}</b><br/>
            DKT: ${fmtNum(p.dkt, 3)} · DKVMN: ${fmtNum(p.dkvmn, 3)} · SAKT: ${fmtNum(p.sakt, 3)}<br/>
            θ=${fmtNum(st.theta, 2, true)} · μ̃=${fmtNum(st.tilde_mu, 2, true)} · Δ=${fmtNum(st.delta_gap, 2, true)}
          </div>
        `;
        showChartTooltip(ev.clientX, ev.clientY, html);
      });

      rect.addEventListener("mouseleave", () => {
        hoverLine.setAttribute("visibility", "hidden");
        hideChartTooltip();
      });

      rect.addEventListener("click", (ev) => {
        const st = resolveIndexFromEvent(ev);
        if (st) onSelectStep(st.step);
      });
    };

    attachHitOverlay(svg1, h1, padT1, plotH1);
    attachHitOverlay(svg2, h2, padT2, plotH2);

    // ---------------------------------------------------------
    // Sequence Ribbon (scrollable clickable step pills)
    // ---------------------------------------------------------
    ribbonHost.innerHTML = "";
    const frag = document.createDocumentFragment();
    slice.forEach((st) => {
      const chip = document.createElement("button");
      chip.type = "button";
      const matches = stepMatchesFilter(st, stepFilter, activeStepObj);
      chip.className = "step-chip"
        + (st.step === selectedStep ? " active" : "")
        + (st.acd_beats_all ? " acd-win" : "")
        + (!matches ? " filtered-out" : "");
      chip.dataset.step = String(st.step);
      chip.title = `Step ${st.step} | Q_${st.q_id} | r=${st.r} | ACD=${fmtNum(st.preds.acd_mmkt_v3, 3)}`;
      chip.innerHTML = `
        <span class="step-chip-top">
          <span class="r-dot ${st.r === 1 ? "ok" : "err"}"></span>
          <span>#${st.step}</span>
        </span>
        <span class="mono muted">Q${st.q_id}${st.has_stem_image ? "·🖼" : ""}</span>
      `;
      chip.addEventListener("click", () => onSelectStep(st.step));
      frag.appendChild(chip);
    });
    ribbonHost.appendChild(frag);

    // Keep selected chip centered smoothly inside the ribbon
    const activeChip = ribbonHost.querySelector(".step-chip.active");
    if (activeChip) {
      activeChip.scrollIntoView({ behavior: "smooth", block: "nearest", inline: "center" });
    }
  }

  return { render, stepMatchesFilter };
})();
